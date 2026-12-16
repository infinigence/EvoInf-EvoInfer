"""run_out's W_UV bmm with the output gate in its epilogue (CuTe DSL, tcgen05): one kernel instead of a split-K
W_UV into an FP32 buffer followed by the Gate kernel.

    o_v[t, h, v]     = sum_c comb[t, h, c] w_vc[h, c, v]                         (SGLang: the bmm writes BF16)
    x[t, 128 h + v]  = bf16(bf16(o_v) * bf16(sigmoid(bf16(g[t, 128 h + v]))))   (kimi_k3_mla_output_gate)

The weight is the MMA M side (1-CTA M = 128 = the v rows of head h, K-major w_vc), the combined rows the N side
(``n_tile`` tokens), K = the 512 latent columns in 8 stages that are all resident at once: CTA (n-tile, h) issues
its 8 w_vc tiles before the PDL wait and its 8 comb tiles after it.  TMEM lane v of the accumulator is feature
v, so the epilogue warps read g (the g_proj split-K sum, FP32, re-zeroed here for the next call) and write x
along v: a warp's 32 lanes touch 32 consecutive features of one token (coalesced)."""

from __future__ import annotations

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float32, Int32
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode

from . import trace_cute

LOG2_E = 1.4426950408889634
H_LOCAL, LATENT, VDIM = 12, 512, 128
XDIM = H_LOCAL * VDIM                      # 1536
K_BLK = 64


@cute.jit
def _rcp(x):
    """rcp.approx.f32 (no flush to zero: the sigmoid's denormal results stay what the IEEE quotient gives)."""
    return cute.arch.inline_ptx("rcp.approx.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x])


class UvGate:
    # thread i of the epilogue: TMEM lane / feature v = i % 128, warpgroup i // 128 takes half of the token columns
    epilogue_warps = (0, 1, 2, 3, 4, 5, 6, 7)
    mma_warp = 8
    tma_warp = 9
    threads = 32 * 10

    def __init__(self, n_tile: int = 64, use_pdl: bool = True, trace=(0, 0)):
        assert n_tile % 32 == 0 and 32 <= n_tile <= 256
        self.n_tile = n_tile
        self.k_tiles = LATENT // K_BLK      # 8
        self.stages = self.k_tiles
        self.use_pdl = use_pdl
        self.trace = trace
        self.tmem_cols = max(32, n_tile)

    @cute.jit
    def _ev(self, ev: cutlass.Constexpr):
        if cutlass.const_expr(self.trace[0] != 0):
            bx, by, _ = cute.arch.block_idx()
            gx, _, _ = cute.arch.grid_dim()
            trace_cute.event(self.trace[0], self.trace[1], ev, bx + gx * by)

    @cute.jit
    def __call__(self, mA: cute.Tensor, mB: cute.Tensor, mG: cute.Tensor, mX: cute.Tensor, n_rows: Int32,
                 stream: cuda.CUstream):
        """mA: w_vc as (v, c, h) (K-major); mB: comb as (t, c, h) (K-major); mG: g FP32 flat [t * 1536];
        mX: x BF16 flat [t * 1536]."""
        bf = BFloat16
        tiled_mma = sm100_utils.make_trivial_tiled_mma(bf, OperandMajorMode.K, OperandMajorMode.K, Float32,
                                                       tcgen05.CtaGroup.ONE, (VDIM, self.n_tile))
        tiler = (VDIM, self.n_tile, K_BLK)
        a_layout = sm100_utils.make_smem_layout_a(tiled_mma, tiler, bf, self.stages)
        b_layout = sm100_utils.make_smem_layout_b(tiled_mma, tiler, bf, self.stages)
        g2s = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        one = cute.make_layout((1, 1, 1, 1))
        a_one = cute.slice_(a_layout, (None, None, None, 0))
        b_one = cute.slice_(b_layout, (None, None, None, 0))
        tma_a, tma_a_t = cute.nvgpu.make_tiled_tma_atom_A(g2s, mA, a_one, tiler, tiled_mma, one.shape)
        tma_b, tma_b_t = cute.nvgpu.make_tiled_tma_atom_B(g2s, mB, b_one, tiler, tiled_mma, one.shape)
        tx = cute.size_in_bytes(bf, a_one) + cute.size_in_bytes(bf, b_one)
        n_tiles = (n_rows + self.n_tile - 1) // self.n_tile

        @cute.struct
        class SharedStorage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        self.kernel(tiled_mma, tma_a, tma_a_t, tma_b, tma_b_t, mG, mX, a_layout, b_layout, tx, n_rows,
                    SharedStorage).launch(grid=(n_tiles, H_LOCAL, 1), block=(self.threads, 1, 1), stream=stream,
                                          use_pdl=self.use_pdl)

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_a: cute.CopyAtom, mA: cute.Tensor, tma_b: cute.CopyAtom,
               mB: cute.Tensor, mG: cute.Tensor, mX: cute.Tensor, a_layout: cute.ComposedLayout,
               b_layout: cute.ComposedLayout, tx: cutlass.Constexpr, n_rows: Int32,
               SharedStorage: cutlass.Constexpr):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        nt, h, _ = cute.arch.block_idx()

        if warp_idx == self.tma_warp:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_b)

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = smem.allocate_tensor(element_type=BFloat16, layout=a_layout.outer, byte_alignment=1024,
                                  swizzle=a_layout.inner)
        sB = smem.allocate_tensor(element_type=BFloat16, layout=b_layout.outer, byte_alignment=1024,
                                  swizzle=b_layout.inner)
        # x staging: token row r of the tile at r * 256 bytes (the head's 128 features)
        sX = smem.allocate_tensor(element_type=BFloat16, layout=cute.make_layout(self.n_tile * VDIM),
                                  byte_alignment=128)
        local = cute.make_layout((1, 1, 1, 1))
        ab = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar.data_ptr(), num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=tx, cta_layout_vmnk=local, defer_sync=True)
        accp = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(self.epilogue_warps)),
            cta_layout_vmnk=local, defer_sync=True)
        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * (len(self.epilogue_warps) + 1))
        tmem = utils.TmemAllocator(storage.tmem_holding_buf.ptr, barrier_for_retrieve=tmem_bar,
                                   allocator_warp_id=self.epilogue_warps[0], is_two_cta=False,
                                   two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        tiler = (VDIM, self.n_tile, K_BLK)
        # (bM, bK, RestM, RestK, RestL) / (bN, bK, RestN, RestK, RestL)
        gA = cute.local_tile(mA, cute.slice_(tiler, (None, 0, None)), (None, None, None))
        gB = cute.local_tile(mB, cute.slice_(tiler, (0, None, None)), (None, None, None))
        thr = tiled_mma.get_slice(0)
        tAsA, tAgA = cpasync.tma_partition(tma_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                                           cute.group_modes(thr.partition_A(gA), 0, 3))
        tBsB, tBgB = cpasync.tma_partition(tma_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3),
                                           cute.group_modes(thr.partition_B(gB), 0, 3))
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_fake = tiled_mma.make_fragment_C(cute.append(tiled_mma.partition_shape_C((VDIM, self.n_tile)), 1))

        # ------------------------------------------------------------------ TMA warp
        if warp_idx == self.tma_warp:
            if cute.arch.lane_idx() == 0:
                self._ev(0)
            # w_vc does not depend on the previous kernels: all its tiles go out before the PDL wait, the comb
            # tiles after it into the same stages (one barrier per stage counts both)
            st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            for kb in cutlass.range_constexpr(self.k_tiles):
                ab.producer_acquire(st)
                cute.copy(tma_a, tAgA[(None, 0, kb, h)], tAsA[(None, st.index)],
                          tma_bar_ptr=ab.producer_get_barrier(st))
                st.advance()
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if cute.arch.lane_idx() == 0:
                self._ev(1)
            sb = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            for kb in cutlass.range_constexpr(self.k_tiles):
                cute.copy(tma_b, tBgB[(None, nt, kb, h)], tBsB[(None, sb.index)],
                          tma_bar_ptr=ab.producer_get_barrier(sb))
                sb.advance()
            ab.producer_tail(st)

        # ------------------------------------------------------------------ MMA warp
        if warp_idx == self.mma_warp:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            tAcc = cute.make_tensor(tmem_ptr, acc_fake.layout)
            cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            acs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            accp.producer_acquire(acs)
            acc = tAcc[(None, None, None, 0)]
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for kb in cutlass.range_constexpr(self.k_tiles):
                ab.consumer_wait(cs)
                for kk in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                    cute.gemm(tiled_mma, acc, tCrA[(None, None, kk, cs.index)], tCrB[(None, None, kk, cs.index)],
                              acc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                ab.consumer_release(cs)
                cs.advance()
            accp.producer_commit(acs)
            acs.advance()
            if cute.arch.lane_idx() == 0:
                self._ev(2)
            accp.producer_tail(acs)

        # ------------------------------------------------------------------ epilogue warps
        if warp_idx < self.mma_warp:
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            tAcc = cute.make_tensor(tmem_ptr, acc_fake.layout)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            v = tidx % VDIM
            wg = tidx // VDIM
            cols = self.n_tile // 2
            col = h * VDIM + v
            t0 = nt * self.n_tile
            j0 = wg * cols
            # this lane's g column for its tokens: loads in flight before the accumulator wait (rows past n_rows
            # read a valid row and are neither stored nor zeroed)
            g = cute.make_rmem_tensor(cute.make_layout(cols), Float32)
            for j in cutlass.range_constexpr(cols):
                tr = cutlass.min(t0 + j0 + j, n_rows - 1)
                g[j] = mG[tr * XDIM + col]
            acs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            accp.consumer_wait(acs)
            ld_atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(cols)), Float32)
            acc = tAcc[(None, None, None, 0)][((None, None), 0, 0)]
            acc_c = cute.flat_divide(acc, (VDIM, cols))
            t2r = tcgen05.make_tmem_copy(ld_atom, acc_c[(None, None, 0, 0)])
            th = t2r.get_slice(v)
            cC = cute.flat_divide(cute.make_identity_tensor((VDIM, self.n_tile)), (VDIM, cols))
            r = cute.make_fragment_like(th.partition_D(cC[(None, None, 0, 0)]), Float32)
            cute.copy(t2r, th.partition_S(acc_c[(None, None, 0, wg)]), r)
            cute.arch.fence_view_async_tmem_load()
            accp.consumer_release(acs)
            for j in cutlass.range_constexpr(cols):
                gb = g[j].to(BFloat16).to(Float32)
                sg = _rcp(Float32(1.0) + cute.math.exp2(-gb * Float32(LOG2_E), fastmath=True))
                sg = sg.to(BFloat16).to(Float32)
                sX[(j0 + j) * VDIM + v] = (r[j].to(BFloat16).to(Float32) * sg).to(BFloat16)
                if t0 + j0 + j < n_rows:
                    mG[(t0 + j0 + j) * XDIM + col] = Float32(0.0)
            epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * len(self.epilogue_warps))
            epi_bar.arrive_and_wait()
            # coalesced x rows: a warp writes two tokens' 256-byte rows per instruction
            st16 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
            n_thr = 32 * len(self.epilogue_warps)
            for k in cutlass.range_constexpr(self.n_tile * 16 // n_thr):
                lid = k * n_thr + tidx
                row = lid // 16
                ch = lid % 16
                if t0 + row < n_rows:
                    xs = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                    cute.copy(st16, cute.make_tensor((sX.iterator + row * VDIM + ch * 8).align(16),
                                                     cute.make_layout(8)), xs)
                    cute.copy(st16, xs, cute.make_tensor(
                        (mX.iterator + (t0 + row) * XDIM + h * VDIM + ch * 8).align(16), cute.make_layout(8)))
            if tidx == 0:
                self._ev(3)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
