"""run_out's LSE combine fused into the W_UV bmm (CuTe DSL, tcgen05).

    comb[t, h, c] = bf16( sum_p w_p recv[p, t, h, c] / sum_p w_p ),  w_p = exp(lse[p, t, h] - max_p lse)
    ov[t, h, v]  += sum_{c in slice} w_vc[h, c, v] comb[t, h, c]          (FP32, TMA reduce-add)

CTA (h, s) owns head h and the 64-wide c slice s (8 slices: split-K 8 over c = 512), a 1-CTA MMA with M = 128
(v), N = all n_tot rows (one or two N blocks), K = 64.  Its w_vc tile comes by TMA; its B tile (n_tot x 64,
the combined partials of its slice) is computed by eight producer warps straight into shared memory in the
MMA's K-major 128-byte-swizzled layout: warp w takes rows w, w + 8, ...; lane j of a row loads 32-bit word j of
the slice from each of the 8 partial records (records are 1028 bytes, only 4-byte aligned) and the 8 LSEs, four
rows in flight.  The epilogue (warps 0-3) reduces the accumulator into ov32 through shared memory and TMA, as
the split-K GEMMs do.  SGLang's combine rounding is kept: NaN / +inf LSE -> -inf, all -inf -> max 0, acc / sum,
BF16; the bmm accumulates in FP32 like cuBLAS.
"""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float32, Int32
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode
from cutlass.utils.gemm.sm100 import (epilogue_smem_copy_and_partition, epilogue_tmem_copy_and_partition,
                                      transform_partitioned_tensor_layout)

import trace_cute

LOG2_E = 1.4426950408889634
H_LOCAL, LATENT, VDIM, PEERS = 12, 512, 128, 8
REC_W = 257                     # 32-bit words per recv record (512 BF16 + the FP32 LSE)
K_BLK = 64                      # c per CTA (one MMA k-tile)
SPLITS = LATENT // K_BLK        # 8
ROWS_IN_FLIGHT = 8


@cute.jit
def _bf16x2_to_f32(word):
    """The two BF16 of a 32-bit word (low half first) as FP32."""
    return cute.arch.inline_ptx(
        "{ .reg .b32 t; shl.b32 t, {$r0}, 16; mov.b32 {$w0}, t; and.b32 t, {$r0}, 0xffff0000; mov.b32 {$w1}, t; }",
        write_only_types=[Float32, Float32], read_only_args=[word])


@cute.jit
def _f32x2_to_bf16x2(lo, hi):
    """Round two FP32 to BF16 (RNE) and pack them, ``lo`` in the low half."""
    return cute.arch.inline_ptx("cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};", write_only_types=[Int32],
                                read_only_args=[lo, hi])


class CombUV:
    epilogue_warp_id = (0, 1, 2, 3)
    producer_warps = 16             # warps 0..15
    mma_warp = 16
    tma_warp = 17
    threads = 32 * 18
    epilog_sync_bar_id = 2

    def __init__(self, n_tot: int, use_pdl: bool = True, trace=(0, 0)):
        assert n_tot % 16 == 0 and n_tot <= 512
        self.n_tot = n_tot
        self.n_blocks = 1 if n_tot <= 256 else 2
        self.n_blk = n_tot // self.n_blocks
        assert self.n_blk % 16 == 0
        self.use_pdl = use_pdl
        self.trace = trace
        self.c_dtype = Float32
        self.acc_dtype = Float32
        self.use_2cta_instrs = False
        self.cta_tile_shape_mnk = (VDIM, n_tot, K_BLK)
        self.num_c_stage = 2

    @cute.jit
    def _ev(self, ev: cutlass.Constexpr, slot_off: cutlass.Constexpr = 0):
        if cutlass.const_expr(self.trace[0] != 0):
            bx, by, _ = cute.arch.block_idx()
            gx, _, _ = cute.arch.grid_dim()
            trace_cute.event(self.trace[0], self.trace[1] + slot_off, ev, bx + gx * by)

    @cute.jit
    def __call__(self, mA: cute.Tensor, mRecvW: cute.Tensor, mC: cute.Tensor, rows: Int32,
                 stream: cuda.CUstream):
        """mA: w_vc as (v, c, h) (c contiguous); mRecvW: recv as flat 32-bit words; mC: ov32 as (v, t, h)."""
        bf = BFloat16
        tiled_mma = sm100_utils.make_trivial_tiled_mma(bf, OperandMajorMode.K, OperandMajorMode.K, Float32,
                                                       tcgen05.CtaGroup.ONE, (VDIM, self.n_blk))
        mma_tiler = (VDIM, self.n_tot, K_BLK)
        a_layout = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler, bf, 1)
        b_layout = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler, bf, 1)
        one = cute.make_layout((1, 1, 1, 1))
        a_one = cute.slice_(a_layout, (None, None, None, 0))
        tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mA, a_one, mma_tiler, tiled_mma, one.shape)
        a_bytes = cute.size_in_bytes(bf, a_one)

        self.c_layout = utils.LayoutEnum.from_tensor(mC)
        epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk, False, self.c_layout, self.c_dtype)
        c_smem_layout = sm100_utils.make_smem_layout_epi(self.c_dtype, self.c_layout, epi_tile, self.num_c_stage)
        tma_atom_c, tma_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyReduceBulkTensorTileS2GOp(reduction_kind=cute.ReductionKind.ADD), mC,
            cute.select(c_smem_layout, mode=[0, 1]), epi_tile)
        acc_fake = tiled_mma.make_fragment_C(cute.append(tiled_mma.partition_shape_C(mma_tiler[:2]), 1))
        self.tmem_cols = utils.get_num_tmem_alloc_cols(acc_fake, arch="sm_100")

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        self.kernel(tiled_mma, tma_atom_a, tma_a, mRecvW, tma_atom_c, tma_c, a_layout, b_layout, c_smem_layout,
                    epi_tile, a_bytes, rows, SharedStorage).launch(
            grid=(SPLITS, H_LOCAL, 1), block=(self.threads, 1, 1), stream=stream, use_pdl=self.use_pdl)

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_atom_a: cute.CopyAtom, mA: cute.Tensor, mRecvW: cute.Tensor,
               tma_atom_c: cute.CopyAtom, mC: cute.Tensor, a_layout: cute.ComposedLayout,
               b_layout: cute.ComposedLayout, c_smem_layout: cute.ComposedLayout, epi_tile: cute.Tile,
               a_bytes: cutlass.Constexpr, rows: Int32, SharedStorage: cutlass.Constexpr):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        sk, h, _ = cute.arch.block_idx()
        if tidx == 0:
            self._ev(0)

        if warp_idx == self.tma_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_c)

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = smem.allocate_tensor(element_type=BFloat16, layout=a_layout.outer, byte_alignment=1024,
                                  swizzle=a_layout.inner)
        sB = smem.allocate_tensor(element_type=BFloat16, layout=b_layout.outer, byte_alignment=1024,
                                  swizzle=b_layout.inner)
        sC = smem.allocate_tensor(element_type=self.c_dtype, layout=c_smem_layout.outer, byte_alignment=1024,
                                  swizzle=c_smem_layout.inner)
        local = cute.make_layout((1, 1, 1, 1))
        a_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.a_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=a_bytes, cta_layout_vmnk=local, defer_sync=True)
        b_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.b_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * self.producer_warps),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            cta_layout_vmnk=local, defer_sync=True)
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, len(self.epilogue_warp_id)),
            cta_layout_vmnk=local, defer_sync=True)
        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * (len(self.epilogue_warp_id) + 1))
        tmem = utils.TmemAllocator(storage.tmem_holding_buf.ptr, barrier_for_retrieve=tmem_bar,
                                   allocator_warp_id=self.epilogue_warp_id[0], is_two_cta=False,
                                   two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        mma_tiler = (VDIM, self.n_tot, K_BLK)
        gA = cute.local_tile(mA, cute.slice_(mma_tiler, (None, 0, None)), (None, None, None))
        gC = cute.local_tile(mC, cute.slice_(mma_tiler, (None, None, 0)), (None, None, None))
        thr_mma = tiled_mma.get_slice(0)
        tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                                           cute.group_modes(thr_mma.partition_A(gA), 0, 3))
        tCgC = thr_mma.partition_C(gC)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_fake = tiled_mma.make_fragment_C(cute.append(tiled_mma.partition_shape_C(mma_tiler[:2]), 1))

        # ------------------------------------------------------------------ TMA warp: the w_vc tile
        if warp_idx == self.tma_warp:
            st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            a_pipe.producer_acquire(st)
            cute.copy(tma_atom_a, tAgA[(None, 0, sk, h)], tAsA[(None, 0)], tma_bar_ptr=a_pipe.producer_get_barrier(st))
            st.advance()
            a_pipe.producer_tail(st)

        # ------------------------------------------------------------------ producer warps: the B tile
        if warp_idx < self.producer_warps:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if tidx == 0:
                self._ev(1)
            bst = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            b_pipe.producer_acquire(bst)
            lane = tidx % 32
            sB_bytes = cute.recast_ptr(sB.iterator, swizzle_=None, dtype=cutlass.Int32)
            neg_inf = Float32(-math.inf)
            n_groups = (self.n_tot // self.producer_warps + ROWS_IN_FLIGHT - 1) // ROWS_IN_FLIGHT
            for gi in cutlass.range(n_groups, unroll=1):
                # lane l < 8 holds the LSE of partial l of each row; lane j the slice's word j of every partial
                lse8 = cute.make_rmem_tensor(cute.make_layout(ROWS_IN_FLIGHT), Float32)
                data = cute.make_rmem_tensor(cute.make_layout((PEERS, ROWS_IN_FLIGHT)), Int32)
                for r in cutlass.range_constexpr(ROWS_IN_FLIGHT):
                    n = (gi * ROWS_IN_FLIGHT + r) * self.producer_warps + warp_idx
                    t = cutlass.min(n, rows - 1)
                    for p in cutlass.range_constexpr(PEERS):
                        rec = ((p * rows + t) * H_LOCAL + h) * REC_W
                        data[p, r] = mRecvW[rec + sk * (K_BLK // 2) + lane]
                    lrec = (((lane % PEERS) * rows + t) * H_LOCAL + h) * REC_W
                    lse8[r] = cute.arch.load((mRecvW.iterator + (lrec + LATENT // 2)).to_llvm_ptr(), Float32)
                for r in cutlass.range_constexpr(ROWS_IN_FLIGHT):
                    n = (gi * ROWS_IN_FLIGHT + r) * self.producer_warps + warp_idx
                    x = lse8[r]
                    if cute.math.isnan(x) or x == Float32(math.inf):
                        x = neg_inf
                    m = x
                    for o in cutlass.range_constexpr(3):
                        m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, offset=1 << o))
                    if m == neg_inf:
                        m = Float32(0.0)
                    w_l = cute.math.exp2((x - m) * Float32(LOG2_E), fastmath=True)
                    wsum = Float32(0.0)
                    a0 = Float32(0.0)
                    a1 = Float32(0.0)
                    for p in cutlass.range_constexpr(PEERS):
                        w = cute.arch.shuffle_sync(w_l, p)
                        wsum = wsum + w
                        lo, hi = _bf16x2_to_f32(data[p, r])
                        a0 = a0 + w * lo
                        a1 = a1 + w * hi
                    word = _f32x2_to_bf16x2(a0 / wsum, a1 / wsum)
                    if n >= rows:
                        word = Int32(0)
                    if n < self.n_tot:
                        # K-major SW128 tile: row n at (n // 8) * 1024 + (n % 8) * 128 bytes, 16-byte chunk
                        # j // 4 of the row XOR (n % 8)
                        woff = (n // 8) * 256 + (n % 8) * 32 + (((lane // 4) ^ (n % 8)) * 4) + (lane % 4)
                        cute.make_tensor(sB_bytes + woff, cute.make_layout(1))[0] = word
            cute.arch.fence_view_async_shared()
            b_pipe.producer_commit(bst)
            if tidx == 0:
                self._ev(2)

        # ------------------------------------------------------------------ MMA warp
        if warp_idx == self.mma_warp:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            tAcc = cute.make_tensor(tmem_ptr, acc_fake.layout)[(None, None, None, 0)]
            acs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            acc_pipe.producer_acquire(acs)
            a_pipe.consumer_wait(cs)
            if cute.arch.lane_idx() == 0:
                self._ev(0, 1)
            b_pipe.consumer_wait(cs)
            if cute.arch.lane_idx() == 0:
                self._ev(1, 1)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                cute.gemm(tiled_mma, tAcc, tCrA[(None, None, kb, 0)], tCrB[(None, None, kb, 0)], tAcc)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            a_pipe.consumer_release(cs)
            b_pipe.consumer_release(cs)
            acc_pipe.producer_commit(acs)
            acs.advance()
            acc_pipe.producer_tail(acs)

        # ------------------------------------------------------------------ epilogue warps
        if warp_idx < len(self.epilogue_warp_id):
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, acc_fake.layout)
            c_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(self.epilogue_warp_id)))
            acs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            self.epilogue(tidx, warp_idx, tma_atom_c, tCtAcc_base, sC, tCgC, epi_tile, (0, 0, h), acs, acc_pipe,
                          c_pipeline)
            if tidx == 0:
                self._ev(3, 1)
            c_pipeline.producer_tail()
            if tidx == 0:
                self._ev(3)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

    @cute.jit
    def epilogue(self, epi_tidx, warp_idx, tma_atom_c, tCtAcc_base, sC, tCgC_base, epi_tile, tile_mnl,
                 acc_state, acc_pipeline, c_pipeline):
        """cutlass.utils.gemm.sm100.epilogue_tma_store for the one tile (TMA reduce-add)."""
        tCgC = transform_partitioned_tensor_layout(tCgC_base)
        tCtAcc = transform_partitioned_tensor_layout(tCtAcc_base)
        tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = epilogue_tmem_copy_and_partition(
            self, epi_tidx, tCtAcc, tCgC, epi_tile, False)
        tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
        tiled_copy_r2s, tRS_rC, tRS_sC = epilogue_smem_copy_and_partition(
            self, tiled_copy_t2r, tTR_rC, epi_tidx, sC)
        tCgC_epi = cute.flat_divide(tCgC, epi_tile)
        bSG_sC, bSG_gC_part = cpasync.tma_partition(
            tma_atom_c, 0, cute.make_layout(1), cute.group_modes(sC, 0, 2), cute.group_modes(tCgC_epi, 0, 2))
        sync_bar = pipeline.NamedBarrier(barrier_id=self.epilog_sync_bar_id,
                                         num_threads=32 * len(self.epilogue_warp_id))
        bSG_gC = bSG_gC_part[(None, None, None, *tile_mnl)]
        tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_state.index)]
        acc_pipeline.consumer_wait(acc_state)
        if epi_tidx == 0:
            self._ev(2, 1)
        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
        bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
        subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
        for subtile_idx in cutlass.range(subtile_cnt):
            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc)
            tRS_rC.store(tiled_copy_r2s.retile(tTR_rAcc).load())
            c_buffer = subtile_idx % self.num_c_stage
            cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
            cute.arch.fence_proxy("async.shared", space="cta")
            sync_bar.arrive_and_wait()
            if warp_idx == self.epilogue_warp_id[0]:
                cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])
                c_pipeline.producer_commit()
                c_pipeline.producer_acquire()
            sync_bar.arrive_and_wait()
        sync_bar.arrive_and_wait()
        with cute.arch.elect_one():
            acc_pipeline.consumer_release(acc_state)
