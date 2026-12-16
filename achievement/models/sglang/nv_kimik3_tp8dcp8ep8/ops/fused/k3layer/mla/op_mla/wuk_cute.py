"""The attention's FP8 query from the q_b output (CuTe DSL, tcgen05): the absorbed W_UK bmm and the q_pe cast.

    Q[t, h, :512]    = fp8(bf16(q[t, h, :128] @ w_kc[h]))       (SGLang: bmm to BF16, then the FP8 cast)
    Q[t, h, 512:576] = fp8(q[t, h, 128:192])

Tokens are the MMA M side (1-CTA M = 128 rows), the latent the N side (two halves of 256), K = the 128 nope
features in two 64-wide stages: item (h, m-tile, half) gives a 128 x 256 FP32 accumulator in TMEM (two
accumulators double-buffered) whose rows are contiguous 256-byte runs of Q, so the epilogue warps store them
straight from registers (thread = token row, 16-byte stores), no shared-memory transpose.  The half-0 item of
(h, m-tile) also casts that tile's q_pe.  A persistent grid of <= 148 CTAs walks the items (half fastest, so a
CTA's consecutive items share their q tile, which the second load reads from L2); the TMA warp runs ahead
across items and issues the first item's w_kc tiles before the PDL wait.
"""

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

F8 = cutlass.Float8E4M3FN
HEADS, NOPE, ROPE, QK, LATENT = 96, 128, 64, 192, 512
QROW = LATENT + ROPE                       # 576 FP8 per (token, head)
M_TILE, N_HALF, K_BLK = 128, 256, 64


@cute.jit
def _f32x4_to_e4m3x4(a, b, c, d):
    """fp8(bf16(x)) of four FP32 (RNE to BF16, then RN + satfinite to E4M3: the reference's double rounding) packed
    into one word, ``a`` in the low byte: two packed BF16 conversions, exact unpacks, two packed FP8 conversions
    (the DSL's vector .to(BFloat16) lowers to one scalar F2F per element)."""
    return cute.arch.inline_ptx(
        "{ .reg .b32 t0, t1, l0, h0, l1, h1; .reg .b16 e0, e1;"
        " cvt.rn.bf16x2.f32 t0, {$r1}, {$r0}; cvt.rn.bf16x2.f32 t1, {$r3}, {$r2};"
        " shl.b32 l0, t0, 16; and.b32 h0, t0, 0xffff0000; shl.b32 l1, t1, 16; and.b32 h1, t1, 0xffff0000;"
        " cvt.rn.satfinite.e4m3x2.f32 e0, h0, l0; cvt.rn.satfinite.e4m3x2.f32 e1, h1, l1;"
        " mov.b32 {$w0}, {e0, e1}; }",
        write_only_types=[Int32], read_only_args=[a, b, c, d])


class WukGemm:
    # two epilogue warpgroups: warpgroup g stores latent columns 128 g .. 128 g + 127 of each 256-wide half
    epilogue_warps = (0, 1, 2, 3, 4, 5, 6, 7)
    mma_warp = 8
    tma_warp = 9
    threads = 32 * 10

    def __init__(self, stages: int = 3, max_ctas: int = 148, use_pdl: bool = True, trace=(0, 0), iket=False,
                 reset_bar: bool = False, sched: str = "snake", late_trigger: bool = False):
        # late_trigger: trigger the dependents after the PDL wait (see the TMA warp), not at entry
        self.late_trigger = late_trigger
        # item order: "rr" CTA b takes items b, b + G, ... (item = (h, m-tile, half), m-tile within head); "snake"
        # the full m-tiles' items first, then the last (partial) m-tile's, dealt to the CTAs in boustrophedon order
        # (round r: CTA b takes slot r G + b, or r G + G - 1 - b for odd r) -- with "rr" at N = 160 the CTAs that
        # get three full items end ~2 us after those that get three 32-row items
        self.sched = sched
        # reset_bar: zero mBar[0] after the PDL wait (qbnorm_cute's "red" grid barrier counter: the previous
        # grid's pollers have all passed once it is complete)
        self.reset_bar = reset_bar
        self.iket = iket
        self.stages = stages
        self.max_ctas = max_ctas
        self.use_pdl = use_pdl
        self.trace = trace
        self.k_blocks = NOPE // K_BLK      # 2

    @cute.jit
    def __call__(self, mA: cute.Tensor, mB: cute.Tensor, mQ: cute.Tensor, mQf: cute.Tensor, n_rows: Int32,
                 mBar: cute.Tensor, stream: cuda.CUstream):
        """mA: q_nope as (t, d, h) (K-major); mB: w_kc as (c, d, h) (c contiguous: MN-major B); mQ: q flat BF16
        [t * 18432]; mQf: Q flat FP8 [t * 96 * 576]."""
        bf = BFloat16
        tiled_mma = sm100_utils.make_trivial_tiled_mma(bf, OperandMajorMode.K, OperandMajorMode.MN, Float32,
                                                       tcgen05.CtaGroup.ONE, (M_TILE, N_HALF))
        tiler = (M_TILE, N_HALF, K_BLK)
        a_layout = sm100_utils.make_smem_layout_a(tiled_mma, tiler, bf, self.stages)
        b_layout = sm100_utils.make_smem_layout_b(tiled_mma, tiler, bf, self.stages)
        g2s = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        one = cute.make_layout((1, 1, 1, 1))
        a_one = cute.slice_(a_layout, (None, None, None, 0))
        b_one = cute.slice_(b_layout, (None, None, None, 0))
        tma_a, tma_a_t = cute.nvgpu.make_tiled_tma_atom_A(g2s, mA, a_one, tiler, tiled_mma, one.shape)
        tma_b, tma_b_t = cute.nvgpu.make_tiled_tma_atom_B(g2s, mB, b_one, tiler, tiled_mma, one.shape)
        tx = cute.size_in_bytes(bf, a_one) + cute.size_in_bytes(bf, b_one)
        b_bytes = cute.size_in_bytes(bf, b_one)

        m_tiles = (n_rows + M_TILE - 1) // M_TILE
        n_items = HEADS * m_tiles * 2
        ctas = cutlass.min(n_items, self.max_ctas)

        @cute.struct
        class SharedStorage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2 * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        self.kernel(tiled_mma, tma_a, tma_a_t, tma_b, tma_b_t, mQ, mQf, a_layout, b_layout, tx, b_bytes, n_rows,
                    m_tiles, n_items, mBar, SharedStorage).launch(
            grid=(ctas, 1, 1), block=(self.threads, 1, 1), stream=stream, use_pdl=self.use_pdl)

    def _push(self, name):
        if cutlass.const_expr(self.iket):
            from cutlass.cute.experimental import iket
            iket.range_push(name)

    def _pop(self):
        if cutlass.const_expr(self.iket):
            from cutlass.cute.experimental import iket
            iket.range_pop()

    @cute.jit
    def _ev(self, ev: cutlass.Constexpr):
        if cutlass.const_expr(self.trace[0] != 0):
            bx, _, _ = cute.arch.block_idx()
            trace_cute.event(self.trace[0], self.trace[1], ev, bx)

    @cute.jit
    def _slot(self, r, bidx, gdx):
        """This CTA's r-th item slot."""
        if cutlass.const_expr(self.sched == "rr"):
            return bidx + r * gdx
        b = bidx
        if r % 2 == 1:
            b = gdx - 1 - bidx
        return r * gdx + b

    @cute.jit
    def _decode(self, slot, m_tiles):
        """(head, m-tile, half) of an item slot."""
        if cutlass.const_expr(self.sched == "rr"):
            return slot // (m_tiles * 2), (slot // 2) % m_tiles, slot % 2
        mf = cutlass.max(m_tiles - 1, 1)
        n_full = HEADS * 2 * (m_tiles - 1)
        h = slot // (mf * 2)
        mt = (slot // 2) % mf
        if slot >= n_full:
            h = (slot - n_full) // 2
            mt = m_tiles - 1
        return h, mt, slot % 2

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_a: cute.CopyAtom, mA: cute.Tensor, tma_b: cute.CopyAtom,
               mB: cute.Tensor, mQ: cute.Tensor, mQf: cute.Tensor, a_layout: cute.ComposedLayout,
               b_layout: cute.ComposedLayout, tx: cutlass.Constexpr, b_bytes: cutlass.Constexpr, n_rows: Int32,
               m_tiles: Int32, n_items: Int32, mBar: cute.Tensor, SharedStorage: cutlass.Constexpr):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdx, _, _ = cute.arch.grid_dim()

        if warp_idx == self.tma_warp:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_b)

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = smem.allocate_tensor(element_type=BFloat16, layout=a_layout.outer, byte_alignment=1024,
                                  swizzle=a_layout.inner)
        sB = smem.allocate_tensor(element_type=BFloat16, layout=b_layout.outer, byte_alignment=1024,
                                  swizzle=b_layout.inner)
        # epilogue staging: per warpgroup 128 rows x 128 bytes, 16-byte chunk j of row r at chunk j ^ (r % 8)
        sStage = smem.allocate_tensor(element_type=F8, layout=cute.make_layout(2 * M_TILE * 128), byte_alignment=1024)
        local = cute.make_layout((1, 1, 1, 1))
        ab = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar.data_ptr(), num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=tx, cta_layout_vmnk=local, defer_sync=True)
        accp = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(), num_stages=2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(self.epilogue_warps)),
            cta_layout_vmnk=local, defer_sync=True)
        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * (len(self.epilogue_warps) + 1))
        tmem = utils.TmemAllocator(storage.tmem_holding_buf.ptr, barrier_for_retrieve=tmem_bar,
                                   allocator_warp_id=self.epilogue_warps[0], is_two_cta=False,
                                   two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if cutlass.const_expr(self.use_pdl and not self.late_trigger):
            cute.arch.griddepcontrol_launch_dependents()

        tiler = (M_TILE, N_HALF, K_BLK)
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
        acc_fake = tiled_mma.make_fragment_C(cute.append(tiled_mma.partition_shape_C((M_TILE, N_HALF)), 2))

        # ------------------------------------------------------------------ TMA warp
        if warp_idx == self.tma_warp:
            if cute.arch.lane_idx() == 0:
                self._ev(0)
            st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            # the first item's w_kc tiles before the PDL wait (the weights do not depend on it)
            item = self._slot(0, bidx, gdx)
            if item < n_items:
                h, mt, half = self._decode(item, m_tiles)
                for kb in cutlass.range_constexpr(self.k_blocks):
                    ab.producer_acquire(st)
                    cute.copy(tma_b, tBgB[(None, half, kb, h)], tBsB[(None, st.index)],
                              tma_bar_ptr=ab.producer_get_barrier(st))
                    st.advance()
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(self.late_trigger):
                    # late_trigger: the dependents launch only after every CTA passed this wait, i.e. after q_b
                    # (and transitively every earlier kernel) completed: the attention may then read anything but
                    # this kernel's output before its own wait
                    cute.arch.griddepcontrol_launch_dependents()
            if cute.arch.lane_idx() == 0:
                self._ev(1)
            if item < n_items:
                h, mt, half = self._decode(item, m_tiles)
                sa = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                for kb in cutlass.range_constexpr(self.k_blocks):
                    cute.copy(tma_a, tAgA[(None, mt, kb, h)], tAsA[(None, sa.index)],
                              tma_bar_ptr=ab.producer_get_barrier(sa))
                    sa.advance()
            it = Int32(1)
            item = self._slot(it, bidx, gdx)
            while item < n_items:
                h, mt, half = self._decode(item, m_tiles)
                for kb in cutlass.range_constexpr(self.k_blocks):
                    self._push("t_acq")
                    ab.producer_acquire(st)
                    self._pop()
                    bar = ab.producer_get_barrier(st)
                    cute.copy(tma_a, tAgA[(None, mt, kb, h)], tAsA[(None, st.index)], tma_bar_ptr=bar)
                    cute.copy(tma_b, tBgB[(None, half, kb, h)], tBsB[(None, st.index)], tma_bar_ptr=bar)
                    st.advance()
                it = it + 1
                item = self._slot(it, bidx, gdx)
            ab.producer_tail(st)

        # ------------------------------------------------------------------ MMA warp
        if warp_idx == self.mma_warp:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            tAcc = cute.make_tensor(tmem_ptr, acc_fake.layout)
            cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            acs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
            it = Int32(0)
            item = self._slot(it, bidx, gdx)
            while item < n_items:
                self._push("m_accacq")
                accp.producer_acquire(acs)
                self._pop()
                acc = tAcc[(None, None, None, acs.index)]
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kb in cutlass.range_constexpr(self.k_blocks):
                    self._push("m_abwait")
                    ab.consumer_wait(cs)
                    self._pop()
                    for kk in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                        cute.gemm(tiled_mma, acc, tCrA[(None, None, kk, cs.index)], tCrB[(None, None, kk, cs.index)],
                                  acc)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    ab.consumer_release(cs)
                    cs.advance()
                accp.producer_commit(acs)
                acs.advance()
                it = it + 1
                item = self._slot(it, bidx, gdx)
            if cute.arch.lane_idx() == 0:
                self._ev(2)
            accp.producer_tail(acs)

        # ------------------------------------------------------------------ epilogue warps
        if warp_idx < self.mma_warp:
            tmem.allocate(512)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            tAcc = cute.make_tensor(tmem_ptr, acc_fake.layout)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.reset_bar):
                bx0, _, _ = cute.arch.block_idx()
                if bx0 == 0:
                    if tidx == 0:
                        mBar[0] = cutlass.Int64(0)
            wg = warp_idx // 4
            ti = tidx % 128                       # TMEM lane = token row of the tile
            acs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
            ld_atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
            st_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F8, num_bits_per_copy=128)
            st_atom32 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Int32, num_bits_per_copy=128)
            ld16 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
            cC = cute.flat_divide(cute.make_identity_tensor((M_TILE, N_HALF)), (M_TILE, 32))
            n_chunks = N_HALF // 32 // 2          # per warpgroup
            it = Int32(0)
            item = self._slot(it, bidx, gdx)
            while item < n_items:
                h, mt, half = self._decode(item, m_tiles)
                t = mt * M_TILE + ti
                t_ld = cutlass.min(t, n_rows - 1)        # rows past n_rows load a valid row, are never stored
                # q_pe (half-0 items, warpgroup 1): the global load goes out before the accumulator wait
                pe = cute.make_rmem_tensor(cute.make_layout((8, 4), stride=(1, 8)), BFloat16)
                do_pe = half == 0 and wg == 1
                if do_pe:
                    src = cute.make_tensor((mQ.iterator + t_ld * (HEADS * QK) + h * QK + NOPE).align(16),
                                           cute.make_layout((8, 4), stride=(1, 8)))
                    cute.copy(ld16, src, pe)
                pe2 = cute.make_rmem_tensor(cute.make_layout((8, 4), stride=(1, 8)), BFloat16)
                if do_pe:
                    src = cute.make_tensor((mQ.iterator + t_ld * (HEADS * QK) + h * QK + NOPE + 32).align(16),
                                           cute.make_layout((8, 4), stride=(1, 8)))
                    cute.copy(ld16, src, pe2)
                self._push("e_accwait")
                accp.consumer_wait(acs)
                self._pop()
                self._push("e_tile")
                acc = tAcc[(None, None, None, acs.index)][((None, None), 0, 0)]
                acc_c = cute.flat_divide(acc, (M_TILE, 32))
                t2r = tcgen05.make_tmem_copy(ld_atom, acc_c[(None, None, 0, 0)])
                th = t2r.get_slice(ti)
                ra = cute.make_fragment_like(th.partition_D(cC[(None, None, 0, 0)]), Float32)
                rb = cute.make_fragment_like(th.partition_D(cC[(None, None, 0, 0)]), Float32)
                cute.copy(t2r, th.partition_S(acc_c[(None, None, 0, wg * n_chunks)]), ra)
                stage = sStage.iterator + wg * (M_TILE * 128)
                for c in cutlass.range_constexpr(n_chunks):
                    j = wg * n_chunks + c
                    if cutlass.const_expr(c + 1 < n_chunks):
                        if cutlass.const_expr(c % 2 == 0):
                            cute.copy(t2r, th.partition_S(acc_c[(None, None, 0, j + 1)]), rb)
                        else:
                            cute.copy(t2r, th.partition_S(acc_c[(None, None, 0, j + 1)]), ra)
                    r = ra if cutlass.const_expr(c % 2 == 0) else rb
                    q8 = cute.make_rmem_tensor(cute.make_layout((4, 2), stride=(1, 4)), Int32)
                    for k in cutlass.range_constexpr(8):
                        q8[k % 4, k // 4] = _f32x4_to_e4m3x4(r[4 * k], r[4 * k + 1], r[4 * k + 2], r[4 * k + 3])
                    # this thread's row ti, 16-byte chunks 2 c and 2 c + 1 of the warpgroup's 128 columns
                    for u in cutlass.range_constexpr(2):
                        ch = (2 * c + u) ^ (ti % 8)
                        dst = cute.make_tensor(cute.recast_ptr((stage + ti * 128 + ch * 16).align(16), dtype=Int32),
                                               cute.make_layout(4))
                        cute.copy(st_atom32, q8[None, u], dst)
                cute.arch.fence_view_async_tmem_load()
                accp.consumer_release(acs)
                acs.advance()
                wg_bar = pipeline.NamedBarrier(barrier_id=2 + wg, num_threads=128)
                wg_bar.arrive_and_wait()
                # coalesced: a warp writes 4 rows x 128 bytes per instruction
                for k in cutlass.range_constexpr(8):
                    lid = k * 128 + ti
                    row = lid // 8
                    ch = lid % 8
                    tr = mt * M_TILE + row
                    if tr < n_rows:
                        s_src = cute.make_tensor((stage + row * 128 + (ch ^ (row % 8)) * 16).align(16),
                                                 cute.make_layout(16))
                        v = cute.make_rmem_tensor(cute.make_layout(16), F8)
                        cute.copy(st_atom, s_src, v)
                        g_dst = cute.make_tensor(
                            (mQf.iterator + (tr * HEADS + h) * QROW + half * N_HALF + wg * 128 + ch * 16).align(16),
                            cute.make_layout(16))
                        cute.copy(st_atom, v, g_dst)
                wg_bar.arrive_and_wait()
                self._pop()
                if do_pe:
                    # q_pe of this tile: row t's 64 BF16 -> 64 FP8 at Q[t, h, 512:576] (4 x 16 B per row)
                    p8 = cute.make_rmem_tensor(cute.make_layout((16, 2), stride=(1, 16)), F8)
                    p8b = cute.make_rmem_tensor(cute.make_layout((16, 2), stride=(1, 16)), F8)
                    p8.store(pe.load().to(F8))
                    p8b.store(pe2.load().to(F8))
                    for u in cutlass.range_constexpr(2):
                        ch = u ^ (ti % 4)
                        cute.copy(st_atom, p8[None, u], cute.make_tensor((stage + ti * 64 + ch * 16).align(16),
                                                                         cute.make_layout(16)))
                    for u in cutlass.range_constexpr(2):
                        ch = (2 + u) ^ (ti % 4)
                        cute.copy(st_atom, p8b[None, u], cute.make_tensor((stage + ti * 64 + ch * 16).align(16),
                                                                          cute.make_layout(16)))
                if half == 0 and wg == 1:
                    wg_bar.arrive_and_wait()
                    for k in cutlass.range_constexpr(4):
                        lid = k * 128 + ti
                        row = lid // 4
                        ch = lid % 4
                        tr = mt * M_TILE + row
                        if tr < n_rows:
                            p_src = cute.make_tensor((stage + row * 64 + (ch ^ (row % 4)) * 16).align(16),
                                                     cute.make_layout(16))
                            pv = cute.make_rmem_tensor(cute.make_layout(16), F8)
                            cute.copy(st_atom, p_src, pv)
                            p_dst = cute.make_tensor(
                                (mQf.iterator + (tr * HEADS + h) * QROW + LATENT + ch * 16).align(16),
                                cute.make_layout(16))
                            cute.copy(st_atom, pv, p_dst)
                    wg_bar.arrive_and_wait()
                it = it + 1
                item = self._slot(it, bidx, gdx)
            if tidx == 0:
                self._ev(3)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
