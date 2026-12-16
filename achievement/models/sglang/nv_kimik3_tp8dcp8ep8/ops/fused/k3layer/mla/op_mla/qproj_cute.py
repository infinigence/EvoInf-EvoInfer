"""The attention's FP8 query in one kernel: q_b GEMM + absorbed W_UK bmm + FP8 quantization (CuTe DSL, tcgen05).

    q   = qa @ w_q_b.T                      [N, 96 heads x (128 nope | 64 rope)]   (BF16 rounding, as SGLang)
    Q[:, h, :512] = fp8(bf16(q_nope_h @ w_kc[h]))      Q[:, h, 512:] = fp8(q_pe_h)

144 CTAs, 1-CTA MMAs (M = 128 weight rows, N = an n-tile of <= 192 activation rows, K = 64 per stage):

- CTA h < 96 ("nope"): acc = w_q_b[192 h : 192 h + 128] . qa^T over K = 1536; the epilogue warps round it to BF16
  and write it into shared memory as the B operand of the second GEMM; then four M-tiles of
  w_kc[h]^T (512 x 128, MN-major from global) . q_nope_h^T, each rounded BF16 -> FP8 into Q[:, h, 128 j : ...].
- CTA 96 + j ("rope"): the rope rows of heads 2 j and 2 j + 1 (two 64-row TMA boxes into one 128-row A tile),
  one GEMM, FP8 into Q[:, 2 j .. 2 j + 1, 512 : 576].

N > 192 runs as two n-tiles of <= 192 rows (the second pass re-reads the weight slice from L2).  Every output goes
through a shared-memory transpose (accumulator lanes are features, the FP8 rows of Q are contiguous along
features) and leaves as 16-byte stores.  The q tensor itself is never written.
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
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from . import trace_cute

F8 = cutlass.Float8E4M3FN
HEADS, NOPE, ROPE, QK = 96, 128, 64, 192
LATENT, KDIM = 512, 1536
K_BLK = 64
N_NOPE_CTAS, N_ROPE_CTAS = HEADS, HEADS // 2


class QProj:
    epilogue_warps = (0, 1, 2, 3)
    mma_warp = 4
    tma_warp = 5
    threads = 32 * 6

    def __init__(self, n_tile: int, stages: int = 3, use_pdl: bool = True, trace=(0, 0)):
        assert n_tile % 32 == 0 and n_tile <= 192
        self.n_tile = n_tile
        self.stages = stages
        self.use_pdl = use_pdl
        self.trace = trace
        self.k_tiles = KDIM // K_BLK                 # 24
        self.prewait = min(stages, self.k_tiles)

    # ------------------------------------------------------------------ host

    @cute.jit
    def __call__(self, mWqb: cute.Tensor, mQa: cute.Tensor, mWkc: cute.Tensor, mQf: cute.Tensor,
                 n_tiles: Int32, stream: cuda.CUstream):
        """mWqb: w_q_b as (192 rows of a head, 1536, 96 heads); mQa: qa as (N, 1536, 1); mWkc: w_kc as
        (512 c, 128 d, 96 heads) (c contiguous: MN-major A); mQf: Q flat FP8 [N * 96 * 576]."""
        bf = BFloat16
        n_tile = self.n_tile
        mma_qb = sm100_utils.make_trivial_tiled_mma(bf, OperandMajorMode.K, OperandMajorMode.K, Float32,
                                                    tcgen05.CtaGroup.ONE, (128, n_tile))
        mma_wuk = sm100_utils.make_trivial_tiled_mma(bf, OperandMajorMode.MN, OperandMajorMode.MN, Float32,
                                                     tcgen05.CtaGroup.ONE, (128, n_tile))
        tiler = (128, n_tile, K_BLK)
        a_layout = sm100_utils.make_smem_layout_a(mma_qb, tiler, bf, self.stages)
        b_layout = sm100_utils.make_smem_layout_b(mma_qb, tiler, bf, self.stages)
        aw_layout = sm100_utils.make_smem_layout_a(mma_wuk, tiler, bf, self.stages)
        bw_layout = sm100_utils.make_smem_layout_b(mma_wuk, (128, n_tile, NOPE), bf, 1)
        # half of an A tile (64 rows) for the rope boxes
        mma_half = sm100_utils.make_trivial_tiled_mma(bf, OperandMajorMode.K, OperandMajorMode.K, Float32,
                                                      tcgen05.CtaGroup.ONE, (64, n_tile))
        ah_layout = sm100_utils.make_smem_layout_a(mma_half, (64, n_tile, K_BLK), bf, 1)

        g2s = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        a_one = cute.slice_(a_layout, (None, None, None, 0))
        b_one = cute.slice_(b_layout, (None, None, None, 0))
        aw_one = cute.slice_(aw_layout, (None, None, None, 0))
        ah_one = cute.slice_(ah_layout, (None, None, None, 0))
        one = cute.make_layout((1, 1, 1, 1))
        tma_a, tma_a_t = cute.nvgpu.make_tiled_tma_atom_A(g2s, mWqb, a_one, tiler, mma_qb, one.shape)
        tma_ah, tma_ah_t = cute.nvgpu.make_tiled_tma_atom_A(g2s, mWqb, ah_one, (64, n_tile, K_BLK), mma_half,
                                                            one.shape)
        tma_b, tma_b_t = cute.nvgpu.make_tiled_tma_atom_B(g2s, mQa, b_one, tiler, mma_qb, one.shape)
        tma_aw, tma_aw_t = cute.nvgpu.make_tiled_tma_atom_A(g2s, mWkc, aw_one, tiler, mma_wuk, one.shape)
        a_bytes = cute.size_in_bytes(bf, a_one)
        b_bytes = cute.size_in_bytes(bf, b_one)

        @cute.struct
        class SharedStorage:
            ring_mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2 * 2]
            bw_mbar: cute.struct.MemRange[cutlass.Int64, 1 * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        self.kernel(mma_qb, mma_wuk, tma_a, tma_a_t, tma_ah, tma_ah_t, tma_b, tma_b_t, tma_aw, tma_aw_t, mQf,
                    a_layout, b_layout, aw_layout, bw_layout, ah_layout, a_bytes, b_bytes, n_tiles,
                    mQa.shape[0], SharedStorage).launch(
            grid=(N_NOPE_CTAS + N_ROPE_CTAS, 1, 1), block=(self.threads, 1, 1), stream=stream,
            use_pdl=self.use_pdl)

    # ---------------------------------------------------------------- kernel

    @cute.jit
    def _ev(self, ev: cutlass.Constexpr):
        if cutlass.const_expr(self.trace[0] != 0):
            bx, _, _ = cute.arch.block_idx()
            trace_cute.event(self.trace[0], self.trace[1], ev, bx)

    @cute.kernel
    def kernel(self, mma_qb: cute.TiledMma, mma_wuk: cute.TiledMma, tma_a: cute.CopyAtom, mA: cute.Tensor,
               tma_ah: cute.CopyAtom, mAh: cute.Tensor, tma_b: cute.CopyAtom, mB: cute.Tensor,
               tma_aw: cute.CopyAtom, mAw: cute.Tensor, mQf: cute.Tensor,
               a_layout: cute.ComposedLayout, b_layout: cute.ComposedLayout, aw_layout: cute.ComposedLayout,
               bw_layout: cute.ComposedLayout, ah_layout: cute.ComposedLayout, a_bytes: cutlass.Constexpr,
               b_bytes: cutlass.Constexpr, n_tiles: Int32, n_rows: Int32, SharedStorage: cutlass.Constexpr):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        is_rope = bidx >= N_NOPE_CTAS
        head = bidx                              # nope CTA's head
        rj = bidx - N_NOPE_CTAS                  # rope CTA's head pair
        n_tile = self.n_tile

        if warp_idx == self.tma_warp:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_ah)
            cpasync.prefetch_descriptor(tma_b)
            cpasync.prefetch_descriptor(tma_aw)

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = smem.allocate_tensor(element_type=BFloat16, layout=a_layout.outer, byte_alignment=1024,
                                  swizzle=a_layout.inner)
        sB = smem.allocate_tensor(element_type=BFloat16, layout=b_layout.outer, byte_alignment=1024,
                                  swizzle=b_layout.inner)
        sBw = smem.allocate_tensor(element_type=BFloat16, layout=bw_layout.outer, byte_alignment=1024,
                                   swizzle=bw_layout.inner)
        sT = smem.allocate_tensor(element_type=cutlass.Uint8, layout=cute.make_layout(n_tile * 128),
                                  byte_alignment=128)
        # the W_UK A tiles (MN-major) and the rope half tiles live in the A stages
        sAw = cute.make_tensor(cute.recast_ptr(sA.iterator, aw_layout.inner, dtype=BFloat16), aw_layout.outer)

        ring = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ring_mbar.data_ptr(), num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=a_bytes + b_bytes, cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)), defer_sync=True)
        accp = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(), num_stages=2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, len(self.epilogue_warps)),
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)), defer_sync=True)
        bwp = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.bw_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(self.epilogue_warps)),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)), defer_sync=True)
        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * 5)
        epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * len(self.epilogue_warps))
        tmem = utils.TmemAllocator(storage.tmem_holding_buf.ptr, barrier_for_retrieve=tmem_bar,
                                   allocator_warp_id=self.epilogue_warps[0], is_two_cta=False,
                                   two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        # global tiles: (bM, bK, RestM, RestK, RestL) / (bN, bK, RestN, RestK, RestL)
        tiler = (128, n_tile, K_BLK)
        gA = cute.local_tile(mA, cute.slice_(tiler, (None, 0, None)), (None, None, None))
        gAh = cute.local_tile(mAh, (64, K_BLK), (None, None, None))
        gB = cute.local_tile(mB, cute.slice_(tiler, (0, None, None)), (None, None, None))
        gAw = cute.local_tile(mAw, cute.slice_(tiler, (None, 0, None)), (None, None, None))
        thr = mma_qb.get_slice(0)
        thr_w = mma_wuk.get_slice(0)
        tAsA, tAgA = cpasync.tma_partition(tma_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                                           cute.group_modes(thr.partition_A(gA), 0, 3))
        tBsB, tBgB = cpasync.tma_partition(tma_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3),
                                           cute.group_modes(thr.partition_B(gB), 0, 3))
        tWsW, tWgW = cpasync.tma_partition(tma_aw, 0, cute.make_layout(1), cute.group_modes(sAw, 0, 3),
                                           cute.group_modes(thr_w.partition_A(gAw), 0, 3))
        # rope: two 64-row boxes per stage, into the two halves of the A tile
        half_bytes = 64 * K_BLK * 2

        tCrA = mma_qb.make_fragment_A(sA)
        tCrB = mma_qb.make_fragment_B(sB)
        tCrAw = mma_wuk.make_fragment_A(sAw)
        tCrBw = mma_wuk.make_fragment_B(sBw)
        acc_shape = mma_qb.partition_shape_C((128, n_tile))
        tAcc_fake = mma_qb.make_fragment_C(cute.append(acc_shape, 2))

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        # ---------------------------------------------------------------- TMA warp
        if warp_idx == self.tma_warp:
            if cute.arch.lane_idx() == 0:
                self._ev(0)
            st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            for nt in cutlass.range(n_tiles, unroll=1):
                # phase 1: weight rows (before the PDL wait for the first stages) + activation rows of n-tile nt
                for kt in cutlass.range(self.k_tiles, unroll=1):
                    ring.producer_acquire(st)
                    bar = ring.producer_get_barrier(st)
                    if is_rope:
                        for hh in cutlass.range_constexpr(2):
                            dst = cute.make_tensor(
                                cute.recast_ptr(sA[(None, None, None, st.index)].iterator + hh * (64 * K_BLK),
                                                ah_layout.inner, dtype=BFloat16),
                                cute.slice_(ah_layout.outer, (None, None, None, 0)))
                            tHs, tHg = cpasync.tma_partition(tma_ah, 0, cute.make_layout(1),
                                                             cute.group_modes(dst, 0, 3), cute.group_modes(gAh, 0, 2))
                            cute.copy(tma_ah, tHg[(None, 2, kt, 2 * rj + hh)], tHs, tma_bar_ptr=bar)
                    else:
                        cute.copy(tma_a, tAgA[(None, 0, kt, head)], tAsA[(None, st.index)], tma_bar_ptr=bar)
                    if nt > 0 or kt >= self.prewait:
                        cute.copy(tma_b, tBgB[(None, nt, kt, 0)], tBsB[(None, st.index)], tma_bar_ptr=bar)
                    st.advance()
                    if nt == 0 and kt == self.prewait - 1:
                        # the activation halves of the stages issued so far, after the wait on their producer
                        if cutlass.const_expr(self.use_pdl):
                            cute.arch.griddepcontrol_wait()
                        if cute.arch.lane_idx() == 0:
                            self._ev(1)
                        sd = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                        for i in cutlass.range_constexpr(self.prewait):
                            cute.copy(tma_b, tBgB[(None, 0, i, 0)], tBsB[(None, sd.index)],
                                      tma_bar_ptr=ring.producer_get_barrier(sd))
                            sd.advance()
                # phase 2 (nope CTAs): the four 128-column tiles of w_kc[head]^T, two k-blocks each
                if not is_rope:
                    for j in cutlass.range_constexpr(LATENT // 128):
                        for kb in cutlass.range_constexpr(NOPE // K_BLK):
                            ring.producer_acquire(st, expected_tx=a_bytes)
                            cute.copy(tma_aw, tWgW[(None, j, kb, head)], tWsW[(None, st.index)],
                                      tma_bar_ptr=ring.producer_get_barrier(st))
                            st.advance()
            ring.producer_tail(st)

        # ---------------------------------------------------------------- MMA warp
        if warp_idx == self.mma_warp:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            tAcc = cute.make_tensor(tmem_ptr, tAcc_fake.layout)
            cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            acs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
            bws = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            for nt in cutlass.range(n_tiles, unroll=1):
                accp.producer_acquire(acs)
                acc = tAcc[(None, None, None, acs.index)]
                mma_qb.set(tcgen05.Field.ACCUMULATE, False)
                for kt in cutlass.range(self.k_tiles, unroll=1):
                    ring.consumer_wait(cs)
                    for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                        cute.gemm(mma_qb, acc, tCrA[(None, None, kb, cs.index)], tCrB[(None, None, kb, cs.index)],
                                  acc)
                        mma_qb.set(tcgen05.Field.ACCUMULATE, True)
                    ring.consumer_release(cs)
                    cs.advance()
                accp.producer_commit(acs)
                acs.advance()
                if not is_rope:
                    bwp.consumer_wait(bws)
                    for j in cutlass.range_constexpr(LATENT // 128):
                        accp.producer_acquire(acs)
                        acc = tAcc[(None, None, None, acs.index)]
                        mma_wuk.set(tcgen05.Field.ACCUMULATE, False)
                        for kb in cutlass.range_constexpr(NOPE // K_BLK):
                            ring.consumer_wait(cs)
                            for kk in cutlass.range_constexpr(cute.size(tCrAw, mode=[2])):
                                cute.gemm(mma_wuk, acc, tCrAw[(None, None, kk, cs.index)],
                                          tCrBw[(None, None, kb * cute.size(tCrAw, mode=[2]) + kk, 0)], acc)
                                mma_wuk.set(tcgen05.Field.ACCUMULATE, True)
                            ring.consumer_release(cs)
                            cs.advance()
                        accp.producer_commit(acs)
                        acs.advance()
                    bwp.consumer_release(bws)
                    bws.advance()
            accp.producer_tail(acs)

        # ---------------------------------------------------------------- epilogue warps
        if warp_idx < self.mma_warp:
            tmem.allocate(512)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            tAcc = cute.make_tensor(tmem_ptr, tAcc_fake.layout)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            acs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
            bws = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            ld_atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
            cC = cute.make_identity_tensor((128, n_tile))
            for nt in cutlass.range(n_tiles, unroll=1):
                n0 = nt * n_tile
                # phase 1 result
                accp.consumer_wait(acs)
                acc = tAcc[(None, None, None, acs.index)][((None, None), 0, 0)]
                t2r = tcgen05.make_tmem_copy(ld_atom, acc)
                th = t2r.get_slice(tidx)
                tT = th.partition_S(acc)
                tc = th.partition_D(cC)
                r = cute.make_fragment_like(tc[None, None, 0], Float32)
                if is_rope:
                    for c in cutlass.range_constexpr(n_tile // 32):
                        cute.copy(t2r, tT[None, None, c], r)
                        self._stage_fp8(sT, r, tc[None, None, c])
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        accp.consumer_release(acs)
                    acs.advance()
                    epi_bar.arrive_and_wait()
                    self._flush_rope(sT, mQf, tidx, rj, n0, n_rows)
                    epi_bar.arrive_and_wait()
                else:
                    bwp.producer_acquire(bws)
                    for c in cutlass.range_constexpr(n_tile // 32):
                        cute.copy(t2r, tT[None, None, c], r)
                        crd = tc[None, None, c]
                        for i in cutlass.range_constexpr(cute.size(r)):
                            # B operand of W_UK: (n = activation row, k = nope feature)
                            d = crd[i][0]
                            n = crd[i][1]
                            sBw[((n, d % 16), 0, d // 16, 0)] = r[i].to(BFloat16)
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.fence_view_async_shared()
                    with cute.arch.elect_one():
                        accp.consumer_release(acs)
                    acs.advance()
                    bwp.producer_commit(bws)
                    bws.advance()
                    # phase 2 results: four 128-wide latent tiles
                    for j in cutlass.range_constexpr(LATENT // 128):
                        accp.consumer_wait(acs)
                        acc = tAcc[(None, None, None, acs.index)][((None, None), 0, 0)]
                        t2r = tcgen05.make_tmem_copy(ld_atom, acc)
                        th = t2r.get_slice(tidx)
                        tT = th.partition_S(acc)
                        for c in cutlass.range_constexpr(n_tile // 32):
                            cute.copy(t2r, tT[None, None, c], r)
                            self._stage_fp8(sT, r, tc[None, None, c])
                        cute.arch.fence_view_async_tmem_load()
                        with cute.arch.elect_one():
                            accp.consumer_release(acs)
                        acs.advance()
                        epi_bar.arrive_and_wait()
                        self._flush_nope(sT, mQf, tidx, head, j, n0, n_rows)
                        epi_bar.arrive_and_wait()
            if tidx == 0:
                self._ev(3)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

    # ------------------------------------------------------------- epilogue bits

    @cute.jit
    def _stage_fp8(self, sT, r, crd):
        """Accumulator values (feature f, row n) -> BF16 -> FP8 byte at sT[n * 128 + f]."""
        rb = cute.make_rmem_tensor(cute.make_layout(cute.size(r)), F8)
        for i in cutlass.range_constexpr(cute.size(r)):
            rb[i] = r[i].to(BFloat16).to(F8)
        rbu = cute.recast_tensor(rb, cutlass.Uint8)
        for i in cutlass.range_constexpr(cute.size(r)):
            sT[crd[i][1] * 128 + crd[i][0]] = rbu[i]

    @cute.jit
    def _flush_nope(self, sT, mQf, tidx, head, j, n0, n_rows):
        """sT rows (128 FP8 of latent tile j) -> Q[n0 + n, head, 128 j : 128 j + 128] as 16-byte stores."""
        segs = self.n_tile * 8
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F8, num_bits_per_copy=128)
        for k in cutlass.range_constexpr((segs + 127) // 128):
            s = tidx + k * 128
            n = s // 8
            q = s % 8
            if s < segs and n0 + n < n_rows:
                src = cute.make_tensor(cute.recast_ptr(sT.iterator + n * 128 + q * 16, dtype=F8).align(16),
                                       cute.make_layout(16))
                dst = cute.make_tensor(
                    (mQf.iterator + ((n0 + n) * HEADS + head) * (LATENT + ROPE) + j * 128 + q * 16).align(16),
                    cute.make_layout(16))
                cute.copy(atom, src, dst)

    @cute.jit
    def _flush_rope(self, sT, mQf, tidx, rj, n0, n_rows):
        """sT rows (64 FP8 rope of head 2 rj | 64 of head 2 rj + 1) -> Q[n0 + n, 2 rj + hh, 512 : 576]."""
        segs = self.n_tile * 8
        for k in cutlass.range_constexpr((segs + 127) // 128):
            s = tidx + k * 128
            n = s // 8
            q = s % 8
            hh = q // 4
            if s < segs and n0 + n < n_rows:
                src = cute.make_tensor(cute.recast_ptr(sT.iterator + n * 128 + q * 16, dtype=F8).align(16),
                                       cute.make_layout(16))
                dst = cute.make_tensor(
                    (mQf.iterator + ((n0 + n) * HEADS + 2 * rj + hh) * (LATENT + ROPE) + LATENT
                     + (q % 4) * 16).align(16), cute.make_layout(16))
                cute.copy(cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F8, num_bits_per_copy=128), src, dst)
