"""The q_b GEMM with NormKV folded into its prologue (CuTe DSL, tcgen05): one launch instead of NormKV -> q_b.

    lat (FP32, qkv_a's split-K sum) -> BF16 -> RMSNorm(q_a) * w (BF16 qa, the GEMM's B operand), RMSNorm(kv_a) *
    w and k_rope -> FP8 -> this rank's KV row, lat re-zeroed            (elem_cute.NormKV's row work, verbatim)
    q = qa @ w_q_b.T                                                     (gemm_cute.SkinnyGemm)

The GEMM's CTAs (one per SM) are resident while qkv_a drains (PDL) and put their first weight tiles in flight
before the PDL wait, as before.  After the wait their four epilogue warps -- idle until the accumulator is
ready -- normalize rows c, c + G, ... (G = the GEMM CTAs), then arrive on a grid-wide counter; the TMA warp
issues its first qa tiles only once every GEMM CTA has arrived.  The counter (Int64, zeroed once, never reset)
grows by exactly G per launch: a CTA whose arrival returned ``old`` waits for (old // G + 1) G.  The barrier
requires all G CTAs to be
co-resident: G <= 146 CTAs of one per SM on 148 SMs, nothing else in flight on another stream (the engine runs
the layer's kernels on one stream), and the next kernel cannot take an SM before every CTA of this grid has
started (it launches only after all of them executed griddepcontrol.launch_dependents).
One extra cluster (CTAs G, G + 1) builds the attention's schedule tables (attn_cute.build_schedule, 128 threads
on a named barrier), off the critical path, as NormKV's extra CTA did."""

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

from . import gemm_cute
from . import trace_cute
from .elem_cute import F8, _atom, _ld, _st, _vec

Q, KV, R = 1536, 512, 64
W = Q + KV + R                 # 2112: a lat row
NORM_BAR = 3                   # named barrier of the four epilogue warps' norm phase
SCHED_BAR = 4                  # named barrier of the schedule builder (threads 0 .. 127 of CTA G)
TGT_BAR = 5                    # epilogue warps (arrive) -> TMA warp (sync): the grid barrier's target is in smem


class QbNormGemm(gemm_cute.SkinnyGemm):
    def __init__(self, n_tot: int, sched, max_rows: int = 384, m_rows: int = 18432, poll_lane0: bool = True,
                 zero_lat: bool = True, sleep_ns: int = 0, arrive: str = "rel", bar_kind: str = "atomic",
                 cp_rank: int = 0, **kw):
        super().__init__(n_tot, a_major_mn=False, c_dtype=cutlass.BFloat16, reduce=False, **kw)
        self.sched = sched
        self.cp_rank = cp_rank          # this DCP rank (compile-time): see elem_cute.NormKV
        self.poll_lane0 = poll_lane0
        self.zero_lat = zero_lat
        self.sleep_ns = sleep_ns        # the barrier poll's back-off (0: spin)
        # the arrival: "rel" atom.release (orders the CTA's qa stores: they precede it through the named barrier,
        # and a release is cumulative); "acqrel" atom.acq_rel; "fence" fence.acq_rel.gpu + atom.acq_rel
        self.arrive = arrive
        # "atomic": one Int64 counter (mBar[0]); "flags": CTA c bumps its own epoch word mBar[16 (c + 1)] (one
        # 128-byte line each) with a release store, every poller checks all G words (no same-address atomics);
        # "red": mBar[0] counts this launch's arrivals (red.release, no return value), the pollers wait for G,
        # and the next kernel (WukGemm, reset_bar) zeroes it after its PDL wait (every poller has passed then)
        self.bar_kind = bar_kind
        # rows normalized per GEMM CTA (static: the norm phase keeps all of a CTA's rows in registers)
        self.gemm_ctas = 2 * ((m_rows + 2 * self.cta_m - 1) // (2 * self.cta_m))
        self.rows_max = (max_rows + self.gemm_ctas - 1) // self.gemm_ctas

    @cute.jit
    def __call__(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mLat: cute.Tensor, mQa: cute.Tensor,
                 mWq: cute.Tensor, mWkv: cute.Tensor, mLoc: cute.Tensor, mPool: cute.Tensor, eps: Float32,
                 mSeqLens: cute.Tensor, mCausal: cute.Tensor, mKb: cute.Tensor, mNpg: cute.Tensor,
                 mReqCum: cute.Tensor, mReqI0: cute.Tensor, mReqNsp: cute.Tensor, mReqSlot: cute.Tensor,
                 mBounds: cute.Tensor, mFirstReq: cute.Tensor, mRedList: cute.Tensor, mFirstPage: cute.Tensor,
                 mBar: cute.Tensor, mPT: cute.Tensor, stream: cuda.CUstream):
        ab = cutlass.BFloat16
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab, self.a_major, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.TWO,
            (2 * self.cta_m, self.n_blk))
        mma_tiler = (2 * self.cta_m, self.n_tot, self.k_blk)
        cluster_shape_mnk = (2, 1, 1)
        cta_layout_vmnk = cute.tiled_divide(cute.make_layout(cluster_shape_mnk), (tiled_mma.thr_id.shape,))

        a_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler, ab, self.stages)
        b_smem_layout = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler, ab, self.stages)
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, 1), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((2, 1), tiled_mma.thr_id)
        a_one = cute.slice_(a_smem_layout, (None, None, None, 0))
        b_one = cute.slice_(b_smem_layout, (None, None, None, 0))
        tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mA, a_one, mma_tiler, tiled_mma, cta_layout_vmnk.shape)
        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mB, b_one, mma_tiler, tiled_mma, cta_layout_vmnk.shape)
        tx_bytes = (cute.size_in_bytes(ab, a_one) + cute.size_in_bytes(ab, b_one)) * 2

        self.c_layout = utils.LayoutEnum.from_tensor(mC)
        epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk, True, self.c_layout, self.c_dtype)
        sub_bytes = cute.size(epi_tile[0]) * cute.size(epi_tile[1]) * (self.c_dtype.width // 8)
        n_sub = (self.cta_m // cute.size(epi_tile[0])) * (self.n_tot // cute.size(epi_tile[1]))
        self.num_c_stage = max(1, min(n_sub, self.ab_bytes // sub_bytes))
        c_smem_layout = sm100_utils.make_smem_layout_epi(self.c_dtype, self.c_layout, epi_tile,
                                                         self.num_c_stage)
        tma_atom_c, tma_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), mC, cute.select(c_smem_layout, mode=[0, 1]), epi_tile)

        m_pairs = (mA.shape[0] + 2 * self.cta_m - 1) // (2 * self.cta_m)
        acc_fake = tiled_mma.make_fragment_C(cute.append(tiled_mma.partition_shape_C(mma_tiler[:2]), 1))
        self.tmem_cols = utils.get_num_tmem_alloc_cols(acc_fake, arch="sm_100")

        @cute.struct
        class SharedStorage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            red: cute.struct.MemRange[cutlass.Float32, 8 * self.rows_max]
            target: cute.struct.MemRange[cutlass.Int64, 1]

        self.kernel(tiled_mma, tma_atom_a, tma_a, tma_atom_b, tma_b, tma_atom_c, tma_c,
                    a_smem_layout, b_smem_layout, c_smem_layout, epi_tile, cta_layout_vmnk, tx_bytes,
                    mLat, mQa, mWq, mWkv, mLoc, mPool, eps, mSeqLens, mCausal, mKb, mNpg, mReqCum, mReqI0,
                    mReqNsp, mReqSlot, mBounds, mFirstReq, mRedList, mFirstPage, mBar, mPT, SharedStorage).launch(
            grid=(2 * m_pairs + 2, 1, 1),
            block=(self.threads, 1, 1),
            cluster=cluster_shape_mnk,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _evn(self, ev: cutlass.Constexpr):
        """trace_cute event ``ev`` of the norm phase (slot QBN_NORM), from the calling thread."""
        if cutlass.const_expr(self.trace[0] != 0):
            bx, _, _ = cute.arch.block_idx()
            trace_cute.event(self.trace[0], trace_cute.QBN_NORM, ev, bx)

    @cute.jit
    def _norm_rows(self, tid, bidx, G, mLat, mQa, eps, red, wq, wk, rk8, rr8):
        """NormKV's row work for rows bidx + j G (j < rows_max) by 128 threads, up to the qa stores: all rows'
        loads in flight first, one barrier for every row's sums.  Same element ownership and reduction order
        as NormKV.  The KV row bytes go to rk8 / rr8 (stored by _late_rows, after the grid arrival)."""
        rows = mLat.shape[0] // W
        RM = self.rows_max
        rq = cute.make_rmem_tensor(cute.make_layout((4, 3, RM), stride=(1, 4, 12)), Float32)
        rk = cute.make_rmem_tensor(cute.make_layout((4, RM), stride=(1, 4)), Float32)
        rr = cute.make_rmem_tensor(cute.make_layout((4, RM), stride=(1, 4)), Float32)
        for j in cutlass.range_constexpr(RM):
            t = bidx + j * G
            if t < rows:
                base = mLat.iterator + t * W
                for c in cutlass.range_constexpr(3):
                    cute.copy(_atom(Float32, 128), _vec(base + tid * 4 + c * 512, 4, 16), rq[None, c, j])
                cute.copy(_atom(Float32, 128), _vec(base + Q + tid * 4, 4, 16), rk[None, j])
                cute.copy(_atom(Float32, 128), _vec(base + Q + KV + (tid % 16) * 4, 4, 16), rr[None, j])
        warp = tid // 32
        for j in cutlass.range_constexpr(RM):
            t = bidx + j * G
            if t < rows:
                sq = Float32(0.0)
                for i in cutlass.range_constexpr(12):
                    v = rq[i % 4, i // 4, j].to(BFloat16).to(Float32)
                    rq[i % 4, i // 4, j] = v
                    sq = sq + v * v
                sk = Float32(0.0)
                for i in cutlass.range_constexpr(4):
                    v = rk[i, j].to(BFloat16).to(Float32)
                    rk[i, j] = v
                    sk = sk + v * v
                sq = cute.arch.warp_reduction(sq, lambda a, b: a + b)
                sk = cute.arch.warp_reduction(sk, lambda a, b: a + b)
                if tid % 32 == 0:
                    red[8 * j + warp] = sq
                    red[8 * j + 4 + warp] = sk
        cute.arch.barrier(barrier_id=NORM_BAR, number_of_threads=128)
        for j in cutlass.range_constexpr(RM):
            t = bidx + j * G
            if t < rows:
                sq = red[8 * j + 0] + red[8 * j + 1] + red[8 * j + 2] + red[8 * j + 3]
                sk = red[8 * j + 4] + red[8 * j + 5] + red[8 * j + 6] + red[8 * j + 7]
                rstd_q = cute.math.rsqrt(sq / Float32(Q) + eps)
                rstd_k = cute.math.rsqrt(sk / Float32(KV) + eps)
                oq = cute.make_rmem_tensor(cute.make_layout((4, 3), stride=(1, 4)), BFloat16)
                for i in cutlass.range_constexpr(12):
                    oq[i] = (rq[i % 4, i // 4, j] * rstd_q * wq[i].to(Float32)).to(BFloat16)
                for c in cutlass.range_constexpr(3):
                    _st(oq[None, c], mQa.iterator + t * Q + tid * 4 + c * 512, 4, 64)
                for i in cutlass.range_constexpr(4):
                    rk8[i, j] = (rk[i, j] * rstd_k * wk[i].to(Float32)).to(BFloat16).to(F8)
                    rr8[i, j] = rr[i, j].to(BFloat16).to(F8)

    @cute.jit
    def _late_rows(self, tid, bidx, G, mLat, mLoc, mPool, rk8, rr8):
        """The norm phase's stores no other CTA of this grid reads: this rank's KV rows (the attention's) and
        the re-zeroed lat rows (the next call's qkv_a), after the grid arrival."""
        rows = mLat.shape[0] // W
        zero = cute.make_rmem_tensor(cute.make_layout((4, 1), stride=(1, 4)), Float32)
        zero.fill(0.0)
        for j in cutlass.range_constexpr(self.rows_max):
            t = bidx + j * G
            if t < rows:
                loc = mLoc[t]
                if loc % 8 == self.cp_rank and loc != 0:
                    prow = mPool.iterator + (loc // 8) * 576
                    _st(rk8[None, j], prow + tid * 4, 4, 32)
                    if tid < 16:
                        _st(rr8[None, j], prow + 512 + tid * 4, 4, 32)
                if cutlass.const_expr(self.zero_lat):
                    base = mLat.iterator + t * W
                    for c in cutlass.range_constexpr(3):
                        _st(zero, base + tid * 4 + c * 512, 4, 128)
                    _st(zero, base + Q + tid * 4, 4, 128)
                    if tid < 16:
                        _st(zero, base + Q + KV + tid * 4, 4, 128)

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_atom_a: cute.CopyAtom, mA: cute.Tensor,
               tma_atom_b: cute.CopyAtom, mB: cute.Tensor, tma_atom_c: cute.CopyAtom, mC: cute.Tensor,
               a_smem_layout: cute.ComposedLayout, b_smem_layout: cute.ComposedLayout,
               c_smem_layout: cute.ComposedLayout, epi_tile: cute.Tile,
               cta_layout_vmnk: cute.Layout, tx_bytes: cutlass.Constexpr,
               mLat: cute.Tensor, mQa: cute.Tensor, mWq: cute.Tensor, mWkv: cute.Tensor, mLoc: cute.Tensor,
               mPool: cute.Tensor, eps: Float32, mSeqLens: cute.Tensor, mCausal: cute.Tensor,
               mKb: cute.Tensor, mNpg: cute.Tensor, mReqCum: cute.Tensor, mReqI0: cute.Tensor,
               mReqNsp: cute.Tensor, mReqSlot: cute.Tensor, mBounds: cute.Tensor, mFirstReq: cute.Tensor,
               mRedList: cute.Tensor, mFirstPage: cute.Tensor, mBar: cute.Tensor, mPT: cute.Tensor,
               SharedStorage: cutlass.Constexpr):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        G = gdim - 2                      # the GEMM's CTAs; G and G + 1 are the schedule cluster

        if bidx >= G:
            # ------------------------------------------------------------------ schedule cluster
            # The tables' previous readers (the last call's attention) completed before this grid could
            # launch: every kernel in between waited on its predecessor.
            cute.arch.griddepcontrol_launch_dependents()
            if bidx == G:
                if tidx < 128:
                    self.sched.build_schedule(tidx, mSeqLens, mCausal, mKb, mNpg, mReqCum, mReqI0, mReqNsp,
                                              mReqSlot, mBounds, mFirstReq, Int32(self.cp_rank), mSeqLens.shape[0],
                                              mRedList, sync_bar=SCHED_BAR, mPT=mPT, mFirstPage=mFirstPage)
                    if tidx == 0:
                        self._ev(2)
        else:
            cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            coord_vmnk = cta_layout_vmnk.get_flat_coord(cta_rank)
            cta_v = bidx % 2
            is_leader = cta_v == 0
            pair = bidx // 2
            l_idx = bidy

            if warp_idx == self.tma_warp:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                cpasync.prefetch_descriptor(tma_atom_c)

            smem = utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)
            sA = smem.allocate_tensor(element_type=cutlass.BFloat16, layout=a_smem_layout.outer,
                                      byte_alignment=1024, swizzle=a_smem_layout.inner)
            sB = smem.allocate_tensor(element_type=cutlass.BFloat16, layout=b_smem_layout.outer,
                                      byte_alignment=1024, swizzle=b_smem_layout.inner)
            sC = cute.make_tensor(cute.recast_ptr(sA.iterator, c_smem_layout.inner, dtype=self.c_dtype),
                                  c_smem_layout.outer)
            red = storage.red.get_tensor(cute.make_layout(8 * self.rows_max))

            ab_pipe = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.ab_mbar.data_ptr(),
                num_stages=self.stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            ab_producer, ab_consumer = ab_pipe.make_participants()
            acc_pipeline = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.acc_mbar.data_ptr(),
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * len(self.epilogue_warp_id)),
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * 5)
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_alloc_bar,
                allocator_warp_id=self.epilogue_warp_id[0],
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            )
            pipeline_init_arrive(cluster_shape_mn=cta_layout_vmnk, is_relaxed=True)

            mma_tiler = (2 * self.cta_m, self.n_tot, self.k_blk)
            gA = cute.local_tile(mA, cute.slice_(mma_tiler, (None, 0, None)), (None, None, None))
            gB = cute.local_tile(mB, cute.slice_(mma_tiler, (0, None, None)), (None, None, None))
            gC = cute.local_tile(mC, cute.slice_(mma_tiler, (None, None, 0)), (None, None, None))
            k_tiles = cute.size(gA, mode=[3])
            kt0 = 0
            kt1 = k_tiles
            thr_mma = tiled_mma.get_slice(cta_v)
            tCgA = thr_mma.partition_A(gA)
            tCgB = thr_mma.partition_B(gB)
            tCgC = thr_mma.partition_C(gC)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a, coord_vmnk[2], cute.make_layout(cute.slice_(cta_layout_vmnk, (0, 0, None, 0)).shape),
                cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3))
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b, coord_vmnk[1], cute.make_layout(cute.slice_(cta_layout_vmnk, (0, None, 0, 0)).shape),
                cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3))
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            acc_shape = tiled_mma.partition_shape_C(mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 1))

            a_mask = cpasync.create_tma_multicast_mask(cta_layout_vmnk, coord_vmnk, mcast_mode=2)
            b_mask = cpasync.create_tma_multicast_mask(cta_layout_vmnk, coord_vmnk, mcast_mode=1)

            pipeline_init_wait(cluster_shape_mn=cta_layout_vmnk)
            cute.arch.griddepcontrol_launch_dependents()

            if warp_idx == self.tma_warp:
                if cute.arch.lane_idx() == 0:
                    self._ev(0)
                tAgA_t = tAgA[(None, pair, None, l_idx)]
                tBgB_t = tBgB[(None, 0, None, l_idx)]
                # the weights do not depend on the previous kernels: the first stages go out at once
                st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                for i in cutlass.range_constexpr(self.prewait):
                    ab_pipe.producer_acquire(st)
                    cute.copy(tma_atom_a, tAgA_t[(None, kt0 + i)], tAsA[(None, st.index)],
                              tma_bar_ptr=ab_pipe.producer_get_barrier(st), mcast_mask=a_mask)
                    st.advance()
                cute.arch.griddepcontrol_wait()
                # qa is written by every GEMM CTA's norm phase: this CTA's arrival target, then the counter
                if cutlass.const_expr(self.bar_kind != "red"):
                    cute.arch.barrier(barrier_id=TGT_BAR, number_of_threads=32 * 5)
                tgt = cutlass.Int64(G)
                if cutlass.const_expr(self.bar_kind != "red"):
                    tgt = storage.target.get_tensor(cute.make_layout(1))[0]
                if cutlass.const_expr(self.bar_kind == "flags"):
                    lane = cute.arch.lane_idx()
                    done = cutlass.Boolean(False)
                    while not done:
                        bad = Int32(0)
                        for j in cutlass.range_constexpr((self.gemm_ctas + 31) // 32):
                            c = lane + 32 * j
                            if c < G:
                                v = cute.arch.load(mBar.iterator + 16 * (c + 1), cutlass.Int64, sem="acquire",
                                                   scope="gpu")
                                if v < tgt:
                                    bad = Int32(1)
                        done = cute.arch.vote_all_sync(bad == 0)
                    cute.arch.sync_warp()
                    cute.arch.fence_acq_rel_gpu()
                elif cutlass.const_expr(self.poll_lane0):
                    # one poller per CTA (144 pollers of one L2 line), the warp's other lanes ordered after it
                    if cute.arch.lane_idx() == 0:
                        c = cute.arch.load(mBar.iterator, cutlass.Int64, sem="acquire", scope="gpu")
                        while c < tgt:
                            if cutlass.const_expr(self.sleep_ns > 0):
                                cute.arch.inline_ptx(f"nanosleep.u32 {self.sleep_ns};")
                            c = cute.arch.load(mBar.iterator, cutlass.Int64, sem="acquire", scope="gpu")
                    cute.arch.sync_warp()
                    cute.arch.fence_acq_rel_gpu()
                else:
                    c = cute.arch.load(mBar.iterator, cutlass.Int64, sem="acquire", scope="gpu")
                    while c < tgt:
                        cute.arch.inline_ptx("nanosleep.u32 32;")
                        c = cute.arch.load(mBar.iterator, cutlass.Int64, sem="acquire", scope="gpu")
                cute.arch.fence_proxy("async.global")
                if cute.arch.lane_idx() == 0:
                    self._ev(1)
                    self._evn(3)
                st_b = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                for i in cutlass.range_constexpr(self.prewait):
                    cute.copy(tma_atom_b, tBgB_t[(None, kt0 + i)], tBsB[(None, st_b.index)],
                              tma_bar_ptr=ab_pipe.producer_get_barrier(st_b), mcast_mask=b_mask)
                    st_b.advance()
                for kt in cutlass.range(kt0 + self.prewait, kt1, unroll=1):
                    ab_pipe.producer_acquire(st)
                    bar = ab_pipe.producer_get_barrier(st)
                    cute.copy(tma_atom_a, tAgA_t[(None, kt)], tAsA[(None, st.index)], tma_bar_ptr=bar,
                              mcast_mask=a_mask)
                    cute.copy(tma_atom_b, tBgB_t[(None, kt)], tBsB[(None, st.index)], tma_bar_ptr=bar,
                              mcast_mask=b_mask)
                    st.advance()
                ab_pipe.producer_tail(st)

            if warp_idx == self.mma_warp:
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)[(None, None, None, 0)]
                if is_leader:
                    acc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    acc_pipeline.producer_acquire(acc_state)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for kt in cutlass.range(kt0, kt1, unroll=1):
                        handle = ab_consumer.wait_and_advance()
                        for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                            cute.gemm(tiled_mma, tCtAcc, tCrA[(None, None, kb, handle.index)],
                                      tCrB[(None, None, kb, handle.index)], tCtAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        handle.release()
                    acc_pipeline.producer_commit(acc_state)
                    if cute.arch.lane_idx() == 0:
                        self._ev(2)

            if warp_idx < self.mma_warp:
                # norm weights: inputs no earlier kernel writes
                wq = cute.make_rmem_tensor(cute.make_layout((4, 3), stride=(1, 4)), BFloat16)
                for c in cutlass.range_constexpr(3):
                    cute.copy(_atom(BFloat16, 64), _vec(mWq.iterator + tidx * 4 + c * 512, 4, 8), wq[None, c])
                wk = _ld(BFloat16, mWkv.iterator + tidx * 4, 4, 64)
                tmem.allocate(self.tmem_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                c_pipeline = pipeline.PipelineTmaStore.create(
                    num_stages=self.num_c_stage,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(self.epilogue_warp_id)),
                )
                cute.arch.griddepcontrol_wait()
                if tidx == 0:
                    self._evn(0)
                rk8 = cute.make_rmem_tensor(cute.make_layout((4, self.rows_max), stride=(1, 4)), F8)
                rr8 = cute.make_rmem_tensor(cute.make_layout((4, self.rows_max), stride=(1, 4)), F8)
                self._norm_rows(tidx, bidx, G, mLat, mQa, eps, red, wq, wk, rk8, rr8)
                # every thread's qa stores (generic proxy; other CTAs' TMA reads qa), then one arrival per CTA on
                # the grid counter
                cute.arch.fence_proxy("async.global")
                cute.arch.barrier(barrier_id=NORM_BAR, number_of_threads=128)
                if tidx == 0:
                    self._evn(1)
                    if cutlass.const_expr(self.bar_kind == "red"):
                        cute.arch.red(mBar.iterator, cutlass.Int64(1), op="add", dtype="u64", sem="release",
                                      scope="gpu")
                    elif cutlass.const_expr(self.bar_kind == "flags"):
                        # this CTA's epoch word: only CTA bidx of each launch writes it (its last value is the
                        # previous launch's, ordered before this grid by the kernel boundaries in between)
                        fp = mBar.iterator + 16 * (bidx + 1)
                        e = cute.arch.load(fp, cutlass.Int64) + cutlass.Int64(1)
                        cute.arch.store(fp, e, sem="release", scope="gpu")
                        storage.target.get_tensor(cute.make_layout(1))[0] = e
                    else:
                        g64 = cutlass.Int64(G)
                        if cutlass.const_expr(self.arrive == "fence"):
                            cute.arch.fence_acq_rel_gpu()
                        old = cute.arch.atomic_add(mBar.iterator, cutlass.Int64(1),
                                                   sem="release" if self.arrive == "rel" else "acq_rel", scope="gpu")
                        storage.target.get_tensor(cute.make_layout(1))[0] = (old // g64 + cutlass.Int64(1)) * g64
                    self._evn(2)
                if cutlass.const_expr(self.bar_kind != "red"):
                    cute.arch.barrier_arrive(barrier_id=TGT_BAR, number_of_threads=32 * 5)
                self._late_rows(tidx, bidx, G, mLat, mLoc, mPool, rk8, rr8)
                acc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                self.epilogue(tidx, warp_idx, tma_atom_c, tCtAcc_base, sC, tCgC, epi_tile, (pair, 0, l_idx),
                              acc_state, acc_pipeline, c_pipeline)
                c_pipeline.producer_tail()
                if tidx == 0:
                    self._ev(3)
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)
