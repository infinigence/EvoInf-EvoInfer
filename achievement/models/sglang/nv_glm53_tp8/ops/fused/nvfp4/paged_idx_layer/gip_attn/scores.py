"""The DSA index score pass over SGLang's paged index cache (tcgen05 FP8, persistent, warp-specialized).

Work items are (request b, 128-key span s) over every request whose longest row needs a selection
(L_b = seq_lens[b] + n > 2048); a CTA takes a contiguous range of the item list (so it changes request rarely).
Per item:
  TMA warp   the span's two 64-key pages (page ids from block_table[b], arbitrary placement) as two (64, 128) FP8
             tiles into one 128-row A stage, their 2 x 64 FP32 scales by 1-D bulk copies; the request's n x 32 query
             rows (B) once per request (double buffered)
  MMA warp   D[128 keys, n * 32] = K8 . Q8^T (4 x K=32 FP8 MMAs) into one of two TMEM accumulators
  epilogue   NWG warpgroups, warpgroup g owns rows [g * RPW, (g + 1) * RPW) of the request (thread t = key t):
             score[r] = s_k * sum_h relu(D[t, 32 r + h]) * gates[b, r, h] (gates in registers, packed FFMA2), stored
             as order-preserving uint32 keys (all 32 bits) at keys[row, pos] (row stride KS = W * 64) and counted in the row's level-0
             histogram (the 12-bit fp16 coarse bin of the reference top-k, valid positions pos <= position of the row) in shared memory, flushed into the
             row's global histogram (selection state) when the CTA leaves the request (per warpgroup, no CTA sync).
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float8E4M3FN, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05

from .common import WARP, f16_key12, req_owner_mask, req_split_mask, score_key, split_span_range
from .front import PAGE, PAGE_BYTES, STATE_STRIDE, HB0, ST_COARSE

TOPK = 2048
MAX_REQUESTS = 32
EVICT_FIRST = 0x12F0000000000000      # L2 cache policy (CUTLASS CacheHintSm90::EVICT_FIRST): the index cache streams
                                      # through once, so the keys this pass writes stay in L2 for the collect
CP_BULK_256 = ("{ .reg .u64 g; cvta.to.global.u64 g, {$r1}; "
               "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [{$r0}], [g], 256, "
               "[{$r2}], {$r3}; }")


@cute.jit
def bulk_256(dst_smem: cute.Pointer, src_gmem: cute.Pointer, mbar: cute.Pointer):
    cute.arch.inline_ptx(CP_BULK_256, read_only_args=[dst_smem.toint(), src_gmem.toint(), mbar.toint(),
                                                      Int64(EVICT_FIRST)])


IKET = False


@cute.jit
def _push(name: cutlass.Constexpr[str]):
    if cutlass.const_expr(IKET):
        cute.experimental.iket.range_push(name)


@cute.jit
def _pop():
    if cutlass.const_expr(IKET):
        cute.experimental.iket.range_pop()


@cute.jit
def nspans(L: Int32) -> Int32:
    """Spans of a request whose longest row sees L keys; 0 when every row selects all of its keys."""
    return (L + 127) // 128 if L > TOPK else Int32(0)


@cute.jit
def warp_inclusive(prefix_value: Int32, lane: Int32) -> Int32:
    for step in cutlass.range_constexpr(5):
        shifted_value = cute.arch.shuffle_sync_up(prefix_value, offset=1 << step, mask=-1, mask_and_clamp=0)
        if lane >= (1 << step):
            prefix_value = prefix_value + shifted_value
    return prefix_value


class ScoreKernel:
    def __init__(self, n: int, G: int, smem_budget: int = 222 * 1024, diag: int = 0, rpw: int = 0, ip: bool = True,
                 part_rank: int = -1, split_rank: int = -1, use_plan: bool = False):
        assert 1 <= n <= 5
        # use_plan: the ownership / split masks from the call's plan (common.PlanRole) instead of recomputing them
        self.use_plan = bool(use_plan)
        # part_rank >= 0 (request-partitioned indexer): only the requests common.req_owner_mask assigns to this rank
        self.part_rank = int(part_rank)
        # split_rank >= 0 (span-split indexer): of the requests common.req_split_mask splits, only this rank's cluster
        # chunk of spans (common.split_span_range); they are owned by nobody in the partitioned assignment
        self.split_rank = int(split_rank)
        self.diag = diag             # DIAGNOSTIC (wrong output): 1 = no epilogue math, 2 = no histogram, 3 = no key stores
        self.n, self.NQ, self.G = n, 32 * n, G
        # ip: item-parallel epilogue (warpgroup g takes the items j = g mod NWG, every row, its own TMEM accumulator);
        # else row-parallel (warpgroup g owns rows [g RPW, (g + 1) RPW) of every item, compile-time per warpgroup)
        self.IP = bool(ip)
        self.RPW = n if self.IP else (rpw if rpw else (n + 2) // 3)
        self.NWG = 3 if self.IP else (n + self.RPW - 1) // self.RPW
        self.EPI = 4 * self.NWG                                 # epilogue warps
        self.MMA_W, self.TMA_W = self.EPI, self.EPI + 1
        self.NARR = 4 if self.IP else self.EPI
        self.THREADS = 32 * (self.EPI + 2)
        fixed = n * (HB0 + 64) * 4 + 2 * self.NQ * 128 + 4096
        self.STG = max(2, min(8, (smem_budget - fixed) // (128 * 128 + 512)))
        self.mma_tiler = (128, self.NQ, 128)
        self.NACC = self.NWG if self.IP else 2                  # TMEM accumulators (one per in-flight epilogue item)
        cols = self.NACC * self.NQ
        self.tmem_cols = 32
        while self.tmem_cols < cols:
            self.tmem_cols *= 2

    @cute.jit
    def __call__(self, iq8: cute.Tensor, gates: cute.Tensor, ix8: cute.Tensor, ixf: cute.Tensor, seq_lens: cute.Tensor,
                 bt: cute.Tensor, keys: cute.Tensor, state: cute.Tensor, plan: cute.Tensor, B: Int32, W: Int32, stream):
        F8 = Float8E4M3FN
        K = cute.nvgpu.OperandMajorMode.K
        tiled_mma = sm100_utils.make_trivial_tiled_mma(F8, K, K, Float32, tcgen05.CtaGroup.ONE, (128, self.NQ))
        tiled_mma64 = sm100_utils.make_trivial_tiled_mma(F8, K, K, Float32, tcgen05.CtaGroup.ONE, (64, self.NQ))
        sA_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, F8, self.STG)
        sA64_layout = sm100_utils.make_smem_layout_a(tiled_mma64, (64, self.NQ, 128), F8, 2 * self.STG)
        sB_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, F8, 2)
        npages = ix8.shape[0] // PAGE_BYTES
        mA = cute.make_tensor(ix8.iterator, cute.make_layout(((PAGE, npages), 128), stride=((128, PAGE_BYTES), 1)))
        mB = cute.make_tensor(iq8.iterator, cute.make_layout((B * self.NQ, 128), stride=(128, 1)))
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            op, mA, cute.select(sA64_layout, mode=[0, 1, 2]), (64, self.NQ, 128), tiled_mma64)
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            op, mB, cute.select(sB_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        self.kernel(gates, ixf, seq_lens, bt, keys, state, plan, B, W, tiled_mma, tiled_mma64, sA_layout, sA64_layout,
                    sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b).launch(
            grid=[self.G, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.jit
    def _nsp(self, bb: Int32, seq_lens: cute.Tensor, own: Int32, splt: Int32):
        """(spans of request bb this rank scores, its first span) (own: req_owner_mask, or all ones without
        partitioning; splt: req_split_mask)."""
        ns = nspans(seq_lens[bb] + self.n)
        s0 = Int32(0)
        if cutlass.const_expr(self.part_rank >= 0):
            if ((own >> bb) & 1) == 0:
                ns = Int32(0)
        if cutlass.const_expr(self.split_rank >= 0):
            if ((splt >> bb) & 1) != 0:
                s0, ns = split_span_range(seq_lens[bb], self.n, Int32(self.split_rank))
        return ns, s0

    @cute.jit
    def _next(self, b: Int32, s: Int32, nsp: Int32, span_counts: cute.Tensor, B: Int32):
        """The item after (b, s): next span, or the first span of the next request that has any."""
        s = s + 1
        if s >= nsp:
            s = Int32(0)
            b = b + 1
            nsp = Int32(0)
            while (b < B) & (nsp == 0):
                nsp = span_counts[b]
                if nsp == 0:
                    b = b + 1
        return b, s, nsp

    @cute.kernel
    def kernel(self, gates: cute.Tensor, ixf: cute.Tensor, seq_lens: cute.Tensor, bt: cute.Tensor, keys: cute.Tensor,
               state: cute.Tensor, plan: cute.Tensor, B: Int32, W: Int32, tiled_mma: cute.TiledMma,
               tiled_mma64: cute.TiledMma,
               sA_layout: cute.ComposedLayout, sA64_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
               tma_atom_a: cute.CopyAtom, mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        c, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        n = self.n
        KS = W * PAGE
        # ---- this CTA's contiguous range of the item list (inputs only: before the PDL wait, which is in body: the
        # index cache it streams was written >= 3 grids back, only the queries / gates need the predecessor)
        own = Int32(-1)
        splt = Int32(0)
        if cutlass.const_expr(self.use_plan):
            if cutlass.const_expr(self.split_rank >= 0):
                splt = plan[2]
            if cutlass.const_expr(self.part_rank >= 0):
                own = plan[0]
        else:
            if cutlass.const_expr(self.split_rank >= 0):
                splt = req_split_mask(seq_lens, B, n, lane)
            if cutlass.const_expr(self.part_rank >= 0):
                own = req_owner_mask(seq_lens, B, n, self.part_rank, lane, splt)
        lane_spans = Int32(0)
        if lane < B:
            lane_spans, _ = self._nsp(lane, seq_lens, own, splt)
        T = cute.arch.warp_redux_sync(lane_spans, "add")
        i0 = (c * T) // self.G
        i1 = ((c + 1) * T) // self.G
        cnt = i1 - i0
        if cnt > 0:
            inclusive = warp_inclusive(lane_spans, lane)
            exclusive = inclusive - lane_spans
            ballot = cute.arch.vote_ballot_sync((exclusive <= i0) & (i0 < inclusive))
            b = Int32(WARP - 1) - cute.arch.clz(ballot).to(Int32)
            s = i0 - cute.arch.shuffle_sync(exclusive, b)
            nsp = cute.arch.shuffle_sync(lane_spans, b)
            self.body(b, s, nsp, cnt, tid, lane, warp, gates, ixf, seq_lens, bt, keys, state, B, W, KS,
                      tiled_mma, tiled_mma64, sA_layout, sA64_layout, sB_layout, tma_atom_a, mA_tma, tma_atom_b, mB_tma,
                      own, splt)
        else:
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def body(self, b: Int32, s: Int32, nsp: Int32, cnt: Int32, tid: Int32, lane: Int32, warp: Int32,
             gates: cute.Tensor, ixf: cute.Tensor, seq_lens: cute.Tensor, bt: cute.Tensor, keys: cute.Tensor,
             state: cute.Tensor, B: Int32, W: Int32, KS: Int32, tiled_mma: cute.TiledMma, tiled_mma64: cute.TiledMma,
             sA_layout: cute.ComposedLayout, sA64_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
             tma_atom_a: cute.CopyAtom, mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor,
             own: Int32, splt: Int32):
        n, NQ, STG, RPW = self.n, self.NQ, self.STG, self.RPW

        @cute.struct
        class SharedStorage:
            afull: cute.struct.MemRange[cutlass.Int64, STG]
            aempty: cute.struct.MemRange[cutlass.Int64, STG]
            bfull: cute.struct.MemRange[cutlass.Int64, 2]
            bempty: cute.struct.MemRange[cutlass.Int64, 2]
            accfull: cute.struct.MemRange[cutlass.Int64, self.NACC]
            accempty: cute.struct.MemRange[cutlass.Int64, self.NACC]
            tmem_hold: Int32
            sS: cute.struct.Align[cute.struct.MemRange[Float32, STG * 128], 16]
            sH: cute.struct.Align[cute.struct.MemRange[Int32, n * (HB0 + 64)], 16]      # level-0 | coarse histograms
            sG: cute.struct.Align[cute.struct.MemRange[Float32, NQ], 16]
            sA: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, STG * 128 * 128], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, 2 * NQ * 128], 1024]
            span_counts: cute.struct.Align[cute.struct.MemRange[Int32, MAX_REQUESTS], 16]
            span_first: cute.struct.Align[cute.struct.MemRange[Int32, MAX_REQUESTS], 16]

        smem = cutlass.utils.SmemAllocator()
        st_ = smem.allocate(SharedStorage)
        afull = st_.afull.data_ptr()
        aempty = st_.aempty.data_ptr()
        bfull = st_.bfull.data_ptr()
        bempty = st_.bempty.data_ptr()
        accfull = st_.accfull.data_ptr()
        accempty = st_.accempty.data_ptr()
        sS = st_.sS.get_tensor(cute.make_layout((STG * 128,)))
        sH = st_.sH.get_tensor(cute.make_layout((n * (HB0 + 64),)))
        sG = st_.sG.get_tensor(cute.make_layout((NQ,)))
        sA = st_.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sA64 = st_.sA.get_tensor(sA64_layout.outer, swizzle=sA64_layout.inner)
        sB = st_.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        span_counts = st_.span_counts.get_tensor(cute.make_layout((MAX_REQUESTS,)))
        span_first = st_.span_first.get_tensor(cute.make_layout((MAX_REQUESTS,)))
        if (warp == 0) & (lane < B):
            c_, f_ = self._nsp(lane, seq_lens, own, splt)
            span_counts[lane] = c_
            span_first[lane] = f_

        if tid == 0:
            for i in cutlass.range_constexpr(STG):
                cute.arch.mbarrier_init(afull + i, 1)
                cute.arch.mbarrier_init(aempty + i, 1 + self.NARR)  # the MMA commit + the epilogue's arrives
            for i in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(bfull + i, 1)
                cute.arch.mbarrier_init(bempty + i, 1)
            for i in cutlass.range_constexpr(self.NACC):
                cute.arch.mbarrier_init(accfull + i, 1)
                cute.arch.mbarrier_init(accempty + i, self.NARR)
            cute.arch.mbarrier_init_fence()
        if warp == 0:
            cute.arch.alloc_tmem(Int32(self.tmem_cols), st_.tmem_hold)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.barrier()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=st_.tmem_hold)
        thr_mma = tiled_mma.get_slice(0)
        acc_layout = thr_mma.make_fragment_C(tiled_mma.partition_shape_C(self.mma_tiler[:2])).layout
        tiled_mma32 = sm100_utils.make_trivial_tiled_mma(Float8E4M3FN, cute.nvgpu.OperandMajorMode.K,
                                                         cute.nvgpu.OperandMajorMode.K, Float32, tcgen05.CtaGroup.ONE,
                                                         (128, 32))
        acc32_layout = tiled_mma32.get_slice(0).make_fragment_C(tiled_mma32.partition_shape_C((128, 32))).layout

        if warp == self.TMA_W:
            # ---------------- TMA producer
            thr64 = tiled_mma64.get_slice(0)
            gA = cute.local_tile(mA_tma, (64, 128), (None, None))
            tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sA64, 0, 3),
                                               cute.group_modes(thr64.partition_A(gA), 0, 3))
            gB = cute.local_tile(mB_tma, cute.select(self.mma_tiler, mode=[1, 2]), (None, None))
            tBsB, tBgB = cpasync.tma_partition(tma_atom_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3),
                                               cute.group_modes(thr_mma.partition_B(gB), 0, 3))
            # the first stages' index tiles + scales before the PDL wait (written >= 3 grids back)
            npre = cnt if cnt < STG else Int32(STG)
            bq = b
            sq = s
            nq = nsp
            for j in cutlass.range(npre):
                gq = sq + span_first[bq]                     # the span's index in its request (split: + chunk start)
                p0 = bt[bq * W + 2 * gq]
                p1 = Int32(0)
                if 2 * gq + 1 < W:
                    p1 = bt[bq * W + 2 * gq + 1]
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(afull + j, 128 * 128 + 512)
                cute.copy(tma_atom_a, tAgA[None, p0, 0], tAsA[None, 2 * j], tma_bar_ptr=afull + j,
                          cache_policy=Int64(EVICT_FIRST))
                cute.copy(tma_atom_a, tAgA[None, p1, 0], tAsA[None, 2 * j + 1], tma_bar_ptr=afull + j,
                          cache_policy=Int64(EVICT_FIRST))
                if lane == 0:
                    bulk_256(sS.iterator + j * 128, ixf.iterator + (p0 * (PAGE_BYTES // 4) + PAGE * 32), afull + j)
                    bulk_256(sS.iterator + (j * 128 + 64), ixf.iterator + (p1 * (PAGE_BYTES // 4) + PAGE * 32),
                             afull + j)
                bq, sq, nq = self._next(bq, sq, nq, span_counts, B)
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            rq = Int32(0)
            win = Int32(0)                                   # page ids of spans [ws, ws + 16) of request b, one per lane
            ws = Int32(-16)
            for j in cutlass.range(cnt):
                if (j == 0) | (s == 0):
                    kb = rq % 2
                    cute.arch.mbarrier_wait(bempty + kb, ((rq // 2) & 1) ^ 1)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(bfull + kb, NQ * 128)
                    cute.copy(tma_atom_b, tBgB[None, b, 0], tBsB[None, kb], tma_bar_ptr=bfull + kb)
                    rq = rq + 1
                    ws = Int32(-16)
                if j >= npre:
                    if s >= ws + 16:
                        ws = s
                        win = Int32(0)
                        gs = s + span_first[b]
                        if 2 * gs + lane < W:
                            win = bt[b * W + 2 * gs + lane]
                    p0 = cute.arch.shuffle_sync(win, 2 * (s - ws))
                    p1 = cute.arch.shuffle_sync(win, 2 * (s - ws) + 1)
                    stg = j % STG
                    _push("t_empty")
                    cute.arch.mbarrier_wait(aempty + stg, ((j // STG) & 1) ^ 1)
                    _pop()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(afull + stg, 128 * 128 + 512)
                    cute.copy(tma_atom_a, tAgA[None, p0, 0], tAsA[None, 2 * stg], tma_bar_ptr=afull + stg,
                              cache_policy=Int64(EVICT_FIRST))
                    cute.copy(tma_atom_a, tAgA[None, p1, 0], tAsA[None, 2 * stg + 1], tma_bar_ptr=afull + stg,
                              cache_policy=Int64(EVICT_FIRST))
                    if lane == 0:
                        bulk_256(sS.iterator + stg * 128, ixf.iterator + (p0 * (PAGE_BYTES // 4) + PAGE * 32),
                                 afull + stg)
                        bulk_256(sS.iterator + (stg * 128 + 64), ixf.iterator + (p1 * (PAGE_BYTES // 4) + PAGE * 32),
                                 afull + stg)
                b, s, nsp = self._next(b, s, nsp, span_counts, B)
        elif warp == self.MMA_W:
            # ---------------- MMA issuer
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            rq = Int32(0)
            kb = Int32(0)
            for j in cutlass.range(cnt):
                if (j == 0) | (s == 0):
                    kb = rq % 2
                    cute.arch.mbarrier_wait(bfull + kb, (rq // 2) & 1)
                    rq = rq + 1
                stg = j % STG
                a = j % self.NACC
                _push("m_acc")
                cute.arch.mbarrier_wait(accempty + a, ((j // self.NACC) & 1) ^ 1)
                _pop()
                _push("m_afull")
                cute.arch.mbarrier_wait(afull + stg, (j // STG) & 1)
                _pop()
                acc = cute.make_tensor(tmem_ptr + a * NQ, acc_layout)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kk in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc, tCrA[None, None, kk, stg], tCrB[None, None, kk, kb], acc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(aempty + stg)
                    tcgen05.commit(accfull + a)
                last = (s + 1 >= nsp) | (j + 1 == cnt)
                if last:
                    with cute.arch.elect_one():
                        tcgen05.commit(bempty + kb)
                b, s, nsp = self._next(b, s, nsp, span_counts, B)
        else:
            # ---------------- epilogue: warpgroup wg owns rows [wg * RPW, wg * RPW + RPW) (compile-time per branch)
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            wg = warp // 4
            t = (warp - wg * 4) * 32 + lane
            if cutlass.const_expr(self.IP):
                self.epilogue_ip(wg, b, s, nsp, cnt, t, warp * 32 + lane, gates, seq_lens, keys, state, B, KS,
                                 sS, sH, sG, accfull, accempty, aempty, tmem_ptr, acc32_layout, span_counts, span_first)
            else:
                for wgc in cutlass.range_constexpr(self.NWG):
                    if wg == wgc:
                        rows = tuple(range(wgc * RPW, min(n, (wgc + 1) * RPW)))
                        self.epilogue(rows, wgc, b, s, nsp, cnt, t, lane, gates, seq_lens, keys, state, B, KS,
                                      sS, sH, sG, accfull, accempty, aempty, tmem_ptr, acc32_layout, span_counts,
                                      span_first)

        cute.arch.barrier()
        if warp == 0:
            cute.arch.dealloc_tmem(tmem_ptr, Int32(self.tmem_cols))

    @cute.jit
    def epilogue(self, rows: cutlass.Constexpr, wgc: cutlass.Constexpr[int], b: Int32, s: Int32, nsp: Int32, cnt: Int32,
                 t: Int32, lane: Int32, gates: cute.Tensor, seq_lens: cute.Tensor, keys: cute.Tensor, state: cute.Tensor,
                 B: Int32, KS: Int32, sS: cute.Tensor, sH: cute.Tensor, sG: cute.Tensor, accfull: cute.Pointer,
                 accempty: cute.Pointer, aempty: cute.Pointer, tmem_ptr: cute.Pointer, acc32_layout: cute.Layout,
                 span_counts: cute.Tensor, span_first: cute.Tensor):
        n, NQ, STG = self.n, self.NQ, self.STG
        NR = len(rows)
        r0 = rows[0]
        z4 = cute.make_rmem_tensor((4,), Int32)
        z4.fill(0)
        for i in cutlass.range_constexpr(NR * (HB0 // 512)):
            cute.autovec_copy(z4, cute.make_tensor((sH.iterator + (r0 * HB0 + (i * 128 + t) * 4)).align(16),
                                                   cute.make_layout((4,))))
        if t < NR * 16:
            cute.autovec_copy(z4, cute.make_tensor((sH.iterator + (n * HB0 + r0 * 64 + t * 4)).align(16),
                                                   cute.make_layout((4,))))
        cute.arch.barrier(barrier_id=1 + wgc, number_of_threads=128)
        atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        g4 = cute.make_rmem_tensor((4,), Float32)
        pb = b
        L = seq_lens[b]
        zero = Float32(0.0)
        kbase = pb * n * KS
        for j in cutlass.range(cnt):
            if (j == 0) | (s == 0):
                self.flush(sH, state, pb, rows, t, wgc, j > 0)      # (its barriers also order the gate rewrite below)
                if t < NR * 32:
                    sG[r0 * 32 + t] = gates[b * NQ + r0 * 32 + t] * Float32(0.5)
                cute.arch.barrier(barrier_id=1 + wgc, number_of_threads=128)
                pb = b
                L = seq_lens[b]
                kbase = pb * n * KS
            stg = j % STG
            a = j % self.NACC
            _push("e_wait")
            cute.arch.mbarrier_wait(accfull + a, (j // self.NACC) & 1)
            _pop()
            _push("e_tld")
            sc = sS[stg * 128 + t]
            pos = (s + span_first[b]) * 128 + t
            tRs = []
            for r in rows:
                acc_r = cute.make_tensor(tmem_ptr + (a * NQ + r * 32), acc32_layout)
                thr_ld = tcgen05.make_tmem_copy(atom, acc_r).get_slice(t)
                tR = cute.make_rmem_tensor(thr_ld.partition_D(cute.make_identity_tensor(acc_r.shape)).shape, Float32)
                cute.copy(thr_ld, thr_ld.partition_S(acc_r), tR)
                tRs.append(tR)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(aempty + stg)              # the stage's scales are read
                cute.arch.mbarrier_arrive(accempty + a)              # its TMEM reads are complete (fenced)
            _pop()
            _push("e_math")
            accs = [[(zero, zero), (zero, zero), (zero, zero), (zero, zero)] for _ in rows]
            for h4 in cutlass.range_constexpr(8 if self.diag != 1 else 0):
                for ri in cutlass.range_constexpr(NR):
                    r = rows[ri]
                    cute.autovec_copy(cute.make_tensor((sG.iterator + (r * 32 + h4 * 4)).align(16),
                                                       cute.make_layout((4,))), g4)
                    for hh in cutlass.range_constexpr(2):
                        h2 = h4 * 2 + hh
                        # relu(x) g = (x + |x|) (g / 2), exactly (the gates in smem are halved): FADD with a free
                        # |.| source modifier on the FMA pipe instead of FMNMX on the half-rate ALU pipe
                        v0 = tRs[ri][2 * h2]
                        v1 = tRs[ri][2 * h2 + 1]
                        x0 = v0 + cute.math.absf(v0)
                        x1 = v1 + cute.math.absf(v1)
                        q = h2 % 4
                        accs[ri][q] = cute.arch.fma_packed_f32x2((x0, x1), (g4[2 * hh], g4[2 * hh + 1]), accs[ri][q])
            _pop()
            _push("e_out")
            for ri in cutlass.range_constexpr(NR):
                r = rows[ri]
                acc = accs[ri]
                tot = ((acc[0][0] + acc[0][1]) + (acc[1][0] + acc[1][1])) + ((acc[2][0] + acc[2][1]) + (acc[3][0] + acc[3][1]))
                val = tot * sc
                key = score_key(val)
                if cutlass.const_expr(self.diag != 3):
                    if pos < L + n:
                        keys[kbase + r * KS + pos] = key.bitcast(Int32)
                if cutlass.const_expr(self.diag != 2):
                    if pos <= L + r:
                        # the reference top-k's 12-bit fp16 coarse bin (common.f16_key12)
                        cute.arch.atomic_add(sH.iterator + (r * HB0 + f16_key12(val)), Int32(1),
                                             sem="relaxed", scope="cta")
            _pop()
            b, s, nsp = self._next(b, s, nsp, span_counts, B)
        self.flush(sH, state, pb, rows, t, wgc, True)

    @cute.jit
    def flush(self, sH: cute.Tensor, state: cute.Tensor, pb: Int32, rows: cutlass.Constexpr, t: Int32,
              wgc: cutlass.Constexpr[int], do):
        """Add this warpgroup's shared histogram rows of request pb into their global level-0 histograms and coarse
        histograms (64-bin sums of key >> 26: shared adds per 4-bin group, then 64 global adds per row); re-zero."""
        n = self.n
        NR = len(rows)
        r0 = rows[0]
        cute.arch.barrier(barrier_id=1 + wgc, number_of_threads=128)
        if do:
            v4 = cute.make_rmem_tensor((4,), Int32)
            z4 = cute.make_rmem_tensor((4,), Int32)
            z4.fill(0)
            for r in rows:
                for i in cutlass.range(HB0 // 512):
                    hi = r * HB0 + (i * 128 + t) * 4
                    sv = cute.make_tensor((sH.iterator + hi).align(16), cute.make_layout((4,)))
                    cute.autovec_copy(sv, v4)
                    s4 = (v4[0] + v4[1]) + (v4[2] + v4[3])
                    if s4 != 0:
                        cute.arch.red(sH.iterator + (n * HB0 + r * 64 + i * 8 + (t >> 4)), s4, op="add", dtype=Int32,
                                      sem="relaxed", scope="cta")
                        gb = (pb * self.n + r) * STATE_STRIDE + (i * 128 + t) * 4
                        for k in cutlass.range_constexpr(4):
                            if v4[k] != 0:
                                cute.arch.red(state.iterator + (gb + k), v4[k], op="add", dtype=Int32, sem="relaxed",
                                              scope="gpu")
                        cute.autovec_copy(z4, sv)
            cute.arch.barrier(barrier_id=1 + wgc, number_of_threads=128)
            if t < NR * 64:
                rr = r0 + t // 64
                ci = n * HB0 + r0 * 64 + t
                cv = sH[ci]
                if cv != 0:
                    cute.arch.red(state.iterator + ((pb * self.n + rr) * STATE_STRIDE + ST_COARSE + (t & 63)), cv, op="add",
                                  dtype=Int32, sem="relaxed", scope="gpu")
                    sH[ci] = 0
        cute.arch.barrier(barrier_id=1 + wgc, number_of_threads=128)

    @cute.jit
    def epilogue_ip(self, g: Int32, b: Int32, s: Int32, nsp: Int32, cnt: Int32, t: Int32, tt: Int32, gates: cute.Tensor,
                    seq_lens: cute.Tensor, keys: cute.Tensor, state: cute.Tensor, B: Int32, KS: Int32, sS: cute.Tensor,
                    sH: cute.Tensor, sG: cute.Tensor, accfull: cute.Pointer, accempty: cute.Pointer,
                    aempty: cute.Pointer, tmem_ptr: cute.Pointer, acc32_layout: cute.Layout, span_counts: cute.Tensor,
                    span_first: cute.Tensor):
        """Item-parallel epilogue: warpgroup g processes the items j = g (mod NWG), all n rows each (in pairs), from
        its own TMEM accumulator, so NWG items are in flight and their latencies interleave (one code copy for all
        warpgroups). The request's shared histograms are common to all warpgroups: zeroed / flushed cooperatively by
        the EPI epilogue warps behind named barrier 1 at every request boundary (tt = epilogue thread index)."""
        n, NQ, STG, NWG = self.n, self.NQ, self.STG, self.NWG
        ET = self.EPI * 32
        lane = tt % 32
        z4 = cute.make_rmem_tensor((4,), Int32)
        z4.fill(0)
        for i in cutlass.range(tt, n * (HB0 + 64) // 4, ET):
            cute.autovec_copy(z4, cute.make_tensor((sH.iterator + i * 4).align(16), cute.make_layout((4,))))
        if tt < NQ:
            sG[tt] = gates[b * NQ + tt] * Float32(0.5)
        cute.arch.barrier(barrier_id=1, number_of_threads=ET)
        atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        g4 = cute.make_rmem_tensor((4,), Float32)
        pairs = tuple(tuple(range(r, min(n, r + 2))) for r in range(0, n, 2))
        pb = b
        L = seq_lens[b]
        zero = Float32(0.0)
        kbase = pb * n * KS
        for j in cutlass.range(cnt):
            if (j > 0) & (s == 0):
                # request boundary: every item of request pb is processed once all epilogue warps are here
                cute.arch.barrier(barrier_id=1, number_of_threads=ET)
                self.flush_ip(sH, state, pb, tt)
                if tt < NQ:
                    sG[tt] = gates[b * NQ + tt] * Float32(0.5)
                cute.arch.barrier(barrier_id=1, number_of_threads=ET)
                pb = b
                L = seq_lens[b]
                kbase = pb * n * KS
            if j % NWG == g:
                stg = j % STG
                _push("e_wait")
                cute.arch.mbarrier_wait(accfull + g, (j // NWG) & 1)
                _pop()
                sc = sS[stg * 128 + t]
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(aempty + stg)          # the stage's scales are read
                pos = (s + span_first[b]) * 128 + t
                for pi in cutlass.range_constexpr(len(pairs)):
                    rows = pairs[pi]
                    NR = len(rows)
                    _push("e_tld")
                    tRs = []
                    for r in rows:
                        acc_r = cute.make_tensor(tmem_ptr + (g * NQ + r * 32), acc32_layout)
                        thr_ld = tcgen05.make_tmem_copy(atom, acc_r).get_slice(t)
                        tR = cute.make_rmem_tensor(thr_ld.partition_D(cute.make_identity_tensor(acc_r.shape)).shape,
                                                   Float32)
                        cute.copy(thr_ld, thr_ld.partition_S(acc_r), tR)
                        tRs.append(tR)
                    cute.arch.fence_view_async_tmem_load()
                    if cutlass.const_expr(pi == len(pairs) - 1):
                        cute.arch.sync_warp()
                        if lane == 0:
                            cute.arch.mbarrier_arrive(accempty + g)  # the item's TMEM reads are complete (fenced)
                    _pop()
                    _push("e_math")
                    # DeepGEMM's fp8_paged_mqa_logits reduction, operation for operation (the reference): two float2
                    # accumulators over the head pairs j = 0, 4, .. (acc 0) and j = 2, 6, .. (acc 1), ascending j,
                    # ffma2((x + |x|), w); then (a0.x + a1.x) + (a0.y + a1.y). With the gates halved in sG every
                    # partial is exactly half of DeepGEMM's, which its final / 2 undoes: bitwise the same score.
                    accs = [[(zero, zero), (zero, zero)] for _ in rows]
                    for h4 in cutlass.range_constexpr(8 if self.diag != 1 else 0):
                        for ri in cutlass.range_constexpr(NR):
                            r = rows[ri]
                            cute.autovec_copy(cute.make_tensor((sG.iterator + (r * 32 + h4 * 4)).align(16),
                                                               cute.make_layout((4,))), g4)
                            for hh in cutlass.range_constexpr(2):
                                h2 = h4 * 2 + hh
                                v0 = tRs[ri][2 * h2]
                                v1 = tRs[ri][2 * h2 + 1]
                                x0 = v0 + cute.math.absf(v0)             # relu(x) g = (x + |x|) (g / 2)
                                x1 = v1 + cute.math.absf(v1)
                                q = h2 % 2
                                accs[ri][q] = cute.arch.fma_packed_f32x2((x0, x1), (g4[2 * hh], g4[2 * hh + 1]),
                                                                         accs[ri][q])
                    _pop()
                    _push("e_out")
                    for ri in cutlass.range_constexpr(NR):
                        r = rows[ri]
                        acc = accs[ri]
                        tot = (acc[0][0] + acc[1][0]) + (acc[0][1] + acc[1][1])
                        val = tot * sc
                        key = score_key(val)
                        if cutlass.const_expr(self.diag != 3):
                            if pos < L + n:
                                keys[kbase + r * KS + pos] = key.bitcast(Int32)
                        if cutlass.const_expr(self.diag != 2):
                            if pos <= L + r:
                                cute.arch.atomic_add(sH.iterator + (r * HB0 + f16_key12(val)), Int32(1),
                                                     sem="relaxed", scope="cta")
                    _pop()
            b, s, nsp = self._next(b, s, nsp, span_counts, B)
        cute.arch.barrier(barrier_id=1, number_of_threads=ET)
        self.flush_ip(sH, state, pb, tt)

    @cute.jit
    def flush_ip(self, sH: cute.Tensor, state: cute.Tensor, pb: Int32, tt: Int32):
        """All n shared histogram rows of request pb into their global level-0 and coarse histograms, re-zeroed, by
        the EPI epilogue warps together (ends with barrier 1)."""
        n = self.n
        ET = self.EPI * 32
        v4 = cute.make_rmem_tensor((4,), Int32)
        z4 = cute.make_rmem_tensor((4,), Int32)
        z4.fill(0)
        for gi in cutlass.range(tt, n * (HB0 // 4), ET):
            r = gi // (HB0 // 4)
            k4 = gi - r * (HB0 // 4)
            sv = cute.make_tensor((sH.iterator + gi * 4).align(16), cute.make_layout((4,)))
            cute.autovec_copy(sv, v4)
            s4 = (v4[0] + v4[1]) + (v4[2] + v4[3])
            if s4 != 0:
                cute.arch.red(sH.iterator + (n * HB0 + r * 64 + (k4 >> 4)), s4, op="add", dtype=Int32, sem="relaxed",
                              scope="cta")
                gb = (pb * n + r) * STATE_STRIDE + k4 * 4
                for k in cutlass.range_constexpr(4):
                    if v4[k] != 0:
                        cute.arch.red(state.iterator + (gb + k), v4[k], op="add", dtype=Int32, sem="relaxed", scope="gpu")
                cute.autovec_copy(z4, sv)
        cute.arch.barrier(barrier_id=1, number_of_threads=ET)
        if tt < n * 64:
            rr = tt // 64
            ci = n * HB0 + tt
            cv = sH[ci]
            if cv != 0:
                cute.arch.red(state.iterator + ((pb * n + rr) * STATE_STRIDE + ST_COARSE + (tt & 63)), cv, op="add",
                              dtype=Int32, sem="relaxed", scope="gpu")
                sH[ci] = 0
        cute.arch.barrier(barrier_id=1, number_of_threads=ET)
