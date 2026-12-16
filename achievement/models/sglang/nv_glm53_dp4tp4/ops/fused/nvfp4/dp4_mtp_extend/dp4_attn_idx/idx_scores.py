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
             as order-preserving 32-bit keys at keys[row, pos] (row stride KS = W * 64) and counted in the row's level-0
             histogram (key >> 20, valid positions pos <= position of the row) in shared memory, flushed into the
             row's global histogram (selection state) when the CTA leaves the request (per warpgroup, no CTA sync).
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float8E4M3FN, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05

from .idx_common import score_key
from .idx_front import PAGE, PAGE_BYTES, STATE_STRIDE, HB0, ST_COARSE

TOPK = 2048
EVICT_FIRST = 0x12F0000000000000      # L2 cache policy (CUTLASS CacheHintSm90::EVICT_FIRST): the index cache streams
                                      # through once, so the keys this pass writes stay in L2 for the collect
# SCORE_IX_EN: the index cache pages loaded evict-normal instead (requests sharing prefix pages -- the samereq
# workloads' copies -- re-read them; every other page is read once per call)
import os as _os
SCORE_IX_EN = int(_os.environ.get("SCORE_IX_EN", "0"))
EVICT_NORMAL = 0x1000000000000000


def _ix_pol():
    return EVICT_NORMAL if SCORE_IX_EN else EVICT_FIRST


CP_BULK_256 = ("{ .reg .u64 g; cvta.to.global.u64 g, {$r1}; "
               "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [{$r0}], [g], 256, "
               "[{$r2}], {$r3}; }")


@cute.jit
def bulk_256(dst_smem: cute.Pointer, src_gmem: cute.Pointer, mbar: cute.Pointer):
    cute.arch.inline_ptx(CP_BULK_256, read_only_args=[dst_smem.toint(), src_gmem.toint(), mbar.toint(),
                                                      Int64(_ix_pol())])


IKET = False
ST_PRED = "{ .reg .pred p; setp.lt.s32 p, {$r2}, {$r3}; @p st.global.b32 [{$r0}], {$r1}; }"


@cute.jit
def score_key2(x: Float32) -> cutlass.Uint32:
    """idx_common.score_key in two instructions: b ^ ((b >> 31, arithmetic) | 0x80000000) -- ~b for a set sign bit,
    b | 0x80000000 otherwise (the same key)."""
    b = x.bitcast(Int32)
    return (b ^ ((b >> 31) | Int32(-2147483648))).bitcast(cutlass.Uint32)


@cute.jit
def st_if_lt(addr: Int64, v: Int32, a: Int32, b: Int32):
    """*(u32 *) addr = v if a < b (predicated store, no branch)."""
    cute.arch.inline_ptx(ST_PRED, read_only_args=[addr, v, a, b])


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


class ScoreKernel:
    def __init__(self, n: int, G: int, smem_budget: int = 222 * 1024, diag: int = 0, rpw: int = 0, ip: bool = True,
                 planned: bool = False):
        assert 1 <= n <= 6
        self.planned = planned
        self.diag = diag             # DIAGNOSTIC (wrong output): 1 = no epilogue math, 2 = no histogram, 3 = no key stores
        self.n, self.NQ, self.G = n, 32 * n, G
        # ip: item-parallel epilogue (warpgroup g takes the items j = g mod NWG, every row, its own TMEM accumulator);
        # else row-parallel (warpgroup g owns rows [g RPW, (g + 1) RPW) of every item, compile-time per warpgroup)
        self.IP = bool(ip)
        self.RPW = n if self.IP else (rpw if rpw else (n + 2) // 3)
        # (item-parallel: one TMEM accumulator of NQ columns per warpgroup; 3 x 192 columns do not fit at n = 6)
        self.NWG = (3 if 3 * self.NQ <= 512 else 2) if self.IP else (n + self.RPW - 1) // self.RPW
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
                 bt: cute.Tensor, keys: cute.Tensor, state: cute.Tensor, B: Int32, W: Int32, stream):
        self.call_planned(iq8, gates, ix8, ixf, seq_lens, bt, keys, state, seq_lens, B, W, stream)

    @cute.jit
    def call_planned(self, iq8: cute.Tensor, gates: cute.Tensor, ix8: cute.Tensor, ixf: cute.Tensor,
                     seq_lens: cute.Tensor, bt: cute.Tensor, keys: cute.Tensor, state: cute.Tensor,
                     schedule: cute.Tensor, B: Int32, W: Int32, stream):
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
        self.kernel(gates, ixf, seq_lens, bt, keys, state, schedule, B, W, tiled_mma, tiled_mma64, sA_layout, sA64_layout, sB_layout,
                    tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b).launch(
            grid=[self.G, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.jit
    def _next(self, b: Int32, s: Int32, nsp: Int32, seq_lens: cute.Tensor, B: Int32):
        """The item after (b, s): next span, or the first span of the next request that has any."""
        s = s + 1
        if s >= nsp:
            s = Int32(0)
            b = b + 1
            nsp = Int32(0)
            while (b < B) & (nsp == 0):
                nsp = nspans(seq_lens[b] + self.n)
                if nsp == 0:
                    b = b + 1
        return b, s, nsp

    @cute.kernel
    def kernel(self, gates: cute.Tensor, ixf: cute.Tensor, seq_lens: cute.Tensor, bt: cute.Tensor, keys: cute.Tensor,
               state: cute.Tensor, schedule: cute.Tensor, B: Int32, W: Int32, tiled_mma: cute.TiledMma, tiled_mma64: cute.TiledMma,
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
        b = Int32(0)
        s = Int32(0)
        nsp = Int32(0)
        cnt = Int32(0)
        if cutlass.const_expr(self.planned):
            work = cute.make_rmem_tensor((4,), Int32)
            cute.autovec_copy(cute.make_tensor((schedule.iterator + c * 4).align(16), cute.make_layout((4,))), work)
            b, s, nsp, cnt = work[0], work[1], work[2], work[3]
        else:
            T = Int32(0)
            for bb in cutlass.range(B):
                T = T + nspans(seq_lens[bb] + n)
            i0 = (c * T) // self.G
            i1 = ((c + 1) * T) // self.G
            cnt = i1 - i0
            if cnt > 0:
                acc_items = Int32(0)
                found = Int32(0)
                for bb in cutlass.range(B):
                    ns = nspans(seq_lens[bb] + n)
                    if (found == 0) & (i0 < acc_items + ns):
                        b = bb
                        s = i0 - acc_items
                        nsp = ns
                        found = Int32(1)
                    acc_items = acc_items + ns
        if cnt > 0:
            self.body(b, s, nsp, cnt, tid, lane, warp, gates, ixf, seq_lens, bt, keys, state, B, W, KS,
                      tiled_mma, tiled_mma64, sA_layout, sA64_layout, sB_layout, tma_atom_a, mA_tma, tma_atom_b, mB_tma)
        else:
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def body(self, b: Int32, s: Int32, nsp: Int32, cnt: Int32, tid: Int32, lane: Int32, warp: Int32,
             gates: cute.Tensor, ixf: cute.Tensor, seq_lens: cute.Tensor, bt: cute.Tensor, keys: cute.Tensor,
             state: cute.Tensor, B: Int32, W: Int32, KS: Int32, tiled_mma: cute.TiledMma, tiled_mma64: cute.TiledMma,
             sA_layout: cute.ComposedLayout, sA64_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
             tma_atom_a: cute.CopyAtom, mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor):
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
            sH: cute.struct.Align[cute.struct.MemRange[Int32, n * (HB0 + 64) + 32], 16]  # level-0 | coarse | trash
            sG: cute.struct.Align[cute.struct.MemRange[Float32, NQ], 16]
            sA: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, STG * 128 * 128], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, 2 * NQ * 128], 1024]

        smem = cutlass.utils.SmemAllocator()
        st_ = smem.allocate(SharedStorage)
        afull = st_.afull.data_ptr()
        aempty = st_.aempty.data_ptr()
        bfull = st_.bfull.data_ptr()
        bempty = st_.bempty.data_ptr()
        accfull = st_.accfull.data_ptr()
        accempty = st_.accempty.data_ptr()
        sS = st_.sS.get_tensor(cute.make_layout((STG * 128,)))
        sH = st_.sH.get_tensor(cute.make_layout((n * (HB0 + 64) + 32,)))
        sG = st_.sG.get_tensor(cute.make_layout((NQ,)))
        sA = st_.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sA64 = st_.sA.get_tensor(sA64_layout.outer, swizzle=sA64_layout.inner)
        sB = st_.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)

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
                p0 = bt[bq * W + 2 * sq]
                p1 = Int32(0)
                if 2 * sq + 1 < W:
                    p1 = bt[bq * W + 2 * sq + 1]
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(afull + j, 128 * 128 + 512)
                cute.copy(tma_atom_a, tAgA[None, p0, 0], tAsA[None, 2 * j], tma_bar_ptr=afull + j,
                          cache_policy=Int64(_ix_pol()))
                cute.copy(tma_atom_a, tAgA[None, p1, 0], tAsA[None, 2 * j + 1], tma_bar_ptr=afull + j,
                          cache_policy=Int64(_ix_pol()))
                if lane == 0:
                    bulk_256(sS.iterator + j * 128, ixf.iterator + (p0 * (PAGE_BYTES // 4) + PAGE * 32), afull + j)
                    bulk_256(sS.iterator + (j * 128 + 64), ixf.iterator + (p1 * (PAGE_BYTES // 4) + PAGE * 32),
                             afull + j)
                bq, sq, nq = self._next(bq, sq, nq, seq_lens, B)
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
                        if 2 * s + lane < W:
                            win = bt[b * W + 2 * s + lane]
                    p0 = cute.arch.shuffle_sync(win, 2 * (s - ws))
                    p1 = cute.arch.shuffle_sync(win, 2 * (s - ws) + 1)
                    stg = j % STG
                    _push("t_empty")
                    cute.arch.mbarrier_wait(aempty + stg, ((j // STG) & 1) ^ 1)
                    _pop()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(afull + stg, 128 * 128 + 512)
                    cute.copy(tma_atom_a, tAgA[None, p0, 0], tAsA[None, 2 * stg], tma_bar_ptr=afull + stg,
                              cache_policy=Int64(_ix_pol()))
                    cute.copy(tma_atom_a, tAgA[None, p1, 0], tAsA[None, 2 * stg + 1], tma_bar_ptr=afull + stg,
                              cache_policy=Int64(_ix_pol()))
                    if lane == 0:
                        bulk_256(sS.iterator + stg * 128, ixf.iterator + (p0 * (PAGE_BYTES // 4) + PAGE * 32),
                                 afull + stg)
                        bulk_256(sS.iterator + (stg * 128 + 64), ixf.iterator + (p1 * (PAGE_BYTES // 4) + PAGE * 32),
                                 afull + stg)
                b, s, nsp = self._next(b, s, nsp, seq_lens, B)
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
                b, s, nsp = self._next(b, s, nsp, seq_lens, B)
        else:
            # ---------------- epilogue: warpgroup wg owns rows [wg * RPW, wg * RPW + RPW) (compile-time per branch)
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            wg = warp // 4
            t = (warp - wg * 4) * 32 + lane
            if cutlass.const_expr(self.IP):
                self.epilogue_ip(wg, b, s, nsp, cnt, t, warp * 32 + lane, gates, seq_lens, keys, state, B, KS,
                                 sS, sH, sG, accfull, accempty, aempty, tmem_ptr, acc32_layout)
            else:
                # one code copy for every warpgroup (the rows at a runtime base: three constexpr copies tripled the
                # hot code -- no_instruction stalls)
                self.epilogue(wg, b, s, nsp, cnt, t, lane, gates, seq_lens, keys, state, B, KS,
                              sS, sH, sG, accfull, accempty, aempty, tmem_ptr, acc32_layout)

        cute.arch.barrier()
        if warp == 0:
            cute.arch.dealloc_tmem(tmem_ptr, Int32(self.tmem_cols))

    @cute.jit
    def epilogue(self, wg: Int32, b: Int32, s: Int32, nsp: Int32, cnt: Int32,
                 t: Int32, lane: Int32, gates: cute.Tensor, seq_lens: cute.Tensor, keys: cute.Tensor, state: cute.Tensor,
                 B: Int32, KS: Int32, sS: cute.Tensor, sH: cute.Tensor, sG: cute.Tensor, accfull: cute.Pointer,
                 accempty: cute.Pointer, aempty: cute.Pointer, tmem_ptr: cute.Pointer, acc32_layout: cute.Layout):
        """Warpgroup wg: rows r0 .. r0 + RPW - 1 (r0 = wg RPW) of every item."""
        n, NQ, STG = self.n, self.NQ, self.STG
        NR = self.RPW
        r0 = wg * self.RPW
        bar = 1 + wg
        assert n % self.RPW == 0, "a runtime row base needs equal warpgroups"
        z4 = cute.make_rmem_tensor((4,), Int32)
        z4.fill(0)
        for i in cutlass.range_constexpr(NR * (HB0 // 512)):
            cute.autovec_copy(z4, cute.make_tensor((sH.iterator + (r0 * HB0 + (i * 128 + t) * 4)).align(16),
                                                   cute.make_layout((4,))))
        if t < NR * 16:
            cute.autovec_copy(z4, cute.make_tensor((sH.iterator + (n * HB0 + r0 * 64 + t * 4)).align(16),
                                                   cute.make_layout((4,))))
        cute.arch.barrier(barrier_id=bar, number_of_threads=128)
        atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        g4 = cute.make_rmem_tensor((4,), Float32)
        pb = b
        L = seq_lens[b]
        zero = Float32(0.0)
        kbase = pb * n * KS
        kaddr = keys.iterator.toint() + Int64(kbase + r0 * KS) * 4      # row r0's keys (per request, not per item)
        KS4 = Int64(KS) * 4
        for j in cutlass.range(cnt):
            if (j == 0) | (s == 0):
                self.flush(sH, state, pb, r0, t, bar, j > 0)      # (its barriers also order the gate rewrite below)
                if t < NR * 32:
                    sG[r0 * 32 + t] = gates[b * NQ + r0 * 32 + t] * Float32(0.5)
                cute.arch.barrier(barrier_id=bar, number_of_threads=128)
                pb = b
                L = seq_lens[b]
                kbase = pb * n * KS
                kaddr = keys.iterator.toint() + Int64(kbase + r0 * KS) * 4
            stg = j % STG
            a = j % self.NACC
            _push("e_wait")
            cute.arch.mbarrier_wait(accfull + a, (j // self.NACC) & 1)
            _pop()
            _push("e_tld")
            sc = sS[stg * 128 + t]
            pos = s * 128 + t
            tRs = []
            for ri in cutlass.range_constexpr(NR):
                acc_r = cute.make_tensor(tmem_ptr + (a * NQ + (r0 + ri) * 32), acc32_layout)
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
            # two accumulator pairs per row: head pairs 0, 2, .. | 1, 3, .. -- DeepGEMM's sm100 paged MQA logits order
            # (with the halved gates bitwise its logits: the halving and its final / 2 are exact)
            accs = [[(zero, zero), (zero, zero)] for _ in range(NR)]
            for h4 in cutlass.range_constexpr(8 if self.diag != 1 else 0):
                for ri in cutlass.range_constexpr(NR):
                    r = r0 + ri
                    cute.autovec_copy(cute.make_tensor((sG.iterator + (r * 32 + h4 * 4)).align(16),
                                                       cute.make_layout((4,))), g4)
                    for hh in cutlass.range_constexpr(2):
                        h2 = h4 * 2 + hh
                        # relu(x) g = (x + |x|) (g / 2), exactly (the gates in smem are halved): one packed FADD2
                        # with free |.| source modifiers (ptxas folds the abs) on the FMA pipe, then FFMA2
                        v0 = tRs[ri][2 * h2]
                        v1 = tRs[ri][2 * h2 + 1]
                        x0, x1 = cute.arch.add_packed_f32x2((v0, v1), (cute.math.absf(v0), cute.math.absf(v1)))
                        q = h2 % 2
                        accs[ri][q] = cute.arch.fma_packed_f32x2((x0, x1), (g4[2 * hh], g4[2 * hh + 1]), accs[ri][q])
            _pop()
            _push("e_out")
            for ri in cutlass.range_constexpr(NR):
                r = r0 + ri
                acc = accs[ri]
                sx, sy = cute.arch.add_packed_f32x2(acc[0], acc[1])
                key = score_key2((sx + sy) * sc)
                if cutlass.const_expr(self.diag != 3):
                    st_if_lt(kaddr + (KS4 * ri + Int64(pos) * 4), key.bitcast(Int32), pos, L + n)
                if cutlass.const_expr(self.diag != 2):
                    # every key counted, a key past its row's position into the trash word (no divergent branch
                    # around the ATOMS.POPC.INC)
                    hidx = r * HB0 + (key >> 20).bitcast(Int32)
                    if pos > L + r:
                        hidx = Int32(n * (HB0 + 64))
                    cute.arch.atomic_add(sH.iterator + hidx, Int32(1), sem="relaxed", scope="cta")
            _pop()
            b, s, nsp = self._next(b, s, nsp, seq_lens, B)
        self.flush(sH, state, pb, r0, t, bar, True)

    @cute.jit
    def flush(self, sH: cute.Tensor, state: cute.Tensor, pb: Int32, r0: Int32, t: Int32, bar: Int32, do):
        """Add this warpgroup's shared histogram rows of request pb into their global level-0 histograms and coarse
        histograms (64-bin sums of key >> 26: shared adds per 4-bin group, then 64 global adds per row); re-zero."""
        n = self.n
        NR = self.RPW
        cute.arch.barrier(barrier_id=bar, number_of_threads=128)
        if do:
            v4 = cute.make_rmem_tensor((4,), Int32)
            z4 = cute.make_rmem_tensor((4,), Int32)
            z4.fill(0)
            for ri in cutlass.range_constexpr(NR):
                r = r0 + ri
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
            cute.arch.barrier(barrier_id=bar, number_of_threads=128)
            if t < NR * 64:
                rr = r0 + t // 64
                ci = n * HB0 + r0 * 64 + t
                cv = sH[ci]
                if cv != 0:
                    cute.arch.red(state.iterator + ((pb * self.n + rr) * STATE_STRIDE + ST_COARSE + (t & 63)), cv, op="add",
                                  dtype=Int32, sem="relaxed", scope="gpu")
                    sH[ci] = 0
        cute.arch.barrier(barrier_id=bar, number_of_threads=128)

    @cute.jit
    def epilogue_ip(self, g: Int32, b: Int32, s: Int32, nsp: Int32, cnt: Int32, t: Int32, tt: Int32, gates: cute.Tensor,
                    seq_lens: cute.Tensor, keys: cute.Tensor, state: cute.Tensor, B: Int32, KS: Int32, sS: cute.Tensor,
                    sH: cute.Tensor, sG: cute.Tensor, accfull: cute.Pointer, accempty: cute.Pointer,
                    aempty: cute.Pointer, tmem_ptr: cute.Pointer, acc32_layout: cute.Layout):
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
                pos = s * 128 + t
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
                    accs = [[(zero, zero), (zero, zero), (zero, zero), (zero, zero)] for _ in rows]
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
                                q = h2 % 4
                                accs[ri][q] = cute.arch.fma_packed_f32x2((x0, x1), (g4[2 * hh], g4[2 * hh + 1]),
                                                                         accs[ri][q])
                    _pop()
                    _push("e_out")
                    for ri in cutlass.range_constexpr(NR):
                        r = rows[ri]
                        acc = accs[ri]
                        tot = (((acc[0][0] + acc[0][1]) + (acc[1][0] + acc[1][1]))
                               + ((acc[2][0] + acc[2][1]) + (acc[3][0] + acc[3][1])))
                        key = score_key(tot * sc)
                        if cutlass.const_expr(self.diag != 3):
                            if pos < L + n:
                                keys[kbase + r * KS + pos] = key.bitcast(Int32)
                        if cutlass.const_expr(self.diag != 2):
                            if pos <= L + r:
                                cute.arch.atomic_add(sH.iterator + (r * HB0 + (key >> 20).bitcast(Int32)), Int32(1),
                                                     sem="relaxed", scope="cta")
                    _pop()
            b, s, nsp = self._next(b, s, nsp, seq_lens, B)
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
        for cc in cutlass.range(tt, n * 64, ET):
            rr = cc // 64
            ci = n * HB0 + cc
            cv = sH[ci]
            if cv != 0:
                cute.arch.red(state.iterator + ((pb * n + rr) * STATE_STRIDE + ST_COARSE + (cc & 63)), cv, op="add",
                              dtype=Int32, sem="relaxed", scope="gpu")
                sH[ci] = 0
        cute.arch.barrier(barrier_id=1, number_of_threads=ET)
