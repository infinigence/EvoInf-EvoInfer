"""The top-2048 selection of every row, as physical KV slots (SGLang's format), without co-residency.

Keys are the score pass's order-preserving uint32 scores (keys[row, pos], valid pos < len = position + 1); the score
pass also left each row's level-0 histogram of the 12-bit fp16 coarse bins of its scores (common.f16_key12) and the
64-bin coarse histogram (bin >> 6) in the row's selection state. The selection reproduces the reference's
topk_transform_512_v2 (common: threshold bin of `bits` = row_bits(...) fp16 bits, every key above the bin, the bin's
keys through a tie buffer capped at 2048 in position order, the exact top of the buffer by (score desc, position asc)).
Two launches:

CollectKernel  one 16-warp CTA per SM over cost-weighted contiguous ranges of the long rows' (len > 2048) 512-key
               slices: per row the threshold bin and its fp32 key boundaries [klo, khi) (from the two histograms), per
               slice the keys >= khi (emitted, as slots = page id * 64 + pos % 64) and in [klo, khi) (candidates
               (key, position)), staged per warp in shared memory and reserved in the row's output / candidate ranges
               by ONE 64-bit atomic per flush (bulk-copy key ring).
FinishKernel   one CTA per row. A short row writes every slot of its prefix in order, then -1. A long row selects the
               remaining 2048 - emitted entries among its candidates (in registers): when the bin holds more than 2048
               keys, the 2048 earliest positions first (a radix select over positions), then a radix select over the
               keys (16-bin levels), exact ties at the cut by position. More candidates than the list holds take a
               re-scan of the row's keys (correct for any distribution).
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from .common import (WARP, coarse_bin_lower_key, l2_prefetch, plan_threshold, ref_chunk, req_owner_mask,
                     req_split_mask, row_bits, split_span_range)
from .front import HB0, STATE_STRIDE, ST_BASE, ST_OUT, ST_CAND, ST_COARSE

ST_KLO, ST_KHI = 3, 4                 # the row's threshold-bin key boundaries (selection state words)
ST_BITS = 5                           # the row's reference top-k path bits (common.row_bits: 12 or 10)
SPLIT_ROWS = 128              # rows of the split exchange buffers (HG: [8, SPLIT_ROWS, HGW] Int32; CNT: [SPLIT_ROWS, 8,
                              # 2] Int32; XC: [SPLIT_ROWS, TOPK] (key, position) pairs; the emits use SelGather's SEL
                              # [SPLIT_ROWS, TOPK] Int32)
HGW = 64 + HB0                # an HG slot: the rank's partial coarse histogram (64 bins), then its level-0 one (HB0)
SEL_SENT = -(1 << 31)         # SEL "not written" (gip_seam.seam.SEL_SENT); HG / XC: -1 (counts, positions are >= 0)
MC_ST_V4 = "multimem.st.relaxed.sys.global.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};"
MC_ST_V2 = "multimem.st.relaxed.sys.global.v2.f32 [{$r0}], {{$r1}, {$r2}};"
MC_ST_B32 = "multimem.st.relaxed.sys.global.f32 [{$r0}], {$r1};"
LD_RLX_V4 = "ld.relaxed.gpu.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
LD_RLX_V2 = "ld.relaxed.gpu.global.v2.b32 {{$w0}, {$w1}}, [{$r0}];"
LD_RLX_B32 = "ld.relaxed.gpu.global.b32 {$w0}, [{$r0}];"
LD_RLX_V4_P = ("{ .reg .pred p; setp.ne.s32 p, {$r1}, 0; mov.b32 {$w0}, -1; mov.b32 {$w1}, -1; mov.b32 {$w2}, -1; "
               "mov.b32 {$w3}, -1; @p ld.relaxed.gpu.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}]; }")
LD_RLX_V2_P = ("{ .reg .pred p; setp.ne.s32 p, {$r1}, 0; mov.b32 {$w0}, -1; mov.b32 {$w1}, -1; "
               "@p ld.relaxed.gpu.global.v2.b32 {{$w0}, {$w1}}, [{$r0}]; }")
LD_RLX_B32_P = ("{ .reg .pred p; setp.ne.s32 p, {$r1}, 0; mov.b32 {$w0}, -2147483648; "
                "@p ld.relaxed.gpu.global.b32 {$w0}, [{$r0}]; }")
ST_RLX_V4 = "st.relaxed.gpu.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};"
ST_RLX_V2 = "st.relaxed.gpu.global.v2.b32 [{$r0}], {{$r1}, {$r2}};"
ST_RLX_B32 = "st.relaxed.gpu.global.b32 [{$r0}], {$r1};"
NANOSLEEP = "nanosleep.u32 32;"
POLL_CAP = 1 << 20            # split exchange polls give up after this many re-polls (a hang would need a count mismatch
                              # between the histograms and the collect, which the exact bin bounds rule out)

TOPK = 2048
LPK = 16                      # keys per lane per warp step
CAPC = 65536                  # candidate list capacity per row ((key, position) pairs)
MAXM = 128                    # rows per call the prologue supports (4 per lane)
SHORT = 20 * 512              # short-row mode: rows of at most SHORT keys are selected by the finish from their keys
U = cutlass.Uint32
LV_DB = 5                     # radix digit bits per select level
LV_NB = 1 << LV_DB            # radix bins per level
POS_MASK = 0xFFFFF            # positions < 2^20 (the pool holds 1 << 20 slots); selected ascending as POS_MASK - pos
IKET = False
# the finish's rank select: a row whose threshold bin holds 1 .. RANK_MAX candidates (no tie-buffer overflow) takes
# its `need` entries by their exact ranks under (key desc, position asc) -- direct comparisons among the candidates
# compacted into shared memory -- instead of the radix levels (the same entries: modes 2 / 3 select exactly that
# order when the bin does not overflow); 0 = always the radix select
import os as _os  # noqa: E402
RANK_MAX = int(_os.environ.get("ATTN_RANK_MAX", "512"))
RANK_BUF = 2048               # the rank select's shared candidate buffer: pad[RANK_BUF .. + 2 RANK_MAX)


@cute.jit
def _push(name: cutlass.Constexpr[str]):
    if cutlass.const_expr(IKET):
        cute.experimental.iket.range_push(name)


@cute.jit
def _pop():
    if cutlass.const_expr(IKET):
        cute.experimental.iket.range_pop()


@cute.jit
def warp_incl(v: Int32, lane: Int32) -> Int32:
    x = v
    for k in cutlass.range_constexpr(5):
        y = cute.arch.shuffle_sync_up(x, offset=1 << k, mask=-1, mask_and_clamp=0)
        if lane >= (1 << k):
            x = x + y
    return x


class _Rows:
    """Row geometry shared by both kernels: request b = r // n, len = seq_lens[b] + r % n + 1."""

    def __init__(self, n: int, threads: int):
        self.n, self.THREADS, self.WARPS = n, threads, threads // WARP

    @cute.jit
    def row_len(self, r: Int32, seq_lens: cute.Tensor) -> Int32:
        b = r // self.n
        return seq_lens[b] + (r - b * self.n) + 1

    @cute.jit
    def cut64(self, state: cute.Tensor, base: Int32, need: Int32, lane: Int32):
        """(bin, count above it): the bin of state[base : base + 64] where the descending cumulative count reaches
        need (1 <= need <= the total). Lane l holds bins 63 - 2 l and 62 - 2 l."""
        pv = cute.make_rmem_tensor((2,), Int32)
        cute.autovec_copy(cute.make_tensor((state.iterator + (base + 62 - 2 * lane)).align(8), cute.make_layout((2,))), pv)
        hi = pv[1]
        v = pv[0] + hi
        incl = warp_incl(v, lane)
        ex = incl - v
        mask = cute.arch.vote_ballot_sync((ex < need) & (incl >= need))
        src = Int32(31) - cute.arch.clz(mask).to(Int32)
        upper = ex + hi >= need
        bn = (Int32(63) - 2 * lane) if upper else (Int32(62) - 2 * lane)
        ab = ex if upper else ex + hi
        return cute.arch.shuffle_sync(bn, src), cute.arch.shuffle_sync(ab, src)

    @cute.jit
    def cut12(self, state: cute.Tensor, r: Int32, lane: Int32):
        """(row r's 12-bit threshold bin, the count of keys above it) from its fine / coarse histograms."""
        sb = r * STATE_STRIDE
        cb, a1 = self.cut64(state, sb + ST_COARSE, Int32(TOPK), lane)
        fb, a2 = self.cut64(state, sb + cb * 64, Int32(TOPK) - a1, lane)
        return cb * 64 + fb, a1 + a2

    @cute.jit
    def cut10(self, state: cute.Tensor, r: Int32, lane: Int32):
        """(row r's 10-bit threshold bin = 12-bit bins >> 2, the count above it): the coarse bin, then its 16 groups of
        four fine bins (lane l < 16 holds group 15 - l)."""
        sb = r * STATE_STRIDE
        cb, a1 = self.cut64(state, sb + ST_COARSE, Int32(TOPK), lane)
        need = Int32(TOPK) - a1
        c = Int32(0)
        if lane < 16:
            pv = cute.make_rmem_tensor((4,), Int32)
            cute.autovec_copy(cute.make_tensor((state.iterator + (sb + cb * 64 + (15 - lane) * 4)).align(16),
                                               cute.make_layout((4,))), pv)
            c = (pv[0] + pv[1]) + (pv[2] + pv[3])
        incl = warp_incl(c, lane)
        ex = incl - c
        mask = cute.arch.vote_ballot_sync((ex < need) & (incl >= need))
        src = Int32(31) - cute.arch.clz(mask).to(Int32)
        src = src if src >= 0 else Int32(0)
        return cb * 16 + (Int32(15) - src), a1 + cute.arch.shuffle_sync(ex, src)

    @cute.jit
    def cut64_hg(self, hg: Int64, j: Int32, base: Int32, need: Int32, lane: Int32):
        """cut64 over HG words [base, base + 64) of split row j summed over the 8 ranks (the global histogram)."""
        lo, hi = hg_sum2(hg, j, base + 62 - 2 * lane)
        v = lo + hi
        incl = warp_incl(v, lane)
        ex = incl - v
        mask = cute.arch.vote_ballot_sync((ex < need) & (incl >= need))
        src = Int32(31) - cute.arch.clz(mask).to(Int32)
        upper = ex + hi >= need
        bn = (Int32(63) - 2 * lane) if upper else (Int32(62) - 2 * lane)
        ab = ex if upper else ex + hi
        return cute.arch.shuffle_sync(bn, src), cute.arch.shuffle_sync(ab, src)

    @cute.jit
    def bounds_hg(self, hg: Int64, j: Int32, bits: Int32, lane: Int32):
        """bounds() of split row j from the 8 ranks' partial histograms in HG (coarse at slot words 0 .. 63, level 0
        at 64 ..): cut12 / cut10 on the global sums, which only need the coarse bins and the 64 level-0 bins of the
        coarse cut bin (2 KB per rank)."""
        cb, a1 = self.cut64_hg(hg, j, Int32(0), Int32(TOPK), lane)
        bn = Int32(0)
        if bits == Int32(10):
            need = Int32(TOPK) - a1
            c = Int32(0)
            if lane < 16:
                c = hg_sum4(hg, j, 64 + cb * 64 + (15 - lane) * 4)
            incl = warp_incl(c, lane)
            ex = incl - c
            mask = cute.arch.vote_ballot_sync((ex < need) & (incl >= need))
            src = Int32(31) - cute.arch.clz(mask).to(Int32)
            src = src if src >= 0 else Int32(0)
            bn = cb * 16 + (Int32(15) - src)
        else:
            fb, a2 = self.cut64_hg(hg, j, 64 + cb * 64, Int32(TOPK) - a1, lane)
            bn = cb * 64 + fb
        return coarse_bin_lower_key(bn, bits), coarse_bin_lower_key(bn + 1, bits)

    @cute.jit
    def bounds(self, state: cute.Tensor, r: Int32, bits: Int32, lane: Int32):
        """Row r's threshold bin as the order-preserving fp32 key range [klo, khi) (the reference's v_lo / v_hi)."""
        bn = Int32(0)
        if bits == Int32(10):
            bn, _ = self.cut10(state, r, lane)
        else:
            bn, _ = self.cut12(state, r, lane)
        return coarse_bin_lower_key(bn, bits), coarse_bin_lower_key(bn + 1, bits)


CP_BULK_G2S = ("{ .reg .u64 g; cvta.to.global.u64 g, {$r1}; "
               "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [g], {$r2}, [{$r3}]; }")

LD_SHARED_V4 = "ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"


@cute.jit
def ld_shared_i32x4(ptr: cute.Pointer):
    """Four consecutive 32-bit keys (16-byte aligned) of shared memory."""
    a = ptr.toint().to(Int32)
    return cute.arch.inline_ptx(LD_SHARED_V4, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[a])


@cute.jit
def bulk_g2s(dst_smem: cute.Pointer, src_gmem: cute.Pointer, nbytes: Int32, mbar: cute.Pointer):
    cute.arch.inline_ptx(CP_BULK_G2S, read_only_args=[dst_smem.toint(), src_gmem.toint(), nbytes, mbar.toint()])


@cute.jit
def mc_st_v4(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32):
    """16 bytes at a MULTICAST address: lands in every rank's copy."""
    cute.arch.inline_ptx(MC_ST_V4, read_only_args=[addr, a, b, c, d])


@cute.jit
def mc_st_v2(addr: Int64, a: Int32, b: Int32):
    cute.arch.inline_ptx(MC_ST_V2, read_only_args=[addr, a, b])


@cute.jit
def mc_st_b32(addr: Int64, a: Int32):
    cute.arch.inline_ptx(MC_ST_B32, read_only_args=[addr, a])


@cute.jit
def ld_rlx_v4(addr: Int64):
    """Relaxed (L2-coherent) 16-byte load of words another rank writes."""
    return cute.arch.inline_ptx(LD_RLX_V4, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[addr])


@cute.jit
def ld_rlx_v2(addr: Int64):
    return cute.arch.inline_ptx(LD_RLX_V2, write_only_types=[Int32, Int32], read_only_args=[addr])


@cute.jit
def ld_rlx_b32(addr: Int64) -> Int32:
    return cute.arch.inline_ptx(LD_RLX_B32, write_only_types=[Int32], read_only_args=[addr])


@cute.jit
def ld_rlx_v4_p(addr: Int64, pred: Int32):
    """Predicated relaxed 16-byte load (-1 words when pred == 0): a re-poll issues every pending chunk back to back."""
    return cute.arch.inline_ptx(LD_RLX_V4_P, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[addr, pred])


@cute.jit
def ld_rlx_v2_p(addr: Int64, pred: Int32):
    return cute.arch.inline_ptx(LD_RLX_V2_P, write_only_types=[Int32, Int32], read_only_args=[addr, pred])


@cute.jit
def ld_rlx_b32_p(addr: Int64, pred: Int32) -> Int32:
    """(SEL_SENT when pred == 0)"""
    return cute.arch.inline_ptx(LD_RLX_B32_P, write_only_types=[Int32], read_only_args=[addr, pred])


@cute.jit
def st_rlx_v4(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32):
    cute.arch.inline_ptx(ST_RLX_V4, read_only_args=[addr, a, b, c, d])


@cute.jit
def st_rlx_v2(addr: Int64, a: Int32, b: Int32):
    cute.arch.inline_ptx(ST_RLX_V2, read_only_args=[addr, a, b])


@cute.jit
def st_rlx_b32(addr: Int64, a: Int32):
    cute.arch.inline_ptx(ST_RLX_B32, read_only_args=[addr, a])


@cute.jit
def nanosleep32():
    cute.arch.inline_ptx(NANOSLEEP)


@cute.jit
def poll_v4(addr: Int64, sent: Int32):
    """The 4 words at addr once none of them is the sentinel (relaxed re-polls)."""
    a0, a1, a2, a3 = ld_rlx_v4(addr)
    bad = Int32(0)
    if (a0 == sent) | (a1 == sent) | (a2 == sent) | (a3 == sent):
        bad = Int32(1)
    it = Int32(0)
    while (bad != Int32(0)) & (it < Int32(POLL_CAP)):
        nanosleep32()
        a0, a1, a2, a3 = ld_rlx_v4(addr)
        bad = Int32(0)
        if (a0 == sent) | (a1 == sent) | (a2 == sent) | (a3 == sent):
            bad = Int32(1)
        it = it + 1
    return a0, a1, a2, a3


@cute.jit
def hg_sum2(hg: Int64, j: Int32, idx: Int32):
    """(words idx, idx + 1) of split row j summed over the 8 ranks' HG slots: all 8 loads issued back to back, then
    only the pending ones re-polled (-1 = not written yet; counts are >= 0)."""
    va = cute.make_rmem_tensor((8,), Int32)
    vb = cute.make_rmem_tensor((8,), Int32)
    for q in cutlass.range_constexpr(8):
        x0, x1 = ld_rlx_v2(hg + Int64((q * SPLIT_ROWS + j) * HGW + idx) * Int64(4))
        va[q] = x0
        vb[q] = x1
    pend = Int32(0)
    for q in cutlass.range_constexpr(8):
        if (va[q] == Int32(-1)) | (vb[q] == Int32(-1)):
            pend = pend | Int32(1 << q)
    it = Int32(0)
    while (pend != Int32(0)) & (it < Int32(POLL_CAP)):
        nanosleep32()
        for q in cutlass.range_constexpr(8):
            x0, x1 = ld_rlx_v2_p(hg + Int64((q * SPLIT_ROWS + j) * HGW + idx) * Int64(4), (pend >> q) & 1)
            if ((pend >> q) & 1) != 0:
                va[q] = x0
                vb[q] = x1
                if (x0 != Int32(-1)) & (x1 != Int32(-1)):
                    pend = pend & ~Int32(1 << q)
        it = it + 1
    a = Int32(0)
    b = Int32(0)
    for q in cutlass.range_constexpr(8):
        a = a + va[q]
        b = b + vb[q]
    return a, b


@cute.jit
def hg_sum4(hg: Int64, j: Int32, idx: Int32):
    """hg_sum2 for the 4 words idx .. idx + 3 (16-byte aligned)."""
    v = cute.make_rmem_tensor((32,), Int32)
    for q in cutlass.range_constexpr(8):
        x0, x1, x2, x3 = ld_rlx_v4(hg + Int64((q * SPLIT_ROWS + j) * HGW + idx) * Int64(4))
        v[4 * q] = x0
        v[4 * q + 1] = x1
        v[4 * q + 2] = x2
        v[4 * q + 3] = x3
    pend = Int32(0)
    for q in cutlass.range_constexpr(8):
        if (v[4 * q] == Int32(-1)) | (v[4 * q + 1] == Int32(-1)) | (v[4 * q + 2] == Int32(-1)) | (v[4 * q + 3] == Int32(-1)):
            pend = pend | Int32(1 << q)
    it = Int32(0)
    while (pend != Int32(0)) & (it < Int32(POLL_CAP)):
        nanosleep32()
        for q in cutlass.range_constexpr(8):
            x0, x1, x2, x3 = ld_rlx_v4_p(hg + Int64((q * SPLIT_ROWS + j) * HGW + idx) * Int64(4), (pend >> q) & 1)
            if ((pend >> q) & 1) != 0:
                v[4 * q] = x0
                v[4 * q + 1] = x1
                v[4 * q + 2] = x2
                v[4 * q + 3] = x3
                if (x0 != Int32(-1)) & (x1 != Int32(-1)) & (x2 != Int32(-1)) & (x3 != Int32(-1)):
                    pend = pend & ~Int32(1 << q)
        it = it + 1
    t = Int32(0)
    for k in cutlass.range_constexpr(32):
        t = t + v[k]
    return t


class CollectKernel(_Rows):
    """Level-0 collect over the long rows' (len > 2048) 512-key slices, one 16-warp CTA per SM.

    The slices are weighted by their expected cost (short rows' slices are dense in hits: weight up to 4); CTA c takes
    the weight range [c W / G, (c + 1) W / G), each warp a contiguous sub-range. Prologue: warp 0 builds the weighted row
    table in shared memory (inputs only, before the PDL wait); then every warp starts its 3-deep ring of 2 KB bulk
    copies (keys -> shared memory, one mbarrier per slot) while the warps compute the threshold bins of the CTA's rows
    (warp scans of the coarse histogram, then of the fine bins of the coarse cut bin) as key ranges [klo, khi).
    Per slice, lane l holds keys 128 v + 4 l + j: bitmasks of the keys >= khi (emitted) and in [klo, khi) (candidates),
    then
    the hits go into the warp's shared staging buffers (positions | (key, pos)); a buffer that would overflow, a row
    change and the end flush them: ONE 64-bit atomic reserves both row ranges (the page ids of the emitted positions are
    gathered meanwhile), and the entries are copied out coalesced."""
    THREADS = 512
    SL = WARP * LPK            # 512 keys per slice
    S = 3                      # bulk-copy ring slots per warp
    ECAP = 512                 # staged emitted positions per warp
    CCAP = 512                 # staged candidates per warp

    def __init__(self, n: int, G: int, pf_bytes=(0, 0), short: bool = False, S: int = 3, diag: int = 0,
                 part_rank: int = -1, split_rank: int = -1, use_plan: bool = False):
        super().__init__(n, self.THREADS)
        self.use_plan = bool(use_plan)            # masks and cluster threshold from the call's plan (common.PlanRole)
        # part_rank >= 0 (request-partitioned indexer): only the rows of the requests this rank owns
        # (common.req_owner_mask); the others' slices are not collected
        self.part_rank = int(part_rank)
        # split_rank >= 0 (span-split indexer): the rows of split requests (common.req_split_mask) are collected over
        # this rank's cluster chunk only (positions stay absolute), against the cut of the global histograms (the 8
        # ranks' partials, exchanged through HG by the first collect CTAs); emits and candidates go to the row's local
        # lists as for any row (FinishKernel.finish_split)
        self.split_rank = int(split_rank)
        self.diag = diag                                   # DIAGNOSTIC (wrong output): 1 no classification, 2 no copies
        self.G = G
        self.S = S                                         # bulk-copy ring slots per warp
        self.LMIN = SHORT if short else TOPK              # rows of at most LMIN keys are not collected
        # pf_bytes: fire-and-forget L2 prefetch of the first pf_bytes[k] bytes of P_k (the later O / w_vc GEMMs'
        # weights) by every CTA's last warp before the PDL wait -- for small widths, where HBM idles through the
        # score pass and the select (the 64 KB chunks spread over all G CTAs: chunk j -> CTA j % G)
        self.pf_bytes = tuple(pf_bytes)

    @cute.jit
    def __call__(self, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor, seq_lens: cute.Tensor, bt: cute.Tensor,
                 sel: cute.Tensor, plan: cute.Tensor, hg: Int64, hg_mc: Int64, M: Int32, W: Int32, stream):
        self.kernel(keys, state, cand, seq_lens, bt, sel, sel, sel, plan, hg, hg_mc, M, W).launch(
            grid=[self.G, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.jit
    def call_pf(self, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor, seq_lens: cute.Tensor, bt: cute.Tensor,
                sel: cute.Tensor, P0: cute.Tensor, P1: cute.Tensor, plan: cute.Tensor, hg: Int64, hg_mc: Int64, M: Int32,
                W: Int32, stream):
        self.kernel(keys, state, cand, seq_lens, bt, sel, P0, P1, plan, hg, hg_mc, M, W).launch(
            grid=[self.G, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.jit
    def row_items(self, L: Int32) -> Int32:
        """512-key slices of a row the collect processes (short-row mode: rows of <= SHORT keys are the finish's)."""
        return Int32(0) if L <= self.LMIN else (L + self.SL - 1) // self.SL

    @cute.jit
    def row_weight(self, L: Int32) -> Int32:
        x = cute.math.exp2(Float32(-0.59) * cute.math.log2(L.to(Float32))) * Float32(2720.0)
        xi = x.to(Int32)
        return Int32(4) + (xi if xi < 28 else Int32(28))

    @cute.jit
    def row_at(self, w: Int32, wpre: cute.Tensor, M: Int32, lane: Int32) -> Int32:
        """The row whose weight range [wpre[r], wpre[r + 1]) holds w (0 <= w < total weight)."""
        r = Int32(0)
        for k in cutlass.range_constexpr(MAXM // WARP):
            rr = k * WARP + lane
            hit = False
            if rr < M:
                hit = (wpre[rr] <= w) & (wpre[rr + 1] > w)
            mask = cute.arch.vote_ballot_sync(hit)
            if mask != 0:
                r = Int32(k * WARP + 31) - cute.arch.clz(mask).to(Int32)
        return r

    @cute.jit
    def adv(self, r: Int32, q: Int32, wpre: cute.Tensor, nitm: cute.Tensor, M: Int32):
        """The slice after (r, q): the next one of row r, else slice 0 of the next row that has slices."""
        q = q + 1
        if q >= nitm[r]:
            q = Int32(0)
            r = r + 1
            while (r < M) & (wpre[r + 1] == wpre[r]):
                r = r + 1
        return r, q

    @cute.jit
    def ptr_load(self, r: Int32, wpre: cute.Tensor, nitm: cute.Tensor, wrow: cute.Tensor, M: Int32):
        """Row r's (slices, start weight, weight per slice), cached in registers by a slice pointer; a row past the
        last one gets no slices and the start weight INT_MAX."""
        ni = Int32(0)
        ws = Int32(0x7FFFFFFF)
        wr = Int32(0)
        if r < M:
            ni = nitm[r]
            ws = wpre[r]
            wr = wrow[r]
        return ni, ws, wr

    @cute.jit
    def ptr_adv(self, r: Int32, q: Int32, ni: Int32, ws: Int32, wr: Int32, wpre: cute.Tensor, nitm: cute.Tensor,
                wrow: cute.Tensor, M: Int32):
        """adv() on a register-cached pointer (r, q | ni, ws, wr): shared-memory reads only at a row change."""
        q = q + 1
        if q >= ni:
            q = Int32(0)
            r = r + 1
            while (r < M) & (wpre[r + 1] == wpre[r]):
                r = r + 1
            ni, ws, wr = self.ptr_load(r, wpre, nitm, wrow, M)
        return r, q, ni, ws, wr

    @cute.jit
    def sstart(self, r: Int32, q: Int32, wpre: cute.Tensor, wrow: cute.Tensor, M: Int32) -> Int32:
        """Start weight of slice (r, q) (INT_MAX past the last row)."""
        s = Int32(0x7FFFFFFF)
        if r < M:
            s = wpre[r] + q * wrow[r]
        return s

    @cute.jit
    def issue(self, r: Int32, q: Int32, slot: Int32, ring: cute.Tensor, mbar: cute.Pointer, keys: cute.Tensor, KS: Int32,
              warp: Int32, lane: Int32, pofs: cute.Tensor):
        """Bulk copy of slice (r, q)'s keys (the row buffer is KS long; the row's scan starts at position pofs[r]) into
        this warp's ring slot."""
        if (lane == 0) & cutlass.const_expr(not (self.diag & 2)):
            p0 = pofs[r] + q * self.SL
            nk = KS - p0
            nk = nk if nk < self.SL else Int32(self.SL)
            cute.arch.mbarrier_arrive_and_expect_tx(mbar + slot, nk * 4)
            bulk_g2s(ring.iterator + (warp * self.S + slot) * self.SL, keys.iterator + (r * KS + p0), nk * 4,
                     mbar + slot)

    @cute.jit
    def flush(self, r: Int32, be: Int32, bc: Int32, ebuf: cute.Tensor, cbuf: cute.Tensor, state: cute.Tensor,
              cand: cute.Tensor, bt: cute.Tensor, sel: cute.Tensor, W: Int32, warp: Int32, lane: Int32):
        """Reserve row r's output / candidate ranges for the staged entries (one 64-bit atomic) and copy them out
        (emitted: the slot; candidates: (key, position)); the page-id gathers of a batch (8 entries per lane) are all
        issued before the reservation's result is used."""
        _push("c_flush")
        FL = 8
        b = r // self.n
        base = Int64(0)
        if lane == 0:
            add = (Int64(bc) << 32) | Int64(be)
            cptr = cute.recast_ptr(state.iterator + (r * STATE_STRIDE + ST_BASE + ST_OUT), dtype=Int64)
            base = cute.arch.atomic_add(cptr, add, sem="relaxed", scope="gpu")
        eb = warp * self.ECAP
        cb = warp * self.CCAP
        nmax = be if be > bc else bc
        for jb in cutlass.range(0, nmax, FL * WARP):
            pv = cute.make_rmem_tensor((FL,), Int32)
            sv = cute.make_rmem_tensor((FL,), Int32)
            kc = cute.make_rmem_tensor((FL,), Int32)
            pc = cute.make_rmem_tensor((FL,), Int32)
            for u in cutlass.range_constexpr(FL):
                j = jb + u * WARP + lane
                x = ebuf[eb + (j if j < be else Int32(0))]
                pv[u] = x if j < be else Int32(0)
                y = cbuf[cb + (j if j < bc else Int32(0))]
                kc[u] = (y & Int64(0xFFFFFFFF)).to(Int32)
                pc[u] = (y >> 32).to(Int32) if j < bc else Int32(0)
            for u in cutlass.range_constexpr(FL):
                sv[u] = bt[b * W + (pv[u] >> 6)]
            lo = cute.arch.shuffle_sync((base & Int64(0xFFFFFFFF)).to(Int32), 0)
            hi = cute.arch.shuffle_sync((base >> 32).to(Int32), 0)
            for u in cutlass.range_constexpr(FL):
                j = jb + u * WARP + lane
                # (the reference caps the above-bin emits at topk as well: its count_gt guard)
                if (j < be) & (lo + j < TOPK):
                    sel[r * TOPK + lo + j] = sv[u] * 64 + (pv[u] & 63)
                if (j < bc) & (hi + j < CAPC):
                    cp = cute.recast_ptr((cand.iterator + (r * CAPC + hi + j) * 2).align(8), dtype=Int64)
                    cute.make_tensor(cp, cute.make_layout((1,)))[0] = ((Int64(pc[u]) << 32)
                                                                       | (Int64(kc[u]) & Int64(0xFFFFFFFF)))
        cute.arch.sync_warp()
        _pop()

    @cute.kernel
    def kernel(self, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor, seq_lens: cute.Tensor, bt: cute.Tensor,
               sel: cute.Tensor, P0: cute.Tensor, P1: cute.Tensor, plan: cute.Tensor, hg: Int64, hg_mc: Int64, M: Int32,
               W: Int32):
        c, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        KS = W * 64
        S, SL, NWP = self.S, self.SL, self.WARPS
        if cutlass.const_expr(self.pf_bytes[0] > 0 or self.pf_bytes[1] > 0):
            if warp == NWP - 1:
                if cutlass.const_expr(self.pf_bytes[0] > 0):
                    l2_prefetch(P0, self.pf_bytes[0], lane * self.G + c, self.G * WARP)
                if cutlass.const_expr(self.pf_bytes[1] > 0):
                    l2_prefetch(P1, self.pf_bytes[1], lane * self.G + c, self.G * WARP)

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[Int64, NWP * S]
            wpre: cute.struct.Align[cute.struct.MemRange[Int32, MAXM + 4], 16]
            lens: cute.struct.Align[cute.struct.MemRange[Int32, MAXM], 16]
            wrow: cute.struct.Align[cute.struct.MemRange[Int32, MAXM], 16]
            klos: cute.struct.Align[cute.struct.MemRange[Int32, MAXM], 16]
            khis: cute.struct.Align[cute.struct.MemRange[Int32, MAXM], 16]
            misc: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]
            pofs: cute.struct.Align[cute.struct.MemRange[Int32, MAXM], 16]       # the row's first scanned position
            nitm: cute.struct.Align[cute.struct.MemRange[Int32, MAXM], 16]       # the row's slices
            splt: cute.struct.Align[cute.struct.MemRange[Int32, MAXM], 16]       # 1: a split row
            ring: cute.struct.Align[cute.struct.MemRange[Int32, NWP * S * SL], 128]
            ebuf: cute.struct.Align[cute.struct.MemRange[Int32, NWP * self.ECAP], 16]
            cbuf: cute.struct.Align[cute.struct.MemRange[Int64, NWP * self.CCAP], 16]

        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        pofs = st.pofs.get_tensor(cute.make_layout((MAXM,)))
        nitm = st.nitm.get_tensor(cute.make_layout((MAXM,)))
        spt = st.splt.get_tensor(cute.make_layout((MAXM,)))
        mbar = st.mbar.data_ptr() + warp * S
        wpre = st.wpre.get_tensor(cute.make_layout((MAXM + 4,)))
        lens = st.lens.get_tensor(cute.make_layout((MAXM,)))
        wrow = st.wrow.get_tensor(cute.make_layout((MAXM,)))
        klos = st.klos.get_tensor(cute.make_layout((MAXM,)))
        khis = st.khis.get_tensor(cute.make_layout((MAXM,)))
        misc = st.misc.get_tensor(cute.make_layout((4,)))
        ring = st.ring.get_tensor(cute.make_layout((NWP * S * SL,)))
        ebuf = st.ebuf.get_tensor(cute.make_layout((NWP * self.ECAP,)))
        cbuf = st.cbuf.get_tensor(cute.make_layout((NWP * self.CCAP,)))
        _push("c_prologue")
        if lane == 0:
            for s in cutlass.range_constexpr(S):
                cute.arch.mbarrier_init(mbar + s, 1)
            cute.arch.mbarrier_init_fence()
        # ---- weighted row table (inputs only: before the PDL wait)
        if warp == 0:
            own = Int32(-1)
            sp = Int32(0)
            if cutlass.const_expr(self.use_plan):
                if cutlass.const_expr(self.split_rank >= 0):
                    sp = plan[2]
                if cutlass.const_expr(self.part_rank >= 0):
                    own = plan[0]
            else:
                if cutlass.const_expr(self.split_rank >= 0):
                    sp = req_split_mask(seq_lens, (M + self.n - 1) // self.n, self.n, lane)
                if cutlass.const_expr(self.part_rank >= 0):
                    own = req_owner_mask(seq_lens, (M + self.n - 1) // self.n, self.n, self.part_rank, lane, sp)
            run = Int32(0)
            for k in cutlass.range_constexpr(MAXM // WARP):
                rr = k * WARP + lane
                L = Int32(0)
                wv = Int32(0)
                wr = Int32(0)
                pf = Int32(0)
                ni = Int32(0)
                isp = Int32(0)
                if rr < M:
                    L = self.row_len(rr, seq_lens)
                    Lt = L                                 # (the row's true length: the slice cost model)
                    if cutlass.const_expr(self.part_rank >= 0):
                        if ((own >> (rr // self.n)) & 1) == 0:
                            L = Int32(0)                       # another rank's row: no slices here
                    if cutlass.const_expr(self.split_rank >= 0):
                        if ((sp >> (rr // self.n)) & 1) != 0:
                            # split row: this rank's cluster chunk [P0, min(P1, L)) of it only
                            s0, cs = split_span_range(seq_lens[rr // self.n], self.n, Int32(self.split_rank))
                            pf = s0 * 128
                            e = (s0 + cs) * 128
                            e = e if e < Lt else Lt
                            L = e - pf
                            L = L if L > Int32(0) else Int32(0)
                            isp = Int32(1)
                    if L > Int32(0):
                        wr = self.row_weight(Lt)
                        ni = self.row_items(L)
                        if isp != Int32(0):
                            ni = (L + self.SL - 1) // self.SL
                        wv = ni * wr
                inc = warp_incl(wv, lane)
                if rr < M:
                    wpre[rr] = run + inc - wv
                    lens[rr] = L
                    wrow[rr] = wr
                    pofs[rr] = pf
                    nitm[rr] = ni
                    spt[rr] = isp
                run = run + cute.arch.shuffle_sync(inc, WARP - 1)
            if lane == 0:
                wpre[M] = run
            cute.arch.sync_warp()
            # the reference top-k's cluster threshold over every row's length (common.plan_threshold)
            # (over the true lengths of every row: the partitioned table holds 0 for other ranks' rows)
            cthr = Int32(0)
            if cutlass.const_expr(self.use_plan):
                cthr = plan[1]
            else:
                cthr = plan_threshold(lambda rr: self.row_len(rr, seq_lens), M, lane)
            if lane == 0:
                misc[0] = cthr
                misc[1] = sp
        cute.arch.barrier()
        Wt = wpre[M]
        cthr_all = misc[0]
        sp_all = misc[1]
        NW = self.G * NWP
        gw = c * NWP + warp
        w0 = ((Int64(gw) * Int64(Wt)) // Int64(NW)).to(Int32)
        w1 = ((Int64(gw + 1) * Int64(Wt)) // Int64(NW)).to(Int32)
        cw0 = ((Int64(c) * Int64(Wt)) // Int64(self.G)).to(Int32)
        cw1 = ((Int64(c + 1) * Int64(Wt)) // Int64(self.G)).to(Int32)
        # this warp's first slice: the first one whose start weight is >= w0
        rp = Int32(0)
        qp = Int32(0)
        if w1 > w0:
            rp = self.row_at(w0, wpre, M, lane)
            wr = wrow[rp]
            qp = (w0 - wpre[rp] + wr - 1) // wr
            if qp >= nitm[rp]:
                rp, qp = self.adv(rp, qp - 1, wpre, nitm, M)
        valid_p = (w1 > w0) & (self.sstart(rp, qp, wpre, wrow, M) < w1)
        _pop()
        _push("c_wait")
        cute.arch.griddepcontrol_wait()
        _pop()
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.split_rank >= 0):
            # span-split rows: CTA c multicasts this rank's partial histograms (the score pass's, complete after the
            # wait) of the c-th split row into slot `rank` of every rank's HG buffer, before it polls anything (every
            # collect CTA is resident by then: the finish only launches once all of them passed their wait)
            nsr = cute.arch.popc(sp_all) * self.n
            if c < nsr:
                qreq = c // self.n
                bsel = Int32(0)
                seen = Int32(0)
                for bb in cutlass.range_constexpr(32):
                    if ((sp_all >> bb) & 1) != 0:
                        if seen == qreq:
                            bsel = Int32(bb)
                        seen = seen + 1
                jrow = bsel * self.n + (c - qreq * self.n)
                tid = warp * WARP + lane
                me = hg_mc + Int64((self.split_rank * SPLIT_ROWS + jrow) * HGW) * Int64(4)
                sb0 = jrow * STATE_STRIDE
                for h2 in cutlass.range_constexpr(2):
                    w4 = cute.make_rmem_tensor((4,), Int32)
                    cute.autovec_copy(cute.make_tensor((state.iterator + (sb0 + 8 * tid + 4 * h2)).align(16),
                                                       cute.make_layout((4,))), w4)
                    mc_st_v4(me + Int64(64 + 8 * tid + 4 * h2) * Int64(4), w4[0], w4[1], w4[2], w4[3])
                if tid < 16:
                    w4 = cute.make_rmem_tensor((4,), Int32)
                    cute.autovec_copy(cute.make_tensor((state.iterator + (sb0 + ST_COARSE + 4 * tid)).align(16),
                                                       cute.make_layout((4,))), w4)
                    mc_st_v4(me + Int64(4 * tid) * Int64(4), w4[0], w4[1], w4[2], w4[3])
        # ---- the ring's first copies, then the cut bins of the CTA's rows (warp-parallel); both slice pointers keep
        # their row's geometry in registers (shared-memory reads only at row changes)
        ri = rp
        qi = qp
        nii, wsi, wri = self.ptr_load(ri, wpre, nitm, wrow, M)
        valid_i = valid_p
        for s in cutlass.range_constexpr(S):
            if valid_i:
                self.issue(ri, qi, Int32(s), ring, mbar, keys, KS, warp, lane, pofs)
                ri, qi, nii, wsi, wri = self.ptr_adv(ri, qi, nii, wsi, wri, wpre, nitm, wrow, M)
                valid_i = wsi + qi * wri < w1
        _push("c_cut")
        if cw1 > cw0:
            ra = self.row_at(cw0, wpre, M, lane)
            rb = self.row_at(cw1 - 1, wpre, M, lane)
            for j in cutlass.range(ra + warp, rb + 1, NWP):
                if wpre[j + 1] > wpre[j]:
                    if spt[j] != Int32(0):
                        # split row: the cut of the global histograms (the 8 ranks' partials in HG), path bits of
                        # its true length
                        bj = row_bits(self.row_len(j, seq_lens), M, W, cthr_all)
                        klo, khi = self.bounds_hg(hg, j, bj, lane)
                        if lane == 0:
                            klos[j] = klo.bitcast(Int32)
                            khis[j] = khi.bitcast(Int32)
                            state[j * STATE_STRIDE + ST_BASE + ST_BITS] = bj
                    else:
                        bj = row_bits(lens[j], M, W, cthr_all)
                        klo, khi = self.bounds(state, j, bj, lane)
                        if lane == 0:
                            klos[j] = klo.bitcast(Int32)
                            khis[j] = khi.bitcast(Int32)
                            state[j * STATE_STRIDE + ST_BASE + ST_BITS] = bj      # (every CTA of the row: same value)
        cute.arch.barrier()
        _pop()
        if valid_p:
            nip, wsp, wrp = self.ptr_load(rp, wpre, nitm, wrow, M)
            cur = rp
            L = lens[rp]
            pr0 = pofs[rp]                                 # the row's first scanned position (split rows: P0)
            lo_t = klos[rp].bitcast(U)
            hi_t = khis[rp].bitcast(U)
            be = Int32(0)
            bc = Int32(0)
            it = Int32(0)
            kv = cute.make_rmem_tensor((LPK,), Int32)
            while valid_p:
                slot = it % S
                if cutlass.const_expr(not (self.diag & 2)):
                    cute.arch.mbarrier_wait(mbar + slot, (it // S) & 1)
                _push("c_step")
                sb = (warp * S + slot) * SL
                for v in cutlass.range_constexpr(4):
                    a0, a1, a2, a3 = ld_shared_i32x4((ring.iterator + (sb + 128 * v + 4 * lane)).align(16))
                    kv[4 * v] = a0
                    kv[4 * v + 1] = a1
                    kv[4 * v + 2] = a2
                    kv[4 * v + 3] = a3
                p0 = qp * SL
                if cutlass.const_expr(self.diag & 1):
                    kv.fill(0)
                me = Int32(0)
                mg = Int32(0)
                for i in cutlass.range_constexpr(LPK):
                    k = kv[i].bitcast(U)
                    if k >= hi_t:
                        me = me | Int32(1 << i)
                    if k >= lo_t:
                        mg = mg | Int32(1 << i)
                if p0 + SL > L:
                    # the row's last slice: positions p0 + 128 v + 4 l + j >= L are not keys of this row
                    lim = L - p0 - 4 * lane
                    vm = Int32(0)
                    for v in cutlass.range_constexpr(4):
                        cnt = lim - 128 * v
                        cnt = cnt if cnt < 4 else Int32(4)
                        cnt = cnt if cnt > 0 else Int32(0)
                        vm = vm | (((Int32(1) << cnt) - 1) << (4 * v))
                    me = me & vm
                    mg = mg & vm
                mc = mg & ~me
                pk = cute.arch.popc(me) + (cute.arch.popc(mc) << 16)
                tot = cute.arch.warp_redux_sync(pk, "add")
                if tot != 0:
                    te = tot & 0xFFFF
                    tc = tot >> 16
                    if (be + te > self.ECAP) | (bc + tc > self.CCAP):
                        self.flush(cur, be, bc, ebuf, cbuf, state, cand, bt, sel, W, warp, lane)
                        be = Int32(0)
                        bc = Int32(0)
                    pre = warp_incl(pk, lane) - pk
                    oe = warp * self.ECAP + be + (pre & 0xFFFF)
                    oc = warp * self.CCAP + bc + (pre >> 16)
                    pl = pr0 + p0 + 4 * lane
                    m = me
                    while m != 0:
                        i = Int32(31) - cute.arch.clz(m).to(Int32)
                        m = m ^ (Int32(1) << i)
                        ebuf[oe] = pl + 128 * (i >> 2) + (i & 3)
                        oe = oe + 1
                    m = mc
                    while m != 0:
                        i = Int32(31) - cute.arch.clz(m).to(Int32)
                        m = m ^ (Int32(1) << i)
                        wo = 128 * (i >> 2) + (i & 3)
                        kk = ring[sb + 4 * lane + wo]
                        cbuf[oc] = (Int64(pl + wo) << 32) | (Int64(kk) & Int64(0xFFFFFFFF))
                        oc = oc + 1
                    be = be + te
                    bc = bc + tc
                if (qp == 0) & (lane == 0):
                    # the threshold bin's key range, for the finish
                    state[rp * STATE_STRIDE + ST_BASE + ST_KLO] = lo_t.bitcast(Int32)
                    state[rp * STATE_STRIDE + ST_BASE + ST_KHI] = hi_t.bitcast(Int32)
                _pop()
                cute.arch.sync_warp()
                # refill this slot, advance
                if valid_i:
                    self.issue(ri, qi, slot, ring, mbar, keys, KS, warp, lane, pofs)
                    ri, qi, nii, wsi, wri = self.ptr_adv(ri, qi, nii, wsi, wri, wpre, nitm, wrow, M)
                    valid_i = wsi + qi * wri < w1
                rp, qp, nip, wsp, wrp = self.ptr_adv(rp, qp, nip, wsp, wrp, wpre, nitm, wrow, M)
                valid_p = wsp + qp * wrp < w1
                if valid_p & (rp != cur):
                    if be + bc > 0:
                        self.flush(cur, be, bc, ebuf, cbuf, state, cand, bt, sel, W, warp, lane)
                    be = Int32(0)
                    bc = Int32(0)
                    cur = rp
                    L = lens[rp]
                    pr0 = pofs[rp]
                    lo_t = klos[rp].bitcast(U)
                    hi_t = khis[rp].bitcast(U)
                it = it + 1
            if be + bc > 0:
                self.flush(cur, be, bc, ebuf, cbuf, state, cand, bt, sel, W, warp, lane)


class FinishKernel(_Rows):
    THREADS = 512
    FK = 20                                                # candidates per thread per batch
    FB = FK * THREADS

    def __init__(self, n: int, short: bool = False, alone: bool = False, kc=None, part_rank: int = -1,
                 split_rank: int = -1, use_plan: bool = False):
        super().__init__(n, self.THREADS)
        self.use_plan = bool(use_plan)            # masks and cluster threshold from the call's plan (common.PlanRole)
        # part_rank >= 0 (request-partitioned indexer, never with short-row mode): the long rows of other ranks'
        # requests are left to their owners (gip_seam.SelGather brings their selections)
        self.part_rank = int(part_rank)
        assert self.part_rank < 0 or not short
        # split_rank >= 0 (span-split indexer): the rows of split requests are finished on every rank (finish_split)
        self.split_rank = int(split_rank)
        # kc: a gemm.GemmSwapAB (fp8_mla, b_prewait, epi_chunk) run as extra CTAs of this launch (block index >= M):
        # the w_kc absorption, whose inputs are >= 2 grids back, on the SMs the rows leave free (call_kc)
        self.kc = kc
        # short-row mode (for batches without long rows): rows of TOPK < L <= SHORT are selected here, from their keys,
        # before the PDL wait (everything they need is two grids back); the collect skips them
        self.LMIN = SHORT if short else TOPK
        # alone: no collect launch at all (every row is short: W * 64 <= SHORT); the score pass is then the direct
        # predecessor, so the keys may only be read after the PDL wait
        self.ALONE = bool(alone)

    @cute.jit
    def __call__(self, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor, seq_lens: cute.Tensor, bt: cute.Tensor,
                 sel: cute.Tensor, plan: cute.Tensor, sel_buf: Int64, sel_mc: Int64, xc_buf: Int64, xc_mc: Int64,
                 cnt_buf: Int64, cnt_mc: Int64, hg_buf: Int64, M: Int32, W: Int32, stream):
        self.kernel(keys, state, cand, seq_lens, bt, sel, plan, sel_buf, sel_mc, xc_buf, xc_mc, cnt_buf, cnt_mc, hg_buf,
                    M, W).launch(grid=[M, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.jit
    def call_kc(self, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor, seq_lens: cute.Tensor, bt: cute.Tensor,
                sel: cute.Tensor, Wk: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, M: Int32, W: Int32, stream):
        g = self.kc
        tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b = g.setup(Wk, X, M)
        self.kernel_kc(keys, state, cand, seq_lens, bt, sel, M, W, Y, tiled_mma, sA_layout, sB_layout, tma_atom_a,
                       tma_tensor_a, tma_atom_b, tma_tensor_b).launch(
            grid=[M + g.ntiles, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel_kc(self, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor, seq_lens: cute.Tensor,
                  bt: cute.Tensor, sel: cute.Tensor, M: Int32, W: Int32, Y: cute.Tensor, tiled_mma: cute.TiledMma,
                  sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout, tma_atom_a: cute.CopyAtom,
                  mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        r, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if r >= M:
            self.kc.body(Y, Y, Y, M, tiled_mma, sA_layout, sB_layout, tma_atom_a, mA_tma, tma_atom_b, mB_tma, tid,
                         r - M, Int32(0), warp, (Y, Y, Y, Y, Y, Y))
        else:
            self.rows(keys, state, cand, seq_lens, bt, sel, sel, M, W,
                      (Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0)))

    @cute.kernel
    def kernel(self, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor, seq_lens: cute.Tensor, bt: cute.Tensor,
               sel: cute.Tensor, plan: cute.Tensor, sel_buf: Int64, sel_mc: Int64, xc_buf: Int64, xc_mc: Int64,
               cnt_buf: Int64, cnt_mc: Int64, hg_buf: Int64, M: Int32, W: Int32):
        self.rows(keys, state, cand, seq_lens, bt, sel, plan, M, W,
                  (sel_buf, sel_mc, xc_buf, xc_mc, cnt_buf, cnt_mc, hg_buf))

    @cute.jit
    def rows(self, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor, seq_lens: cute.Tensor, bt: cute.Tensor,
             sel: cute.Tensor, plan: cute.Tensor, M: Int32, W: Int32, xb):
        tid, _, _ = cute.arch.thread_idx()
        r, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        KS = W * 64
        smem = cutlass.utils.SmemAllocator()
        res = smem.allocate_tensor(Int32, cute.make_layout((16,)), byte_alignment=16)
        h = smem.allocate_tensor(Int32, cute.make_layout((LV_NB,)), byte_alignment=16)
        ordt = smem.allocate_tensor(Int32, cute.make_layout((16,)), byte_alignment=16)
        # occupancy pad: > half an SM's shared memory, so the rows' CTAs spread over distinct SMs (at 64 registers two
        # 512-thread CTAs would fit one SM, and the CTAs launched as the collect drains doubled up on the first free SMs)
        pad = smem.allocate_tensor(Int32, cute.make_layout((30 * 1024,)), byte_alignment=16)   # + short rows' page ids
        L = self.row_len(r, seq_lens)
        b = r // self.n
        own = Int32(-1)
        sp = Int32(0)
        if cutlass.const_expr(self.use_plan):
            if cutlass.const_expr(self.split_rank >= 0):
                sp = plan[2]
            if cutlass.const_expr(self.part_rank >= 0):
                own = plan[0]
        else:
            if cutlass.const_expr(self.split_rank >= 0):
                sp = req_split_mask(seq_lens, M // self.n, self.n, lane)                 # inputs: before the wait
            if cutlass.const_expr(self.part_rank >= 0):
                own = req_owner_mask(seq_lens, M // self.n, self.n, self.part_rank, lane, sp)
        if L <= self.LMIN:
            # everything a short row needs (its keys and level-0 histograms: the score pass, two grids back; the
            # block table: an input) is visible before the PDL wait: select it while the collect runs, then wait
            # (the grid still completes after the collect)
            if cutlass.const_expr(self.ALONE):
                cute.arch.griddepcontrol_wait()
            if L <= TOPK:
                for jj in cutlass.range_constexpr(TOPK // self.THREADS):
                    j = jj * self.THREADS + tid
                    v = Int32(-1)
                    if j < L:
                        v = bt[b * W + (j >> 6)] * 64 + (j & 63)
                    sel[r * TOPK + j] = v
            else:
                self.finish_short(r, b, L, M, W, keys, state, seq_lens, bt, sel, KS, res, h, pad, tid, lane, warp, ordt,
                                  plan)
            cute.arch.griddepcontrol_launch_dependents()
            _push("f_wait")
            cute.arch.griddepcontrol_wait()
            _pop()
        else:
            _push("f_wait")
            cute.arch.griddepcontrol_wait()
            _pop()
            cute.arch.griddepcontrol_launch_dependents()
            if ((sp >> b) & 1) != 0:
                if cutlass.const_expr(self.split_rank >= 0):
                    self.finish_split(r, b, L, keys, state, cand, seq_lens, bt, sel, W, KS, res, h, tid, lane, warp,
                                      ordt, xb, pad)
            elif ((own >> b) & 1) != 0:
                self.finish(r, b, L, M, keys, state, cand, seq_lens, bt, sel, W, KS, res, h, tid, lane, warp, ordt,
                            pad)

    @cute.jit
    def wcut(self, h: cute.Tensor, base: Int32, nb: cutlass.Constexpr[int], need: Int32, lane: Int32):
        """ONE warp: the bin of h[base : base + nb] (nb <= 32) where the descending cumulative count reaches need
        (1 <= need <= the total): (bin, count above it). Lane l holds bin nb - 1 - l; a warp scan + ballot finds it."""
        c = Int32(0)
        if lane < nb:
            c = h[base + nb - 1 - lane]
        incl = warp_incl(c, lane)
        ex = incl - c
        mask = cute.arch.vote_ballot_sync((ex < need) & (incl >= need))
        src = Int32(31) - cute.arch.clz(mask).to(Int32)
        src = src if src >= 0 else Int32(0)
        return Int32(nb - 1) - src, cute.arch.shuffle_sync(ex, src)

    # ------------------------------------------------------------------------------------------------- the select
    # Candidates live in registers as (ck, cp) = (order-preserving key, position; -1 = no candidate). Three radix
    # selects, each descending over 16-bin levels of a 32-bit value v(k, p) restricted to an active set:
    #   mode 1  v = POS_MASK - p over every candidate, need 2048       (only when the bin overflows the tie buffer:
    #                                                                  the reference keeps its 2048 earliest positions)
    #   mode 2  v = k - klo over the kept candidates, need = TOPK - emitted
    #   mode 3  v = POS_MASK - p over the kept candidates whose k - klo equals mode 2's exact cut (ties by position)
    # A select returns (prefix, shift, need left at the cut bin, done): done = the cut bin is taken whole.

    @cute.jit
    def _arrival(self, p: Int32, arr):
        """The reference tie buffer's fill order of candidate position p as a descending-select value (larger = kept
        first). Register / streaming path (arr chunk 0): position order. Cluster path: the 8 ranks' contiguous chunks
        of `chunk` positions arrive in the order ordt[rank] (rank 0, the primary, first), each in position order."""
        chunk, ordt = arr
        v = (Int32(POS_MASK) - p).bitcast(U)
        if chunk > Int32(0):
            rk = p // chunk
            rk = rk if rk < Int32(7) else Int32(7)
            v = ((Int32(7) - ordt[rk]).bitcast(U) << U(17)) | (U(0x1FFFF) - (p - rk * chunk).bitcast(U))
        return v

    @cute.jit
    def _value(self, mode: cutlass.Constexpr[int], k: Int32, p: Int32, klo, arr, avj=None):
        """avj: the candidate's precomputed arrival value (register path) or None (computed here)."""
        v = U(0)
        if cutlass.const_expr(mode == 2):
            v = k.bitcast(U) - klo
        elif cutlass.const_expr(mode == 1):
            if cutlass.const_expr(avj is None):
                v = self._arrival(p, arr)
            else:
                v = avj.bitcast(U)
        else:
            v = (Int32(POS_MASK) - p).bitcast(U)
        return v

    @cute.jit
    def _active(self, mode: cutlass.Constexpr[int], k: Int32, p: Int32, klo, sel1, sel2, arr, keptj=None):
        """Candidate (k, p) takes part in a mode's select (sel1 = mode 1's (ovf, prefix, shift), sel2 = mode 2's
        (prefix, shift)). keptj: the candidate's precomputed "in the capped tie buffer" bit (register path) or None
        (from sel1 here: its arrival value, an integer division on the cluster path)."""
        ok = p >= 0
        if cutlass.const_expr(mode >= 2):
            if cutlass.const_expr(keptj is None):
                ovf, p1, s1 = sel1
                v1 = self._arrival(p, arr)
                kept = (v1 >> s1.bitcast(U)) >= (p1 >> s1.bitcast(U))
                ok = ok & ((ovf == Int32(0)) | kept)
            else:
                ok = ok & (keptj != Int32(0))
        if cutlass.const_expr(mode == 3):
            p2, s2 = sel2
            ok = ok & ((k.bitcast(U) - klo) == p2)
        return ok

    @cute.jit
    def _count(self, mode: cutlass.Constexpr[int], ck: cute.Tensor, cp: cute.Tensor, h: cute.Tensor, sh: Int32,
               psh: Int32, pfx, first, klo, sel1, sel2, arr, pre=None):
        """This thread's active candidates matching the prefix decided so far (bits >= psh, the previous level's
        shift), counted in h by digit (v >> sh) & (LV_NB - 1)."""
        shu = sh.bitcast(U)
        pshu = psh.bitcast(U)
        for k in cutlass.range_constexpr(self.FK):
            avj = None
            keptj = None
            if cutlass.const_expr(pre is not None):
                avj = pre[0][k]
                keptj = (pre[1] >> k) & 1
            v = self._value(mode, ck[k], cp[k], klo, arr, avj)
            ok = self._active(mode, ck[k], cp[k], klo, sel1, sel2, arr, keptj)
            if first == Int32(0):
                ok = ok & ((v >> pshu) == (pfx >> pshu))
            if ok:
                cute.arch.atomic_add(h.iterator + ((v >> shu) & U(LV_NB - 1)).bitcast(Int32), Int32(1), sem="relaxed",
                                     scope="cta")

    @cute.jit
    def _select(self, mode: cutlass.Constexpr[int], hb: Int32, need: Int32, ck: cute.Tensor, cp: cute.Tensor,
                res: cute.Tensor, h: cute.Tensor, lane: Int32, warp: Int32, klo, sel1, sel2, reload, arr, pre=None):
        """The radix select of a mode over the values' bits [0, hb] (h zeroed and no counts pending on entry; leaves h
        zero): LV_DB-bit digits aligned to the top bit hb (levels at shifts hb + 1 - LV_DB (lv + 1), the last one
        clamped to 0 and overlapping the previous one's decided bits), so the first level splits the actual value
        range (a 4-bit level aligned to bit 16 split a 12-bit bin's 2^17 keys into 2 bins: 16-way atomic conflicts).
        reload: None (the candidates are in registers) or (nbat, loader) to re-load every batch per level."""
        pfx = U(0)
        shr = Int32(0)
        psh = Int32(32)
        done = Int32(0)
        nlv = (hb + Int32(LV_DB)) // Int32(LV_DB)
        # a rolled level loop (one copy of the counting body per mode: the unrolled form grew the kernel to ~40K
        # instructions and its instruction fetch dominated the finish)
        for lv in cutlass.range(nlv, unroll=1):
            if done == Int32(0):
                sh = hb + Int32(1) - Int32(LV_DB) * (lv + Int32(1))
                sh = sh if sh > Int32(0) else Int32(0)
                first = Int32(1) if lv == Int32(0) else Int32(0)
                if cutlass.const_expr(reload is None):
                    self._count(mode, ck, cp, h, sh, psh, pfx, first, klo, sel1, sel2, arr, pre)
                else:
                    nbat, loader = reload
                    for bi in cutlass.range(nbat):
                        loader(bi)
                        self._count(mode, ck, cp, h, sh, psh, pfx, first, klo, sel1, sel2, arr)
                cute.arch.barrier()
                if warp == 0:
                    bc, ab = self.wcut(h, Int32(0), LV_NB, need, lane)
                    cnt = h[bc]
                    cute.arch.sync_warp()
                    if lane < LV_NB:
                        h[lane] = 0
                    if lane == 0:
                        res[4] = bc
                        res[5] = ab
                        res[8] = cnt
                cute.arch.barrier()
                need = need - res[5]
                pfx = pfx | (res[4].bitcast(U) << sh.bitcast(U))
                shr = sh
                psh = sh
                done = Int32(1) if res[8] == need else Int32(0)
        return pfx, shr, need, done

    @cute.jit
    def _take(self, k: Int32, p: Int32, klo, sel1, sel2, sel3, arr, keptj=None):
        """(selected, a mode-2 tie at the exact cut) of candidate (k, p)."""
        ok = self._active(2, k, p, klo, sel1, sel2, arr, keptj)
        p2, s2, done2 = sel2
        v2 = k.bitcast(U) - klo
        a2 = v2 >> s2.bitcast(U)
        b2 = p2 >> s2.bitcast(U)
        tk = ok & ((a2 > b2) | ((a2 == b2) & (done2 != Int32(0))))
        tie = ok & (a2 == b2) & (done2 == Int32(0))
        p3, s3 = sel3
        v3 = (Int32(POS_MASK) - p).bitcast(U)
        tk = tk | (tie & ((v3 >> s3.bitcast(U)) >= (p3 >> s3.bitcast(U))))
        return tk

    @cute.jit
    def _emit(self, r: Int32, b: Int32, ck: cute.Tensor, cp: cute.Tensor, klo, sel1, sel2, sel3, bt: cute.Tensor,
              sel: cute.Tensor, W: Int32, res: cute.Tensor, lane: Int32, arr, pre=None):
        """Append this thread's selected candidates as slots at the output counter res[14] (warp-aggregated)."""
        FK = self.FK
        takem = Int32(0)
        nt = Int32(0)
        for k in cutlass.range_constexpr(FK):
            keptj = None
            if cutlass.const_expr(pre is not None):
                keptj = (pre[1] >> k) & 1
            if self._take(ck[k], cp[k], klo, sel1, sel2, sel3, arr, keptj):
                takem = takem | Int32(1 << k)
                nt = nt + 1
        incl = warp_incl(nt, lane)
        wt = cute.arch.shuffle_sync(incl, WARP - 1)
        wbase = Int32(0)
        if (lane == WARP - 1) & (wt > 0):
            wbase = cute.arch.atomic_add(res.iterator + 14, wt, sem="relaxed", scope="cta")
        o = cute.arch.shuffle_sync(wbase, WARP - 1) + incl - nt
        for k in cutlass.range_constexpr(FK):
            if ((takem >> k) & 1) != 0:
                p = cp[k]
                sel[r * TOPK + o] = bt[b * W + (p >> 6)] * 64 + (p & 63)
                o = o + 1

    @cute.jit
    def select_rest(self, r: Int32, b: Int32, need: Int32, ncand: Int32, klo, khi, ck: cute.Tensor, cp: cute.Tensor,
                    bt: cute.Tensor, sel: cute.Tensor, W: Int32, res: cute.Tensor, h: cute.Tensor, lane: Int32,
                    warp: Int32, reload, L: Int32, bits: Int32, ordt: cute.Tensor, pad=None):
        """Select the `need` remaining entries among the ncand threshold-bin candidates the reference's capped tie
        buffer holds, and emit them. h zeroed, res[14] = the output count so far (both behind a barrier). need <= 0
        (the above-bin emits filled the row): nothing to select."""
        if need > Int32(0):
            if cutlass.const_expr(reload is None and RANK_MAX > 0 and pad is not None):
                if ncand <= Int32(RANK_MAX):
                    self.select_rank(r, b, need, ck, cp, bt, sel, W, res, h, lane, pad)
                else:
                    self.select_rest_(r, b, need, ncand, klo, khi, ck, cp, bt, sel, W, res, h, lane, warp, reload, L,
                                      bits, ordt)
            else:
                self.select_rest_(r, b, need, ncand, klo, khi, ck, cp, bt, sel, W, res, h, lane, warp, reload, L, bits,
                                  ordt)

    @cute.jit
    def select_rank(self, r: Int32, b: Int32, need: Int32, ck: cute.Tensor, cp: cute.Tensor, bt: cute.Tensor,
                    sel: cute.Tensor, W: Int32, res: cute.Tensor, h: cute.Tensor, lane: Int32, pad: cute.Tensor):
        """At most RANK_MAX candidates (registers, position -1 = none): compacted into pad (keys at RANK_BUF, positions
        at RANK_BUF + RANK_MAX; h[0] counts them), then candidate e's rank = the candidates before it in (key desc,
        position asc); the ranks < need are written at res[14] + rank (the radix select's set, ordered)."""
        tid, _, _ = cute.arch.thread_idx()
        FK = self.FK
        cnt = Int32(0)
        for k in cutlass.range_constexpr(FK):
            if cp[k] >= 0:
                cnt = cnt + 1
        incl = warp_incl(cnt, lane)
        wt = cute.arch.shuffle_sync(incl, WARP - 1)
        wbase = Int32(0)
        if (lane == WARP - 1) & (wt > 0):
            wbase = cute.arch.atomic_add(h.iterator + 0, wt, sem="relaxed", scope="cta")
        o = cute.arch.shuffle_sync(wbase, WARP - 1) + incl - cnt
        for k in cutlass.range_constexpr(FK):
            if cp[k] >= 0:
                pad[RANK_BUF + o] = ck[k]
                pad[RANK_BUF + RANK_MAX + o] = cp[k]
                o = o + 1
        cute.arch.barrier()
        nc = h[0]
        base = res[14]
        for e in cutlass.range(tid, nc, self.THREADS, unroll=1):
            ke = pad[RANK_BUF + e].bitcast(U)
            pe = pad[RANK_BUF + RANK_MAX + e]
            rank = Int32(0)
            for u in cutlass.range(nc, unroll=4):
                ku = pad[RANK_BUF + u].bitcast(U)
                pu = pad[RANK_BUF + RANK_MAX + u]
                if (ku > ke) | ((ku == ke) & (pu < pe)):
                    rank = rank + 1
            if rank < need:
                sel[r * TOPK + base + rank] = bt[b * W + (pe >> 6)] * 64 + (pe & 63)

    @cute.jit
    def cluster_order(self, ck: cute.Tensor, cp: cute.Tensor, L: Int32, chunk: Int32, ordt: cute.Tensor,
                      tid: Int32, reload):
        if tid < 8:
            ordt[8 + tid] = 0
        cute.arch.barrier()
        if cutlass.const_expr(reload is None):
            for k in cutlass.range_constexpr(self.FK):
                if cp[k] >= 0:
                    rk = cp[k] // chunk
                    cute.arch.atomic_add(ordt.iterator + (8 + (rk if rk < Int32(7) else Int32(7))), Int32(1),
                                         sem="relaxed", scope="cta")
        else:
            nbat, loader = reload
            for bi in cutlass.range(nbat):
                loader(bi)
                for k in cutlass.range_constexpr(self.FK):
                    if cp[k] >= 0:
                        rk = cp[k] // chunk
                        cute.arch.atomic_add(ordt.iterator + (8 + (rk if rk < Int32(7) else Int32(7))), Int32(1),
                                             sem="relaxed", scope="cta")
        cute.arch.barrier()
        if tid < 8:
            el = L - tid * chunk
            el = el if el < chunk else chunk
            el = el if el > Int32(0) else Int32(0)
            mine = ordt[8 + tid]
            o = Int32(0)
            if tid > 0:
                o = Int32(1)
                for q in cutlass.range_constexpr(1, 8):
                    eq = L - q * chunk
                    eq = eq if eq < chunk else chunk
                    eq = eq if eq > Int32(0) else Int32(0)
                    cq = ordt[8 + q]
                    before = (eq < el) | ((eq == el) & (cq < mine)) | ((eq == el) & (cq == mine) & (Int32(q) < tid))
                    if before:
                        o = o + 1
            ordt[tid] = o
        cute.arch.barrier()

    @cute.jit
    def select_rest_(self, r: Int32, b: Int32, need: Int32, ncand: Int32, klo, khi, ck: cute.Tensor, cp: cute.Tensor,
                     bt: cute.Tensor, sel: cute.Tensor, W: Int32, res: cute.Tensor, h: cute.Tensor, lane: Int32,
                     warp: Int32, reload, L: Int32, bits: Int32, ordt: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        ovf = Int32(1) if ncand > Int32(TOPK) else Int32(0)
        sel1 = (ovf, U(0), Int32(0))
        chunk = Int32(0)
        if (ovf != Int32(0)) & (bits == Int32(10)):
            chunk = (L + Int32(8 * 128 - 1)) // Int32(8 * 128) * Int32(128)
            self.cluster_order(ck, cp, L, chunk, ordt, tid, reload)
        arr = (chunk, ordt)
        pre = None
        if cutlass.const_expr(reload is None):
            # register path: every candidate's arrival value once (a division on the cluster path), mode 1 over
            # them, then its "in the capped tie buffer" bits (all set without an overflow) for modes 2 / 3 / emit
            av = cute.make_rmem_tensor((self.FK,), Int32)
            keptm = Int32(-1)
            if ovf != Int32(0):
                for j in cutlass.range_constexpr(self.FK):
                    av[j] = self._arrival(cp[j], arr).bitcast(Int32)
                p1, s1, _, _ = self._select(1, Int32(19), Int32(TOPK), ck, cp, res, h, lane, warp, klo,
                                            (Int32(0), U(0), Int32(0)), (U(0), Int32(0)), reload, arr,
                                            (av, Int32(-1)))
                km = Int32(0)
                for j in cutlass.range_constexpr(self.FK):
                    if (cp[j] >= 0) & ((av[j].bitcast(U) >> s1.bitcast(U)) >= (p1 >> s1.bitcast(U))):
                        km = km | Int32(1 << j)
                keptm = km
            pre = (av, keptm)
        else:
            if ovf != Int32(0):
                p1, s1, _, _ = self._select(1, Int32(19), Int32(TOPK), ck, cp, res, h, lane, warp, klo,
                                            (Int32(0), U(0), Int32(0)), (U(0), Int32(0)), reload, arr)
                sel1 = (ovf, p1, s1)
        span = (khi - U(1)) - klo
        hb = Int32(0)
        if span != U(0):
            hb = Int32(31) - cute.arch.clz(span.bitcast(Int32)).to(Int32)
        p2, s2, n2, d2 = self._select(2, hb, need, ck, cp, res, h, lane, warp, klo, sel1, (U(0), Int32(0)), reload,
                                      arr, pre)
        sel3 = (U(0), Int32(0))
        if d2 == Int32(0):
            # exact equal scores at the cut beyond the slots left: the earliest positions among them
            p3, s3, _, _ = self._select(3, Int32(19), n2, ck, cp, res, h, lane, warp, klo, sel1, (p2, s2), reload, arr,
                                        pre)
            sel3 = (p3, s3)
        if cutlass.const_expr(reload is None):
            self._emit(r, b, ck, cp, klo, sel1, (p2, s2, d2), sel3, bt, sel, W, res, lane, arr, pre)
        else:
            nbat, loader = reload
            for bi in cutlass.range(nbat):
                loader(bi)
                self._emit(r, b, ck, cp, klo, sel1, (p2, s2, d2), sel3, bt, sel, W, res, lane, arr)

    @cute.jit
    def finish(self, r: Int32, b: Int32, L: Int32, M: Int32, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor,
               seq_lens: cute.Tensor, bt: cute.Tensor, sel: cute.Tensor, W: Int32, KS: Int32, res: cute.Tensor,
               h: cute.Tensor, tid: Int32, lane: Int32, warp: Int32, ordt: cute.Tensor, pad: cute.Tensor):
        FK, FB = self.FK, self.FB
        _push("f_setup")
        # the first FB entries of the candidate list are loaded with the counters (one round trip), masked after
        ck = cute.make_rmem_tensor((FK,), Int32)
        cp = cute.make_rmem_tensor((FK,), Int32)
        for i in cutlass.range_constexpr(FK):
            pv = cute.make_rmem_tensor((2,), Int32)
            cute.autovec_copy(cute.make_tensor((cand.iterator + (r * CAPC + i * self.THREADS + tid) * 2).align(8),
                                               cute.make_layout((2,))), pv)
            ck[i] = pv[0]
            cp[i] = pv[1]
        sbase = r * STATE_STRIDE + ST_BASE
        cv4 = cute.make_rmem_tensor((4,), Int32)
        cute.autovec_copy(cute.make_tensor((state.iterator + sbase).align(16), cute.make_layout((4,))), cv4)
        nout = cv4[ST_OUT]
        ncand = cv4[ST_CAND]
        klo = cv4[ST_KLO].bitcast(U)
        khi = state[sbase + ST_KHI].bitcast(U)
        bits = state[sbase + ST_BITS]                    # (written by the collect with klo / khi)
        need = Int32(TOPK) - nout
        fast = ncand <= CAPC                              # the candidate list (else: re-scan the row's keys)
        nsrc = ncand if fast else L
        nbat = (nsrc + FB - 1) // FB                      # 1 batch: the candidates stay in registers
        if tid < LV_NB:
            h[tid] = 0
        if tid == 0:
            res[14] = nout
        if fast & (nbat == 1):
            for i in cutlass.range_constexpr(FK):
                cp[i] = cp[i] if i * self.THREADS + tid < ncand else Int32(-1)
        elif nbat == 1:
            self.load_src(fast, Int32(0), nsrc, r, klo, khi, cand, keys, KS, ck, cp, tid)
        cute.arch.barrier()
        _pop()
        _push("f_select")
        if nbat == 1:
            self.select_rest(r, b, need, ncand, klo, khi, ck, cp, bt, sel, W, res, h, lane, warp, None, L, bits, ordt)
        else:
            loader = lambda bi: self.load_src(fast, bi, nsrc, r, klo, khi, cand, keys, KS, ck, cp, tid)  # noqa: E731
            self.select_rest(r, b, need, ncand, klo, khi, ck, cp, bt, sel, W, res, h, lane, warp, (nbat, loader), L,
                             bits, ordt)
        _pop()

    @cute.jit
    def load_src_split(self, fast, bi: Int32, nsrc: Int32, r: Int32, klo, khi, cand: cute.Tensor, keys: cute.Tensor,
                       KS: Int32, p0: Int32, ck: cute.Tensor, cp: cute.Tensor, tid: Int32):
        """load_src for a split row's local candidates: the list, or the re-scan of this rank's chunk [p0, p0 + nsrc)."""
        for i in cutlass.range_constexpr(self.FK):
            idx = bi * self.FB + i * self.THREADS + tid
            ck[i] = Int32(0)
            cp[i] = Int32(-1)
            if idx < nsrc:
                if fast:
                    pv = cute.make_rmem_tensor((2,), Int32)
                    cute.autovec_copy(cute.make_tensor((cand.iterator + (r * CAPC + idx) * 2).align(8),
                                                       cute.make_layout((2,))), pv)
                    ck[i] = pv[0]
                    cp[i] = pv[1]
                else:
                    kk = keys[r * KS + p0 + idx]
                    ck[i] = kk
                    if (kk.bitcast(U) >= klo) & (kk.bitcast(U) < khi):
                        cp[i] = p0 + idx

    @cute.jit
    def emit_kept(self, r: Int32, ck: cute.Tensor, cp: cute.Tensor, pk, sk: Int32, every: Int32, cofs: Int32,
                  res: cute.Tensor, lane: Int32, xc_mc: Int64):
        """This thread's candidates (every != 0: all of them; else those among the earliest positions, the mode-1
        position select (pk, sk)) into every rank's XC row at the chunk's offset cofs + (warp-aggregated counter
        res[13])."""
        FK = self.FK
        km = Int32(0)
        nk = Int32(0)
        for k in cutlass.range_constexpr(FK):
            v = (Int32(POS_MASK) - cp[k]).bitcast(U)
            if (cp[k] >= 0) & ((every != Int32(0)) | ((v >> sk.bitcast(U)) >= (pk >> sk.bitcast(U)))):
                km = km | Int32(1 << k)
                nk = nk + 1
        incl = warp_incl(nk, lane)
        wt = cute.arch.shuffle_sync(incl, WARP - 1)
        wbase = Int32(0)
        if (lane == WARP - 1) & (wt > 0):
            wbase = cute.arch.atomic_add(res.iterator + 13, wt, sem="relaxed", scope="cta")
        o = cute.arch.shuffle_sync(wbase, WARP - 1) + incl - nk
        for k in cutlass.range_constexpr(FK):
            if ((km >> k) & 1) != 0:
                mc_st_v2(xc_mc + Int64(r * TOPK + cofs + o) * Int64(8), ck[k], cp[k])
                o = o + 1

    @cute.jit
    def finish_split(self, r: Int32, b: Int32, L: Int32, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor,
                     seq_lens: cute.Tensor, bt: cute.Tensor, sel: cute.Tensor, W: Int32, KS: Int32, res: cute.Tensor,
                     h: cute.Tensor, tid: Int32, lane: Int32, warp: Int32, ordt: cute.Tensor, xb, pad: cute.Tensor):
        """A row of a split request (common.req_split_mask), on every rank. The collect left this rank's chunk's emits
        (sel row [0, a)) and in-bin candidates (list, a re-scan past CAPC) locally, against the global cut.
        (1) The chunks' actual (emits, candidates) counts are exchanged (CNT, multimem, -1 = not written): every rank
        derives the same reference tie-buffer fill order over the chunks (cluster path: chunk 0 first, then ascending
        (chunk elements, candidates, rank) as cluster_order; register / streaming path: position order), each chunk's
        kept count K_q (the buffer is capped at TOPK) and the offsets E_q / C_q (prefix sums in rank order).
        (2) This rank multimem-stores its emits into every rank's SEL row at E_q and its kept candidates (all, none,
        or -- the cut chunk -- its K_q earliest positions: a radix select over positions) into the XC rows at C_q.
        (3) Every rank polls SEL[0, NOUT) and XC[0, KT), refills them, and selects the remaining TOPK - NOUT entries
        among the KT <= TOPK kept candidates (modes 2 / 3; no overflow left)."""
        sel_buf, sel_mc, xc_buf, xc_mc, cnt_buf, cnt_mc, hg_buf = xb
        FK, FB = self.FK, self.FB
        RK = self.split_rank
        # the collect (the only reader of this rank's HG slots of row r) is complete: refill them for the next call
        # (the ranks' next multicasts into them follow this call's seams, which follow this kernel)
        for i in cutlass.range(tid, 8 * HGW // 4, self.THREADS, unroll=1):
            q = i // (HGW // 4)
            o = i - q * (HGW // 4)
            st_rlx_v4(hg_buf + Int64((q * SPLIT_ROWS + r) * HGW + 4 * o) * Int64(4), Int32(-1), Int32(-1), Int32(-1),
                      Int32(-1))
        sb = r * STATE_STRIDE + ST_BASE
        klo = state[sb + ST_KLO].bitcast(U)
        khi = state[sb + ST_KHI].bitcast(U)
        bits = state[sb + ST_BITS]
        a_me = state[sb + ST_OUT]
        a_me = a_me if a_me < Int32(TOPK) else Int32(TOPK)
        c_me = state[sb + ST_CAND]
        _push("f_scnt")
        if tid == 0:
            mc_st_v2(cnt_mc + Int64((r * 8 + RK) * 2) * Int64(4), a_me, c_me)
        if tid < 8:
            ca = cnt_buf + Int64((r * 8 + tid) * 2) * Int64(4)
            x0, x1 = ld_rlx_v2(ca)
            it = Int32(0)
            while ((x0 == Int32(-1)) | (x1 == Int32(-1))) & (it < Int32(POLL_CAP)):
                nanosleep32()
                x0, x1 = ld_rlx_v2(ca)
                it = it + 1
            pad[tid] = x0
            pad[8 + tid] = x1
            st_rlx_v2(ca, Int32(-1), Int32(-1))
        cute.arch.barrier()
        if tid == 0:
            aq = cute.make_rmem_tensor((8,), Int32)
            cq = cute.make_rmem_tensor((8,), Int32)
            eq = cute.make_rmem_tensor((8,), Int32)
            oq = cute.make_rmem_tensor((8,), Int32)
            kq = cute.make_rmem_tensor((8,), Int32)
            chunk = ref_chunk(L)
            for q in cutlass.range_constexpr(8):
                aq[q] = pad[q]
                cq[q] = pad[8 + q]
                e = L - q * chunk
                e = e if e < chunk else chunk
                e = e if e > Int32(0) else Int32(0)
                eq[q] = e
            for q in cutlass.range_constexpr(8):
                o = Int32(q)
                if bits == Int32(10):
                    o = Int32(0)
                    if cutlass.const_expr(q > 0):
                        o = Int32(1)
                        for q2 in cutlass.range_constexpr(1, 8):
                            if cutlass.const_expr(q2 < q):
                                if ((eq[q2] < eq[q]) | ((eq[q2] == eq[q]) & (cq[q2] < cq[q])) |
                                        ((eq[q2] == eq[q]) & (cq[q2] == cq[q]))):
                                    o = o + 1
                            elif cutlass.const_expr(q2 > q):
                                if (eq[q2] < eq[q]) | ((eq[q2] == eq[q]) & (cq[q2] < cq[q])):
                                    o = o + 1
                oq[q] = o
            for q in cutlass.range_constexpr(8):
                kq[q] = Int32(0)
            rem = Int32(TOPK)
            for t in cutlass.range_constexpr(8):
                for q in cutlass.range_constexpr(8):
                    if oq[q] == Int32(t):
                        kk = cq[q] if cq[q] < rem else rem
                        kq[q] = kk
                        rem = rem - kk
            se = Int32(0)
            sc = Int32(0)
            nout = Int32(0)
            kt = Int32(0)
            for q in cutlass.range_constexpr(8):
                if cutlass.const_expr(q < RK):
                    se = se + aq[q]
                    sc = sc + kq[q]
                nout = nout + aq[q]
                kt = kt + kq[q]
            pad[16] = se
            pad[17] = sc
            pad[18] = kq[RK]
            pad[19] = nout if nout < Int32(TOPK) else Int32(TOPK)
            pad[20] = kt
        cute.arch.barrier()
        se = pad[16]
        cofs = pad[17]
        kq_me = pad[18]
        nout = pad[19]
        kt = pad[20]
        _pop()
        _push("f_ssend")
        # this chunk's emits into every rank's SEL row at E_q (capped at TOPK, as the reference's count_gt guard)
        for j in cutlass.range(tid, a_me, self.THREADS, unroll=1):
            if se + j < Int32(TOPK):
                mc_st_b32(sel_mc + Int64(r * TOPK + se + j) * Int64(4), sel[r * TOPK + j])
        ck = cute.make_rmem_tensor((FK,), Int32)
        cp = cute.make_rmem_tensor((FK,), Int32)
        arr = (Int32(0), ordt)                           # (mode 1 over POS_MASK - p: the earliest positions)
        if kq_me > Int32(0):
            s0, cs = split_span_range(seq_lens[b], self.n, Int32(RK))
            p0 = s0 * 128
            p1 = (s0 + cs) * 128
            p1 = p1 if p1 < L else L
            fast = c_me <= CAPC
            nsrc = c_me if fast else p1 - p0
            nbat = (nsrc + FB - 1) // FB
            every = Int32(1) if kq_me >= c_me else Int32(0)
            if tid < LV_NB:
                h[tid] = 0
            if tid == 0:
                res[13] = 0
            if nbat == 1:
                self.load_src_split(fast, Int32(0), nsrc, r, klo, khi, cand, keys, KS, p0, ck, cp, tid)
            cute.arch.barrier()
            pk = U(0)
            sk = Int32(0)
            if nbat == 1:
                if every == Int32(0):
                    pk, sk, _, _ = self._select(1, Int32(19), kq_me, ck, cp, res, h, lane, warp, klo,
                                                (Int32(0), U(0), Int32(0)), (U(0), Int32(0)), None, arr)
                self.emit_kept(r, ck, cp, pk, sk, every, cofs, res, lane, xc_mc)
            else:
                loader = lambda bi: self.load_src_split(fast, bi, nsrc, r, klo, khi, cand, keys, KS, p0, ck, cp,  # noqa
                                                        tid)
                if every == Int32(0):
                    pk, sk, _, _ = self._select(1, Int32(19), kq_me, ck, cp, res, h, lane, warp, klo,
                                                (Int32(0), U(0), Int32(0)), (U(0), Int32(0)), (nbat, loader), arr)
                for bi in cutlass.range(nbat):
                    loader(bi)
                    self.emit_kept(r, ck, cp, pk, sk, every, cofs, res, lane, xc_mc)
        cute.arch.barrier()                              # every local read of the sel row precedes its rewrite below
        _pop()
        _push("f_sxchg")
        # this thread's SEL words i = tid + 512 j and XC pairs (j < 4: nout, kt <= TOPK) loaded back to back (one
        # round trip), then only the pending ones re-polled
        NJ = TOPK // self.THREADS
        sv = cute.make_rmem_tensor((NJ,), Int32)
        for j in cutlass.range_constexpr(NJ):
            i = tid + j * self.THREADS
            sv[j] = ld_rlx_b32_p(sel_buf + Int64(r * TOPK + i) * Int64(4), Int32(1) if i < nout else Int32(0))
        for j in cutlass.range_constexpr(FK):
            ck[j] = Int32(0)
            cp[j] = Int32(-1)
        for j in cutlass.range_constexpr(NJ):
            idx = j * self.THREADS + tid
            k0, q0 = ld_rlx_v2_p(xc_buf + Int64(r * TOPK + idx) * Int64(8), Int32(1) if idx < kt else Int32(0))
            ck[j] = k0
            cp[j] = q0
        pend = Int32(0)
        for j in cutlass.range_constexpr(NJ):
            i = tid + j * self.THREADS
            if (i < nout) & (sv[j] == Int32(SEL_SENT)):
                pend = pend | (Int32(1) << j)
            if (i < kt) & ((ck[j] == Int32(-1)) | (cp[j] == Int32(-1))):
                pend = pend | (Int32(1) << (NJ + j))
        it = Int32(0)
        while (pend != Int32(0)) & (it < Int32(POLL_CAP)):
            nanosleep32()
            for j in cutlass.range_constexpr(NJ):
                i = tid + j * self.THREADS
                if ((pend >> j) & 1) != 0:
                    v = ld_rlx_b32_p(sel_buf + Int64(r * TOPK + i) * Int64(4), Int32(1))
                    sv[j] = v
                    if v != Int32(SEL_SENT):
                        pend = pend & ~(Int32(1) << j)
                if ((pend >> (NJ + j)) & 1) != 0:
                    k0, q0 = ld_rlx_v2_p(xc_buf + Int64(r * TOPK + i) * Int64(8), Int32(1))
                    ck[j] = k0
                    cp[j] = q0
                    if (k0 != Int32(-1)) & (q0 != Int32(-1)):
                        pend = pend & ~(Int32(1) << (NJ + j))
            it = it + 1
        for j in cutlass.range_constexpr(NJ):
            i = tid + j * self.THREADS
            if i < nout:
                sel[r * TOPK + i] = sv[j]
                st_rlx_b32(sel_buf + Int64(r * TOPK + i) * Int64(4), Int32(SEL_SENT))
            if i < kt:
                st_rlx_v2(xc_buf + Int64(r * TOPK + i) * Int64(8), Int32(-1), Int32(-1))
            else:
                cp[j] = Int32(-1)
        if tid < LV_NB:
            h[tid] = 0
        if tid == 0:
            res[14] = nout
        cute.arch.barrier()
        _pop()
        self.select_rest(r, b, Int32(TOPK) - nout, kt, klo, khi, ck, cp, bt, sel, W, res, h, lane, warp, None, L, bits,
                         ordt)

    @cute.jit
    def finish_short(self, r: Int32, b: Int32, L: Int32, M: Int32, W: Int32, keys: cute.Tensor, state: cute.Tensor,
                     seq_lens: cute.Tensor, bt: cute.Tensor, sel: cute.Tensor, KS: Int32, res: cute.Tensor,
                     h: cute.Tensor, pg: cute.Tensor, tid: Int32, lane: Int32, warp: Int32, ordt: cute.Tensor,
                     plan: cute.Tensor):
        """A row of TOPK < L <= SHORT keys, from its keys (thread t: keys i THREADS + t): warp 0 finds the threshold bin
        [klo, khi) from the score pass's histograms; keys >= khi are emitted, keys in [klo, khi) are candidates of the
        same select as the collected rows', in registers."""
        FK = self.FK
        _push("f_short")
        ck = cute.make_rmem_tensor((FK,), Int32)
        cp = cute.make_rmem_tensor((FK,), Int32)
        for i in cutlass.range_constexpr(FK):
            idx = i * self.THREADS + tid
            ck[i] = keys[r * KS + (idx if idx < L else Int32(0))]
        npg = (L + 63) // 64
        if tid < npg:
            pg[tid] = bt[b * W + tid]
        if tid < LV_NB:
            h[tid] = 0
        if warp == 0:
            n = self.n
            cthr = Int32(0)
            if cutlass.const_expr(self.use_plan):
                cthr = plan[1]
            else:
                cthr = plan_threshold(lambda rr: seq_lens[rr // n] + (rr - (rr // n) * n) + 1, M, lane)
            bits_w = row_bits(L, M, W, cthr)
            klo_w, khi_w = self.bounds(state, r, bits_w, lane)
            if lane == 0:
                res[6] = klo_w.bitcast(Int32)
                res[7] = khi_w.bitcast(Int32)
                res[9] = bits_w
                res[12] = 0
                res[14] = 0
                res[15] = 0
        cute.arch.barrier()
        klo = res[6].bitcast(U)
        khi = res[7].bitcast(U)
        # classify: >= khi -> emitted now (warp-aggregated reservation), in [klo, khi) -> candidate (position)
        em = Int32(0)
        ne = Int32(0)
        nc = Int32(0)
        for i in cutlass.range_constexpr(FK):
            idx = i * self.THREADS + tid
            kk = ck[i].bitcast(U)
            ok = idx < L
            cp[i] = idx if ok & (kk >= klo) & (kk < khi) else Int32(-1)
            if cp[i] >= 0:
                nc = nc + 1
            if ok & (kk >= khi):
                em = em | Int32(1 << i)
                ne = ne + 1
        incl = warp_incl(ne, lane)
        wt = cute.arch.shuffle_sync(incl, WARP - 1)
        wbase = Int32(0)
        if (lane == WARP - 1) & (wt > 0):
            wbase = cute.arch.atomic_add(res.iterator + 14, wt, sem="relaxed", scope="cta")
        ncw = warp_incl(nc, lane)
        nct = cute.arch.shuffle_sync(ncw, WARP - 1)          # (every lane: a shuffle is never inside a lane branch)
        if (lane == WARP - 1) & (nct > 0):
            cute.arch.atomic_add(res.iterator + 15, nct, sem="relaxed", scope="cta")
        o = cute.arch.shuffle_sync(wbase, WARP - 1) + incl - ne
        for i in cutlass.range_constexpr(FK):
            if ((em >> i) & 1) != 0:
                idx = i * self.THREADS + tid
                sel[r * TOPK + o] = pg[idx >> 6] * 64 + (idx & 63)
                o = o + 1
        cute.arch.barrier()
        need = Int32(TOPK) - res[14]
        ncand = res[15]
        bits = res[9]
        _pop()
        self.select_rest(r, b, need, ncand, klo, khi, ck, cp, bt, sel, W, res, h, lane, warp, None, L, bits, ordt,
                         pg)

    @cute.jit
    def load_src(self, fast, bi: Int32, nsrc: Int32, r: Int32, klo, khi, cand: cute.Tensor, keys: cute.Tensor,
                 KS: Int32, ck: cute.Tensor, cp: cute.Tensor, tid: Int32):
        """Batch bi of the candidates into (ck, cp) = (key, position); position -1 marks an empty / non-candidate
        entry. The fast path reads the candidate list, the slow path re-scans the row's keys for the bin [klo, khi)."""
        for i in cutlass.range_constexpr(self.FK):
            idx = bi * self.FB + i * self.THREADS + tid
            ck[i] = Int32(0)
            cp[i] = Int32(-1)
            if idx < nsrc:
                if fast:
                    pv = cute.make_rmem_tensor((2,), Int32)
                    cute.autovec_copy(cute.make_tensor((cand.iterator + (r * CAPC + idx) * 2).align(8), cute.make_layout((2,))), pv)
                    ck[i] = pv[0]
                    cp[i] = pv[1]
                else:
                    kk = keys[r * KS + idx]
                    ck[i] = kk
                    if (kk.bitcast(U) >= klo) & (kk.bitcast(U) < khi):
                        cp[i] = idx
