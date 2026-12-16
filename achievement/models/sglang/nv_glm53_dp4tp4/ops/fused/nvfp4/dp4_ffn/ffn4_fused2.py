"""The whole dense FFN of one call in ONE persistent kernel, clusters of 2 CTAs, one CTA per SM: the gate|up phase GU
(X quant, gate|up GEMM, SwiGLU, requant -> act_q) on all CTAs, then the down phase DN on CTA pairs 0 .. 47.

GU (bit for bit the baseline's chain; see ffn4_gu.py for the exactness argument): stream-K over 192 tiles x 48 k-chunks
with k mirrored inside a tile; tile t = 64 gate + 64 up rows ([16 gate, 16 up] x 4 via one 4D TMA view); a tile split
between CTAs c, c + 1 is started (from zero) by c + 1 as its FIRST segment and finished by c as its LAST, which loads
c + 1's FP32 accumulator into TMEM (tcgen05.st) and continues in order.

DN: down tile p (128 output columns) belongs to cluster p (p < 48) and helper CTA 96 + p: CTA rank h accumulates K
chunks [32 h, 32 h + 32) into TMEM, the helper chunks [64, 96) and publishes its FP32 partial (workspace + flag);
the pair exchanges halves of the token pieces through DSMEM (st.async into the partner's idle weight ring,
completing on the partner's mbarrier) and each CTA adds the partner's and the helper's partials to its own half,
scales, rounds to BF16 and writes hidden.  The DN CTAs' W2 ring starts filling as soon as their GU chunks are
issued; their act_q (B) loads wait for the grid-wide act_q counter.  CTAs 144 .. G-1 have no DN work and exit after
GU, so the next call's CTAs can start streaming their weights on those SMs.

Flags are monotonic counters: the call's epoch e (a device word, advanced by the last CTA to finish) sets every
target (X_q chunk counts 3 (e + 1), split-tile flags e + 1, act_q G (e + 1)), so no reset is ever needed (CUDA graphs
and eager calls alike).  Weight TMAs are issued from kernel entry, before griddepcontrol.wait.
"""

import os

import torch

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Boolean, Float8E4M3FN, Float32, Int8, Int32, Int64, Uint32
from cutlass.cute.nvgpu import cpasync, tcgen05

try:
    from . import ffn4_common as fc
    from .ffn4_common import HID, INTER, TK, KC1, KC2, T1, T2, W_STAGE, FLAG_STRIDE
except ImportError:
    from . import ffn4_common as fc
    from .ffn4_common import HID, INTER, TK, KC1, KC2, T1, T2, W_STAGE, FLAG_STRIDE

U1 = T1 * KC1               # 9216 gate|up units
DN_CTAS = 2 * T2            # 96: the CTAs of clusters 0 .. 47 (one down tile each)
# HELP: the down tile of pair p is split in three K slices of 32 chunks: ranks 0 / 1 of the pair and a helper CTA
# 96 + p (otherwise idle after GU), which publishes its FP32 partial to global; the pair adds it while finalizing
HELP = os.environ.get("FFN_DN_HELP", "1") == "1"
# the helper's K slice is KHELP chunks (it publishes through global memory: give it less, so its partial is in by the
# time the pair has exchanged), each pair rank KP = (96 - KHELP) / 2
KHELP = int(os.environ.get("FFN_KHELP", "28")) if HELP else 0
KP = (KC2 - KHELP) // 2
assert 2 * KP + KHELP == KC2
KH = KP                     # (pair ranks)
NQ_ITEMS = KC1 * 3          # X_q quantization items: 48 chunks x 3 row ranges
W_WARP = 0
B_WARP = 1
MMA_WARP = 2
EPI_WARP0 = 4
EPI_WARPS = 8               # two warps per TMEM lane quadrant, each taking half of the 16-token pieces
EPI = EPI_WARPS * 32
# a signal warp performs the start-part / act_q flag releases the epilogue posts (a gpu-scope release waits ~0.5 ..
# 1.5 us for the stores' acks; the epilogue's next segment no longer waits for it)
SIG_WARP = os.environ.get("FFN_SIG_WARP", "0") == "1"
SIG_W = EPI_WARP0 + EPI_WARPS
NSIGMAX = 4
THREADS = (EPI_WARP0 + EPI_WARPS + (1 if SIG_WARP else 0)) * 32
SWMAX = 16
SBMAX = 8
PDL = os.environ.get("FFN_PDL", "1") == "1"
# at most W_INFLIGHT weight loads in flight per CTA (chunk i is issued once chunk i - W_INFLIGHT has landed)
W_INFLIGHT = int(os.environ.get("FFN_W_INFLIGHT", "4"))
W_INFLIGHT_DN = int(os.environ.get("FFN_W_INFLIGHT_DN", str(W_INFLIGHT)))     # the cap during the down phase
W_INFLIGHT_SMALL = int(os.environ.get("FFN_W_INFLIGHT_SMALL", "5"))
W_INFLIGHT_DN_SMALL = int(os.environ.get("FFN_W_INFLIGHT_DN_SMALL", "3"))
DN_ROT = int(os.environ.get("FFN_DN_ROT", "0"))
SW_BATCH = os.environ.get("FFN_SW_BATCH", "0") == "1"
# per-chunk readiness: the B producer waits for each X_q / act_q chunk it loads instead of the whole matrix
PER_CHUNK = os.environ.get("FFN_PER_CHUNK", "0") == "1"      # X_q
PER_CHUNK_AQ = os.environ.get("FFN_PER_CHUNK_AQ", "0") == "1"  # act_q
# DN weight chunks prefetched into L2 once the CTA's last GU weight load is issued (HBM is otherwise idle while the
# rings are full during the GU tail and the act_q barrier); 0 = off
DN_PF = int(os.environ.get("FFN_DN_PF", "0"))
# GU weight chunks SW .. SW + PF0 - 1 prefetched into L2 at kernel entry, right behind the ring's first fill (the ring
# then idles until X_q is ready); 0 = off
PF0 = int(os.environ.get("FFN_PF0", "0"))
# TMEM as a second weight buffer: while the MMA warp waits for a B chunk, it copies landed weight chunks from the SMEM
# ring into free TMEM slots (32 columns each, behind the two accumulators) and releases their stages, so the W
# producer keeps streaming; those chunks' MMAs then read A from TMEM.  At most TSLOTS_MAX slots (0 = off).
TSLOTS_MAX = int(os.environ.get("FFN_TSLOTS", "15"))


TSLOTS_NT_MAX = int(os.environ.get("FFN_TSLOTS_NT_MAX", "128"))
TS_POLL_NS = int(os.environ.get("FFN_TS_POLL_NS", "0"))     # B poll while copying: 0 test_wait, else try_wait hint
SEG0_SLOTS = os.environ.get("FFN_SEG0_SLOTS", "1") == "1"
SEG0_NT_MAX = int(os.environ.get("FFN_SEG0_NT_MAX", "192"))
# NT > TSLOTS_NT_MAX: the DN accumulator in the last GU segment's buffer, weight slots in the other one (+ the columns
# behind both) from the end of GU on -- the W producer runs that much further ahead during the act_q barrier
DN_SLOTS = os.environ.get("FFN_DN_SLOTS", "0") == "1"
# two-segment CTAs: the end part's preload at the top of segment 0 (the partner's start part is 14 chunks shorter
# than ours, so its flag lands well before our segment 0 ends) instead of after our own publish
PRE_EARLY = os.environ.get("FFN_PRE_EARLY", "0") == "1"
# two-segment CTAs whose segment 0 is a start part: warp 3 watches the partner's flag; the epilogue preloads during
# segment 0 if the partner is ready before our own accumulator (else publish first, as before) -- the MMA warp no
# longer waits for our own publish + the preload between the segments, and our publish never waits for the partner
PRE_DYN = os.environ.get("FFN_PRE_DYN", "0") == "1"
# down-GEMM B loads gated per act_q chunk instead of by the grid-wide act_q count: every GU tile's store is counted
# (F_AQC), warp 3 polls the counters of our DN chunks (all lanes in parallel) and publishes a ready mask in SMEM
DN_RDY = os.environ.get("FFN_DN_RDY", "1") == "1"
# GU B (X_q) loads gated per X_q chunk the same way: warp 3 polls the 48 chunk counters, the B producer waits for its
# chunk's bit in SMEM (instead of polling every counter itself before its first load)
XQ_RDY = os.environ.get("FFN_XQ_RDY", "1") == "1"
XQ_SPIN_NS = int(os.environ.get("FFN_XQ_SPIN_NS", "0"))    # backoff between the X_q poller's rounds
# DN chunk order per CTA by the expected act_q readiness (static, from the GU schedule): chunks whose GU tiles finish
# early in their CTA's unit range first (slack = units the finishing CTA still processes after the tile; a
# three-segment CTA's last segment counts DN_ORDER_BIAS units); the sum order of the down GEMM is free
DN_ORDER = os.environ.get("FFN_DN_ORDER", "1") == "1"
DN_ORDER_BIAS = int(os.environ.get("FFN_DN_ORDER_BIAS", "6"))
DN_ORDER_NT_MIN = int(os.environ.get("FFN_DN_ORDER_NT_MIN", "129"))
# down tile on a cluster pair: ranks split the tokens (rank r: pieces [r PH, r PH + PH) over K chunks 0 .. 2 KP - 1)
# instead of the K chunks -> no DSMEM exchange of half accumulators; both ranks stream the same weight chunks
DN_NSPLIT = os.environ.get("FFN_DN_NSPLIT", "0") == "1"
# SwiGLU with the 16x256b TMEM shape: a gate lane's and its up lane's values land in the same thread (no shuffles /
# selects); SW16_B pieces per TMEM wait
SW16 = os.environ.get("FFN_SW16", "1") == "1"
SW16_B = int(os.environ.get("FFN_SW16_B", "2"))
# per-CTA epoch words instead of a grid-wide one advanced by the last CTA: no acq_rel atomic at the end of every CTA
EP_CTA = os.environ.get("FFN_EP_CTA", "1") == "1"
# the W producer issues at most W_HOLD chunks before this CTA's X_q item is released (0: no hold): fewer weight loads
# in flight while the X_q chain (pre load, stores, release fence) runs
W_HOLD = int(os.environ.get("FFN_W_HOLD", "0"))
# the W producer issues its down-weight loads only after the CTA's GU MMAs are done (the bandwidth goes to the GU loads
# of the CTAs still in GU, which gate everyone's act_q)
DN_HOLD = os.environ.get("FFN_DN_HOLD", "0") == "1"
# every CTA's first GU chunks are X_q chunks 0, 1, ...: the epilogue quantizes the first SQ of them straight into the
# B ring (SW128 K-major), skipping the global X_q store -> release -> poll -> TMA chain for them
SQ = int(os.environ.get("FFN_SQ", "0"))
IKET = os.environ.get("FFN_IKET", "0") == "1"
# two-segment CTAs (start part, end part): epilogue warps 8..11 preload the partner's start part into buffer 1 as soon
# as its flag is set (buffer 1 is unused before segment 1) while warps 4..7 publish our segment 0 -- instead of
# publish, then preload with all eight warps (the MMA warp waited ~5 us between the segments at M = 240)
PRE_SPLIT = os.environ.get("FFN_PRE_SPLIT", "1") == "1"
PRE_SPIN_NS = int(os.environ.get("FFN_PRE_SPIN_NS", "512"))   # PRE_SPLIT: backoff of the partner-flag poll
PRE_SPLIT_NT_MAX = int(os.environ.get("FFN_PRE_SPLIT_NT_MAX", "128"))
PRE_SPLIT_NT_MIN = int(os.environ.get("FFN_PRE_SPLIT_NT_MIN", "64"))
PRE_SPLIT_GRP = int(os.environ.get("FFN_PRE_SPLIT_GRP", "4"))
# DN finalize: the partner's token half goes through DSMEM as BF16 (half the bytes; DSMEM moves ~35 GB/s per
# direction) and is added to our FP32 partial + the helper's FP32 partial before the final BF16 rounding
EXCH_BF16 = os.environ.get("FFN_EXCH_BF16", "0") == "1"
PIECE_X = 4096 if EXCH_BF16 else 8192   # bytes of one exchanged piece (16 tokens x 128 rows)
# DN finalize: own + partner summed (in registers) as soon as the partner's pieces land, the helper's added when its
# copies land (the same order of additions)
FIN_SPLIT = os.environ.get("FFN_FIN_SPLIT", "0") == "1"
# DN finalize per group of two pieces: the partner's DSMEM pieces and the helper's bulk copies complete one mbarrier per
# group, and the finalize of a group starts as soon as it has landed (overlaps the ~38 GB/s DSMEM transfer)
FIN_GROUPS = os.environ.get("FFN_FIN_GROUPS", "1") == "1" and not FIN_SPLIT and not EXCH_BF16 and not DN_NSPLIT
NGRP = 4                    # groups of two pieces (PH <= 8)
FIN3 = os.environ.get("FFN_FIN3", "0") == "1" and HELP and not (FIN_SPLIT or EXCH_BF16 or DN_NSPLIT)
WS3 = 48                    # ws2 slots WS3 + 2 p + r: pair rank r's contribution to the helper's third of tile p
DN_WPOL_NORMAL = os.environ.get("FFN_DN_WPOL", "first") == "normal"   # L2 policy of the down weights' loads
EXP_DNB0 = os.environ.get("FFN_EXP_DNB0", "0") == "1"
EXP_DNW0 = os.environ.get("FFN_EXP_DNW0", "0") == "1"
EXP_GUB0 = os.environ.get("FFN_EXP_GUB0", "0") == "1"      # GU B (X_q) loads after the first SB skipped
EXP_GUBH = os.environ.get("FFN_EXP_GUBH", "0") == "1"      # GU B loads: every other one skipped
EXP_NOMMA = os.environ.get("FFN_EXP_NOMMA", "0") == "1"
EXP_NORDY = os.environ.get("FFN_EXP_NORDY", "0") == "1"    # DN B loads do not wait for act_q readiness
EXP_NOXQ = os.environ.get("FFN_EXP_NOXQ", "0") == "1"      # GU B loads do not wait for X_q readiness
EXP_NOPRE = os.environ.get("FFN_EXP_NOPRE", "0") == "1"    # end parts start without the partner's accumulator    # no MMAs issued (barriers still committed)


def tslots(nt):
    """TMEM weight slots for NT tokens (none above TSLOTS_NT_MAX: few slots, and the polling wait costs there)."""
    if nt > TSLOTS_NT_MAX:
        return 0
    return max(0, min(TSLOTS_MAX, (512 - 2 * nt) // 32))     # SwiGLU: four pieces' TMEM loads per wait
FIN_STAGE = os.environ.get("FFN_FIN_STAGE", "1") == "1"   # DN finalize: BF16 rows staged in SMEM, 16-byte stores     # DN k rotation per pair (0: every pair in the same k order)
FIN_DIRECT = os.environ.get("FFN_FIN_DIRECT", "1") == "1" and not (FIN_SPLIT or EXCH_BF16 or DN_NSPLIT or FIN3)
STAMPS = os.environ.get("FFN_STAMPS", "0") == "1"
DBG_NODN = os.environ.get("FFN_DBG_NODN", "0") == "1"       # debugging: skip the down phase (wrong results)
DBG_SPIN = os.environ.get("FFN_DBG_SPIN", "0") == "1"       # debugging: bounded waits in the down phase
DBG_NOCLUSTER = os.environ.get("FFN_DBG_NOCLUSTER", "0") == "1"
NSTAMP = 48

# flag words (x FLAG_STRIDE int32)
F_EPOCH = 0
F_XQ = 1                    # [KC1]
F_P1 = F_XQ + KC1           # [T1]
F_ACTQ = F_P1 + T1          # 1
F_AQC = F_ACTQ + 1          # [KC2] act_q chunk counters: 2 GU tiles per 128-column chunk
F_HLP = F_AQC + KC2         # [T2] helper partial published
F_HLP2 = F_HLP + T2        # [2 T2] FIN3: the helper's pieces of rank x's third published (2 p + x)
F_PH = F_HLP2 + 2 * T2      # [2 T2] FIN3: rank r's pieces of the helper's third published (2 p + r)
F_DONE = F_PH + 2 * T2      # 1
F_EP = F_DONE + 1           # [GMAX] EP_CTA: per-CTA epoch (each CTA's own word; all advance together every call)
NFLAGS = F_EP + fc.GMAX


def plan(nt):
    """(SW weight stages, SB B stages) for NT tokens."""
    # (NT <= 128: a 4th B stage costs no weight stage at NT <= 96 and pairs with W_INFLIGHT_SMALL)
    sb = int(os.environ.get("FFN_SB", "0")) or (4 if nt <= 128 else 3)
    rest = fc.SMEM_LIMIT - 4096 - sb * nt * TK - nt * 64
    sw = min(SWMAX, rest // W_STAGE)
    # DN finalize: the W ring takes ceil(NT / 32) partner pieces (8 KB) + as many BF16 output pieces (4 KB), the B ring
    # the helper's pieces (8 KB)
    ph = (nt // 16 + 1) // 2
    if ph * 8192 <= sb * nt * TK:
        assert ph * (8192 + 4096) <= sw * W_STAGE, (nt, sw, sb)
    else:   # small NT: the helper's pieces go to the W ring as well
        assert ph * (2 * 8192 + 4096) <= sw * W_STAGE, (nt, sw, sb)
    return sw, sb


@cute.jit
def _stamp(mSt: cute.Tensor, bidx: Int32, i: cutlass.Constexpr):
    if cutlass.const_expr(STAMPS):
        mSt[bidx * NSTAMP + i] = cute.arch.globaltimer()


@cute.jit
def _seg1(u0: Int32, u1: Int32, t: Int32):
    """GU: [klo, khi) of tile t in the unit range [u0, u1) (k mirrored: unit j <-> chunk 47 - j)."""
    ja = cutlass.max(u0 - t * KC1, Int32(0))
    jb = cutlass.min(u1 - t * KC1, Int32(KC1))
    return KC1 - jb, KC1 - ja


@cute.jit
def _dbg_wait(bar: cute.Pointer, phase: Int32, mSt: cute.Tensor, bidx: Int32, code: cutlass.Constexpr,
              cluster: cutlass.Constexpr = False):
    """DBG_SPIN: bounded mbarrier wait; records `code` (and gives up) after ~2^24 polls."""
    if cutlass.const_expr(DBG_SPIN):
        n = Int32(0)
        done = cute.arch.mbarrier_test_wait(bar, phase)
        while (not done) and n < (1 << 20):
            done = cute.arch.mbarrier_test_wait(bar, phase)
            n += 1
        if not done:
            mSt[bidx * NSTAMP + 40 + code] = Int64(1)
    else:
        if cutlass.const_expr(cluster):
            fc.wait_bar_cluster(bar, phase)
        else:
            fc.wait_bar(bar, phase)


@cute.jit
def _poll(bar: cute.Pointer, phase: Int32) -> Boolean:
    if cutlass.const_expr(TS_POLL_NS > 0):
        return fc.try_wait_hint(bar, phase, TS_POLL_NS)
    else:
        return cute.arch.mbarrier_test_wait(bar, phase)


@cute.jit
def _mma_chunk(i: Int32, copied: Int32, acc_addr: Int32, accf0: Int32, w_full: cute.Pointer, w_empty: cute.Pointer,
               b_full: cute.Pointer, b_empty: cute.Pointer, a_lo0: Int32, b_lo0: Int32, t_slot0: Int32, lim: Int32,
               SW: cutlass.Constexpr, SB: cutlass.Constexpr, NTS: cutlass.Constexpr, NT: cutlass.Constexpr,
               BSTAGE: cutlass.Constexpr, t_split: Int32 = Int32(1 << 30), t_slot1: Int32 = Int32(0),
               xbar: cute.Pointer = None, xph: Int32 = Int32(-1), idv: Int32 = Int32(-1)):
    """The MMAs of the CTA's i-th weight chunk (4 x K=32, the first with accumulate = accf0).  NTS > 0: while chunk
    i's B is not ready, landed weight chunks copied .. lim - 1 are moved SMEM -> TMEM slot (j % NTS) and their stages
    released; slot j at column t_slot0 + 32 j (j < t_split) else t_slot1 + 32 j.  xph >= 0: wait xbar's phase xph
    before the MMAs (the accumulator's release).  Returns the new `copied` (chunks < copied have their A in TMEM)."""
    s = i % SW
    sb = i % SB
    b_lo = b_lo0 + sb * (BSTAGE // 16)
    if idv == Int32(-1):
        idv = Int32(fc.idesc(128, NT))
    if cutlass.const_expr(NTS == 0):
        fc.wait_bar(w_full + s, (i // SW) & 1)
        fc.wait_bar(b_full + sb, (i // SB) & 1)
        fc.tc_fence_after()
        with cute.arch.elect_one():
            if cutlass.const_expr(not EXP_NOMMA):
                for kk in cutlass.range_constexpr(4):
                    accf = Int32(1)
                    if cutlass.const_expr(kk == 0):
                        accf = accf0
                    fc.umma_f8(acc_addr, a_lo0 + s * (W_STAGE // 16) + 2 * kk, b_lo + 2 * kk, idv, accf)
            tcgen05.commit(w_empty + s)
            tcgen05.commit(b_empty + sb)
    else:
        copied = cutlass.max(copied, i)
        ready = _poll(b_full + sb, (i // SB) & 1)
        while not ready:
            if (copied - i < NTS) & (copied < lim):
                # chunk `copied` has landed?  (its stage's previous chunk copied - SW < copied was consumed or copied,
                # so the parity test cannot see a stale phase)
                if cute.arch.mbarrier_test_wait(w_full + copied % SW, (copied // SW) & 1):
                    fc.tc_fence_after()
                    jc = copied % NTS
                    sc = t_slot0 + 32 * jc
                    if jc >= t_split:
                        sc = t_slot1 + 32 * jc
                    with cute.arch.elect_one():
                        for kb in cutlass.range_constexpr(4):
                            fc.tmem_cp_128x256b(sc + 8 * kb, a_lo0 + (copied % SW) * (W_STAGE // 16) + 2 * kb)
                        tcgen05.commit(w_empty + copied % SW)
                    copied = copied + 1
            ready = _poll(b_full + sb, (i // SB) & 1)
        from_tmem = i < copied
        if not from_tmem:
            fc.wait_bar(w_full + s, (i // SW) & 1)
        if cutlass.const_expr(xbar is not None):
            if xph >= 0:
                fc.wait_bar(xbar, xph)
        fc.tc_fence_after()
        ji = i % NTS
        si = t_slot0 + 32 * ji
        if ji >= t_split:
            si = t_slot1 + 32 * ji
        with cute.arch.elect_one():
            if from_tmem:
                for kk in cutlass.range_constexpr(4):
                    accf = Int32(1)
                    if cutlass.const_expr(kk == 0):
                        accf = accf0
                    fc.umma_f8_ta(acc_addr, si + 8 * kk, b_lo + 2 * kk, idv, accf)
            else:
                for kk in cutlass.range_constexpr(4):
                    accf = Int32(1)
                    if cutlass.const_expr(kk == 0):
                        accf = accf0
                    fc.umma_f8(acc_addr, a_lo0 + s * (W_STAGE // 16) + 2 * kk, b_lo + 2 * kk, idv, accf)
                tcgen05.commit(w_empty + s)
            tcgen05.commit(b_empty + sb)
    return copied


@cute.jit
def _epoch(mFlags: cute.Tensor, bidx: Int32) -> Int32:
    """The epoch of the previous call (read after griddepcontrol.wait)."""
    if cutlass.const_expr(EP_CTA):
        return fc.ld_acquire_gpu(_flag(mFlags, F_EP + bidx))
    else:
        return fc.ld_acquire_gpu(_flag(mFlags, F_EPOCH))


@cute.jit
def _tile_slack(t: Int32, G: cutlass.Constexpr) -> Int32:
    """GU units the CTA finishing tile t (the one holding its first unit: end part or whole tile) still processes
    after it; a three-segment CTA's last segment counts DN_ORDER_BIAS."""
    cf = ((KC1 * t + 1) * G + U1 - 1) // U1 - 1
    u0f = (cf * U1) // G
    u1f = ((cf + 1) * U1) // G
    nsf = (u1f - 1) // KC1 - u0f // KC1 + 1
    sl = cutlass.max(u1f - KC1 * t - KC1, Int32(0))
    if (sl == 0) & (nsf == 3):
        sl = Int32(DN_ORDER_BIAS)
    return sl


@cute.jit
def _post(mFlags: cute.Tensor, sig_bar: cute.Pointer, sig_word: cute.Pointer, sig_val: cute.Pointer, slot: Int32,
          word: Int32, val: Int32, kind: cutlass.Constexpr):
    """The flag release of `word` (kind 0: st.release val, 1: red.release.add val): posted to the signal warp (slot
    `slot`, after the caller's barrier ordered the data stores before this thread) or done here."""
    if cutlass.const_expr(SIG_WARP):
        fc.st_shared_b32(sig_word + slot, Uint32(word + (kind << 16)))
        fc.st_shared_b32(sig_val + slot, Uint32(val))
        cute.arch.mbarrier_arrive(sig_bar + slot)
    else:
        if cutlass.const_expr(kind == 0):
            fc.st_release_gpu(_flag(mFlags, word), val)
        else:
            fc.red_release_gpu_add(_flag(mFlags, word), val)


def _ikp(name):
    if IKET:
        from cutlass.cute.experimental import iket as _ik
        _ik.range_push(name)


def _ikq():
    if IKET:
        from cutlass.cute.experimental import iket as _ik
        _ik.range_pop()


def thirds(np_):
    """FIN3: piece ranges of the token thirds: [0, c0), [c0, c1), [c1, NP)."""
    return (np_ + 2) // 3, (2 * np_ + 2) // 3


@cute.jit
def _fin3(taddr: Int32, cf: Int32, n: Int32, srcA: cute.Pointer, barA: cute.Pointer, srcB: cute.Pointer,
          barB: cute.Pointer, sOut: cute.Pointer, mOut: cute.Tensor, t2: Int32, sc2: Float32, r: Int32, hh: Int32,
          e: Int32, epi_bar, clusA: cutlass.Constexpr, CMAX: cutlass.Constexpr, M: cutlass.Constexpr):
    """FIN3 finalize of our third: pieces cf .. cf + n - 1 = own (TMEM) + A + B (SMEM, [j][4][128][4] f32, group
    barriers per two pieces), scaled, BF16 -> hidden rows 16 cf .. of down tile t2."""
    NJ3 = (CMAX + 1) // 2
    for jp0 in cutlass.range_constexpr(0, NJ3, 4):
        js = [2 * (jp0 + jq) + hh for jq in range(4)]
        pcs = [cutlass.max(cutlass.min(jj_, n - 1), Int32(0)) for jj_ in js]
        v4 = fc.tmem_ld16x4(taddr + 16 * (cf + pcs[0]), taddr + 16 * (cf + pcs[1]), taddr + 16 * (cf + pcs[2]),
                            taddr + 16 * (cf + pcs[3]))
        for jq in cutlass.range_constexpr(4):
            if cutlass.const_expr(jp0 + jq < NJ3):
                if js[jq] < n:
                    j = js[jq]
                    if cutlass.const_expr(clusA):
                        fc.wait_bar_cluster(barA + (jp0 + jq), Int32(0))
                    else:
                        fc.wait_bar(barA + (jp0 + jq), Int32(0))
                    fc.wait_bar(barB + (jp0 + jq), Int32(0))
                    for jj in cutlass.range_constexpr(4):
                        a = fc.ld_shared_v4f((srcA + (j * 8192 + (jj * 128 + r) * 16)).align(16))
                        b = fc.ld_shared_v4f((srcB + (j * 8192 + (jj * 128 + r) * 16)).align(16))
                        for x in cutlass.range_constexpr(4):
                            y = v4[16 * jq + 4 * jj + x] + a[x] + b[x]
                            fc.st_shared_bf16(sOut + j * 4096 + (4 * jj + x) * 256 + r * 2, y * sc2)
    epi_bar.arrive_and_wait()
    for jj in cutlass.range_constexpr(CMAX):
        if jj < n:
            tok = 16 * (cf + jj) + e // 16
            if tok < M:
                w0, w1, w2, w3 = fc.ld_shared_v4((sOut + jj * 4096 + (e // 16) * 256 + (e % 16) * 16).align(16))
                fc.st_global_v4((mOut.iterator + (tok * HID + t2 * 128 + (e % 16) * 8)).align(16), w0, w1, w2, w3)


@cute.jit
def _store_pieces(taddr: Int32, cf: Int32, n: Int32, wsp: cute.Pointer, pofs: Int32, r: Int32,
                  CMAX: cutlass.Constexpr):
    """Pieces cf .. cf + n - 1 of our TMEM accumulator (this thread's row r) -> workspace pieces pofs + j ([4][128][4]
    f32 each, 8 KB)."""
    for jp0 in cutlass.range_constexpr(0, CMAX, 4):
        pcs = [cutlass.max(cutlass.min(Int32(jp0 + jq), n - 1), Int32(0)) for jq in range(4)]
        v4 = fc.tmem_ld16x4(taddr + 16 * (cf + pcs[0]), taddr + 16 * (cf + pcs[1]), taddr + 16 * (cf + pcs[2]),
                            taddr + 16 * (cf + pcs[3]))
        for jq in cutlass.range_constexpr(4):
            if cutlass.const_expr(jp0 + jq < CMAX):
                if jp0 + jq < n:
                    for jj in cutlass.range_constexpr(4):
                        fc.st_global_v4f((wsp + ((4 * (pofs + jp0 + jq) + jj) * 128 + r) * 4).align(16),
                                         v4[16 * jq + 4 * jj], v4[16 * jq + 4 * jj + 1], v4[16 * jq + 4 * jj + 2],
                                         v4[16 * jq + 4 * jj + 3])


@cute.jit
def _flag(mFlags: cute.Tensor, i) -> cute.Pointer:
    return mFlags.iterator + i * FLAG_STRIDE


@cute.jit
def _spin_ge(p: cute.Pointer, target: Int32):
    v = fc.ld_acquire_gpu(p)
    while v < target:
        v = fc.ld_acquire_gpu(p)


@cute.jit
def _swiglu(taddr: Int32, sAct: cute.Pointer, cl: Int32, is_up: Boolean, sc1: Float32, inv2: Float32, pfirst: Int32,
            NPC: cutlass.Constexpr, NP: cutlass.Constexpr):
    """SwiGLU + requant of pieces p = pfirst .. pfirst + NPC - 1 (< NP) -> sAct [NT][64] e4m3 (the TMEM loads of four
    pieces in flight per wait; out-of-range pieces re-read piece NP - 1 and are skipped)."""
    if cutlass.const_expr(SW_BATCH):
        for j0 in cutlass.range_constexpr(0, NPC, 4):
            pcs = [cutlass.min(pfirst + j0 + j, NP - 1) for j in range(4)]
            v4 = fc.tmem_ld16x4(taddr + 16 * pcs[0], taddr + 16 * pcs[1], taddr + 16 * pcs[2], taddr + 16 * pcs[3])
            for j in cutlass.range_constexpr(4):
                if cutlass.const_expr(j0 + j < NPC):
                    _swiglu_piece([v4[16 * j + x] for x in range(16)], pfirst + j0 + j, sAct, cl, is_up, sc1, inv2,
                                  NP)
    else:
        for j in cutlass.range_constexpr(NPC):
            p = pfirst + j
            if p < NP:
                v = fc.tmem_ld16(taddr + 16 * p)
                _swiglu_piece([v[x] for x in range(16)], p, sAct, cl, is_up, sc1, inv2, NP)


@cute.jit
def _swiglu16_block(v, sa: Int32, sc1: Float32, inv2: Float32):
    qs = []
    for x in cutlass.range_constexpr(4):
        q0, q1 = fc.swiglu_q2b(v[2 * x], v[2 * x + 1], v[8 + 2 * x], v[8 + 2 * x + 1], sc1, inv2)
        qs.append(q0)
        qs.append(q1)
    fc.st_e4m3_gu16(sa, qs[0], qs[1], qs[2], qs[3], qs[4], qs[5], qs[6], qs[7])


@cute.jit
def _swiglu16(taddr: Int32, sa: Int32, sc1: Float32, inv2: Float32, pfirst: Int32, NPC: cutlass.Constexpr,
              NP: cutlass.Constexpr):
    """SwiGLU + requant of pieces p = pfirst .. pfirst + NPC - 1 (< NP) with the 16x256b TMEM shape (gate and up of
    an intermediate column in the same thread).  sa: this thread's sAct byte address of (token 2 (lane % 4), column
    16 q + lane // 4) in piece 0."""
    if cutlass.const_expr(SW16_B == 2):
        for j0 in cutlass.range_constexpr(0, NPC, 2):
            pa = cutlass.min(pfirst + j0, NP - 1)
            pb = cutlass.min(pfirst + j0 + 1, NP - 1)
            v = fc.tmem_ld_gu16x2(taddr + 16 * pa, taddr + 16 * pb)
            if pfirst + j0 < NP:
                _swiglu16_block([v[x] for x in range(16)], sa + 1024 * pa, sc1, inv2)
            if cutlass.const_expr(j0 + 1 < NPC):
                if pfirst + j0 + 1 < NP:
                    _swiglu16_block([v[16 + x] for x in range(16)], sa + 1024 * pb, sc1, inv2)
    else:
        for j in cutlass.range_constexpr(NPC):
            p = pfirst + j
            if p < NP:
                v = fc.tmem_ld_gu16(taddr + 16 * p)
                _swiglu16_block([v[x] for x in range(16)], sa + 1024 * p, sc1, inv2)


@cute.jit
def _swiglu_piece(vals, p: Int32, sAct: cute.Pointer, cl: Int32, is_up: Boolean, sc1: Float32, inv2: Float32,
                  NP: cutlass.Constexpr):
    """SwiGLU + requant of one 16-token piece (this lane's 16 accumulator values) -> sAct."""
    if p < NP:
        # gate lane (i < 16) does tokens 16 p + 0..7, up lane (i >= 16) tokens 16 p + 8..15
        g = []
        uu = []
        for x in cutlass.range_constexpr(8):
            rcv = fc.shfl_xor_f32(fc.sel_f32(is_up, vals[x], vals[8 + x]), Int32(16))
            g.append(fc.sel_f32(is_up, rcv, vals[x]))
            uu.append(fc.sel_f32(is_up, vals[8 + x], rcv))
        qv = []
        for x in cutlass.range_constexpr(4):
            q0, q1 = fc.swiglu_q2(g[2 * x], g[2 * x + 1], uu[2 * x], uu[2 * x + 1], sc1, inv2)
            qv.append(q0)
            qv.append(q1)
        wlo = fc.cvt_e4m3x4(qv[0], qv[1], qv[2], qv[3])
        whi = fc.cvt_e4m3x4(qv[4], qv[5], qv[6], qv[7])
        tok0 = 16 * p + 8 * Int32(is_up)
        for x in cutlass.range_constexpr(4):
            fc.st_shared_b8(sAct + (tok0 + x) * 64 + cl, (wlo >> Uint32(8 * x)) & Uint32(0xFF))
            fc.st_shared_b8(sAct + (tok0 + 4 + x) * 64 + cl, (whi >> Uint32(8 * x)) & Uint32(0xFF))


@cute.jit
def _store_actq(sAct: cute.Pointer, mAq: cute.Tensor, t: Int32, tid: Int32, NTHR: cutlass.Constexpr,
                M: cutlass.Constexpr):
    """[M x 64] act_q block (sAct) -> act_q[:, 64 t : 64 t + 64]."""
    for vv in cutlass.range(tid, M * 4, NTHR, unroll=1):
        row = vv // 4
        part = vv % 4
        w0, w1, w2, w3 = fc.ld_shared_v4((sAct + row * 64 + part * 16).align(16))
        fc.st_global_v4((mAq.iterator + (row * INTER + t * 64 + part * 16)).align(16), w0, w1, w2, w3)
    fc.fence_proxy_async_global()


@cute.struct
class Storage:
    w_full: cute.struct.MemRange[Int64, SWMAX]
    w_empty: cute.struct.MemRange[Int64, SWMAX]
    b_full: cute.struct.MemRange[Int64, SBMAX]
    b_empty: cute.struct.MemRange[Int64, SBMAX]
    acc_full: cute.struct.MemRange[Int64, 2]
    acc_empty: cute.struct.MemRange[Int64, 2]
    pre_full: cute.struct.MemRange[Int64, 1]
    peer_free: cute.struct.MemRange[Int64, 1]   # arrived by the partner: its weight ring may take our pieces
    rx_full: cute.struct.MemRange[Int64, NGRP]  # the partner's pieces of our half (group g) have landed in our ring
    hx_full: cute.struct.MemRange[Int64, NGRP]  # the helper's pieces of our half (group g) have landed in our B ring
    dn_done: cute.struct.MemRange[Int64, 1]     # committed after our last DN MMA: the B ring is free
    partner_seen: cute.struct.MemRange[Int64, 1]  # PRE_DYN: warp 3 has seen the partner's start-part flag
    pre_choice: cute.struct.MemRange[Int32, 1]  # PRE_DYN: 1 = preload before our publish
    xq_ready: cute.struct.MemRange[Int32, 2]    # XQ_RDY: bit k = X_q chunk k complete (monotonic)
    dn_slack: cute.struct.MemRange[Int32, 48]   # DN_ORDER: expected-readiness slack of our DN chunk j
    dn_order: cute.struct.MemRange[Int32, 48]   # DN_ORDER: our j-th DN chunk (offset from k2)
    order_ready: cute.struct.MemRange[Int64, 1]  # DN_ORDER: dn_order written
    xq_done: cute.struct.MemRange[Int64, 1]     # W_HOLD: our X_q item is released
    gu_done: cute.struct.MemRange[Int64, 1]     # DN_HOLD: our GU MMAs are done
    sig_bar: cute.struct.MemRange[Int64, NSIGMAX]    # SIG_WARP: signal i posted
    sig_word: cute.struct.MemRange[Int32, NSIGMAX]   # SIG_WARP: flag word index | kind << 16 (0 st.release, 1 red.add)
    sig_val: cute.struct.MemRange[Int32, NSIGMAX]
    dn_ready: cute.struct.MemRange[Int32, 3]    # DN_RDY: bit j = our j-th DN chunk's act_q is complete (monotonic)
    tmem_holding: cute.struct.MemRange[Int32, 1]


@cute.kernel
def ffn_kernel(
    mS1i: cute.Tensor,
    mS1w: cute.Tensor,
    mS2i: cute.Tensor,
    mS2w: cute.Tensor,
    mPre: cute.Tensor,
    mXq: cute.Tensor,
    mAq: cute.Tensor,
    mWs1: cute.Tensor,
    mWs2: cute.Tensor,
    mFlags: cute.Tensor,
    mOut: cute.Tensor,
    mSt: cute.Tensor,
    tiled_mma: cute.TiledMma,
    tma_w1: cute.CopyAtom,
    mW1: cute.Tensor,
    tma_w2: cute.CopyAtom,
    mW2: cute.Tensor,
    a_layout: cute.ComposedLayout,
    tma_xq: cute.CopyAtom,
    mXqT: cute.Tensor,
    tma_aq: cute.CopyAtom,
    mAqT: cute.Tensor,
    b_layout: cute.ComposedLayout,
    tiled_mma2: cute.TiledMma,
    tma_aq2: cute.CopyAtom,
    mAqT2: cute.Tensor,
    b_layout2: cute.ComposedLayout,
    M: cutlass.Constexpr,
    NT: cutlass.Constexpr,
    G: cutlass.Constexpr,
    SW: cutlass.Constexpr,
    SB: cutlass.Constexpr,
):
    BSTAGE = NT * TK
    NP = NT // 16
    NTS = tslots(NT)
    # large NT: accumulator buffer 1 [NT, 2 NT) hosts weight slots during GU segment 0 (slot base 32-column aligned:
    # an A operand in TMEM at an unaligned column computes garbage)
    SLOT1 = (NT + 31) // 32 * 32
    NTS1 = (2 * NT - SLOT1) // 32 if (NTS == 0 and SEG0_SLOTS and NT <= SEG0_NT_MAX) else 0
    # DN slots (NTS == 0): the drained buffer D and the columns behind both buffers: D = 1: [SLOT1, 512); D = 0:
    # [0, 32 (NT // 32)) then [SLOT2, 512) -- the same count for NT a multiple of 16
    SLOT2 = (2 * NT + 31) // 32 * 32
    NTSD = min(TSLOTS_MAX, (512 - SLOT1) // 32) if (NTS == 0 and DN_SLOTS) else 0
    PHc = (NP + 1) // 2
    HX_IN_B = PHc * 8192 <= SB * BSTAGE     # the helper's pieces in the B ring (else in the W ring)
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
    peer = 1 - rank
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()

    smem = utils.SmemAllocator()
    storage = smem.allocate(Storage)
    sW = smem.allocate_array(Int8, SW * W_STAGE, byte_alignment=1024)
    sBr = smem.allocate_array(Int8, SB * BSTAGE, byte_alignment=1024)
    sAct = smem.allocate_array(Int8, NT * 64, byte_alignment=16)
    sAt = cute.make_tensor(cute.recast_ptr(sW, a_layout.inner, dtype=Float8E4M3FN), a_layout.outer)
    sBt = cute.make_tensor(cute.recast_ptr(sBr, b_layout.inner, dtype=Float8E4M3FN), b_layout.outer)
    w_full = storage.w_full.data_ptr()
    w_empty = storage.w_empty.data_ptr()
    b_full = storage.b_full.data_ptr()
    b_empty = storage.b_empty.data_ptr()
    acc_full = storage.acc_full.data_ptr()
    acc_empty = storage.acc_empty.data_ptr()
    pre_full = storage.pre_full.data_ptr()
    peer_free = storage.peer_free.data_ptr()
    rx_full = storage.rx_full.data_ptr()
    hx_full = storage.hx_full.data_ptr()
    dn_done = storage.dn_done.data_ptr()
    partner_seen = storage.partner_seen.data_ptr()
    pre_choice = storage.pre_choice.data_ptr()
    dn_ready = storage.dn_ready.data_ptr()
    sig_bar = storage.sig_bar.data_ptr()
    sig_word = storage.sig_word.data_ptr()
    sig_val = storage.sig_val.data_ptr()
    xq_ready = storage.xq_ready.data_ptr()
    dn_slack = storage.dn_slack.data_ptr()
    dn_order = storage.dn_order.data_ptr()
    order_ready = storage.order_ready.data_ptr()
    xq_done = storage.xq_done.data_ptr()
    gu_done = storage.gu_done.data_ptr()

    gW1 = cute.local_tile(mW1, (128, TK), (None, None))
    tW1s, tW1g = cpasync.tma_partition(tma_w1, 0, cute.make_layout(1), cute.group_modes(sAt, 0, 3),
                                       cute.group_modes(tiled_mma.get_slice(0).partition_A(gW1), 0, 3))
    gW2 = cute.local_tile(mW2, (128, TK), (None, None))
    tW2s, tW2g = cpasync.tma_partition(tma_w2, 0, cute.make_layout(1), cute.group_modes(sAt, 0, 3),
                                       cute.group_modes(tiled_mma.get_slice(0).partition_A(gW2), 0, 3))
    gXq = cute.local_tile(mXqT, (NT, TK), (None, None))
    tXs, tXg = cpasync.tma_partition(tma_xq, 0, cute.make_layout(1), cute.group_modes(sBt, 0, 3),
                                     cute.group_modes(tiled_mma.get_slice(0).partition_B(gXq), 0, 3))
    gAq = cute.local_tile(mAqT, (NT, TK), (None, None))
    tAs, tAg = cpasync.tma_partition(tma_aq, 0, cute.make_layout(1), cute.group_modes(sBt, 0, 3),
                                     cute.group_modes(tiled_mma.get_slice(0).partition_B(gAq), 0, 3))
    # DN_NSPLIT: a token half (N0 = 16 PH rows) of act_q per load
    PHn = (NP + 1) // 2
    N0 = 16 * PHn
    N1 = 16 * max(1, NP - PHn)
    gAq2 = cute.local_tile(mAqT2, (N0, TK), (None, None))
    sBt2 = cute.make_tensor(cute.recast_ptr(sBr, b_layout2.inner, dtype=Float8E4M3FN), b_layout2.outer)
    tAs2, tAg2 = cpasync.tma_partition(tma_aq2, 0, cute.make_layout(1), cute.group_modes(sBt2, 0, 3),
                                       cute.group_modes(tiled_mma2.get_slice(0).partition_B(gAq2), 0, 3))

    # GU unit range (mirrored k); DN: tile bidx // 2, chunks [48 rank, 48 rank + 48) for the first 96 CTAs
    u0 = (bidx * U1) // G
    u1 = ((bidx + 1) * U1) // G
    t1_first = u0 // KC1
    t1_last = (u1 - 1) // KC1
    nseg1 = t1_last - t1_first + 1
    klo_last, khi_last = _seg1(u0, u1, t1_last)
    end_part = klo_last > 0             # the last GU segment continues a partner's start part
    klo_f0, khi_f0 = _seg1(u0, u1, t1_first)
    # SQ: chunks 0 .. nsq - 1 of segment 0 (klo_f0 == 0 for every CTA: its range spans more than one tile)
    nsq = Int32(0)
    if cutlass.const_expr(SQ > 0):
        nsq = cutlass.min(cutlass.min(Int32(SQ), Int32(SB)), khi_f0 - klo_f0)
        if klo_f0 != 0:
            nsq = Int32(0)
    dyn = end_part & (nseg1 == 2) & (khi_f0 < KC1)
    if cutlass.const_expr((not PRE_DYN) or NTS1 > 0 or PRE_SPLIT):
        # (NTS1 > 0: buffer 1 holds weight slots during segment 0)
        dyn = Boolean(False)
    is_pair = bidx < DN_CTAS
    is_help = (bidx >= DN_CTAS) & (bidx < DN_CTAS + T2)
    if cutlass.const_expr(not HELP):
        is_help = Boolean(False)
    has_dn = is_pair | is_help
    if cutlass.const_expr(DBG_NODN):
        has_dn = Boolean(False)
    t2 = bidx // 2
    k2 = KP * rank
    nk2 = Int32(KP)
    idv_dn = Int32(fc.idesc(128, NT))
    if cutlass.const_expr(DN_NSPLIT):
        # both ranks: K chunks 0 .. 2 KP - 1; rank r: token pieces [r PH, r PH + own_n)
        k2 = Int32(0)
        nk2 = Int32(2 * KP)
        if rank == 0:
            idv_dn = Int32(fc.idesc(128, N0))
        else:
            idv_dn = Int32(fc.idesc(128, N1))
        if is_pair & (rank * PHn >= NP):
            has_dn = Boolean(False)             # NP == 1: rank 1 has no tokens
    if is_help:
        t2 = bidx - DN_CTAS
        k2 = Int32(2 * KP)
        nk2 = Int32(KHELP)
        idv_dn = Int32(fc.idesc(128, NT))
    # DN k order rotated per pair (the sum order of the down GEMM is free): the 48 CTAs of a K half do not all read
    # the same act_q chunk at the same moment
    koff = (t2 * DN_ROT) % nk2

    if warp_idx == W_WARP:
        cpasync.prefetch_descriptor(tma_w1)
        cpasync.prefetch_descriptor(tma_w2)
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(SW):
                cute.arch.mbarrier_init(w_full + i, 1)
                cute.arch.mbarrier_init(w_empty + i, 1)
            for i in cutlass.range_constexpr(SB):
                cute.arch.mbarrier_init(b_full + i, 1)
                cute.arch.mbarrier_init(b_empty + i, 1)
            for i in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(acc_full + i, 1)
                cute.arch.mbarrier_init(acc_empty + i, EPI)
            cute.arch.mbarrier_init(pre_full, EPI // 2 if PRE_SPLIT else EPI)
            cute.arch.mbarrier_init(peer_free, 1)
            for g in cutlass.range_constexpr(NGRP):
                cute.arch.mbarrier_init(rx_full + g, 1)
                cute.arch.mbarrier_init(hx_full + g, 1)
            cute.arch.mbarrier_init(dn_done, 1)
            cute.arch.mbarrier_init(partner_seen, 1)
            cute.arch.mbarrier_init(order_ready, 1)
            cute.arch.mbarrier_init(xq_done, 1)
            cute.arch.mbarrier_init(gu_done, 1)
            for i in cutlass.range_constexpr(NSIGMAX):
                cute.arch.mbarrier_init(sig_bar + i, 1)
            fc.st_shared_b32(dn_ready, Uint32(0))
            fc.st_shared_b32(dn_ready + 1, Uint32(0))
            fc.st_shared_b32(dn_ready + 2, Uint32(0))
            fc.st_shared_b32(xq_ready, Uint32(0))
            fc.st_shared_b32(xq_ready + 1, Uint32(0))
        cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    # every thread of the cluster arrives once: the partner's barriers are initialized before any DSMEM traffic
    cute.arch.cluster_arrive_relaxed()

    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=EPI + 32)
    epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=EPI)
    hb0_bar = pipeline.NamedBarrier(barrier_id=4, num_threads=EPI // 2)     # PRE_SPLIT: epilogue warps 4..7
    hb1_bar = pipeline.NamedBarrier(barrier_id=5, num_threads=EPI // 2)     # PRE_SPLIT: epilogue warps 8..11
    tmem_free_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=EPI + 32)
    tmem = utils.TmemAllocator(storage.tmem_holding.data_ptr(), barrier_for_retrieve=tmem_bar,
                               allocator_warp_id=MMA_WARP)

    # ================================================================== W producer: W1 chunks, then W2 chunks
    if warp_idx == W_WARP:
        if lane == 0:
            _stamp(mSt, bidx, 0)
            if cutlass.const_expr(STAMPS):
                mSt[bidx * NSTAMP + 29] = Int64(cute.arch.smid())
                mSt[bidx * NSTAMP + 36] = Int64(cute.arch.clock64())
                mSt[bidx * NSTAMP + 38] = cute.arch.globaltimer()
        pol = fc.l2_evict_first()
        polp0 = fc.l2_evict_normal()
        i = Int32(0)
        _ikp("w_gu")
        for t in cutlass.range(t1_first, t1_last + 1, unroll=1):
            klo, khi = _seg1(u0, u1, t)
            for k in cutlass.range(klo, khi, unroll=1):
                s = i % SW
                if cutlass.const_expr(W_HOLD > 0):
                    if i == W_HOLD:
                        fc.wait_bar(xq_done, Int32(0))
                if cutlass.const_expr(PF0 > 0):
                    if i == SW:
                        # the ring is full: prefetch the next PF0 chunks (walking the CTA's own GU chunk order)
                        pt = t
                        pk = k
                        for j in cutlass.range(PF0, unroll=1):
                            if pt <= t1_last:
                                fc.tma_prefetch(tma_w1, tW1g[(None, pt, pk)], polp0)
                                pk = pk + 1
                                plo, phi = _seg1(u0, u1, pt)
                                if pk >= phi:
                                    pt = pt + 1
                                    plo2, phi2 = _seg1(u0, u1, pt)
                                    pk = plo2
                if i >= SW:
                    fc.wait_bar(w_empty + s, ((i // SW) - 1) & 1)
                if cutlass.const_expr(0 < (W_INFLIGHT_SMALL if NT <= 128 else W_INFLIGHT) < SW):
                    if i >= (W_INFLIGHT_SMALL if NT <= 128 else W_INFLIGHT):
                        j = i - (W_INFLIGHT_SMALL if NT <= 128 else W_INFLIGHT)
                        fc.wait_bar(w_full + j % SW, (j // SW) & 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(w_full + s, W_STAGE)
                cute.copy(tma_w1, tW1g[(None, t, k)], tW1s[(None, s)], tma_bar_ptr=w_full + s, cache_policy=pol)
                i += 1
        _ikq()
        if has_dn:
            _ikp("w_dn")
            if cutlass.const_expr(DN_HOLD):
                fc.wait_bar(gu_done, Int32(0))
            if cutlass.const_expr(DN_WPOL_NORMAL):
                pol = polp0
            if cutlass.const_expr(DN_PF > 0):
                polp = fc.l2_evict_normal()
                for kj in cutlass.range(SW, cutlass.min(nk2, SW + DN_PF), unroll=1):
                    fc.tma_prefetch(tma_w2, tW2g[(None, t2, k2 + (kj + koff) % nk2)], polp)
            if cutlass.const_expr(DN_ORDER and NT >= DN_ORDER_NT_MIN):
                fc.wait_bar(order_ready, Int32(0))
            for kj in cutlass.range(nk2, unroll=1):
                k = k2 + (kj + koff) % nk2
                if cutlass.const_expr(DN_ORDER and NT >= DN_ORDER_NT_MIN):
                    k = k2 + Int32(fc.ld_shared_b32(dn_order + kj))
                s = i % SW
                if i >= SW:
                    fc.wait_bar(w_empty + s, ((i // SW) - 1) & 1)
                if cutlass.const_expr(0 < (W_INFLIGHT_DN_SMALL if NT <= 128 else W_INFLIGHT_DN) < SW):
                    if i >= (W_INFLIGHT_DN_SMALL if NT <= 128 else W_INFLIGHT_DN):
                        j = i - (W_INFLIGHT_DN_SMALL if NT <= 128 else W_INFLIGHT_DN)
                        fc.wait_bar(w_full + j % SW, (j // SW) & 1)
                if cutlass.const_expr(EXP_DNW0):
                    if kj >= SW:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(w_full + s)
                    else:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(w_full + s, W_STAGE)
                        cute.copy(tma_w2, tW2g[(None, t2, k)], tW2s[(None, s)], tma_bar_ptr=w_full + s,
                                  cache_policy=pol)
                else:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(w_full + s, W_STAGE)
                    cute.copy(tma_w2, tW2g[(None, t2, k)], tW2s[(None, s)], tma_bar_ptr=w_full + s, cache_policy=pol)
                i += 1
            _ikq()
        if lane == 0:
            _stamp(mSt, bidx, 1)

    # ================================================================== B producer: X_q chunks, then act_q chunks
    if warp_idx == B_WARP:
        cpasync.prefetch_descriptor(tma_xq)
        cpasync.prefetch_descriptor(tma_aq)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        ep1 = _epoch(mFlags, bidx) + 1
        if cutlass.const_expr((not PER_CHUNK) and (not XQ_RDY)):
            # lane l watches the X_q counters of chunks l and l + 32 (3 producers each per call)
            ok0 = Boolean(False)
            ok1 = Boolean(lane + 32 >= KC1)
            allok = Boolean(False)
            while not allok:
                if not ok0:
                    ok0 = fc.ld_acquire_gpu(_flag(mFlags, F_XQ + lane)) >= 3 * ep1
                if not ok1:
                    ok1 = fc.ld_acquire_gpu(_flag(mFlags, F_XQ + lane + 32)) >= 3 * ep1
                allok = cute.arch.vote_all_sync(ok0 & ok1)
            if lane == 0:
                _stamp(mSt, bidx, 3)
            fc.fence_proxy_async_global()
        xseen = Int64(0)                         # PER_CHUNK: bit k = X_q chunk k seen complete
        xs0 = Uint32(0)                          # XQ_RDY: the ready masks at our last fence
        xs1 = Uint32(0)
        i = Int32(0)
        for t in cutlass.range(t1_first, t1_last + 1, unroll=1):
            klo, khi = _seg1(u0, u1, t)
            for k in cutlass.range(klo, khi, unroll=1):
                s = i % SB
                if i >= SB:
                    fc.wait_bar(b_empty + s, ((i // SB) - 1) & 1)
                # SQ: the first nsq stages are written by the epilogue itself
                if i >= nsq:
                    if cutlass.const_expr(XQ_RDY and not EXP_NOXQ):
                        if k < 32:
                            if (xs0 & (Uint32(1) << Uint32(k))) == Uint32(0):
                                _ikp("b_xq_spin")
                                xs0 = fc.ld_volatile_shared_b32(xq_ready)
                                while (xs0 & (Uint32(1) << Uint32(k))) == Uint32(0):
                                    xs0 = fc.ld_volatile_shared_b32(xq_ready)
                                _ikq()
                                fc.fence_acq_rel_cta()
                                fc.fence_proxy_async_global()
                        else:
                            if (xs1 & (Uint32(1) << Uint32(k - 32))) == Uint32(0):
                                _ikp("b_xq_spin")
                                xs1 = fc.ld_volatile_shared_b32(xq_ready + 1)
                                while (xs1 & (Uint32(1) << Uint32(k - 32))) == Uint32(0):
                                    xs1 = fc.ld_volatile_shared_b32(xq_ready + 1)
                                _ikq()
                                fc.fence_acq_rel_cta()
                                fc.fence_proxy_async_global()
                        if i == 0:
                            if lane == 0:
                                _stamp(mSt, bidx, 3)
                    if cutlass.const_expr(PER_CHUNK):
                        if ((xseen >> Int64(k)) & Int64(1)) == Int64(0):
                            if lane == 0:
                                _spin_ge(_flag(mFlags, F_XQ + k), 3 * ep1)
                            cute.arch.sync_warp()
                            fc.fence_proxy_async_global()
                            xseen = xseen | (Int64(1) << Int64(k))
                            if i == 0:
                                if lane == 0:
                                    _stamp(mSt, bidx, 3)
                    skip = Boolean(False)
                    if cutlass.const_expr(EXP_GUB0):
                        skip = i >= SB
                    if cutlass.const_expr(EXP_GUBH):
                        skip = (i >= SB) & (i % 2 == 1)
                    if skip:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(b_full + s)
                    else:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(b_full + s, BSTAGE)
                        cute.copy(tma_xq, tXg[(None, 0, k)], tXs[(None, s)], tma_bar_ptr=b_full + s)
                i += 1
        if has_dn & (not PER_CHUNK_AQ) & (not DN_RDY):
            # act_q is complete once every CTA has stored its GU tiles
            if lane == 0:
                if cutlass.const_expr(DBG_SPIN):
                    n = Int32(0)
                    v = fc.ld_acquire_gpu(_flag(mFlags, F_ACTQ))
                    while v < G * ep1 and n < (1 << 20):
                        v = fc.ld_acquire_gpu(_flag(mFlags, F_ACTQ))
                        n += 1
                    if v < G * ep1:
                        mSt[bidx * NSTAMP + 41] = Int64(v)
                else:
                    _spin_ge(_flag(mFlags, F_ACTQ), G * ep1)
                _stamp(mSt, bidx, 8)
            cute.arch.sync_warp()
            fc.fence_proxy_async_global()
        if has_dn:
            sw0 = Uint32(0)             # DN_RDY: the ready masks at our last proxy fence
            sw1 = Uint32(0)
            sw2 = Uint32(0)
            if cutlass.const_expr(DN_ORDER and NT >= DN_ORDER_NT_MIN):
                fc.wait_bar(order_ready, Int32(0))
            for kj in cutlass.range(nk2, unroll=1):
                jb = (kj + koff) % nk2
                if cutlass.const_expr(DN_ORDER and NT >= DN_ORDER_NT_MIN):
                    jb = Int32(fc.ld_shared_b32(dn_order + kj))
                k = k2 + jb
                s = i % SB
                if i >= SB:
                    fc.wait_bar(b_empty + s, ((i // SB) - 1) & 1)
                if cutlass.const_expr(DN_RDY and not EXP_NORDY):
                    wsel = jb // 32
                    bit = Uint32(1) << Uint32(jb % 32)
                    cur = sw0
                    if wsel == 1:
                        cur = sw1
                    if wsel == 2:
                        cur = sw2
                    if (cur & bit) == Uint32(0):
                        _ikp("b_aq_spin")
                        cur = fc.ld_volatile_shared_b32(dn_ready + wsel)
                        while (cur & bit) == Uint32(0):
                            cur = fc.ld_volatile_shared_b32(dn_ready + wsel)
                        _ikq()
                        # warp 3 acquired these chunks' counters before setting their bits: order our TMA reads of
                        # act_q (async proxy) after that
                        fc.fence_acq_rel_cta()
                        fc.fence_proxy_async_global()
                        if wsel == 0:
                            sw0 = cur
                        if wsel == 1:
                            sw1 = cur
                        if wsel == 2:
                            sw2 = cur
                        if kj == 0:
                            if lane == 0:
                                _stamp(mSt, bidx, 8)
                if cutlass.const_expr(PER_CHUNK_AQ):
                    # act_q chunk k = GU tiles 2 k, 2 k + 1
                    if lane == 0:
                        _spin_ge(_flag(mFlags, F_AQC + k), 2 * ep1)
                        if kj == 0:
                            _stamp(mSt, bidx, 8)
                    cute.arch.sync_warp()
                    fc.fence_proxy_async_global()
                if cutlass.const_expr(EXP_DNB0):
                    if kj >= SB:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(b_full + s)
                    else:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(b_full + s, BSTAGE)
                        cute.copy(tma_aq, tAg[(None, 0, k)], tAs[(None, s)], tma_bar_ptr=b_full + s)
                elif cutlass.const_expr(DN_NSPLIT):
                    if is_pair:
                        # our token half: rows [N0 rank, N0 rank + N0) of act_q, at the base of B stage s (stages are
                        # NT rows apart: the N0-row layout's own stage stride is not the ring's)
                        sb2 = cute.make_tensor(cute.recast_ptr(sBr + s * BSTAGE, b_layout2.inner, dtype=Float8E4M3FN),
                                               b_layout2.outer)
                        tAs2s, _ = cpasync.tma_partition(tma_aq2, 0, cute.make_layout(1), cute.group_modes(sb2, 0, 3),
                                                         cute.group_modes(tiled_mma2.get_slice(0).partition_B(gAq2), 0,
                                                                          3))
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(b_full + s, N0 * TK)
                        cute.copy(tma_aq2, tAg2[(None, rank, k)], tAs2s[(None, 0)], tma_bar_ptr=b_full + s)
                    else:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(b_full + s, BSTAGE)
                        cute.copy(tma_aq, tAg[(None, 0, k)], tAs[(None, s)], tma_bar_ptr=b_full + s)
                else:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(b_full + s, BSTAGE)
                    cute.copy(tma_aq, tAg[(None, 0, k)], tAs[(None, s)], tma_bar_ptr=b_full + s)
                i += 1

    # ================================================================== warp 3: X_q chunk readiness (XQ_RDY)
    if cutlass.const_expr(XQ_RDY):
        if warp_idx == 3:
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_wait()
            tgx = 3 * (_epoch(mFlags, bidx) + 1)
            # lane l watches chunks l and l + 32 (3 producers each per call)
            okx0 = Boolean(False)
            okx1 = Boolean(lane + 32 >= KC1)
            allx = Boolean(False)
            while not allx:
                if not okx0:
                    okx0 = fc.ld_acquire_gpu(_flag(mFlags, F_XQ + lane)) >= tgx
                if not okx1:
                    okx1 = fc.ld_acquire_gpu(_flag(mFlags, F_XQ + lane + 32)) >= tgx
                mx0 = cute.arch.vote_ballot_sync(okx0)
                mx1 = cute.arch.vote_ballot_sync(okx1)
                cute.arch.sync_warp()
                if lane == 0:
                    fc.fence_acq_rel_cta()
                    fc.st_shared_b32(xq_ready, Uint32(mx0))
                    fc.st_shared_b32(xq_ready + 1, Uint32(mx1))
                allx = (Uint32(mx0) == Uint32(0xFFFFFFFF)) & (Uint32(mx1) == Uint32(0xFFFFFFFF))
                if cutlass.const_expr(XQ_SPIN_NS > 0):
                    if not allx:
                        cute.arch.inline_ptx("nanosleep.u32 " + str(XQ_SPIN_NS) + ";")
    # ================================================================== warp 3: our DN chunk order (DN_ORDER; after the
    # X_q poll: the order is needed only at the down phase)
    if cutlass.const_expr(DN_ORDER and NT >= DN_ORDER_NT_MIN):
        if warp_idx == 3:
            if has_dn:
                for jj in cutlass.range_constexpr(3):
                    j = lane + 32 * jj
                    if j < nk2:
                        kc = k2 + j
                        sl = cutlass.min(_tile_slack(2 * kc, G), _tile_slack(2 * kc + 1, G))
                        fc.st_shared_b32(dn_slack + j, Uint32(sl))
                cute.arch.sync_warp()
                for jj in cutlass.range_constexpr(3):
                    j = lane + 32 * jj
                    if j < nk2:
                        sj = Int32(fc.ld_shared_b32(dn_slack + j))
                        rk = Int32(0)
                        for j2 in cutlass.range(nk2, unroll=1):
                            s2 = Int32(fc.ld_shared_b32(dn_slack + j2))
                            if (s2 > sj) | ((s2 == sj) & (j2 < j)):
                                rk += 1
                        fc.st_shared_b32(dn_order + rk, Uint32(j))
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(order_ready)
    # ================================================================== warp 3: our DN chunks' act_q readiness (DN_RDY)
    if cutlass.const_expr(DN_RDY):
        if warp_idx == 3:
            if has_dn:
                if cutlass.const_expr(PDL):
                    cute.arch.griddepcontrol_wait()
                tgt = 2 * (_epoch(mFlags, bidx) + 1)
                # lane l watches our DN chunks j = l and l + 32 (chunk k2 + (j + koff) % nk2: GU tiles 2 k, 2 k + 1)
                ok0 = Boolean(lane >= nk2)
                ok1 = Boolean(lane + 32 >= nk2)
                ok2 = Boolean(lane + 64 >= nk2)
                ka = k2 + (lane + koff) % nk2
                kb = k2 + (lane + 32 + koff) % nk2
                kc = k2 + (lane + 64 + koff) % nk2
                allok = Boolean(False)
                while not allok:
                    if not ok0:
                        ok0 = fc.ld_acquire_gpu(_flag(mFlags, F_AQC + ka)) >= tgt
                    if not ok1:
                        ok1 = fc.ld_acquire_gpu(_flag(mFlags, F_AQC + kb)) >= tgt
                    if not ok2:
                        ok2 = fc.ld_acquire_gpu(_flag(mFlags, F_AQC + kc)) >= tgt
                    m0 = cute.arch.vote_ballot_sync(ok0)
                    m1 = cute.arch.vote_ballot_sync(ok1)
                    m2 = cute.arch.vote_ballot_sync(ok2)
                    cute.arch.sync_warp()
                    if lane == 0:
                        fc.fence_acq_rel_cta()
                        fc.st_shared_b32(dn_ready, Uint32(m0))
                        fc.st_shared_b32(dn_ready + 1, Uint32(m1))
                        fc.st_shared_b32(dn_ready + 2, Uint32(m2))
                    allok = ((Uint32(m0) == Uint32(0xFFFFFFFF)) & (Uint32(m1) == Uint32(0xFFFFFFFF))
                             & (Uint32(m2) == Uint32(0xFFFFFFFF)))
                    if not allok:
                        cute.arch.inline_ptx("nanosleep.u32 128;")

    # ================================================================== warp 3: the partner's start-part flag (PRE_DYN)
    if cutlass.const_expr(PRE_DYN):
        if warp_idx == 3:
            if dyn:
                if cutlass.const_expr(PDL):
                    cute.arch.griddepcontrol_wait()
                # not before our first B chunk has landed (the partner cannot be done before that), then a slow poll:
                # a tight acquire loop from the kernel start slows the X_q handoff of every CTA
                fc.wait_bar(b_full, Int32(0))
                if lane == 0:
                    ep1p = _epoch(mFlags, bidx) + 1
                    v = fc.ld_acquire_gpu(_flag(mFlags, F_P1 + t1_last))
                    while v < ep1p:
                        cute.arch.inline_ptx("nanosleep.u32 256;")
                        v = fc.ld_acquire_gpu(_flag(mFlags, F_P1 + t1_last))
                    cute.arch.mbarrier_arrive(partner_seen)
    # ================================================================== warp 3 (FIN3): the received pieces -> SMEM
    if cutlass.const_expr(FIN3):
        if warp_idx == 3:
            if has_dn:
                if cutlass.const_expr(PDL):
                    cute.arch.griddepcontrol_wait()
                ep1w = _epoch(mFlags, bidx) + 1
                c0w, c1w = thirds(NP)
                fc.wait_bar(dn_done, Int32(0))
                if lane == 0:
                    if is_pair:
                        # the helper's pieces of our third (absolute pieces c(rank) + j of ws2 slot t2) -> B ring
                        cfw = Int32(0)
                        nw = Int32(c0w)
                        if rank == 1:
                            cfw = Int32(c0w)
                            nw = Int32(c1w - c0w)
                        if nw > 0:
                            _spin_ge(_flag(mFlags, F_HLP2 + 2 * t2 + rank), ep1w)
                            _stamp(mSt, bidx, 45)
                            fc.fence_proxy_async_global()
                            for g in cutlass.range_constexpr(NGRP):
                                ngw = cutlass.max(cutlass.min(nw - 2 * g, Int32(2)), Int32(0))
                                cute.arch.mbarrier_arrive_and_expect_tx(hx_full + g, ngw * 8192)
                            hsrcw = mWs2.iterator + t2 * (128 * fc.NTMAX)
                            for j in cutlass.range(nw, unroll=1):
                                fc.bulk_g2s(sBr + j * 8192, (hsrcw + (cfw + j) * 2048).align(16), Int32(8192),
                                            hx_full + j // 2)
                    else:
                        # the helper: rank 0's / rank 1's pieces of our third -> W ring / B ring
                        n2w = NP - c1w
                        if cutlass.const_expr(NP - c1w > 0):
                            for x in cutlass.range_constexpr(2):
                                bar_x = rx_full if x == 0 else hx_full
                                dst_x = sW if x == 0 else sBr
                                _spin_ge(_flag(mFlags, F_PH + 2 * t2 + x), ep1w)
                                fc.fence_proxy_async_global()
                                for g in cutlass.range_constexpr(NGRP):
                                    ngw = max(min(n2w - 2 * g, 2), 0)
                                    cute.arch.mbarrier_arrive_and_expect_tx(bar_x + g, Int32(ngw * 8192))
                                psrc = mWs2.iterator + (WS3 + 2 * t2 + x) * (128 * fc.NTMAX)
                                for j in cutlass.range_constexpr(NP - c1w):
                                    fc.bulk_g2s(dst_x + j * 8192, (psrc + j * 2048).align(16), Int32(8192),
                                                bar_x + j // 2)
    # ================================================================== warp 3: the helper's partial -> our B ring
    if cutlass.const_expr(HELP and not FIN3):
        if warp_idx == 3:
            if is_pair & has_dn:
                if cutlass.const_expr(PDL):
                    cute.arch.griddepcontrol_wait()
                ep1w = _epoch(mFlags, bidx) + 1
                PHw = (NP + 1) // 2
                own0w = rank * PHw
                own_nw = cutlass.min(Int32(PHw), NP - own0w)
                sHxw = sBr if HX_IN_B else sW + PHw * 8192
                hsrcw = mWs2.iterator + t2 * (128 * fc.NTMAX)
                # our DN MMAs are done: the B ring is free (a dedicated barrier: waiting on acc_full's parity without
                # having seen its earlier phases returns at once when the barrier is still in an earlier phase)
                fc.wait_bar(dn_done, Int32(0))
                if lane == 0:
                    _spin_ge(_flag(mFlags, F_HLP + t2), ep1w)
                    _stamp(mSt, bidx, 45)
                    fc.fence_proxy_async_global()
                    if cutlass.const_expr(FIN_GROUPS):
                        for g in cutlass.range_constexpr(NGRP):
                            ngw = cutlass.max(cutlass.min(own_nw - 2 * g, Int32(2)), Int32(0))
                            cute.arch.mbarrier_arrive_and_expect_tx(hx_full + g, ngw * 8192)
                        for j in cutlass.range(own_nw, unroll=1):
                            fc.bulk_g2s(sHxw + j * 8192, (hsrcw + (own0w + j) * 2048).align(16), Int32(8192),
                                        hx_full + j // 2)
                    else:
                        cute.arch.mbarrier_arrive_and_expect_tx(hx_full, own_nw * 8192)
                        for j in cutlass.range(own_nw, unroll=1):
                            fc.bulk_g2s(sHxw + j * 8192, (hsrcw + (own0w + j) * 2048).align(16), Int32(8192), hx_full)

    # ================================================================== MMA warp
    if warp_idx == MMA_WARP:
        tmem.allocate(512)
        tmem_bar.arrive()
        acc_base = tmem.retrieve_ptr(Float32)
        t0 = Int32(acc_base.toint())
        a_lo0 = fc.umma_desc_lo(Int32(sW.toint()))
        b_lo0 = fc.umma_desc_lo(Int32(sBr.toint()))
        t_slot0 = t0 + 2 * NT                   # TMEM weight slots behind the two accumulators
        copied = Int32(0)
        i = Int32(0)
        seg = Int32(0)
        for t in cutlass.range(t1_first, t1_last + 1, unroll=1):
            klo, khi = _seg1(u0, u1, t)
            a = seg % 2
            if klo > 0:
                # end part: the epilogue has loaded the partner's accumulator into buffer a
                if lane == 0:
                    _stamp(mSt, bidx, 30)
                _ikp("m_pre_wait")
                if cutlass.const_expr(not EXP_NOPRE):
                    fc.wait_bar(pre_full, Int32(0))
                _ikq()
                fc.tc_fence_after()
                if lane == 0:
                    _stamp(mSt, bidx, 31)
            elif seg >= 2:
                fc.wait_bar(acc_empty + a, ((seg // 2) - 1) & 1)
                fc.tc_fence_after()
            acc_addr = t0 + a * NT
            for k in cutlass.range(klo, khi, unroll=1):
                # a tile's chunk 0 starts its accumulator from zero
                if cutlass.const_expr(NTS > 0):
                    copied = _mma_chunk(i, copied, acc_addr, Int32(k != 0), w_full, w_empty, b_full, b_empty, a_lo0,
                                        b_lo0, t_slot0, Int32(1 << 30), SW, SB, NTS, NT, BSTAGE)
                elif cutlass.const_expr(NTS1 > 0):
                    if seg == 0:
                        # segment 0: accumulator buffer 1 is unused until segment 1 -> weight slots (segment 0's
                        # chunks only, all consumed before segment 1 starts)
                        copied = _mma_chunk(i, copied, acc_addr, Int32(k != 0), w_full, w_empty, b_full, b_empty,
                                            a_lo0, b_lo0, t0 + SLOT1, khi - klo, SW, SB, NTS1, NT, BSTAGE)
                    else:
                        copied = _mma_chunk(i, copied, acc_addr, Int32(k != 0), w_full, w_empty, b_full, b_empty,
                                            a_lo0, b_lo0, t_slot0, Int32(0), SW, SB, 0, NT, BSTAGE)
                else:
                    copied = _mma_chunk(i, copied, acc_addr, Int32(k != 0), w_full, w_empty, b_full, b_empty, a_lo0,
                                        b_lo0, t_slot0, Int32(0), SW, SB, 0, NT, BSTAGE)
                if cutlass.const_expr(STAMPS):
                    if i == 0:
                        if lane == 0:
                            _stamp(mSt, bidx, 4)
                i += 1
            with cute.arch.elect_one():
                tcgen05.commit(acc_full + a)
            seg += 1
        if lane == 0:
            _stamp(mSt, bidx, 5)
        _ikp("m_dn")
        if cutlass.const_expr(DN_HOLD):
            with cute.arch.elect_one():
                tcgen05.commit(gu_done)
        if has_dn:
            if cutlass.const_expr(NTSD > 0):
                # the DN accumulator: buffer L of the last GU segment (released by its SwiGLU, waited before the
                # first DN MMA); weight slots: buffer D (drained since segment seg - 2) and the columns behind both
                aL = (seg + 1) % 2
                aD = seg % 2
                if seg >= 2:
                    fc.wait_bar(acc_empty + aD, ((seg - 2) // 2) & 1)
                    fc.tc_fence_after()
                ts0 = t0 + aD * SLOT1
                tsplit = Int32(1 << 30)
                if aD == 0:
                    tsplit = Int32(NT // 32)
                ts1 = t0 + SLOT2 - 32 * (NT // 32)
                xph0 = ((seg - 1) // 2) & 1
                acc_addr = t0 + aL * NT
                for k in cutlass.range(nk2, unroll=1):
                    xph = Int32(-1)
                    if k == 0:
                        xph = xph0
                    copied = _mma_chunk(i, copied, acc_addr, Int32(k != 0), w_full, w_empty, b_full, b_empty, a_lo0,
                                        b_lo0, ts0, Int32(1 << 30), SW, SB, NTSD, NT, BSTAGE, tsplit, ts1,
                                        acc_empty + aL, xph)
                    if cutlass.const_expr(STAMPS):
                        if k == 0:
                            if lane == 0:
                                mSt[bidx * NSTAMP + 18] = cute.arch.globaltimer()
                    i += 1
                a = aL
            else:
                a = seg % 2
                if seg >= 2:
                    fc.wait_bar(acc_empty + a, ((seg // 2) - 1) & 1)
                    fc.tc_fence_after()
                acc_addr = t0 + a * NT
                for k in cutlass.range(nk2, unroll=1):
                    copied = _mma_chunk(i, copied, acc_addr, Int32(k != 0), w_full, w_empty, b_full, b_empty, a_lo0,
                                        b_lo0, t_slot0, Int32(1 << 30), SW, SB, NTS, NT, BSTAGE, idv=idv_dn)
                    if cutlass.const_expr(STAMPS):
                        if k == 0:
                            if lane == 0:
                                mSt[bidx * NSTAMP + 18] = cute.arch.globaltimer()
                    i += 1
            with cute.arch.elect_one():
                tcgen05.commit(acc_full + a)
                tcgen05.commit(dn_done)
        _ikq()

        if lane == 0:
            _stamp(mSt, bidx, 9)
        # wait for the epilogue's last TMEM accesses before freeing
        tmem_free_bar.arrive_and_wait()
        tmem.free(acc_base)

    # ================================================================== epilogue warps 4..11 (+ X_q quantization)
    # ================================================================== signal warp: posted flag releases
    if cutlass.const_expr(SIG_WARP):
        if warp_idx == SIG_W:
            if lane == 0:
                for i in cutlass.range(nseg1, unroll=1):
                    fc.wait_bar(sig_bar + i, Int32(0))
                    wd = Int32(fc.ld_shared_b32(sig_word + i))
                    v = Int32(fc.ld_shared_b32(sig_val + i))
                    if (wd >> 16) == 1:
                        fc.red_release_gpu_add(_flag(mFlags, wd & 0xFFFF), v)
                    else:
                        fc.st_release_gpu(_flag(mFlags, wd & 0xFFFF), v)
                    if cutlass.const_expr(STAMPS):
                        if i == nseg1 - 1:
                            _stamp(mSt, bidx, 46)

    if (warp_idx >= EPI_WARP0) if cutlass.const_expr(not SIG_WARP) else ((warp_idx >= EPI_WARP0) & (warp_idx < SIG_W)):
        e = tidx - EPI_WARP0 * 32           # 0..255
        q = warp_idx % 4                     # TMEM lane quadrant: accumulator rows 32 q .. 32 q + 31
        hh = (warp_idx - EPI_WARP0) // 4     # which half of the 16-token pieces
        r = 32 * q + lane                    # accumulator row = TMEM lane
        P0 = (NP + 1) // 2
        pbase = hh * P0
        s1i = mS1i[0]
        s1w = mS1w[0]
        s2i = mS2i[0]
        s2w = mS2w[0]
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        if e == 0:
            _stamp(mSt, bidx, 2)
        ep1 = _epoch(mFlags, bidx) + 1
        if cutlass.const_expr(STAMPS):
            if e == 0:
                mSt[160 * NSTAMP + (ep1 & 1) * 320 + 2 * bidx] = cute.arch.globaltimer()
        inv1 = fc.rcp_full(s1i)
        inv2 = fc.rcp_full(s2i)
        sc1 = s1i * s1w
        sc2 = s2i * s2w
        # -------- SQ: X_q chunks 0 .. nsq - 1 (all NT rows; rows >= M zero) -> B stages 0 .. nsq - 1, SW128 K-major:
        # row r's 16-byte unit c at r * 128 + 16 (c ^ (r % 8))
        if cutlass.const_expr(SQ > 0):
          if hh == 1:
            eq = e - EPI // 2
            NIQ = (NT * 8 + EPI // 2 - 1) // (EPI // 2)
            for kq in cutlass.range(nsq, unroll=1):
                qv = []
                for it in cutlass.range_constexpr(NIQ):
                    v = eq + it * (EPI // 2)
                    vv = cutlass.min(v, M * 8 - 1)
                    qv.append(fc.ld_cg_v8((mPre.iterator + ((vv // 8) * HID + kq * TK + (vv % 8) * 16)).align(32)))
                for it in cutlass.range_constexpr(NIQ):
                    v = eq + it * (EPI // 2)
                    if v < NT * 8:
                        rq = v // 8
                        cq = v % 8
                        w0, w1, w2, w3 = fc.quant16(qv[it], inv1)
                        if rq >= M:
                            w0 = Uint32(0)
                            w1 = Uint32(0)
                            w2 = Uint32(0)
                            w3 = Uint32(0)
                        fc.st_shared_v4((sBr + kq * BSTAGE + rq * 128 + 16 * (cq ^ (rq % 8))).align(16), w0, w1, w2, w3)
            cute.arch.fence_view_async_shared()
            hb1_bar.arrive_and_wait()
            if e == EPI // 2:
                for kq in cutlass.range(nsq, unroll=1):
                    cute.arch.mbarrier_arrive(b_full + kq)
                _stamp(mSt, bidx, 3)
        # -------- X_q: item bidx = (chunk bidx // 3, row third bidx % 3) of pre -> e4m3
        EPQ = EPI // 2 if SQ > 0 else EPI        # threads of the X_q item (SQ: epilogue half 0 only)
        if (bidx < NQ_ITEMS) & ((hh == 0) | Boolean(SQ == 0)):
            R3 = (M + 2) // 3
            qc = bidx // 3
            r0 = (bidx % 3) * R3
            nrows = cutlass.min(R3, M - r0)
            NI = (R3 * 8 + EPQ - 1) // EPQ
            vals = []
            for it in cutlass.range_constexpr(NI):
                v = e + it * EPQ
                vv = cutlass.min(v, nrows * 8 - 1)
                vals.append(fc.ld_cg_v8((mPre.iterator + ((r0 + vv // 8) * HID + qc * TK + (vv % 8) * 16)).align(32)))
            if cutlass.const_expr(STAMPS):
                if e == 0:
                    # a fake dependency on the loaded values, so the stamp waits for the loads
                    y = vals[0][0] ^ vals[NI - 1][7]
                    y = cute.arch.inline_ptx("mov.b32 {$w0}, {$r0};", write_only_types=[Uint32], read_only_args=[y])
                    if y == Uint32(0x7FC0FFEE):
                        mSt[bidx * NSTAMP + 47] = Int64(1)
                    _stamp(mSt, bidx, 22)
            for it in cutlass.range_constexpr(NI):
                v = e + it * EPQ
                if v < nrows * 8:
                    w0, w1, w2, w3 = fc.quant16(vals[it], inv1)
                    fc.st_global_v4((mXq.iterator + ((r0 + v // 8) * HID + qc * TK + (v % 8) * 16)).align(16),
                                    w0, w1, w2, w3)
            if e == 0:
                _stamp(mSt, bidx, 23)
            fc.fence_proxy_async_global()
            if e == 0:
                _stamp(mSt, bidx, 24)
            if cutlass.const_expr(SQ > 0):
                hb0_bar.arrive_and_wait()
            else:
                epi_bar.arrive_and_wait()
            if e == 0:
                fc.red_release_gpu_add(_flag(mFlags, F_XQ + qc), Int32(1))
                _stamp(mSt, bidx, 25)
                if cutlass.const_expr(W_HOLD > 0):
                    cute.arch.mbarrier_arrive(xq_done)
        else:
            if cutlass.const_expr(W_HOLD > 0):
                if e == 0:
                    cute.arch.mbarrier_arrive(xq_done)

        tmem_bar.arrive_and_wait()
        acc_base = Int32(tmem.retrieve_ptr(Float32).toint()) + ((32 * q) << 16)
        is_up = lane >= 16
        cl = 16 * q + (lane % 16)            # intermediate column within the GU tile
        sa16 = Int32(sAct.toint()) + (2 * (lane % 4)) * 64 + 16 * q + lane // 4    # SW16
        seg = Int32(0)
        # ============================ GU epilogues
        # the end part's preload at the top of segment nseg1 - 2 (buffer (nseg1 - 1) % 2 is drained there), and never
        # before our own start part (segment 0) is published -- waiting for the partner first would chain the CTAs
        klo_first, khi_first = _seg1(u0, u1, t1_first)
        pre_at = cutlass.max(nseg1 - 2, Int32(khi_first < KC1))
        if cutlass.const_expr(PRE_EARLY):
            pre_at = cutlass.max(nseg1 - 2, Int32(0))
        if cutlass.const_expr(NTS1 > 0):
            # buffer 1 holds weight slots during GU segment 0: no preload into it before segment 0 is done
            pre_at = cutlass.max(nseg1 - 2, Int32(1))
        psrc = mWs1.iterator + t1_last * (128 * fc.NTMAX)
        paddr = acc_base + ((nseg1 - 1) % 2) * NT
        pre_done = Boolean(False)
        nsw = Int32(0)
        tstart = t1_first
        split2 = end_part & (nseg1 == 2) & (khi_first < KC1)
        if cutlass.const_expr((not PRE_SPLIT) or NTS1 > 0 or NT > PRE_SPLIT_NT_MAX or NT < PRE_SPLIT_NT_MIN):
            split2 = Boolean(False)
        if split2:
            if hh == 1:
                # buffer 0 belongs to the publishers in GU: release our share of its acc_empty right away
                cute.arch.mbarrier_arrive(acc_empty)
                if e == EPI // 2:
                    # (a slow poll: the flag is usually ~15 us away, and tight acquire loops of 100+ CTAs slow the
                    # weight stream)
                    v = fc.ld_acquire_gpu(_flag(mFlags, F_P1 + t1_last))
                    while v < ep1:
                        if cutlass.const_expr(PRE_SPIN_NS > 0):
                            cute.arch.inline_ptx("nanosleep.u32 " + str(PRE_SPIN_NS) + ";")
                        v = fc.ld_acquire_gpu(_flag(mFlags, F_P1 + t1_last))
                    _stamp(mSt, bidx, 7)
                hb1_bar.arrive_and_wait()
                fc.preload_acc(acc_base + NT, psrc, r, Int32(0), NP, NP, PRE_SPLIT_GRP if NT > 128 else 4)
                fc.tc_fence_before()
                cute.arch.mbarrier_arrive(pre_full)
                if cutlass.const_expr(STAMPS):
                    if e == EPI // 2:
                        _stamp(mSt, bidx, 35)
            else:
                fc.wait_bar(acc_full, Int32(0))
                fc.tc_fence_after()
                if cutlass.const_expr(STAMPS):
                    if e == 0:
                        _stamp(mSt, bidx, 34)
                fc.publish_acc(acc_base, mWs1.iterator + t1_first * (128 * fc.NTMAX), r, Int32(0), NP, NP,
                               PRE_SPLIT_GRP if NT > 128 else 4)
                fc.tc_fence_before()
                cute.arch.mbarrier_arrive(acc_empty)
                hb0_bar.arrive_and_wait()
                if e == 0:
                    _post(mFlags, sig_bar, sig_word, sig_val, Int32(0), F_P1 + t1_first, ep1, 0)
                    _stamp(mSt, bidx, 11)
            seg = Int32(1)
            tstart = t1_first + 1
            pre_done = Boolean(True)
        if dyn:
            # whichever comes first: our segment-0 accumulator (publish first) or the partner's flag (preload first)
            if e == 0:
                ch = Int32(0)
                done = Boolean(False)
                while not done:
                    if cute.arch.mbarrier_test_wait(acc_full, Int32(0)):
                        done = Boolean(True)
                    elif cute.arch.mbarrier_test_wait(partner_seen, Int32(0)):
                        ch = Int32(1)
                        done = Boolean(True)
                fc.st_shared_b32(pre_choice, Uint32(ch))
            epi_bar.arrive_and_wait()
            if fc.ld_shared_b32(pre_choice) == Uint32(1):
                if e == 0:
                    _stamp(mSt, bidx, 7)
                fc.preload_acc(paddr, psrc, r, pbase, P0, NP)
                fc.tc_fence_before()
                cute.arch.mbarrier_arrive(pre_full)
                if cutlass.const_expr(STAMPS):
                    if e == 0:
                        _stamp(mSt, bidx, 35)
                pre_done = Boolean(True)
        for t in cutlass.range(tstart, t1_last + 1, unroll=1):
            klo, khi = _seg1(u0, u1, t)
            a = seg % 2
            taddr = acc_base + a * NT
            wsp = mWs1.iterator + t * (128 * fc.NTMAX)
            if end_part & (not pre_done):
                if seg == pre_at:
                    # -------- preload: the partner's start-part accumulator of tile t1_last -> TMEM
                    if dyn:
                        fc.wait_bar(partner_seen, Int32(0))
                        if e == 0:
                            _stamp(mSt, bidx, 7)
                    else:
                        if e == 0:
                            _spin_ge(_flag(mFlags, F_P1 + t1_last), ep1)
                            _stamp(mSt, bidx, 7)
                    epi_bar.arrive_and_wait()
                    fc.preload_acc(paddr, psrc, r, pbase, P0, NP)
                    fc.tc_fence_before()
                    if cutlass.const_expr(PRE_SPLIT):
                        # (pre_full counts warps 8..11 only)
                        epi_bar.arrive_and_wait()
                        if hh == 1:
                            cute.arch.mbarrier_arrive(pre_full)
                    else:
                        cute.arch.mbarrier_arrive(pre_full)
                    if cutlass.const_expr(STAMPS):
                        if e == 0:
                            _stamp(mSt, bidx, 35)
            _ikp("e_acc_wait")
            fc.wait_bar(acc_full + a, (seg // 2) & 1)
            _ikq()
            fc.tc_fence_after()
            if cutlass.const_expr(STAMPS):
                if (e == 0) & (seg == nseg1 - 1):
                    _stamp(mSt, bidx, 26)
                if (e == 0) & (seg == 0):
                    _stamp(mSt, bidx, 34)
            if khi < KC1:
                # -------- start part of tile t: FP32 accumulator -> workspace, then the tile's flag
                _ikp("e_publish")
                fc.publish_acc(taddr, wsp, r, pbase, P0, NP)
                _ikq()
                fc.tc_fence_before()
                cute.arch.mbarrier_arrive(acc_empty + a)
                epi_bar.arrive_and_wait()
                if e == 0:
                    _post(mFlags, sig_bar, sig_word, sig_val, seg, F_P1 + t, ep1, 0)
                    _stamp(mSt, bidx, 11)
            else:
                # -------- whole tile / end part: SwiGLU + requant -> act_q[:, 64 t : 64 t + 64]
                _ikp("e_swiglu")
                if cutlass.const_expr(SW16):
                    _swiglu16(taddr, sa16, sc1, inv2, pbase, P0, NP)
                else:
                    _swiglu(taddr, sAct, cl, is_up, sc1, inv2, pbase, P0, NP)
                _ikq()
                fc.tc_fence_before()
                cute.arch.mbarrier_arrive(acc_empty + a)
                epi_bar.arrive_and_wait()
                if cutlass.const_expr(STAMPS):
                    if (e == 0) & (seg == nseg1 - 1):
                        _stamp(mSt, bidx, 27)
                _ikp("e_aq_store")
                _store_actq(sAct, mAq, t, e, EPI, M)
                epi_bar.arrive_and_wait()
                _ikq()
                if cutlass.const_expr(STAMPS):
                    if (e == 0) & (seg == nseg1 - 1):
                        _stamp(mSt, bidx, 28)
                    if e == 0:
                        # the act_q tiles of this CTA: (tile, stored at) in slots 40 / 41 and 42 / 43
                        js = cutlass.min(Int32(1), nsw)
                        mSt[bidx * NSTAMP + 40 + 2 * js] = Int64(t + 1)
                        mSt[bidx * NSTAMP + 41 + 2 * js] = cute.arch.globaltimer()
                nsw += 1
                if cutlass.const_expr(PER_CHUNK_AQ or DN_RDY):
                    if e == 0:
                        _post(mFlags, sig_bar, sig_word, sig_val, seg, F_AQC + t // 2, Int32(1), 1)
                        if cutlass.const_expr(STAMPS and not SIG_WARP):
                            if seg == nseg1 - 1:
                                _stamp(mSt, bidx, 46)
            seg += 1
        # every GU tile of this CTA is in act_q (the grid-wide count: only without DN_RDY)
        if cutlass.const_expr(not DN_RDY):
            epi_bar.arrive_and_wait()
            if e == 0:
                fc.red_release_gpu_add(_flag(mFlags, F_ACTQ), Int32(1))
                _stamp(mSt, bidx, 6)
        # ============================ DN helper: our K slice's FP32 partial -> workspace, flag
        # the DN accumulator's buffer and acc_full phase (DN slots: the last GU segment's buffer)
        aDN = seg % 2
        phDN = (seg // 2) & 1
        if cutlass.const_expr(NTSD > 0):
            aDN = (seg + 1) % 2
            phDN = ((seg + 1) // 2) & 1
        c0, c1 = thirds(NP)
        C0MAX = c0                  # (the largest third)
        if cutlass.const_expr(FIN3):
            if is_help:
                a = aDN
                taddr = acc_base + a * NT
                fc.wait_bar(acc_full + a, phDN)
                fc.tc_fence_after()
                if cutlass.const_expr(STAMPS):
                    if e == 0:
                        _stamp(mSt, bidx, 16)
                # half hh: the pieces of rank hh's third (absolute positions in ws2 slot t2), then its flag
                cfh = Int32(0)
                nh = Int32(c0)
                if hh == 1:
                    cfh = Int32(c0)
                    nh = Int32(c1 - c0)
                _store_pieces(taddr, cfh, nh, mWs2.iterator + t2 * (128 * fc.NTMAX), cfh, r, C0MAX)
                if cutlass.const_expr(STAMPS):
                    if e == 0:
                        _stamp(mSt, bidx, 17)
                if hh == 0:
                    hb0_bar.arrive_and_wait()
                else:
                    hb1_bar.arrive_and_wait()
                if (e % 128) == 0:
                    fc.st_release_gpu(_flag(mFlags, F_HLP2 + 2 * t2 + hh), ep1)
                if cutlass.const_expr(STAMPS):
                    if e == 0:
                        _stamp(mSt, bidx, 12)
                # our third: own + rank 0's (W ring) + rank 1's (B ring)
                _fin3(taddr, Int32(c1), Int32(NP - c1), sW, rx_full, sBr, hx_full, sW + C0MAX * 8192, mOut, t2, sc2,
                      r, hh, e, epi_bar, False, C0MAX, M)
                if e == 0:
                    _stamp(mSt, bidx, 15)
        if is_help & Boolean(not FIN3):
            a = aDN
            taddr = acc_base + a * NT
            fc.wait_bar(acc_full + a, phDN)
            fc.tc_fence_after()
            if cutlass.const_expr(STAMPS):
                if e == 0:
                    _stamp(mSt, bidx, 16)
            fc.publish_acc(taddr, mWs2.iterator + t2 * (128 * fc.NTMAX), r, pbase, P0, NP)
            if cutlass.const_expr(STAMPS):
                if e == 0:
                    _stamp(mSt, bidx, 17)
            fc.tc_fence_before()
            epi_bar.arrive_and_wait()
            if cutlass.const_expr(STAMPS):
                if e == 0:
                    _stamp(mSt, bidx, 19)
            if e == 0:
                fc.st_release_gpu(_flag(mFlags, F_HLP + t2), ep1)
                _stamp(mSt, bidx, 12)
        # ============================ DN_NSPLIT: our token half has every K chunk but the helper's: add its pieces
        if cutlass.const_expr(DN_NSPLIT):
            if is_pair & has_dn:
                PH = (NP + 1) // 2
                own0 = rank * PH
                own_n = cutlass.min(Int32(PH), NP - own0)
                sHx = sBr if HX_IN_B else sW + PH * 8192
                sOutStage = sW if HX_IN_B else sW + 2 * PH * 8192
                cute.arch.cluster_wait()
                a = aDN
                taddr = acc_base + a * NT
                fc.wait_bar(acc_full + a, phDN)
                fc.tc_fence_after()
                if e == 0:
                    _stamp(mSt, bidx, 12)
                if cutlass.const_expr(HELP):
                    fc.wait_bar(hx_full, Int32(0))
                if e == 0:
                    _stamp(mSt, bidx, 14)
                NJ = (PH + 1) // 2                      # pieces per epilogue half at most
                for jp0 in cutlass.range_constexpr(0, NJ, 4):
                    js = [2 * (jp0 + jq) + hh for jq in range(4)]
                    pcs = [cutlass.min(jj_, own_n - 1) for jj_ in js]     # our accumulator: local pieces
                    v4 = fc.tmem_ld16x4(taddr + 16 * pcs[0], taddr + 16 * pcs[1], taddr + 16 * pcs[2],
                                        taddr + 16 * pcs[3])
                    for jq in cutlass.range_constexpr(4):
                        if cutlass.const_expr(jp0 + jq < NJ):
                            if js[jq] < own_n:
                                j = js[jq]
                                for jj in cutlass.range_constexpr(4):
                                    hp = fc.ld_shared_v4f((sHx + (j * 8192 + (jj * 128 + r) * 16)).align(16))
                                    for x in cutlass.range_constexpr(4):
                                        y = v4[16 * jq + 4 * jj + x]
                                        if cutlass.const_expr(HELP):
                                            y = y + hp[x]
                                        fc.st_shared_bf16(sOutStage + j * 4096 + (4 * jj + x) * 256 + r * 2, y * sc2)
                epi_bar.arrive_and_wait()
                for jj in cutlass.range_constexpr(PH):
                    if jj < own_n:
                        tok = 16 * (own0 + jj) + e // 16
                        if tok < M:
                            w0, w1, w2, w3 = fc.ld_shared_v4((sOutStage + jj * 4096 + (e // 16) * 256 +
                                                               (e % 16) * 16).align(16))
                            fc.st_global_v4((mOut.iterator + (tok * HID + t2 * 128 + (e % 16) * 8)).align(16), w0, w1,
                                            w2, w3)
                if e == 0:
                    _stamp(mSt, bidx, 15)
        # ============================ FIN3: pair rank r: send the partner's third (DSMEM), store the helper's third
        # (global), finalize ours
        if cutlass.const_expr(FIN3):
            if is_pair & has_dn:
                cf_own = Int32(0)
                n_own = Int32(c0)
                cf_oth = Int32(c0)
                n_oth = Int32(c1 - c0)
                if rank == 1:
                    cf_own = Int32(c0)
                    n_own = Int32(c1 - c0)
                    cf_oth = Int32(0)
                    n_oth = Int32(c0)
                cute.arch.cluster_wait()
                if e == 0:
                    for g in cutlass.range_constexpr(NGRP):
                        ngr = cutlass.max(cutlass.min(n_own - 2 * g, Int32(2)), Int32(0))
                        cute.arch.mbarrier_arrive_and_expect_tx(rx_full + g, ngr * 8192)
                a = aDN
                taddr = acc_base + a * NT
                fc.wait_bar(acc_full + a, phDN)
                fc.tc_fence_after()
                if e == 0:
                    _stamp(mSt, bidx, 12)
                    fc.remote_arrive(peer_free, peer)
                    fc.wait_bar_cluster(peer_free, Int32(0))
                    _stamp(mSt, bidx, 13)
                epi_bar.arrive_and_wait()
                if hh == 0:
                    # the partner's third -> its W ring (relative pieces j), completing its group barriers
                    for jp0 in cutlass.range_constexpr(0, C0MAX, 4):
                        pcs = [cutlass.max(cutlass.min(Int32(jp0 + jq), n_oth - 1), Int32(0)) for jq in range(4)]
                        v4 = fc.tmem_ld16x4(taddr + 16 * (cf_oth + pcs[0]), taddr + 16 * (cf_oth + pcs[1]),
                                            taddr + 16 * (cf_oth + pcs[2]), taddr + 16 * (cf_oth + pcs[3]))
                        for jq in cutlass.range_constexpr(4):
                            if cutlass.const_expr(jp0 + jq < C0MAX):
                                if jp0 + jq < n_oth:
                                    for jj in cutlass.range_constexpr(4):
                                        fc.st_async_v4f((sW + ((jp0 + jq) * 8192 + (jj * 128 + r) * 16)).align(16), peer,
                                                        v4[16 * jq + 4 * jj], v4[16 * jq + 4 * jj + 1],
                                                        v4[16 * jq + 4 * jj + 2], v4[16 * jq + 4 * jj + 3],
                                                        rx_full + (jp0 + jq) // 2)
                else:
                    # the helper's third -> ws2 slot WS3 + 2 t2 + rank (relative pieces), then its flag
                    if cutlass.const_expr(NP - c1 > 0):
                        _store_pieces(taddr, Int32(c1), Int32(NP - c1),
                                      mWs2.iterator + (WS3 + 2 * t2 + rank) * (128 * fc.NTMAX), Int32(0), r, C0MAX)
                        hb1_bar.arrive_and_wait()
                        if e == EPI // 2:
                            fc.st_release_gpu(_flag(mFlags, F_PH + 2 * t2 + rank), ep1)
                if e == 0:
                    _stamp(mSt, bidx, 14)
                # our third: own + partner's (W ring, DSMEM) + the helper's (B ring)
                _fin3(taddr, cf_own, n_own, sW, rx_full, sBr, hx_full, sW + C0MAX * 8192, mOut, t2, sc2, r, hh, e,
                      epi_bar, True, C0MAX, M)
                if e == 0:
                    _stamp(mSt, bidx, 15)
        # ============================ DN: exchange halves with the partner through DSMEM, finalize our half
        if is_pair & has_dn & Boolean(not DN_NSPLIT) & Boolean(not FIN3):
            PH = (NP + 1) // 2                      # pieces of rank 0 (rank 1: NP - PH)
            own0 = rank * PH
            own_n = cutlass.min(Int32(PH), NP - own0)
            oth0 = peer * PH
            oth_n = cutlass.min(Int32(PH), NP - oth0)
            hsrc = mWs2.iterator + t2 * (128 * fc.NTMAX)
            sHx = sBr if HX_IN_B else sW + PH * 8192
            sOutStage = sW + PH * 8192 if HX_IN_B else sW + 2 * PH * 8192
            # (the cluster barrier: every epilogue thread waits -- a single-thread barrier.cluster.wait never returned;
            # long satisfied by now, it orders the partner's barrier inits before our DSMEM traffic)
            cute.arch.cluster_wait()
            if e == 0:
                # the partner's pieces of our half (PIECE_X bytes each) land in our weight ring
                if cutlass.const_expr(FIN_GROUPS):
                    for g in cutlass.range_constexpr(NGRP):
                        ngr = cutlass.max(cutlass.min(own_n - 2 * g, Int32(2)), Int32(0))
                        cute.arch.mbarrier_arrive_and_expect_tx(rx_full + g, ngr * PIECE_X)
                else:
                    cute.arch.mbarrier_arrive_and_expect_tx(rx_full, own_n * PIECE_X)
            a = aDN
            taddr = acc_base + a * NT
            _ikp("e_dn_acc_wait")
            _dbg_wait(acc_full + a, phDN, mSt, bidx, 4)
            _ikq()
            fc.tc_fence_after()
            if e == 0:
                _stamp(mSt, bidx, 12)
                # every MMA of ours is done: our ring may take the partner's pieces (warp 3 fetches the helper's)
                fc.remote_arrive(peer_free, peer)
                _dbg_wait(peer_free, Int32(0), mSt, bidx, 5, True)
                _stamp(mSt, bidx, 13)
            _ikp("e_peer_wait")
            epi_bar.arrive_and_wait()
            _ikq()
            _ikp("e_send")
            # send: the partner's pieces oth0 .. oth0 + oth_n - 1 of our partial, layout [piece][4][128][4] f32; the
            # two halves of the epilogue take alternate pieces
            NJ = (PH + 1) // 2                      # pieces per epilogue half at most
            for jp0 in cutlass.range_constexpr(0, NJ, 4):
                js = [2 * (jp0 + jq) + hh for jq in range(4)]
                pcs = [oth0 + cutlass.min(jj_, oth_n - 1) for jj_ in js]
                v4 = fc.tmem_ld16x4(taddr + 16 * pcs[0], taddr + 16 * pcs[1], taddr + 16 * pcs[2], taddr + 16 * pcs[3])
                for jq in cutlass.range_constexpr(4):
                    if cutlass.const_expr(jp0 + jq < NJ):
                        if js[jq] < oth_n:
                            if cutlass.const_expr(EXCH_BF16):
                                # piece layout [2][128 rows][8 bf16 tokens]
                                for jh in cutlass.range_constexpr(2):
                                    ws = [fc.f2bf16pack(v4[16 * jq + 8 * jh + 2 * x], v4[16 * jq + 8 * jh + 2 * x + 1])
                                          for x in range(4)]
                                    fc.st_async_v4u((sW + (js[jq] * 4096 + (jh * 128 + r) * 16)).align(16), peer,
                                                    ws[0], ws[1], ws[2], ws[3], rx_full)
                            else:
                                for jj in cutlass.range_constexpr(4):
                                    fc.st_async_v4f((sW + (js[jq] * 8192 + (jj * 128 + r) * 16)).align(16), peer,
                                                    v4[16 * jq + 4 * jj], v4[16 * jq + 4 * jj + 1],
                                                    v4[16 * jq + 4 * jj + 2], v4[16 * jq + 4 * jj + 3],
                                                    rx_full + ((jp0 + jq) if FIN_GROUPS else 0))
            _ikq()
            _ikp("e_finalize")
            # receive, add, scale, round, store our pieces own0 .. own0 + own_n - 1
            if cutlass.const_expr(not FIN_GROUPS):
                _dbg_wait(rx_full, Int32(0), mSt, bidx, 6, True)
            if cutlass.const_expr(STAMPS):
                if e == 0:
                    _stamp(mSt, bidx, 44)
            if cutlass.const_expr(FIN_SPLIT and HELP and not EXCH_BF16):
                # own + partner now (piece indices clamped: out-of-range pieces re-read the last one, not stored)
                accs = []
                for jp0 in cutlass.range_constexpr(0, NJ, 4):
                    pcz = [cutlass.max(cutlass.min(2 * (jp0 + jq) + hh, own_n - 1), Int32(0)) for jq in range(4)]
                    v4z = fc.tmem_ld16x4(taddr + 16 * (own0 + pcz[0]), taddr + 16 * (own0 + pcz[1]),
                                         taddr + 16 * (own0 + pcz[2]), taddr + 16 * (own0 + pcz[3]))
                    for jq in cutlass.range_constexpr(4):
                        if cutlass.const_expr(jp0 + jq < NJ):
                            for jj in cutlass.range_constexpr(4):
                                wz = fc.ld_shared_v4f((sW + (pcz[jq] * 8192 + (jj * 128 + r) * 16)).align(16))
                                for x in cutlass.range_constexpr(4):
                                    accs.append(v4z[16 * jq + 4 * jj + x] + wz[x])
                # ... + helper once its pieces have landed
                fc.wait_bar(hx_full, Int32(0))
                if e == 0:
                    _stamp(mSt, bidx, 14)
                na = 0
                for jp0 in cutlass.range_constexpr(0, NJ, 4):
                    jsz = [2 * (jp0 + jq) + hh for jq in range(4)]
                    pcz = [cutlass.max(cutlass.min(jj_, own_n - 1), Int32(0)) for jj_ in jsz]
                    for jq in cutlass.range_constexpr(4):
                        if cutlass.const_expr(jp0 + jq < NJ):
                            for jj in cutlass.range_constexpr(4):
                                hz = fc.ld_shared_v4f((sHx + (pcz[jq] * 8192 + (jj * 128 + r) * 16)).align(16))
                                ys = [accs[na + x] + hz[x] for x in range(4)]
                                na += 4
                                if jsz[jq] < own_n:
                                    for x in cutlass.range_constexpr(4):
                                        fc.st_shared_bf16(sOutStage + jsz[jq] * 4096 + (4 * jj + x) * 256 + r * 2,
                                                          ys[x] * sc2)
            if cutlass.const_expr(HELP and not (FIN_SPLIT and not EXCH_BF16) and not FIN_GROUPS):
                fc.wait_bar(hx_full, Int32(0))
            if cutlass.const_expr(not (FIN_SPLIT and HELP and not EXCH_BF16)):
                if e == 0:
                    _stamp(mSt, bidx, 14)
            # own + partner (+ helper), scaled, BF16 -> staged [16 tok][128 col] per piece in the W ring behind the
            # partner's pieces, then 16-byte stores of whole token rows
            for jp0 in cutlass.range_constexpr(0, NJ if not (FIN_SPLIT and HELP and not EXCH_BF16) else 0, 4):
                js = [2 * (jp0 + jq) + hh for jq in range(4)]
                pcs = [own0 + cutlass.min(jj_, own_n - 1) for jj_ in js]
                v4 = fc.tmem_ld16x4(taddr + 16 * pcs[0], taddr + 16 * pcs[1], taddr + 16 * pcs[2], taddr + 16 * pcs[3])
                for jq in cutlass.range_constexpr(4):
                    if cutlass.const_expr(jp0 + jq < NJ):
                        if js[jq] < own_n:
                            j = js[jq]
                            if cutlass.const_expr(FIN_GROUPS):
                                # group jp0 + jq = our pieces 2 (jp0 + jq), +1 (both halves of the epilogue wait)
                                fc.wait_bar_cluster(rx_full + (jp0 + jq), Int32(0))
                                if cutlass.const_expr(HELP):
                                    fc.wait_bar(hx_full + (jp0 + jq), Int32(0))
                            for jj in cutlass.range_constexpr(4):
                                if cutlass.const_expr(EXCH_BF16):
                                    wv = fc.ld_shared_v4((sW + (j * 4096 + ((jj // 2) * 128 + r) * 16)).align(16))
                                    w = [fc.bf16lo(wv[2 * (jj % 2)]), fc.bf16hi(wv[2 * (jj % 2)]),
                                         fc.bf16lo(wv[2 * (jj % 2) + 1]), fc.bf16hi(wv[2 * (jj % 2) + 1])]
                                else:
                                    w = fc.ld_shared_v4f((sW + (j * 8192 + (jj * 128 + r) * 16)).align(16))
                                hp = w
                                if cutlass.const_expr(HELP):
                                    hp = fc.ld_shared_v4f((sHx + (j * 8192 + (jj * 128 + r) * 16)).align(16))
                                for x in cutlass.range_constexpr(4):
                                    y = v4[16 * jq + 4 * jj + x] + w[x]
                                    if cutlass.const_expr(HELP):
                                        y = y + hp[x]
                                    if cutlass.const_expr(FIN_DIRECT and NT >= 192):
                                        output_token = 16 * (own0 + j) + 4 * jj + x
                                        if output_token < M:
                                            fc.st_global_bf16(mOut.iterator + output_token * HID + t2 * 128 + r, y * sc2)
                                    else:
                                        fc.st_shared_bf16(sOutStage + j * 4096 + (4 * jj + x) * 256 + r * 2, y * sc2)
            if cutlass.const_expr(not (FIN_DIRECT and NT >= 192)):
                epi_bar.arrive_and_wait()
            _ikq()
            _ikp("e_out_store")
            # [own_n x 16 tok][128 col] bf16 -> hidden: thread e = (tok row e // 16 of 16, 16-byte column group e % 16)
            for jj in cutlass.range_constexpr(0 if FIN_DIRECT and NT >= 192 else PH):
                if jj < own_n:
                    tok = 16 * (own0 + jj) + e // 16
                    if tok < M:
                        w0, w1, w2, w3 = fc.ld_shared_v4((sOutStage + jj * 4096 + (e // 16) * 256 + (e % 16) * 16).align(16))
                        fc.st_global_v4((mOut.iterator + (tok * HID + t2 * 128 + (e % 16) * 8)).align(16), w0, w1, w2,
                                        w3)
            _ikq()
            if e == 0:
                _stamp(mSt, bidx, 15)
        tmem_free_bar.arrive()
        # ============================ end of the call: advance the epoch (EP_CTA: our own word -- the next call reads
        # it after griddepcontrol.wait, i.e. after this grid has completed; else the last CTA advances the grid's)
        if cutlass.const_expr(EP_CTA):
            if e == 0:
                fc.st_global_b32(_flag(mFlags, F_EP + bidx), ep1)
                _stamp(mSt, bidx, 10)
        else:
            epi_bar.arrive_and_wait()
            if e == 0:
                old = fc.atom_add_acq_rel_gpu(_flag(mFlags, F_DONE), Int32(1))
                if old == G * ep1 - 1:
                    fc.st_release_gpu(_flag(mFlags, F_EPOCH), ep1)
                _stamp(mSt, bidx, 10)
        if cutlass.const_expr(STAMPS):
            if e == 0:
                mSt[bidx * NSTAMP + 37] = Int64(cute.arch.clock64())
                mSt[bidx * NSTAMP + 39] = cute.arch.globaltimer()
                mSt[160 * NSTAMP + (ep1 & 1) * 320 + 2 * bidx + 1] = cute.arch.globaltimer()


@cute.jit
def ffn_host(mW1: cute.Tensor, mW2: cute.Tensor, mXqT: cute.Tensor, mAqT: cute.Tensor, mPre: cute.Tensor,
             mXq: cute.Tensor, mAq: cute.Tensor, mWs1: cute.Tensor, mWs2: cute.Tensor, mFlags: cute.Tensor,
             mOut: cute.Tensor,
             mSt: cute.Tensor, mS1i: cute.Tensor, mS1w: cute.Tensor, mS2i: cute.Tensor, mS2w: cute.Tensor,
             M: cutlass.Constexpr, G: cutlass.Constexpr, stream: cuda.CUstream):
    NT = fc.nt_of(M)
    SW, SB = plan(NT)
    # W1 rows as (i 16, gate/up 2, block 768): tile t's 128-row box = [16 gate, 16 up] x 4
    w1v = cute.make_tensor(mW1.iterator, cute.make_layout(((16, 2, INTER // 16), HID),
                                                          stride=((HID, INTER * HID, 16 * HID), 1)))
    tiled_mma = sm100_utils.make_trivial_tiled_mma(Float8E4M3FN, Float8E4M3FN, tcgen05.OperandMajorMode.K,
                                                   tcgen05.OperandMajorMode.K, Float32, tcgen05.CtaGroup.ONE,
                                                   (128, NT))
    a_layout = sm100_utils.make_smem_layout_a(tiled_mma, (128, NT, TK), Float8E4M3FN, SW)
    b_layout = sm100_utils.make_smem_layout_b(tiled_mma, (128, NT, TK), Float8E4M3FN, SB)
    op = cpasync.CopyBulkTensorTileG2SOp()
    a1 = cute.slice_(a_layout, (None, None, None, 0))
    b1 = cute.slice_(b_layout, (None, None, None, 0))
    tma_w1, tma_w1t = cute.nvgpu.make_tiled_tma_atom_A(op, w1v, a1, (128, NT, TK), tiled_mma, (1, 1, 1, 1))
    tma_w2, tma_w2t = cute.nvgpu.make_tiled_tma_atom_A(op, mW2, a1, (128, NT, TK), tiled_mma, (1, 1, 1, 1))
    tma_xq, tma_xqt = cute.nvgpu.make_tiled_tma_atom_B(op, mXqT, b1, (128, NT, TK), tiled_mma, (1, 1, 1, 1))
    tma_aq, tma_aqt = cute.nvgpu.make_tiled_tma_atom_B(op, mAqT, b1, (128, NT, TK), tiled_mma, (1, 1, 1, 1))
    # DN_NSPLIT: act_q loads of a token half (N0 = 16 ceil(NP / 2) rows)
    N0 = 16 * ((NT // 16 + 1) // 2)
    tiled_mma2 = sm100_utils.make_trivial_tiled_mma(Float8E4M3FN, Float8E4M3FN, tcgen05.OperandMajorMode.K,
                                                    tcgen05.OperandMajorMode.K, Float32, tcgen05.CtaGroup.ONE,
                                                    (128, N0))
    b_layout2 = sm100_utils.make_smem_layout_b(tiled_mma2, (128, N0, TK), Float8E4M3FN, SB)
    b2 = cute.slice_(b_layout2, (None, None, None, 0))
    tma_aq2, tma_aq2t = cute.nvgpu.make_tiled_tma_atom_B(op, mAqT, b2, (128, N0, TK), tiled_mma2, (1, 1, 1, 1))
    ffn_kernel(mS1i, mS1w, mS2i, mS2w, mPre, mXq, mAq, mWs1, mWs2, mFlags, mOut, mSt, tiled_mma, tma_w1, tma_w1t,
               tma_w2, tma_w2t, a_layout, tma_xq, tma_xqt, tma_aq, tma_aqt, b_layout, tiled_mma2, tma_aq2, tma_aq2t,
               b_layout2, M, NT, G, SW, SB).launch(
        grid=(G, 1, 1), block=(THREADS, 1, 1), cluster=(1 if DBG_NOCLUSTER else 2, 1, 1), stream=stream, use_pdl=PDL)


class _Flags:
    def __init__(self, device):
        self.flags = torch.zeros((NFLAGS * FLAG_STRIDE,), dtype=torch.int32, device=device)


_FLAGS = {}
_COMPILED = {}


def launch(st, pre, gate_up_weight, gate_up_weight_scale, gate_up_input_scale, down_weight, down_weight_scale,
           down_input_scale, hidden, G):
    M = pre.shape[0]
    # GU tiles split between two CTAs at most; every X_q item has its CTA; pairs 0..47 do the down tiles
    assert G % 2 == 0 and max(NQ_ITEMS, DN_CTAS + (T2 if HELP else 0)) <= G <= fc.GMAX and U1 // G >= KC1
    key_f = (pre.device.type, pre.device.index)
    if key_f not in _FLAGS:
        _FLAGS[key_f] = _Flags(pre.device)
    flags = _FLAGS[key_f].flags
    stream = cuda.CUstream(torch.cuda.current_stream(pre.device).cuda_stream)
    xq8 = st.xq.view(torch.float8_e4m3fn)[:M]
    aq8 = st.aq.view(torch.float8_e4m3fn)[:M]
    args = (fc.t(gate_up_weight), fc.t(down_weight), fc.t(xq8), fc.t(aq8), fc.t(pre.view(-1), align=32),
            fc.t(st.xq.view(-1), align=32), fc.t(st.aq.view(-1), align=32), fc.t(st.ws1.view(-1)),
            fc.t(st.ws2.view(-1)), fc.t(flags),
            fc.t(hidden.view(-1)), fc.t(st.stamps.view(-1)), fc.t(gate_up_input_scale), fc.t(gate_up_weight_scale),
            fc.t(down_input_scale), fc.t(down_weight_scale))
    key = (pre.device.index, M, G)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(ffn_host, *args, M, G, stream)
        _COMPILED[key] = fn
    fn(*args, stream)
