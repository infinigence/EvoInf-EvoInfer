"""The whole dense FFN of one call in ONE persistent kernel (one CTA per SM): the gate|up phase GU (X quant, gate|up
GEMM, SwiGLU, requant -> act_q) and the down phase DN (down GEMM -> hidden) share the weight ring, the B ring and the
two TMEM accumulators, so the W producer streams the down weights right behind the gate|up weights (no kernel
boundary: the HBM stream never drains while GU's last tiles finish their epilogues).

GU (bit for bit the baseline's chain; see ffn4_gu.py for the exactness argument): stream-K over 192 tiles x 48 k-chunks
with k mirrored inside a tile; tile t = 64 gate + 64 up rows ([16 gate, 16 up] x 4 via one 4D TMA view); a tile split
between CTAs c, c + 1 is started (from zero) by c + 1 as its FIRST segment and finished by c as its LAST, which loads
c + 1's FP32 accumulator into TMEM (tcgen05.st) and continues in order.

DN: stream-K over 48 tiles (128 output columns) x 96 k-chunks; every segment's FP32 partial goes to its workspace slot
and counts in its tile's counter; once a tile's n contributors are in, each of them reduces every n-th 16-token piece
(slots summed in CTA order), scales, rounds to BF16 and writes hidden.  Its B loads (act_q) wait for the grid-wide
act_q counter (every CTA counts once its GU tiles are stored).

Flags are monotonic counters: the call's epoch e (a device word, advanced by the last CTA to finish) sets every
target (X_q chunk counts 3 (e + 1), split-tile flags e + 1, act_q G (e + 1), DN tile n (e + 1)), so no reset is ever
needed (CUDA graphs and eager calls alike).  Weight TMAs are issued from kernel entry, before griddepcontrol.wait.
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
U2 = T2 * KC2               # 4608 down units
NQ_ITEMS = KC1 * 3          # X_q quantization items: 48 chunks x 3 row ranges
W_WARP = 0
B_WARP = 1
MMA_WARP = 2
EPI_WARP0 = 4
EPI_WARPS = 8               # two warps per TMEM lane quadrant, each taking half of the 16-token pieces
EPI = EPI_WARPS * 32
THREADS = (EPI_WARP0 + EPI_WARPS) * 32
SWMAX = 16
SBMAX = 8
MAXSEG = 5                  # DN contributors of a tile at most
PDL = os.environ.get("FFN_PDL", "1") == "1"
# copies of X_q / act_q: every CTA reads ~62 B chunks of the same small matrix (0.5 .. 3 MB) -> L2 hot spots; CTA b
# reads copy b % NC (each copy NT rows x K, stacked)
# at most W_INFLIGHT weight loads in flight per CTA (0 = the ring depth): chunk i is issued once chunk i - W_INFLIGHT
# has landed (HBM-latency weight loads otherwise crowd the B loads out of the SM's outstanding requests)
W_INFLIGHT = int(os.environ.get("FFN_W_INFLIGHT", "4"))
# the end part's preload: 0 after the own start part's publish, 1 two-segment CTAs split the epilogue halves (preload /
# publish), 2 at the top of segment nseg1 - 2 (two-segment CTAs: first thing)
# 3: two-segment CTAs (start part, end part) handle whichever of (own start part done, partner's start part
# published) happens first -- the partner's start part is 14 units shorter, so the preload usually goes first and
# the MMA warp never waits for it, while a slow partner cannot hold up our own publish (no wait chains)
PRE_MODE = int(os.environ.get("FFN_PRE_MODE", "0"))
# per-thread fence.acq_rel.gpu before the CTA barrier that precedes a flag release (0: only the releasing thread's
# release fence -- CUTLASS's semaphore pattern: the bar.sync orders the CTA's writes before it, cumulativity does
# the rest)
THREAD_FENCE = os.environ.get("FFN_THREAD_FENCE", "0") == "1"
# L2 prefetch distance (weight chunks ahead of the ring loads, 0 = off): the call's own upcoming weight chunks are
# pulled into L2 while the SMEM ring is full (X_q wait at the start, GU tail + act_q sync), so HBM keeps streaming
PF = int(os.environ.get("FFN_PF", "0"))
NCX = int(os.environ.get("FFN_NCX", "1"))
NCA = int(os.environ.get("FFN_NCA", "1"))
STAMPS = os.environ.get("FFN_STAMPS", "0") == "1"
NSTAMP = 48

# flag words (x FLAG_STRIDE int32)
F_EPOCH = 0
F_XQ = 1                    # [KC1]
F_P1 = F_XQ + KC1           # [T1]
F_ACTQ = F_P1 + T1          # 1
F_DCNT = F_ACTQ + 1         # [T2]
F_DONE = F_DCNT + T2        # 1
NFLAGS = F_DONE + 1


def plan(nt):
    """(SW weight stages, SB B stages) for NT tokens."""
    sb = int(os.environ.get("FFN_SB", "0")) or 3
    rest = fc.SMEM_LIMIT - 4096 - sb * nt * TK - nt * 64 - 2 * 64 * 8
    sw = min(SWMAX, rest // W_STAGE)
    # DN phase B stages up to (NT / 16 + MAXSEG - 1) slot pieces of 8 KB in the W + B rings
    assert (nt // 16 + MAXSEG - 1) * 8192 <= sw * W_STAGE + sb * nt * TK, (nt, sw)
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
def _seg2(v0: Int32, v1: Int32, t: Int32):
    """DN: [ka, kb) of tile t in the unit range [v0, v1)."""
    return cutlass.max(v0 - t * KC2, Int32(0)), cutlass.min(v1 - t * KC2, Int32(KC2))


@cute.jit
def _chunk(i: Int32, u0: Int32, u1: Int32, v0: Int32, v1: Int32, t1_first: Int32, t2_first: Int32):
    """(down?, tile, k) of the CTA's i-th weight chunk: its GU segments (<= 3, k ascending per segment), then its DN
    segments (<= 2)."""
    n1 = u1 - u0
    dn = i >= n1
    t = Int32(0)
    k = Int32(0)
    if i < n1:
        rem = i
        tt = t1_first
        klo, khi = _seg1(u0, u1, tt)
        if rem >= khi - klo:
            rem = rem - (khi - klo)
            tt = tt + 1
            klo, khi = _seg1(u0, u1, tt)
            if rem >= khi - klo:
                rem = rem - (khi - klo)
                tt = tt + 1
                klo, khi = _seg1(u0, u1, tt)
        t = tt
        k = klo + rem
    else:
        rem = i - n1
        tt = t2_first
        ka, kb = _seg2(v0, v1, tt)
        if rem >= kb - ka:
            rem = rem - (kb - ka)
            tt = tt + 1
            ka, kb = _seg2(v0, v1, tt)
        t = tt
        k = ka + rem
    return dn, t, k


@cute.jit
def _cta2(x: Int32, G: cutlass.Constexpr) -> Int32:
    """The CTA whose DN unit range holds unit x."""
    return ((x + 1) * G - 1) // U2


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
    """SwiGLU + requant of pieces p = pfirst .. pfirst + NPC - 1 (< NP) -> sAct [NT][64] e4m3."""
    for j in cutlass.range_constexpr(NPC):
        p = pfirst + j
        if p < NP:
            v = fc.tmem_ld16(taddr + 16 * p)
            vals = [v[x] for x in range(16)]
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
                M: cutlass.Constexpr, NT: cutlass.Constexpr):
    """[M x 64] act_q block (sAct) -> act_q[:, 64 t : 64 t + 64] of every copy."""
    for vv in cutlass.range(tid, M * 4, NTHR, unroll=1):
        row = vv // 4
        part = vv % 4
        w0, w1, w2, w3 = fc.ld_shared_v4((sAct + row * 64 + part * 16).align(16))
        for cc in cutlass.range_constexpr(NCA):
            fc.st_global_v4((mAq.iterator + (cc * NT * INTER + row * INTER + t * 64 + part * 16)).align(16),
                            w0, w1, w2, w3)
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
    red_full: cute.struct.MemRange[Int64, 2]
    choice: cute.struct.MemRange[Int32, 4]
    tmem_holding: cute.struct.MemRange[Int32, 1]
    t_wiss: cute.struct.MemRange[Int64, 64]     # STAMPS: issue times of the last 64 W / B loads (latency observer)
    t_biss: cute.struct.MemRange[Int64, 64]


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
    M: cutlass.Constexpr,
    NT: cutlass.Constexpr,
    G: cutlass.Constexpr,
    SW: cutlass.Constexpr,
    SB: cutlass.Constexpr,
):
    BSTAGE = NT * TK
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()

    smem = utils.SmemAllocator()
    storage = smem.allocate(Storage)
    # the W ring and the B ring back to back (DN phase B reuses both once every MMA is done)
    sW = smem.allocate_array(Int8, SW * W_STAGE + SB * BSTAGE, byte_alignment=1024)
    sBr = sW + SW * W_STAGE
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
    red_full = storage.red_full.data_ptr()
    s_choice = storage.choice.data_ptr()
    t_wiss = storage.t_wiss.data_ptr()
    t_biss = storage.t_biss.data_ptr()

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

    # GU unit range (mirrored k) and DN unit range of this CTA
    u0 = (bidx * U1) // G
    u1 = ((bidx + 1) * U1) // G
    t1_first = u0 // KC1
    t1_last = (u1 - 1) // KC1
    nseg1 = t1_last - t1_first + 1
    klo_last, khi_last = _seg1(u0, u1, t1_last)
    end_part = klo_last > 0             # the last GU segment continues a partner's start part
    v0 = (bidx * U2) // G
    v1 = ((bidx + 1) * U2) // G
    t2_first = v0 // KC2
    t2_last = (v1 - 1) // KC2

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
            cute.arch.mbarrier_init(pre_full, EPI)
            cute.arch.mbarrier_init(red_full, 1)
            cute.arch.mbarrier_init(red_full + 1, 1)
        cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=EPI + 32)
    epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=EPI)
    tmem_free_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=EPI + 32)
    half0_bar = pipeline.NamedBarrier(barrier_id=4, num_threads=EPI // 2)
    half1_bar = pipeline.NamedBarrier(barrier_id=5, num_threads=EPI // 2)
    tmem = utils.TmemAllocator(storage.tmem_holding.data_ptr(), barrier_for_retrieve=tmem_bar,
                               allocator_warp_id=MMA_WARP)

    # ================================================================== W producer: W1 chunks, then W2 chunks
    if warp_idx == W_WARP:
        if lane == 0:
            _stamp(mSt, bidx, 0)
        pol = fc.l2_evict_first()
        polp = fc.l2_evict_normal()
        if cutlass.const_expr(PF > 0):
            # the chunks between the ring's first fill and the loop's prefetch cursor
            for j in cutlass.range(SW, cutlass.min(Int32(PF), (u1 - u0) + (v1 - v0)), unroll=1):
                dnj, tj, kj = _chunk(j, u0, u1, v0, v1, t1_first, t2_first)
                if dnj:
                    fc.tma_prefetch(tma_w2, tW2g[(None, tj, kj)], polp)
                else:
                    fc.tma_prefetch(tma_w1, tW1g[(None, tj, kj)], polp)
        i = Int32(0)
        xsum = Int64(0)
        for t in cutlass.range(t1_first, t1_last + 1, unroll=1):
            klo, khi = _seg1(u0, u1, t)
            for k in cutlass.range(klo, khi, unroll=1):
                s = i % SW
                if i >= SW:
                    tx0 = cute.arch.globaltimer()
                    fc.wait_bar(w_empty + s, ((i // SW) - 1) & 1)
                    if cutlass.const_expr(STAMPS):
                        xsum = xsum + (cute.arch.globaltimer() - tx0)
                if cutlass.const_expr(0 < W_INFLIGHT < SW):
                    if i >= W_INFLIGHT:
                        j = i - W_INFLIGHT
                        fc.wait_bar(w_full + j % SW, (j // SW) & 1)
                if cutlass.const_expr(STAMPS):
                    if lane == 0:
                        fc.st_shared_b64(t_wiss + (i % 64), cute.arch.globaltimer())
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(w_full + s, W_STAGE)
                cute.copy(tma_w1, tW1g[(None, t, k)], tW1s[(None, s)], tma_bar_ptr=w_full + s, cache_policy=pol)
                if cutlass.const_expr(PF > 0):
                    jp = i + PF
                    if jp < (u1 - u0) + (v1 - v0):
                        dnj, tj, kj = _chunk(jp, u0, u1, v0, v1, t1_first, t2_first)
                        if dnj:
                            fc.tma_prefetch(tma_w2, tW2g[(None, tj, kj)], polp)
                        else:
                            fc.tma_prefetch(tma_w1, tW1g[(None, tj, kj)], polp)
                i += 1
        if cutlass.const_expr(STAMPS):
            if lane == 0:
                mSt[bidx * NSTAMP + 22] = xsum
        for t in cutlass.range(t2_first, t2_last + 1, unroll=1):
            ka, kb = _seg2(v0, v1, t)
            for k in cutlass.range(ka, kb, unroll=1):
                s = i % SW
                if i >= SW:
                    fc.wait_bar(w_empty + s, ((i // SW) - 1) & 1)
                if cutlass.const_expr(0 < W_INFLIGHT < SW):
                    if i >= W_INFLIGHT:
                        j = i - W_INFLIGHT
                        fc.wait_bar(w_full + j % SW, (j // SW) & 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(w_full + s, W_STAGE)
                cute.copy(tma_w2, tW2g[(None, t, k)], tW2s[(None, s)], tma_bar_ptr=w_full + s, cache_policy=pol)
                if cutlass.const_expr(PF > 0):
                    jp = i + PF
                    if jp < (u1 - u0) + (v1 - v0):
                        dnj, tj, kj = _chunk(jp, u0, u1, v0, v1, t1_first, t2_first)
                        fc.tma_prefetch(tma_w2, tW2g[(None, tj, kj)], polp)
                i += 1
        if lane == 0:
            _stamp(mSt, bidx, 1)

    # ================================================================== B producer: X_q chunks, then act_q chunks
    if warp_idx == B_WARP:
        cpasync.prefetch_descriptor(tma_xq)
        cpasync.prefetch_descriptor(tma_aq)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        ep1 = fc.ld_acquire_gpu(_flag(mFlags, F_EPOCH)) + 1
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
        i = Int32(0)
        ysum = Int64(0)
        for t in cutlass.range(t1_first, t1_last + 1, unroll=1):
            klo, khi = _seg1(u0, u1, t)
            for k in cutlass.range(klo, khi, unroll=1):
                s = i % SB
                if i >= SB:
                    ty0 = cute.arch.globaltimer()
                    fc.wait_bar(b_empty + s, ((i // SB) - 1) & 1)
                    if cutlass.const_expr(STAMPS):
                        ysum = ysum + (cute.arch.globaltimer() - ty0)
                if cutlass.const_expr(STAMPS):
                    if lane == 0:
                        fc.st_shared_b64(t_biss + (i % 64), cute.arch.globaltimer())
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(b_full + s, BSTAGE)
                cute.copy(tma_xq, tXg[(None, bidx % NCX, k)], tXs[(None, s)], tma_bar_ptr=b_full + s)
                i += 1
        if cutlass.const_expr(STAMPS):
            if lane == 0:
                mSt[bidx * NSTAMP + 23] = ysum
        # act_q is complete once every CTA has stored its GU tiles
        if lane == 0:
            _spin_ge(_flag(mFlags, F_ACTQ), G * ep1)
            _stamp(mSt, bidx, 8)
        cute.arch.sync_warp()
        fc.fence_proxy_async_global()
        for t in cutlass.range(t2_first, t2_last + 1, unroll=1):
            ka, kb = _seg2(v0, v1, t)
            for k in cutlass.range(ka, kb, unroll=1):
                s = i % SB
                if i >= SB:
                    fc.wait_bar(b_empty + s, ((i // SB) - 1) & 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(b_full + s, BSTAGE)
                cute.copy(tma_aq, tAg[(None, bidx % NCA, k)], tAs[(None, s)], tma_bar_ptr=b_full + s)
                i += 1

    # ================================================================== STAMPS: load-latency observer (warp 3)
    if cutlass.const_expr(STAMPS):
        if warp_idx == 3:
            n1 = u1 - u0
            wl = Int64(0)
            bl = Int64(0)
            for i in cutlass.range(n1, unroll=1):
                fc.wait_bar(w_full + i % SW, (i // SW) & 1)
                tw = cute.arch.globaltimer()
                fc.wait_bar(b_full + i % SB, (i // SB) & 1)
                tb = cute.arch.globaltimer()
                if i >= 8:
                    wl = wl + (tw - fc.ld_shared_b64(t_wiss + (i % 64)))
                    bl = bl + (tb - fc.ld_shared_b64(t_biss + (i % 64)))
            if lane == 0:
                mSt[bidx * NSTAMP + 32] = wl // Int64(n1 - 8)
                mSt[bidx * NSTAMP + 33] = bl // Int64(n1 - 8)

    # ================================================================== MMA warp
    if warp_idx == MMA_WARP:
        tmem.allocate(512)
        tmem_bar.arrive()
        acc_base = tmem.retrieve_ptr(Float32)
        t0 = Int32(acc_base.toint())
        a_lo0 = fc.umma_desc_lo(Int32(sW.toint()))
        b_lo0 = fc.umma_desc_lo(Int32(sBr.toint()))
        i = Int32(0)
        seg = Int32(0)
        wsum = Int64(0)
        bsum = Int64(0)
        isum = Int64(0)
        esum = Int64(0)
        for t in cutlass.range(t1_first, t1_last + 1, unroll=1):
            klo, khi = _seg1(u0, u1, t)
            a = seg % 2
            te0 = cute.arch.globaltimer()
            if klo > 0:
                # end part: the epilogue has loaded the partner's accumulator into buffer a
                fc.wait_bar(pre_full, Int32(0))
                fc.tc_fence_after()
            elif seg >= 2:
                fc.wait_bar(acc_empty + a, ((seg // 2) - 1) & 1)
                fc.tc_fence_after()
            if cutlass.const_expr(STAMPS):
                if seg > 0:
                    esum = esum + (cute.arch.globaltimer() - te0)
            acc_addr = t0 + a * NT
            for k in cutlass.range(klo, khi, unroll=1):
                s = i % SW
                sb = i % SB
                if cutlass.const_expr(STAMPS):
                    ta = cute.arch.globaltimer()
                    fc.wait_bar(w_full + s, (i // SW) & 1)
                    tb_ = cute.arch.globaltimer()
                    fc.wait_bar(b_full + sb, (i // SB) & 1)
                    tc_ = cute.arch.globaltimer()
                    if i > 0:
                        wsum = wsum + (tb_ - ta)
                        bsum = bsum + (tc_ - tb_)
                else:
                    fc.wait_bar(w_full + s, (i // SW) & 1)
                    fc.wait_bar(b_full + sb, (i // SB) & 1)
                fc.tc_fence_after()
                if cutlass.const_expr(STAMPS):
                    if i == 0:
                        if lane == 0:
                            _stamp(mSt, bidx, 4)
                a_lo = a_lo0 + s * (W_STAGE // 16)
                b_lo = b_lo0 + sb * (BSTAGE // 16)
                ti0 = cute.arch.globaltimer()
                with cute.arch.elect_one():
                    for kk in cutlass.range_constexpr(4):
                        accf = Int32(1)
                        if cutlass.const_expr(kk == 0):
                            accf = Int32(k != 0)     # a tile's chunk 0 starts its accumulator from zero
                        fc.umma_f8(acc_addr, a_lo + 2 * kk, b_lo + 2 * kk, Int32(fc.idesc(128, NT)), accf)
                    tcgen05.commit(w_empty + s)
                    tcgen05.commit(b_empty + sb)
                if cutlass.const_expr(STAMPS):
                    isum = isum + (cute.arch.globaltimer() - ti0)
                i += 1
            with cute.arch.elect_one():
                tcgen05.commit(acc_full + a)
            seg += 1
        if lane == 0:
            _stamp(mSt, bidx, 5)
            if cutlass.const_expr(STAMPS):
                mSt[bidx * NSTAMP + 16] = wsum
                mSt[bidx * NSTAMP + 17] = bsum
                mSt[bidx * NSTAMP + 20] = isum
                mSt[bidx * NSTAMP + 21] = esum
        wsum = Int64(0)
        bsum = Int64(0)
        for t in cutlass.range(t2_first, t2_last + 1, unroll=1):
            ka, kb = _seg2(v0, v1, t)
            a = seg % 2
            if seg >= 2:
                fc.wait_bar(acc_empty + a, ((seg // 2) - 1) & 1)
                fc.tc_fence_after()
            acc_addr = t0 + a * NT
            for k in cutlass.range(ka, kb, unroll=1):
                s = i % SW
                sb = i % SB
                if cutlass.const_expr(STAMPS):
                    ta = cute.arch.globaltimer()
                    fc.wait_bar(w_full + s, (i // SW) & 1)
                    tb_ = cute.arch.globaltimer()
                    fc.wait_bar(b_full + sb, (i // SB) & 1)
                    tc_ = cute.arch.globaltimer()
                    wsum = wsum + (tb_ - ta)
                    bsum = bsum + (tc_ - tb_)
                else:
                    fc.wait_bar(w_full + s, (i // SW) & 1)
                    fc.wait_bar(b_full + sb, (i // SB) & 1)
                fc.tc_fence_after()
                a_lo = a_lo0 + s * (W_STAGE // 16)
                b_lo = b_lo0 + sb * (BSTAGE // 16)
                with cute.arch.elect_one():
                    for kk in cutlass.range_constexpr(4):
                        accf = Int32(1)
                        if cutlass.const_expr(kk == 0):
                            accf = Int32(k != ka)
                        fc.umma_f8(acc_addr, a_lo + 2 * kk, b_lo + 2 * kk, Int32(fc.idesc(128, NT)), accf)
                    tcgen05.commit(w_empty + s)
                    tcgen05.commit(b_empty + sb)
                i += 1
            with cute.arch.elect_one():
                tcgen05.commit(acc_full + a)
            seg += 1
        if lane == 0:
            _stamp(mSt, bidx, 9)
            if cutlass.const_expr(STAMPS):
                mSt[bidx * NSTAMP + 18] = wsum
                mSt[bidx * NSTAMP + 19] = bsum
        # wait for the epilogue's last TMEM accesses before freeing
        tmem_free_bar.arrive_and_wait()
        tmem.free(acc_base)

    # ================================================================== epilogue warps 4..11 (+ X_q quantization)
    if warp_idx >= EPI_WARP0:
        e = tidx - EPI_WARP0 * 32           # 0..255
        q = warp_idx % 4                     # TMEM lane quadrant: accumulator rows 32 q .. 32 q + 31
        hh = (warp_idx - EPI_WARP0) // 4     # which half of the 16-token pieces
        r = 32 * q + lane                    # accumulator row = TMEM lane
        NP = NT // 16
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
        ep1 = fc.ld_acquire_gpu(_flag(mFlags, F_EPOCH)) + 1
        inv1 = fc.rcp_full(s1i)
        inv2 = fc.rcp_full(s2i)
        sc1 = s1i * s1w
        sc2 = s2i * s2w
        # -------- X_q: item bidx = (chunk bidx // 3, row third bidx % 3) of pre -> e4m3
        if bidx < NQ_ITEMS:
            R3 = (M + 2) // 3
            qc = bidx // 3
            r0 = (bidx % 3) * R3
            nrows = cutlass.min(R3, M - r0)
            NI = (R3 * 8 + EPI - 1) // EPI
            vals = []
            for it in cutlass.range_constexpr(NI):
                v = e + it * EPI
                vv = cutlass.min(v, nrows * 8 - 1)
                vals.append(fc.ld_cg_v8((mPre.iterator + ((r0 + vv // 8) * HID + qc * TK + (vv % 8) * 16)).align(32)))
            for it in cutlass.range_constexpr(NI):
                v = e + it * EPI
                if v < nrows * 8:
                    w0, w1, w2, w3 = fc.quant16(vals[it], inv1)
                    for cc in cutlass.range_constexpr(NCX):
                        fc.st_global_v4((mXq.iterator + (cc * NT * HID + (r0 + v // 8) * HID + qc * TK
                                                         + (v % 8) * 16)).align(16), w0, w1, w2, w3)
            fc.fence_proxy_async_global()
            epi_bar.arrive_and_wait()
            if e == 0:
                fc.red_release_gpu_add(_flag(mFlags, F_XQ + qc), Int32(1))

        tmem_bar.arrive_and_wait()
        acc_base = Int32(tmem.retrieve_ptr(Float32).toint()) + ((32 * q) << 16)
        is_up = lane >= 16
        cl = 16 * q + (lane % 16)            # intermediate column within the GU tile
        seg = Int32(0)
        # ============================ GU epilogues
        # two-segment CTAs with an end part: half 1 waits for the partner and preloads buffer 1 while half 0 drains
        # segment 0 alone -- the two never wait on each other, so the MMA warp finds the end part's accumulator ready
        klo_first, khi_first = _seg1(u0, u1, t1_first)
        split2 = end_part & (nseg1 == 2) & (khi_first < KC1)
        if cutlass.const_expr(PRE_MODE != 1):
            split2 = Boolean(False)
        # otherwise the preload (both halves) at the top of segment nseg1 - 2: buffer (nseg1 - 1) % 2 is drained there;
        # PRE_MODE 0: never before our own start part is published (no wait chains, but the MMA warp may stall)
        pre_at = cutlass.max(nseg1 - 2, Int32(0))
        if cutlass.const_expr(PRE_MODE == 0 or PRE_MODE == 3):
            pre_at = cutlass.max(nseg1 - 2, Int32(khi_first < KC1))
        dyn = end_part & (nseg1 == 2) & (khi_first < KC1)
        if cutlass.const_expr(PRE_MODE != 3):
            dyn = Boolean(False)
        psrc = mWs1.iterator + t1_last * (128 * fc.NTMAX)
        paddr = acc_base + ((nseg1 - 1) % 2) * NT
        for t in cutlass.range(t1_first, t1_last + 1, unroll=1):
            klo, khi = _seg1(u0, u1, t)
            a = seg % 2
            taddr = acc_base + a * NT
            wsp = mWs1.iterator + t * (128 * fc.NTMAX)
            if dyn & (seg == 0):
                # seg 0 = our start part (published), seg 1 = the end part (the partner's accumulator in buffer 1)
                done_pub = Int32(0)
                done_pre = Int32(0)
                while done_pub + done_pre < 2:
                    if e == 0:
                        choice = Int32(0)
                        if done_pre == 0:
                            if fc.ld_acquire_gpu(_flag(mFlags, F_P1 + t1_last)) >= ep1:
                                choice = Int32(2)
                        if choice == 0:
                            if done_pub == 0:
                                if cute.arch.mbarrier_test_wait(acc_full + a, Int32(0)):
                                    choice = Int32(1)
                        fc.st_shared_b32(s_choice, Uint32(choice))
                    epi_bar.arrive_and_wait()
                    ch = fc.ld_shared_b32(s_choice)
                    epi_bar.arrive_and_wait()
                    if ch == Uint32(2):
                        if e == 0:
                            _stamp(mSt, bidx, 7)
                        fc.preload_acc(paddr, psrc, r, pbase, P0, NP)
                        fc.tc_fence_before()
                        cute.arch.mbarrier_arrive(pre_full)
                        if e == 0:
                            _stamp(mSt, bidx, 35)
                        done_pre = Int32(1)
                    if ch == Uint32(1):
                        fc.wait_bar(acc_full + a, Int32(0))
                        fc.tc_fence_after()
                        if e == 0:
                            _stamp(mSt, bidx, 34)
                        fc.publish_acc(taddr, wsp, r, pbase, P0, NP)
                        fc.tc_fence_before()
                        cute.arch.mbarrier_arrive(acc_empty + a)
                        if cutlass.const_expr(THREAD_FENCE):
                            fc.fence_acq_rel_gpu()
                        epi_bar.arrive_and_wait()
                        if e == 0:
                            fc.st_release_gpu(_flag(mFlags, F_P1 + t), ep1)
                            _stamp(mSt, bidx, 11)
                        done_pub = Int32(1)
            elif split2 & (seg == 0):
                if hh == 1:
                    if e == 128:
                        _spin_ge(_flag(mFlags, F_P1 + t1_last), ep1)
                        _stamp(mSt, bidx, 7)
                    half1_bar.arrive_and_wait()
                    fc.preload_acc(paddr, psrc, r, Int32(0), NP, NP)
                    fc.tc_fence_before()
                    cute.arch.mbarrier_arrive(pre_full)
                    cute.arch.mbarrier_arrive(acc_empty + a)       # this half never reads buffer 0
                else:
                    cute.arch.mbarrier_arrive(pre_full)
                    fc.wait_bar(acc_full + a, (seg // 2) & 1)
                    fc.tc_fence_after()
                    if khi < KC1:
                        fc.publish_acc(taddr, wsp, r, Int32(0), NP, NP)
                        fc.tc_fence_before()
                        cute.arch.mbarrier_arrive(acc_empty + a)
                        if cutlass.const_expr(THREAD_FENCE):
                            fc.fence_acq_rel_gpu()
                        half0_bar.arrive_and_wait()
                        if e == 0:
                            fc.st_release_gpu(_flag(mFlags, F_P1 + t), ep1)
                            _stamp(mSt, bidx, 11)
                    else:
                        _swiglu(taddr, sAct, cl, is_up, sc1, inv2, Int32(0), NP, NP)
                        fc.tc_fence_before()
                        cute.arch.mbarrier_arrive(acc_empty + a)
                        half0_bar.arrive_and_wait()
                        _store_actq(sAct, mAq, t, e, 128, M, NT)
                        half0_bar.arrive_and_wait()
            else:
                if end_part & (not split2) & (not dyn):
                    if seg == pre_at:
                        # -------- preload (both halves): the partner's start-part accumulator of tile t1_last -> TMEM
                        if e == 0:
                            _spin_ge(_flag(mFlags, F_P1 + t1_last), ep1)
                            _stamp(mSt, bidx, 7)
                        epi_bar.arrive_and_wait()
                        fc.preload_acc(paddr, psrc, r, pbase, P0, NP)
                        fc.tc_fence_before()
                        cute.arch.mbarrier_arrive(pre_full)
                        if e == 0:
                            _stamp(mSt, bidx, 35)
                fc.wait_bar(acc_full + a, (seg // 2) & 1)
                fc.tc_fence_after()
                if e == 0:
                    if seg == 0:
                        _stamp(mSt, bidx, 34)
                if khi < KC1:
                    # -------- start part of tile t: FP32 accumulator -> workspace, then the tile's flag
                    fc.publish_acc(taddr, wsp, r, pbase, P0, NP)
                    fc.tc_fence_before()
                    cute.arch.mbarrier_arrive(acc_empty + a)
                    if cutlass.const_expr(THREAD_FENCE):
                        if cutlass.const_expr(THREAD_FENCE):
                            fc.fence_acq_rel_gpu()
                    epi_bar.arrive_and_wait()
                    if e == 0:
                        fc.st_release_gpu(_flag(mFlags, F_P1 + t), ep1)
                        _stamp(mSt, bidx, 11)
                else:
                    # -------- whole tile / end part: SwiGLU + requant -> act_q[:, 64 t : 64 t + 64]
                    _swiglu(taddr, sAct, cl, is_up, sc1, inv2, pbase, P0, NP)
                    fc.tc_fence_before()
                    cute.arch.mbarrier_arrive(acc_empty + a)
                    epi_bar.arrive_and_wait()
                    _store_actq(sAct, mAq, t, e, EPI, M, NT)
                    epi_bar.arrive_and_wait()
            seg += 1
        # every GU tile of this CTA is in act_q
        if cutlass.const_expr(THREAD_FENCE):
            fc.fence_acq_rel_gpu()
        epi_bar.arrive_and_wait()
        if e == 0:
            fc.red_release_gpu_add(_flag(mFlags, F_ACTQ), Int32(1))
            _stamp(mSt, bidx, 6)
        # ============================ DN phase A: every segment's FP32 partial -> its slot, then the tile's counter
        seg2 = Int32(0)
        for t in cutlass.range(t2_first, t2_last + 1, unroll=1):
            a = seg % 2
            fc.wait_bar(acc_full + a, (seg // 2) & 1)
            fc.tc_fence_after()
            if e == 0:
                _stamp(mSt, bidx, 24 + seg2)
            taddr = acc_base + a * NT
            wsp = mWs2.iterator + (2 * bidx + seg2) * (128 * fc.NTMAX)
            fc.publish_acc(taddr, wsp, r, pbase, P0, NP)
            if e == 0:
                _stamp(mSt, bidx, 28 + 2 * seg2)
            fc.tc_fence_before()
            cute.arch.mbarrier_arrive(acc_empty + a)
            if cutlass.const_expr(THREAD_FENCE):
                fc.fence_acq_rel_gpu()
            if e == 0:
                _stamp(mSt, bidx, 29 + 2 * seg2)
            epi_bar.arrive_and_wait()
            if e == 0:
                fc.red_release_gpu_add(_flag(mFlags, F_DCNT + t), Int32(1))
                _stamp(mSt, bidx, 12 + seg2)
            seg += 1
            seg2 += 1
        tmem_free_bar.arrive()
        # ============================ DN phase B: once a tile's n partials are in, contributor j of its n reduces the
        # token pieces p with p % n == j (slots summed in CTA order: deterministic), scales, rounds, stores hidden.
        # The pieces of all n slots are bulk-copied into the (idle by now: every MMA is done) W ring by one elected
        # thread -- all in flight at once -- and read from shared memory.  Ring layout per tile: [my pieces][n][8 KB].
        rb = Int32(0)
        for t in cutlass.range(t2_first, t2_last + 1, unroll=1):
            c_first = _cta2(t * KC2, G)
            c_last = _cta2(t * KC2 + KC2 - 1, G)
            n = c_last - c_first + 1
            jme = bidx - c_first
            npc = (NP - jme + n - 1) // n            # pieces of this contributor
            if e == 0:
                _spin_ge(_flag(mFlags, F_DCNT + t), n * ep1)
                _stamp(mSt, bidx, 14 + t - t2_first)
                fc.fence_proxy_async_global()
                _stamp(mSt, bidx, 40 + rb)
                cute.arch.mbarrier_arrive_and_expect_tx(red_full + rb, npc * n * 8192)
                for ip in cutlass.range(npc, unroll=1):
                    p = jme + ip * n
                    for jc in cutlass.range(n, unroll=1):
                        c = c_first + jc
                        slot = 2 * c + (t - ((c * U2) // G) // KC2)
                        fc.bulk_g2s(sW + (ip * n + jc) * 8192,
                                    (mWs2.iterator + slot * (128 * fc.NTMAX) + p * 2048).align(16), Int32(8192),
                                    red_full + rb)
                _stamp(mSt, bidx, 36 + rb)
            fc.wait_bar(red_full + rb, Int32(0))
            if e == 0:
                _stamp(mSt, bidx, 38 + rb)
            # the two halves take alternate pieces
            for ipp in cutlass.range_constexpr((NP + 3) // 4):
                ip = 2 * ipp + hh
                if ip < npc:
                    p = jme + ip * n
                    acc = [Float32(0.0)] * 16
                    for jc in cutlass.range_constexpr(MAXSEG):
                        live = jc < n
                        for j in cutlass.range_constexpr(4):
                            w = fc.ld_shared_v4f_pred((sW + (ip * n + jc) * 8192 + (j * 128 + r) * 16).align(16), live)
                            for x in cutlass.range_constexpr(4):
                                acc[4 * j + x] = acc[4 * j + x] + w[x]
                    for x in cutlass.range_constexpr(16):
                        tok = 16 * p + x
                        if tok < M:
                            fc.st_global_bf16(mOut.iterator + (tok * HID + t * 128 + r), acc[x] * sc2)
            if e == 0:
                _stamp(mSt, bidx, 26 + t - t2_first)
            # the ring region is reused by the next tile's copies only after every thread is done reading it
            epi_bar.arrive_and_wait()
            rb = rb + 1
        # ============================ end of the call: the last CTA advances the epoch
        epi_bar.arrive_and_wait()
        if e == 0:
            old = fc.atom_add_acq_rel_gpu(_flag(mFlags, F_DONE), Int32(1))
            if old == G * ep1 - 1:
                fc.st_release_gpu(_flag(mFlags, F_EPOCH), ep1)
            _stamp(mSt, bidx, 10)


@cute.jit
def ffn_host(mW1: cute.Tensor, mW2: cute.Tensor, mXqT: cute.Tensor, mAqT: cute.Tensor, mPre: cute.Tensor,
             mXq: cute.Tensor, mAq: cute.Tensor, mWs1: cute.Tensor, mWs2: cute.Tensor, mFlags: cute.Tensor,
             mOut: cute.Tensor, mSt: cute.Tensor, mS1i: cute.Tensor, mS1w: cute.Tensor, mS2i: cute.Tensor,
             mS2w: cute.Tensor, M: cutlass.Constexpr, G: cutlass.Constexpr, stream: cuda.CUstream):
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
    ffn_kernel(mS1i, mS1w, mS2i, mS2w, mPre, mXq, mAq, mWs1, mWs2, mFlags, mOut, mSt, tiled_mma, tma_w1, tma_w1t,
               tma_w2, tma_w2t, a_layout, tma_xq, tma_xqt, tma_aq, tma_aqt, b_layout, M, NT, G, SW, SB).launch(
        grid=(G, 1, 1), block=(THREADS, 1, 1), stream=stream, use_pdl=PDL)


class _Flags:
    def __init__(self, device):
        self.flags = torch.zeros((NFLAGS * FLAG_STRIDE,), dtype=torch.int32, device=device)


_FLAGS = {}
_COMPILED = {}


def launch(st, pre, gate_up_weight, gate_up_weight_scale, gate_up_input_scale, down_weight, down_weight_scale,
           down_input_scale, hidden, G):
    M = pre.shape[0]
    # GU tiles split between two CTAs at most; every X_q item has its CTA; DN tiles spread over 2 .. MAXSEG CTAs
    assert NQ_ITEMS <= G <= fc.GMAX and U1 // G >= KC1 and (KC2 * G + U2 - 1) // U2 + 1 <= MAXSEG \
        and (U2 + G - 1) // G < KC2
    key_f = (pre.device.type, pre.device.index)
    if key_f not in _FLAGS:
        _FLAGS[key_f] = _Flags(pre.device)
    flags = _FLAGS[key_f].flags
    stream = cuda.CUstream(torch.cuda.current_stream(pre.device).cuda_stream)
    NT = fc.nt_of(M)
    # NC stacked copies of NT rows each (rows >= M of a copy: stale finite e4m3, they only feed unused columns)
    xq8 = st.xq.view(-1)[:NCX * NT * HID].view(NCX * NT, HID).view(torch.float8_e4m3fn)
    aq8 = st.aq.view(-1)[:NCA * NT * INTER].view(NCA * NT, INTER).view(torch.float8_e4m3fn)
    args = (fc.t(gate_up_weight), fc.t(down_weight), fc.t(xq8), fc.t(aq8), fc.t(pre.view(-1), align=32),
            fc.t(st.xq.view(-1), align=32), fc.t(st.aq.view(-1), align=32), fc.t(st.ws1.view(-1)), fc.t(st.ws2.view(-1)), fc.t(flags),
            fc.t(hidden.view(-1)), fc.t(st.stamps[0]), fc.t(gate_up_input_scale), fc.t(gate_up_weight_scale),
            fc.t(down_input_scale), fc.t(down_weight_scale))
    key = (pre.device.index, M, G)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(ffn_host, *args, M, G, stream)
        _COMPILED[key] = fn
    fn(*args, stream)
