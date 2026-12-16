"""Kernel P, tensor-memory-A variant: the CTA's W1 tile (128 rows x 1536 K, 192 KB) is the MMA A operand IN TENSOR
MEMORY, so every one of the 12 activation chunks gets its own SMEM stage (no B-ring recycling at any M).

CTA b owns 128 rows of W1 over K range [1536 ks, +1536) for intermediate columns [128 c, +128), c = b // 8 (12 groups of
8 CTAs).  RX (default): rows = the 64 gate + 64 up rows of column half j = (b // 4) % 2, ks = b % 4, clusters of 4 (one
column half; FFN_P_CL4=0: clusters of 8); RX = 0: cluster rank r = gate rows r < 4 / up rows r >= 4, ks = r % 4:

* entry (before griddepcontrol.wait): TMA the 12 W1 chunks (16 KB each) into SMEM; as each lands the MMA warp copies
  it into TMEM columns [32 kc, +32) (4 x tcgen05.cp.128x256b) and commits wcp[kc] -- after which the chunk's SMEM is
  free.  TMEM: A = columns 0..383, accumulator [128 x NT] fp32 at column 384 (512 allocated).
* after griddepcontrol.wait: 8 staging warps load bf16 pre columns [1536 ks + 128 kc, +128), quantize to E4M3 and
  store the swizzled [NT x 128 B] B tile into W chunk kc's freed SMEM; MMA 128 x NT x 32 with A from TMEM.
* split-K reduce-scatter (DSMEM), SwiGLU, requant and the act_q publish exactly as ffn_p.py.

XQ mode (M >= FFN_XQ_MIN): instead of every CTA quantizing its whole [M x 1536] bf16 K slice (LSU-bound at large M),
CTA b quantizes only the [M x 64] slice 64 b of pre into the global X_q and counts it (red.release.gpu, 2 producers per
128-column chunk); the producer warp polls the 12 counters of its K slice and TMA-loads the X_q chunks (SW128, the MMA
B layout) into the freed W1 SMEM.  Kernel D zeroes the counters after its griddepcontrol.wait (P is complete) for the
next call.
"""

import os

import torch

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Boolean, Float8E4M3FN, Float32, Int8, Int32, Int64, Uint8, Uint32
from cutlass.cute.nvgpu import cpasync, tcgen05

from . import ffn_common as fc
from .ffn_common import (HID, INTER, TK, LOG2E, _umma_desc_lo, _wait, _idesc, _st_global_v4, _ld_shared_v4,
                        _bulk_s2s_cluster, _remote_arrive, _wait_cluster_acquire, _u2f, _bf16_round, _st_shared_b32,
                        _rcp_approx, _cvt_e4m3x4, _l2_evict_first, _tmem_cp_128x256b, _umma_f8_ta, _stage_all,
                        _ld_cg_v8, _quant16, _ld_acquire_gpu, _red_release_gpu_add)

RX = os.environ.get("FFN_RX", "1") == "1"
# P_CL4 (RX only): clusters of 4 CTAs = one column half's 4 K slices (24 clusters); else clusters of 8 (both halves)
P_CL4 = RX and os.environ.get("FFN_P_CL4", "1") == "1"
CLUSTER = 4 if P_CL4 else 8
NCL = INTER // 128          # 12 clusters
GRID = NCL * 8              # 96 CTAs
KC1 = (HID // 4) // TK      # 12 k-chunks per CTA
STAGE_BYTES = 128 * TK      # 16 KB
A_COLS = KC1 * 32           # TMEM columns of the A operand (4 E4M3 per 32-bit column)

NSTAGE_WARPS = 8            # staging warps outside BG (the kernel's role warps follow its NSW staging warps)
EPI_WARPS = 4
STG_THREADS = NSTAGE_WARPS * 32

PDL = os.environ.get("FFN_PDL", "1") == "1"
XQ_MIN = int(os.environ.get("FFN_XQ_MIN", "73"))
# exchange: 1 = column-major receive slices [src][16 col][MP tok] filled by st.async.v4 straight from the TMEM loads
# (no staging, no bulk copies), the "receive region free" signal sent as soon as MMAs 0..3 completed; 0 = staged
# [src][tok][16 col] slices + 8 bulk copies after acc1
XCHG_DIRECT = os.environ.get("FFN_XCHG_DIRECT", "1") == "1"


MP4 = os.environ.get("FFN_MP4", "1") == "1"
# SW2: the SwiGLU's sums / scales / products as packed f32x2 ops (FADD2 / FMUL2) and paired BF16 roundings
SW2 = os.environ.get("FFN_SW2", "1") == "1"


def recv_pitch(m):
    """Token pitch of the receive slices (tokens per [16 col] slab), a multiple of 4."""
    q = (m + 3) // 4
    if MP4:
        return 4 * q
    return 4 * (q if q % 2 else q + 1)
CNT_STRIDE = 32             # X_q chunk counters: one int32 per 128-byte line
XFREE_CHUNKS = 4            # the exchange receive region = B stages 0..3 (64 KB >= 8 x 16 x 100 x 4 B)
STAMPS = os.environ.get("FFN_STAMPS", "0") == "1"
# W1 chunks in flight at entry: chunk kc + W1_WIN is issued by the MMA warp once chunk kc landed (12 = all at entry)
W1_WIN = int(os.environ.get("FFN_W1_WIN", "8"))
# W1 delay (ns, globaltimer, before the first W1 TMA) for M >= W1_DELAY_MIN: at large M the previous call's D is still
# fetching its act_q tiles and running its MMAs when this P lands (D is ~2 us long there) and W1 is in TMEM long before
# this P's gdc, so W1 can yield the memory system for a moment; at smaller M the W1 stream is on the critical path.
W1_DELAY = int(os.environ.get("FFN_W1_DELAY", "200"))
W1_DELAY_MIN = int(os.environ.get("FFN_W1_DELAY_MIN", "85"))
# load the three scales before griddepcontrol.wait: they are layer parameters like the weights (which are TMA'd before
# the wait too), never produced by a preceding kernel; after the wait their L2 round trip sat between the gdc wait and
# the first pre load (the rcp of s1i stalls the staging warps before they issue any pre load)
SCALES_EARLY = os.environ.get("FFN_SCALES_EARLY", "1") == "1"
# direct staging in groups of STG_G chunks per proxy fence / arrive round for M <= STG_G_MAX (one item per staging
# thread there, so the per-chunk fence + arrive dominates); larger M one chunk per round
STG_G = int(os.environ.get("FFN_STG_G", "2"))
STG_G_MAX = int(os.environ.get("FFN_STG_G_MAX", "32"))
# BG: balanced staging rounds for M <= BG_MAX (replaces STG_G there): 12 staging warps, 12 / G rounds of G chunks, every
# round's G x NT rows spread over all 384 staging threads (no idle warps at small M, several independent items per
# thread), one proxy fence + one arrive per warp and round, the MMA warp waits once per round (bfull[r], count 12); all
# rounds' loads in flight when registers allow.  The producer / MMA warps follow the staging warps.
BG = os.environ.get("FFN_BG", "1") == "1"
BG_MAX = int(os.environ.get("FFN_BG_MAX", "48"))
BG_G = os.environ.get("FFN_BG_G", "")     # force G where valid (else bg_g(NT))
BG_WARPS = 12
BG_G_NT = {40: 4}
BG_HI_G = int(os.environ.get("FFN_BG_HI_G", "2"))
BG_HI_W = int(os.environ.get("FFN_BG_HI_W", "12"))
BG_HI_REGS = int(os.environ.get("FFN_BG_HI_REGS", "72"))
NSTAMP = 64


def bg_g(nt):
    """Chunks per round: the smallest G in (2, 3, 4, 6, 12) with G * NT a multiple of 48 (the rows of one item step of
    the 384 staging threads) and at least 2 items per thread and round where possible."""
    if BG_G and (int(BG_G) * nt) % 48 == 0:
        return int(BG_G)
    if nt in BG_G_NT:
        return BG_G_NT[nt]
    for g in (2, 3, 4, 6, 12):
        if (g * nt) % 48 == 0 and (g * nt) // 48 >= 2:
            return g
    for g in (2, 3, 4, 6, 12):
        if (g * nt) % 48 == 0:
            return g
    return 12


def bg_depth(nt, g, nsw=12, regs=112):
    """Rounds whose loads are in flight: as many as fit `regs` data registers per thread (8 per item)."""
    rps = nsw * 4
    ki = (g * nt + rps - 1) // rps
    return max(1, min(12 // g, regs // (8 * ki)))


def pt_plan(m):
    """(XQ mode, BG chunks per round (0 = no BG), staging warps) for width m."""
    nt = ((m + 7) // 8) * 8
    xq = m >= XQ_MIN
    if BG and (not xq) and m <= BG_MAX:
        return xq, bg_g(nt), BG_WARPS
    if BG_HI_G and (not xq) and nt > 48:
        return xq, BG_HI_G, BG_HI_W
    return xq, 0, NSTAGE_WARPS


def q_depth(nt):
    """bf16 chunks whose loads are in flight per staging thread (each costs 8 registers per item)."""
    items = (nt * 8 + STG_THREADS - 1) // STG_THREADS
    return max(2, min(6, 96 // (8 * items)))


@cute.struct
class SharedStorage:
    full_w: cute.struct.MemRange[Int64, KC1]
    wcp: cute.struct.MemRange[Int64, KC1]
    bfull: cute.struct.MemRange[Int64, KC1]
    acc1_full: cute.struct.MemRange[Int64, 1]
    xfree: cute.struct.MemRange[Int64, 1]
    xchg_full: cute.struct.MemRange[Int64, 1]
    rdy: cute.struct.MemRange[Int64, 1]
    tmem_holding: cute.struct.MemRange[Int32, 1]


@cute.jit
def _stamp(mStamp: cute.Tensor, bidx: Int32, i: cutlass.Constexpr):
    if cutlass.const_expr(STAMPS):
        mStamp[bidx * NSTAMP + i] = cute.arch.globaltimer()


@cute.kernel
def ffn_pt_kernel(
    mS1i: cute.Tensor,
    mS1w: cute.Tensor,
    mS2i: cute.Tensor,
    mPre: cute.Tensor,
    mXq: cute.Tensor,
    mCnt: cute.Tensor,
    mAq: cute.Tensor,
    mStamp: cute.Tensor,
    tiled_mma1: cute.TiledMma,
    tma_atom_a1: cute.CopyAtom,
    mA1: cute.Tensor,
    tiled_mma64: cute.TiledMma,
    tma_atom_a64: cute.CopyAtom,
    mA64: cute.Tensor,
    a64_layout: cute.ComposedLayout,
    tma_atom_b: cute.CopyAtom,
    mB: cute.Tensor,
    a1_layout: cute.ComposedLayout,
    b_layout: cute.ComposedLayout,
    M: cutlass.Constexpr,
    NT: cutlass.Constexpr,
    XQ: cutlass.Constexpr,
    NSW: cutlass.Constexpr,
    BGG: cutlass.Constexpr,
):
    WPROD_WARP = NSW            # the role warps follow the NSW staging warps
    MMA_WARP = NSW + 1
    STG_THREADS = NSW * 32
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
    lane = tidx % 32
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()
    if warp_idx == WPROD_WARP:
        if lane == 0:
            _stamp(mStamp, bidx, 0)
    cl = bidx // 8
    part = rank // 4
    ks = rank % 4
    if cutlass.const_expr(P_CL4):
        part = (bidx // 4) % 2
        ks = rank
    m_tile1 = cl + NCL * part
    # RX: 64-row tiles of W1: gate rows [128 cl + 64 j, +64) = tile 2 cl + j, up rows = tile 2 NCL + 2 cl + j (j = part)
    g_tile = 2 * cl + part
    u_tile = 2 * NCL + 2 * cl + part

    # ------------------------------------------------------------------ shared memory
    smem = utils.SmemAllocator()
    storage = smem.allocate(SharedStorage)
    sRing = smem.allocate_array(Int8, KC1 * STAGE_BYTES, byte_alignment=1024)
    sPub = smem.allocate_array(Int8, M * 16, byte_alignment=16)
    sA1 = cute.make_tensor(cute.recast_ptr(sRing, a1_layout.inner, dtype=Float8E4M3FN), a1_layout.outer)
    # exchange buffers in the ring (free once phase 1 is done): out [7 dest][M][16] f32, recv [8 src][M][16] f32
    sOut = cute.recast_ptr(sRing, dtype=Float32)
    sRecv = cute.recast_ptr(sRing + 7 * M * 64, dtype=Float32)
    sRecvT = cute.make_tensor(sRecv, cute.make_layout(8 * M * 16))
    sOutT = cute.make_tensor(sOut, cute.make_layout(7 * M * 16))

    full_w = storage.full_w.data_ptr()
    wcp = storage.wcp.data_ptr()
    bfull = storage.bfull.data_ptr()
    acc1_full = storage.acc1_full.data_ptr()
    xfree = storage.xfree.data_ptr()
    xchg_full = storage.xchg_full.data_ptr()
    rdy = storage.rdy.data_ptr()

    gA1 = cute.local_tile(mA1, (128, TK), (None, None))
    tCgA1 = tiled_mma1.get_slice(0).partition_A(gA1)
    tAsA1, tAgA1 = cpasync.tma_partition(tma_atom_a1, 0, cute.make_layout(1), cute.group_modes(sA1, 0, 3),
                                         cute.group_modes(tCgA1, 0, 3))
    # RX: the 16 KB stage kc = two 8 KB [64 x 128 B] SW128 halves (gate rows = A rows 0..63, up rows = 64..127)
    sA64 = cute.make_tensor(cute.recast_ptr(sRing, a64_layout.inner, dtype=Float8E4M3FN), a64_layout.outer)
    gA64 = cute.local_tile(mA64, (64, TK), (None, None))
    tCgA64 = tiled_mma64.get_slice(0).partition_A(gA64)
    tAsA64, tAgA64 = cpasync.tma_partition(tma_atom_a64, 0, cute.make_layout(1), cute.group_modes(sA64, 0, 3),
                                           cute.group_modes(tCgA64, 0, 3))
    tBsB_l = []
    tBgB = None
    if cutlass.const_expr(XQ):
        # X_q chunk kc of this CTA's K slice -> B stage kc (in W1 chunk kc's 16 KB of SMEM)
        gB = cute.local_tile(mB, (NT, TK), (None, None))
        tCgB = tiled_mma1.get_slice(0).partition_B(gB)
        for kc in cutlass.range_constexpr(KC1):
            sB = cute.make_tensor(cute.recast_ptr(sRing + kc * STAGE_BYTES, b_layout.inner, dtype=Float8E4M3FN),
                                  b_layout.outer)
            tBsB, tBgB = cpasync.tma_partition(tma_atom_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3),
                                               cute.group_modes(tCgB, 0, 3))
            tBsB_l.append(tBsB)

    # ------------------------------------------------------------------ barrier init + W1 flood (before gdc wait)
    if warp_idx == WPROD_WARP:
        cpasync.prefetch_descriptor(tma_atom_a1)
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(KC1):
                cute.arch.mbarrier_init(full_w + i, 1)
                cute.arch.mbarrier_init(wcp + i, 1)
                cute.arch.mbarrier_init(bfull + i, 1 if XQ else NSW)     # BG: bfull[r] = round r
            cute.arch.mbarrier_init(acc1_full, 1)
            cute.arch.mbarrier_init(xfree, 1)
            cute.arch.mbarrier_init(xchg_full, 1)
            cute.arch.mbarrier_init(rdy, 4 if RX else CLUSTER)
        cute.arch.mbarrier_init_fence()
        pol = _l2_evict_first()
        if cutlass.const_expr(W1_DELAY > 0 and W1_DELAY_MIN <= M):
            t_d0 = cute.arch.globaltimer()
            while cute.arch.globaltimer() - t_d0 < Int64(W1_DELAY):
                pass
        for kc in cutlass.range_constexpr(W1_WIN):
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(full_w + kc, STAGE_BYTES)
            if cutlass.const_expr(RX):
                cute.copy(tma_atom_a64, tAgA64[(None, g_tile, ks * KC1 + kc)], tAsA64[(None, 2 * kc)],
                          tma_bar_ptr=full_w + kc, cache_policy=pol)
                cute.copy(tma_atom_a64, tAgA64[(None, u_tile, ks * KC1 + kc)], tAsA64[(None, 2 * kc + 1)],
                          tma_bar_ptr=full_w + kc, cache_policy=pol)
            elif cutlass.const_expr(fc.L2_EVICT_FIRST):
                cute.copy(tma_atom_a1, tAgA1[(None, m_tile1, ks * KC1 + kc)], tAsA1[(None, kc)],
                          tma_bar_ptr=full_w + kc, cache_policy=pol)
            else:
                cute.copy(tma_atom_a1, tAgA1[(None, m_tile1, ks * KC1 + kc)], tAsA1[(None, kc)],
                          tma_bar_ptr=full_w + kc)
        if lane == 0:
            _stamp(mStamp, bidx, 1)
    cute.arch.barrier()
    cute.arch.cluster_arrive_relaxed()
    if cutlass.const_expr(XQ):
        if warp_idx == WPROD_WARP:
            cpasync.prefetch_descriptor(tma_atom_b)
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_wait()
            # lane kc < 12 watches the counter of X_q chunk ks * 12 + kc (2 producer CTAs); chunks go out in order
            seen = lane >= Int32(KC1)
            ready = Int32(0)
            cptr = mCnt.iterator + (ks * KC1 + lane) * CNT_STRIDE
            for kc in cutlass.range_constexpr(KC1):
                while (ready & Int32(1 << kc)) == Int32(0):
                    if not seen:
                        seen = _ld_acquire_gpu(cptr) >= Int32(2)
                    ready = Int32(cute.arch.vote_ballot_sync(seen))
                cute.arch.sync_warp()
                fc._fence_proxy_async_global()      # the producers' generic stores -> visible to the TMA's reads
                _wait(wcp + kc, Int32(0))           # W1 chunk kc is in tensor memory: its SMEM takes X_q chunk kc
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bfull + kc, NT * TK)
                cute.copy(tma_atom_b, tBgB[(None, 0, ks * KC1 + kc)], tBsB_l[kc][(None, 0)], tma_bar_ptr=bfull + kc)
    if cutlass.const_expr(XCHG_DIRECT):
        if warp_idx == WPROD_WARP:
            # our receive region (B stages 0..3) is free once MMAs 0..3 completed: tell every peer (incl. ourselves)
            cute.arch.cluster_wait()
            _wait(xfree, Int32(0))
            if cutlass.const_expr(RX):
                if lane < 4:
                    if cutlass.const_expr(P_CL4):
                        _remote_arrive(rdy, lane)
                    else:
                        _remote_arrive(rdy, 4 * part + lane)   # the 4 CTAs of our column half send to us
            else:
                if lane < CLUSTER:
                    _remote_arrive(rdy, Int32(lane))

    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=EPI_WARPS * 32 + 32)
    tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=EPI_WARPS * 32 + 32)
    epi_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=EPI_WARPS * 32)
    tmem = utils.TmemAllocator(storage.tmem_holding.data_ptr(), barrier_for_retrieve=tmem_bar,
                               allocator_warp_id=MMA_WARP)
    acc1_fake = tiled_mma1.make_fragment_C(tiled_mma1.partition_shape_C((128, NT)))
    MP = recv_pitch(M)

    # ================================================================== MMA warp
    if warp_idx == MMA_WARP:
        tmem.allocate(512)
        tmem_bar.arrive()
        acc_base = tmem.retrieve_ptr(Float32)
        t0 = Int32(acc_base.toint())
        acc1_addr = t0 + Int32(A_COLS)
        s_lo0 = _umma_desc_lo(Int32(sRing.toint()))
        # W1 chunks -> TMEM as they land (A operand: chunk kc, k-block kb at columns 32 kc + 8 kb)
        pol_m = _l2_evict_first()
        for kc in cutlass.range_constexpr(KC1):
            _wait(full_w + kc, Int32(0))
            if cutlass.const_expr(kc + W1_WIN < KC1):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full_w + kc + W1_WIN, STAGE_BYTES)
                if cutlass.const_expr(RX):
                    cute.copy(tma_atom_a64, tAgA64[(None, g_tile, ks * KC1 + kc + W1_WIN)],
                              tAsA64[(None, 2 * (kc + W1_WIN))], tma_bar_ptr=full_w + kc + W1_WIN, cache_policy=pol_m)
                    cute.copy(tma_atom_a64, tAgA64[(None, u_tile, ks * KC1 + kc + W1_WIN)],
                              tAsA64[(None, 2 * (kc + W1_WIN) + 1)], tma_bar_ptr=full_w + kc + W1_WIN,
                              cache_policy=pol_m)
                elif cutlass.const_expr(fc.L2_EVICT_FIRST):
                    cute.copy(tma_atom_a1, tAgA1[(None, m_tile1, ks * KC1 + kc + W1_WIN)], tAsA1[(None, kc + W1_WIN)],
                              tma_bar_ptr=full_w + kc + W1_WIN, cache_policy=pol_m)
                else:
                    cute.copy(tma_atom_a1, tAgA1[(None, m_tile1, ks * KC1 + kc + W1_WIN)], tAsA1[(None, kc + W1_WIN)],
                              tma_bar_ptr=full_w + kc + W1_WIN)
            with cute.arch.elect_one():
                for kb in cutlass.range_constexpr(4):
                    _tmem_cp_128x256b(t0 + kc * 32 + 8 * kb, s_lo0 + kc * Int32(STAGE_BYTES // 16) + Int32(2 * kb))
            with cute.arch.elect_one():
                tcgen05.commit(wcp + kc)
        if lane == 0:
            _stamp(mStamp, bidx, 2)
        if cutlass.const_expr(BGG > 0):
            # one wait per staging round, then the round's G chunks' MMAs back to back
            for rr in cutlass.range_constexpr(KC1 // BGG):
                _wait(bfull + rr, Int32(0))
                if cutlass.const_expr(STAMPS):
                    if lane == 0:
                        for j in cutlass.range_constexpr(BGG):
                            mStamp[bidx * NSTAMP + 32 + rr * BGG + j] = cute.arch.globaltimer()
                with cute.arch.elect_one():
                    for j in cutlass.range_constexpr(BGG):
                        kcg = rr * BGG + j
                        b_log = s_lo0 + Int32(kcg * (STAGE_BYTES // 16))
                        for kb in cutlass.range_constexpr(4):
                            _umma_f8_ta(acc1_addr, t0 + Int32(kcg * 32 + 8 * kb), b_log + Int32(2 * kb),
                                        Int32(_idesc(128, NT)), Int32(0 if kcg == 0 and kb == 0 else 1))
                if cutlass.const_expr(XCHG_DIRECT):
                    if cutlass.const_expr(rr == (XFREE_CHUNKS - 1) // BGG):
                        with cute.arch.elect_one():
                            tcgen05.commit(xfree)    # B stages 0..3 (the receive region) have been read
        if cutlass.const_expr(BGG == 0):
            for kc in cutlass.range(KC1, unroll=1):
                _wait(bfull + kc, Int32(0))
                if cutlass.const_expr(STAMPS):
                    if lane == 0:
                        mStamp[bidx * NSTAMP + 32 + kc] = cute.arch.globaltimer()
                b_lo = s_lo0 + kc * Int32(STAGE_BYTES // 16)
                with cute.arch.elect_one():
                    for kb in cutlass.range_constexpr(4):
                        acc = Int32(1)
                        if kb == 0:
                            acc = Int32(kc != 0)
                        _umma_f8_ta(acc1_addr, t0 + kc * 32 + 8 * kb, b_lo + Int32(2 * kb), Int32(_idesc(128, NT)), acc)
                if cutlass.const_expr(XCHG_DIRECT):
                    if kc == XFREE_CHUNKS - 1:
                        with cute.arch.elect_one():
                            tcgen05.commit(xfree)    # B stages 0..3 (the receive region) have been read
        with cute.arch.elect_one():
            tcgen05.commit(acc1_full)
        if lane == 0:
            _stamp(mStamp, bidx, 8)
        tmem_free_bar.arrive_and_wait()
        tmem.free(acc_base)

    # ================================================================== staging warps 0..7 (0..3 also the exchange)
    if warp_idx < NSW:
        s1i = Float32(1.0)
        s1w = Float32(1.0)
        s2i = Float32(1.0)
        if cutlass.const_expr(SCALES_EARLY):
            s1i = mS1i[0]
            s1w = mS1w[0]
            s2i = mS2i[0]
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        if tidx == 0:
            _stamp(mStamp, bidx, 3)
        if cutlass.const_expr(not SCALES_EARLY):
            s1i = mS1i[0]
            s1w = mS1w[0]
            s2i = mS2i[0]
        inv1 = Float32(1.0) / s1i
        inv2 = Float32(1.0) / s2i
        if cutlass.const_expr(XQ):
            # -------- X quantization: [M x 64] columns 64 b of pre -> X_q, then count the 128-column chunk
            NQ = M * 4
            NQI = (NQ + STG_THREADS - 1) // STG_THREADS
            xin = []
            for it in cutlass.range_constexpr(NQI):
                v = cutlass.min(tidx + it * STG_THREADS, NQ - 1)   # out-of-range items re-load a valid one (not stored)
                xin.append(_ld_cg_v8((mPre.iterator + ((v // 4) * HID + bidx * 64 + (v % 4) * 16)).align(32)))
            for it in cutlass.range_constexpr(NQI):
                v = tidx + it * STG_THREADS
                if v < NQ:
                    q0, q1, q2, q3 = _quant16(xin[it], inv1)
                    _st_global_v4((mXq.iterator + ((v // 4) * HID + bidx * 64 + (v % 4) * 16)).align(16), q0, q1, q2, q3)
            stg_bar = pipeline.NamedBarrier(barrier_id=4, num_threads=STG_THREADS)
            stg_bar.arrive_and_wait()
            if tidx == 0:
                _red_release_gpu_add(mCnt.iterator + (bidx // 2) * CNT_STRIDE, Int32(1))
        else:
            # -------- phase-1 B operand straight from pre: bf16 columns [1536 ks + 128 kc, +128) -> E4M3, stage kc
            if cutlass.const_expr(BGG > 0):
                fc._stage_bg(mPre.iterator + ks * (HID // 4), HID, inv1, sRing, STAGE_BYTES, tidx, wcp, bfull, M, NT,
                             BGG, STG_THREADS, bg_depth(NT, BGG, NSW, 112 if NT <= 48 else BG_HI_REGS))
            elif cutlass.const_expr(STG_G > 1 and M <= STG_G_MAX):
                fc._stage_all_g(mPre.iterator + ks * (HID // 4), HID, inv1, sRing, STAGE_BYTES, tidx, wcp, bfull, M,
                                NT, STG_THREADS, max(1, q_depth(NT) // STG_G), STG_G)
            else:
                _stage_all(mPre.iterator + ks * (HID // 4), HID, inv1, True, sRing, STAGE_BYTES, tidx, wcp, bfull, M,
                           NT, STG_THREADS, q_depth(NT))
        if tidx == 0:
            _stamp(mStamp, bidx, 6)

        if warp_idx < EPI_WARPS:
            if tidx == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(
                    xchg_full, (6 if RX else 7) * 64 * MP if XCHG_DIRECT else 7 * M * 64)
            tmem_bar.arrive_and_wait()
            acc1 = cute.make_tensor(tmem.retrieve_ptr(Float32) + A_COLS, acc1_fake.layout)

            if cutlass.const_expr(XCHG_DIRECT):
                # -------- direct reduce-scatter: thread (w, l) owns accumulator row r = 32 w + l (intermediate column
                # r % 16 of destination CTA d = r // 16) and sends its MP tokens as 16-byte st.async into d's receive
                # slice recv[rank][r % 16][0..MP) (column-major, f32); the local slice is a plain SMEM store
                _wait(acc1_full, Int32(0))
                if tidx == 0:
                    _stamp(mStamp, bidx, 9)
                acc_t = Int32(tmem.retrieve_ptr(Float32).toint()) + Int32(A_COLS) + ((32 * warp_idx) << 16)
                dst = tidx // 16
                col = tidx % 16
                slot = rank
                if cutlass.const_expr(RX):
                    # row t: gate (t < 64) / up column t % 64 of our half; owner = K slice (t % 64) // 16 of the half
                    dst = (tidx % 64) // 16
                    if cutlass.const_expr(not P_CL4):
                        dst = dst + 4 * part
                    slot = 2 * ks + tidx // 64
                vals = []
                for g in cutlass.range_constexpr((MP + 15) // 16):
                    v16 = fc._tmem_ld16(acc_t + 16 * g)
                    for x in cutlass.range_constexpr(16):
                        vals.append(v16[x])
                cute.arch.fence_view_async_tmem_load()
                tmem_free_bar.arrive()   # acc1 has been read: the MMA warp may free TMEM
                if tidx == 0:
                    _wait_cluster_acquire(rdy, Int32(0))     # every peer's receive region is free
                    _stamp(mStamp, bidx, 10)
                epi_bar.arrive_and_wait()
                sR = sRing   # receive region: B stages 0..3
                # receive layout recv[src][t4][16 col][4 tok] f32: the 16 threads of a destination write 256
                # contiguous bytes per store instruction
                Q4 = MP // 4
                if dst == rank:
                    for t4 in cutlass.range_constexpr(Q4):
                        fc._st_shared_v4f((sR + ((slot * Q4 + t4) * 16 + col) * 16).align(16), vals[4 * t4],
                                          vals[4 * t4 + 1], vals[4 * t4 + 2], vals[4 * t4 + 3])
                else:
                    for t4 in cutlass.range_constexpr(Q4):
                        fc._st_async_v4f(cute.recast_ptr(sR + ((slot * Q4 + t4) * 16 + col) * 16, dtype=Float32).align(16),
                                         dst, vals[4 * t4], vals[4 * t4 + 1], vals[4 * t4 + 2], vals[4 * t4 + 3],
                                         xchg_full)
                _wait(xchg_full, Int32(0))
                epi_bar.arrive_and_wait()    # the local slices are written too
                if tidx == 0:
                    _stamp(mStamp, bidx, 11)

                # -------- gate/up sums (fixed order), scales, BF16 rounding, SwiGLU, requant: thread (c = t % 16,
                # quad q = t // 16) handles column c, tokens 4 (q + 8 jj) .. +3
                sc1 = s1i * s1w
                c = tidx % 16
                q8 = tidx // 16
                for jj in cutlass.range_constexpr((MP // 4 + 7) // 8):
                    tq = q8 + 8 * jj
                    if tq < MP // 4:
                        if cutlass.const_expr(SW2):
                            # the same per-element operations in the same order, two tokens per packed f32x2 op
                            z = Float32(0.0) + sc1 * Float32(0.0)     # a register zero (+0: sc1 > 0)
                            gs = [z] * 4
                            us = [z] * 4
                            for qq in cutlass.range_constexpr(4):
                                gsl = 2 * qq if RX else qq
                                usl = 2 * qq + 1 if RX else 4 + qq
                                g4 = fc._ld_shared_v4f((sR + ((gsl * Q4 + tq) * 16 + c) * 16).align(16))
                                u4 = fc._ld_shared_v4f((sR + ((usl * Q4 + tq) * 16 + c) * 16).align(16))
                                for h in cutlass.range_constexpr(2):
                                    gs[2 * h], gs[2 * h + 1] = fc._f2add(gs[2 * h], gs[2 * h + 1], g4[2 * h], g4[2 * h + 1])
                                    us[2 * h], us[2 * h + 1] = fc._f2add(us[2 * h], us[2 * h + 1], u4[2 * h], u4[2 * h + 1])
                            qs = []
                            for h in cutlass.range_constexpr(2):
                                ga, gb_ = fc._f2mul(gs[2 * h], gs[2 * h + 1], sc1, sc1)
                                ua, ub_ = fc._f2mul(us[2 * h], us[2 * h + 1], sc1, sc1)
                                g0, g1 = fc._f2bf16r(ga, gb_)
                                u0, u1 = fc._f2bf16r(ua, ub_)
                                e0, e1 = fc._f2mul_nl2e(g0, g1)
                                d0, d1 = fc._f2add1(cute.arch.exp2(e0), cute.arch.exp2(e1))
                                s0 = _rcp_approx(d0)
                                s1 = _rcp_approx(d1)
                                p0, p1 = fc._f2mul(g0, g1, s0, s1)
                                p0, p1 = fc._f2mul(p0, p1, u0, u1)
                                r0, r1 = fc._f2bf16r(p0, p1)
                                q0, q1 = fc._f2mul(r0, r1, inv2, inv2)
                                qs.append(q0)
                                qs.append(q1)
                            w4 = _cvt_e4m3x4(qs[0], qs[1], qs[2], qs[3])
                        else:
                            gs = [Float32(0.0)] * 4
                            us = [Float32(0.0)] * 4
                            for qq in cutlass.range_constexpr(4):
                                gsl = 2 * qq if RX else qq
                                usl = 2 * qq + 1 if RX else 4 + qq
                                g4 = fc._ld_shared_v4f((sR + ((gsl * Q4 + tq) * 16 + c) * 16).align(16))
                                u4 = fc._ld_shared_v4f((sR + ((usl * Q4 + tq) * 16 + c) * 16).align(16))
                                for x in cutlass.range_constexpr(4):
                                    gs[x] = gs[x] + g4[x]
                                    us[x] = us[x] + u4[x]
                            qs = []
                            for x in cutlass.range_constexpr(4):
                                gb = _bf16_round(gs[x] * sc1)
                                ub = _bf16_round(us[x] * sc1)
                                sig = _rcp_approx(Float32(1.0) + cute.arch.exp2(-gb * Float32(LOG2E)))
                                qs.append(_bf16_round(gb * sig * ub) * inv2)
                            w4 = _cvt_e4m3x4(qs[0], qs[1], qs[2], qs[3])
                        for x in cutlass.range_constexpr(4):
                            tok = 4 * tq + x
                            if tok < M:
                                fc._st_shared_b8((sPub + (tok * 16 + c)), (w4 >> Uint32(8 * x)) & Uint32(0xFF))
            else:
                # -------- phase-1 accumulator -> registers (thread t holds tile row t, NT tokens)
                _wait(acc1_full, Int32(0))
                if tidx == 0:
                    _stamp(mStamp, bidx, 9)
                acc1_v = acc1[((None, None), 0, 0)]
                atom_t2r1 = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), Float32)
                tiled_t2r1 = tcgen05.make_tmem_copy(atom_t2r1, acc1_v)
                thr_t2r1 = tiled_t2r1.get_slice(tidx)
                tTR_tAcc1 = thr_t2r1.partition_S(acc1_v)
                tTR_cC1 = thr_t2r1.partition_D(cute.make_identity_tensor((128, NT)))
                tTR_rAcc1 = cute.make_rmem_tensor(tTR_cC1.shape, Float32)
                cute.copy(tiled_t2r1, tTR_tAcc1, tTR_rAcc1)
                cute.arch.fence_view_async_tmem_load()
                tmem_free_bar.arrive()   # acc1 has been read: the MMA warp may free TMEM

                # -------- reduce-scatter through DSMEM.  Row t -> CTA t // 16, column t % 16 of its slice.
                cute.arch.cluster_wait()
                if tidx < CLUSTER:
                    # our exchange region (the ring) is free: every phase-1 MMA has completed
                    _remote_arrive(rdy, Int32(tidx))
                if tidx == 0:
                    _stamp(mStamp, bidx, 10)
                d = tidx // 16
                ii = tidx % 16
                slot = d - Int32(d > rank)
                num_e = cute.size(tTR_rAcc1)
                for e in cutlass.range_constexpr(num_e):
                    crd = tTR_cC1[e]
                    tok = crd[1]
                    if tok < M:
                        if d == rank:
                            sRecvT[(rank * M + tok) * 16 + ii] = tTR_rAcc1[e]
                        else:
                            sOutT[(slot * M + tok) * 16 + ii] = tTR_rAcc1[e]
                cute.arch.fence_view_async_shared()
                epi_bar.arrive_and_wait()
                if tidx == 0:
                    _wait_cluster_acquire(rdy, Int32(0))
                epi_bar.arrive_and_wait()
                with cute.arch.elect_one():
                    for dd in cutlass.range_constexpr(2):
                        peer = warp_idx * 2 + dd
                        if peer != rank:
                            pslot = peer - Int32(peer > rank)
                            _bulk_s2s_cluster((sRecv + rank * M * 16).align(16), (sOut + pslot * M * 16).align(16),
                                              Int32(M * 64), Int32(peer), xchg_full)
                _wait(xchg_full, Int32(0))
                if tidx == 0:
                    _stamp(mStamp, bidx, 11)

                # -------- gate/up sums (fixed order), scales, BF16 rounding, SwiGLU, requantization -> act_q block
                sc1 = s1i * s1w
                c4 = (tidx % 4) * 4
                for jj in cutlass.range_constexpr((M + 31) // 32):
                    tok = tidx // 4 + 32 * jj
                    if tok < M:
                        gs = [Float32(0.0)] * 4
                        us = [Float32(0.0)] * 4
                        for qq in cutlass.range_constexpr(4):
                            a0, a1, a2, a3 = _ld_shared_v4((sRecv + ((qq * M + tok) * 16 + c4)).align(16))
                            b0, b1, b2, b3 = _ld_shared_v4((sRecv + (((4 + qq) * M + tok) * 16 + c4)).align(16))
                            for x, w in enumerate((a0, a1, a2, a3)):
                                gs[x] = gs[x] + _u2f(w)
                            for x, w in enumerate((b0, b1, b2, b3)):
                                us[x] = us[x] + _u2f(w)
                        qs = []
                        for x in cutlass.range_constexpr(4):
                            gb = _bf16_round(gs[x] * sc1)
                            ub = _bf16_round(us[x] * sc1)
                            sig = _rcp_approx(Float32(1.0) + cute.arch.exp2(-gb * Float32(LOG2E)))
                            qs.append(_bf16_round(gb * sig * ub) * inv2)
                        _st_shared_b32((sPub + (tok * 16 + c4)).align(4), _cvt_e4m3x4(qs[0], qs[1], qs[2], qs[3]))
            epi_bar.arrive_and_wait()
            if tidx < M:
                p0, p1, p2, p3 = _ld_shared_v4((sPub + tidx * 16).align(16))
                ocol = cl * 128 + rank * 16
                if cutlass.const_expr(RX):
                    ocol = cl * 128 + part * 64 + ks * 16
                _st_global_v4((mAq.iterator + (tidx * INTER + ocol)).align(16), p0, p1, p2, p3)
            if tidx == 0:
                _stamp(mStamp, bidx, 12)


@cute.jit
def ffn_pt_host(mW1: cute.Tensor, mPre: cute.Tensor, mXq: cute.Tensor, mXqT: cute.Tensor, mCnt: cute.Tensor,
                mAq: cute.Tensor, mStamp: cute.Tensor, mS1i: cute.Tensor, mS1w: cute.Tensor, mS2i: cute.Tensor,
                M: cutlass.Constexpr, stream: cuda.CUstream):
    NT = ((M + 7) // 8) * 8     # tokens as MMA N (M = 128, cta_group::1: any multiple of 8)
    tiled_mma1 = sm100_utils.make_trivial_tiled_mma(Float8E4M3FN, Float8E4M3FN, tcgen05.OperandMajorMode.K,
                                                    tcgen05.OperandMajorMode.K, Float32, tcgen05.CtaGroup.ONE,
                                                    (128, NT))
    a1_layout = sm100_utils.make_smem_layout_a(tiled_mma1, (128, NT, TK), Float8E4M3FN, KC1)
    op = cpasync.CopyBulkTensorTileG2SOp()
    tma_atom_a1, tma_a1 = cute.nvgpu.make_tiled_tma_atom_A(
        op, mW1, cute.slice_(a1_layout, (None, None, None, 0)), (128, NT, TK), tiled_mma1, (1, 1, 1, 1))
    b_layout = sm100_utils.make_smem_layout_b(tiled_mma1, (128, NT, TK), Float8E4M3FN, 1)
    tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
        op, mXqT, cute.slice_(b_layout, (None, None, None, 0)), (128, NT, TK), tiled_mma1, (1, 1, 1, 1))
    # RX: [64 x 128 B] boxes of W1 (24 half stages of 8 KB = the 12 stages of 16 KB)
    tiled_mma64 = sm100_utils.make_trivial_tiled_mma(Float8E4M3FN, Float8E4M3FN, tcgen05.OperandMajorMode.K,
                                                     tcgen05.OperandMajorMode.K, Float32, tcgen05.CtaGroup.ONE,
                                                     (64, NT))
    a64_layout = sm100_utils.make_smem_layout_a(tiled_mma64, (64, NT, TK), Float8E4M3FN, 2 * KC1)
    tma_atom_a64, tma_a64 = cute.nvgpu.make_tiled_tma_atom_A(
        op, mW1, cute.slice_(a64_layout, (None, None, None, 0)), (64, NT, TK), tiled_mma64, (1, 1, 1, 1))
    xq, bgg, nsw = pt_plan(M)
    ffn_pt_kernel(mS1i, mS1w, mS2i, mPre, mXq, mCnt, mAq, mStamp, tiled_mma1, tma_atom_a1, tma_a1, tiled_mma64,
                  tma_atom_a64, tma_a64, a64_layout, tma_atom_b, tma_b,
                  a1_layout, b_layout, M, NT, xq, nsw, bgg).launch(
        grid=(GRID, 1, 1), block=((nsw + 2) * 32, 1, 1), cluster=(CLUSTER, 1, 1), stream=stream, use_pdl=PDL)


_COMPILED = {}


def launch(st, pre, gate_up_weight, gate_up_weight_scale, gate_up_input_scale, down_input_scale):
    """Kernel P (tensor-memory A) for the rows of `pre` into st.aq; st is the shared scratch (ffn_common.State)."""
    M = pre.shape[0]
    stream = cuda.CUstream(torch.cuda.current_stream(pre.device).cuda_stream)
    args = (fc.t(gate_up_weight), fc.t(pre.view(-1), dynamic=True, align=32), fc.t(st.xq, align=32),
            fc.t(st.xq.view(fc.NTMAX, HID).view(torch.float8_e4m3fn)), fc.t(st.cnt), fc.t(st.aq, align=32),
            fc.t(st.stamps_p[st.slot]), fc.t(gate_up_input_scale), fc.t(gate_up_weight_scale), fc.t(down_input_scale))
    key = (pre.device.index, M)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(ffn_pt_host, *args, M, stream)
        _COMPILED[key] = fn
    fn(*args, stream)
