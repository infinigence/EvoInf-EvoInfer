"""Kernel GU: act_q = e4m3(bf16(silu(g) u) / s2_in), [g | u] = bf16((e4m3(pre / s1_in) @ Wgu^T) s1_in s1_w).

Bit for bit the baseline's chain (static_quant_fp8 -> cuBLAS bmm_fp8 -> silu_and_mul -> static_quant_fp8): the
checker is sensitive to a single flipped act_q byte on some rows, so every tile's FP32 accumulator is the SEQUENTIAL sum
of its 192 K=32 MMAs, as cuBLAS's (verified bit-exact on the recorded rows), and the elementwise math replays the
baseline's instructions (ffn4_common.swiglu_q2, rcp_full).

Persistent, one CTA per SM, stream-K over the 192 x 48 (tile, k-chunk) units of gate|up, k MIRRORED inside a tile
(unit j of tile t is chunk 47 - j).  Tile t = the 64 gate rows [64 t, +64) and the 64 up rows [12288 + 64 t, +64) of
Wgu, loaded by ONE 4D TMA per 16 KB k-chunk as [16 gate, 16 up] x 4 rows, so TMEM lane 32 q + i holds gate (i < 16) or
up (i >= 16) of intermediate column 64 t + 16 q + i % 16 and the SwiGLU pairs lanes i / i + 16 with a shuffle.

CTA c streams units [c U / G, (c + 1) U / G) (U = 9216, G CTAs): its first segment is the START (chunks 0 .. k0) of
the tile it starts in, its last the END (chunks k1 .. 47) of the tile it ends in, whole tiles between.  A tile split
between CTAs c and c + 1: c + 1 computes the start first (from zero) and publishes the FP32 accumulator; c, at its
end, loads it into TMEM (tcgen05.st) and continues accumulating the remaining chunks in order -- the exact sequential
sum, and a dependency on a partner's FIRST segment only (no wait chains).

* W producer warp: the CTA's W1 chunks through an SW-deep SMEM ring, starting BEFORE griddepcontrol.wait (programmatic
  dependent launch: the weights stream in while the previous kernel drains).
* after the wait: CTAs 0..143 quantize one [~M / 3 x 128] slice of pre each into the global X_q and count it per
  k-chunk (release); the B producer waits for the 48 counts (acquire) and TMA-loads the X_q chunks [NT x 128] (rows >= M
  out of bounds: zero) through an SB-deep ring.
* MMA warp: tcgen05 128 x NT x 32 FP8 into one of two TMEM accumulators (double buffered across segments).
* 4 epilogue warps: X_q quantization; TMEM -> registers; start part: accumulator -> workspace + flag; full / end part:
  SwiGLU, requant, [NT x 64] act_q block staged in SMEM and stored coalesced; the end part's preload.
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
    from .ffn4_common import HID, INTER, TK, KC1, T1, W_STAGE, FLAG_STRIDE
except ImportError:
    from . import ffn4_common as fc
    from .ffn4_common import HID, INTER, TK, KC1, T1, W_STAGE, FLAG_STRIDE

U1 = T1 * KC1               # 9216 units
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
PDL = os.environ.get("FFN_PDL", "1") == "1"
STAMPS = os.environ.get("FFN_STAMPS", "0") == "1"   # per-CTA globaltimer stamps (profiling)
EXP_HALFB = os.environ.get("FFN_EXP_HALFB", "0") == "1"
NSTAMP = 16


def plan(nt):
    """(SW weight stages, SB B stages) for NT tokens."""
    sb = int(os.environ.get("FFN_GU_SB", "0")) or (3 if nt <= 128 else 2)
    rest = fc.SMEM_LIMIT - 4096 - sb * nt * TK - nt * 64
    sw = min(SWMAX, rest // W_STAGE)
    return sw, sb


@cute.jit
def _stamp(mSt: cute.Tensor, bidx: Int32, i: cutlass.Constexpr):
    if cutlass.const_expr(STAMPS):
        mSt[bidx * NSTAMP + i] = cute.arch.globaltimer()


@cute.jit
def _seg(u0: Int32, u1: Int32, t: Int32):
    """[klo, khi): the k-chunks of tile t in the CTA's unit range [u0, u1) (k mirrored: unit j <-> chunk 47 - j)."""
    ja = cutlass.max(u0 - t * KC1, Int32(0))
    jb = cutlass.min(u1 - t * KC1, Int32(KC1))
    return KC1 - jb, KC1 - ja


@cute.struct
class Storage:
    w_full: cute.struct.MemRange[Int64, SWMAX]
    w_empty: cute.struct.MemRange[Int64, SWMAX]
    b_full: cute.struct.MemRange[Int64, SBMAX]
    b_empty: cute.struct.MemRange[Int64, SBMAX]
    acc_full: cute.struct.MemRange[Int64, 2]
    acc_empty: cute.struct.MemRange[Int64, 2]
    pre_full: cute.struct.MemRange[Int64, 1]
    tmem_holding: cute.struct.MemRange[Int32, 1]


@cute.kernel
def gu_kernel(
    mS1i: cute.Tensor,
    mS1w: cute.Tensor,
    mS2i: cute.Tensor,
    mPre: cute.Tensor,
    mXq: cute.Tensor,
    mAq: cute.Tensor,
    mWs: cute.Tensor,
    mFlags: cute.Tensor,
    mSt: cute.Tensor,
    mDbg: cute.Tensor,
    tiled_mma: cute.TiledMma,
    tma_atom_a: cute.CopyAtom,
    mA: cute.Tensor,
    a_layout: cute.ComposedLayout,
    tma_atom_b: cute.CopyAtom,
    mB: cute.Tensor,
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

    gA = cute.local_tile(mA, (128, TK), (None, None))
    tCgA = tiled_mma.get_slice(0).partition_A(gA)
    tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sAt, 0, 3),
                                       cute.group_modes(tCgA, 0, 3))
    gB = cute.local_tile(mB, (NT, TK), (None, None))
    tCgB = tiled_mma.get_slice(0).partition_B(gB)
    tBsB, tBgB = cpasync.tma_partition(tma_atom_b, 0, cute.make_layout(1), cute.group_modes(sBt, 0, 3),
                                       cute.group_modes(tCgB, 0, 3))

    u0 = (bidx * U1) // G
    u1 = ((bidx + 1) * U1) // G
    t_first = u0 // KC1
    t_last = (u1 - 1) // KC1
    nseg = t_last - t_first + 1
    klo_last, khi_last = _seg(u0, u1, t_last)
    end_part = klo_last > 0             # the last segment continues a partner's start part

    if warp_idx == W_WARP:
        cpasync.prefetch_descriptor(tma_atom_a)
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
        cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=EPI + 32)
    epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=EPI)
    tmem_free_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=EPI + 32)
    tmem = utils.TmemAllocator(storage.tmem_holding.data_ptr(), barrier_for_retrieve=tmem_bar,
                               allocator_warp_id=MMA_WARP)

    # ================================================================== W producer (starts before the gdc wait)
    if warp_idx == W_WARP:
        if lane == 0:
            _stamp(mSt, bidx, 0)
        pol = fc.l2_evict_first()
        i = Int32(0)
        for t in cutlass.range(t_first, t_last + 1, unroll=1):
            klo, khi = _seg(u0, u1, t)
            for k in cutlass.range(klo, khi, unroll=1):
                s = i % SW
                if i >= SW:
                    fc.wait_bar(w_empty + s, ((i // SW) - 1) & 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(w_full + s, W_STAGE)
                cute.copy(tma_atom_a, tAgA[(None, t, k)], tAsA[(None, s)], tma_bar_ptr=w_full + s, cache_policy=pol)
                i += 1
        if lane == 0:
            _stamp(mSt, bidx, 1)

    # ================================================================== B producer
    if warp_idx == B_WARP:
        cpasync.prefetch_descriptor(tma_atom_b)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        # lane l watches the X_q counters of chunks l and l + 32 (3 producers each)
        ok0 = Boolean(False)
        ok1 = Boolean(lane + 32 >= KC1)
        allok = Boolean(False)
        while not allok:
            if not ok0:
                ok0 = fc.ld_acquire_gpu(mFlags.iterator + (fc.XQ_FLAGS + lane) * FLAG_STRIDE) >= Int32(3)
            if not ok1:
                ok1 = fc.ld_acquire_gpu(mFlags.iterator + (fc.XQ_FLAGS + lane + 32) * FLAG_STRIDE) >= Int32(3)
            allok = cute.arch.vote_all_sync(ok0 & ok1)
        if lane == 0:
            _stamp(mSt, bidx, 3)
        fc.fence_proxy_async_global()
        i = Int32(0)
        for t in cutlass.range(t_first, t_last + 1, unroll=1):
            klo, khi = _seg(u0, u1, t)
            for k in cutlass.range(klo, khi, unroll=1):
                s = i % SB
                if i >= SB:
                    fc.wait_bar(b_empty + s, ((i // SB) - 1) & 1)
                if cutlass.const_expr(EXP_HALFB):
                    if i % 2 == 1:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(b_full + s)
                    else:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(b_full + s, BSTAGE)
                        cute.copy(tma_atom_b, tBgB[(None, 0, k)], tBsB[(None, s)], tma_bar_ptr=b_full + s)
                else:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(b_full + s, BSTAGE)
                    cute.copy(tma_atom_b, tBgB[(None, 0, k)], tBsB[(None, s)], tma_bar_ptr=b_full + s)
                i += 1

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
        for t in cutlass.range(t_first, t_last + 1, unroll=1):
            klo, khi = _seg(u0, u1, t)
            a = seg % 2
            if klo > 0:
                # end part: the epilogue has loaded the partner's accumulator into buffer a
                fc.wait_bar(pre_full, Int32(0))
                fc.tc_fence_after()
            elif seg >= 2:
                fc.wait_bar(acc_empty + a, ((seg // 2) - 1) & 1)
                fc.tc_fence_after()
            acc_addr = t0 + a * NT
            for k in cutlass.range(klo, khi, unroll=1):
                s = i % SW
                sb = i % SB
                fc.wait_bar(w_full + s, (i // SW) & 1)
                fc.wait_bar(b_full + sb, (i // SB) & 1)
                fc.tc_fence_after()
                if cutlass.const_expr(STAMPS):
                    if i == 0:
                        if lane == 0:
                            _stamp(mSt, bidx, 4)
                a_lo = a_lo0 + s * (W_STAGE // 16)
                b_lo = b_lo0 + sb * (BSTAGE // 16)
                with cute.arch.elect_one():
                    for kk in cutlass.range_constexpr(4):
                        accf = Int32(1)
                        if cutlass.const_expr(kk == 0):
                            accf = Int32(k != 0)     # a tile's chunk 0 starts its accumulator from zero
                        fc.umma_f8(acc_addr, a_lo + 2 * kk, b_lo + 2 * kk, Int32(fc.idesc(128, NT)), accf)
                    tcgen05.commit(w_empty + s)
                    tcgen05.commit(b_empty + sb)
                i += 1
            with cute.arch.elect_one():
                tcgen05.commit(acc_full + a)
            seg += 1
        if lane == 0:
            _stamp(mSt, bidx, 5)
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
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        if e == 0:
            _stamp(mSt, bidx, 2)
        inv1 = fc.rcp_full(s1i)
        inv2 = fc.rcp_full(s2i)
        sc1 = s1i * s1w
        if bidx == 0:
            if e < fc.T2:
                # the down kernel's tile counters, for this call's down kernel (the previous one is complete)
                fc.st_global_b32(mFlags.iterator + (fc.D_CNT + e) * FLAG_STRIDE, Int32(0))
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
                    fc.st_global_v4((mXq.iterator + ((r0 + v // 8) * HID + qc * TK + (v % 8) * 16)).align(16),
                                    w0, w1, w2, w3)
            fc.fence_proxy_async_global()
            epi_bar.arrive_and_wait()
            if e == 0:
                fc.red_release_gpu_add(mFlags.iterator + (fc.XQ_FLAGS + qc) * FLAG_STRIDE, Int32(1))

        tmem_bar.arrive_and_wait()
        acc_base = Int32(tmem.retrieve_ptr(Float32).toint()) + ((32 * q) << 16)
        is_up = (lane % 32) >= 16
        cl = 16 * q + (lane % 16)            # intermediate column within the tile
        seg = Int32(0)
        # the end part's preload: once buffer (nseg - 1) % 2 is drained (top of segment nseg - 2), and never before our
        # own start part (segment 0) is published -- a CTA waiting for its partner before publishing would chain them
        klo_first, khi_first = _seg(u0, u1, t_first)
        pre_at = cutlass.max(nseg - 2, Int32(khi_first < KC1))
        for t in cutlass.range(t_first, t_last + 1, unroll=1):
            if end_part:
                if seg == pre_at:
                    # -------- preload: the partner's (CTA bidx + 1) start-part accumulator of tile t_last -> TMEM
                    if e == 0:
                        ready = fc.ld_acquire_gpu(mFlags.iterator + (fc.P1_FLAGS + t_last) * FLAG_STRIDE)
                        while ready == Int32(0):
                            ready = fc.ld_acquire_gpu(mFlags.iterator + (fc.P1_FLAGS + t_last) * FLAG_STRIDE)
                        _stamp(mSt, bidx, 7)
                    epi_bar.arrive_and_wait()
                    psrc = mWs.iterator + t_last * (128 * fc.NTMAX)
                    paddr = acc_base + ((nseg - 1) % 2) * NT
                    fc.preload_acc(paddr, psrc, r, pbase, P0, NP)
                    fc.tc_fence_before()
                    cute.arch.mbarrier_arrive(pre_full)
            klo, khi = _seg(u0, u1, t)
            a = seg % 2
            fc.wait_bar(acc_full + a, (seg // 2) & 1)
            fc.tc_fence_after()
            taddr = acc_base + a * NT
            if khi < KC1:
                # -------- start part of tile t: FP32 accumulator -> workspace [NT / 4][128][4], then the tile's flag
                wsp = mWs.iterator + t * (128 * fc.NTMAX)
                fc.publish_acc(taddr, wsp, r, pbase, P0, NP)
                fc.tc_fence_before()
                cute.arch.mbarrier_arrive(acc_empty + a)
                epi_bar.arrive_and_wait()
                if e == 0:
                    fc.st_release_gpu(mFlags.iterator + (fc.P1_FLAGS + t) * FLAG_STRIDE, Int32(1))
                    _stamp(mSt, bidx, 11)
            else:
                # -------- whole tile / end part: SwiGLU + requant -> act_q[:, 64 t : 64 t + 64]
                for pp in cutlass.range_constexpr(P0):
                    p = pbase + pp
                    if p < NP:
                        v = fc.tmem_ld16(taddr + 16 * p)
                        vals = [v[x] for x in range(16)]
                        if cutlass.const_expr(fc.DUMP):
                            for x in cutlass.range_constexpr(16):
                                if 16 * p + x < M:
                                    fc.st_global_bf16(mDbg.iterator + ((16 * p + x) * (2 * INTER) + Int32(is_up) * INTER
                                                                       + t * 64 + cl), vals[x] * sc1)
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
                fc.tc_fence_before()
                cute.arch.mbarrier_arrive(acc_empty + a)
                epi_bar.arrive_and_wait()
                if e == 0:
                    _stamp(mSt, bidx, 9)
                # [M x 64] act_q block -> act_q[:, 64 t : 64 t + 64]
                for vv in cutlass.range(e, M * 4, EPI, unroll=1):
                    row = vv // 4
                    part = vv % 4
                    w0, w1, w2, w3 = fc.ld_shared_v4((sAct + row * 64 + part * 16).align(16))
                    fc.st_global_v4((mAq.iterator + (row * INTER + t * 64 + part * 16)).align(16), w0, w1, w2, w3)
                fc.fence_proxy_async_global()
                epi_bar.arrive_and_wait()
                if e == 0:
                    _stamp(mSt, bidx, 10)
            seg += 1
        if e == 0:
            _stamp(mSt, bidx, 6)
        tmem_free_bar.arrive()


@cute.jit
def gu_host(mW1: cute.Tensor, mXqT: cute.Tensor, mPre: cute.Tensor, mXq: cute.Tensor, mAq: cute.Tensor,
            mWs: cute.Tensor, mFlags: cute.Tensor, mSt: cute.Tensor, mDbg: cute.Tensor, mS1i: cute.Tensor,
            mS1w: cute.Tensor, mS2i: cute.Tensor, M: cutlass.Constexpr, G: cutlass.Constexpr, stream: cuda.CUstream):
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
    tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(op, w1v, cute.slice_(a_layout, (None, None, None, 0)),
                                                         (128, NT, TK), tiled_mma, (1, 1, 1, 1))
    tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(op, mXqT, cute.slice_(b_layout, (None, None, None, 0)),
                                                         (128, NT, TK), tiled_mma, (1, 1, 1, 1))
    gu_kernel(mS1i, mS1w, mS2i, mPre, mXq, mAq, mWs, mFlags, mSt, mDbg, tiled_mma, tma_atom_a, tma_a, a_layout,
              tma_atom_b, tma_b, b_layout, M, NT, G, SW, SB).launch(grid=(G, 1, 1), block=(THREADS, 1, 1),
                                                                    stream=stream, use_pdl=PDL)


_COMPILED = {}


def launch(st, pre, gate_up_weight, gate_up_weight_scale, gate_up_input_scale, down_input_scale, G):
    M = pre.shape[0]
    assert U1 // G >= KC1, "a tile may be split between two CTAs at most"
    stream = cuda.CUstream(torch.cuda.current_stream(pre.device).cuda_stream)
    xq8 = st.xq.view(torch.float8_e4m3fn)[:M]
    args = (fc.t(gate_up_weight), fc.t(xq8), fc.t(pre.view(-1), align=32), fc.t(st.xq.view(-1), align=32),
            fc.t(st.aq.view(-1), align=32), fc.t(st.ws1.view(-1)), fc.t(st.flags), fc.t(st.stamps[0]),
            fc.t(st.dbg.view(-1)), fc.t(gate_up_input_scale), fc.t(gate_up_weight_scale), fc.t(down_input_scale))
    key = (pre.device.index, M, G)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(gu_host, *args, M, G, stream)
        _COMPILED[key] = fn
    fn(*args, stream)
