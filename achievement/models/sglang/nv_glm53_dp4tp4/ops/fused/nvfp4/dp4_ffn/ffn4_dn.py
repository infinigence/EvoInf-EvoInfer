"""Kernel DN: hidden [M, 6144] = bf16((act_q @ Wd^T) s2_in s2_w), act_q the E4M3 [M, 12288] kernel GU wrote.

Persistent, one CTA per SM, stream-K over the 48 x 96 (tile of 128 output columns, k-chunk) units: CTA c streams units
[c U / G, (c + 1) U / G) (U = 4608), at most two tile segments.  Every segment's fp32 partial goes to its workspace
slot and counts in the tile's counter (phase A, for all of a CTA's segments before any wait: no wait chains); then
(phase B) the n CTAs of a tile each reduce every n-th 16-token piece of it once the counter reached n: slots summed
in CTA order (deterministic), scaled, rounded to BF16 and written to the tile's 128 columns of hidden.

The W2 ring starts filling before griddepcontrol.wait (the weights stream in while kernel GU drains); after the wait
the B producer TMA-loads act_q chunks [NT x 128] (rows >= M out of bounds: zero) and CTA 0 clears GU's flags for the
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
from cutlass import Boolean, Float8E4M3FN, Float32, Int8, Int32, Int64, Uint32
from cutlass.cute.nvgpu import cpasync, tcgen05

try:
    from . import ffn4_common as fc
    from .ffn4_common import HID, INTER, TK, KC2, T2, W_STAGE, FLAG_STRIDE
except ImportError:
    from . import ffn4_common as fc
    from .ffn4_common import HID, INTER, TK, KC2, T2, W_STAGE, FLAG_STRIDE

U2 = T2 * KC2               # 4608 units
W_WARP = 0
B_WARP = 1
MMA_WARP = 2
EPI_WARP0 = 4
THREADS = 8 * 32
SWMAX = 16
SBMAX = 8
MAXSEG = 5                  # CTAs (segments) per tile at most (96 units over ranges of >= 31)
PDL = os.environ.get("FFN_PDL", "1") == "1"
STAMPS = os.environ.get("FFN_STAMPS", "0") == "1"   # per-CTA globaltimer stamps (profiling)
NSTAMP = 16


def plan(nt):
    sb = int(os.environ.get("FFN_DN_SB", "0")) or (3 if nt <= 128 else 2)
    rest = fc.SMEM_LIMIT - 4096 - sb * nt * TK
    sw = min(SWMAX, rest // W_STAGE)
    # phase B reuses the W ring for up to (NT / 16 + MAXSEG - 1) slot pieces of 8 KB
    assert (nt // 16 + MAXSEG - 1) * 8192 <= sw * W_STAGE, (nt, sw)
    return sw, sb


@cute.jit
def _stamp(mSt: cute.Tensor, bidx: Int32, i: cutlass.Constexpr):
    if cutlass.const_expr(STAMPS):
        mSt[bidx * NSTAMP + i] = cute.arch.globaltimer()


@cute.struct
class Storage:
    w_full: cute.struct.MemRange[Int64, SWMAX]
    w_empty: cute.struct.MemRange[Int64, SWMAX]
    b_full: cute.struct.MemRange[Int64, SBMAX]
    b_empty: cute.struct.MemRange[Int64, SBMAX]
    acc_full: cute.struct.MemRange[Int64, 2]
    acc_empty: cute.struct.MemRange[Int64, 2]
    red_full: cute.struct.MemRange[Int64, 2]
    tmem_holding: cute.struct.MemRange[Int32, 1]


@cute.jit
def _cta_of(x: Int32, G: cutlass.Constexpr) -> Int32:
    """The CTA whose unit range holds unit x."""
    return ((x + 1) * G - 1) // U2


@cute.kernel
def dn_kernel(
    mS2i: cute.Tensor,
    mS2w: cute.Tensor,
    mOut: cute.Tensor,
    mWs: cute.Tensor,
    mFlags: cute.Tensor,
    mSt: cute.Tensor,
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
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()

    smem = utils.SmemAllocator()
    storage = smem.allocate(Storage)
    sW = smem.allocate_array(Int8, SW * W_STAGE, byte_alignment=1024)
    sBr = smem.allocate_array(Int8, SB * BSTAGE, byte_alignment=1024)
    sAt = cute.make_tensor(cute.recast_ptr(sW, a_layout.inner, dtype=Float8E4M3FN), a_layout.outer)
    sBt = cute.make_tensor(cute.recast_ptr(sBr, b_layout.inner, dtype=Float8E4M3FN), b_layout.outer)
    w_full = storage.w_full.data_ptr()
    w_empty = storage.w_empty.data_ptr()
    b_full = storage.b_full.data_ptr()
    b_empty = storage.b_empty.data_ptr()
    acc_full = storage.acc_full.data_ptr()
    acc_empty = storage.acc_empty.data_ptr()
    red_full = storage.red_full.data_ptr()

    gA = cute.local_tile(mA, (128, TK), (None, None))
    tCgA = tiled_mma.get_slice(0).partition_A(gA)
    tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sAt, 0, 3),
                                       cute.group_modes(tCgA, 0, 3))
    gB = cute.local_tile(mB, (NT, TK), (None, None))
    tCgB = tiled_mma.get_slice(0).partition_B(gB)
    tBsB, tBgB = cpasync.tma_partition(tma_atom_b, 0, cute.make_layout(1), cute.group_modes(sBt, 0, 3),
                                       cute.group_modes(tCgB, 0, 3))

    u0 = (bidx * U2) // G
    u1 = ((bidx + 1) * U2) // G
    nu = u1 - u0
    t_first = u0 // KC2
    t_last = (u1 - 1) // KC2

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
                cute.arch.mbarrier_init(acc_empty + i, 128)
                cute.arch.mbarrier_init(red_full + i, 1)
        cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=128 + 32)
    epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
    tmem_free_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=128 + 32)
    tmem = utils.TmemAllocator(storage.tmem_holding.data_ptr(), barrier_for_retrieve=tmem_bar,
                               allocator_warp_id=MMA_WARP)

    # ================================================================== W producer (starts before the gdc wait)
    if warp_idx == W_WARP:
        if cute.arch.lane_idx() == 0:
            _stamp(mSt, bidx, 0)
        pol = fc.l2_evict_first()
        for i in cutlass.range(nu, unroll=1):
            u = u0 + i
            s = i % SW
            if i >= SW:
                fc.wait_bar(w_empty + s, ((i // SW) - 1) & 1)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(w_full + s, W_STAGE)
            cute.copy(tma_atom_a, tAgA[(None, u // KC2, u % KC2)], tAsA[(None, s)], tma_bar_ptr=w_full + s,
                      cache_policy=pol)
        if cute.arch.lane_idx() == 0:
            _stamp(mSt, bidx, 1)

    # ================================================================== B producer (act_q, after the gdc wait)
    if warp_idx == B_WARP:
        cpasync.prefetch_descriptor(tma_atom_b)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        for i in cutlass.range(nu, unroll=1):
            u = u0 + i
            s = i % SB
            if i >= SB:
                fc.wait_bar(b_empty + s, ((i // SB) - 1) & 1)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(b_full + s, BSTAGE)
            cute.copy(tma_atom_b, tBgB[(None, 0, u % KC2)], tBsB[(None, s)], tma_bar_ptr=b_full + s)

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
            ka = cutlass.max(u0 - t * KC2, Int32(0))
            kb = cutlass.min(u1 - t * KC2, Int32(KC2))
            a = seg % 2
            if seg >= 2:
                fc.wait_bar(acc_empty + a, ((seg // 2) - 1) & 1)
                fc.tc_fence_after()
            acc_addr = t0 + a * NT
            for k in cutlass.range(ka, kb, unroll=1):
                s = i % SW
                sb = i % SB
                fc.wait_bar(w_full + s, (i // SW) & 1)
                fc.wait_bar(b_full + sb, (i // SB) & 1)
                fc.tc_fence_after()
                if cutlass.const_expr(STAMPS):
                    if i == 0:
                        if cute.arch.lane_idx() == 0:
                            _stamp(mSt, bidx, 4)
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
        if cute.arch.lane_idx() == 0:
            _stamp(mSt, bidx, 5)
        tmem_free_bar.arrive_and_wait()
        tmem.free(acc_base)

    # ================================================================== epilogue warps 4..7
    if warp_idx >= EPI_WARP0:
        e = tidx - EPI_WARP0 * 32
        q = warp_idx - EPI_WARP0
        s2i = mS2i[0]
        s2w = mS2w[0]
        sc2 = s2i * s2w
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        if e == 0:
            _stamp(mSt, bidx, 2)
        if bidx == 0:
            # kernel GU of this call is complete: clear its X_q counters and split-tile flags for the next call
            for j in cutlass.range_constexpr((fc.KC1 + fc.T1 + 127) // 128):
                f = e + 128 * j
                if f < fc.KC1 + fc.T1:
                    fc.st_global_b32(mFlags.iterator + f * FLAG_STRIDE, Int32(0))
        tmem_bar.arrive_and_wait()
        acc_base = Int32(tmem.retrieve_ptr(Float32).toint()) + ((32 * q) << 16)
        # ---- phase A: every segment's fp32 partial -> its slot, then the tile's counter (release)
        seg = Int32(0)
        for t in cutlass.range(t_first, t_last + 1, unroll=1):
            a = seg % 2
            fc.wait_bar(acc_full + a, (seg // 2) & 1)
            fc.tc_fence_after()
            taddr = acc_base + a * NT
            wsp = mWs.iterator + (2 * bidx + seg) * (128 * fc.NTMAX)
            fc.publish_acc(taddr, wsp, e, Int32(0), NT // 16, NT // 16)
            fc.tc_fence_before()
            cute.arch.mbarrier_arrive(acc_empty + a)
            epi_bar.arrive_and_wait()
            if e == 0:
                fc.red_release_gpu_add(mFlags.iterator + (fc.D_CNT + t) * FLAG_STRIDE, Int32(1))
                _stamp(mSt, bidx, 8 + seg)
            seg += 1
        # ---- phase B: once all of a tile's partials are in, contributor j of its n reduces the token pieces p with
        # p % n == j: each slot's pieces are bulk-copied into the (idle by now: every MMA is done) W ring, all in
        # flight at once, then summed in CTA order (deterministic), scaled, rounded to BF16 and stored to hidden.
        # Ring layout: [MAXP pieces of this CTA][n slots][8 KB].
        MAXP = (NT // 16 + 1) // 2           # pieces per contributor at most (n >= 2)
        rb = Int32(0)
        for t in cutlass.range(t_first, t_last + 1, unroll=1):
            c_first = _cta_of(t * KC2, G)
            c_last = _cta_of(t * KC2 + KC2 - 1, G)
            n = c_last - c_first + 1
            jme = bidx - c_first
            npc = (NT // 16 - jme + n - 1) // n      # pieces of this contributor
            if e == 0:
                got = fc.ld_acquire_gpu(mFlags.iterator + (fc.D_CNT + t) * FLAG_STRIDE)
                while got < n:
                    got = fc.ld_acquire_gpu(mFlags.iterator + (fc.D_CNT + t) * FLAG_STRIDE)
                _stamp(mSt, bidx, 10 + t - t_first)
                cute.arch.mbarrier_arrive_and_expect_tx(red_full + rb, npc * n * 8192)
                for ip in cutlass.range(npc, unroll=1):
                    p = jme + ip * n
                    for jc in cutlass.range(n, unroll=1):
                        c = c_first + jc
                        slot = 2 * c + (t - (c * U2 // G) // KC2)
                        fc.bulk_g2s(sW + (ip * n + jc) * 8192,
                                    (mWs.iterator + slot * (128 * fc.NTMAX) + p * 2048).align(16), Int32(8192),
                                    red_full + rb)
            fc.wait_bar(red_full + rb, Int32(0))
            for ip in cutlass.range_constexpr(MAXP):
                if ip < npc:
                    p = jme + ip * n
                    acc = [Float32(0.0)] * 16
                    for jc in cutlass.range_constexpr(MAXSEG):
                        live = jc < n
                        for j in cutlass.range_constexpr(4):
                            w = fc.ld_shared_v4f_pred((sW + (ip * n + jc) * 8192 + (j * 128 + e) * 16).align(16), live)
                            for x in cutlass.range_constexpr(4):
                                acc[4 * j + x] = acc[4 * j + x] + w[x]
                    for x in cutlass.range_constexpr(16):
                        tok = 16 * p + x
                        if tok < M:
                            fc.st_global_bf16(mOut.iterator + (tok * HID + t * 128 + e), acc[x] * sc2)
            # the ring region is reused by the next tile's copies only after every thread is done reading it
            epi_bar.arrive_and_wait()
            rb = rb + 1
        if e == 0:
            _stamp(mSt, bidx, 6)
        tmem_free_bar.arrive()


@cute.jit
def dn_host(mW2: cute.Tensor, mAqT: cute.Tensor, mOut: cute.Tensor, mWs: cute.Tensor, mFlags: cute.Tensor,
            mSt: cute.Tensor, mS2i: cute.Tensor, mS2w: cute.Tensor, M: cutlass.Constexpr, G: cutlass.Constexpr, stream: cuda.CUstream):
    NT = fc.nt_of(M)
    SW, SB = plan(NT)
    tiled_mma = sm100_utils.make_trivial_tiled_mma(Float8E4M3FN, Float8E4M3FN, tcgen05.OperandMajorMode.K,
                                                   tcgen05.OperandMajorMode.K, Float32, tcgen05.CtaGroup.ONE,
                                                   (128, NT))
    a_layout = sm100_utils.make_smem_layout_a(tiled_mma, (128, NT, TK), Float8E4M3FN, SW)
    b_layout = sm100_utils.make_smem_layout_b(tiled_mma, (128, NT, TK), Float8E4M3FN, SB)
    op = cpasync.CopyBulkTensorTileG2SOp()
    tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(op, mW2, cute.slice_(a_layout, (None, None, None, 0)),
                                                         (128, NT, TK), tiled_mma, (1, 1, 1, 1))
    tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(op, mAqT, cute.slice_(b_layout, (None, None, None, 0)),
                                                         (128, NT, TK), tiled_mma, (1, 1, 1, 1))
    dn_kernel(mS2i, mS2w, mOut, mWs, mFlags, mSt, tiled_mma, tma_atom_a, tma_a, a_layout, tma_atom_b, tma_b, b_layout,
              M, NT, G, SW, SB).launch(grid=(G, 1, 1), block=(THREADS, 1, 1), stream=stream, use_pdl=PDL)


_COMPILED = {}


def launch(st, down_weight, down_weight_scale, down_input_scale, hidden, G):
    M = hidden.shape[0]
    stream = cuda.CUstream(torch.cuda.current_stream(hidden.device).cuda_stream)
    aq8 = st.aq.view(torch.float8_e4m3fn)[:M]
    args = (fc.t(down_weight), fc.t(aq8), fc.t(hidden.view(-1)), fc.t(st.ws2.view(-1)), fc.t(st.flags),
            fc.t(st.stamps[1]), fc.t(down_input_scale), fc.t(down_weight_scale))
    key = (hidden.device.index, M, G)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(dn_host, *args, M, G, stream)
        _COMPILED[key] = fn
    fn(*args, stream)
