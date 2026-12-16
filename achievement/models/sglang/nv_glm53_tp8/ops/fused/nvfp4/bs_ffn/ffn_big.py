"""GLM-5.3-NVFP4 TP8 dense FFN for verify widths M = 17..100 (NT = M rounded up to 16 <= 112 tokens as MMA N),
one fused clustered CuTe-DSL kernel per call, programmatic dependent launch.

    projected = bf16((e4m3(pre / s1_in) @ Wgu^T) * s1_in * s1_w)     # [M, 3072]
    act       = bf16(silu(projected[:, :1536]) * projected[:, 1536:])
    hidden    = bf16((e4m3(act / s2_in) @ Wd^T) * s2_in * s2_w)      # [M, 6144]

Grid = 12 clusters x 8 CTAs (ffn_fp8's decomposition).  Cluster c owns intermediate columns [128c, +128); CTA rank r
streams the 128-row W1 tile (gate rows for r < 4, up rows for r >= 4) over K range [1536 (r % 4), +1536) -- 12 chunks of
16 KB, all issued at kernel entry, BEFORE griddepcontrol.wait, so the tile streams in while the previous launch drains.

* X quantization is done once for the whole grid: CTA b quantizes a [M x 64] column slice of `pre` into the global
  X_q scratch and counts it in xq_cnt[chunk] (release); the B-producer warp of every CTA waits for each of its 12
  [NT x 128] X_q chunks (acquire, then a proxy fence) and TMA-loads it into a 2-stage B ring.
* tcgen05 MMA 128 x NT x 32 (W1 tile as A, tokens as N) into a TMEM accumulator.
* split-K reduce-scatter in the cluster through DSMEM: every CTA, once its MMAs completed, tells all peers its freed
  ring stages 6..11 may be written (remote mbarrier arrive), stages its outgoing [M x 16] fp32 slices and bulk-copies
  them into the peers' receive slots (mbarrier complete_tx).  CTA r finishes columns [128c + 16r, +16): sums gate / up
  over the 4 K-splits in a fixed order, scales, rounds to BF16 like the GEMM output, SwiGLU, requantizes to E4M3, writes
  its [M x 16 B] act_q block and counts it in act_cnt[c].
* down projection: the W2 tile of the CTA (64 output columns x 1536 K = 12 chunks of 8 KB) is prefetched into the ring
  stages 0..5 that phase 1 has consumed; the B producer TMA-loads the 12 act_q chunks [NT x 128] as their counters reach
  8; MMA 64 x NT x 32; the epilogue writes the CTA's 64 columns of `hidden`.

Counters are double-buffered by the call parity (host counter, frozen in a CUDA graph); every call zeroes the other
parity's counters after griddepcontrol.wait, rearm() zeroes both (once per forward).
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
from cutlass.cute.runtime import from_dlpack

HID = 6144
INTER = 1536
TK = 128
CLUSTER = 8
NCL = INTER // 128          # 12 clusters
GRID = NCL * CLUSTER        # 96 CTAs
KC1 = (HID // 4) // TK      # 12 phase-1 k-chunks per CTA
KC2 = INTER // TK           # 12 phase-2 k-chunks
STAGES = 12                 # max weight-ring depth (16 KB stages)
STAGE_BYTES = 128 * TK
A2_CHUNK_BYTES = 64 * TK    # 8 KB
SBMAX = 12                  # B-operand ring stages ([NT x 128] each), right after the weight ring in SMEM
B_RING_BUDGET = 57344       # bytes of SMEM for the B ring
NTMAX = 112
XCH_STAGE0 = 6              # exchange buffers start at ring stage 6 (free once phase 1 is done)
SMEM_LIMIT = 232448
SMEM_MISC = 4096            # barriers, publish staging, alignment


def b_stages(nt):
    """B-ring depth for NT tokens (even, so that the two B producer warps own alternate stages)."""
    return min(SBMAX, (B_RING_BUDGET // (nt * TK)) // 2 * 2)


def ring_stages(nt):
    """Weight-ring depth for NT tokens: as many 16 KB stages as fit next to the B ring (<= 12, the W1 tile).
    W1 chunks beyond it are loaded into the stages the first MMAs free."""
    return min(STAGES, (SMEM_LIMIT - b_stages(nt) * nt * TK - SMEM_MISC) // STAGE_BYTES)
NCNT = 64                   # counters per parity: 48 X_q chunks, 12 act_q chunks
ACT_CNT0 = 48

EPI_WARPS = 4
WPROD_WARP = 4
BPROD_WARP = 5             # B producer for even chunks; BPROD_WARP2 for odd chunks
MMA_WARP = 6
BPROD_WARP2 = 7
THREADS = 8 * 32

PDL = os.environ.get("FFN_PDL", "1") == "1"
# experiments: issue the W1 TMAs only after this CTA's pre loads have returned (do LSU loads queue behind the TMA
# flood?); drop the producer-side proxy fence of the X_q / act publishes
W1_DEFER = os.environ.get("FFN_W1_DEFER", "0") == "1"
PUB_FENCE = os.environ.get("FFN_PUB_FENCE", "1") == "1"
STAMPS = os.environ.get("FFN_STAMPS", "0") == "1"   # profiling: per-CTA globaltimer stamps into mStamp[bidx * 32 + i]
NSTAMP = 64
LOG2E = 1.4426950408889634
UMMA_DESC_SW128_HI32 = 0x40004040  # SBO = 1024 B, version 1, SWIZZLE_128B (K-major tiles)


def _idesc(m, n):
    """tcgen05 instruction descriptor: kind::f8f6f4, E4M3 x E4M3 -> F32, both K-major, M x N."""
    return 0x10 | ((n >> 3) << 17) | ((m >> 4) << 24)


@cute.struct
class SharedStorage:
    full_w: cute.struct.MemRange[Int64, STAGES]
    empty_w: cute.struct.MemRange[Int64, STAGES]
    bfull: cute.struct.MemRange[Int64, SBMAX]
    bempty: cute.struct.MemRange[Int64, SBMAX]
    acc1_full: cute.struct.MemRange[Int64, 1]
    acc2_full: cute.struct.MemRange[Int64, 1]
    xchg_full: cute.struct.MemRange[Int64, 1]
    rdy: cute.struct.MemRange[Int64, 1]
    tmem_holding: cute.struct.MemRange[Int32, 1]


# ----------------------------------------------------------------------------------------------- PTX helpers
@cute.jit
def _umma_desc_lo(smem_addr: Int32) -> Int32:
    return (smem_addr >> Int32(4)) & Int32(0x3FFF)


@cute.jit
def _umma_f8(tmem_addr: Int32, a_lo: Int32, b_lo: Int32, idesc: Int32, accumulate: Int32):
    """tcgen05.mma.cta_group::1.kind::f8f6f4 D[tmem] (+)= A * B from low descriptor words (run under elect_one)."""
    cute.arch.inline_ptx(
        "{\n.reg .pred p;\n.reg .b64 da, db;\nsetp.ne.b32 p, {$r4}, 0;\n"
        "mov.b64 da, {{$r1}, {$r5}};\nmov.b64 db, {{$r2}, {$r5}};\n"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [{$r0}], da, db, {$r3}, p;\n}",
        read_only_args=[tmem_addr, a_lo, b_lo, idesc, accumulate, Int32(UMMA_DESC_SW128_HI32)],
    )


@cute.jit
def _wait(bar: cute.Pointer, phase: Int32):
    done = cute.arch.mbarrier_try_wait(bar, phase)
    while not done:
        done = cute.arch.mbarrier_try_wait(bar, phase)


@cute.jit
def _ld_acquire_gpu(gptr: cute.Pointer) -> Int32:
    return cute.arch.inline_ptx("ld.acquire.gpu.global.b32 {$w0}, [{$r0}];", write_only_types=[Int32],
                                read_only_args=[gptr.toint()])


@cute.jit
def _red_release_gpu_add(gptr: cute.Pointer, v: Int32):
    cute.arch.inline_ptx("red.release.gpu.global.add.s32 [{$r0}], {$r1};", read_only_args=[gptr.toint(), v])


@cute.jit
def _fence_proxy_async_global():
    cute.arch.inline_ptx("fence.proxy.async.global;")


@cute.jit
def _st_global_b32(gptr: cute.Pointer, v: Int32):
    cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};", read_only_args=[gptr.toint(), v])


@cute.jit
def _ld_global_v4(gptr: cute.Pointer):
    return cute.arch.inline_ptx(
        "ld.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Uint32, Uint32, Uint32, Uint32], read_only_args=[gptr.toint()])


@cute.jit
def _st_global_v2(gptr: cute.Pointer, w0: Uint32, w1: Uint32):
    cute.arch.inline_ptx("st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[gptr.toint(), w0, w1])


@cute.jit
def _st_global_v4(gptr: cute.Pointer, w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
    cute.arch.inline_ptx("st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                         read_only_args=[gptr.toint(), w0, w1, w2, w3])


@cute.jit
def _ld_shared_v4(sptr: cute.Pointer):
    return cute.arch.inline_ptx(
        "ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Uint32, Uint32, Uint32, Uint32], read_only_args=[sptr.toint()])


@cute.jit
def _bulk_s2s_cluster(sdst_local: cute.Pointer, ssrc: cute.Pointer, nbytes: Int32, peer: Int32,
                      mbar_local: cute.Pointer):
    """Bulk copy our SMEM `ssrc` -> `peer`'s SMEM at the offset of `sdst_local`, completing on peer's `mbar_local`."""
    dptr = cute.arch.map_dsmem_ptr(sdst_local, peer)
    mptr = cute.arch.map_dsmem_ptr(mbar_local, peer)
    cute.arch.inline_ptx(
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",
        read_only_args=[dptr.toint(), ssrc.toint(), nbytes, mptr.toint()],
    )


@cute.jit
def _remote_arrive(mbar_local: cute.Pointer, peer: Int32):
    mptr = cute.arch.map_dsmem_ptr(mbar_local, peer)
    cute.arch.inline_ptx("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [{$r0}];",
                         read_only_args=[mptr.toint()])


@cute.jit
def _wait_cluster_acquire(bar: cute.Pointer, phase: Int32):
    done = cute.arch.inline_ptx(
        "{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [{$r0}], {$r1};\n"
        "selp.u32 {$w0}, 1, 0, p;\n}", write_only_types=[Int32], read_only_args=[bar.toint(), phase])
    while done == Int32(0):
        done = cute.arch.inline_ptx(
            "{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [{$r0}], {$r1};\n"
            "selp.u32 {$w0}, 1, 0, p;\n}", write_only_types=[Int32], read_only_args=[bar.toint(), phase])


@cute.jit
def _u2f(w: Uint32) -> Float32:
    return cute.arch.inline_ptx("mov.b32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[w])


@cute.jit
def _bf16_round(x: Float32) -> Float32:
    """x rounded to BF16 (round to nearest even), returned as f32."""
    return cute.arch.inline_ptx(
        "{\n.reg .b16 h, z;\nmov.b16 z, 0;\ncvt.rn.bf16.f32 h, {$r0};\nmov.b32 {$w0}, {z, h};\n}",
        write_only_types=[Float32], read_only_args=[x])


@cute.jit
def _st_shared_b32(sptr: cute.Pointer, v: Uint32):
    cute.arch.inline_ptx("st.shared.b32 [{$r0}], {$r1};", read_only_args=[sptr.toint(), v])


@cute.jit
def _rcp_approx(x: Float32) -> Float32:
    return cute.arch.inline_ptx("rcp.approx.ftz.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x])


@cute.jit
def _cvt_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32) -> Uint32:
    """Four floats -> four E4M3 bytes (round to nearest even, saturate to +-448), byte 0 = a."""
    return cute.arch.inline_ptx(
        "{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0};\n"
        "cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2};\nmov.b32 {$w0}, {lo, hi};\n}",
        write_only_types=[Uint32], read_only_args=[a, b, c, d])


@cute.jit
def _bf16x2_to_f32(w: Uint32):
    lo = cute.arch.inline_ptx("shl.b32 {$w0}, {$r0}, 16;", write_only_types=[Float32], read_only_args=[w])
    hi = cute.arch.inline_ptx("and.b32 {$w0}, {$r0}, 0xffff0000;", write_only_types=[Float32], read_only_args=[w])
    return lo, hi


@cute.jit
def _stamp(mStamp: cute.Tensor, bidx: Int32, i: cutlass.Constexpr):
    if cutlass.const_expr(STAMPS):
        mStamp[bidx * NSTAMP + i] = cute.arch.globaltimer()


# ----------------------------------------------------------------------------------------------- kernel
@cute.kernel
def ffn_big_kernel(
    mS1i: cute.Tensor,
    mS1w: cute.Tensor,
    mS2i: cute.Tensor,
    mS2w: cute.Tensor,
    parity: Int32,
    mPre: cute.Tensor,
    mXq: cute.Tensor,
    mAq: cute.Tensor,
    mCnt: cute.Tensor,
    mOut: cute.Tensor,
    mStamp: cute.Tensor,
    tiled_mma1: cute.TiledMma,
    tiled_mma2: cute.TiledMma,
    tma_atom_a1: cute.CopyAtom,
    mA1: cute.Tensor,
    tma_atom_a2: cute.CopyAtom,
    mA2: cute.Tensor,
    tma_atom_b1: cute.CopyAtom,
    mB1: cute.Tensor,
    tma_atom_b2: cute.CopyAtom,
    mB2: cute.Tensor,
    a1_layout: cute.ComposedLayout,
    a2_layout: cute.ComposedLayout,
    b1_layout: cute.ComposedLayout,
    b2_layout: cute.ComposedLayout,
    M: cutlass.Constexpr,
    NT: cutlass.Constexpr,
):
    BSTAGE = NT * TK
    NSTG = ring_stages(NT)
    SB = b_stages(NT)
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
    cl = bidx // CLUSTER
    part = rank // 4
    ks = rank % 4
    m_tile1 = cl + NCL * part           # 128-row tile of gate_up_weight
    m_tile2 = cl * CLUSTER + rank       # 64-row tile of down_weight
    cnt = mCnt.iterator + parity * NCNT
    cnt_other = mCnt.iterator + (1 - parity) * NCNT

    # ------------------------------------------------------------------ shared memory
    smem = utils.SmemAllocator()
    storage = smem.allocate(SharedStorage)
    sRing = smem.allocate_array(Int8, NSTG * STAGE_BYTES + SB * BSTAGE, byte_alignment=1024)
    sBr = sRing + NSTG * STAGE_BYTES   # B ring, contiguous with the weight ring
    sPub = smem.allocate_array(Int8, M * 16, byte_alignment=16)
    sA1 = cute.make_tensor(cute.recast_ptr(sRing, a1_layout.inner, dtype=Float8E4M3FN), a1_layout.outer)
    sA2 = cute.make_tensor(cute.recast_ptr(sRing, a2_layout.inner, dtype=Float8E4M3FN), a2_layout.outer)
    sB1 = cute.make_tensor(cute.recast_ptr(sBr, b1_layout.inner, dtype=Float8E4M3FN), b1_layout.outer)
    sB2 = cute.make_tensor(cute.recast_ptr(sBr, b2_layout.inner, dtype=Float8E4M3FN), b2_layout.outer)
    # exchange buffers, free once phase 1 is done: out [7 dest][M][16] f32 from ring stage 6 (never reused in phase
    # 2, so our outgoing bulk copies may still read it), recv [8 src][M][16] f32 right after it (may extend into the B
    # ring: phase-2 B loads wait until the SwiGLU has read it)
    sOut = cute.recast_ptr(sRing + XCH_STAGE0 * STAGE_BYTES, dtype=Float32)
    sRecv = cute.recast_ptr(sRing + (XCH_STAGE0 * STAGE_BYTES + 7 * M * 64), dtype=Float32)
    sRecvT = cute.make_tensor(sRecv, cute.make_layout(8 * M * 16))
    sOutT = cute.make_tensor(sOut, cute.make_layout(7 * M * 16))

    full_w = storage.full_w.data_ptr()
    empty_w = storage.empty_w.data_ptr()
    bfull = storage.bfull.data_ptr()
    bempty = storage.bempty.data_ptr()
    acc1_full = storage.acc1_full.data_ptr()
    acc2_full = storage.acc2_full.data_ptr()
    xchg_full = storage.xchg_full.data_ptr()
    rdy = storage.rdy.data_ptr()

    # ------------------------------------------------------------------ TMA partitions
    gA1 = cute.local_tile(mA1, (128, TK), (None, None))
    tCgA1 = tiled_mma1.get_slice(0).partition_A(gA1)
    tAsA1, tAgA1 = cpasync.tma_partition(tma_atom_a1, 0, cute.make_layout(1), cute.group_modes(sA1, 0, 3),
                                         cute.group_modes(tCgA1, 0, 3))
    gA2 = cute.local_tile(mA2, (64, TK), (None, None))
    tCgA2 = tiled_mma2.get_slice(0).partition_A(gA2)
    tAsA2, tAgA2 = cpasync.tma_partition(tma_atom_a2, 0, cute.make_layout(1), cute.group_modes(sA2, 0, 3),
                                         cute.group_modes(tCgA2, 0, 3))
    gB1 = cute.local_tile(mB1, (NT, TK), (None, None))
    tCgB1 = tiled_mma1.get_slice(0).partition_B(gB1)
    tBsB1, tBgB1 = cpasync.tma_partition(tma_atom_b1, 0, cute.make_layout(1), cute.group_modes(sB1, 0, 3),
                                         cute.group_modes(tCgB1, 0, 3))
    gB2 = cute.local_tile(mB2, (NT, TK), (None, None))
    tCgB2 = tiled_mma2.get_slice(0).partition_B(gB2)
    tBsB2, tBgB2 = cpasync.tma_partition(tma_atom_b2, 0, cute.make_layout(1), cute.group_modes(sB2, 0, 3),
                                         cute.group_modes(tCgB2, 0, 3))

    # ------------------------------------------------------------------ barrier init
    if warp_idx == WPROD_WARP:
        cpasync.prefetch_descriptor(tma_atom_a1)
        cpasync.prefetch_descriptor(tma_atom_a2)
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_init(full_w + i, 1)
                cute.arch.mbarrier_init(empty_w + i, 1)
            for i in cutlass.range_constexpr(SB):
                cute.arch.mbarrier_init(bfull + i, 1)
                cute.arch.mbarrier_init(bempty + i, 1)
            cute.arch.mbarrier_init(acc1_full, 1)
            cute.arch.mbarrier_init(acc2_full, 1)
            cute.arch.mbarrier_init(xchg_full, 1)
            cute.arch.mbarrier_init(rdy, CLUSTER)
        cute.arch.mbarrier_init_fence()
    if warp_idx == BPROD_WARP or warp_idx == BPROD_WARP2:
        cpasync.prefetch_descriptor(tma_atom_b1)
        cpasync.prefetch_descriptor(tma_atom_b2)
    cute.arch.barrier()
    # every thread of the cluster arrives once: peers' barriers are initialized before any DSMEM traffic
    cute.arch.cluster_arrive_relaxed()

    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=EPI_WARPS * 32 + 32)
    tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=EPI_WARPS * 32 + 32)
    epi_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=EPI_WARPS * 32)
    xch_bar = pipeline.NamedBarrier(barrier_id=4, num_threads=EPI_WARPS * 32 + 64)
    defer_bar = pipeline.NamedBarrier(barrier_id=5, num_threads=EPI_WARPS * 32 + 32)
    tmem = utils.TmemAllocator(storage.tmem_holding.data_ptr(), barrier_for_retrieve=tmem_bar,
                               allocator_warp_id=MMA_WARP)
    acc1_fake = tiled_mma1.make_fragment_C(tiled_mma1.partition_shape_C((128, NT)))
    acc2_fake = tiled_mma2.make_fragment_C(tiled_mma2.partition_shape_C((64, NT)))

    # ================================================================== weight producer
    if warp_idx == WPROD_WARP:
        if cutlass.const_expr(W1_DEFER):
            defer_bar.arrive_and_wait()
        for kc in cutlass.range_constexpr(NSTG):
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(full_w + kc, STAGE_BYTES)
            cute.copy(tma_atom_a1, tAgA1[(None, m_tile1, ks * KC1 + kc)], tAsA1[(None, kc)], tma_bar_ptr=full_w + kc)
        if lane == 0:
            _stamp(mStamp, bidx, 1)
        # W1 chunks that did not fit: into the stages the first MMAs free
        for kc in cutlass.range_constexpr(NSTG, KC1):
            _wait(empty_w + (kc - NSTG), Int32(0))
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(full_w + (kc - NSTG), STAGE_BYTES)
            cute.copy(tma_atom_a1, tAgA1[(None, m_tile1, ks * KC1 + kc)], tAsA1[(None, kc - NSTG)],
                      tma_bar_ptr=full_w + (kc - NSTG))
        # W2 tile: 12 chunks of 8 KB, two per ring stage 0..5, as phase 1 frees them (stages that carried a late W1
        # chunk last)
        late = KC1 - NSTG
        for pi in cutlass.range_constexpr(KC2 // 2):
            p = (pi + late) % (KC2 // 2)
            _wait(empty_w + p, Int32(1 if p < late else 0))
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(full_w + p, STAGE_BYTES)
            cute.copy(tma_atom_a2, tAgA2[(None, m_tile2, 2 * p)], tAsA2[(None, 2 * p)], tma_bar_ptr=full_w + p)
            cute.copy(tma_atom_a2, tAgA2[(None, m_tile2, 2 * p + 1)], tAsA2[(None, 2 * p + 1)], tma_bar_ptr=full_w + p)
        if lane == 0:
            _stamp(mStamp, bidx, 2)

    # ================================================================== activation (B operand) producer
    if warp_idx == BPROD_WARP or warp_idx == BPROD_WARP2:
        bpar = Int32(warp_idx == BPROD_WARP2)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        if bidx == 0 and warp_idx == BPROD_WARP:
            # the other parity's counters belong to the next call; it waits for this launch to complete
            _st_global_b32(cnt_other + lane, Int32(0))
            _st_global_b32(cnt_other + 32 + lane, Int32(0))
        # lane l < 12 watches B1 chunk l's counter (phase 1) and then act chunk l's (phase 2); `ready` is the warp's
        # ballot of the lanes that have seen their counter
        my_target = Int32(2)
        my_off = ks * KC1 + lane
        if lane >= KC1:
            my_off = Int32(0)
            my_target = Int32(0)
        seen = Boolean(False)
        ready = Int32(0)
        for i in cutlass.range(bpar, KC1 + KC2, 2, unroll=1):
            s = i % SB
            if i == KC1 or i == KC1 + 1:
                my_target = Int32(CLUSTER)
                if lane < KC2:
                    my_off = Int32(ACT_CNT0) + lane
                seen = Boolean(False)
                ready = Int32(0)
            bit = Int32(1) << (i % KC1)
            while (ready & bit) == Int32(0):
                if not seen:
                    seen = _ld_acquire_gpu(cnt + my_off) >= my_target
                ready = Int32(cute.arch.vote_ballot_sync(seen))
            if cutlass.const_expr(STAMPS):
                if lane == 0:
                    if i == 0:
                        _stamp(mStamp, bidx, 5)
                    if i == KC1 - 1:
                        _stamp(mStamp, bidx, 6)
                    if i == KC1:
                        _stamp(mStamp, bidx, 13)
                    if i == KC1 + KC2 - 1:
                        _stamp(mStamp, bidx, 14)
            _fence_proxy_async_global()
            if i == KC1 or i == KC1 + 1:
                xch_bar.arrive_and_wait()   # the exchange receive buffer (overlapping the B ring) has been read
            if i >= SB:
                _wait(bempty + s, ((i // SB) - 1) & 1)
            if cutlass.const_expr(STAMPS):
                if lane == 0:
                    if i % 4 == 0:
                        mStamp[bidx * NSTAMP + 56 + i // 4] = cute.arch.globaltimer()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bfull + s, BSTAGE)
            if i < KC1:
                cute.copy(tma_atom_b1, tBgB1[(None, 0, ks * KC1 + i)], tBsB1[(None, s)], tma_bar_ptr=bfull + s)
            else:
                cute.copy(tma_atom_b2, tBgB2[(None, 0, i - KC1)], tBsB2[(None, s)], tma_bar_ptr=bfull + s)

    # ================================================================== MMA warp
    if warp_idx == MMA_WARP:
        tmem.allocate(256)
        tmem_bar.arrive()
        acc_base = tmem.retrieve_ptr(Float32)
        acc1_addr = Int32(acc_base.toint())
        acc2_addr = acc1_addr + Int32(128)
        a_lo0 = _umma_desc_lo(Int32(sRing.toint()))
        b_lo0 = _umma_desc_lo(Int32(sBr.toint()))
        for kc in cutlass.range(KC1, unroll=1):
            s = kc % SB
            ws = kc
            wph = Int32(0)
            if kc >= NSTG:
                ws = kc - NSTG
                wph = Int32(1)
            _wait(full_w + ws, wph)
            if cutlass.const_expr(STAMPS):
                if lane == 0:
                    if kc == 0:
                        _stamp(mStamp, bidx, 19)
                    if kc == KC1 - 1:
                        _stamp(mStamp, bidx, 20)
            _wait(bfull + s, (kc // SB) & 1)
            if cutlass.const_expr(STAMPS):
                if lane == 0:
                    if kc == 0:
                        _stamp(mStamp, bidx, 7)
                    mStamp[bidx * NSTAMP + 32 + kc] = cute.arch.globaltimer()
            a_lo = a_lo0 + ws * Int32(STAGE_BYTES // 16)
            b_lo = b_lo0 + s * Int32(BSTAGE // 16)
            with cute.arch.elect_one():
                for kb in cutlass.range_constexpr(4):
                    acc = Int32(1)
                    if kb == 0:
                        acc = Int32(kc != 0)
                    _umma_f8(acc1_addr, a_lo + Int32(2 * kb), b_lo + Int32(2 * kb), Int32(_idesc(128, NT)), acc)
            with cute.arch.elect_one():
                tcgen05.commit(empty_w + ws)
                tcgen05.commit(bempty + s)
        with cute.arch.elect_one():
            tcgen05.commit(acc1_full)
        if lane == 0:
            _stamp(mStamp, bidx, 8)
        for j in cutlass.range(KC2, unroll=1):
            i = KC1 + j
            s = i % SB
            w2ph = Int32(1)
            if j // 2 < KC1 - NSTG:
                w2ph = Int32(0)          # stage also carried a late W1 chunk: the W2 pair is its third phase
            _wait(full_w + j // 2, w2ph)
            _wait(bfull + s, (i // SB) & 1)
            if cutlass.const_expr(STAMPS):
                if lane == 0:
                    mStamp[bidx * NSTAMP + 44 + j] = cute.arch.globaltimer()
            a_lo = a_lo0 + j * Int32(A2_CHUNK_BYTES // 16)
            b_lo = b_lo0 + s * Int32(BSTAGE // 16)
            with cute.arch.elect_one():
                for kb in cutlass.range_constexpr(4):
                    acc = Int32(1)
                    if kb == 0:
                        acc = Int32(j != 0)
                    _umma_f8(acc2_addr, a_lo + Int32(2 * kb), b_lo + Int32(2 * kb), Int32(_idesc(64, NT)), acc)
            with cute.arch.elect_one():
                tcgen05.commit(bempty + s)
        with cute.arch.elect_one():
            tcgen05.commit(acc2_full)
        if lane == 0:
            _stamp(mStamp, bidx, 15)
        tmem_free_bar.arrive_and_wait()
        tmem.free(acc_base)

    # ================================================================== epilogue / compute warps 0..3
    if warp_idx < EPI_WARPS:
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        if tidx == 0:
            _stamp(mStamp, bidx, 3)
        s1i = mS1i[0]
        s1w = mS1w[0]
        s2i = mS2i[0]
        s2w = mS2w[0]
        inv1 = Float32(1.0) / s1i
        inv2 = Float32(1.0) / s2i
        # -------- X quantization: this CTA's [M x 64] slice of pre -> X_q (chunk q = bidx // 2, half bidx % 2)
        q = bidx // 2
        c0 = (q // KC1) * (HID // 4) + (q % KC1) * TK + (bidx % 2) * 64
        NV = M * 8
        NIT = (NV + 127) // 128
        rX = cute.make_rmem_tensor(cute.make_layout((4, NIT)), Uint32)
        for it in cutlass.range_constexpr(NIT):
            v = tidx + it * 128
            vv = cutlass.min(v, NV - 1)          # out-of-range lanes re-load a valid vector (not stored)
            w0, w1, w2, w3 = _ld_global_v4((mPre.iterator + ((vv // 8) * HID + c0 + (vv % 8) * 8)).align(16))
            rX[0, it] = w0
            rX[1, it] = w1
            rX[2, it] = w2
            rX[3, it] = w3
        if cutlass.const_expr(STAMPS or W1_DEFER):
            y = rX[0, 0] ^ rX[3, NIT - 1]
            y = cute.arch.inline_ptx("mov.b32 {$w0}, {$r0};", write_only_types=[Uint32], read_only_args=[y])
            if y == Uint32(0x7FC0FFEE):
                rX[1, 0] = Uint32(0)
            if tidx == 0:
                _stamp(mStamp, bidx, 26)
            if cutlass.const_expr(W1_DEFER):
                defer_bar.arrive()
        for it in cutlass.range_constexpr(NIT):
            v = tidx + it * 128
            if v < NV:
                f0, f1 = _bf16x2_to_f32(rX[0, it])
                f2, f3 = _bf16x2_to_f32(rX[1, it])
                f4, f5 = _bf16x2_to_f32(rX[2, it])
                f6, f7 = _bf16x2_to_f32(rX[3, it])
                lo = _cvt_e4m3x4(f0 * inv1, f1 * inv1, f2 * inv1, f3 * inv1)
                hi = _cvt_e4m3x4(f4 * inv1, f5 * inv1, f6 * inv1, f7 * inv1)
                _st_global_v2((mXq.iterator + ((v // 8) * HID + c0 + (v % 8) * 8)).align(8), lo, hi)
        if cutlass.const_expr(PUB_FENCE):
            _fence_proxy_async_global()
        epi_bar.arrive_and_wait()
        if tidx == 0:
            _stamp(mStamp, bidx, 27)
        if tidx == 0:
            _red_release_gpu_add(cnt + q, Int32(1))
            cute.arch.mbarrier_arrive_and_expect_tx(xchg_full, 7 * M * 64)
            _stamp(mStamp, bidx, 4)

        tmem_bar.arrive_and_wait()
        acc_base = tmem.retrieve_ptr(Float32)
        acc1 = cute.make_tensor(acc_base, acc1_fake.layout)
        acc2 = cute.make_tensor(acc_base + 128, acc2_fake.layout)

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
        if tidx == 0:
            _stamp(mStamp, bidx, 21)

        # -------- reduce-scatter through DSMEM.  Row t -> CTA t // 16, column t % 16 of its slice.
        cute.arch.cluster_wait()
        if tidx == 0:
            _stamp(mStamp, bidx, 22)
        if tidx < CLUSTER:
            # our exchange region is free (all phase-1 MMAs completed): peer `tidx` may write its slice into it
            _remote_arrive(rdy, Int32(tidx))
        if tidx == 0:
            _stamp(mStamp, bidx, 23)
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
            _stamp(mStamp, bidx, 24)
            _wait_cluster_acquire(rdy, Int32(0))
            _stamp(mStamp, bidx, 10)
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
        xch_bar.arrive()   # the receive buffer has been read: the B producer may refill the B ring
        if tidx == 0:
            _stamp(mStamp, bidx, 25)
        if tidx < M:
            p0, p1, p2, p3 = _ld_shared_v4((sPub + tidx * 16).align(16))
            _st_global_v4((mAq.iterator + (tidx * INTER + cl * 128 + rank * 16)).align(16), p0, p1, p2, p3)
        if cutlass.const_expr(PUB_FENCE):
            _fence_proxy_async_global()
        epi_bar.arrive_and_wait()
        if tidx == 0:
            _red_release_gpu_add(cnt + (ACT_CNT0 + cl), Int32(1))
            _stamp(mStamp, bidx, 12)

        # -------- phase-2 accumulator -> hidden
        _wait(acc2_full, Int32(0))
        if tidx == 0:
            _stamp(mStamp, bidx, 16)
        acc2_v = acc2[((None, None), 0, 0)]
        atom_t2r2 = sm100_utils.get_tmem_load_op((64, NT, TK), utils.LayoutEnum.ROW_MAJOR, BFloat16, Float32,
                                                 (64, NT), False)
        tiled_t2r2 = tcgen05.make_tmem_copy(atom_t2r2, acc2_v)
        thr_t2r2 = tiled_t2r2.get_slice(tidx)
        tTR_tAcc2 = thr_t2r2.partition_S(acc2_v)
        tTR_cC2 = thr_t2r2.partition_D(cute.make_identity_tensor((64, NT)))
        tTR_rAcc2 = cute.make_rmem_tensor(tTR_cC2.shape, Float32)
        cute.copy(tiled_t2r2, tTR_tAcc2, tTR_rAcc2)
        cute.arch.fence_view_async_tmem_load()
        tmem_free_bar.arrive()
        sc2 = s2i * s2w
        n_base = cl * 512 + rank * 64
        num_e2 = cute.size(tTR_rAcc2)
        for e in cutlass.range_constexpr(num_e2):
            crd = tTR_cC2[e]
            row = crd[0]
            tok = crd[1]
            if tok < M:
                mOut[tok * HID + n_base + row] = (tTR_rAcc2[e] * sc2).to(BFloat16)
        if tidx == 0:
            _stamp(mStamp, bidx, 17)


@cute.jit
def ffn_big_host(
    mW1: cute.Tensor,
    mW2: cute.Tensor,
    mXqT: cute.Tensor,
    mAqT: cute.Tensor,
    mPre: cute.Tensor,
    mXq: cute.Tensor,
    mAq: cute.Tensor,
    mCnt: cute.Tensor,
    mOut: cute.Tensor,
    mStamp: cute.Tensor,
    mS1i: cute.Tensor,
    mS1w: cute.Tensor,
    mS2i: cute.Tensor,
    mS2w: cute.Tensor,
    M: cutlass.Constexpr,
    parity: Int32,
    stream: cuda.CUstream,
):
    NT = ((M + 15) // 16) * 16
    tiled_mma1 = sm100_utils.make_trivial_tiled_mma(Float8E4M3FN, Float8E4M3FN, tcgen05.OperandMajorMode.K,
                                                    tcgen05.OperandMajorMode.K, Float32, tcgen05.CtaGroup.ONE,
                                                    (128, NT))
    tiled_mma2 = sm100_utils.make_trivial_tiled_mma(Float8E4M3FN, Float8E4M3FN, tcgen05.OperandMajorMode.K,
                                                    tcgen05.OperandMajorMode.K, Float32, tcgen05.CtaGroup.ONE,
                                                    (64, NT))
    a1_layout = sm100_utils.make_smem_layout_a(tiled_mma1, (128, NT, TK), Float8E4M3FN, STAGES)
    a2_layout = sm100_utils.make_smem_layout_a(tiled_mma2, (64, NT, TK), Float8E4M3FN, KC2)
    b1_layout = sm100_utils.make_smem_layout_b(tiled_mma1, (128, NT, TK), Float8E4M3FN, b_stages(NT))
    b2_layout = sm100_utils.make_smem_layout_b(tiled_mma2, (64, NT, TK), Float8E4M3FN, b_stages(NT))
    op = cpasync.CopyBulkTensorTileG2SOp()
    tma_atom_a1, tma_a1 = cute.nvgpu.make_tiled_tma_atom_A(
        op, mW1, cute.slice_(a1_layout, (None, None, None, 0)), (128, NT, TK), tiled_mma1, (1, 1, 1, 1))
    tma_atom_a2, tma_a2 = cute.nvgpu.make_tiled_tma_atom_A(
        op, mW2, cute.slice_(a2_layout, (None, None, None, 0)), (64, NT, TK), tiled_mma2, (1, 1, 1, 1))
    tma_atom_b1, tma_b1 = cute.nvgpu.make_tiled_tma_atom_B(
        op, mXqT, cute.slice_(b1_layout, (None, None, None, 0)), (128, NT, TK), tiled_mma1, (1, 1, 1, 1))
    tma_atom_b2, tma_b2 = cute.nvgpu.make_tiled_tma_atom_B(
        op, mAqT, cute.slice_(b2_layout, (None, None, None, 0)), (64, NT, TK), tiled_mma2, (1, 1, 1, 1))
    ffn_big_kernel(
        mS1i, mS1w, mS2i, mS2w, parity, mPre, mXq, mAq, mCnt, mOut, mStamp,
        tiled_mma1, tiled_mma2, tma_atom_a1, tma_a1, tma_atom_a2, tma_a2, tma_atom_b1, tma_b1, tma_atom_b2, tma_b2,
        a1_layout, a2_layout, b1_layout, b2_layout, M, NT,
    ).launch(grid=(GRID, 1, 1), block=(THREADS, 1, 1), cluster=(CLUSTER, 1, 1), stream=stream, use_pdl=PDL)


# ----------------------------------------------------------------------------------------------- host side
class _State:
    def __init__(self, device):
        self.xq = torch.zeros((NTMAX, HID), dtype=torch.uint8, device=device)
        self.aq = torch.zeros((NTMAX, INTER), dtype=torch.uint8, device=device)
        self.cnt = torch.zeros((2 * NCNT,), dtype=torch.int32, device=device)
        self.stamps = torch.zeros((GRID * NSTAMP,), dtype=torch.int64, device=device)
        self.calls = 0
        self.compiled = {}
        self.rearm_pending = False


_STATES = {}


def _state(device):
    key = (device.type, device.index)
    if key not in _STATES:
        _STATES[key] = _State(device)
    return _STATES[key]


def _t(t, dynamic=False):
    ct = from_dlpack(t, assumed_align=16)
    return ct.mark_layout_dynamic() if dynamic else ct


def launch(pre, gate_up_weight, gate_up_weight_scale, gate_up_input_scale, down_weight, down_weight_scale,
           down_input_scale, hidden):
    M = pre.shape[0]
    assert 1 <= M <= 100 and pre.shape[1] == HID and hidden.shape == (M, HID)
    assert gate_up_weight.shape == (2 * INTER, HID) and down_weight.shape == (HID, INTER)
    st = _state(pre.device)
    if st.rearm_pending:
        # rearm() deferred to the forward's first ffn_big launch (a frozen parity of an odd-length graph would otherwise
        # find the counters the previous replay's last call left behind)
        st.cnt.zero_()
        st.rearm_pending = False
    parity = st.calls & 1
    st.calls += 1
    stream = cuda.CUstream(torch.cuda.current_stream(pre.device).cuda_stream)
    args = (_t(gate_up_weight), _t(down_weight), _t(st.xq.view(torch.float8_e4m3fn)),
            _t(st.aq.view(torch.float8_e4m3fn)), _t(pre.view(-1), dynamic=True), _t(st.xq.view(-1)),
            _t(st.aq.view(-1)), _t(st.cnt), _t(hidden.view(-1), dynamic=True), _t(st.stamps), _t(gate_up_input_scale),
            _t(gate_up_weight_scale), _t(down_input_scale), _t(down_weight_scale))
    fn = st.compiled.get(M)
    if fn is None:
        fn = cute.compile(ffn_big_host, *args, M, Int32(parity), stream)
        st.compiled[M] = fn
    fn(*args, Int32(parity), stream)


def rearm(device):
    _state(device).rearm_pending = True
