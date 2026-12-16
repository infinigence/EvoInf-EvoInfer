"""Kernel P of the two-kernel dense FFN (GLM-5.3-NVFP4, TP8 rank 0): static FP8 quant of pre -> gate|up GEMM -> split-K
reduce -> SwiGLU -> static FP8 requant, writing act_q [M, 1536] (E4M3) to global memory.  Kernel D (ffn_d.py) runs the
down GEMM on it.  Splitting the block lets the next call's P CTAs start -- and stream their whole W1 tile into SMEM --
while this call's D kernel still runs (P exits right after publishing act_q).

Grid = 12 clusters x 8 CTAs.  Cluster c owns intermediate columns [128c, +128); CTA rank r holds the 128-row W1 tile
(gate rows r < 4, up rows r >= 4) over K range [1536 (r % 4), +1536): 12 chunks of 16 KB, ALL resident, issued at entry
before griddepcontrol.wait.

* X quantization once for the grid: CTA b quantizes the [M x 64] column slice 64 b of pre into X_q and counts it
  (red.release.gpu) in its chunk's counter (2 producers per [M x 128] chunk; one counter per 128-byte line).
* 8 staging warps wait for each of the CTA's 12 X_q chunks (ld.acquire.gpu on the counter), load it with L2-only
  loads and write it swizzled (K-major SW128) into an SB-deep SMEM B ring (mbarrier count 8 per stage); tcgen05 MMA
  128 x NT x 32 into TMEM.  (No TMA for the B operand: with W1 resident there is no weight flood on the critical path,
  and the LSU path needs a 2-stage ring only.)
* split-K reduce-scatter in the cluster through DSMEM bulk copies into the (now free) W1 ring; each CTA first tells
  its peers that its receive region is free.  CTA r finishes columns [128c + 16r, +16): fixed-order sums, scales, BF16
  rounding, SwiGLU, E4M3 requant; its [M x 16 B] act_q block goes to L2 with plain stores; the CTA exits.

Kernel D waits for P with griddepcontrol.wait (so act_q needs no flags) and zeroes P's counters for the next call.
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

from . import ffn_common as fc
from .ffn_common import (HID, INTER, TK, NTMAX, LOG2E, _umma_desc_lo, _umma_f8, _wait, _idesc, _ld_cg_v8, _st_global_v4,
                        _st_shared_v4, _ld_shared_v4, _bulk_s2s_cluster, _remote_arrive, _wait_cluster_acquire, _u2f,
                        _bf16_round, _st_shared_b32, _rcp_approx, _cvt_e4m3x4, _quant16, _ld_acquire_gpu,
                        _red_release_gpu_add, _stage12, _stage12_q, _l2_evict_first)

CLUSTER = 8
NCL = INTER // 128          # 12 clusters
GRID = NCL * CLUSTER        # 96 CTAs
KC1 = (HID // 4) // TK      # 12 k-chunks per CTA
STAGE_BYTES = 128 * TK      # 16 KB
SBMAX = 12
SMEM_LIMIT = 232448
SMEM_MISC = 4096
NCNT = GRID // 2            # X_q chunk counters (one per [M x 128] chunk)
CNT_STRIDE = 32             # ints: one counter per 128-byte line

NSTAGE_WARPS = 8            # warps 0..7 quantize X and stage B; warps 0..3 also run the exchange / SwiGLU
EPI_WARPS = 4
WPROD_WARP = 8
MMA_WARP = 9
THREADS = 10 * 32
STG_THREADS = NSTAGE_WARPS * 32

PDL = os.environ.get("FFN_PDL", "1") == "1"
STAGE_DEPTH = int(os.environ.get("FFN_STAGE_DEPTH", "4"))   # B chunks whose loads are in flight
# quantize pre straight into the B ring (no global X_q, no counters); FFN_DIRECT_Q=0 = X_q through L2 + counters
DIRECT_Q = os.environ.get("FFN_DIRECT_Q", "1") == "1"
QDEPTH = int(os.environ.get("FFN_QDEPTH", "2"))
# D consumes act_q chunks as their 8 producer tags arrive (no wait for P's completion); FFN_EARLY_D=0: D waits for P
EARLY_D = os.environ.get("FFN_EARLY_D", "0") == "1"
STAMPS = os.environ.get("FFN_STAMPS", "0") == "1"
NSTAMP = 64


def b_stages(nt):
    return min(SBMAX, (SMEM_LIMIT - SMEM_MISC - KC1 * STAGE_BYTES) // (nt * TK))


@cute.struct
class SharedStorage:
    full_w: cute.struct.MemRange[Int64, KC1]
    bfull: cute.struct.MemRange[Int64, SBMAX]
    bempty: cute.struct.MemRange[Int64, SBMAX]
    acc1_full: cute.struct.MemRange[Int64, 1]
    xchg_full: cute.struct.MemRange[Int64, 1]
    rdy: cute.struct.MemRange[Int64, 1]
    tmem_holding: cute.struct.MemRange[Int32, 1]


@cute.jit
def _stamp(mStamp: cute.Tensor, bidx: Int32, i: cutlass.Constexpr):
    if cutlass.const_expr(STAMPS):
        mStamp[bidx * NSTAMP + i] = cute.arch.globaltimer()


@cute.kernel
def ffn_p_kernel(
    mS1i: cute.Tensor,
    mS1w: cute.Tensor,
    mS2i: cute.Tensor,
    mPre: cute.Tensor,
    mXq: cute.Tensor,
    mAq: cute.Tensor,
    mCnt: cute.Tensor,
    mFlags: cute.Tensor,
    tag: Int32,
    mStamp: cute.Tensor,
    tiled_mma1: cute.TiledMma,
    tma_atom_a1: cute.CopyAtom,
    mA1: cute.Tensor,
    a1_layout: cute.ComposedLayout,
    M: cutlass.Constexpr,
    NT: cutlass.Constexpr,
):
    BSTAGE = NT * TK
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
    m_tile1 = cl + NCL * part

    # ------------------------------------------------------------------ shared memory
    smem = utils.SmemAllocator()
    storage = smem.allocate(SharedStorage)
    sRing = smem.allocate_array(Int8, KC1 * STAGE_BYTES + SB * BSTAGE, byte_alignment=1024)
    sBr = sRing + KC1 * STAGE_BYTES
    sPub = smem.allocate_array(Int8, M * 16, byte_alignment=16)
    sA1 = cute.make_tensor(cute.recast_ptr(sRing, a1_layout.inner, dtype=Float8E4M3FN), a1_layout.outer)
    # exchange buffers in the W1 ring (free once phase 1 is done): out [7 dest][M][16] f32, recv [8 src][M][16] f32
    sOut = cute.recast_ptr(sRing, dtype=Float32)
    sRecv = cute.recast_ptr(sRing + 7 * M * 64, dtype=Float32)
    sRecvT = cute.make_tensor(sRecv, cute.make_layout(8 * M * 16))
    sOutT = cute.make_tensor(sOut, cute.make_layout(7 * M * 16))

    full_w = storage.full_w.data_ptr()
    bfull = storage.bfull.data_ptr()
    bempty = storage.bempty.data_ptr()
    acc1_full = storage.acc1_full.data_ptr()
    xchg_full = storage.xchg_full.data_ptr()
    rdy = storage.rdy.data_ptr()

    gA1 = cute.local_tile(mA1, (128, TK), (None, None))
    tCgA1 = tiled_mma1.get_slice(0).partition_A(gA1)
    tAsA1, tAgA1 = cpasync.tma_partition(tma_atom_a1, 0, cute.make_layout(1), cute.group_modes(sA1, 0, 3),
                                         cute.group_modes(tCgA1, 0, 3))

    # ------------------------------------------------------------------ barrier init + W1 flood (before gdc wait)
    if warp_idx == WPROD_WARP:
        cpasync.prefetch_descriptor(tma_atom_a1)
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(KC1):
                cute.arch.mbarrier_init(full_w + i, 1)
            for i in cutlass.range_constexpr(SBMAX):
                cute.arch.mbarrier_init(bfull + i, NSTAGE_WARPS)
                cute.arch.mbarrier_init(bempty + i, 1)
            cute.arch.mbarrier_init(acc1_full, 1)
            cute.arch.mbarrier_init(xchg_full, 1)
            cute.arch.mbarrier_init(rdy, CLUSTER)
        cute.arch.mbarrier_init_fence()
        pol = _l2_evict_first()
        for kc in cutlass.range_constexpr(KC1):
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(full_w + kc, STAGE_BYTES)
            if cutlass.const_expr(fc.L2_EVICT_FIRST):
                cute.copy(tma_atom_a1, tAgA1[(None, m_tile1, ks * KC1 + kc)], tAsA1[(None, kc)],
                          tma_bar_ptr=full_w + kc, cache_policy=pol)
            else:
                cute.copy(tma_atom_a1, tAgA1[(None, m_tile1, ks * KC1 + kc)], tAsA1[(None, kc)],
                          tma_bar_ptr=full_w + kc)
        if lane == 0:
            _stamp(mStamp, bidx, 1)
    cute.arch.barrier()
    cute.arch.cluster_arrive_relaxed()

    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=EPI_WARPS * 32 + 32)
    tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=EPI_WARPS * 32 + 32)
    epi_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=EPI_WARPS * 32)
    tmem = utils.TmemAllocator(storage.tmem_holding.data_ptr(), barrier_for_retrieve=tmem_bar,
                               allocator_warp_id=MMA_WARP)
    acc1_fake = tiled_mma1.make_fragment_C(tiled_mma1.partition_shape_C((128, NT)))
    tmem_cols = fc.tmem_cols(NT)

    # ================================================================== MMA warp
    if warp_idx == MMA_WARP:
        tmem.allocate(tmem_cols)
        tmem_bar.arrive()
        acc_base = tmem.retrieve_ptr(Float32)
        acc1_addr = Int32(acc_base.toint())
        a_lo0 = _umma_desc_lo(Int32(sRing.toint()))
        b_lo0 = _umma_desc_lo(Int32(sBr.toint()))
        for kc in cutlass.range(KC1, unroll=1):
            s = kc % SB
            _wait(full_w + kc, Int32(0))
            _wait(bfull + s, (kc // SB) & 1)
            if cutlass.const_expr(STAMPS):
                if lane == 0:
                    mStamp[bidx * NSTAMP + 32 + kc] = cute.arch.globaltimer()
            a_lo = a_lo0 + kc * Int32(STAGE_BYTES // 16)
            b_lo = b_lo0 + s * Int32(BSTAGE // 16)
            with cute.arch.elect_one():
                for kb in cutlass.range_constexpr(4):
                    acc = Int32(1)
                    if kb == 0:
                        acc = Int32(kc != 0)
                    _umma_f8(acc1_addr, a_lo + Int32(2 * kb), b_lo + Int32(2 * kb), Int32(_idesc(128, NT)), acc)
            with cute.arch.elect_one():
                tcgen05.commit(bempty + s)
        with cute.arch.elect_one():
            tcgen05.commit(acc1_full)
        if lane == 0:
            _stamp(mStamp, bidx, 8)
        # free TMEM once the exchange warps have read acc1
        tmem_free_bar.arrive_and_wait()
        tmem.free(acc_base)

    # ================================================================== staging warps 0..7 (0..3 also the exchange)
    if warp_idx < NSTAGE_WARPS:
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        if tidx == 0:
            _stamp(mStamp, bidx, 3)
        s1i = mS1i[0]
        s1w = mS1w[0]
        s2i = mS2i[0]
        inv1 = Float32(1.0) / s1i
        inv2 = Float32(1.0) / s2i
        if cutlass.const_expr(DIRECT_Q):
            # -------- phase-1 B operand straight from pre: bf16 columns [1536 ks + 128 kc, +128) -> E4M3 B ring
            _stage12_q(mPre.iterator + ks * (HID // 4), HID, inv1, sBr, BSTAGE, SB, tidx, bfull, bempty, M, NT,
                       STG_THREADS, QDEPTH, mStamp, bidx * NSTAMP + 5)
        else:
            # -------- X quantization: [M x 64] columns 64 b of pre -> X_q (32 B of bf16 -> 16 B of E4M3 per item)
            NQ = M * 4
            NQI = (NQ + STG_THREADS - 1) // STG_THREADS
            xin = []
            for it in cutlass.range_constexpr(NQI):
                v = cutlass.min(tidx + it * STG_THREADS, NQ - 1)     # out-of-range items re-load a valid one (not stored)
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
                _stamp(mStamp, bidx, 4)

            # -------- phase-1 B operand: the CTA's 12 X_q chunks (columns [1536 ks + 128 kc, +128)) -> B ring
            _stage12(mXq.iterator + ks * (HID // 4), HID, sBr, BSTAGE, SB, tidx, bfull, bempty, M, NT, STG_THREADS,
                     STAGE_DEPTH, mCnt.iterator + (ks * KC1) * CNT_STRIDE, CNT_STRIDE, 2, mStamp, bidx * NSTAMP + 5)

        if warp_idx < EPI_WARPS:
            if tidx == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(xchg_full, 7 * M * 64)
            tmem_bar.arrive_and_wait()
            acc_base = tmem.retrieve_ptr(Float32)
            acc1 = cute.make_tensor(acc_base, acc1_fake.layout)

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
                # our exchange region (the W1 ring) is free: every phase-1 MMA has completed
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
                _st_global_v4((mAq.iterator + (tidx * INTER + cl * 128 + rank * 16)).align(16), p0, p1, p2, p3)
            if cutlass.const_expr(EARLY_D):
                epi_bar.arrive_and_wait()
                if tidx < fc.FLAG_REPLICAS:
                    # this CTA's act_q block of this call is complete (cumulative over the CTA's stores via the barrier)
                    fc._st_release_gpu(mFlags.iterator + ((tidx * 12 + cl) * 32 + rank), tag)
            if tidx == 0:
                _stamp(mStamp, bidx, 12)


@cute.jit
def ffn_p_host(mW1: cute.Tensor, mPre: cute.Tensor, mXq: cute.Tensor, mAq: cute.Tensor, mCnt: cute.Tensor,
               mFlags: cute.Tensor, mStamp: cute.Tensor, mS1i: cute.Tensor, mS1w: cute.Tensor, mS2i: cute.Tensor,
               M: cutlass.Constexpr, tag: Int32, stream: cuda.CUstream):
    NT = ((M + 15) // 16) * 16
    tiled_mma1 = sm100_utils.make_trivial_tiled_mma(Float8E4M3FN, Float8E4M3FN, tcgen05.OperandMajorMode.K,
                                                    tcgen05.OperandMajorMode.K, Float32, tcgen05.CtaGroup.ONE,
                                                    (128, NT))
    a1_layout = sm100_utils.make_smem_layout_a(tiled_mma1, (128, NT, TK), Float8E4M3FN, KC1)
    op = cpasync.CopyBulkTensorTileG2SOp()
    tma_atom_a1, tma_a1 = cute.nvgpu.make_tiled_tma_atom_A(
        op, mW1, cute.slice_(a1_layout, (None, None, None, 0)), (128, NT, TK), tiled_mma1, (1, 1, 1, 1))
    ffn_p_kernel(mS1i, mS1w, mS2i, mPre, mXq, mAq, mCnt, mFlags, tag, mStamp, tiled_mma1, tma_atom_a1, tma_a1, a1_layout,
                 M, NT).launch(grid=(GRID, 1, 1), block=(THREADS, 1, 1), cluster=(CLUSTER, 1, 1), stream=stream,
                          use_pdl=PDL)


_COMPILED = {}


def launch(st, tag, pre, gate_up_weight, gate_up_weight_scale, gate_up_input_scale, down_input_scale):
    """Kernel P for the rows of `pre` into st.aq; st holds the shared scratch (ffn_common.State), `tag` the call's tag."""
    M = pre.shape[0]
    stream = cuda.CUstream(torch.cuda.current_stream(pre.device).cuda_stream)
    args = (fc.t(gate_up_weight), fc.t(pre.view(-1), dynamic=True, align=32), fc.t(st.xq, align=32),
            fc.t(st.aq, align=32), fc.t(st.cnt), fc.t(st.flags, align=32), fc.t(st.stamps_p[st.slot]),
            fc.t(gate_up_input_scale), fc.t(gate_up_weight_scale), fc.t(down_input_scale))
    key = (pre.device.index, M)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(ffn_p_host, *args, M, Int32(tag), stream)
        _COMPILED[key] = fn
    fn(*args, Int32(tag), stream)
