"""Kernel D, tensor-memory-A variant: hidden [M, 6144] = bf16((act_q @ Wd^T) * s2_in * s2_w).

Grid = 48 CTAs; CTA d owns output columns [128 d, +128).  Its 128 x 1536 W2 tile is TMA'd into SMEM at entry (before
griddepcontrol.wait) and copied into TMEM columns 0..383 (4 x tcgen05.cp.128x256b per 16 KB chunk) as it lands -- the
MMA A operand; the accumulator [128 x NT] sits at column 384.  After griddepcontrol.wait (kernel P complete: act_q is
final) the producer warp TMA-loads the 12 act_q chunks [NT x 128] (SW128, the MMA B layout) into their own SMEM stages
(W2 chunk kc's freed SMEM: no weight flood is left on the SM, so the tile loads stream at the TMA rate), MMA
128 x NT x 32 with A from TMEM, and 4 warps write the epilogue.  Rows M..NT-1 of a B tile are whatever act_q holds there:
they only feed accumulator columns that are never stored.
"""

import os

import torch

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float8E4M3FN, Float32, Int8, Int16, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05

from . import ffn_common as fc
from .ffn_common import (HID, INTER, TK, _umma_desc_lo, _wait, _idesc, _l2_evict_first, _tmem_cp_128x256b, _umma_f8_ta,
                        _stage_all)

GRID = HID // 128           # 48 CTAs
KC2 = INTER // TK           # 12 k-chunks
STAGE_BYTES = 128 * TK      # 16 KB
A_COLS = KC2 * 32

EPI_WARPS = 4
WPROD_WARP = 4
MMA_WARP = 5
NBW = int(os.environ.get("FFN_D_BW", "2"))     # warps issuing the act_q TMA loads: WPROD_WARP and 6 .. 4 + NBW
THREADS = (5 + NBW) * 32

PDL = os.environ.get("FFN_PDL", "1") == "1"
# act_q multicast: clusters of DMC CTAs; act_q chunk kc is TMA-loaded once per cluster (by rank kc % DMC) and
# multicast into every CTA of the cluster (1 = no cluster, every CTA loads every chunk)
DMC = int(os.environ.get("FFN_D_MC", "2"))
STAMPS = os.environ.get("FFN_STAMPS", "0") == "1"
# W2 chunks in flight at entry: chunk j + W2_WIN is issued by the MMA warp once chunk j landed (12 = all at entry)
W2_WIN = int(os.environ.get("FFN_W2_WIN", "4"))
# W2 delay (ns, globaltimer, from the kernel's start to the first W2 TMA) for W2_DELAY_MIN <= M <= W2_DELAY_MAX: there
# (P's direct staging at NT 56..72) the next call's W1 tail still streams when D(k+1) lands and W2 competes with
# it; W2 has slack until D(k+1)'s gdc.  Elsewhere 0 (at M <= 48 W2 has no slack, at M >= 65 W1 is long done).
W2_DELAY = int(os.environ.get("FFN_W2_DELAY", "1000"))
W2_DELAY_MIN = int(os.environ.get("FFN_W2_DELAY_MIN", "49"))
W2_DELAY_MAX = int(os.environ.get("FFN_W2_DELAY_MAX", "72"))
NSTAMP = 64


@cute.struct
class SharedStorage:
    full_w: cute.struct.MemRange[Int64, KC2]
    wcp: cute.struct.MemRange[Int64, KC2]
    bfull: cute.struct.MemRange[Int64, KC2]
    acc_full: cute.struct.MemRange[Int64, 1]
    sfree: cute.struct.MemRange[Int64, 1]
    tmem_holding: cute.struct.MemRange[Int32, 1]


@cute.jit
def _stamp(mStamp: cute.Tensor, bidx: Int32, i: cutlass.Constexpr):
    if cutlass.const_expr(STAMPS):
        mStamp[bidx * NSTAMP + i] = cute.arch.globaltimer()


@cute.kernel
def ffn_dt_kernel(
    mS2i: cute.Tensor,
    mS2w: cute.Tensor,
    mCnt: cute.Tensor,
    mOut: cute.Tensor,
    mStamp: cute.Tensor,
    tiled_mma: cute.TiledMma,
    tma_atom_a: cute.CopyAtom,
    mA: cute.Tensor,
    tma_atom_b: cute.CopyAtom,
    mB: cute.Tensor,
    a_layout: cute.ComposedLayout,
    b_layout: cute.ComposedLayout,
    M: cutlass.Constexpr,
    NT: cutlass.Constexpr,
):
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()
    if warp_idx == WPROD_WARP:
        if lane == 0:
            _stamp(mStamp, bidx, 0)

    smem = utils.SmemAllocator()
    storage = smem.allocate(SharedStorage)
    sRing = smem.allocate_array(Int8, KC2 * STAGE_BYTES, byte_alignment=1024)
    sA = cute.make_tensor(cute.recast_ptr(sRing, a_layout.inner, dtype=Float8E4M3FN), a_layout.outer)
    full_w = storage.full_w.data_ptr()
    wcp = storage.wcp.data_ptr()
    bfull = storage.bfull.data_ptr()
    acc_full = storage.acc_full.data_ptr()
    sfree = storage.sfree.data_ptr()
    crank = Int32(0)
    if cutlass.const_expr(DMC > 1):
        crank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())

    gA = cute.local_tile(mA, (128, TK), (None, None))
    tCgA = tiled_mma.get_slice(0).partition_A(gA)
    tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                                       cute.group_modes(tCgA, 0, 3))
    # act_q chunk kc -> B stage kc (in W2 chunk kc's 16 KB of SMEM)
    gB = cute.local_tile(mB, (NT, TK), (None, None))
    tCgB = tiled_mma.get_slice(0).partition_B(gB)
    tBsB_l = []
    tBgB = None
    for kc in cutlass.range_constexpr(KC2):
        sB = cute.make_tensor(cute.recast_ptr(sRing + kc * STAGE_BYTES, b_layout.inner, dtype=Float8E4M3FN),
                              b_layout.outer)
        tBsB, tBgB = cpasync.tma_partition(tma_atom_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3),
                                           cute.group_modes(tCgB, 0, 3))
        tBsB_l.append(tBsB)

    # ------------------------------------------------------------------ barrier init + W2 flood (before gdc wait)
    if warp_idx == WPROD_WARP:
        cpasync.prefetch_descriptor(tma_atom_a)
        cpasync.prefetch_descriptor(tma_atom_b)
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(KC2):
                cute.arch.mbarrier_init(full_w + i, 1)
                cute.arch.mbarrier_init(wcp + i, 1)
                cute.arch.mbarrier_init(bfull + i, 1)
            cute.arch.mbarrier_init(acc_full, 1)
            cute.arch.mbarrier_init(sfree, DMC)
        cute.arch.mbarrier_init_fence()
        pol = _l2_evict_first()
        if cutlass.const_expr(W2_DELAY > 0 and W2_DELAY_MIN <= M <= W2_DELAY_MAX):
            t_d0 = cute.arch.globaltimer()
            while cute.arch.globaltimer() - t_d0 < Int64(W2_DELAY):
                pass
        for j in cutlass.range_constexpr(W2_WIN):
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(full_w + j, STAGE_BYTES)
            if cutlass.const_expr(fc.L2_EVICT_FIRST):
                cute.copy(tma_atom_a, tAgA[(None, bidx, j)], tAsA[(None, j)], tma_bar_ptr=full_w + j, cache_policy=pol)
            else:
                cute.copy(tma_atom_a, tAgA[(None, bidx, j)], tAsA[(None, j)], tma_bar_ptr=full_w + j)
        if lane == 0:
            _stamp(mStamp, bidx, 1)
    cute.arch.barrier()
    if cutlass.const_expr(DMC > 1):
        cute.arch.cluster_arrive_relaxed()   # peers' barriers are initialized before any remote arrive / multicast
    if cutlass.const_expr(DMC > 1):
        if warp_idx == WPROD_WARP:
            # every CTA of the cluster has copied its whole W2 tile into tensor memory (all 12 B stages free) before
            # any multicast lands: arrive on every peer's sfree once ours are free, then wait for all of them
            cute.arch.cluster_wait()
            _wait(wcp + (KC2 - 1), Int32(0))
            if lane < DMC:
                fc._remote_arrive(sfree, Int32(lane))
            _wait(sfree, Int32(0))
        if warp_idx == WPROD_WARP or warp_idx > MMA_WARP:
            for kc in cutlass.range_constexpr(KC2):
                if warp_idx == WPROD_WARP:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(bfull + kc, NT * TK)   # whoever multicasts chunk kc
        if warp_idx == WPROD_WARP or warp_idx > MMA_WARP:
            # this CTA multicasts the chunks kc % DMC == crank, issuer warp (kc // DMC) % NBW
            jw = Int32(0)
            if warp_idx > MMA_WARP:
                jw = warp_idx - MMA_WARP
            if warp_idx > MMA_WARP:
                cpasync.prefetch_descriptor(tma_atom_b)
                sfree_seen = cute.arch.mbarrier_try_wait(sfree, Int32(0))
                while not sfree_seen:
                    sfree_seen = cute.arch.mbarrier_try_wait(sfree, Int32(0))
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_wait()       # kernel P is complete: act_q is final
            if lane == 0:
                if warp_idx == WPROD_WARP:
                    _stamp(mStamp, bidx, 3)
            for kc in cutlass.range_constexpr(KC2):
                if crank == Int32(kc % DMC):
                    if jw == Int32((kc // DMC) % NBW):
                        cute.copy(tma_atom_b, tBgB[(None, 0, kc)], tBsB_l[kc][(None, 0)], tma_bar_ptr=bfull + kc,
                                  mcast_mask=Int16((1 << DMC) - 1))
    else:
      if warp_idx == WPROD_WARP or warp_idx > MMA_WARP:
        # act_q chunk kc is issued by issuer kc % NBW (issuer 0 = WPROD_WARP, issuer j > 0 = warp 5 + j)
        jw = Int32(0)
        if warp_idx > MMA_WARP:
            jw = warp_idx - MMA_WARP
        if warp_idx > MMA_WARP:
            cpasync.prefetch_descriptor(tma_atom_b)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()       # kernel P is complete: act_q is final
        if lane == 0:
            if warp_idx == WPROD_WARP:
                _stamp(mStamp, bidx, 3)
        for kc in cutlass.range_constexpr(KC2):
            if jw == Int32(kc % NBW):
                _wait(wcp + kc, Int32(0))         # W2 chunk kc is in tensor memory: its SMEM takes act_q chunk kc
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bfull + kc, NT * TK)
                cute.copy(tma_atom_b, tBgB[(None, 0, kc)], tBsB_l[kc][(None, 0)], tma_bar_ptr=bfull + kc)

    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=EPI_WARPS * 32 + 32)
    tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=EPI_WARPS * 32 + 32)
    tmem = utils.TmemAllocator(storage.tmem_holding.data_ptr(), barrier_for_retrieve=tmem_bar,
                               allocator_warp_id=MMA_WARP)
    acc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((128, NT)))

    # ================================================================== MMA warp
    if warp_idx == MMA_WARP:
        tmem.allocate(512)
        tmem_bar.arrive()
        acc_base = tmem.retrieve_ptr(Float32)
        t0 = Int32(acc_base.toint())
        acc_addr = t0 + Int32(A_COLS)
        s_lo0 = _umma_desc_lo(Int32(sRing.toint()))
        pol_m = _l2_evict_first()
        for j in cutlass.range_constexpr(KC2):
            _wait(full_w + j, Int32(0))
            if cutlass.const_expr(j + W2_WIN < KC2):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full_w + j + W2_WIN, STAGE_BYTES)
                if cutlass.const_expr(fc.L2_EVICT_FIRST):
                    cute.copy(tma_atom_a, tAgA[(None, bidx, j + W2_WIN)], tAsA[(None, j + W2_WIN)],
                              tma_bar_ptr=full_w + j + W2_WIN, cache_policy=pol_m)
                else:
                    cute.copy(tma_atom_a, tAgA[(None, bidx, j + W2_WIN)], tAsA[(None, j + W2_WIN)],
                              tma_bar_ptr=full_w + j + W2_WIN)
            with cute.arch.elect_one():
                for kb in cutlass.range_constexpr(4):
                    _tmem_cp_128x256b(t0 + j * 32 + 8 * kb, s_lo0 + j * Int32(STAGE_BYTES // 16) + Int32(2 * kb))
            with cute.arch.elect_one():
                tcgen05.commit(wcp + j)
        for j in cutlass.range(KC2, unroll=1):
            _wait(bfull + j, Int32(0))
            if cutlass.const_expr(STAMPS):
                if lane == 0:
                    mStamp[bidx * NSTAMP + 32 + j] = cute.arch.globaltimer()
            b_lo = s_lo0 + j * Int32(STAGE_BYTES // 16)
            with cute.arch.elect_one():
                for kb in cutlass.range_constexpr(4):
                    acc = Int32(1)
                    if kb == 0:
                        acc = Int32(j != 0)
                    _umma_f8_ta(acc_addr, t0 + j * 32 + 8 * kb, b_lo + Int32(2 * kb), Int32(_idesc(128, NT)), acc)
        with cute.arch.elect_one():
            tcgen05.commit(acc_full)
        if lane == 0:
            _stamp(mStamp, bidx, 8)
        tmem_free_bar.arrive_and_wait()
        tmem.free(acc_base)
        if lane == 0:
            _stamp(mStamp, bidx, 15)

    # ================================================================== epilogue warps 0..3
    if warp_idx < EPI_WARPS:
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()       # hidden belongs to this call only after the previous kernels completed
        if bidx == 0:
            if tidx < 48:
                # P's X_q chunk counters (P is complete), for the next call's P
                fc._st_global_b32(mCnt.iterator + tidx * 32, Int32(0))
        if True:
            s2i = mS2i[0]
            s2w = mS2w[0]
            tmem_bar.arrive_and_wait()
            acc = cute.make_tensor(tmem.retrieve_ptr(Float32) + A_COLS, acc_fake.layout)
            _wait(acc_full, Int32(0))
            if tidx == 0:
                _stamp(mStamp, bidx, 9)
            acc_v = acc[((None, None), 0, 0)]
            atom_t2r = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition.x16 if NT % 16 == 0 else tcgen05.Repetition.x8), Float32)
            tiled_t2r = tcgen05.make_tmem_copy(atom_t2r, acc_v)
            thr_t2r = tiled_t2r.get_slice(tidx)
            tTR_tAcc = thr_t2r.partition_S(acc_v)
            tTR_cC = thr_t2r.partition_D(cute.make_identity_tensor((128, NT)))
            tTR_rAcc = cute.make_rmem_tensor(tTR_cC.shape, Float32)
            cute.copy(tiled_t2r, tTR_tAcc, tTR_rAcc)
            cute.arch.fence_view_async_tmem_load()
            tmem_free_bar.arrive()
            sc2 = s2i * s2w
            n_base = bidx * 128
            num_e = cute.size(tTR_rAcc)
            for e in cutlass.range_constexpr(num_e):
                crd = tTR_cC[e]
                row = crd[0]
                tok = crd[1]
                if tok < M:
                    mOut[tok * HID + n_base + row] = (tTR_rAcc[e] * sc2).to(BFloat16)
            if tidx == 0:
                _stamp(mStamp, bidx, 10)
            if lane == 0:
                if cutlass.const_expr(STAMPS):
                    mStamp[bidx * NSTAMP + 11 + warp_idx] = cute.arch.globaltimer()


@cute.jit
def ffn_dt_host(mW2: cute.Tensor, mAqT: cute.Tensor, mCnt: cute.Tensor, mOut: cute.Tensor, mStamp: cute.Tensor,
                mS2i: cute.Tensor, mS2w: cute.Tensor, M: cutlass.Constexpr, stream: cuda.CUstream):
    NT = ((M + 7) // 8) * 8     # tokens as MMA N (M = 128, cta_group::1: any multiple of 8)
    tiled_mma = sm100_utils.make_trivial_tiled_mma(Float8E4M3FN, Float8E4M3FN, tcgen05.OperandMajorMode.K,
                                                   tcgen05.OperandMajorMode.K, Float32, tcgen05.CtaGroup.ONE,
                                                   (128, NT))
    a_layout = sm100_utils.make_smem_layout_a(tiled_mma, (128, NT, TK), Float8E4M3FN, KC2)
    op = cpasync.CopyBulkTensorTileG2SOp()
    tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(
        op, mW2, cute.slice_(a_layout, (None, None, None, 0)), (128, NT, TK), tiled_mma, (1, 1, 1, 1))
    b_layout = sm100_utils.make_smem_layout_b(tiled_mma, (128, NT, TK), Float8E4M3FN, 1)
    op_b = cpasync.CopyBulkTensorTileG2SMulticastOp() if DMC > 1 else op
    tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
        op_b, mAqT, cute.slice_(b_layout, (None, None, None, 0)), (128, NT, TK), tiled_mma, (1, 1, 1, 1))
    ffn_dt_kernel(mS2i, mS2w, mCnt, mOut, mStamp, tiled_mma, tma_atom_a, tma_a, tma_atom_b, tma_b, a_layout, b_layout,
                  M, NT).launch(
        grid=(GRID, 1, 1), block=(THREADS, 1, 1), cluster=(DMC, 1, 1), stream=stream, use_pdl=PDL)


_COMPILED = {}


def launch(st, down_weight, down_weight_scale, down_input_scale, hidden):
    M = hidden.shape[0]
    stream = cuda.CUstream(torch.cuda.current_stream(hidden.device).cuda_stream)
    args = (fc.t(down_weight), fc.t(st.aq.view(fc.NTMAX, INTER).view(torch.float8_e4m3fn)), fc.t(st.cnt),
            fc.t(hidden.view(-1), dynamic=True), fc.t(st.stamps_d[st.slot]), fc.t(down_input_scale),
            fc.t(down_weight_scale))
    key = (hidden.device.index, M)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(ffn_dt_host, *args, M, stream)
        _COMPILED[key] = fn
    fn(*args, stream)
