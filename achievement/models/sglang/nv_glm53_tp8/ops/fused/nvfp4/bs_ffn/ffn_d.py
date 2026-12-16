"""Kernel D of the two-kernel dense FFN: hidden [M, 6144] = bf16((act_q @ Wd^T) * s2_in * s2_w), act_q the E4M3
[M, 1536] that kernel P (ffn_p.py) wrote.

Grid = 48 CTAs (no cluster).  CTA d owns output columns [128 d, +128): its 128 x 1536 W2 tile (12 chunks of 16 KB) is
ALL resident, TMA-issued at entry before griddepcontrol.wait -- the D CTAs start as soon as the previous call's D
CTAs exit (P of this call is running), so W2 streams in behind this call's phase 1.  griddepcontrol.wait then
waits for P to complete, which makes act_q plainly readable (no flags); D also zeroes P's X_q counters for the next
call.  8 warps load act_q chunks [M x 128] (L2-only loads, one chunk ahead) into a 2+-stage SMEM B ring (K-major
SW128); tcgen05 MMA 128 x NT x 32 at the full rate; 4 warps write the epilogue.
"""

import os

import torch

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float8E4M3FN, Float32, Int8, Int32, Int64, Uint32
from cutlass.cute.nvgpu import cpasync, tcgen05

from . import ffn_common as fc
from .ffn_common import (HID, INTER, TK, _umma_desc_lo, _umma_f8, _wait, _idesc, _st_global_b32, _stage12,
                        _l2_evict_first)

GRID = HID // 128           # 48 CTAs
KC2 = INTER // TK           # 12 k-chunks
STAGE_BYTES = 128 * TK      # 16 KB
SBMAX = 12
SMEM_LIMIT = 232448
SMEM_MISC = 4096
NCNT = 48
CNT_STRIDE = 32

NSTAGE_WARPS = 8
EPI_WARPS = 4
WPROD_WARP = 8
MMA_WARP = 9
THREADS = 10 * 32
STG_THREADS = NSTAGE_WARPS * 32

PDL = os.environ.get("FFN_PDL", "1") == "1"
STAGE_DEPTH = int(os.environ.get("FFN_STAGE_DEPTH", "4"))
EARLY_D = os.environ.get("FFN_EARLY_D", "0") == "1"
STAMPS = os.environ.get("FFN_STAMPS", "0") == "1"
NSTAMP = 64


def b_stages(nt):
    return min(SBMAX, (SMEM_LIMIT - SMEM_MISC - KC2 * STAGE_BYTES) // (nt * TK))


@cute.struct
class SharedStorage:
    full_w: cute.struct.MemRange[Int64, KC2]
    bfull: cute.struct.MemRange[Int64, SBMAX]
    bempty: cute.struct.MemRange[Int64, SBMAX]
    acc_full: cute.struct.MemRange[Int64, 1]
    rdy: cute.struct.MemRange[Int64, KC2]
    tmem_holding: cute.struct.MemRange[Int32, 1]


@cute.jit
def _stamp(mStamp: cute.Tensor, bidx: Int32, i: cutlass.Constexpr):
    if cutlass.const_expr(STAMPS):
        mStamp[bidx * NSTAMP + i] = cute.arch.globaltimer()


@cute.kernel
def ffn_d_kernel(
    mS2i: cute.Tensor,
    mS2w: cute.Tensor,
    mAq: cute.Tensor,
    mCnt: cute.Tensor,
    mFlags: cute.Tensor,
    tag: Int32,
    mOut: cute.Tensor,
    mStamp: cute.Tensor,
    tiled_mma: cute.TiledMma,
    tma_atom_a: cute.CopyAtom,
    mA: cute.Tensor,
    a_layout: cute.ComposedLayout,
    M: cutlass.Constexpr,
    NT: cutlass.Constexpr,
):
    BSTAGE = NT * TK
    SB = b_stages(NT)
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
    sRing = smem.allocate_array(Int8, KC2 * STAGE_BYTES + SB * BSTAGE, byte_alignment=1024)
    sBr = sRing + KC2 * STAGE_BYTES
    sA = cute.make_tensor(cute.recast_ptr(sRing, a_layout.inner, dtype=Float8E4M3FN), a_layout.outer)
    full_w = storage.full_w.data_ptr()
    bfull = storage.bfull.data_ptr()
    bempty = storage.bempty.data_ptr()
    acc_full = storage.acc_full.data_ptr()
    rdy = storage.rdy.data_ptr()

    gA = cute.local_tile(mA, (128, TK), (None, None))
    tCgA = tiled_mma.get_slice(0).partition_A(gA)
    tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                                       cute.group_modes(tCgA, 0, 3))

    # ------------------------------------------------------------------ barrier init + W2 flood (before gdc wait)
    if warp_idx == WPROD_WARP:
        cpasync.prefetch_descriptor(tma_atom_a)
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(KC2):
                cute.arch.mbarrier_init(full_w + i, 1)
            for i in cutlass.range_constexpr(SBMAX):
                cute.arch.mbarrier_init(bfull + i, NSTAGE_WARPS)
                cute.arch.mbarrier_init(bempty + i, 1)
            cute.arch.mbarrier_init(acc_full, 1)
            for i in cutlass.range_constexpr(KC2):
                cute.arch.mbarrier_init(rdy + i, 1)
        cute.arch.mbarrier_init_fence()
        pol = _l2_evict_first()
        for j in cutlass.range_constexpr(KC2):
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(full_w + j, STAGE_BYTES)
            if cutlass.const_expr(fc.L2_EVICT_FIRST):
                cute.copy(tma_atom_a, tAgA[(None, bidx, j)], tAsA[(None, j)], tma_bar_ptr=full_w + j, cache_policy=pol)
            else:
                cute.copy(tma_atom_a, tAgA[(None, bidx, j)], tAsA[(None, j)], tma_bar_ptr=full_w + j)
        if lane == 0:
            _stamp(mStamp, bidx, 1)
    cute.arch.barrier()
    if cutlass.const_expr(EARLY_D):
        if warp_idx == WPROD_WARP:
            # the act_q chunks' readiness: this warp polls the tags (one replica per D CTA group) and arrives on rdy[j]
            fc._poll_tags(mFlags.iterator + (bidx % fc.FLAG_REPLICAS) * (12 * 32), tag, rdy, fc.POLL_NS)

    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=EPI_WARPS * 32 + 32)
    tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=EPI_WARPS * 32 + 32)
    tmem = utils.TmemAllocator(storage.tmem_holding.data_ptr(), barrier_for_retrieve=tmem_bar,
                               allocator_warp_id=MMA_WARP)
    acc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((128, NT)))
    tmem_cols = fc.tmem_cols(NT)

    # ================================================================== MMA warp
    if warp_idx == MMA_WARP:
        tmem.allocate(tmem_cols)
        tmem_bar.arrive()
        acc_base = tmem.retrieve_ptr(Float32)
        acc_addr = Int32(acc_base.toint())
        a_lo0 = _umma_desc_lo(Int32(sRing.toint()))
        b_lo0 = _umma_desc_lo(Int32(sBr.toint()))
        for j in cutlass.range(KC2, unroll=1):
            s = j % SB
            _wait(full_w + j, Int32(0))
            _wait(bfull + s, (j // SB) & 1)
            if cutlass.const_expr(STAMPS):
                if lane == 0:
                    mStamp[bidx * NSTAMP + 32 + j] = cute.arch.globaltimer()
            a_lo = a_lo0 + j * Int32(STAGE_BYTES // 16)
            b_lo = b_lo0 + s * Int32(BSTAGE // 16)
            with cute.arch.elect_one():
                for kb in cutlass.range_constexpr(4):
                    acc = Int32(1)
                    if kb == 0:
                        acc = Int32(j != 0)
                    _umma_f8(acc_addr, a_lo + Int32(2 * kb), b_lo + Int32(2 * kb), Int32(_idesc(128, NT)), acc)
            with cute.arch.elect_one():
                tcgen05.commit(bempty + s)
        with cute.arch.elect_one():
            tcgen05.commit(acc_full)
        if lane == 0:
            _stamp(mStamp, bidx, 8)
        tmem_free_bar.arrive_and_wait()
        tmem.free(acc_base)

    # ================================================================== staging warps 0..7 (0..3 also the epilogue)
    if warp_idx < NSTAGE_WARPS:
        if cutlass.const_expr(EARLY_D):
            # act_q chunk j may be read once its 8 producer CTAs have stored this call's tag
            _stage12(mAq.iterator, INTER, sBr, BSTAGE, SB, tidx, bfull, bempty, M, NT, STG_THREADS, STAGE_DEPTH,
                     rdy, 1, -2, mStamp, bidx * NSTAMP + 5, tag)
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_wait()       # kernel P is complete (and with it the previous call)
        else:
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_wait()       # kernel P is complete: act_q is final
            _stage12(mAq.iterator, INTER, sBr, BSTAGE, SB, tidx, bfull, bempty, M, NT, STG_THREADS, STAGE_DEPTH,
                     mCnt.iterator, CNT_STRIDE, 0, mStamp, bidx * NSTAMP + 5)
        if tidx == 0:
            _stamp(mStamp, bidx, 3)
        if bidx == 0:
            if warp_idx == 0:
                # P's X_q chunk counters, for the next call's P (which starts its X quantization after this kernel)
                _st_global_b32(mCnt.iterator + lane * CNT_STRIDE, Int32(0))
                if lane < NCNT - 32:
                    _st_global_b32(mCnt.iterator + (32 + lane) * CNT_STRIDE, Int32(0))

        if warp_idx < EPI_WARPS:
            s2i = mS2i[0]
            s2w = mS2w[0]
            tmem_bar.arrive_and_wait()
            acc = cute.make_tensor(tmem.retrieve_ptr(Float32), acc_fake.layout)
            _wait(acc_full, Int32(0))
            if tidx == 0:
                _stamp(mStamp, bidx, 9)
            acc_v = acc[((None, None), 0, 0)]
            atom_t2r = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), Float32)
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


@cute.jit
def ffn_d_host(mW2: cute.Tensor, mAq: cute.Tensor, mCnt: cute.Tensor, mFlags: cute.Tensor, mOut: cute.Tensor,
               mStamp: cute.Tensor, mS2i: cute.Tensor, mS2w: cute.Tensor, M: cutlass.Constexpr, tag: Int32,
               stream: cuda.CUstream):
    NT = ((M + 15) // 16) * 16
    tiled_mma = sm100_utils.make_trivial_tiled_mma(Float8E4M3FN, Float8E4M3FN, tcgen05.OperandMajorMode.K,
                                                   tcgen05.OperandMajorMode.K, Float32, tcgen05.CtaGroup.ONE,
                                                   (128, NT))
    a_layout = sm100_utils.make_smem_layout_a(tiled_mma, (128, NT, TK), Float8E4M3FN, KC2)
    op = cpasync.CopyBulkTensorTileG2SOp()
    tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(
        op, mW2, cute.slice_(a_layout, (None, None, None, 0)), (128, NT, TK), tiled_mma, (1, 1, 1, 1))
    ffn_d_kernel(mS2i, mS2w, mAq, mCnt, mFlags, tag, mOut, mStamp, tiled_mma, tma_atom_a, tma_a, a_layout, M, NT).launch(
        grid=(GRID, 1, 1), block=(THREADS, 1, 1), stream=stream, use_pdl=PDL)


_COMPILED = {}


def launch(st, tag, down_weight, down_weight_scale, down_input_scale, hidden):
    M = hidden.shape[0]
    stream = cuda.CUstream(torch.cuda.current_stream(hidden.device).cuda_stream)
    args = (fc.t(down_weight), fc.t(st.aq, align=32), fc.t(st.cnt), fc.t(st.flags, align=32),
            fc.t(hidden.view(-1), dynamic=True), fc.t(st.stamps_d[st.slot]), fc.t(down_input_scale), fc.t(down_weight_scale))
    key = (hidden.device.index, M)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(ffn_d_host, *args, M, Int32(tag), stream)
        _COMPILED[key] = fn
    fn(*args, Int32(tag), stream)
