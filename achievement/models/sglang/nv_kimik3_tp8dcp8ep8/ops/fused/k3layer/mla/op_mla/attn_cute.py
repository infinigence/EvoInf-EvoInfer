"""Kimi-K3 MLA split-KV decode (TP8/DCP8) in CuTe DSL for Blackwell SM100/SM103.

The operator is the rank-local MLA attention SGLang issues on the K3 DSPARK
target-verify path.  Shapes are pinned by the checkpoint and the deployment:
96 query heads, 8 query positions per request, 512-wide latent + 64-wide rope,
page size 64, FP8 E4M3 weights and paged KV, BF16 output plus an FP32 natural-log
LSE.

What this file changes relative to a stock split-KV decode is the *schedule*.
Under DCP the eight ranks own a cyclic slice of every request's KV, and the five
scored length distributions are strongly skewed, so a fixed grid of
``(q_tiles x batch)`` CTAs -- one CTA chain per (request, query tile) -- leaves
most of the machine idle while a handful of long requests finish.  Here the KV
work of the whole batch is flattened into one list of 128-key tiles and cut into
``num_clusters`` equal contiguous spans, so every cluster gets the same tile
count regardless of how the lengths are distributed.  A cluster that only covers
part of a (request, query tile) row writes an unnormalised partial; a small
reduction kernel merges the partials of each row.

Kernel structure follows the standard Blackwell MLA decode: a 2-CTA
``tcgen05`` cluster where the 128 flat query rows split 64/64 across the pair,
warp specialisation into load / MMA / softmax / correction roles, and the O
accumulator resident in TMEM across the whole K loop.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Optional

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode
import cutlass.cute.nvgpu.cpasync as cpasync

from . import trace_cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

LOG2_E = 1.4426950408889634074

# Checkpoint / deployment constants.
NUM_HEADS = 96
Q_LEN = 8
M_TILE = 128
NUM_Q_TILES = (NUM_HEADS * Q_LEN) // M_TILE  # 6
LATENT = 512
ROPE = 64
PAGE_SIZE = 64
TILE_N = 128  # keys per K tile == 2 pages
PAGES_PER_TILE = TILE_N // PAGE_SIZE
SEND_HEADS = 12  # heads per peer in the all-to-all send buffer
SEND_REC = 528

# The schedule kernel runs one CTA whose thread count bounds both the batch and
# the flattened (request, query tile) row count.
SETUP_THREADS = 128
MAX_BATCH = SETUP_THREADS  # the schedule kernel bounds the batch by its width

# Reduction kernel shape: block (row, quarter) covers all 128 flat query rows
# of one (request, query tile) row and a 128-wide latent quarter; each thread
# owns one flat row and a 32-wide chunk (64 bytes of BF16 per partial).
RED_THREADS = 512
RED_CHUNK = 32
RED_QUARTER = LATENT // 4
RED_BATCH = 4  # partial slots whose loads are in flight together

_setmaxregister_decrease = getattr(
    cute.arch,
    "setmaxregister_decrease",
    getattr(cute.arch, "warpgroup_reg_dealloc", None),
)
_setmaxregister_increase = getattr(
    cute.arch,
    "setmaxregister_increase",
    getattr(cute.arch, "warpgroup_reg_alloc", None),
)


@dsl_user_op
def _opaque_zero(*, loc=None, ip=None):
    return cutlass.Int32(llvm.inline_asm(T.i32(), [], "mov.b32 $0, 0;", "=r", has_side_effects=True, asm_dialect=0,
                                         loc=loc, ip=ip))


class K3MLADecode:
    """Compiled-once MLA decode for the pinned K3 DCP8 configuration."""

    # Warp roles (16 warps / 512 threads per CTA).  Two softmax warpgroups
    # ping-pong over alternate K tiles: group 0 (warps 0-3) takes the even
    # positions of the cluster's tile span, group 1 (warps 12-15) the odd ones.
    compute_warp_ids = (0, 1, 2, 3)
    correction_warp_ids = (4, 5, 6, 7)
    mma_qk_warp_id = 8
    load_k_warp_id = 9
    load_v_warp_id = 10
    mma_pv_warp_id = 11
    compute2_warp_ids = (12, 13, 14, 15)
    empty_warp_ids = ()
    threads_per_warp = 32

    # 8 softmax * 160 + 4 correction * 160 + 4 other * 32 = 2048 regs/thread-slot.
    softmax_reg_num = 160
    correction_reg_num = 160
    other_reg_num = 32

    tmem_ptr_bar_id = 1
    softmax_exchange_bar_id = 2
    epilogue_exchange_bar_id = 3
    softmax_exchange2_bar_id = 4
    # Order chain between the softmax groups: bar 5 is waited on by group 0
    # and arrived on by group 1, bar 6 the other way round.
    order_bar0_id = 5
    order_bar1_id = 6

    def __init__(
        self,
        num_clusters: int,
        cp_world: int = 8,
        use_reg_hints: int = 1,
        iket: int = 0,
        use_pdl: int = 1,
        item_cost: int = 8,
        red_passes: int = 2,
        k_stage: int = 3,
        s_stage: int = 3,
        p_stage: int = 2,
        regs: tuple = (160, 160, 32),
        frame_slack: float = 8.0,
        v_stage: int = 2,
        mc_pairs: int = 3,
        external_schedule: bool = False,
        trace=(0, 0, 0),
        snap: int = 0,
        red_ctas: int = 148,
        red_rows: int = 128,
        compact_reduce: bool = False,
        epi_v8: int = 1,
        red_async: int = 0,
        red_prefetch: int = 0,
        shared_softmax: int = 1,
        red_meta_early: int = 1,
        sched_v2: int = 0,
        seg_cost16: int = 80,
        red_pen16: int = 48,
        red_ring: int = 0,
        red_minctas: int = 0,
        early_pages: int = 0,
        edge_pieces: int = 0,
        epi_defer: int = 0,
        epi_nat: int = 0,
        red_exit_early: int = 0,
        pair_merge: int = 0,
        pm_pf: str = "none",
        early_start: int = 0,
        rec_hm: int = 0,
    ):
        self.rec_hm = rec_hm
        # early_start: the producer of Q (W_UK) triggers this grid only after its own PDL wait, so everything but
        # Q is complete when this grid launches: only the K loader waits, right before its first Q load
        self.early_start = early_start
        # pm_pf: where a merging segment prefetches its partner's partial into L2 a few tiles before the merge:
        # "cor" (correction warps' tile loop), "kload" (K loader, at the 4th-last K tile), "none"
        self.pm_pf = pm_pf
        # pair_merge: a request split over exactly two groups is merged inside the attention: the group holding
        # its first tiles (the end of that group's span, processed last) combines its own O (TMEM) with the next
        # group's partial (written early, in that group's first segment, published by a release flag); only
        # requests split three or more ways go through the reduction kernel
        self.pair_merge = pair_merge
        # red_exit_early: compact reduce CTAs without an item exit before their PDL wait (CTA 0 always waits)
        self.red_exit_early = red_exit_early
        # epi_nat: V halves in natural order for both CTAs (TMEM chunk q of every thread = run words [16 q,
        # +16)), one streaming epilogue (_epilogue_nat): run-end words as pieces, no exchange, no edge phase
        self.epi_nat = epi_nat
        # edge_pieces: the single-segment epilogue writes the straddling sectors' words as pieces (no exchange)
        self.edge_pieces = edge_pieces
        # epi_defer: a segment's epilogue copies its normalized BF16 output into free TMEM columns (7 chunks)
        # plus registers (1 chunk) and releases O at once; the correction warps store it to global memory in
        # their idle time during the next segment (needs s_stage 2: 112 free TMEM columns)
        self.epi_defer = epi_defer
        # sched_v2: group bounds from the per-segment cost model (_cuts_v2), seg_cost16 / red_pen16 in 1/16
        # tile: a request piece's fixed cost and the reduction's cost used to prefer an unsplit partition
        self.sched_v2 = sched_v2
        self.seg_cost16 = seg_cost16
        self.red_pen16 = red_pen16
        # red_ring R > 0 (compact coalesced reduction, red_async < 0): two-pass merge -- every slot's (max,
        # sum) first, the per-row weights once into shared memory, then the slots' O streamed through an
        # R-stage cp.async ring (each thread reads back only its own copies: no barrier in the loop) with
        # one FMA per element (the online rescale chain and its 16x redundant exp2s are gone)
        self.red_ring = red_ring
        # red_minctas > 0: the reduction's launch bound (ptxas caps its registers so that many CTAs of
        # red_threads fit an SM: one wave for the whole compact grid)
        self.red_minctas = red_minctas
        # early_pages: the schedule build also gathers every group's first four page ids (mFirstPage); the
        # attention's K / V loaders read them beside the group bounds instead of a block-table round trip
        # (DRAM latency: the table is cold) before their first tiles
        self.early_pages = early_pages
        # red_meta_early: the compact reduction reads its item's schedule entries before its PDL wait
        self.red_meta_early = red_meta_early
        self.red_prefetch = red_prefetch
        self.shared_softmax = shared_softmax
        # red_async: the reduction's partial loads go through cp.async into shared memory, red_async slots
        # per batch all in flight at once (the register path's loads were serialized by ptxas: one L2 round
        # trip per slot); 0 = the register path
        self.red_async = red_async
        # epi_v8: the PV MMA's N columns are permuted so each correction thread owns one contiguous
        # 128-word run of its output row, written as aligned 32-byte sectors (see _epilogue8); 0 = the
        # per-row 16-byte window stores of c413ca81
        self.epi_v8 = epi_v8
        # compact_reduce: the schedule also writes the list of split requests (mRedList) and the
        # reduction runs a fixed grid of red_ctas CTAs over their rows only
        self.compact_reduce = compact_reduce
        self.snap = snap
        # reduction: a work item is latent quarter q of ``red_rows`` flat query rows of one (request, query
        # tile) row, a CTA of 4 * red_rows threads; a grid of ``red_ctas`` CTAs strides over the items
        self.red_ctas = red_ctas
        self.red_rows = red_rows
        self.red_threads = 4 * red_rows
        # (buffer address, attention slot, reduce slot): trace_cute events; 0 = off
        self.trace = trace
        # ``external_schedule``: another kernel earlier in the stream builds the schedule tables
        # (``build_schedule``), so ``__call__`` launches only the attention and the reduction.
        self.external_schedule = external_schedule
        self.mc_pairs = mc_pairs
        self.clusters_per_group = NUM_Q_TILES // mc_pairs
        self.num_groups = max(1, num_clusters // self.clusters_per_group)
        self.num_clusters = self.num_groups * self.clusters_per_group
        self.cp_world = cp_world
        self.use_reg_hints = use_reg_hints
        self.iket = iket
        self.use_pdl = use_pdl
        self.item_cost = item_cost
        self.red_passes = red_passes
        self.softmax_reg_num, self.correction_reg_num, self.other_reg_num = regs
        # Largest scaled-log2 excess of a tile max over the softmax frame that
        # is absorbed without moving the frame: 2^8 = 256 < 448 (E4M3 max).
        self.frame_slack = float(frame_slack)

        self.q_dtype = cutlass.Float8E4M3FN
        self.acc_dtype = cutlass.Float32
        self.o_dtype = cutlass.BFloat16

        # The MMA pair (cta_group 2) is the first two CTAs of the cluster;
        # per-CTA row counts and pair-local barrier counts use its size.
        self.pair_ctas = 2
        self.cluster_shape_mnk = (self.pair_ctas * mc_pairs, 1, 1)
        self.warps_in_n = 2
        self.mma_qk_tiler = (M_TILE, TILE_N, 128)
        self.mma_qk_rope_tiler = (M_TILE, TILE_N, ROPE)
        self.mma_pv_tiler = (M_TILE, 256, 64)
        self.iterations_qk_latent = LATENT // self.mma_qk_tiler[2]  # 4
        self.iterations_qk_rope = 1
        self.iterations_pv_n = LATENT // self.mma_pv_tiler[1]  # 2
        self.iterations_pv_k = self.mma_qk_tiler[1] // self.mma_pv_tiler[2]  # 2

        self.load_q_stage = 1
        self.load_k_stage = k_stage
        self.load_v_stage = v_stage
        self.mma_s_stage = s_stage
        self.p_mma_stage = p_stage
        # Correction records alternate between the two softmax groups, so each
        # group owns every other stage; four stages give each group two.
        self.p_cor_stage = 4
        self.mma_o_stage = 2

        self.tmem_o_offset = self.mma_s_stage * self.mma_qk_tiler[1] // self.warps_in_n
        self.tmem_cor_offset = self.tmem_o_offset + LATENT // self.warps_in_n
        # epi_defer staging: 16-column slots (one BF16 chunk of a thread's 128-word run each) behind the
        # correction records
        self.tmem_stg_offset = self.tmem_cor_offset + 4 * self.p_cor_stage
        self.stg_slots = (512 - self.tmem_stg_offset) // 16
        if self.epi_defer:
            assert epi_v8 and self.stg_slots >= 7, "epi_defer needs epi_v8 and s_stage 2"
            self.stg_slots = 7

        self.num_compute_warps = len(self.compute_warp_ids)
        self.num_warps = 16
        self.threads_per_cta = self.num_warps * self.threads_per_warp
        self.cta_m_rows = M_TILE // self.pair_ctas  # 64

        n_compute_threads = self.threads_per_warp * self.num_compute_warps
        # Both MMA warps plus the two softmax and the correction warpgroups
        # retrieve the TMEM base pointer.
        self.tmem_ptr_bar = pipeline.NamedBarrier(
            barrier_id=self.tmem_ptr_bar_id,
            num_threads=2 * self.threads_per_warp + 3 * n_compute_threads,
        )
        self.softmax_exchange_bar = pipeline.NamedBarrier(
            barrier_id=self.softmax_exchange_bar_id, num_threads=n_compute_threads
        )
        self.softmax_exchange2_bar = pipeline.NamedBarrier(
            barrier_id=self.softmax_exchange2_bar_id, num_threads=n_compute_threads
        )
        self.epilogue_exchange_bar = pipeline.NamedBarrier(
            barrier_id=self.epilogue_exchange_bar_id, num_threads=n_compute_threads
        )
        # Each order barrier completes when its waiting group (arrive_and_wait)
        # and its signalling group (arrive) have both shown up.
        self.order_bar0 = pipeline.NamedBarrier(
            barrier_id=self.order_bar0_id, num_threads=2 * n_compute_threads
        )
        self.order_bar1 = pipeline.NamedBarrier(
            barrier_id=self.order_bar1_id, num_threads=2 * n_compute_threads
        )

    # ------------------------------------------------------------------ host

    @cute.jit
    def __call__(
        self,
        mQL: cute.Tensor,
        mQR: cute.Tensor,
        mCL: cute.Tensor,
        mKR: cute.Tensor,
        mPT: cute.Tensor,
        mSendB: cute.Tensor,
        mSendF: cute.Tensor,
        mAccO: cute.Tensor,
        mAccM: cute.Tensor,
        mAccL: cute.Tensor,
        mSeqLens: cute.Tensor,
        mCausal: cute.Tensor,
        mKb: cute.Tensor,
        mNpg: cute.Tensor,
        mReqCum: cute.Tensor,
        mReqI0: cute.Tensor,
        mReqNsp: cute.Tensor,
        mReqSlot: cute.Tensor,
        mBounds: cute.Tensor,
        mFirstReq: cute.Tensor,
        mRedList: cute.Tensor,
        mFirstPage: cute.Tensor,
        mFlags: cute.Tensor,
        cp_rank: cutlass.Int32,
        softmax_scale: cutlass.Float32,
        rows: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        """``mSendB`` / ``mSendF``: the all-to-all send buffer as flat BF16 / FP32 views; the output of flat
        query row f = token * 96 + head of request b is record (head // 12) * rows + (8 b + token) * 12 + head % 12
        (514 BF16, its natural-log LSE in FP32 word 256): ``rows`` is the peer stride in records (12 N for the
        packed [8, N, 12, 514] buffer)."""
        batch = mSeqLens.shape[0]
        num_rows = batch * NUM_Q_TILES
        mSendW = cute.make_tensor(cute.recast_ptr(mSendF.iterator, dtype=cutlass.Int32), mSendF.layout)

        def _flat_q(t):
            # [B, Q_LEN, H, D] -> (Q_LEN*H, D, B); the flat row stride is the
            # head stride because flat_row = token * H + head.
            return cute.make_tensor(
                t.iterator,
                cute.make_layout(
                    (Q_LEN * NUM_HEADS, t.shape[3], t.shape[0]),
                    stride=(t.stride[2], t.stride[3], t.stride[0]),
                ),
            )

        def _perm(t, mode):
            return cute.make_tensor(t.iterator, cute.select(t.layout, mode=mode))

        mQL = _flat_q(mQL)
        mQR = _flat_q(mQR)
        # [num_pages, page_size, D] -> (page_size, D, num_pages)
        mCL = _perm(mCL, [1, 2, 0])
        mKR = _perm(mKR, [1, 2, 0])
        mPT = _perm(mPT, [1, 0])
        mAccO = _perm(mAccO, [1, 2, 0])
        mAccM = _perm(mAccM, [1, 0])
        mAccL = _perm(mAccL, [1, 0])

        # K viewed transposed for the PV MMA: (latent, page_size, num_pages).
        mCLT = cute.make_tensor(
            mCL.iterator, cute.select(mCL.layout, mode=[1, 0, 2])
        )
        if cutlass.const_expr(self.epi_v8 != 0):
            # latent viewed as (l 128, v 2, j 2) : (1, 256, 128): the PV tile of half j holds latent
            # [128 j, +128) (CTA 0's B half) and [256 + 128 j, +128) (CTA 1's)
            lt = mCLT.layout
            mCLT = cute.make_tensor(
                mCLT.iterator,
                cute.make_layout(
                    ((128, 2, 2), lt.shape[1], lt.shape[2]),
                    stride=((lt.stride[0], 256 * lt.stride[0], 128 * lt.stride[0]), lt.stride[1], lt.stride[2]),
                ),
            )

        cta_group = tcgen05.CtaGroup.TWO
        qk_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.acc_dtype,
            cta_group,
            self.mma_qk_tiler[:2],
        )
        pv_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype,
            OperandMajorMode.K,
            OperandMajorMode.MN,
            self.acc_dtype,
            cta_group,
            self.mma_pv_tiler[:2],
        )
        cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk), (qk_tiled_mma.thr_id.shape,)
        )

        q_latent_smem_layout_staged = sm100_utils.make_smem_layout_a(
            qk_tiled_mma,
            self.mma_qk_tiler,
            self.q_dtype,
            self.iterations_qk_latent * self.load_q_stage,
        )
        q_latent_smem_layout_staged = cute.logical_divide(
            q_latent_smem_layout_staged, (None, None, None, self.iterations_qk_latent)
        )
        q_rope_smem_layout_staged = sm100_utils.make_smem_layout_a(
            qk_tiled_mma, self.mma_qk_rope_tiler, self.q_dtype, self.load_q_stage
        )

        kc_latent_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma,
            self.mma_qk_tiler,
            self.q_dtype,
            self.iterations_qk_latent * self.load_k_stage,
        )
        kc_latent_smem_layout_staged = cute.logical_divide(
            kc_latent_smem_layout_staged, (None, None, None, self.iterations_qk_latent)
        )
        kc_page_tile = min(PAGE_SIZE, self.cta_m_rows)
        kc_latent_smem_layout_for_tma = sm100_utils.make_smem_layout(
            OperandMajorMode.K,
            (self.cta_m_rows, self.mma_qk_tiler[2]),
            self.q_dtype,
            self.iterations_qk_latent * self.load_k_stage,
        )
        kc_latent_smem_layout_for_tma = cute.tiled_divide(
            kc_latent_smem_layout_for_tma, (kc_page_tile, self.mma_qk_tiler[2])
        )
        kc_latent_smem_layout_for_tma = cute.logical_divide(
            kc_latent_smem_layout_for_tma,
            (None, None, None, self.iterations_qk_latent),
        )

        kc_rope_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma, self.mma_qk_rope_tiler, self.q_dtype, self.load_k_stage
        )
        kc_rope_smem_layout_for_tma = sm100_utils.make_smem_layout(
            OperandMajorMode.K,
            (self.cta_m_rows, self.mma_qk_rope_tiler[2]),
            self.q_dtype,
            self.iterations_qk_rope * self.load_k_stage,
        )
        kc_rope_smem_layout_for_tma = cute.tiled_divide(
            kc_rope_smem_layout_for_tma, (kc_page_tile, self.mma_qk_rope_tiler[2])
        )

        p_smem_layout_staged = sm100_utils.make_smem_layout_a(
            pv_tiled_mma,
            self.mma_pv_tiler,
            self.q_dtype,
            self.iterations_pv_k * self.p_mma_stage,
        )
        p_smem_layout_staged = cute.logical_divide(
            p_smem_layout_staged, (None, None, None, self.iterations_pv_k)
        )

        vc_smem_layout_staged = sm100_utils.make_smem_layout_b(
            pv_tiled_mma,
            self.mma_pv_tiler,
            self.q_dtype,
            self.iterations_pv_k * self.iterations_pv_n * self.load_v_stage,
        )
        vc_smem_layout_staged = cute.logical_divide(
            cute.logical_divide(
                vc_smem_layout_staged,
                (None, None, None, self.iterations_pv_k * self.iterations_pv_n),
            ),
            (None, None, None, (self.iterations_pv_n, None)),
        )
        vc_page_tile = min(PAGE_SIZE, self.mma_pv_tiler[2])
        vc_smem_layout_for_tma = sm100_utils.make_smem_layout(
            OperandMajorMode.MN,
            (self.mma_pv_tiler[1] // 2, self.mma_pv_tiler[2]),
            self.q_dtype,
            self.iterations_pv_k * self.iterations_pv_n * self.load_v_stage,
        )
        vc_smem_layout_for_tma = cute.tiled_divide(
            vc_smem_layout_for_tma,
            (pv_tiled_mma.op.shape_mnk[1] // 2, vc_page_tile),
        )
        vc_smem_layout_for_tma = cute.logical_divide(
            cute.logical_divide(
                vc_smem_layout_for_tma,
                (None, None, None, self.iterations_pv_k * self.iterations_pv_n),
            ),
            (None, None, None, (self.iterations_pv_n, None)),
        )

        tma_load_op = cpasync.CopyBulkTensorTileG2SOp(cta_group)
        tma_mc_op = cpasync.CopyBulkTensorTileG2SMulticastOp(cta_group)

        q_smem_layout = cute.select(q_latent_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_ql, tma_tensor_ql = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            mQL,
            q_smem_layout,
            self.mma_qk_tiler,
            qk_tiled_mma,
            cta_layout_vmnk.shape,
        )
        q_rope_smem_layout = cute.select(q_rope_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_qr, tma_tensor_qr = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            mQR,
            q_rope_smem_layout,
            self.mma_qk_rope_tiler,
            qk_tiled_mma,
            cta_layout_vmnk.shape,
        )
        tma_atom_cl, tma_tensor_cl = self._paged_tma_atom(
            tma_mc_op,
            mCL,
            cute.select(kc_latent_smem_layout_for_tma, mode=[0]),
            (self.mma_qk_tiler[1], self.mma_qk_tiler[2]),
            qk_tiled_mma,
            True,
        )
        tma_atom_kr, tma_tensor_kr = self._paged_tma_atom(
            tma_mc_op,
            mKR,
            cute.select(kc_rope_smem_layout_for_tma, mode=[0]),
            (self.mma_qk_rope_tiler[1], self.mma_qk_rope_tiler[2]),
            qk_tiled_mma,
            True,
        )
        tma_atom_clt, tma_tensor_clt = self._paged_tma_atom(
            tma_mc_op,
            mCLT,
            cute.select(vc_smem_layout_for_tma, mode=[0]),
            (self.mma_pv_tiler[1], self.mma_pv_tiler[2]),
            pv_tiled_mma,
            False,
        )

        # pair_merge: the partner's partial slice (64 rows x 512 BF16 = 8 boxes of 64 x 64, 128B-swizzled,
        # K-major) into the free K stages, one TMA per box
        po_smem_layout = sm100_utils.make_smem_layout(OperandMajorMode.K, (64, 64), self.o_dtype, 8)
        tma_atom_po, tma_tensor_po = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mAccO, cute.select(po_smem_layout, mode=[0, 1]), (64, 64)
        )

        n_cta = cute.size(qk_tiled_mma.thr_id.shape)
        q_bytes = (
            cute.size_in_bytes(self.q_dtype, q_smem_layout)
            * n_cta
            * self.iterations_qk_latent
            + cute.size_in_bytes(self.q_dtype, q_rope_smem_layout)
            * n_cta
            * self.iterations_qk_rope
        )
        k_bytes = (
            cute.size_in_bytes(
                self.q_dtype, cute.select(kc_latent_smem_layout_staged, mode=[0, 1, 2])
            )
            * n_cta
            * self.iterations_qk_latent
            + cute.size_in_bytes(
                self.q_dtype, cute.select(kc_rope_smem_layout_staged, mode=[0, 1, 2])
            )
            * n_cta
            * self.iterations_qk_rope
        )
        v_bytes = (
            cute.size_in_bytes(
                self.q_dtype, cute.select(vc_smem_layout_staged, mode=[0, 1, 2])
            )
            * n_cta
            * self.iterations_pv_n
            * self.iterations_pv_k
        )
        self.tma_q_bytes = q_bytes
        self.tma_k_bytes = k_bytes
        self.tma_v_bytes = v_bytes

        # The 1024-aligned operand tiles come first so the barriers and the
        # small exchange buffers pack behind them without alignment padding;
        # the whole structure sits within ~1KB of the SMEM limit.
        @cute.struct
        class SharedStorage:
            smem_p: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, cute.cosize(p_smem_layout_staged)],
                1024,
            ]
            smem_kl: cute.struct.Align[
                cute.struct.MemRange[
                    self.q_dtype, cute.cosize(kc_latent_smem_layout_staged)
                ],
                1024,
            ]
            smem_kr: cute.struct.Align[
                cute.struct.MemRange[
                    self.q_dtype, cute.cosize(kc_rope_smem_layout_staged)
                ],
                1024,
            ]
            smem_ql: cute.struct.Align[
                cute.struct.MemRange[
                    self.q_dtype, cute.cosize(q_latent_smem_layout_staged)
                ],
                1024,
            ]
            smem_qr: cute.struct.Align[
                cute.struct.MemRange[
                    self.q_dtype, cute.cosize(q_rope_smem_layout_staged)
                ],
                1024,
            ]
            smem_v: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, cute.cosize(vc_smem_layout_staged)],
                1024,
            ]
            load_q_mbar: cute.struct.MemRange[cutlass.Int64, self.load_q_stage * 2]
            load_k_mbar: cute.struct.MemRange[cutlass.Int64, self.load_k_stage * 2]
            load_v_mbar: cute.struct.MemRange[cutlass.Int64, self.load_v_stage * 2]
            mma_s_mbar: cute.struct.MemRange[cutlass.Int64, self.mma_s_stage * 2]
            p_mma_mbar: cute.struct.MemRange[cutlass.Int64, self.p_mma_stage * 2]
            p_cor_mbar: cute.struct.MemRange[cutlass.Int64, self.p_cor_stage * 2]
            mma_o_mbar: cute.struct.MemRange[cutlass.Int64, self.mma_o_stage * 2]
            # the two softmax groups' row-max exchange buffers (group g: elements 128 g .. 128 g + 127)
            softmax_exchange: cute.struct.MemRange[
                self.acc_dtype, 2 * self.num_compute_warps * self.threads_per_warp
            ]
            # Running row max handed from one softmax group to the other, one
            # entry per query row of this CTA and per group.
            max_chain: cute.struct.MemRange[self.acc_dtype, 2 * (M_TILE // 2)]
            # the correction warps' row-sum exchange (128 floats) and, with epi_v8, their boundary-sector
            # messages (64 rows x 4 words)
            epilogue_exchange: cute.struct.Align[cute.struct.MemRange[
                self.acc_dtype, 2 * self.num_compute_warps * self.threads_per_warp
            ], 16]
            tmem_dealloc_mbar: cutlass.Int64
            # pair_merge: the partner partial's TMA completion (one use per CTA: at most one merge segment)
            pm_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        softmax_scale_log2 = softmax_scale * LOG2_E

        # Schedule setup: one small CTA turns the per-request lengths into the
        # flattened tile list, the equal-work cluster spans and the partial-slot
        # table.  It is a separate launch because the attention kernel needs the
        # whole table resident before its first work item.
        if cutlass.const_expr(not self.external_schedule):
          self.setup_kernel(
            mSeqLens,
            mCausal,
            mKb,
            mNpg,
            mReqCum,
            mReqI0,
            mReqNsp,
            mReqSlot,
            mBounds,
            mFirstReq,
            cp_rank,
            batch,
          ).launch(
            grid=(1, 1, 1),
            block=(SETUP_THREADS, 1, 1),
            stream=stream,
            use_pdl=bool(self.use_pdl),
          )

        self.attn_kernel(
            qk_tiled_mma,
            pv_tiled_mma,
            tma_atom_ql,
            tma_tensor_ql,
            tma_atom_qr,
            tma_tensor_qr,
            tma_atom_cl,
            tma_tensor_cl,
            tma_atom_kr,
            tma_tensor_kr,
            tma_atom_clt,
            tma_tensor_clt,
            tma_atom_po,
            tma_tensor_po,
            mPT,
            mSendB,
            mSendF,
            mSendW,
            rows,
            mAccO,
            mAccM,
            mAccL,
            mKb,
            mNpg,
            mCausal,
            mReqCum,
            mReqI0,
            mReqNsp,
            mReqSlot,
            mBounds,
            mFirstReq,
            mFirstPage,
            mFlags,
            cp_rank,
            softmax_scale_log2,
            q_latent_smem_layout_staged,
            q_rope_smem_layout_staged,
            kc_latent_smem_layout_staged,
            kc_rope_smem_layout_staged,
            p_smem_layout_staged,
            vc_smem_layout_staged,
            kc_latent_smem_layout_for_tma,
            kc_rope_smem_layout_for_tma,
            vc_smem_layout_for_tma,
            cta_layout_vmnk,
            SharedStorage,
        ).launch(
            grid=(self.cluster_shape_mnk[0], self.num_clusters, 1),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape_mnk,
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=bool(self.use_pdl),
        )

        import os as _os
        if cutlass.const_expr(_os.environ.get("K3_NORED", "0") != "1"):
          self.reduce_kernel(
            mSendB,
            mSendF,
            mSendW,
            rows,
            mAccO,
            mAccM,
            mAccL,
            mReqNsp,
            mReqSlot,
            softmax_scale_log2,
            num_rows * (M_TILE // self.red_rows) * (LATENT // RED_QUARTER),
            mRedList,
        ).launch(
            grid=(self._compact_grid() if cutlass.const_expr(self.compact_reduce)
                  else cutlass.min(num_rows * (M_TILE // self.red_rows) * (LATENT // RED_QUARTER), self.red_ctas),
                  1, 1),
            block=(self.red_threads, 1, 1),
            smem=self._red_smem_bytes(),
            stream=stream,
            use_pdl=bool(self.use_pdl),
            **({"min_blocks_per_mp": self.red_minctas, "preferred_smem_carveout": 100}
               if self.red_minctas > 0 else {}),
        )

    def _red_smem_bytes(self):
        """The async reduction's staging: per slot of a batch each thread's 64-byte chunk and its row's
        max / sum (red_async > 0), or the slot's [128 rows x 128 latent] quarter plus [2 x 128] max / sum
        (red_async < 0, the coalesced layout)."""
        if self.red_async == 0:
            return 0
        if self.red_async < 0 and self.red_ring > 0:
            # O ring [R][rows][128] BF16, (max, sum) [rows][2][G] and weights [G][rows] FP32, max / sum [rows]
            return (self.red_ring * self.red_rows * RED_QUARTER * 2 + 3 * self.red_rows * self.num_groups * 4
                    + 2 * self.red_rows * 4 + 64)
        if self.red_async < 0:
            return -self.red_async * (self.red_rows * RED_QUARTER * 2 + 2 * self.red_rows * 4)
        return self.red_async * self.red_threads * (RED_CHUNK * 2 + 8)

    def _compact_grid(self):
        """Reduction grid in compact mode: each of the G - 1 span cuts splits at most one request, so at most
        G - 1 requests need merging -- one CTA per possible item (red_ctas caps it: persistent beyond)."""
        n = max(1, self.num_groups - 1) * NUM_Q_TILES * (M_TILE // self.red_rows) * (LATENT // RED_QUARTER)
        return min(n, self.red_ctas)

    @cute.jit
    def _paged_tma_atom(
        self,
        tma_load_op,
        gmem: cute.Tensor,
        smem_layout: cute.Layout,
        mma_tiler,
        tiled_mma: cute.TiledMma,
        is_k_load: bool,
    ):
        """TMA atom over a paged pool whose page index is a runtime coordinate."""
        ident = cute.make_identity_layout(gmem.shape)
        g_tile = cute.composition(ident, mma_tiler)
        cta_mn = mma_tiler[0] // tiled_mma.thr_id.shape
        cta_v_map = cute.flat_divide(g_tile, (cta_mn,))
        cta_v_map = cute.select(cta_v_map, mode=[0, 2])
        page_tile = (
            min(PAGE_SIZE, cta_mn) if is_k_load else min(PAGE_SIZE, mma_tiler[1])
        )
        cta_v_map = cute.zipped_divide(
            cta_v_map,
            (page_tile, mma_tiler[1]) if is_k_load else (cta_mn, page_tile),
        )
        cta_v_map = cute.select(cta_v_map, mode=[0])
        from cutlass._mlir.dialects import cute_nvgpu as _cute_nvgpu_ir

        res = _cute_nvgpu_ir.atom_make_non_exec_tiled_tma_load(
            gmem.value,
            smem_layout.value,
            cta_v_map,
            tma_load_op._to_ir(),
            num_multicast=1,
        )
        is_mc = isinstance(tma_load_op, cpasync.CopyBulkTensorTileG2SMulticastOp)
        if cutlass.const_expr(is_mc):
            # Full boxes, issued by one CTA per box with a multicast mask;
            # the boxes of a tile are spread over the pairs of the cluster.
            return (
                cute.CopyAtom(
                    tma_load_op,
                    cpasync.CopyBulkTensorTileG2SMulticastNonExecTrait(res[0]),
                ),
                res[1],
            )
        return (
            cute.CopyAtom(
                tma_load_op, cpasync.CopyBulkTensorTileG2SNonExecTrait(res[0])
            ),
            res[1],
        )

    # --------------------------------------------------------------- schedule

    @cute.kernel
    def setup_kernel(
        self,
        mSeqLens: cute.Tensor,
        mCausal: cute.Tensor,
        mKb: cute.Tensor,
        mNpg: cute.Tensor,
        mReqCum: cute.Tensor,
        mReqI0: cute.Tensor,
        mReqNsp: cute.Tensor,
        mReqSlot: cute.Tensor,
        mBounds: cute.Tensor,
        mFirstReq: cute.Tensor,
        cp_rank: cutlass.Int32,
        batch: cutlass.Int32,
    ):
        """Build the equal-work group schedule from the per-request lengths.

        Spans are cut in a *cost* space where each request carries
        ``ITEM_COST`` extra units on top of its tiles.  A batch whose short
        requests all land at the end -- what ``quarterhot`` and ``onehot``
        produce -- otherwise gives the last group the same tile count but many
        more request switches, and that group sets the makespan.  Cutting in
        cost space and mapping the cut back onto the tile list keeps the group
        spans contiguous in tiles while charging for the switches.

        """
        tidx, _, _ = cute.arch.thread_idx()
        # Keep the PDL chain transitive: this grid must not complete before its predecessor (the Q
        # producer), or the attention grid's wait on it would not cover Q.
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        self.build_schedule(
            tidx, mSeqLens, mCausal, mKb, mNpg, mReqCum, mReqI0, mReqNsp, mReqSlot,
            mBounds, mFirstReq, cp_rank, batch, None,
        )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _sbar(self, sync_bar: cutlass.Constexpr = 0):
        """The schedule build's CTA barrier: the whole CTA (0), or named barrier ``sync_bar`` over the
        ``SETUP_THREADS`` threads that build (a CTA with more threads, e.g. a GEMM's extra pair)."""
        if cutlass.const_expr(sync_bar == 0):
            cute.arch.barrier()
        else:
            cute.arch.barrier(barrier_id=sync_bar, number_of_threads=SETUP_THREADS)

    @cute.jit
    def build_schedule(
        self, tidx, mSeqLens, mCausal, mKb, mNpg, mReqCum, mReqI0, mReqNsp, mReqSlot,
        mBounds, mFirstReq, cp_rank, batch, mRedList=None, sync_bar: cutlass.Constexpr = 0,
        mPT=None, mFirstPage=None,
    ):
        """The body of ``setup_kernel``: ``SETUP_THREADS`` threads of one CTA (also run as an extra CTA of
        the kernel that produces K, off the attention's critical path; see ``external_schedule``).  Threads
        0 .. SETUP_THREADS - 1 call it; ``sync_bar`` > 0 syncs them on that named barrier instead of the CTA's."""
        G = cutlass.Int32(self.num_groups)
        C = cutlass.Int32(self.item_cost)
        NT = SETUP_THREADS

        smem = utils.SmemAllocator()

        def _arr(n):
            return smem.allocate_tensor(
                cutlass.Int32, cute.make_layout(n), byte_alignment=16
            )

        s_nt = _arr(NT)
        s_scan = _arr(NT)
        s_wscan = _arr(NT)
        s_tmp = _arr(NT)
        s_cum = _arr(NT + 2)
        s_wcum = _arr(NT + 2)
        s_bounds = _arr(NT + 2)

        nt = cutlass.Int32(0)
        if tidx < batch:
            k_phys = mSeqLens[tidx]
            # Largest rank-local key index the newest query token can see:
            # global position W*j + rank <= G - 1.
            bound = (mCausal[tidx] - 1 - cp_rank) // self.cp_world + 1
            bound = cutlass.max(bound, cutlass.Int32(0))
            keff = cutlass.min(k_phys, bound)
            mKb[tidx] = keff
            # Never let a request round down to zero pages or zero tiles: a
            # work item with no tiles would leave the epilogue waiting on an
            # accumulator the PV MMA never produced.
            mNpg[tidx] = cutlass.max(
                (k_phys + PAGE_SIZE - 1) // PAGE_SIZE, cutlass.Int32(1)
            )
            nt = cutlass.max((keff + TILE_N - 1) // TILE_N, cutlass.Int32(1))
        s_nt[tidx] = nt
        s_scan[tidx] = nt
        s_wscan[tidx] = nt + C if tidx < batch else cutlass.Int32(0)
        self._sbar(sync_bar)

        d = 1
        while d < NT:
            v = s_scan[tidx]
            w = s_wscan[tidx]
            if tidx >= d:
                v = v + s_scan[tidx - d]
                w = w + s_wscan[tidx - d]
            self._sbar(sync_bar)
            s_scan[tidx] = v
            s_wscan[tidx] = w
            self._sbar(sync_bar)
            d = d * 2

        total = s_scan[NT - 1]
        wtotal = s_wscan[NT - 1]

        if tidx < batch:
            c0 = s_scan[tidx] - nt
            s_cum[tidx] = c0
            s_wcum[tidx] = s_wscan[tidx] - (nt + C)
            mReqCum[tidx] = c0
        if tidx == 0:
            s_cum[batch] = total
            s_cum[batch + 1] = total + 1
            s_wcum[batch] = wtotal
            s_wcum[batch + 1] = wtotal + 1
            mReqCum[batch] = total
            mReqCum[batch + 1] = total + 1
        self._sbar(sync_bar)

        if cutlass.const_expr(self.sched_v2):
            self._cuts_v2(tidx, s_nt, s_cum, s_tmp, s_bounds, mBounds, G, total, batch, NT, sync_bar)
        # Cost-space cut mapped back to a tile index.
        if cutlass.const_expr(not self.sched_v2):
            if tidx <= G:
                btile = total
                if tidx < G:
                    pw = cutlass.Int32(
                        (cutlass.Int64(tidx) * cutlass.Int64(wtotal))
                        // cutlass.Int64(G)
                    )
                    lo = cutlass.Int32(0)
                    hi = batch
                    while lo < hi:
                        mid = (lo + hi) >> 1
                        if s_wcum[mid + 1] <= pw:
                            lo = mid + 1
                        else:
                            hi = mid
                    off = cutlass.min(
                        cutlass.max(pw - s_wcum[lo], cutlass.Int32(0)), s_nt[lo]
                    )
                    # A cut within ``snap`` tiles of a request boundary moves onto it: the request then
                    # is not split (no partial write, no merge in the reduction kernel), at the price of
                    # at most ``snap`` tiles of imbalance.  Snapping back is tried first, which keeps
                    # consecutive cuts ordered.
                    if cutlass.const_expr(self.snap > 0):
                        if off <= self.snap:
                            off = cutlass.Int32(0)
                        elif s_nt[lo] - off <= self.snap:
                            off = s_nt[lo]
                    btile = s_cum[lo] + off
                s_bounds[tidx] = btile
                mBounds[tidx] = btile
            self._sbar(sync_bar)

        if tidx < G:
            c = s_bounds[tidx]
            lo = cutlass.Int32(0)
            hi = batch
            while lo < hi:
                mid = (lo + hi) >> 1
                if s_cum[mid + 1] <= c:
                    lo = mid + 1
                else:
                    hi = mid
            mFirstReq[tidx] = lo
            if cutlass.const_expr(mFirstPage is not None):
                # the page ids of the group's first two tiles (both CTAs of a pair: 4 consecutive pages from
                # the group's first tile of its first request), clamped like the loaders clamp them
                if lo < batch:
                    t0f = c - s_cum[lo]
                    npgf = cutlass.max((mSeqLens[lo] + PAGE_SIZE - 1) // PAGE_SIZE, cutlass.Int32(1))
                    for i in cutlass.range_constexpr(4):
                        mFirstPage[4 * tidx + i] = mPT[lo, cutlass.min(t0f * PAGES_PER_TILE + i, npgf - 1)]

        n_split = cutlass.Int32(0)
        if tidx < batch:
            c0 = s_cum[tidx]
            c1 = s_cum[tidx + 1]
            i0 = cutlass.Int32(0)
            if c1 > c0:
                i0 = self._group_of(s_bounds, G, c0)
                i1 = self._group_of(s_bounds, G, c1 - 1)
                n_split = i1 - i0 + 1
            mReqI0[tidx] = i0
            mReqNsp[tidx] = n_split
        s_tmp[tidx] = n_split
        self._sbar(sync_bar)

        d = 1
        while d < NT:
            v = s_tmp[tidx]
            if tidx >= d:
                v = v + s_tmp[tidx - d]
            self._sbar(sync_bar)
            s_tmp[tidx] = v
            self._sbar(sync_bar)
            d = d * 2

        if tidx < batch:
            mReqSlot[tidx] = (s_tmp[tidx] - n_split) * NUM_Q_TILES
        self._sbar(sync_bar)

        if cutlass.const_expr(self.compact_reduce):
            # The requests the reduction must merge (split over more than one group), compacted:
            # mRedList[0] = their count, mRedList[1 + i] = request index of the i-th one.
            is_split = cutlass.Int32(0)
            if tidx < batch:
                if n_split > (2 if self.pair_merge else 1):
                    is_split = cutlass.Int32(1)
            s_tmp[tidx] = is_split
            self._sbar(sync_bar)
            d = 1
            while d < NT:
                v = s_tmp[tidx]
                if tidx >= d:
                    v = v + s_tmp[tidx - d]
                self._sbar(sync_bar)
                s_tmp[tidx] = v
                self._sbar(sync_bar)
                d = d * 2
            if is_split == 1:
                mRedList[s_tmp[tidx]] = tidx
            if tidx == NT - 1:
                mRedList[0] = s_tmp[tidx]
            self._sbar(sync_bar)

    @cute.jit
    def _req_of(self, s_cum, batch, x):
        """Request whose tiles contain tile ``x`` (largest r < batch with s_cum[r] <= x)."""
        lo = cutlass.Int32(0)
        hi = batch - 1
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if s_cum[mid] <= x:
                lo = mid
            else:
                hi = mid - 1
        return lo

    @cute.jit
    def _cuts_v2(self, tidx, s_nt, s_cum, s_tmp, s_bounds, mBounds, G, total, batch, NT,
                 sync_bar: cutlass.Constexpr = 0):
        B16 = cutlass.Int32(self.seg_cost16)
        T16 = (cutlass.Int32(16) * total + B16 * (batch + G - 1) + G - 1) // G
        # s_tmp[g] (split) and s_tmp[64 + g] (no split): bound of group g, g <= G (G < 64)
        if tidx <= G:
            x_sp = total
            x_ns = total
            if tidx == 0:
                x_sp = cutlass.Int32(0)
                x_ns = cutlass.Int32(0)
            elif tidx < G:
                P = tidx * T16 - B16 * (tidx - 1)
                lo = cutlass.Int32(0)
                hi = batch - 1
                while lo < hi:
                    mid = (lo + hi + 1) >> 1
                    if cutlass.Int32(16) * s_cum[mid] + B16 * mid <= P:
                        lo = mid
                    else:
                        hi = mid - 1
                r = lo
                tz = cutlass.Int32(16) * s_cum[r] + B16 * (r + 1)
                off = cutlass.Int32(0)
                if P >= tz:
                    off = cutlass.min((P - tz) // 16, s_nt[r])
                n = s_nt[r]
                x_ns = s_cum[r]
                if 2 * off >= n:
                    x_ns = s_cum[r] + n
                if cutlass.const_expr(self.snap > 0):
                    if off <= self.snap:
                        off = cutlass.Int32(0)
                    elif n - off <= self.snap:
                        off = n
                x_sp = s_cum[r] + off
            s_tmp[tidx] = x_sp
            s_tmp[64 + tidx] = x_ns
        self._sbar(sync_bar)
        # The reduction counts every group between a request's first and last one: an empty group inside a
        # request (two cuts on one tile, when the cut spacing is under one tile: tiny batches) would leave
        # an unwritten partial slot in its merge.  Thread 0 keeps the split partition's bounds monotonic
        # and moves such a cut one tile on (an empty group at a request boundary is harmless).
        if tidx == 0:
            prev = cutlass.Int32(0)
            for g in cutlass.range_constexpr(1, self.num_groups):
                x = cutlass.max(s_tmp[g], prev)
                if x == prev and prev < total:
                    if s_cum[self._req_of(s_cum, batch, prev)] != prev:
                        x = prev + 1
                s_tmp[g] = x
                prev = x
        self._sbar(sync_bar)
        # each partition's largest group cost (group g: [b_g, b_g+1))
        c_sp = cutlass.Int32(0)
        c_ns = cutlass.Int32(0)
        if tidx < G:
            for v in cutlass.range_constexpr(2):
                b0 = s_tmp[64 * v + tidx]
                b1 = s_tmp[64 * v + tidx + 1]
                c = cutlass.Int32(0)
                if b1 > b0:
                    segs = self._req_of(s_cum, batch, b1 - 1) - self._req_of(s_cum, batch, b0) + 1
                    c = cutlass.Int32(16) * (b1 - b0) + B16 * segs
                if cutlass.const_expr(v == 0):
                    c_sp = c
                else:
                    c_ns = c
        c_sp = cute.arch.warp_reduction(c_sp, lambda a, b: cutlass.max(a, b))
        c_ns = cute.arch.warp_reduction(c_ns, lambda a, b: cutlass.max(a, b))
        # G <= 32: lane 0 of warp 0 holds both maxima
        if tidx == 0:
            s_tmp[127] = cutlass.Int32(0)
            if c_ns <= c_sp + cutlass.Int32(self.red_pen16):
                s_tmp[127] = cutlass.Int32(1)
        self._sbar(sync_bar)
        use_ns = s_tmp[127]
        if tidx <= G:
            btile = s_tmp[tidx]
            if use_ns == 1:
                btile = s_tmp[64 + tidx]
            s_bounds[tidx] = btile
            mBounds[tidx] = btile
        self._sbar(sync_bar)

    @cute.jit
    def _group_of(self, s_bounds, G, c):
        """Smallest group whose span end exceeds tile ``c``."""
        lo = cutlass.Int32(0)
        hi = G - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            if s_bounds[mid + 1] <= c:
                lo = mid + 1
            else:
                hi = mid
        return lo

    @cute.kernel
    def attn_kernel(
        self,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tma_atom_ql: cute.CopyAtom,
        mQL: cute.Tensor,
        tma_atom_qr: cute.CopyAtom,
        mQR: cute.Tensor,
        tma_atom_cl: cute.CopyAtom,
        mCL: cute.Tensor,
        tma_atom_kr: cute.CopyAtom,
        mKR: cute.Tensor,
        tma_atom_clt: cute.CopyAtom,
        mCLT: cute.Tensor,
        tma_atom_po: cute.CopyAtom,
        mPO: cute.Tensor,
        mPT: cute.Tensor,
        mSendB: cute.Tensor,
        mSendF: cute.Tensor,
        mSendW: cute.Tensor,
        rows: cutlass.Int32,
        mAccO: cute.Tensor,
        mAccM: cute.Tensor,
        mAccL: cute.Tensor,
        mKb: cute.Tensor,
        mNpg: cute.Tensor,
        mCausal: cute.Tensor,
        mReqCum: cute.Tensor,
        mReqI0: cute.Tensor,
        mReqNsp: cute.Tensor,
        mReqSlot: cute.Tensor,
        mBounds: cute.Tensor,
        mFirstReq: cute.Tensor,
        mFirstPage: cute.Tensor,
        mFlags: cute.Tensor,
        cp_rank: cutlass.Int32,
        softmax_scale_log2: cutlass.Float32,
        q_latent_smem_layout_staged: cute.ComposedLayout,
        q_rope_smem_layout_staged: cute.ComposedLayout,
        kc_latent_smem_layout_staged: cute.ComposedLayout,
        kc_rope_smem_layout_staged: cute.ComposedLayout,
        p_smem_layout_staged: cute.ComposedLayout,
        vc_smem_layout_staged: cute.ComposedLayout,
        kc_latent_smem_layout_for_tma: cute.ComposedLayout,
        kc_rope_smem_layout_for_tma: cute.ComposedLayout,
        vc_smem_layout_for_tma: cute.ComposedLayout,
        cta_layout_vmnk: cute.Layout,
        SharedStorage: cutlass.Constexpr,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        cta_v = bidx % cute.size(tiled_mma_qk.thr_id.shape)
        if tidx == 0:
            self._ev(1, 0)
            if cutlass.const_expr(self.trace[0] != 0):
                bx_, by_, bz_ = cute.arch.block_idx()
                gx_, gy_, _ = cute.arch.grid_dim()
                trace_cute.value(self.trace[0], self.trace[1], 2, bx_ + gx_ * (by_ + gy_ * bz_),
                                 cute.arch.smid())
        is_leader_cta = cta_v == 0
        pair = bidx // cute.size(tiled_mma_qk.thr_id.shape)
        cluster_id = bidy
        group_id = cluster_id // self.clusters_per_group
        qtile = (cluster_id % self.clusters_per_group) * self.mc_pairs + pair
        # K/V boxes are multicast to the CTAs of this rank across the pairs.
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        mc_mask = cpasync.create_tma_multicast_mask(
            cta_layout_vmnk, cta_layout_vmnk.get_flat_coord(cta_rank), 1
        )

        if warp_idx == self.mma_qk_warp_id:
            cpasync.prefetch_descriptor(tma_atom_ql)
            cpasync.prefetch_descriptor(tma_atom_qr)
            cpasync.prefetch_descriptor(tma_atom_cl)
            cpasync.prefetch_descriptor(tma_atom_kr)
            cpasync.prefetch_descriptor(tma_atom_clt)

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)

        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_ptr_bar,
            allocator_warp_id=self.mma_pv_warp_id,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )

        load_q_pipeline = self._make_tma_pipeline(
            storage.load_q_mbar.data_ptr(),
            cta_layout_vmnk,
            self.load_q_stage,
            self.tma_q_bytes,
            (1, 0),
            1,
        )
        # K and V stages are shared by the pairs of the cluster: every pair's
        # MMA release is multicast to all CTAs, and a stage is free once all
        # ``mc_pairs`` releases have arrived.
        load_k_pipeline = self._make_tma_pipeline(
            storage.load_k_mbar.data_ptr(),
            cta_layout_vmnk,
            self.load_k_stage,
            self.tma_k_bytes,
            (0, 1),
            self.mc_pairs,
        )
        load_v_pipeline = self._make_tma_pipeline(
            storage.load_v_mbar.data_ptr(),
            cta_layout_vmnk,
            self.load_v_stage,
            self.tma_v_bytes,
            (0, 1),
            self.mc_pairs,
        )
        mma_s_pipeline = self._make_umma_async_pipeline(
            storage.mma_s_mbar.data_ptr(), cta_layout_vmnk, self.mma_s_stage
        )
        p_mma_pipeline = self._make_async_umma_pipeline(
            storage.p_mma_mbar.data_ptr(), cta_layout_vmnk, self.p_mma_stage
        )
        p_cor_pipeline = self._make_async_pipeline(
            storage.p_cor_mbar.data_ptr(), self.p_cor_stage
        )
        mma_o_pipeline = self._make_umma_async_pipeline(
            storage.mma_o_mbar.data_ptr(), cta_layout_vmnk, self.mma_o_stage
        )

        if cutlass.const_expr(self.pair_merge):
            if warp_idx == self.correction_warp_ids[0]:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(storage.pm_mbar.ptr, 1)
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mnk, is_relaxed=True)

        sQ = storage.smem_ql.get_tensor(
            q_latent_smem_layout_staged.outer, swizzle=q_latent_smem_layout_staged.inner
        )
        sQR = storage.smem_qr.get_tensor(
            q_rope_smem_layout_staged.outer, swizzle=q_rope_smem_layout_staged.inner
        )
        sK = storage.smem_kl.get_tensor(
            kc_latent_smem_layout_staged.outer,
            swizzle=kc_latent_smem_layout_staged.inner,
        )
        sKR = storage.smem_kr.get_tensor(
            kc_rope_smem_layout_staged.outer, swizzle=kc_rope_smem_layout_staged.inner
        )
        sK_tma = storage.smem_kl.get_tensor(
            kc_latent_smem_layout_for_tma.outer,
            swizzle=kc_latent_smem_layout_for_tma.inner,
        )
        sKR_tma = storage.smem_kr.get_tensor(
            kc_rope_smem_layout_for_tma.outer, swizzle=kc_rope_smem_layout_for_tma.inner
        )
        sV = storage.smem_v.get_tensor(
            vc_smem_layout_staged.outer, swizzle=vc_smem_layout_staged.inner
        )
        sV_tma = storage.smem_v.get_tensor(
            vc_smem_layout_for_tma.outer, swizzle=vc_smem_layout_for_tma.inner
        )
        sP = storage.smem_p.get_tensor(
            p_smem_layout_staged.outer, swizzle=p_smem_layout_staged.inner
        )
        n_ct = self.num_compute_warps * self.threads_per_warp
        smem_softmax_both = storage.softmax_exchange.get_tensor(cute.make_layout((n_ct, 2), stride=(1, n_ct)))
        smem_softmax = smem_softmax_both[None, 0]
        smem_softmax2 = smem_softmax_both[None, 1]
        smem_chain = storage.max_chain.get_tensor(
            cute.make_layout((M_TILE // 2, 2))
        )
        smem_epi = storage.epilogue_exchange.get_tensor(
            cute.make_layout(self.num_compute_warps * self.threads_per_warp)
        )
        smem_x = cute.make_tensor(
            cute.recast_ptr(storage.epilogue_exchange.data_ptr(), dtype=cutlass.Int32),
            cute.make_layout(2 * self.num_compute_warps * self.threads_per_warp),
        )

        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mnk)

        # Everything above only touches this CTA's own SMEM/TMEM, so under PDL it
        # overlaps the schedule kernel; the schedule tables are read after this.
        if cutlass.const_expr(self.use_pdl):
            if cutlass.const_expr(not self.early_start):
                cute.arch.griddepcontrol_wait()
            # The reduction grid may launch now; its blocks wait on their own
            # griddepcontrol.wait until this grid has completed and flushed.
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(not self.early_start):
            if tidx == 0:
                self._ev(1, 1)

        lo_init = mBounds[group_id]
        hi_init = mBounds[group_id + 1]
        req_init = mFirstReq[group_id]
        fp = [cutlass.Int32(-1)] * 4
        if cutlass.const_expr(self.early_pages != 0):
            if warp_idx == self.load_k_warp_id or warp_idx == self.load_v_warp_id:
                fp = [mFirstPage[4 * group_id + i] for i in range(4)]

        # ---------------------------------------------------------------- load K
        if warp_idx == self.load_k_warp_id:
            if cutlass.const_expr(self.use_reg_hints):
                _setmaxregister_decrease(self.other_reg_num)
            q_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.load_q_stage
            )
            k_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.load_k_stage
            )
            lo = lo_init
            req = req_init
            seg = cutlass.Int32(0)
            while lo < hi_init:
                c0 = mReqCum[req]
                c1 = mReqCum[req + 1]
                t0 = cutlass.max(lo, c0) - c0
                t1 = cutlass.min(hi_init, c1) - c0
                pmx = None
                if cutlass.const_expr(self.pair_merge and self.pm_pf == "kload"):
                    # a merging segment (2-way split, this group holds the first tiles): prefetch the partner's
                    # partial into L2 when issuing its 4th-last K tile
                    pf_at = cutlass.Int32(-1)
                    if mReqNsp[req] == 2:
                        if group_id == mReqI0[req]:
                            pf_at = cutlass.max(t1 - 4, t0)
                    pmx = (pf_at, mReqSlot[req] + qtile, mFlags, mAccO)
                q_state, k_state = self._load_k_row(
                    tiled_mma_qk,
                    tma_atom_ql, mQL, tma_atom_qr, mQR,
                    tma_atom_cl, mCL, tma_atom_kr, mKR,
                    mPT, mNpg, sQ, sQR, sK_tma, sKR_tma,
                    load_q_pipeline, load_k_pipeline, q_state, k_state,
                    req, qtile, cta_v, t0, t1, pair, mc_mask, seg, fp, pmx,
                )
                lo = c0 + t1
                req = req + 1
                seg = seg + 1
            load_q_pipeline.producer_tail(q_state)
            load_k_pipeline.producer_tail(k_state)

        # ---------------------------------------------------------------- load V
        if warp_idx == self.load_v_warp_id:
            if cutlass.const_expr(self.use_reg_hints):
                _setmaxregister_decrease(self.other_reg_num)
            v_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.load_v_stage
            )
            lo = lo_init
            req = req_init
            seg = cutlass.Int32(0)
            while lo < hi_init:
                c0 = mReqCum[req]
                c1 = mReqCum[req + 1]
                t0 = cutlass.max(lo, c0) - c0
                t1 = cutlass.min(hi_init, c1) - c0
                v_state = self._load_v_row(
                    tiled_mma_pv, tma_atom_clt, mCLT, mPT, mNpg, sV_tma,
                    load_v_pipeline, v_state, req, cta_v, t0, t1, pair, mc_mask, seg, fp,
                )
                lo = c0 + t1
                req = req + 1
                seg = seg + 1
            load_v_pipeline.producer_tail(v_state)

        # ---------------------------------------------------------------- MMA QK
        # QK and PV run on separate warps so the tensor core can start the next
        # tile's Q*K^T while this tile's softmax is still producing P.  Fusing
        # them into one warp stalls the MMA on every softmax.
        if warp_idx == self.mma_qk_warp_id:
            if cutlass.const_expr(self.use_reg_hints):
                _setmaxregister_decrease(self.other_reg_num)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

            q_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.load_q_stage
            )
            k_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.load_k_stage
            )
            s_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.mma_s_stage
            )
            qk = SimpleNamespace(
                tSrQ=tiled_mma_qk.make_fragment_A(sQ),
                tSrQR=tiled_mma_qk.make_fragment_A(sQR),
                tSrK=tiled_mma_qk.make_fragment_B(sK),
                tSrKR=tiled_mma_qk.make_fragment_B(sKR),
                tStS_staged=self._tmem_s(tiled_mma_qk, tmem_ptr),
                load_q_pipeline=load_q_pipeline,
                load_k_pipeline=load_k_pipeline,
                mma_s_pipeline=mma_s_pipeline,
            )
            if is_leader_cta:
                lo = lo_init
                req = req_init
                seg = cutlass.Int32(0)
                while lo < hi_init:
                    c0 = mReqCum[req]
                    c1 = mReqCum[req + 1]
                    t0 = cutlass.max(lo, c0) - c0
                    t1 = cutlass.min(hi_init, c1) - c0
                    tiled_mma_qk, q_state, k_state, s_state = self._mma_qk_row(
                        qk, tiled_mma_qk, t1 - t0, q_state, k_state, s_state, seg
                    )
                    lo = c0 + t1
                    req = req + 1
                    seg = seg + 1
            mma_s_pipeline.producer_tail(s_state)

        # ---------------------------------------------------------------- MMA PV
        if warp_idx == self.mma_pv_warp_id:
            if cutlass.const_expr(self.use_reg_hints):
                _setmaxregister_decrease(self.other_reg_num)
            tmem.allocate(512)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

            v_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.load_v_stage
            )
            p_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.p_mma_stage
            )
            o_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.mma_o_stage
            )
            pv = SimpleNamespace(
                tOrP=tiled_mma_pv.make_fragment_A(sP),
                tOrV=tiled_mma_pv.make_fragment_B(sV),
                tOtO_staged=self._tmem_o(tiled_mma_pv, tmem_ptr),
                load_v_pipeline=load_v_pipeline,
                p_mma_pipeline=p_mma_pipeline,
                mma_o_pipeline=mma_o_pipeline,
            )
            if is_leader_cta:
                lo = lo_init
                req = req_init
                seg = cutlass.Int32(0)
                while lo < hi_init:
                    c0 = mReqCum[req]
                    c1 = mReqCum[req + 1]
                    t0 = cutlass.max(lo, c0) - c0
                    t1 = cutlass.min(hi_init, c1) - c0
                    tiled_mma_pv, v_state, p_state, o_state = self._mma_pv_row(
                        pv, tiled_mma_pv, t1 - t0, v_state, p_state, o_state, seg
                    )
                    lo = c0 + t1
                    req = req + 1
                    seg = seg + 1
            mma_o_pipeline.producer_tail(o_state)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

        # --------------------------------------------------------------- softmax
        if cutlass.const_expr(self.shared_softmax != 0):
            in_g0 = warp_idx >= self.compute_warp_ids[0] and warp_idx <= self.compute_warp_ids[-1]
            in_g1 = warp_idx >= self.compute2_warp_ids[0] and warp_idx <= self.compute2_warp_ids[-1]
            if in_g0 or in_g1:
                grp_rt = cutlass.Int32(0)
                if in_g1:
                    grp_rt = cutlass.Int32(1)
                self._softmax_role(
                    grp_rt, tiled_mma_qk, tmem, sP, smem_softmax_both, smem_chain,
                    mma_s_pipeline, p_mma_pipeline, p_cor_pipeline,
                    mReqCum, mKb, mCausal, softmax_scale_log2, tidx, cta_v, cp_rank,
                    qtile, lo_init, hi_init, req_init,
                )
        else:
            if (
                warp_idx >= self.compute_warp_ids[0]
                and warp_idx <= self.compute_warp_ids[-1]
            ):
                self._softmax_role(
                    0, tiled_mma_qk, tmem, sP, smem_softmax, smem_chain,
                    mma_s_pipeline, p_mma_pipeline, p_cor_pipeline,
                    mReqCum, mKb, mCausal, softmax_scale_log2, tidx, cta_v, cp_rank,
                    qtile, lo_init, hi_init, req_init,
                )
            if (
                warp_idx >= self.compute2_warp_ids[0]
                and warp_idx <= self.compute2_warp_ids[-1]
            ):
                self._softmax_role(
                    1, tiled_mma_qk, tmem, sP, smem_softmax2, smem_chain,
                    mma_s_pipeline, p_mma_pipeline, p_cor_pipeline,
                    mReqCum, mKb, mCausal, softmax_scale_log2, tidx, cta_v, cp_rank,
                    qtile, lo_init, hi_init, req_init,
                )

        # ------------------------------------------------------------ correction
        if (
            warp_idx >= self.correction_warp_ids[0]
            and warp_idx <= self.correction_warp_ids[-1]
        ):
            if cutlass.const_expr(self.use_reg_hints):
                _setmaxregister_increase(self.correction_reg_num)
            cor_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.p_cor_stage
            )
            o_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.mma_o_stage
            )
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

            cor = SimpleNamespace(
                tmem_ptr=tmem_ptr,
                tOtO_staged=self._tmem_o(tiled_mma_pv, tmem_ptr),
                smem_epi=smem_epi,
                smem_x=smem_x,
                p_cor_pipeline=p_cor_pipeline,
                mma_o_pipeline=mma_o_pipeline,
                ctidx=tidx % (self.num_compute_warps * self.threads_per_warp),
                cta_v=cta_v,
                mAccO=mAccO,
                mAccM=mAccM,
                mAccL=mAccL,
                mSendB=mSendB,
                mSendF=mSendF,
                mSendW=mSendW,
                rows=rows,
                qtile=qtile,
                softmax_scale_log2=softmax_scale_log2,
                mFlags=mFlags,
                smem_k=storage.smem_kl.data_ptr(),
                pm_mbar=storage.pm_mbar.ptr,
                tma_atom_po=tma_atom_po,
                mPO=mPO,
            )

            lo = lo_init
            req = req_init
            seg = cutlass.Int32(0)
            ds = self._dz() if self.epi_defer else None
            while lo < hi_init:
                c0 = mReqCum[req]
                c1 = mReqCum[req + 1]
                t0 = cutlass.max(lo, c0) - c0
                t1 = cutlass.min(hi_init, c1) - c0
                slot = (
                    mReqSlot[req]
                    + (group_id - mReqI0[req]) * NUM_Q_TILES
                    + qtile
                )
                if tidx == self.correction_warp_ids[0] * 32:
                    self._evseg(seg, 0)
                if cutlass.const_expr(self.epi_defer):
                    cor_state, o_state, ds = self._correction_row(
                        cor, cor_state, o_state, slot, t1 - t0, mReqNsp[req] == 1, req, seg, ds
                    )
                elif cutlass.const_expr(self.pair_merge):
                    # 3: this group holds the first tiles of a 2-way split request (its last segment): merge;
                    # 2: the next group holds them, this is its first segment: publish the partial
                    pm = cutlass.Int32(0)
                    if mReqNsp[req] == 2:
                        pm = cutlass.Int32(2)
                        if group_id == mReqI0[req]:
                            pm = cutlass.Int32(3)
                    cor_state, o_state = self._correction_row(
                        cor, cor_state, o_state, slot, t1 - t0, mReqNsp[req] == 1, req, seg, None, pm
                    )
                else:
                    cor_state, o_state = self._correction_row(
                        cor, cor_state, o_state, slot, t1 - t0, mReqNsp[req] == 1, req, seg
                    )
                lo = c0 + t1
                req = req + 1
                seg = seg + 1
            if cutlass.const_expr(self.epi_defer):
                ds = self._drain_all(cor, ds)
            if tidx == self.correction_warp_ids[0] * 32:
                self._ev(1, 3)

    @cute.jit
    def _ev(self, slot: cutlass.Constexpr, ev: cutlass.Constexpr):
        if cutlass.const_expr(self.trace[0] != 0):
            bx, by, bz = cute.arch.block_idx()
            gx, gy, _ = cute.arch.grid_dim()
            trace_cute.event(self.trace[0], self.trace[slot], ev, bx + gx * (by + gy * bz))

    @cute.jit
    def _evd(self, slot: cutlass.Constexpr, ev: cutlass.Constexpr):
        """Development detail events into trace slot ``slot`` (12 .. 15), K3_TRACE_SEG builds only."""
        if cutlass.const_expr(self.trace[0] != 0 and len(self.trace) > 3 and self.trace[3] != 0):
            bx, by, bz = cute.arch.block_idx()
            gx, gy, _ = cute.arch.grid_dim()
            trace_cute.event(self.trace[0], slot, ev, bx + gx * (by + gy * bz))

    @cute.jit
    def _cta_lin(self):
        bx, by, bz = cute.arch.block_idx()
        gx, gy, _ = cute.arch.grid_dim()
        return bx + gx * (by + gy * bz)

    @cute.jit
    def _evd_w(self, seg, w, ev: cutlass.Constexpr):
        """Per-correction-warp events of segment ``dseg`` (K3_TRACE_SEG builds): slot 13 + ev (ev 0 .. 2),
        column = warp w (0 .. 3)."""
        if cutlass.const_expr(self.trace[0] != 0 and len(self.trace) > 3 and self.trace[3] != 0):
            if seg == 0:
                bx, by, bz = cute.arch.block_idx()
                gx, gy, _ = cute.arch.grid_dim()
                p = cute.make_ptr(cutlass.Int64, self.trace[0] + ((13 + ev) * trace_cute.CTAS * trace_cute.EVENTS) * 8,
                                  cute.AddressSpace.gmem, assumed_align=8)
                t = cute.make_tensor(p, cute.make_layout((trace_cute.CTAS, trace_cute.EVENTS),
                                                         stride=(trace_cute.EVENTS, 1)))
                t[bx + gx * (by + gy * bz), w] = cute.arch.globaltimer()

    @cute.jit
    def _evseg(self, seg, ev: cutlass.Constexpr):  # ev 0 .. 7
        """Per-segment correction events (K3_TRACE_SEG): slot 16 + min(seg, 15)."""
        if cutlass.const_expr(self.trace[0] != 0 and len(self.trace) > 3 and self.trace[3] != 0):
            bx, by, bz = cute.arch.block_idx()
            gx, gy, _ = cute.arch.grid_dim()
            if cutlass.const_expr(self.trace[3] == 3 and ev >= 4):
                pass
            elif cutlass.const_expr(self.trace[3] >= 2):
                # four slots (16 events) per segment, segments 0 .. 3 (later ones overwrite 3)
                trace_cute.event_dyn(self.trace[0], 16 + 4 * cutlass.min(seg, 3) + ev // 4, ev % 4,
                                     bx + gx * (by + gy * bz))
            else:
                # two slots (8 events) per segment, segments 0 .. 7
                trace_cute.event_dyn(self.trace[0], 16 + 2 * cutlass.min(seg, 7) + ev // 4, ev % 4,
                                     bx + gx * (by + gy * bz))

    # ------------------------------------------------------------ send records

    @cute.jit
    def _opaque0(self):
        """0, but not foldable by the compiler (an asm with side effects)."""
        return _opaque_zero()

    @cute.jit
    def _send_rec(self, rows, b, flat):
        """Send record of flat query row ``flat`` (token * 96 + head) of request ``b``; ``rows`` is the peer stride
        in records (12 rows for the packed [8, rows, 12, 514] buffer, or a window's chunk span).  rec_hm: the
        packed buffer head-major, [8, 12, rows / 12, REC] -- record (head h, token row t) at h * N + t, so one
        head's records are rows of a strided matrix (K3_A2A=uv: the W_UV GEMM over all 96 heads reads them)."""
        token = flat // NUM_HEADS
        head = flat - token * NUM_HEADS
        peer = head // SEND_HEADS
        if cutlass.const_expr(self.rec_hm):
            return head * (rows // SEND_HEADS) + b * Q_LEN + token
        return peer * rows + (b * Q_LEN + token) * SEND_HEADS + (head - peer * SEND_HEADS)

    # A send record is 514 BF16 = 257 words, so record R starts at word 257 R: its words 4 m - (R mod 4) are
    # 16-byte aligned.  A thread holding consecutive 16-word chunks of one record's row stores them as aligned
    # 4-word groups shifted by c0w = (-R) mod 4 words, carrying the last 4 words of a chunk into the next; only
    # the first c0w and the last 4 - c0w words of a run go out as single words.

    @cute.jit
    def _win4(self, v, c0w):
        """[v[c0w + k] for k < 4] of a 7-word list, c0w in 0 .. 3 (two select levels)."""
        b0 = (c0w & 1) != 0
        b1 = (c0w & 2) != 0
        t = [v[k + 1] if b0 else v[k] for k in range(6)]
        return [t[k + 2] if b1 else t[k] for k in range(4)]

    @cute.jit
    def _st16(self, g, ptr):
        r = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
        for k in cutlass.range_constexpr(4):
            r[k] = g[k]
        cute.copy(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=128),
            r, cute.make_tensor(ptr.align(16), cute.make_layout(4)),
        )

    @cute.jit
    def _ld32(self, ptr):
        """8 words from a 32-byte aligned global address (one 256-bit load)."""
        r = cute.make_rmem_tensor(cute.make_layout(8), cutlass.Int32)
        cute.copy(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=256),
            cute.make_tensor(ptr.align(32), cute.make_layout(8)), r,
        )
        return [r[k] for k in range(8)]

    @cute.jit
    def _f32(self, w):
        """The Float32 whose bits are Int32 ``w``."""
        return cute.arch.inline_ptx(
            "mov.b32 {$w0}, {$r0};", write_only_types=[cutlass.Float32], read_only_args=[w]
        )

    @cute.jit
    def _st32(self, g, ptr):
        """One 32-byte store of the 8 words ``g`` at ``ptr`` (32-byte aligned)."""
        r = cute.make_rmem_tensor(cute.make_layout(8), cutlass.Int32)
        for k in cutlass.range_constexpr(8):
            r[k] = g[k]
        cute.copy(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=256),
            r, cute.make_tensor(ptr.align(32), cute.make_layout(8)),
        )

    @cute.jit
    def _emit_chunk(self, mW, x, carry, wbase, c0w, first: cutlass.Constexpr, last: cutlass.Constexpr):
        """Store chunk ``x`` (16 words of one record row, the run's word ``wbase`` onwards); ``carry`` holds the
        previous chunk's last 4 words (ignored when ``first``).  Returns this chunk's last 4 words."""
        if cutlass.const_expr(first):
            for k in cutlass.range_constexpr(3):
                if k < c0w:
                    mW[wbase + k] = x[k]
        else:
            g = self._win4([carry[0], carry[1], carry[2], carry[3], x[0], x[1], x[2]], c0w)
            self._st16(g, mW.iterator + (wbase - 4 + c0w))
        for q in cutlass.range_constexpr(3):
            g = self._win4([x[4 * q + k] for k in range(7)], c0w)
            self._st16(g, mW.iterator + (wbase + 4 * q + c0w))
        if cutlass.const_expr(last):
            if c0w == 0:
                self._st16([x[12], x[13], x[14], x[15]], mW.iterator + (wbase + 12))
            else:
                for k in cutlass.range_constexpr(1, 4):
                    if k >= c0w:
                        mW[wbase + 12 + k] = x[12 + k]
        return [x[12], x[13], x[14], x[15]]


    def _ikp(self, name):
        if self.iket == 1:
            from cutlass.cute.experimental import iket

            iket.range_push(name)

    def _ike(self):
        if self.iket == 1:
            from cutlass.cute.experimental import iket

            iket.range_pop()

    # ------------------------------------------------------------ tmem views

    @cute.jit
    def _tmem_s(self, tiled_mma_qk, tmem_ptr):
        shape = tiled_mma_qk.partition_shape_C(
            cute.select(self.mma_qk_tiler, mode=[0, 1])
        )
        fake = tiled_mma_qk.make_fragment_C(cute.append(shape, self.mma_s_stage))
        return cute.make_tensor(tmem_ptr, fake.layout)

    @cute.jit
    def _tmem_o(self, tiled_mma_pv, tmem_ptr):
        shape = tiled_mma_pv.partition_shape_C(
            cute.select(self.mma_pv_tiler, mode=[0, 1])
        )
        frag = tiled_mma_pv.make_fragment_C(shape)
        layout = cute.append(
            frag.layout,
            cute.make_layout(
                self.iterations_pv_n,
                stride=self.mma_pv_tiler[1] // self.warps_in_n,
            ),
        )
        return cute.make_tensor(tmem_ptr + self.tmem_o_offset, layout)

    # --------------------------------------------------------------- load bodies

    @cute.jit
    def _load_k_row(
        self, tiled_mma_qk, tma_atom_ql, mQL, tma_atom_qr, mQR,
        tma_atom_cl, mCL, tma_atom_kr, mKR, mPT, mNpg,
        sQ, sQR, sK_tma, sKR_tma, load_q_pipeline, load_k_pipeline,
        q_state, k_state, b, qt, cta_v, t0, t1, pair, mc_mask, seg=0, fp=None, pmx=None,
    ):
        pt = mPT[None, b]
        npg = mNpg[b]

        gQL = cute.flat_divide(mQL, cute.select(self.mma_qk_tiler, mode=[0, 2]))
        gQR = cute.flat_divide(mQR, cute.select(self.mma_qk_rope_tiler, mode=[0, 2]))
        thr_mma = tiled_mma_qk.get_slice(cta_v)
        tSgQL = thr_mma.partition_A(gQL)
        tSgQR = thr_mma.partition_A(gQR)

        page_tile = min(PAGE_SIZE, self.cta_m_rows)
        gCL = cute.tiled_divide(mCL, (page_tile, self.mma_qk_tiler[2]))
        tSgCL = gCL[None, 0, None, None]
        gKR = cute.tiled_divide(mKR, (page_tile, self.mma_qk_rope_tiler[2]))
        tSgKR = gKR[None, 0, None, None]

        tQsQ, tQLgQL_mkl = cpasync.tma_partition(
            tma_atom_ql, 0, cute.make_layout(1),
            cute.group_modes(sQ, 0, 3), cute.group_modes(tSgQL, 0, 3),
        )
        tQsQR, tQRgQR_mkl = cpasync.tma_partition(
            tma_atom_qr, 0, cute.make_layout(1),
            cute.group_modes(sQR, 0, 3), cute.group_modes(tSgQR, 0, 3),
        )
        tKsK, tCLgCL = cpasync.tma_partition(
            tma_atom_cl, 0, cute.make_layout(1), sK_tma, tSgCL
        )
        tKsKR, tKRgKR = cpasync.tma_partition(
            tma_atom_kr, 0, cute.make_layout(1), sKR_tma, tSgKR
        )
        tQLgQL = tQLgQL_mkl[None, qt, None, b]
        tQRgQR = tQRgQR_mkl[None, qt, None, b]

        # early_start: the first segment's first K tile (its page id from the schedule: no table read) goes out
        # before the PDL wait, Q right after it -- Q gates the first QK, so nothing else is issued in between
        n_pre = cutlass.Int32(0)
        if cutlass.const_expr(self.early_start):
            if seg == 0:
                n_pre = cutlass.min(t1 - t0, cutlass.Int32(self.early_start))
        if cutlass.const_expr(not self.early_start):
            self._load_q(tma_atom_ql, tma_atom_qr, tQLgQL, tQRgQR, tQsQ, tQsQR, load_q_pipeline, q_state, seg)
            q_state.advance()
        else:
            if seg > 0:
                self._load_q(tma_atom_ql, tma_atom_qr, tQLgQL, tQRgQR, tQsQ, tQsQR, load_q_pipeline, q_state, seg)
                q_state.advance()

        # The page id of the next tile is fetched one tile ahead: the page
        # table read is an L2 round trip that would otherwise sit between the
        # stage becoming free and the TMA being issued.
        kt = t0
        first = cutlass.Boolean(False)
        if cutlass.const_expr(self.early_pages != 0):
            first = seg == 0
        page = cutlass.Int32(0)
        if first:
            page = fp[0]
            if cta_v == 1:
                page = fp[1]
        else:
            page = pt[cutlass.min(kt * PAGES_PER_TILE + cta_v, npg - 1)]
        while kt < t1:
            page_next = cutlass.Int32(0)
            if first:
                page_next = fp[2]
                if cta_v == 1:
                    page_next = fp[3]
                first = cutlass.Boolean(False)
            else:
                page_next = pt[cutlass.min((kt + 1) * PAGES_PER_TILE + cta_v, npg - 1)]
            k_state = self._load_k_tile(
                tma_atom_cl, tCLgCL, tKsK, tma_atom_kr, tKRgKR, tKsKR,
                page, load_k_pipeline, k_state, pair, mc_mask,
            )
            if cutlass.const_expr(self.early_start):
                if kt == t0 + n_pre - 1:
                    if seg == 0:
                        # Q: the previous kernel's output
                        if cutlass.const_expr(self.use_pdl):
                            cute.arch.griddepcontrol_wait()
                        if cute.arch.lane_idx() == 0:
                            self._ev(1, 1)
                        self._load_q(tma_atom_ql, tma_atom_qr, tQLgQL, tQRgQR, tQsQ, tQsQR, load_q_pipeline,
                                     q_state, seg)
                        q_state.advance()
            if kt == t0:
                if cute.arch.lane_idx() == 0:
                    self._evseg(seg, 7)
            if cutlass.const_expr(pmx is not None):
                if kt == pmx[0]:
                    if cute.arch.lane_idx() == 0:
                        self._pm_l2_prefetch(pmx[2], pmx[3], cta_v, pmx[1])
            page = page_next
            kt = kt + 1
        return q_state, k_state

    @cute.jit
    def _load_q(self, tma_atom_ql, tma_atom_qr, tQLgQL, tQRgQR, tQsQ, tQsQR, load_q_pipeline, q_state, seg):
        bar = load_q_pipeline.producer_get_barrier(q_state)
        load_q_pipeline.producer_acquire(q_state)
        for i in cutlass.range_constexpr(self.iterations_qk_latent):
            cute.copy(tma_atom_ql, tQLgQL[None, i], tQsQ[None, (i, 0)], tma_bar_ptr=bar)
        for i in cutlass.range_constexpr(self.iterations_qk_rope):
            cute.copy(tma_atom_qr, tQRgQR[None, i], tQsQR[None, i], tma_bar_ptr=bar)
        if cute.arch.lane_idx() == 0:
            self._evseg(seg, 6)

    @cute.jit
    def _load_k_tile(
        self, tma_atom_cl, tCLgCL, tKsK, tma_atom_kr, tKRgKR, tKsKR,
        page, load_k_pipeline, k_state, pair, mc_mask,
    ):
        bar = load_k_pipeline.producer_get_barrier(k_state)
        self._ikp("lk_acq")
        load_k_pipeline.producer_acquire(k_state)
        self._ike()
        self._ikp("lk_issue")
        # Box ``i`` of the tile is issued by pair ``i % mc_pairs`` and lands in
        # every CTA of this rank; each pair's leader barrier is credited the
        # bytes that reach its CTAs whoever issued them.
        for i in cutlass.range_constexpr(self.iterations_qk_latent):
            if pair == i % self.mc_pairs:
                cute.copy(
                    tma_atom_cl,
                    tCLgCL[None, i, page],
                    tKsK[None, 0, 0, (i, k_state.index)],
                    tma_bar_ptr=bar,
                    mcast_mask=mc_mask,
                )
        for i in cutlass.range_constexpr(self.iterations_qk_rope):
            if pair == (self.iterations_qk_latent + i) % self.mc_pairs:
                cute.copy(
                    tma_atom_kr,
                    tKRgKR[None, i, page],
                    tKsKR[None, 0, 0, k_state.index],
                    tma_bar_ptr=bar,
                    mcast_mask=mc_mask,
                )
        self._ike()
        k_state.advance()
        return k_state

    @cute.jit
    def _load_v_row(
        self, tiled_mma_pv, tma_atom_clt, mCLT, mPT, mNpg, sV_tma,
        load_v_pipeline, v_state, b, cta_v, t0, t1, pair, mc_mask, seg=0, fp=None,
    ):
        pt = mPT[None, b]
        npg = mNpg[b]
        page_tile = min(PAGE_SIZE, self.mma_pv_tiler[2])
        gCLT = cute.flat_divide(mCLT, (self.mma_pv_tiler[1], page_tile))
        cta_n = self.mma_pv_tiler[1] // 2
        gCLT = cute.logical_divide(gCLT, (cta_n,))[
            (None, cta_v), None, None, None, None
        ]
        tOgCLT = cute.tiled_divide(gCLT, (cta_n, page_tile))
        tOgCLT = tOgCLT[None, 0, 0, None, None, None]
        tVsV, tCLTgCLT = cpasync.tma_partition(
            tma_atom_clt, 0, cute.make_layout(1), sV_tma, tOgCLT
        )

        # Both page ids of the next tile are fetched one tile ahead (see the
        # K loader); with only two V stages the refill latency is what the PV
        # MMA ends up waiting for.
        kt = t0
        first = cutlass.Boolean(False)
        if cutlass.const_expr(self.early_pages != 0):
            first = seg == 0
        page0 = cutlass.Int32(0)
        page1 = cutlass.Int32(0)
        if first:
            page0 = fp[0]
            page1 = fp[1]
        else:
            page0 = pt[cutlass.min(kt * PAGES_PER_TILE, npg - 1)]
            page1 = pt[cutlass.min(kt * PAGES_PER_TILE + 1, npg - 1)]
        while kt < t1:
            next0 = cutlass.Int32(0)
            next1 = cutlass.Int32(0)
            if first:
                next0 = fp[2]
                next1 = fp[3]
                first = cutlass.Boolean(False)
            else:
                next0 = pt[cutlass.min((kt + 1) * PAGES_PER_TILE, npg - 1)]
                next1 = pt[cutlass.min((kt + 1) * PAGES_PER_TILE + 1, npg - 1)]
            v_state = self._load_v_tile(
                tma_atom_clt, tCLTgCLT, tVsV, page0, page1, load_v_pipeline, v_state,
                pair, mc_mask, cta_v,
            )
            if kt == t0:
                if cute.arch.lane_idx() == 0:
                    self._evseg(seg, 13)
            page0 = next0
            page1 = next1
            kt = kt + 1
        return v_state

    @cute.jit
    def _load_v_tile(
        self, tma_atom_clt, tCLTgCLT, tVsV, page0, page1, load_v_pipeline, v_state,
        pair, mc_mask, cta_v=0,
    ):
        bar = load_v_pipeline.producer_get_barrier(v_state)
        self._ikp("lv_acq")
        load_v_pipeline.producer_acquire(v_state)
        self._ike()
        self._ikp("lv_issue")
        for i in cutlass.range_constexpr(self.iterations_pv_k):
            if cutlass.const_expr(i == 0):
                page = page0
            else:
                page = page1
            for j in cutlass.range_constexpr(self.iterations_pv_n):
                if cutlass.const_expr(self.epi_v8 != 0 and self.epi_nat == 0):
                    # CTA 0 (the B half that lands in TMEM lanes 0 .. 63) takes latent [128, 256) for half 0
                    # and [0, 128) for half 1, CTA 1 [256, 384) then [384, 512) (see _epilogue8)
                    jj = j + (1 - cta_v) * (1 - 2 * j)
                else:
                    jj = j
                if pair == (i * self.iterations_pv_n + j) % self.mc_pairs:
                    cute.copy(
                        tma_atom_clt,
                        tCLTgCLT[None, jj, 0, page],
                        tVsV[None, 0, 0, ((j, i), v_state.index)],
                        tma_bar_ptr=bar,
                        mcast_mask=mc_mask,
                    )
        self._ike()
        v_state.advance()
        return v_state

    # ----------------------------------------------------------------- mma body

    @cute.jit
    def _mma_qk_row(self, qk, tiled_mma_qk, n_tiles, q_state, k_state, s_state, seg=0):
        qk.load_q_pipeline.consumer_wait(q_state)
        if cute.arch.lane_idx() == 0:
            self._evseg(seg, 8)
        q_release = q_state.clone()
        q_state.advance()
        kt = cutlass.Int32(0)
        while kt < n_tiles:
            tiled_mma_qk, k_state, s_state = self._mma_qk_tile(
                qk, tiled_mma_qk, k_state, s_state
            )
            if kt == 0:
                if cute.arch.lane_idx() == 0:
                    self._evseg(seg, 9)
            kt = kt + 1
        qk.load_q_pipeline.consumer_release(q_release)
        return tiled_mma_qk, q_state, k_state, s_state

    @cute.jit
    def _mma_qk_tile(self, qk, tiled_mma_qk, k_state, s_state):
        tStS = qk.tStS_staged[None, None, None, s_state.index]
        self._ikp("qk_sacq")
        qk.mma_s_pipeline.producer_acquire(s_state)
        self._ike()
        tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
        self._ikp("qk_kwait")
        qk.load_k_pipeline.consumer_wait(k_state)
        self._ike()
        self._ikp("qk_issue")
        for qs in cutlass.range_constexpr(self.iterations_qk_latent):
            for kb in cutlass.range_constexpr(cute.size(qk.tSrQ.shape[2])):
                cute.gemm(
                    tiled_mma_qk,
                    tStS,
                    qk.tSrQ[None, None, kb, (qs, 0)],
                    qk.tSrK[None, None, kb, (qs, k_state.index)],
                    tStS,
                )
                tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)
        for kb in cutlass.range_constexpr(ROPE // tiled_mma_qk.shape_mnk[2]):
            cute.gemm(
                tiled_mma_qk,
                tStS,
                qk.tSrQR[None, None, kb, 0],
                qk.tSrKR[None, None, kb, k_state.index],
                tStS,
            )
            tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)
        self._ike()
        qk.load_k_pipeline.consumer_release(k_state)
        k_state.advance()
        qk.mma_s_pipeline.producer_commit(s_state)
        s_state.advance()
        return tiled_mma_qk, k_state, s_state

    @cute.jit
    def _mma_pv_row(self, pv, tiled_mma_pv, n_tiles, v_state, p_state, o_state, seg=0):
        kt = cutlass.Int32(0)
        acc_flag = cutlass.Boolean(False)
        while kt < n_tiles:
            tiled_mma_pv, v_state, p_state, o_state = self._mma_pv_tile(
                pv, tiled_mma_pv, acc_flag, v_state, p_state, o_state
            )
            if kt == 0:
                if cute.arch.lane_idx() == 0:
                    self._evseg(seg, 12)
            acc_flag = cutlass.Boolean(True)
            kt = kt + 1
        return tiled_mma_pv, v_state, p_state, o_state

    @cute.jit
    def _mma_pv_tile(self, pv, tiled_mma_pv, acc_flag, v_state, p_state, o_state):
        self._ikp("pv_pwait")
        pv.p_mma_pipeline.consumer_wait(p_state)
        self._ike()
        self._ikp("pv_vwait")
        pv.load_v_pipeline.consumer_wait(v_state)
        self._ike()
        for an in cutlass.range_constexpr(self.iterations_pv_n):
            self._ikp("pv_oacq")
            pv.mma_o_pipeline.producer_acquire(o_state)
            self._ike()
            self._ikp("pv_issue")
            tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, acc_flag)
            for ps in cutlass.range_constexpr(self.iterations_pv_k):
                tOtO = pv.tOtO_staged[None, None, None, an]
                for kb in cutlass.range_constexpr(cute.size(pv.tOrP.shape[2])):
                    cute.gemm(
                        tiled_mma_pv,
                        tOtO,
                        pv.tOrP[None, None, kb, (ps, p_state.index)],
                        pv.tOrV[None, None, kb, ((an, ps), v_state.index)],
                        tOtO,
                    )
                    tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
            self._ike()
            pv.mma_o_pipeline.producer_commit(o_state)
            o_state.advance()
        pv.load_v_pipeline.consumer_release(v_state)
        v_state.advance()
        pv.p_mma_pipeline.consumer_release(p_state)
        p_state.advance()
        return tiled_mma_pv, v_state, p_state, o_state

    # ------------------------------------------------------------ softmax role

    @cute.jit
    def _softmax_role(
        self, grp, tiled_mma_qk, tmem, sP, smem_exchange, smem_chain,
        mma_s_pipeline, p_mma_pipeline, p_cor_pipeline,
        mReqCum, mKb, mCausal, softmax_scale_log2, tidx, cta_v, cp_rank,
        qtile, lo_init, hi_init, req_init,
    ):
        """One softmax warpgroup.

        Tiles are numbered by their position in the cluster's span; group
        ``grp`` owns the positions congruent to ``grp`` mod 2.  The S, P and
        correction pipelines are indexed by the same position, so a group's
        pipeline states start ``grp`` entries in and step by two.

        The two groups share one running row max through an order chain: a
        group waits for the peer to publish the max after the previous tile,
        folds in its own tile max, publishes, and signals the peer.  Only that
        handoff is serialised; the exponentials, the P store and the row sums
        of the two groups overlap.  Each group keeps its own partial row sum,
        and the correction warps merge the two at the end of every request.
        """
        if cutlass.const_expr(self.use_reg_hints):
            _setmaxregister_increase(self.softmax_reg_num)
        s_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.mma_s_stage
        )
        p_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.p_mma_stage
        )
        cor_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.p_cor_stage
        )
        n_ct = self.num_compute_warps * self.threads_per_warp
        if cutlass.const_expr(self.shared_softmax != 0):
            # grp is a run-time value: group 1's states start one entry in (no stage count is 1, so the
            # single advance never wraps)
            g = cutlass.Int32(grp)
            s_state = pipeline.PipelineState(self.mma_s_stage, g, g, s_state.phase)
            p_state = pipeline.PipelineState(self.p_mma_stage, g, g, p_state.phase)
            cor_state = pipeline.PipelineState(self.p_cor_stage, g, g, cor_state.phase)
            exchange_bar = pipeline.NamedBarrier(
                barrier_id=self.softmax_exchange_bar_id + g * (self.softmax_exchange2_bar_id - self.softmax_exchange_bar_id),
                num_threads=n_ct,
            )
            wait_bar = pipeline.NamedBarrier(barrier_id=self.order_bar0_id + g, num_threads=2 * n_ct)
            signal_bar = pipeline.NamedBarrier(barrier_id=self.order_bar1_id - g, num_threads=2 * n_ct)
            smem_exchange = smem_exchange[None, g]
        else:
            if cutlass.const_expr(grp == 1):
                s_state.advance()
                p_state.advance()
                cor_state.advance()
            if cutlass.const_expr(grp == 0):
                exchange_bar = self.softmax_exchange_bar
                wait_bar = self.order_bar0
                signal_bar = self.order_bar1
            else:
                exchange_bar = self.softmax_exchange2_bar
                wait_bar = self.order_bar1
                signal_bar = self.order_bar0
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

        ctidx = tidx % (self.num_compute_warps * self.threads_per_warp)
        sm = SimpleNamespace(
            grp=grp,
            tmem_ptr=tmem_ptr,
            sP=sP,
            smem_exchange=smem_exchange,
            chain_mine=smem_chain[None, grp],
            chain_peer=smem_chain[None, 1 - grp],
            exchange_bar=exchange_bar,
            wait_bar=wait_bar,
            signal_bar=signal_bar,
            mma_s_pipeline=mma_s_pipeline,
            p_mma_pipeline=p_mma_pipeline,
            p_cor_pipeline=p_cor_pipeline,
            softmax_scale_log2=softmax_scale_log2,
            ctidx=ctidx,
            cta_v=cta_v,
            cp_rank=cp_rank,
        )
        # Group 1 pre-arrives on group 0's wait barrier so the chain's very
        # first wait (span position 0, owned by group 0) completes.
        if cutlass.const_expr(self.shared_softmax != 0):
            if grp == 1:
                signal_bar.arrive()
        else:
            if cutlass.const_expr(grp == 1):
                signal_bar.arrive()

        last_pos = hi_init - lo_init - 1
        lo = lo_init
        req = req_init
        seg = cutlass.Int32(0)
        while lo < hi_init:
            c0 = mReqCum[req]
            c1 = mReqCum[req + 1]
            t0 = cutlass.max(lo, c0) - c0
            t1 = cutlass.min(hi_init, c1) - c0
            s_state, p_state, cor_state = self._softmax_row(
                tiled_mma_qk, sm, s_state, p_state, cor_state,
                qtile, mKb[req], mCausal[req], t0, t1, c0 - lo_init, last_pos, seg,
            )
            lo = c0 + t1
            req = req + 1
            seg = seg + 1

    # ------------------------------------------------------------ softmax body

    @cute.jit
    def _softmax_row(
        self, tiled_mma_qk, sm, s_state, p_state, cor_state, qt, kb, causal,
        t0, t1, pos0, last_pos, seg=0,
    ):
        """This group's tiles of one request segment, then its final record.

        ``pos0`` is the span position of the request's tile 0 (negative when
        the span starts inside the request), ``last_pos`` the span position
        of the cluster's final tile.
        """
        row_max_g = cutlass.Float32(-cutlass.Float32.inf)
        row_sum_g = cutlass.Float32(0.0)

        first_q_token = (qt * M_TILE) // NUM_HEADS
        num = cutlass.max(
            causal - sm.cp_rank - (Q_LEN - 1) + first_q_token, cutlass.Int32(0)
        )
        earliest = (num + self.cp_world - 1) // self.cp_world
        first_mask_tile = cutlass.min(kb, earliest) // TILE_N

        # Two loops, not one predicated loop: the mask writes into the score
        # fragment, and a runtime predicate around those writes forces the
        # fragment out of registers into local memory for every tile.  Splitting
        # the bulk tiles into their own compile-time-unmasked loop keeps the
        # scores in registers where the row-max reduction needs them.
        bulk_end = cutlass.min(t1, cutlass.max(first_mask_tile, t0))
        # First tile of the segment whose span position has this group's parity.
        kt = t0 + ((pos0 + t0 + sm.grp) & 1)
        while kt < bulk_end:
            (
                s_state, p_state, cor_state, row_max_g, row_sum_g,
            ) = self._softmax_tile(
                tiled_mma_qk, sm, s_state, p_state, cor_state,
                row_max_g, row_sum_g, qt, kb, causal, kt, t0, pos0, last_pos, False, seg,
            )
            kt = kt + 2
        while kt < t1:
            (
                s_state, p_state, cor_state, row_max_g, row_sum_g,
            ) = self._softmax_tile(
                tiled_mma_qk, sm, s_state, p_state, cor_state,
                row_max_g, row_sum_g, qt, kb, causal, kt, t0, pos0, last_pos, True, seg,
            )
            kt = kt + 2
        cor_state = self._softmax_final(
            tiled_mma_qk, sm, cor_state, row_sum_g, row_max_g
        )
        return s_state, p_state, cor_state

    @cute.jit
    def _softmax_tile(
        self, tiled_mma_qk, sm, s_state, p_state, cor_state,
        row_max_g, row_sum_g, qt, kb, causal, k_index, t0, pos0, last_pos, masked, seg=0,
    ):
        ctidx = sm.ctidx
        self._ikp("sm_swait")
        sm.mma_s_pipeline.consumer_wait(s_state)
        self._ike()
        if k_index == t0:
            if ctidx == 0:
                self._evseg(seg, 10)

        tStS_staged = self._tmem_s(tiled_mma_qk, sm.tmem_ptr)
        tStS = tStS_staged[None, None, None, s_state.index]
        tAcc = tStS[(None, None), 0, 0]

        cS = cute.make_identity_tensor((self.cta_m_rows, self.mma_qk_tiler[1]))
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        tmem_tiled_copy = tcgen05.make_tmem_copy(tmem_load_atom, tAcc)
        tmem_thr_copy = tmem_tiled_copy.get_slice(ctidx)
        tTR_tAcc = tmem_thr_copy.partition_S(tAcc)
        tTR_tS = tmem_thr_copy.partition_D(cS)
        tTR_rAcc = cute.make_fragment_like(tTR_tS, self.acc_dtype)

        self._ikp("sm_tmld")
        if cutlass.const_expr(masked):
            cute.copy(tmem_tiled_copy, tTR_tAcc, tTR_rAcc)
        else:
            # sm_103 folds the row max into the TMEM load itself; a dense tile
            # needs no mask, so the reduced value is the tile's row max.
            red_atom = cute.make_copy_atom(
                tcgen05.copy.LdRed32x32bOp(
                    tcgen05.copy.Repetition(64), redOp=tcgen05.TmemLoadRedOp.MAX
                ),
                self.acc_dtype,
            )
            red_tiled = tcgen05.make_tmem_copy(red_atom, tAcc)
            red_thr = red_tiled.get_slice(ctidx)
            tTR_tAcc_red = red_thr.partition_S(tAcc)
            tTR_tS_red = red_thr.partition_D(cS)
            tTR_rAcc_red = cute.make_fragment_like(tTR_tS_red, self.acc_dtype)
            tTR_rMax = cute.make_rmem_tensor(
                cute.make_layout((1, tTR_tS_red.shape[1], tTR_tS_red.shape[2])),
                self.acc_dtype,
            )
            cute.copy(red_tiled, tTR_tAcc_red, (tTR_rAcc_red, tTR_rMax))
            tTR_rAcc = cute.make_tensor(tTR_rAcc_red.iterator, tTR_rAcc.layout)
        self._ike()

        self._ikp("sm_max")
        if cutlass.const_expr(masked):
            for i in cutlass.range_constexpr(cute.size(tTR_rAcc)):
                flat_q_row = qt * M_TILE + sm.cta_v * self.cta_m_rows + tTR_tS[i][0]
                key_pos = tTR_tS[i][1] + self.mma_qk_tiler[1] * k_index
                thr = NUM_HEADS * (
                    self.cp_world * key_pos + sm.cp_rank - causal + Q_LEN
                )
                tTR_rAcc[i] = (
                    tTR_rAcc[i]
                    if cute.elem_less(key_pos, kb)
                    and not cute.elem_less(flat_q_row, thr)
                    else self.acc_dtype(-1.0e6)
                )
            local_max = tTR_rAcc.load().reduce(
                cute.ReductionOp.MAX, cutlass.Float32(-cutlass.Float32.inf), 0
            )
        else:
            local_max = tTR_rMax[0]

        sm.mma_s_pipeline.consumer_release(s_state)
        s_state.advance()
        s_state.advance()
        self._ike()

        self._ikp("sm_bar")
        sm.smem_exchange[ctidx] = local_max
        sm.exchange_bar.arrive_and_wait()
        local_max = cute.arch.fmax(
            local_max,
            sm.smem_exchange[
                (ctidx + 64) % (self.num_compute_warps * self.threads_per_warp)
            ],
        )
        self._ike()

        # Speculate on the frame before talking to the peer: with the frame
        # pinned at max(own last frame, this tile's row max) every exponent is
        # <= 0, so the ex2 loop cannot overflow; whatever frame the chain
        # settles on afterwards is reached with one exact power-of-two scale.
        self._ikp("sm_exp")
        frame_spec = cute.arch.fmax(row_max_g, local_max)
        fma_b = sm.softmax_scale_log2
        fma_c = (0.0 - frame_spec) * sm.softmax_scale_log2
        # One packed FFMA feeds two ex2 instructions; ex2 has no packed form so
        # the SFU work is what it is, but the scale/shift halves.
        for i in cutlass.range_constexpr(0, cute.size(tTR_rAcc), 2):
            scaled = cute.arch.fma_packed_f32x2(
                (tTR_rAcc[i], tTR_rAcc[i + 1]),
                (fma_b, fma_b),
                (fma_c, fma_c),
            )
            tTR_rAcc[i] = cute.math.exp2(scaled[0], approx=True, ftz=True)
            tTR_rAcc[i + 1] = cute.math.exp2(scaled[1], approx=True, ftz=True)
        self._ike()

        # Order chain: inherit the frame the peer group left after the
        # previous tile, decide whether this tile moves it, hand it on.  The
        # first tile of a request starts from -inf regardless of which group
        # owns it.  The frame only moves when a tile's row max exceeds it by
        # more than `frame_slack` (scaled log2 units), so every P stays below
        # 2^frame_slack -- inside FP8 E4M3's range -- and O needs no rescale
        # for that tile.  The math is exact either way; the frame is just the
        # reference point of exp2 and of the row sum.
        self._ikp("sm_chain")
        chain_peer = sm.chain_peer
        chain_mine = sm.chain_mine
        signal_bar = sm.signal_bar
        sm.wait_bar.arrive_and_wait()
        frame_prev = cutlass.Float32(-cutlass.Float32.inf)
        if k_index > t0:
            frame_prev = chain_peer[ctidx % self.cta_m_rows]
        no_correction = cutlass.Float32(1.0)
        frame_new = frame_prev
        if (local_max - frame_prev) * sm.softmax_scale_log2 > self.acc_dtype(
            self.frame_slack
        ):
            no_correction = cutlass.Float32(0.0)
            frame_new = local_max
        if ctidx < self.cta_m_rows:
            chain_mine[ctidx] = frame_new
        if pos0 + k_index < last_pos:
            signal_bar.arrive()
        self._ike()

        self._ikp("sm_cor")
        correction_factor = cute.math.exp2(
            (frame_prev - frame_new) * sm.softmax_scale_log2, approx=True, ftz=True
        )
        row_max_new = frame_new
        cor_state = self._publish_cor(
            sm, cor_state, tAcc, cutlass.Float32(0.0), row_max_new,
            correction_factor, no_correction,
        )
        # Move the speculative exponentials into the settled frame.  The
        # factor is exactly 1 when the frame did not move, so this is an
        # unconditional packed multiply rather than a predicated write into
        # the fragment (which would spill it to local memory).
        fix = cute.math.exp2(
            (frame_spec - frame_new) * sm.softmax_scale_log2, approx=True, ftz=True
        )
        for i in cutlass.range_constexpr(0, cute.size(tTR_rAcc), 2):
            fixed = cute.arch.mul_packed_f32x2(
                (tTR_rAcc[i], tTR_rAcc[i + 1]), (fix, fix)
            )
            tTR_rAcc[i] = fixed[0]
            tTR_rAcc[i + 1] = fixed[1]
        self._ike()

        self._ikp("sm_cvt")
        tTR_rS = cute.make_fragment_like(tTR_tS, self.q_dtype)
        tTR_rS.store(tTR_rAcc.load().to(self.q_dtype))

        sP_stage = sm.sP[None, None, None, (None, p_state.index)]
        sP_mk_view = cute.make_tensor(
            sP_stage.iterator,
            cute.make_layout(
                (
                    (sP_stage.shape[0][0], sP_stage.shape[1]),
                    (sP_stage.shape[0][1], sP_stage.shape[2], sP_stage.shape[3]),
                ),
                stride=(
                    (sP_stage.stride[0][0], sP_stage.stride[1]),
                    (sP_stage.stride[0][1], sP_stage.stride[2], sP_stage.stride[3]),
                ),
            ),
        )
        sP_wo_swizzle_iter = cute.recast_ptr(sP_stage.iterator, swizzle_=None)
        swizzle_bits = (
            int(math.log2(self.mma_pv_tiler[2] * self.q_dtype.width // 8 // 32)) + 1
        )
        sP_swizzle = cute.make_swizzle(swizzle_bits, 4, 3)
        sP_mk_view = cute.make_tensor(
            sP_wo_swizzle_iter,
            cute.make_composed_layout(sP_swizzle, 0, sP_mk_view.layout),
        )
        smem_copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.q_dtype, num_bits_per_copy=128
        )
        smem_tiled_copy = cute.make_tiled_copy_D(smem_copy_atom, tmem_tiled_copy)
        smem_thr_copy = smem_tiled_copy.get_slice(ctidx)
        rP_copy_view = smem_thr_copy.retile(tTR_rS)
        sP_copy_view = smem_thr_copy.partition_D(sP_mk_view)

        self._ike()
        self._ikp("sm_pacq")
        sm.p_mma_pipeline.producer_acquire(p_state)
        self._ike()
        self._ikp("sm_pst")
        cute.copy(smem_tiled_copy, rP_copy_view, sP_copy_view)
        cute.arch.fence_view_async_shared()
        sm.p_mma_pipeline.producer_commit(p_state)
        p_state.advance()
        p_state.advance()
        self._ike()
        if k_index == t0:
            if ctidx == 0:
                self._evseg(seg, 11)

        self._ikp("sm_sum")
        # This group's partial row sum, carried in the frame of its own last
        # tile and rescaled here to the frame of this one.  Four independent
        # packed accumulators: a single chain of 32 dependent adds costs more
        # than the exp2 that feeds it.
        row_sum_g = row_sum_g * cute.math.exp2(
            (row_max_g - row_max_new) * sm.softmax_scale_log2, approx=True, ftz=True
        )
        z = cutlass.Float32(0.0)
        a0 = (z, z)
        a1 = (z, z)
        a2 = (z, z)
        a3 = (z, z)
        for i in cutlass.range_constexpr(0, cute.size(tTR_rAcc), 8):
            a0 = cute.arch.add_packed_f32x2(a0, (tTR_rAcc[i], tTR_rAcc[i + 1]))
            a1 = cute.arch.add_packed_f32x2(a1, (tTR_rAcc[i + 2], tTR_rAcc[i + 3]))
            a2 = cute.arch.add_packed_f32x2(a2, (tTR_rAcc[i + 4], tTR_rAcc[i + 5]))
            a3 = cute.arch.add_packed_f32x2(a3, (tTR_rAcc[i + 6], tTR_rAcc[i + 7]))
        a0 = cute.arch.add_packed_f32x2(a0, a1)
        a2 = cute.arch.add_packed_f32x2(a2, a3)
        a0 = cute.arch.add_packed_f32x2(a0, a2)
        row_sum_g = a0[0] + a0[1] + row_sum_g
        row_max_g = row_max_new
        self._ike()

        return s_state, p_state, cor_state, row_max_g, row_sum_g

    @cute.jit
    def _softmax_final(self, tiled_mma_qk, sm, cor_state, row_sum_g, row_max_g):
        """Publish this group's (partial sum, max) for the request just done.

        Every group emits exactly one final record per request segment, even
        when it owned no tile of it, so the correction warps always consume
        ``n_tiles + 2`` records per segment in a fixed order.
        """
        tStS_staged = self._tmem_s(tiled_mma_qk, sm.tmem_ptr)
        tAcc = tStS_staged[None, None, None, 0][(None, None), 0, 0]
        return self._publish_cor(
            sm, cor_state, tAcc, row_sum_g, row_max_g,
            cutlass.Float32(1.0), cutlass.Float32(1.0),
        )

    @cute.jit
    def _publish_cor(self, sm, cor_state, tAcc, v_sum, v_max, v_corr, v_skip):
        """Write a four-column record for the correction warps and commit it."""
        sm.p_cor_pipeline.producer_acquire(cor_state)
        tCor = self._tmem_cor(tAcc, sm.tmem_ptr)
        cCor = cute.make_identity_tensor(tCor.shape)
        st_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(4)), self.acc_dtype
        )
        st_tiled = tcgen05.make_tmem_copy(st_atom, tCor)
        st_thr = st_tiled.get_slice(sm.ctidx)
        cCor_c = st_thr.partition_S(cCor)
        tCor_c = st_thr.partition_D(tCor)
        rCor = cute.make_fragment_like(cCor_c[None, None, None, 0], self.acc_dtype)
        rCor[0] = v_sum
        rCor[1] = v_max
        rCor[2] = v_corr
        rCor[3] = v_skip
        cute.copy(st_tiled, rCor, tCor_c[None, None, None, cor_state.index])
        cute.arch.fence_view_async_tmem_store()
        sm.p_cor_pipeline.producer_commit(cor_state)
        cor_state.advance()
        cor_state.advance()
        return cor_state

    @cute.jit
    def _tmem_cor(self, tAcc, tmem_ptr):
        layout = cute.make_layout(
            (tAcc.shape[0], (4, tAcc.shape[1][1]), self.p_cor_stage),
            stride=(tAcc.stride[0], (1, tAcc.stride[1][1]), 4),
        )
        return cute.make_tensor(tmem_ptr + self.tmem_cor_offset, layout)

    # --------------------------------------------------------- correction body

    @cute.jit
    def _correction_row(self, cor, cor_state, o_state, slot, n_tiles, single, req, seg=0, ds=None, pm=None):
        """Rescale O across a request's tiles, then emit its result.

        The two softmax groups each end the request with a final record
        holding their partial row sum and the max it is expressed in; the two
        are merged here.  A request that one group covers end to end needs no
        cross-group merge, so the normalised BF16 output and the natural-log
        LSE go straight to the user buffers and the reduction kernel skips
        that row entirely.
        """
        tAcc0 = cor.tOtO_staged[None, None, None, 0][(None, None), 0, 0]
        tCor = self._tmem_cor(tAcc0, cor.tmem_ptr)
        cCor = cute.make_identity_tensor(tCor.shape)
        ld_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(4)), self.acc_dtype
        )
        ld_tiled = tcgen05.make_tmem_copy(ld_atom, tCor)
        ld_thr = ld_tiled.get_slice(cor.ctidx)
        tCor_c = ld_thr.partition_S(tCor)
        cCor_c = ld_thr.partition_D(cCor)

        t = cutlass.Int32(0)
        if cutlass.const_expr(ds is not None):
            while t < n_tiles:
                cor_state, o_state, ds = self._correction_tile(
                    cor, ld_tiled, tCor_c, cCor_c, cor_state, o_state, t, ds
                )
                t = t + 1
            cor_state, sum_a, max_a, ds = self._read_final(
                cor, ld_tiled, tCor_c, cCor_c, cor_state, ds
            )
            cor_state, sum_b, max_b, ds = self._read_final(
                cor, ld_tiled, tCor_c, cCor_c, cor_state, ds
            )
        else:
            while t < n_tiles:
                if cutlass.const_expr(pm is not None and self.pm_pf == "cor"):
                    if pm == 3:
                        if t == cutlass.max(n_tiles - 4, 0):
                            if cor.ctidx == 0:
                                self._pm_l2_prefetch(cor.mFlags, cor.mAccO, cor.cta_v, slot)
                cor_state, o_state = self._correction_tile(
                    cor, ld_tiled, tCor_c, cCor_c, cor_state, o_state, t
                )
                t = t + 1
            pm_m = cutlass.Float32(0.0)
            pm_l = cutlass.Float32(0.0)
            if cutlass.const_expr(pm is not None):
                if pm == 3:
                    # the partner's partial into shared memory while the finals and the last PV complete
                    pm_m, pm_l = self._pm_prefetch(cor, slot, seg)

            cor_state, sum_a, max_a = self._read_final(
                cor, ld_tiled, tCor_c, cCor_c, cor_state
            )
            cor_state, sum_b, max_b = self._read_final(
                cor, ld_tiled, tCor_c, cCor_c, cor_state
            )
        scale_log2 = cor.softmax_scale_log2
        row_max = cute.arch.fmax(max_a, max_b)
        row_sum = sum_a * cute.math.exp2(
            (max_a - row_max) * scale_log2, approx=True, ftz=True
        ) + sum_b * cute.math.exp2(
            (max_b - row_max) * scale_log2, approx=True, ftz=True
        )

        if cor.ctidx == 0:
            self._evseg(seg, 1)
        if cutlass.const_expr(self.epi_v8 != 0):
            # the previous segment's readers of the exchange buffer (row sums, epilogue messages) are done
            self.epilogue_exchange_bar.arrive_and_wait()
        cor.smem_epi[cor.ctidx] = row_sum
        self.epilogue_exchange_bar.arrive_and_wait()
        row_sum = (
            row_sum
            + cor.smem_epi[
                (cor.ctidx + 64) % (self.num_compute_warps * self.threads_per_warp)
            ]
        )
        inv = cutlass.Float32(1.0) / row_sum

        if cutlass.const_expr(self.epi_nat != 0):
            if cutlass.const_expr(pm is not None):
                # the common epilogue first (fall-through): the merge code is laid out after it
                if pm != 3:
                    o_state = self._epilogue_nat(cor, o_state, slot, single, req, seg, inv, row_sum, row_max, pm)
                else:
                    o_state = self._epilogue_merge(cor, o_state, slot, req, seg, row_sum, row_max, pm_m, pm_l)
            else:
                o_state = self._epilogue_nat(cor, o_state, slot, single, req, seg, inv, row_sum, row_max)
            return cor_state, o_state
        if cutlass.const_expr(ds is not None):
            # the staging slots are free once the previous segment's output is out
            ds = self._drain_all(cor, ds)
            o_state, ds = self._epi_stage(cor, o_state, slot, single, req, seg, inv, row_sum, row_max)
            return cor_state, o_state, ds
        if cutlass.const_expr(self.epi_v8 != 0):
            o_state = self._epilogue8(cor, o_state, slot, single, req, seg, inv, row_sum, row_max)
            return cor_state, o_state

        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        gAccO = cor.mAccO[None, None, slot]
        row_base = cor.qtile * 2 + cor.cta_v
        for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
            self._ikp("co_ewait")
            cor.mma_o_pipeline.consumer_wait(o_state)
            self._ike()
            if cor.ctidx == 0:
                self._evseg(seg, 2 + 2 * iter_n)
            self._ikp("co_epi")
            tAcc = cor.tOtO_staged[None, None, None, iter_n][(None, None), 0, 0]
            ld_t = tcgen05.make_tmem_copy(tmem_load_atom, tAcc)
            ld_s = ld_t.get_slice(cor.ctidx)
            tTR_tAcc = ld_s.partition_S(tAcc)
            gP = cute.local_tile(
                gAccO, (self.cta_m_rows, self.mma_pv_tiler[1]), (cor.cta_v, iter_n)
            )
            tTR_gP = ld_s.partition_D(gP)
            cO = cute.make_identity_tensor((self.cta_m_rows, self.mma_pv_tiler[1]))
            tTR_cO = ld_s.partition_D(cO)
            # One 32-column chunk at a time keeps the correction warps inside
            # their register budget.
            tTR_rAcc = cute.make_fragment_like(tTR_gP[None, None, 0], self.acc_dtype)
            carry = [cutlass.Int32(0)] * 4
            for j in cutlass.range_constexpr(cute.size(tTR_gP, mode=[2])):
                cute.copy(ld_t, tTR_tAcc[None, None, j], tTR_rAcc)
                if single:
                    for i in cutlass.range(
                        cute.size(tTR_rAcc), vectorize=True, unroll_full=True
                    ):
                        tTR_rAcc[i] = tTR_rAcc[i] * inv
                    rO = cute.make_fragment_like(tTR_rAcc, self.o_dtype)
                    rO.store(tTR_rAcc.load().to(self.o_dtype))
                    # The chunk is 32 consecutive columns (16 words) of one query row, the
                    # thread's chunks consecutive: aligned 16-byte stores into its record.
                    rW = cute.recast_tensor(rO, cutlass.Int32)
                    crd = tTR_cO[None, None, j]
                    rec = self._send_rec(
                        cor.rows, req, row_base * self.cta_m_rows + crd[0][0]
                    )
                    c0w = (4 - ((rec * (SEND_REC // 2) + self._opaque0()) & 3)) & 3
                    wbase = rec * (SEND_REC // 2) + (iter_n * self.mma_pv_tiler[1] + crd[0][1]) // 2
                    carry = self._emit_chunk(
                        cor.mSendW, [rW[k] for k in range(16)], carry, wbase, c0w,
                        j == 0, j == cute.size(tTR_gP, mode=[2]) - 1,
                    )
                else:
                    # Partials are BF16: half the traffic to write here and to
                    # read back in the reduction; the merge weights stay FP32.
                    rP = cute.make_fragment_like(tTR_gP[None, None, j], self.o_dtype)
                    rP.store(tTR_rAcc.load().to(self.o_dtype))
                    cute.autovec_copy(rP, tTR_gP[None, None, j])
            cute.arch.fence_view_async_tmem_load()
            self._ike()
            cor.mma_o_pipeline.consumer_release(o_state)
            o_state.advance()
            if cor.ctidx == 0:
                self._evseg(seg, 3 + 2 * iter_n)

        gAccM = cor.mAccM
        gAccL = cor.mAccL
        gSendF = cor.mSendF
        send_rows = cor.rows
        m_row = cor.cta_v * self.cta_m_rows + cor.ctidx
        lse_row = cor.qtile * M_TILE + m_row
        ctidx = cor.ctidx
        if ctidx < self.cta_m_rows:
            if single:
                rec_l = self._send_rec(send_rows, req, lse_row)
                gSendF[rec_l * (SEND_REC // 2) + LATENT // 2] = (
                    cute.math.log2(row_sum, fastmath=True) + scale_log2 * row_max
                ) * cutlass.Float32(1.0 / LOG2_E)
            else:
                gAccM[m_row, slot] = row_max
                gAccL[m_row, slot] = row_sum

        return cor_state, o_state

    # ------------------------------------------------- full-sector epilogue (epi_v8)

    @cute.jit
    def _bits(self, x):
        """The 32 bits of Float32 ``x`` as an Int32."""
        return cute.arch.inline_ptx(
            "mov.b32 {$w0}, {$r0};", write_only_types=[cutlass.Int32], read_only_args=[x]
        )

    @cute.jit
    def _shift(self, v, c, n: cutlass.Constexpr):
        """[v[c + k] for k < n] for a run-time c in 0 .. 7 (three select levels); len(v) >= n + 7."""
        b0 = (c & 1) != 0
        b1 = (c & 2) != 0
        b2 = (c & 4) != 0
        t1 = [v[k + 1] if b0 else v[k] for k in range(n + 6)]
        t2 = [t1[k + 2] if b1 else t1[k] for k in range(n + 4)]
        return [t2[k + 4] if b2 else t2[k] for k in range(n)]

    @cute.jit
    def _st8b(self, g, ptr):
        r = cute.make_rmem_tensor(cute.make_layout(2), cutlass.Int32)
        r[0] = g[0]
        r[1] = g[1]
        cute.copy(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=64),
            r, cute.make_tensor(ptr.align(8), cute.make_layout(2)),
        )

    @cute.jit
    def _put4(self, sx, slot, g):
        for k in cutlass.range_constexpr(4):
            sx[slot * 4 + k] = g[k]

    @cute.jit
    def _get4(self, sx, slot):
        return [sx[slot * 4 + k] for k in range(4)]

    @cute.jit
    def _epilogue8(self, cor, o_state, slot, single, req, seg, inv, row_sum, row_max):
        """Both O halves of a finished segment out of TMEM, with N permuted (epi_v8): thread (side s, row
        i) holds latent [256 s, 256 s + 256) of row i, i.e. words [128 s, 128 s + 128) of the row's send
        record (a run X[0 .. 127]); side 0 gets X[64 .. 127] in half 0 and X[0 .. 63] in half 1, side 1
        X[0 .. 63] then X[64 .. 127].  A record R starts at word 257 R, so the run's 32-byte sectors start
        at X[c + 8 m] with c = -R mod 8.  The two sectors that straddle a run end (latent 255 | 256 of the
        row: both halves-0 data; record R | R + 1: side 1's last 8 - c words of half 1, the LSE, side 0's
        first c - 1 words (half 1) of the next row) are assembled first, by one of the two owners from <= 4
        words the other leaves in shared memory (across CTAs each side writes its own words); then every
        chunk streams out of TMEM once more as aligned 32-byte sector stores.  Split segments write the
        BF16 partial row as 32-byte stores."""
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        ctidx = cor.ctidx
        i = ctidx % self.cta_m_rows
        side = ctidx // self.cta_m_rows
        flat = (cor.qtile * 2 + cor.cta_v) * self.cta_m_rows + i
        rec = self._send_rec(cor.rows, req, flat)
        # (opaque zero: keeps c a run-time value, so the code is the one the 514-BF16 layout runs)
        c = (8 - ((rec * (SEND_REC // 2) + self._opaque0()) & 7)) & 7
        h12 = flat % SEND_HEADS
        wb = rec * (SEND_REC // 2) + side * (LATENT // 4)
        mW = cor.mSendW
        sx = cor.smem_x
        mma_o = cor.mma_o_pipeline
        gAccM = cor.mAccM
        gAccL = cor.mAccL
        m_row = cor.cta_v * self.cta_m_rows + i
        lse_w = self._bits(
            (cute.math.log2(row_sum, fastmath=True) + cor.softmax_scale_log2 * row_max)
            * cutlass.Float32(1.0 / LOG2_E)
        )
        pbase = cute.recast_ptr(cor.mAccO[None, None, slot].iterator, dtype=cutlass.Int32) + (
            m_row * (LATENT // 2))
        tA0 = cor.tOtO_staged[None, None, None, 0][(None, None), 0, 0]
        tA1 = cor.tOtO_staged[None, None, None, 1][(None, None), 0, 0]
        ld_t = tcgen05.make_tmem_copy(tmem_load_atom, tA0)
        ld_s = ld_t.get_slice(ctidx)
        tT0 = ld_s.partition_S(tA0)
        tT1 = ld_s.partition_S(tA1)

        cO = cute.make_identity_tensor((self.cta_m_rows, self.mma_pv_tiler[1]))
        tTR_cO = ld_s.partition_D(cO)
        rAcc = cute.make_fragment_like(tTR_cO[None, None, 0], self.acc_dtype)

        s_h0 = o_state.clone()
        self._ikp("co_ewait")
        mma_o.consumer_wait(o_state)
        o_state.advance()
        s_h1 = o_state.clone()
        mma_o.consumer_wait(o_state)
        o_state.advance()
        self._ike()
        if ctidx == 0:
            self._evseg(seg, 2)

        import os as _os
        if cutlass.const_expr(_os.environ.get("K3_EPI_SKIP", "0") == "1"):
            # timing only (wrong results): a single segment's epilogue releases O at once, no loads / stores
            if single:
                mma_o.consumer_release(s_h0)
                mma_o.consumer_release(s_h1)
            else:
                self._epi8_stream(ld_t, tT0[None, None, 0], rAcc, inv, single, side, c, wb, mW, pbase, mma_o,
                                  s_h0, s_h1, ctidx, seg)
                if ctidx < self.cta_m_rows:
                    gAccM[m_row, slot] = row_max
                    gAccL[m_row, slot] = row_sum
            return o_state
        if single:
            # the run-end chunks: side 0 X[112 .. 127] (half 0, chunk 3) and X[0 .. 15] (half 1, chunk 0),
            # side 1 Y[0 .. 15] (half 0, chunk 0) and Y[112 .. 127] (half 1, chunk 3)
            cute.copy(ld_t, tT0[None, None, 3 - 3 * side], rAcc)
            S0 = self._words(rAcc, inv, True)
            cute.copy(ld_t, tT1[None, None, 3 * side], rAcc)
            S1 = self._words(rAcc, inv, True)
            if ctidx % 32 == 0:
                self._evd_w(seg, ctidx // 32, 0)
            if cutlass.const_expr(_os.environ.get("K3_EDGE_SKIP", "0") != "1"):
                self._epi8_edges(mW, sx, i, side, c, h12, wb, lse_w, S0, S1, seg)
            if ctidx % 32 == 0:
                self._evd_w(seg, ctidx // 32, 2)

        self._epi8_stream(ld_t, tT0[None, None, 0], rAcc, inv, single, side, c, wb, mW, pbase, mma_o,
                          s_h0, s_h1, ctidx, seg)

        if not single:
            if ctidx < self.cta_m_rows:
                gAccM[m_row, slot] = row_max
                gAccL[m_row, slot] = row_sum
        return o_state

    @cute.jit
    def _epilogue_nat(self, cor, o_state, slot, single, req, seg, inv, row_sum, row_max, pm=None):
        """epi_nat: both O halves of a finished segment straight from TMEM, chunk q = run words [16 q, 16 q +
        16) of the thread's row (side s: latent [256 s, 256 s + 256)).  A single segment's run goes out as the
        32-byte sectors [c + 8 m, c + 8 m + 8) (c = -R mod 8 for record R) plus the run's first c and last 8 - c
        words (side 1: and the LSE word) as aligned pieces -- the sectors they share with the neighbouring runs
        are completed by those runs' threads; a split segment's BF16 partial row as aligned 32-byte stores."""
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        ctidx = cor.ctidx
        i = ctidx % self.cta_m_rows
        side = ctidx // self.cta_m_rows
        flat = (cor.qtile * 2 + cor.cta_v) * self.cta_m_rows + i
        rec = self._send_rec(cor.rows, req, flat)
        # (opaque zero: keeps c a run-time value, so the code is the one the 514-BF16 layout runs)
        c = (8 - ((rec * (SEND_REC // 2) + self._opaque0()) & 7)) & 7
        wb = rec * (SEND_REC // 2) + side * (LATENT // 4)
        mW = cor.mSendW
        mma_o = cor.mma_o_pipeline
        gAccM = cor.mAccM
        gAccL = cor.mAccL
        m_row = cor.cta_v * self.cta_m_rows + i
        zero = cutlass.Int32(0)
        lse_w = self._bits(
            (cute.math.log2(row_sum, fastmath=True) + cor.softmax_scale_log2 * row_max)
            * cutlass.Float32(1.0 / LOG2_E)
        )
        pbase = cute.recast_ptr(cor.mAccO[None, None, slot].iterator, dtype=cutlass.Int32) + (
            m_row * (LATENT // 2) + side * (LATENT // 4))
        tA0 = cor.tOtO_staged[None, None, None, 0][(None, None), 0, 0]
        ld_t = tcgen05.make_tmem_copy(tmem_load_atom, tA0)
        ld_s = ld_t.get_slice(ctidx)
        tq0 = ld_s.partition_S(tA0)[None, None, 0]
        cO = cute.make_identity_tensor((self.cta_m_rows, self.mma_pv_tiler[1]))
        tTR_cO = ld_s.partition_D(cO)
        rAcc = cute.make_fragment_like(tTR_cO[None, None, 0], self.acc_dtype)
        # a split segment's partial is stored as is (scale 1.0: bitwise the unscaled words)
        sc = cutlass.Float32(1.0)
        if single:
            sc = inv

        s_h0 = o_state.clone()
        self._ikp("co_ewait")
        mma_o.consumer_wait(o_state)
        o_state.advance()
        s_h1 = o_state.clone()
        mma_o.consumer_wait(o_state)
        o_state.advance()
        self._ike()
        if ctidx == 0:
            self._evseg(seg, 2)
        carry = [zero] * 8
        for q in cutlass.range(8, unroll=1):
            cute.copy(ld_t, cute.make_tensor(tq0.iterator + 32 * q, tq0.layout), rAcc)
            x = self._words(rAcc, sc, True)
            if single:
                z = self._shift(carry + x, c, 16)
                if q == 0:
                    if c != 0:
                        # the run's first c words
                        if (c & 1) != 0:
                            mW[wb] = x[0]
                        if (c & 2) != 0:
                            o1 = (c & 1) != 0
                            self._st8b([x[1] if o1 else x[0], x[2] if o1 else x[1]],
                                       mW.iterator + (wb + (c & 1)))
                        if (c & 4) != 0:
                            zf = self._shift([x[k] for k in range(8)] + [zero] * 7, c & 3, 4)
                            self._st16(zf, mW.iterator + (wb + (c & 3)))
                else:
                    self._st32([z[k] for k in range(8)], mW.iterator + (wb + 16 * q - 8 + c))
                self._st32([z[8 + k] for k in range(8)], mW.iterator + (wb + 16 * q + c))
            else:
                pp = pbase + 16 * q
                self._st32([x[k] for k in range(8)], pp)
                self._st32([x[8 + k] for k in range(8)], pp + 8)
            carry = [x[8 + k] for k in range(8)]
            if cutlass.const_expr(self.trace[0] != 0 and len(self.trace) > 3 and self.trace[3] == 3):
                if ctidx == 0:
                    trace_cute.event_dyn(self.trace[0], 16 + 4 * cutlass.min(seg, 3) + (5 + q) // 4, (5 + q) % 4,
                                         self._cta_lin())
            if q == 3:
                cute.arch.fence_view_async_tmem_load()
                mma_o.consumer_release(s_h0)
                if ctidx == 0:
                    self._evseg(seg, 3)
        cute.arch.fence_view_async_tmem_load()
        mma_o.consumer_release(s_h1)
        if ctidx == 0:
            self._evseg(seg, 5)
        if single:
            # the run's last 8 - c words (side 1: and the LSE word)
            if c == 0:
                self._st32(carry, mW.iterator + (wb + 120))
                if side == 1:
                    mW[wb + 128] = lse_w
            else:
                tz = self._shift(carry + [lse_w if side == 1 else zero] + [zero] * 6, c, 8)
                s0 = wb + 120 + c
                n_w = 8 - c + side
                if n_w == 8:
                    self._st32(tz, mW.iterator + s0)
                else:
                    if (n_w & 4) != 0:
                        self._st16([tz[0], tz[1], tz[2], tz[3]], mW.iterator + s0)
                    if (n_w & 2) != 0:
                        o4 = (n_w & 4) != 0
                        self._st8b([tz[4] if o4 else tz[0], tz[5] if o4 else tz[1]],
                                   mW.iterator + (s0 + (n_w & 4)))
                    if (n_w & 1) != 0:
                        o2 = (n_w & 2) != 0
                        o4 = (n_w & 4) != 0
                        lo = tz[2] if o2 else tz[0]
                        hi = tz[6] if o2 else tz[4]
                        mW[s0 + (n_w & 6)] = hi if o4 else lo
        else:
            if ctidx < self.cta_m_rows:
                gAccM[m_row, slot] = row_max
                gAccL[m_row, slot] = row_sum
            if cutlass.const_expr(pm is not None):
                if pm == 2:
                    # publish the partial (every correction thread's stores precede the release through the
                    # barrier: a release is cumulative) for the group that merges it
                    self.epilogue_exchange_bar.arrive_and_wait()
                    if ctidx == 0:
                        cute.arch.store(cor.mFlags.iterator + (slot * 2 + cor.cta_v), cutlass.Int32(1),
                                        sem="release", scope="gpu")
                        self._evseg(seg, 4)
        return o_state

    @cute.jit
    def _epilogue_merge(self, cor, o_state, slot, req, seg, row_sum, row_max, m_o, l_o):
        """pair_merge's consumer epilogue: ``_epilogue_nat``'s single-segment output of (a O + b O') / L, O this
        CTA's accumulator (frame row_max, sum row_sum), O' the next group's BF16 partial (frame m_o, sum l_o),
        TMA-staged in the K stages by _pm_prefetch (128B swizzle: a warp's reads are conflict-free)."""
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        ctidx = cor.ctidx
        i = ctidx % self.cta_m_rows
        side = ctidx // self.cta_m_rows
        flat = (cor.qtile * 2 + cor.cta_v) * self.cta_m_rows + i
        rec = self._send_rec(cor.rows, req, flat)
        # (opaque zero: keeps c a run-time value, so the code is the one the 514-BF16 layout runs)
        c = (8 - ((rec * (SEND_REC // 2) + self._opaque0()) & 7)) & 7
        wb = rec * (SEND_REC // 2) + side * (LATENT // 4)
        mW = cor.mSendW
        mma_o = cor.mma_o_pipeline
        zero = cutlass.Int32(0)
        s2 = cor.softmax_scale_log2
        mm = cute.arch.fmax(row_max, m_o)
        a_ = cute.math.exp2((row_max - mm) * s2, approx=True, ftz=True)
        b_ = cute.math.exp2((m_o - mm) * s2, approx=True, ftz=True)
        lsum = a_ * row_sum + b_ * l_o
        inv_l = cutlass.Float32(1.0) / lsum
        wa = a_ * inv_l
        wo = b_ * inv_l
        lse_w = self._bits((cute.math.log2(lsum, fastmath=True) + s2 * mm) * cutlass.Float32(1.0 / LOG2_E))
        # the staged partial: row i of box b at b * 8192 + 128 i bytes, its 16-byte unit u at (u ^ (i % 8)) * 16
        # (128B swizzle); this thread's chunk q, piece k is box side * 4 + q // 2, unit (q % 2) * 4 + k
        sp = cute.recast_ptr(cor.smem_k, dtype=cutlass.Int32) + (side * 4 * 2048 + i * 32)
        tA0 = cor.tOtO_staged[None, None, None, 0][(None, None), 0, 0]
        ld_t = tcgen05.make_tmem_copy(tmem_load_atom, tA0)
        ld_s = ld_t.get_slice(ctidx)
        tq0 = ld_s.partition_S(tA0)[None, None, 0]
        cO = cute.make_identity_tensor((self.cta_m_rows, self.mma_pv_tiler[1]))
        tTR_cO = ld_s.partition_D(cO)
        rAcc = cute.make_fragment_like(tTR_cO[None, None, 0], self.acc_dtype)

        s_h0 = o_state.clone()
        mma_o.consumer_wait(o_state)
        o_state.advance()
        s_h1 = o_state.clone()
        mma_o.consumer_wait(o_state)
        o_state.advance()
        if ctidx == 0:
            self._evseg(seg, 2)
        cute.arch.mbarrier_wait(cor.pm_mbar, 0)
        carry = [zero] * 8
        for p2 in cutlass.range(4, unroll=1):
            for h in cutlass.range_constexpr(2):
                q = 2 * p2 + h
                cute.copy(ld_t, cute.make_tensor(tq0.iterator + 32 * q, tq0.layout), rAcc)
                for k in cutlass.range_constexpr(4):
                    u = h * 4 + k
                    pw = cute.make_tensor((sp + (p2 * 2048 + (u ^ (i % 8)) * 4)).align(16),
                                          cute.make_layout(4)).load()
                    for w2 in cutlass.range_constexpr(4):
                        w = 4 * k + w2
                        # word w = BF16 columns (2 w, 2 w + 1) of the chunk
                        lo = self._f32(pw[w2] << 16)
                        hi = self._f32(pw[w2] & cutlass.Int32(-65536))
                        t2 = cute.arch.mul_packed_f32x2((lo, hi), (wo, wo))
                        r2 = cute.arch.fma_packed_f32x2((rAcc[2 * w], rAcc[2 * w + 1]), (wa, wa), t2)
                        rAcc[2 * w] = r2[0]
                        rAcc[2 * w + 1] = r2[1]
                x = self._words(rAcc, cutlass.Float32(1.0), False)
                z = self._shift(carry + x, c, 16)
                if q == 0:
                    if c != 0:
                        if (c & 1) != 0:
                            mW[wb] = x[0]
                        if (c & 2) != 0:
                            o1 = (c & 1) != 0
                            self._st8b([x[1] if o1 else x[0], x[2] if o1 else x[1]], mW.iterator + (wb + (c & 1)))
                        if (c & 4) != 0:
                            zf = self._shift([x[k] for k in range(8)] + [zero] * 7, c & 3, 4)
                            self._st16(zf, mW.iterator + (wb + (c & 3)))
                else:
                    self._st32([z[k] for k in range(8)], mW.iterator + (wb + 16 * q - 8 + c))
                self._st32([z[8 + k] for k in range(8)], mW.iterator + (wb + 16 * q + c))
                carry = [x[8 + k] for k in range(8)]
                if q == 3:
                    cute.arch.fence_view_async_tmem_load()
                    mma_o.consumer_release(s_h0)
        cute.arch.fence_view_async_tmem_load()
        mma_o.consumer_release(s_h1)
        if ctidx == 0:
            self._evseg(seg, 5)
        if c == 0:
            self._st32(carry, mW.iterator + (wb + 120))
            if side == 1:
                mW[wb + 128] = lse_w
        else:
            tz = self._shift(carry + [lse_w if side == 1 else zero] + [zero] * 6, c, 8)
            s0 = wb + 120 + c
            n_w = 8 - c + side
            if n_w == 8:
                self._st32(tz, mW.iterator + s0)
            else:
                if (n_w & 4) != 0:
                    self._st16([tz[0], tz[1], tz[2], tz[3]], mW.iterator + s0)
                if (n_w & 2) != 0:
                    o4 = (n_w & 4) != 0
                    self._st8b([tz[4] if o4 else tz[0], tz[5] if o4 else tz[1]], mW.iterator + (s0 + (n_w & 4)))
                if (n_w & 1) != 0:
                    o2 = (n_w & 2) != 0
                    o4 = (n_w & 4) != 0
                    lo = tz[2] if o2 else tz[0]
                    hi = tz[6] if o2 else tz[4]
                    mW[s0 + (n_w & 6)] = hi if o4 else lo
        return o_state

    @cute.jit
    def _pm_l2_prefetch(self, mFlags, mAccO, cta_v, slot):
        """One thread: if the partner's partial (slot + NUM_Q_TILES) is published already, its 64 KB slice for
        this CTA into L2 ahead of the merge (written early in a long attention, it may have left L2)."""
        slot_p = slot + NUM_Q_TILES
        f = cute.arch.load(mFlags.iterator + (slot_p * 2 + cta_v), cutlass.Int32, sem="acquire", scope="gpu")
        if f != 0:
            from cutlass._mlir.dialects import nvvm
            sl = cute.recast_ptr(mAccO[None, None, slot_p].iterator, dtype=cutlass.Int32) + (
                cta_v * self.cta_m_rows * (LATENT // 2))
            for h in cutlass.range_constexpr(4):
                nvvm.cp_async_bulk_prefetch((sl + h * 4096).to_llvm_ptr(), cutlass.Int32(16384).ir_value())

    @cute.jit
    def _pm_prefetch(self, cor, slot, seg=0):
        """pair_merge: wait for the next group's partial (its release flag; consumes it), then TMA this CTA's 64
        rows of it (slot + NUM_Q_TILES: 8 boxes of 64 x 64 BF16, 128B-swizzled) into the K stages -- free: every
        QK of the CTA is done -- completing on pm_mbar; returns this thread's row's (max, sum) of the partial."""
        ctidx = cor.ctidx
        slot_p = slot + NUM_Q_TILES
        fptr = cor.mFlags.iterator + (slot_p * 2 + cor.cta_v)
        if ctidx == 0:
            self._evseg(seg, 14)
            f = cute.arch.load(fptr, cutlass.Int32, sem="acquire", scope="gpu")
            while f == 0:
                cute.arch.inline_ptx("nanosleep.u32 64;")
                f = cute.arch.load(fptr, cutlass.Int32, sem="acquire", scope="gpu")
            cute.arch.store(fptr, cutlass.Int32(0))
            self._evseg(seg, 15)
            cute.arch.mbarrier_arrive_and_expect_tx(cor.pm_mbar, self.cta_m_rows * LATENT * 2)
        if ctidx < 32:
            # the whole warp issues the TMA (the copy elects one lane: a one-thread elect.sync hangs); every lane
            # orders the partner's generic-proxy stores (acquired by lane 0) before the async-proxy reads
            cute.arch.sync_warp()
            cute.arch.fence_proxy("async.global")
            po_l = sm100_utils.make_smem_layout(OperandMajorMode.K, (64, 64), self.o_dtype, 8)
            sPO = cute.make_tensor(cute.recast_ptr(cor.smem_k, po_l.inner, dtype=self.o_dtype), po_l.outer)
            gPO = cute.local_tile(cor.mPO, (64, 64), (None, None, None))
            tPOs, tPOg = cpasync.tma_partition(
                cor.tma_atom_po, 0, cute.make_layout(1), cute.group_modes(sPO, 0, 2), cute.group_modes(gPO, 0, 2)
            )
            for b in cutlass.range_constexpr(LATENT // 64):
                cute.copy(cor.tma_atom_po, tPOg[(None, cor.cta_v, b, slot_p)], tPOs[(None, b)],
                          tma_bar_ptr=cor.pm_mbar)
        self.epilogue_exchange_bar.arrive_and_wait()
        # (ordered after the acquire by the barrier)
        i = ctidx % self.cta_m_rows
        m_row = cor.cta_v * self.cta_m_rows + i
        gAccM = cor.mAccM
        gAccL = cor.mAccL
        m_o = gAccM[m_row, slot_p]
        l_o = gAccL[m_row, slot_p]
        return m_o, l_o

    @cute.jit
    def _epi8_stream(self, ld_t, tq0, rAcc, inv, single, side, c, wb, mW, pbase, mma_o, s_h0, s_h1, ctidx,
                     seg):
        """The 8 chunks of ``_epilogue8`` as a run-time loop (one copy of the body: the epilogue runs while
        the other warps execute other code, so its instruction footprint costs i-cache misses)."""
        if single:
            carry = [cutlass.Int32(0)] * 8
            keep = [cutlass.Int32(0)] * 8
            for q in cutlass.range(8, unroll=1):
                h = q // 4
                pos = 64 * (1 - h) + side * (128 * h - 64) + 16 * (q % 4)
                cute.copy(ld_t, cute.make_tensor(tq0.iterator + 32 * q, tq0.layout), rAcc)
                x = self._words(rAcc, inv, True)
                z = self._shift(carry + x, c, 16)
                # the window ending in this chunk: previous chunk (time order) + this one's first c words
                prev = pos - 16
                if q == 4 and side == 0:
                    prev = cutlass.Int32(112)
                if q != 0 and (side == 1 or q != 4 or c == 0):
                    self._st32([z[k] for k in range(8)], mW.iterator + (wb + prev + 8 + c))
                self._st32([z[8 + k] for k in range(8)], mW.iterator + (wb + pos + c))
                keep = [x[k] if q == 0 else keep[k] for k in range(8)]
                carry = [x[8 + k] for k in range(8)]
                if cutlass.const_expr(self.trace[0] != 0 and len(self.trace) > 3 and self.trace[3] == 3):
                    if ctidx == 0:
                        trace_cute.event_dyn(self.trace[0], 16 + 4 * cutlass.min(seg, 3) + (5 + q) // 4, (5 + q) % 4,
                                             self._cta_lin())
                if q == 3:
                    cute.arch.fence_view_async_tmem_load()
                    mma_o.consumer_release(s_h0)
                    if ctidx == 0:
                        self._evseg(seg, 3)
            if side == 0:
                z = self._shift(carry + keep, c, 8)
                self._st32(z, mW.iterator + (wb + 56 + c))
            else:
                if c == 0:
                    self._st32(carry, mW.iterator + (wb + 120))
        else:
            for q in cutlass.range(8, unroll=1):
                h = q // 4
                pos = 64 * (1 - h) + side * (128 * h - 64) + 16 * (q % 4)
                cute.copy(ld_t, cute.make_tensor(tq0.iterator + 32 * q, tq0.layout), rAcc)
                x = self._words(rAcc, inv, False)
                pp = pbase + (pos + 128 * side)
                self._st32([x[k] for k in range(8)], pp)
                self._st32([x[8 + k] for k in range(8)], pp + 8)
                if q == 3:
                    cute.arch.fence_view_async_tmem_load()
                    mma_o.consumer_release(s_h0)
                    if ctidx == 0:
                        self._evseg(seg, 3)
        cute.arch.fence_view_async_tmem_load()
        mma_o.consumer_release(s_h1)
        if ctidx == 0:
            self._evseg(seg, 5)

    @cute.jit
    def _words(self, rAcc, inv, scale: cutlass.Constexpr):
        """A 32-column FP32 chunk (times ``inv`` when ``scale``) as 16 BF16x2 words."""
        if cutlass.const_expr(scale):
            for k in cutlass.range(cute.size(rAcc), vectorize=True, unroll_full=True):
                rAcc[k] = rAcc[k] * inv
        rO = cute.make_fragment_like(rAcc, self.o_dtype)
        rO.store(rAcc.load().to(self.o_dtype))
        rW = cute.recast_tensor(rO, cutlass.Int32)
        return [rW[k] for k in range(16)]

    @cute.jit
    def _epi8_edges(self, mW, sx, i, side, c, h12, wb, lse_w, S0, S1, seg=0):
        """The two run-end sectors of ``_epilogue8`` (single segments).  Side 0: S0 = X[112 .. 127],
        S1 = X[0 .. 15]; side 1: S0 = Y[0 .. 15], S1 = Y[112 .. 127]."""
        zero = cutlass.Int32(0)
        if cutlass.const_expr(self.edge_pieces):
            # edge_pieces: no exchange -- every thread writes its own words of both straddling sectors as
            # aligned b32 / v2 / v4 pieces (what the exchange path below does only for rows whose neighbour record is in
            # another CTA): side 0 its run's first c words (S1[0 .. c)) and last 8 - c (S0[8 + c ..)); side 1
            # its first c (S0[0 .. c)) and last 8 - c plus the LSE (S1[8 + c ..], lse)
            # (c == 0: the stream wrote both run ends as full sectors; only side 1's LSE word is left)
            if c != 0:
                # the run's first c words, the sector they share ending at wb + c (aligned)
                head = [S1[k] if side == 0 else S0[k] for k in range(8)]
                if (c & 1) != 0:
                    mW[wb] = head[0]
                if (c & 2) != 0:
                    o1 = (c & 1) != 0
                    self._st8b([head[1] if o1 else head[0], head[2] if o1 else head[1]],
                               mW.iterator + (wb + (c & 1)))
                if (c & 4) != 0:
                    zf = self._shift(head + [zero] * 7, c & 3, 4)
                    self._st16(zf, mW.iterator + (wb + (c & 3)))
                # the run's last 8 - c words (side 1: and the LSE) from the aligned sector start wb + 120 + c
                tail = [S0[8 + k] if side == 0 else S1[8 + k] for k in range(8)]
                z = self._shift(tail + [lse_w if side == 1 else zero] + [zero] * 6, c, 8)
                s0 = wb + 120 + c
                n_w = 8 - c + side
                if n_w == 8:
                    self._st32(z, mW.iterator + s0)
                else:
                    if (n_w & 4) != 0:
                        self._st16([z[0], z[1], z[2], z[3]], mW.iterator + s0)
                    if (n_w & 2) != 0:
                        o4 = (n_w & 4) != 0
                        self._st8b([z[4] if o4 else z[0], z[5] if o4 else z[1]],
                                   mW.iterator + (s0 + (n_w & 4)))
                    if (n_w & 1) != 0:
                        o2 = (n_w & 2) != 0
                        o4 = (n_w & 4) != 0
                        lo = z[2] if o2 else z[0]
                        hi = z[6] if o2 else z[4]
                        mW[s0 + (n_w & 6)] = hi if o4 else lo
            else:
                if side == 1:
                    mW[wb + 128] = lse_w
            return
        # the row-sum exchange's reads are done before the messages reuse the buffer
        self.epilogue_exchange_bar.arrive_and_wait()
        if i % 32 == 0:
            self._evd_w(seg, (side * 64 + i) // 32, 1)
        if c != 0:
            if side == 1:
                if c <= 4:
                    self._put4(sx, i, [S0[0], S0[1], S0[2], S0[3]])
            else:
                if c >= 5:
                    self._put4(sx, i, [S0[12], S0[13], S0[14], S0[15]])
        self.epilogue_exchange_bar.arrive_and_wait()
        if c != 0:
            if side == 0:
                if c <= 4:
                    m = self._get4(sx, i)
                    z = self._shift([S0[8 + k] for k in range(8)] + m + [zero] * 3, c, 8)
                    self._st32(z, mW.iterator + (wb + 120 + c))
            else:
                if c >= 5:
                    m = self._get4(sx, i)
                    z = self._shift(m + [S0[k] for k in range(8)] + [zero] * 3, c - 4, 8)
                    self._st32(z, mW.iterator + (wb + c - 8))
        self.epilogue_exchange_bar.arrive_and_wait()
        if side == 1:
            if i < self.cta_m_rows - 1 and h12 != SEND_HEADS - 1:
                if c == 0 or c >= 5:
                    self._put4(sx, i, [S1[13], S1[14], S1[15], lse_w])
        else:
            if i > 0 and h12 != 0:
                if c >= 1 and c <= 3:
                    self._put4(sx, i - 1, [S1[0], S1[1], S1[2], S1[3]])
        self.epilogue_exchange_bar.arrive_and_wait()
        if side == 1:
            if i < self.cta_m_rows - 1 and h12 != SEND_HEADS - 1:
                if c >= 1 and c <= 4:
                    m = self._get4(sx, i)
                    z = self._shift([S1[8 + k] for k in range(8)] + [lse_w] + m + [zero] * 2, c, 8)
                    self._st32(z, mW.iterator + (wb + 120 + c))
            else:
                # the next record is not this CTA's: our own words of the shared sector
                if c == 0:
                    mW[wb + 128] = lse_w
                else:
                    z = self._shift([S1[8 + k] for k in range(8)] + [lse_w] + [zero] * 6, c, 8)
                    s0 = wb + 120 + c
                    n_w = 9 - c
                    if n_w == 8:
                        self._st32(z, mW.iterator + s0)
                    else:
                        if (n_w & 4) != 0:
                            self._st16([z[0], z[1], z[2], z[3]], mW.iterator + s0)
                        if (n_w & 2) != 0:
                            o4 = (n_w & 4) != 0
                            self._st8b([z[4] if o4 else z[0], z[5] if o4 else z[1]],
                                       mW.iterator + (s0 + (n_w & 4)))
                        if (n_w & 1) != 0:
                            o2 = (n_w & 2) != 0
                            o4 = (n_w & 4) != 0
                            lo = z[2] if o2 else z[0]
                            hi = z[6] if o2 else z[4]
                            mW[s0 + (n_w & 6)] = hi if o4 else lo
        else:
            if i > 0 and h12 != 0:
                if c >= 4:
                    m = self._get4(sx, i - 1)
                    z = self._shift(m + [S1[k] for k in range(8)] + [zero] * 3, c - 4, 8)
                    self._st32(z, mW.iterator + (wb + c - 8))
            else:
                # the previous record is not this CTA's: our first c words
                if c != 0:
                    if (c & 1) != 0:
                        mW[wb] = S1[0]
                    if (c & 2) != 0:
                        o1 = (c & 1) != 0
                        self._st8b([S1[1] if o1 else S1[0], S1[2] if o1 else S1[1]],
                                   mW.iterator + (wb + (c & 1)))
                    if (c & 4) != 0:
                        z = self._shift([S1[k] for k in range(8)] + [zero] * 7, c & 3, 4)
                        self._st16(z, mW.iterator + (wb + (c & 3)))

    # ------------------------------------------------- deferred epilogue (epi_defer)

    def _dz(self):
        """An empty drain state: [pending chunks, single, run word base, shift c, slot, LSE word, carry x 8,
        held chunk x 16] (all Int32)."""
        z = cutlass.Int32(0)
        return [z] * (6 + 8 + 16)

    @cute.jit
    def _stg_tensor(self, cor):
        """The staging columns as ``stg_slots`` 16-column slots in the O accumulator's lane mapping (lane = row
        + 64 side: every thread owns its lane, i.e. its own 128-word run)."""
        tA0 = cor.tOtO_staged[None, None, None, 0][(None, None), 0, 0]
        layout = cute.make_layout(
            (tA0.shape[0], (16, tA0.shape[1][1]), self.stg_slots),
            stride=(tA0.stride[0], (1, tA0.stride[1][1]), 16),
        )
        return cute.make_tensor(cor.tmem_ptr + self.tmem_stg_offset, layout)

    @cute.jit
    def _epi_stage(self, cor, o_state, slot, single, req, seg, inv, row_sum, row_max):
        """epi_defer's blocking part: both O halves out of TMEM once (normalized for a single segment), as BF16
        words into the staging slots -- natural run chunk j (run words [16 j, 16 j + 16)) in slot j - 1, chunk
        0 in registers -- then O is released.  Returns (o_state, the drain state)."""
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        ctidx = cor.ctidx
        i = ctidx % self.cta_m_rows
        side = ctidx // self.cta_m_rows
        flat = (cor.qtile * 2 + cor.cta_v) * self.cta_m_rows + i
        rec = self._send_rec(cor.rows, req, flat)
        # (opaque zero: keeps c a run-time value, so the code is the one the 514-BF16 layout runs)
        c = (8 - ((rec * (SEND_REC // 2) + self._opaque0()) & 7)) & 7
        wb = rec * (SEND_REC // 2) + side * (LATENT // 4)
        mma_o = cor.mma_o_pipeline
        m_row = cor.cta_v * self.cta_m_rows + i
        lse_w = self._bits(
            (cute.math.log2(row_sum, fastmath=True) + cor.softmax_scale_log2 * row_max)
            * cutlass.Float32(1.0 / LOG2_E)
        )
        tA0 = cor.tOtO_staged[None, None, None, 0][(None, None), 0, 0]
        ld_t = tcgen05.make_tmem_copy(tmem_load_atom, tA0)
        ld_s = ld_t.get_slice(ctidx)
        tq0 = ld_s.partition_S(tA0)[None, None, 0]
        cO = cute.make_identity_tensor((self.cta_m_rows, self.mma_pv_tiler[1]))
        tTR_cO = ld_s.partition_D(cO)
        rAcc = cute.make_fragment_like(tTR_cO[None, None, 0], self.acc_dtype)

        tStg = self._stg_tensor(cor)
        st_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), self.acc_dtype
        )
        st_tiled = tcgen05.make_tmem_copy(st_atom, tStg)
        st_thr = st_tiled.get_slice(ctidx)
        tStg_d = st_thr.partition_D(tStg)
        cStg_s = st_thr.partition_S(cute.make_identity_tensor(tStg.shape))
        rS = cute.make_fragment_like(cStg_s[None, None, None, 0], self.acc_dtype)
        rSw = cute.recast_tensor(rS, cutlass.Int32)

        # a split segment's partial is stored as is (scale 1.0: bitwise the unscaled words)
        sc = cutlass.Float32(1.0)
        if single:
            sc = inv
        s_h0 = o_state.clone()
        self._ikp("co_ewait")
        mma_o.consumer_wait(o_state)
        o_state.advance()
        s_h1 = o_state.clone()
        mma_o.consumer_wait(o_state)
        o_state.advance()
        self._ike()
        if ctidx == 0:
            self._evseg(seg, 2)
        hold = [cutlass.Int32(0)] * 16
        for q in cutlass.range(8, unroll=1):
            cute.copy(ld_t, cute.make_tensor(tq0.iterator + 32 * q, tq0.layout), rAcc)
            x = self._words(rAcc, sc, True)
            # TMEM chunk q (time order: half 0 first) is run chunk j: side 1 holds latent [256, 512) in order,
            # side 0's half 0 is its run's second half
            j = (q + 4 * (1 - side)) % 8
            hold = [x[k] if j == 0 else hold[k] for k in range(16)]
            if j != 0:
                for k in cutlass.range_constexpr(16):
                    rSw[k] = x[k]
                cute.copy(st_tiled, rS, tStg_d[None, None, None, j - 1])
            if q == 3:
                cute.arch.fence_view_async_tmem_load()
                mma_o.consumer_release(s_h0)
                if ctidx == 0:
                    self._evseg(seg, 3)
        cute.arch.fence_view_async_tmem_store()
        cute.arch.fence_view_async_tmem_load()
        mma_o.consumer_release(s_h1)
        if ctidx == 0:
            self._evseg(seg, 5)
        sg = cutlass.Int32(0)
        gAccM = cor.mAccM
        gAccL = cor.mAccL
        if single:
            sg = cutlass.Int32(1)
        else:
            if ctidx < self.cta_m_rows:
                gAccM[m_row, slot] = row_max
                gAccL[m_row, slot] = row_sum
        return o_state, [cutlass.Int32(8), sg, wb, c, slot, lse_w] + [cutlass.Int32(0)] * 8 + hold

    @cute.jit
    def _drain_one(self, cor, ds):
        """Store the next pending chunk of the staged output (natural order; drain state ``ds``, see _dz):
        a single segment's run with the 32-byte sector shift c and partial-sector pieces at both run ends
        (side 1's tail carries the LSE word), a split segment's chunk as two aligned 32-byte stores."""
        pend, sg, wb, c, slot, lse = ds[0], ds[1], ds[2], ds[3], ds[4], ds[5]
        carry = [ds[6 + k] for k in range(8)]
        hold = [ds[14 + k] for k in range(16)]
        ctidx = cor.ctidx
        side = ctidx // self.cta_m_rows
        zero = cutlass.Int32(0)
        mW = cor.mSendW
        j = 8 - pend
        tStg = self._stg_tensor(cor)
        ld_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)), self.acc_dtype
        )
        ld_tiled = tcgen05.make_tmem_copy(ld_atom, tStg)
        ld_thr = ld_tiled.get_slice(ctidx)
        tStg_s = ld_thr.partition_S(tStg)
        cStg_d = ld_thr.partition_D(cute.make_identity_tensor(tStg.shape))
        rL = cute.make_fragment_like(cStg_d[None, None, None, 0], self.acc_dtype)
        rLw = cute.recast_tensor(rL, cutlass.Int32)
        cute.copy(ld_tiled, tStg_s[None, None, None, cutlass.max(j - 1, 0)], rL)
        x = [hold[k] if j == 0 else rLw[k] for k in range(16)]
        if sg == 1:
            z = self._shift(carry + x, c, 16)
            if j == 0:
                # the run's first c words (a sector shared with the run before)
                if c != 0:
                    if (c & 1) != 0:
                        mW[wb] = x[0]
                    if (c & 2) != 0:
                        o1 = (c & 1) != 0
                        self._st8b([x[1] if o1 else x[0], x[2] if o1 else x[1]], mW.iterator + (wb + (c & 1)))
                    if (c & 4) != 0:
                        zf = self._shift([x[k] for k in range(8)] + [zero] * 7, c & 3, 4)
                        self._st16(zf, mW.iterator + (wb + (c & 3)))
            else:
                self._st32([z[k] for k in range(8)], mW.iterator + (wb + 16 * j - 8 + c))
            self._st32([z[8 + k] for k in range(8)], mW.iterator + (wb + 16 * j + c))
            if j == 7:
                # the run's last 8 - c words (side 1: and the LSE word): a sector shared with the run after
                if c == 0:
                    self._st32([x[8 + k] for k in range(8)], mW.iterator + (wb + 120))
                    if side == 1:
                        mW[wb + 128] = lse
                else:
                    tz = self._shift([x[8 + k] for k in range(8)] + [lse if side == 1 else zero] + [zero] * 6, c, 8)
                    s0 = wb + 120 + c
                    n_w = 8 - c + side
                    if n_w == 8:
                        self._st32(tz, mW.iterator + s0)
                    else:
                        if (n_w & 4) != 0:
                            self._st16([tz[0], tz[1], tz[2], tz[3]], mW.iterator + s0)
                        if (n_w & 2) != 0:
                            o4 = (n_w & 4) != 0
                            self._st8b([tz[4] if o4 else tz[0], tz[5] if o4 else tz[1]],
                                       mW.iterator + (s0 + (n_w & 4)))
                        if (n_w & 1) != 0:
                            o2 = (n_w & 2) != 0
                            o4 = (n_w & 4) != 0
                            lo = tz[2] if o2 else tz[0]
                            hi = tz[6] if o2 else tz[4]
                            mW[s0 + (n_w & 6)] = hi if o4 else lo
        else:
            m_row = cor.cta_v * self.cta_m_rows + ctidx % self.cta_m_rows
            pp = cute.recast_ptr(cor.mAccO[None, None, slot].iterator, dtype=cutlass.Int32) + (
                m_row * (LATENT // 2) + side * (LATENT // 4) + 16 * j)
            self._st32([x[k] for k in range(8)], pp)
            self._st32([x[8 + k] for k in range(8)], pp + 8)
        return [pend - 1, sg, wb, c, slot, lse] + [x[8 + k] for k in range(8)] + hold

    @cute.jit
    def _drain_idle(self, cor, ds, pipe, state):
        """Drain pending chunks while ``pipe``'s ``state`` has not completed (warp-uniform decision)."""
        go = cutlass.Boolean(False)
        if ds[0] > 0:
            if not cute.arch.vote_any_sync(pipe.consumer_try_wait(state)):
                go = cutlass.Boolean(True)
        while go:
            ds = self._drain_one(cor, ds)
            go = cutlass.Boolean(False)
            if ds[0] > 0:
                if not cute.arch.vote_any_sync(pipe.consumer_try_wait(state)):
                    go = cutlass.Boolean(True)
        return ds

    @cute.jit
    def _drain_all(self, cor, ds):
        while ds[0] > 0:
            ds = self._drain_one(cor, ds)
        return ds

    @cute.jit
    def _correction_tile(
        self, cor, ld_tiled, tCor_c, cCor_c, cor_state, o_state, t, ds=None
    ):
        if cutlass.const_expr(ds is not None):
            # the previous segment's staged output goes out while this tile's record is not there yet
            ds = self._drain_idle(cor, ds, cor.p_cor_pipeline, cor_state)
        self._ikp("co_cwait")
        cor.p_cor_pipeline.consumer_wait(cor_state)
        self._ike()
        rCor = cute.make_fragment_like(cCor_c[None, None, None, 0], self.acc_dtype)
        cute.copy(ld_tiled, tCor_c[None, None, None, cor_state.index], rCor)
        corr = rCor[2]
        skip = cute.arch.vote_all_sync(rCor[3] == cutlass.Float32(1.0))
        cor.p_cor_pipeline.consumer_release(cor_state)
        cor_state.advance()

        if t > 0:
            o_state = self._rescale(cor, o_state, corr, skip)
        if cutlass.const_expr(ds is not None):
            return cor_state, o_state, ds
        return cor_state, o_state

    @cute.jit
    def _read_final(self, cor, ld_tiled, tCor_c, cCor_c, cor_state, ds=None):
        if cutlass.const_expr(ds is not None):
            ds = self._drain_idle(cor, ds, cor.p_cor_pipeline, cor_state)
        self._ikp("co_fwait")
        cor.p_cor_pipeline.consumer_wait(cor_state)
        self._ike()
        rCor = cute.make_fragment_like(cCor_c[None, None, None, 0], self.acc_dtype)
        cute.copy(ld_tiled, tCor_c[None, None, None, cor_state.index], rCor)
        v_sum = rCor[0]
        v_max = rCor[1]
        cor.p_cor_pipeline.consumer_release(cor_state)
        cor_state.advance()
        if cutlass.const_expr(ds is not None):
            return cor_state, v_sum, v_max, ds
        return cor_state, v_sum, v_max

    @cute.jit
    def _rescale(self, cor, o_state, corr, skip):
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
            self._ikp("co_owait")
            cor.mma_o_pipeline.consumer_wait(o_state)
            self._ike()
            self._ikp("co_resc")
            if not skip:
                tAcc = cor.tOtO_staged[None, None, None, iter_n][(None, None), 0, 0]
                ld_t = tcgen05.make_tmem_copy(tmem_load_atom, tAcc)
                st_t = tcgen05.make_tmem_copy(tmem_store_atom, tAcc)
                ld_s = ld_t.get_slice(cor.ctidx)
                tTR_tAcc = ld_s.partition_S(tAcc)
                cO = cute.make_identity_tensor((self.cta_m_rows, self.mma_pv_tiler[1]))
                tTR_cO = ld_s.partition_D(cO)
                # 32-column chunks through two rotating fragments: the load of
                # chunk j+1 is in flight while chunk j is scaled and stored, so
                # one TMEM latency is exposed per half instead of four, within
                # the correction warps' register budget.  This rescale sits on
                # the PV critical path, so its latency is the kernel's.
                nchunk = cute.size(tTR_cO, mode=[2])
                rA = cute.make_fragment_like(tTR_cO[None, None, 0], self.acc_dtype)
                rB = cute.make_fragment_like(tTR_cO[None, None, 0], self.acc_dtype)
                cute.copy(ld_t, tTR_tAcc[None, None, 0], rA)
                for j in cutlass.range_constexpr(nchunk):
                    if cutlass.const_expr(j + 1 < nchunk):
                        if cutlass.const_expr(j % 2 == 0):
                            cute.copy(ld_t, tTR_tAcc[None, None, j + 1], rB)
                        else:
                            cute.copy(ld_t, tTR_tAcc[None, None, j + 1], rA)
                    if cutlass.const_expr(j % 2 == 0):
                        for i in cutlass.range(
                            cute.size(rA), vectorize=True, unroll_full=True
                        ):
                            rA[i] = rA[i] * corr
                        cute.copy(st_t, rA, tTR_tAcc[None, None, j])
                    else:
                        for i in cutlass.range(
                            cute.size(rB), vectorize=True, unroll_full=True
                        ):
                            rB[i] = rB[i] * corr
                        cute.copy(st_t, rB, tTR_tAcc[None, None, j])
                cute.arch.fence_view_async_tmem_store()
            self._ike()
            cor.mma_o_pipeline.consumer_release(o_state)
            o_state.advance()
        return o_state
    # ------------------------------------------------------------- reduction

    @cute.kernel
    def reduce_kernel(
        self,
        mSendB: cute.Tensor,
        mSendF: cute.Tensor,
        mSendW: cute.Tensor,
        rows: cutlass.Int32,
        mAccO: cute.Tensor,
        mAccM: cute.Tensor,
        mAccL: cute.Tensor,
        mReqNsp: cute.Tensor,
        mReqSlot: cute.Tensor,
        softmax_scale_log2: cutlass.Float32,
        n_items: cutlass.Int32,
        mRedList: cute.Tensor,
    ):
        """Merge the split requests' group partials into the final BF16 output and LSE.

        Work item ``w = row * 4 + q`` is latent quarter ``q`` of the 128 flat query rows of one (request,
        query tile) row; a persistent grid of ``red_ctas`` CTAs strides over the items and skips those of
        requests that were not split (most of them), so no waves of empty CTAs go through the machine.
        Thread ``t`` of an item owns flat row ``t // 4`` and 32-column chunk ``t % 4`` of the quarter.  The
        partial slots are consumed in batches of RED_BATCH with every load of the batch issued before any is
        used; a slot index past the row's split count is clamped to a valid slot and given weight zero, so
        the loop has no data-dependent branches inside it.
        """
        bidx, _, _ = cute.arch.block_idx()
        gdx, _, _ = cute.arch.grid_dim()
        tidx, _, _ = cute.arch.thread_idx()
        if tidx == 0:
            self._ev(2, 0)
            if cutlass.const_expr(self.trace[0] != 0):
                trace_cute.value(self.trace[0], 32, 0, bidx, cute.arch.smid())
        if cutlass.const_expr(self.red_prefetch != 0 and not self.compact_reduce and self.red_rows == M_TILE):
            # This grid launches only after the attention passed its own PDL wait, so the schedule tables
            # (built two kernels earlier) are complete: warm the address translation / L2 for this item's
            # partial rows before the wait (an L2 prefetch, never an L1 load of data still being written).
            w0 = bidx
            if w0 < n_items:
                row0 = w0 // (LATENT // RED_QUARTER)
                b0 = row0 // NUM_Q_TILES
                ns0 = mReqNsp[b0]
                if ns0 > 1:
                    base0 = mReqSlot[b0] + row0 % NUM_Q_TILES
                    r_ = tidx // (RED_QUARTER // RED_CHUNK)
                    col_ = (w0 % (LATENT // RED_QUARTER)) * RED_QUARTER + (tidx % (RED_QUARTER // RED_CHUNK)) * RED_CHUNK
                    kk = cutlass.Int32(0)
                    while kk < ns0:
                        sl = base0 + kk * NUM_Q_TILES
                        pa = (mAccO[None, None, sl].iterator + (r_ * LATENT + col_)).toint()
                        cute.arch.inline_ptx("prefetch.global.L2 [{$r0}];", read_only_args=[pa])
                        kk = kk + 1
        n_rh = M_TILE // self.red_rows
        # compact mode: this CTA's first item and its request's split count / slot base, read before the PDL
        # wait (the tables were built three kernels earlier; this grid launches only after the attention
        # passed its own wait), so only the partial loads follow the attention's completion
        c_items = cutlass.Int32(0)
        c_b = cutlass.Int32(0)
        c_ns = cutlass.Int32(0)
        c_base = cutlass.Int32(0)
        if cutlass.const_expr(self.compact_reduce and self.red_meta_early):
            c_items = mRedList[0] * (NUM_Q_TILES * n_rh * (LATENT // RED_QUARTER))
            if bidx < c_items:
                row_ = bidx // ((LATENT // RED_QUARTER) * n_rh)
                c_b = mRedList[1 + row_ // NUM_Q_TILES]
                c_ns = mReqNsp[c_b]
                c_base = mReqSlot[c_b] + row_ % NUM_Q_TILES
        # red_exit_early: a CTA past the item count exits here, before the PDL wait, instead of holding its slot
        # until the attention completes (unsplit schedules: all but CTA 0).  CTA 0 always waits, so this grid's
        # completion still implies the attention's (and its dependents' griddepcontrol.wait keeps that meaning).
        exit_early = self.compact_reduce and self.red_meta_early and self.red_exit_early
        live = cutlass.Boolean(True)
        if cutlass.const_expr(exit_early):
            if bidx > 0:
                if bidx >= c_items:
                    live = cutlass.Boolean(False)
            if live:
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                    cute.arch.griddepcontrol_wait()
        else:
            if cutlass.const_expr(self.use_pdl):
                # Dependents may launch at once: each of them waits for this grid's completion before it reads
                # anything this grid writes (or before it completes).
                cute.arch.griddepcontrol_launch_dependents()
                cute.arch.griddepcontrol_wait()
        if tidx == 0:
            self._ev(2, 1)

        sBuf = None
        sML = None
        sW = None
        if cutlass.const_expr(self.red_async < 0 and self.red_ring > 0):
            smem = utils.SmemAllocator()
            RR = self.red_rows
            NG = self.num_groups
            sBuf = smem.allocate_tensor(
                element_type=self.o_dtype,
                layout=cute.make_layout((RED_QUARTER, RR, self.red_ring),
                                        stride=(1, RED_QUARTER, RED_QUARTER * RR)),
                byte_alignment=16,
            )
            sML = smem.allocate_tensor(
                element_type=cutlass.Float32,
                layout=cute.make_layout((RR, 2, NG), stride=(1, RR, 2 * RR)),
                byte_alignment=16,
            )
            # [slot][row] weights, then [row] the merged max and sum
            sW = smem.allocate_tensor(
                element_type=cutlass.Float32,
                layout=cute.make_layout((RR, NG + 2), stride=(1, RR)),
                byte_alignment=16,
            )
        elif cutlass.const_expr(self.red_async < 0):
            smem = utils.SmemAllocator()
            nbt = -self.red_async
            # [slot][row][128 latent] BF16 (rows of 256 bytes) and [slot][max | sum][row] FP32
            RR = self.red_rows
            sBuf = smem.allocate_tensor(
                element_type=self.o_dtype,
                layout=cute.make_layout((RED_QUARTER, RR, nbt), stride=(1, RED_QUARTER, RED_QUARTER * RR)),
                byte_alignment=16,
            )
            sML = smem.allocate_tensor(
                element_type=cutlass.Float32,
                layout=cute.make_layout((RR, 2, nbt), stride=(1, RR, 2 * RR)),
                byte_alignment=16,
            )
        if cutlass.const_expr(self.red_async > 0):
            smem = utils.SmemAllocator()
            # [slot][16-byte vector][thread] of BF16 x 8, and [slot][max | sum][thread]
            sBuf = smem.allocate_tensor(
                element_type=self.o_dtype,
                layout=cute.make_layout(
                    (8, self.red_threads, RED_CHUNK // 8, self.red_async),
                    stride=(1, 8, 8 * self.red_threads, RED_CHUNK * self.red_threads),
                ),
                byte_alignment=16,
            )
            sML = smem.allocate_tensor(
                element_type=cutlass.Float32,
                layout=cute.make_layout(
                    (self.red_threads, 2, self.red_async),
                    stride=(1, self.red_threads, 2 * self.red_threads),
                ),
                byte_alignment=16,
            )
        if cutlass.const_expr(self.compact_reduce):
            # items = (split request i, query tile, row part, quarter) of the compact list
            if cutlass.const_expr(self.red_meta_early):
                n_items = c_items
            else:
                n_split_reqs = mRedList[0]
                n_items = n_split_reqs * (NUM_Q_TILES * n_rh * (LATENT // RED_QUARTER))
        w_item = bidx
        if cutlass.const_expr(exit_early):
            if not live:
                w_item = n_items
        while w_item < n_items:
            q = w_item % (LATENT // RED_QUARTER)
            rh = (w_item // (LATENT // RED_QUARTER)) % n_rh
            row = w_item // ((LATENT // RED_QUARTER) * n_rh)
            b = row // NUM_Q_TILES
            qt = row % NUM_Q_TILES
            ns = cutlass.Int32(0)
            base = cutlass.Int32(0)
            if cutlass.const_expr(self.compact_reduce and self.red_meta_early):
                if w_item == bidx:
                    b = c_b
                    ns = c_ns
                    base = c_base
                else:
                    b = mRedList[1 + row // NUM_Q_TILES]
                    ns = mReqNsp[b]
                    base = mReqSlot[b] + qt
            else:
                if cutlass.const_expr(self.compact_reduce):
                    b = mRedList[1 + row // NUM_Q_TILES]
                ns = mReqNsp[b]
                base = mReqSlot[b] + qt
            if ns > 1:
                if cutlass.const_expr(self.red_async < 0 and self.red_ring > 0):
                    self._reduce_item_ring(sBuf, sML, sW, mSendF, mSendW, rows, mAccO, mAccM, mAccL,
                                           softmax_scale_log2, tidx, b, qt, q, ns, base, rh * self.red_rows)
                elif cutlass.const_expr(self.red_async < 0):
                    self._reduce_item_coal(sBuf, sML, mSendF, mSendW, rows, mAccO, mAccM, mAccL,
                                           softmax_scale_log2, tidx, b, qt, q, ns, base, rh * self.red_rows)
                elif cutlass.const_expr(self.red_async > 0):
                    self._reduce_item_async(sBuf, sML, mSendF, mSendW, rows, mAccO, mAccM, mAccL,
                                            softmax_scale_log2, tidx, b, qt, q, ns, base, rh * self.red_rows)
                else:
                    self._reduce_item(mSendF, mSendW, rows, mAccO, mAccM, mAccL, softmax_scale_log2, tidx, b, qt,
                                      q, ns, base, rh * self.red_rows)
            w_item = w_item + gdx
        if tidx == 0:
            self._ev(2, 3)

    @cute.jit
    def _reduce_item_ring(self, sBuf, sML, sW, mSendF, mSendW, rows, mAccO, mAccM, mAccL, softmax_scale_log2,
                          tidx, b, qt, q, ns, base, r0):
        """``_reduce_item_coal``'s item (same thread ownership, same coalesced loads and record stores) merged
        in two passes: (1) every slot's (max, sum) of the item's rows plus the first R slots' O go out as one
        batch of cp.async; threads t < rows then form row t's max M, the slot weights w_i = 2^((m_i - M) s)
        and L = sum w_i l_i into shared memory; (2) acc = sum w_i O_i with slot k + R's copy issued as soon as
        this thread has read its own chunks of slot k (cp.async groups: one per slot, waited oldest first)."""
        R = self.red_ring
        T = self.red_threads
        RR = self.red_rows
        RG = RR // 4
        NG = self.num_groups
        lane16 = tidx % 16
        rbase = tidx // 16                      # item rows rbase + RG j
        col = q * RED_QUARTER + lane16 * 8      # first latent of the chunk
        g2s16 = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), self.o_dtype, num_bits_per_copy=128
        )
        g2s4 = cute.make_copy_atom(cpasync.CopyG2SOp(), cutlass.Float32, num_bits_per_copy=32)
        if tidx == 0:
            self._evd(12, 0)
        # (max, sum) of every slot: element e of [slot][max | sum][row]
        for u in cutlass.range_constexpr((2 * RR * NG + T - 1) // T):
            e = tidx + u * T
            if e < 2 * RR * NG:
                i = e // (2 * RR)
                wsel = (e // RR) % 2
                r = e % RR
                if i < ns:
                    sl = base + i * NUM_Q_TILES
                    src = mAccM.iterator + (sl * M_TILE + r0 + r)
                    if wsel == 1:
                        src = mAccL.iterator + (sl * M_TILE + r0 + r)
                    cute.copy(g2s4, cute.make_tensor(src, cute.make_layout(1)),
                              cute.make_tensor(sML.iterator + (r + RR * (wsel + 2 * i)), cute.make_layout(1)))
        cute.arch.cp_async_commit_group()
        # the first R slots' O (one group each, committed even when empty: a static group count)
        for i in cutlass.range_constexpr(R):
            if i < ns:
                sl = base + i * NUM_Q_TILES
                for j in cutlass.range_constexpr(4):
                    r = rbase + RG * j
                    cute.copy(
                        g2s16,
                        cute.make_tensor((mAccO[None, None, sl].iterator + ((r0 + r) * LATENT + col)).align(16),
                                         cute.make_layout(8)),
                        cute.make_tensor((sBuf.iterator + ((i * RR + r) * RED_QUARTER + lane16 * 8)).align(16),
                                         cute.make_layout(8)),
                    )
            cute.arch.cp_async_commit_group()
        # the (max, sum) group is the oldest: at most R groups pending
        cute.arch.cp_async_wait_group(R)
        cute.arch.barrier()
        if tidx < RR:
            m = cutlass.Float32(-cutlass.Float32.inf)
            for i in cutlass.range_constexpr(NG):
                if i < ns:
                    m = cute.arch.fmax(m, sML[tidx, 0, i])
            lsum = cutlass.Float32(0.0)
            for i in cutlass.range_constexpr(NG):
                if i < ns:
                    w = cute.math.exp2((sML[tidx, 0, i] - m) * softmax_scale_log2, approx=True, ftz=True)
                    sW[tidx, i] = w
                    lsum = lsum + w * sML[tidx, 1, i]
            sW[tidx, NG] = m
            sW[tidx, NG + 1] = lsum
        cute.arch.barrier()
        if tidx == 0:
            self._evd(12, 1)
        acc = cute.make_rmem_tensor(cute.make_layout((8, 4), stride=(1, 8)), cutlass.Float32)
        for e in cutlass.range_constexpr(32):
            acc[e] = cutlass.Float32(0.0)
        k = cutlass.Int32(0)
        while k < ns:
            # slot k's group is the oldest of the R pending ones
            cute.arch.cp_async_wait_group(R - 1)
            st = k % R
            for j in cutlass.range_constexpr(4):
                r = rbase + RG * j
                w = sW[r, k]
                v = cute.make_tensor((sBuf.iterator + ((st * RR + r) * RED_QUARTER + lane16 * 8)).align(16),
                                     cute.make_layout(8)).load().to(cutlass.Float32)
                for e in cutlass.range_constexpr(0, 8, 2):
                    a2 = cute.arch.fma_packed_f32x2((v[e], v[e + 1]), (w, w), (acc[e, j], acc[e + 1, j]))
                    acc[e, j] = a2[0]
                    acc[e + 1, j] = a2[1]
            # slot k + R into the stage just read (this thread's own chunks only)
            if k + R < ns:
                sl = base + (k + R) * NUM_Q_TILES
                for j in cutlass.range_constexpr(4):
                    r = rbase + RG * j
                    cute.copy(
                        g2s16,
                        cute.make_tensor((mAccO[None, None, sl].iterator + ((r0 + r) * LATENT + col)).align(16),
                                         cute.make_layout(8)),
                        cute.make_tensor((sBuf.iterator + ((st * RR + r) * RED_QUARTER + lane16 * 8)).align(16),
                                         cute.make_layout(8)),
                    )
            cute.arch.cp_async_commit_group()
            k = k + 1
        if tidx == 0:
            self._ev(2, 2)

        for j in cutlass.range_constexpr(4):
            r = r0 + rbase + RG * j
            row_max = sW[rbase + RG * j, NG]
            row_sum = sW[rbase + RG * j, NG + 1]
            inv = cutlass.Float32(1.0) / row_sum
            o = cute.make_rmem_tensor(cute.make_layout(8), self.o_dtype)
            for e in cutlass.range_constexpr(8):
                o[e] = (acc[e, j] * inv).to(self.o_dtype)
            ow = cute.recast_tensor(o, cutlass.Int32)
            x = [ow[e] for e in range(4)]
            rec = self._send_rec(rows, b, qt * M_TILE + r)
            c4 = (4 - ((rec * (SEND_REC // 2) + self._opaque0()) & 3)) & 3
            wrun = rec * (SEND_REC // 2) + q * (RED_QUARTER // 2)     # word of the run's first word
            nx = [cute.arch.shuffle_sync_down(x[e], 1, mask_and_clamp=0x101F) for e in range(3)]
            g = self._win4([x[0], x[1], x[2], x[3], nx[0], nx[1], nx[2]], c4)
            if c4 == 0:
                self._st16(x, mSendW.iterator + (wrun + 4 * lane16))
            else:
                if lane16 < 15:
                    self._st16(g, mSendW.iterator + (wrun + c4 + 4 * lane16))
                else:
                    for e in cutlass.range_constexpr(1, 4):
                        if e >= c4:
                            mSendW[wrun + 60 + e] = x[e]
                if lane16 == 0:
                    for e in cutlass.range_constexpr(3):
                        if e < c4:
                            mSendW[wrun + e] = x[e]
            if q == 0 and lane16 == 0:
                mSendF[rec * (SEND_REC // 2) + LATENT // 2] = (
                    cute.math.log2(row_sum, fastmath=True) + softmax_scale_log2 * row_max
                ) * cutlass.Float32(1.0 / LOG2_E)
        # the next item of this CTA (persistent grids) overwrites sML / sW
        cute.arch.barrier()

    @cute.jit
    def _reduce_item_coal(self, sBuf, sML, mSendF, mSendW, rows, mAccO, mAccM, mAccL, softmax_scale_log2, tidx,
                          b, qt, q, ns, base, r0):
        """One (request, query tile, latent quarter, red_rows rows from r0) merge with coalesced traffic
        (4 * red_rows threads).  Thread t owns the 8-latent chunk t % 16 of item rows t // 16 + G j (j < 4,
        G = red_rows / 4): a warp's 16-byte cp.async / stores cover two rows x 256 contiguous bytes.  Slots past the split count are skipped
        (ns is CTA-uniform).  The output run of a row (64 words of its 257-word record) is written as
        16-byte groups aligned to the record: lane l of the row's 16 takes 3 words from lane l + 1
        (shuffle) and stores the aligned group at run word c4 + 4 l, c4 = -R mod 4; the run's first c4 and
        last 4 - c4 words go out as single words."""
        nbt = -self.red_async
        T = self.red_threads
        RR = self.red_rows
        RG = RR // 4                            # row stride between a thread's 4 rows
        lane16 = tidx % 16
        rbase = tidx // 16                      # item rows rbase + RG j
        col = q * RED_QUARTER + lane16 * 8      # first latent of the chunk
        g2s16 = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), self.o_dtype, num_bits_per_copy=128
        )
        g2s4 = cute.make_copy_atom(cpasync.CopyG2SOp(), cutlass.Float32, num_bits_per_copy=32)
        neg_inf = cutlass.Float32(-cutlass.Float32.inf)
        row_max = [neg_inf] * 4
        row_sum = [cutlass.Float32(0.0)] * 4
        acc = cute.make_rmem_tensor(cute.make_layout((8, 4), stride=(1, 8)), cutlass.Float32)
        for e in cutlass.range_constexpr(32):
            acc[e] = cutlass.Float32(0.0)
        if tidx == 0:
            self._evd(12, 0)
        k = cutlass.Int32(0)
        while k < ns:
            for i in cutlass.range_constexpr(nbt):
                if k + i < ns:
                    sl = base + (k + i) * NUM_Q_TILES
                    for j in cutlass.range_constexpr(4):
                        r = rbase + RG * j
                        cute.copy(
                            g2s16,
                            cute.make_tensor((mAccO[None, None, sl].iterator + ((r0 + r) * LATENT + col)).align(16),
                                             cute.make_layout(8)),
                            cute.make_tensor((sBuf.iterator + ((i * RR + r) * RED_QUARTER + lane16 * 8)).align(16),
                                             cute.make_layout(8)),
                        )
            # max / sum: element e of [slot][max | sum][row], each copied once
            for u in cutlass.range_constexpr((2 * RR * nbt + T - 1) // T):
                e = tidx + u * T
                if e < 2 * RR * nbt:
                    i = e // (2 * RR)
                    wsel = (e // RR) % 2
                    r = e % RR
                    if k + i < ns:
                        sl = base + (k + i) * NUM_Q_TILES
                        src = mAccM.iterator + (sl * M_TILE + r0 + r)
                        if wsel == 1:
                            src = mAccL.iterator + (sl * M_TILE + r0 + r)
                        cute.copy(g2s4, cute.make_tensor(src, cute.make_layout(1)),
                                  cute.make_tensor(sML.iterator + e, cute.make_layout(1)))
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            if tidx == 0:
                if k == 0:
                    self._evd(12, 1)
            for i in cutlass.range_constexpr(nbt):
                if k + i < ns:
                    for j in cutlass.range_constexpr(4):
                        r = rbase + RG * j
                        m_i = sML[r, 0, i]
                        m_new = cute.arch.fmax(row_max[j], m_i)
                        rs = cute.math.exp2((row_max[j] - m_new) * softmax_scale_log2, approx=True, ftz=True)
                        w = cute.math.exp2((m_i - m_new) * softmax_scale_log2, approx=True, ftz=True)
                        row_sum[j] = row_sum[j] * rs + w * sML[r, 1, i]
                        row_max[j] = m_new
                        v = cute.make_tensor((sBuf.iterator + ((i * RR + r) * RED_QUARTER + lane16 * 8)).align(16),
                                             cute.make_layout(8)).load().to(cutlass.Float32)
                        for e in cutlass.range_constexpr(8):
                            acc[e, j] = acc[e, j] * rs + w * v[e]
            # the next batch overwrites the staging
            cute.arch.barrier()
            k = k + nbt
        if tidx == 0:
            self._ev(2, 2)

        for j in cutlass.range_constexpr(4):
            r = r0 + rbase + RG * j
            inv = cutlass.Float32(1.0) / row_sum[j]
            o = cute.make_rmem_tensor(cute.make_layout(8), self.o_dtype)
            for e in cutlass.range_constexpr(8):
                o[e] = (acc[e, j] * inv).to(self.o_dtype)
            ow = cute.recast_tensor(o, cutlass.Int32)
            x = [ow[e] for e in range(4)]
            rec = self._send_rec(rows, b, qt * M_TILE + r)
            c4 = (4 - ((rec * (SEND_REC // 2) + self._opaque0()) & 3)) & 3
            wrun = rec * (SEND_REC // 2) + q * (RED_QUARTER // 2)     # word of the run's first word
            # 16-lane segments (CUDA's width-16 shfl.down: c = ((32 - 16) << 8) | 0x1f): lane 15 of a row
            # reads itself, never the next row's lane 0
            nx = [cute.arch.shuffle_sync_down(x[e], 1, mask_and_clamp=0x101F) for e in range(3)]
            g = self._win4([x[0], x[1], x[2], x[3], nx[0], nx[1], nx[2]], c4)
            if c4 == 0:
                self._st16(x, mSendW.iterator + (wrun + 4 * lane16))
            else:
                if lane16 < 15:
                    self._st16(g, mSendW.iterator + (wrun + c4 + 4 * lane16))
                else:
                    # the run's last 4 - c4 words: lane 15's x[c4 .. 3]
                    for e in cutlass.range_constexpr(1, 4):
                        if e >= c4:
                            mSendW[wrun + 60 + e] = x[e]
                if lane16 == 0:
                    for e in cutlass.range_constexpr(3):
                        if e < c4:
                            mSendW[wrun + e] = x[e]
            if q == 0 and lane16 == 0:
                mSendF[rec * (SEND_REC // 2) + LATENT // 2] = (
                    cute.math.log2(row_sum[j], fastmath=True) + softmax_scale_log2 * row_max[j]
                ) * cutlass.Float32(1.0 / LOG2_E)

    @cute.jit
    def _reduce_item_async(self, sBuf, sML, mSendF, mSendW, rows, mAccO, mAccM, mAccL, softmax_scale_log2, tidx,
                           b, qt, q, ns, base, r0):
        """``_reduce_item`` with the loads of a batch of ``red_async`` slots issued as cp.async into this
        thread's own shared-memory slots (one wait per batch, no CTA barrier: a thread reads back only what
        it copied)."""
        r = r0 + tidx // (RED_QUARTER // RED_CHUNK)
        col0 = q * RED_QUARTER + (tidx % (RED_QUARTER // RED_CHUNK)) * RED_CHUNK
        flat = qt * M_TILE + r
        g2s16 = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), self.o_dtype, num_bits_per_copy=128
        )
        g2s4 = cute.make_copy_atom(cpasync.CopyG2SOp(), cutlass.Float32, num_bits_per_copy=32)
        neg_inf = cutlass.Float32(-cutlass.Float32.inf)
        row_max = neg_inf
        row_sum = cutlass.Float32(0.0)
        acc = cute.make_rmem_tensor(cute.make_layout(RED_CHUNK), cutlass.Float32)
        for i in cutlass.range_constexpr(RED_CHUNK):
            acc[i] = cutlass.Float32(0.0)
        if tidx == 0:
            self._evd(12, 0)
        nb = self.red_async
        k = cutlass.Int32(0)
        while k < ns:
            for i in cutlass.range_constexpr(nb):
                # slots past the split count are skipped (ns is uniform over the CTA: no divergence)
                if k + i < ns:
                    sl = base + (k + i) * NUM_Q_TILES
                    gp = mAccO[None, None, sl].iterator + (r * LATENT + col0)
                    for j in cutlass.range_constexpr(RED_CHUNK // 8):
                        cute.copy(
                            g2s16,
                            cute.make_tensor((gp + 8 * j).align(16), cute.make_layout(8)),
                            sBuf[None, tidx, j, i],
                        )
                    # mAccM / mAccL: (row, slot) views of [slot, 128] row-major buffers
                    T = self.red_threads
                    cute.copy(g2s4, cute.make_tensor(mAccM.iterator + (sl * M_TILE + r), cute.make_layout(1)),
                              cute.make_tensor(sML.iterator + (2 * i * T + tidx), cute.make_layout(1)))
                    cute.copy(g2s4, cute.make_tensor(mAccL.iterator + (sl * M_TILE + r), cute.make_layout(1)),
                              cute.make_tensor(sML.iterator + ((2 * i + 1) * T + tidx), cute.make_layout(1)))
            cute.arch.cp_async_commit_group()
            if tidx == 0:
                if k == 0:
                    self._evd(12, 2)
            cute.arch.cp_async_wait_group(0)
            if tidx == 0:
                if k == 0:
                    self._evd(12, 3)
            for i in cutlass.range_constexpr(nb):
                if k + i < ns:
                    m_i = sML[tidx, 0, i]
                    m_new = cute.arch.fmax(row_max, m_i)
                    rs = cute.math.exp2(
                        (row_max - m_new) * softmax_scale_log2, approx=True, ftz=True
                    )
                    w = cute.math.exp2(
                        (m_i - m_new) * softmax_scale_log2, approx=True, ftz=True
                    )
                    row_sum = row_sum * rs + w * sML[tidx, 1, i]
                    row_max = m_new
                    for j in cutlass.range_constexpr(RED_CHUNK // 8):
                        v = sBuf[None, tidx, j, i].load().to(cutlass.Float32)
                        for e in cutlass.range_constexpr(8):
                            acc[8 * j + e] = acc[8 * j + e] * rs + w * v[e]
            if tidx == 0:
                if k == 0:
                    self._evd(12, 1)
            k = k + nb
        inv = cutlass.Float32(1.0) / row_sum
        if tidx == 0:
            self._ev(2, 2)

        out = cute.make_rmem_tensor(cute.make_layout(RED_CHUNK), self.o_dtype)
        for c in cutlass.range_constexpr(RED_CHUNK):
            out[c] = (acc[c] * inv).to(self.o_dtype)
        rec = self._send_rec(rows, b, flat)
        rW = cute.recast_tensor(out, cutlass.Int32)
        self._emit_chunk(
            mSendW, [rW[kk] for kk in range(16)], [cutlass.Int32(0)] * 4,
            rec * (SEND_REC // 2) + col0 // 2, (4 - ((rec * (SEND_REC // 2) + self._opaque0()) & 3)) & 3, True, True,
        )
        if q == 0 and tidx % (RED_QUARTER // RED_CHUNK) == 0:
            mSendF[rec * (SEND_REC // 2) + LATENT // 2] = (
                cute.math.log2(row_sum, fastmath=True) + softmax_scale_log2 * row_max
            ) * cutlass.Float32(1.0 / LOG2_E)

    @cute.jit
    def _reduce_item(self, mSendF, mSendW, rows, mAccO, mAccM, mAccL, softmax_scale_log2, tidx, b, qt, q, ns,
                     base, r0):
        r = r0 + tidx // (RED_QUARTER // RED_CHUNK)
        col0 = q * RED_QUARTER + (tidx % (RED_QUARTER // RED_CHUNK)) * RED_CHUNK
        flat = qt * M_TILE + r

        # One online pass over the slots: every load of a batch (max, sum
        # and the 64-byte chunk of RED_BATCH partials) is issued before any
        # is used, the running max rescales the accumulator, and a slot
        # index past the split count is clamped to a valid slot and given
        # max = -inf, i.e. weight zero, so the loop has no branches.
        vec_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.o_dtype, num_bits_per_copy=128
        )
        chunk_layout = cute.make_layout((8, RED_CHUNK // 8), stride=(1, 8))
        neg_inf = cutlass.Float32(-cutlass.Float32.inf)
        row_max = neg_inf
        row_sum = cutlass.Float32(0.0)
        acc = cute.make_rmem_tensor(cute.make_layout(RED_CHUNK), cutlass.Float32)
        for i in cutlass.range_constexpr(RED_CHUNK):
            acc[i] = cutlass.Float32(0.0)
        if tidx == 0:
            self._evd(12, 0)
        k = cutlass.Int32(0)
        while k < ns:
            bufs = cute.make_rmem_tensor(
                cute.make_layout((RED_CHUNK, RED_BATCH)), self.o_dtype
            )
            mv = cute.make_rmem_tensor(cute.make_layout(RED_BATCH), cutlass.Float32)
            lv = cute.make_rmem_tensor(cute.make_layout(RED_BATCH), cutlass.Float32)
            for i in cutlass.range_constexpr(RED_BATCH):
                sl = base + cutlass.min(k + i, ns - 1) * NUM_Q_TILES
                src = cute.make_tensor(
                    (mAccO[None, None, sl].iterator + (r * LATENT + col0)).align(16),
                    chunk_layout,
                )
                dstv = cute.make_tensor(bufs[None, i].iterator, chunk_layout)
                cute.copy(vec_atom, src, dstv)
                mv[i] = mAccM[r, sl]
                lv[i] = mAccL[r, sl]
            for i in cutlass.range_constexpr(RED_BATCH):
                m_i = mv[i]
                if k + i >= ns:
                    m_i = neg_inf
                m_new = cute.arch.fmax(row_max, m_i)
                rs = cute.math.exp2(
                    (row_max - m_new) * softmax_scale_log2, approx=True, ftz=True
                )
                w = cute.math.exp2(
                    (m_i - m_new) * softmax_scale_log2, approx=True, ftz=True
                )
                row_sum = row_sum * rs + w * lv[i]
                row_max = m_new
                for c in cutlass.range_constexpr(RED_CHUNK):
                    acc[c] = acc[c] * rs + w * bufs[c, i].to(cutlass.Float32)
            if tidx == 0:
                if k == 0:
                    self._evd(12, 1)
            k = k + RED_BATCH
        inv = cutlass.Float32(1.0) / row_sum
        if tidx == 0:
            self._ev(2, 2)

        out = cute.make_rmem_tensor(cute.make_layout(RED_CHUNK), self.o_dtype)
        for c in cutlass.range_constexpr(RED_CHUNK):
            out[c] = (acc[c] * inv).to(self.o_dtype)
        rec = self._send_rec(rows, b, flat)
        rW = cute.recast_tensor(out, cutlass.Int32)
        self._emit_chunk(
            mSendW, [rW[kk] for kk in range(16)], [cutlass.Int32(0)] * 4,
            rec * (SEND_REC // 2) + col0 // 2, (4 - ((rec * (SEND_REC // 2) + self._opaque0()) & 3)) & 3, True, True,
        )
        if q == 0 and tidx % (RED_QUARTER // RED_CHUNK) == 0:
            mSendF[rec * (SEND_REC // 2) + LATENT // 2] = (
                cute.math.log2(row_sum, fastmath=True) + softmax_scale_log2 * row_max
            ) * cutlass.Float32(1.0 / LOG2_E)

    # ------------------------------------------------------------- pipelines

    def _make_tma_pipeline(
        self, mbar, cta_layout_vmnk, stages, tx_count, mcast_mode_mn, consumers
    ):
        return pipeline.PipelineTmaUmma.create(
            barrier_storage=mbar,
            num_stages=stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, consumers
            ),
            tx_count=tx_count,
            cta_layout_vmnk=cta_layout_vmnk,
            mcast_mode_mn=mcast_mode_mn,
            defer_sync=True,
        )

    def _make_umma_async_pipeline(self, mbar, cta_layout_vmnk, stages):
        n = self.threads_per_warp * self.num_compute_warps * self.pair_ctas
        return pipeline.PipelineUmmaAsync.create(
            barrier_storage=mbar,
            num_stages=stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, n),
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )

    def _make_async_umma_pipeline(self, mbar, cta_layout_vmnk, stages):
        n = self.threads_per_warp * self.num_compute_warps * self.pair_ctas
        return pipeline.PipelineAsyncUmma.create(
            barrier_storage=mbar,
            num_stages=stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, n),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )

    def _make_async_pipeline(self, mbar, stages):
        n = self.threads_per_warp * self.num_compute_warps
        return pipeline.PipelineAsync.create(
            barrier_storage=mbar,
            num_stages=stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, n),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, n),
            defer_sync=True,
        )
