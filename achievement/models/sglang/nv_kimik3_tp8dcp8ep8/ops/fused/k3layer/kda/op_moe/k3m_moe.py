"""Routed MXFP4 experts of the K3 latent MoE block (EP8 rank-local), v2, CuTe DSL.

Inputs come bucketed from the route kernel (k3m_route.py, bucket mode): expert e's rows are bucket slots
0 .. cnt[e] - 1 of bx[e * CAP + slot] (MXFP8) with their scales already in the MMA's smem layout (one 512-byte block
per 64-slot chunk and K-block), so every operand of every tile is a plain TMA / bulk copy:

  A   weights (MXFP4, TMA unpacked to 8-bit containers)   128 rows x 128 K per stage    + 512 B scale block
  B   token rows (MXFP8) of a 64-row chunk                 16 / 32 / 64 rows x 128 K    + 512 B scale block

One persistent CTA per SM, warp-specialized (192 threads):
  warp 5     scheduler + TMA producer: first tile = blockIdx, then tiles from a global atomic counter (fetched one
             tile ahead), published to the other warps through a 4-deep smem tile ring; an 8-stage operand ring
  warp 4     MMA: tcgen05.mma kind::mxf8f6f4 block-scaled, M = 128 weight rows, N = 16 / 32 / 64 tokens (per tile),
             two TMEM accumulators
  warps 0-3  epilogue: GEMM1 -> SiTU -> MXFP8 requant -> act2 (GEMM2's B, same chunking, scales in MMA layout);
             GEMM2 -> BF16 y rows (compact pair index; TRT-LLM's GEMM2 also rounds to BF16)
  then a grid barrier and the routing-weighted finalize, a warp per (token, 256-column slab), topk order
  (deterministic), exact zeros for tokens without a local expert.

Tiles: all GEMM1 tiles (expert-major, row tile, chunk), then all GEMM2 tiles; a GEMM2 tile waits (TMA warp) for its
expert's GEMM1 tiles (per-expert done counter). All counters self-reset (the last CTA at the grid barrier resets
the per-call ones): no rearm needed. The kernel assumes it owns every SM
(persistent grid, flag spins): nothing else may run concurrently with it.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import Boolean, Float32, Int32, Int64

from .k3m_ptx import (ptx_globaltimer, ptx_st_global_u64, ptx_smid, ptx_mxf8_mma, ptx_atom_add_acq_rel_u64, ptx_ld_acquire_u64, ptx_prefetch_l2, ptx_atom_add_acq_rel, ptx_atom_add_u32, ptx_bf16_bits_to_f32, ptx_bits_from_f32, ptx_bulk_g2s,
                     ptx_e4m3_from_f32, ptx_f32_from_bits, ptx_fence_acq_rel_gpu, ptx_fence_proxy_async_global,
                     ptx_fence_proxy_async_shared, ptx_griddep_launch, ptx_griddep_wait, ptx_ld_acquire_u32, ptx_ld_global_cg_f32,
                     ptx_ld_global_cg_v4_b32, ptx_ld_shared_f32, ptx_nanosleep, ptx_pack_bf16x2, ptx_red_release_add,
                     ptx_st_global_b32, ptx_st_global_f32, ptx_st_global_v2_b32, ptx_st_global_v4_u32, ptx_st_release_u32,
                     ptx_st_shared_f32, ptx_bf16x2_hi, ptx_bf16x2_lo, ptx_fns, ptx_ld_shared_v4_b32, ptx_st_shared_u8,
                     ptx_st_global_u8, ptx_tanh, ptx_tcgen05_fence_after, ptx_tcgen05_fence_before, ptx_tanh_p,
                     ptx_bits_p, ptx_f32_p, ptx_e4m3_p, ptx_pack_bf16x2_p, ptx_ld_shared_v2_f32,
                     ptx_red_add_v4_bf16x2, ptx_bf16_round_p, ptx_ld_global_nc_b32)

HIDDEN = 3584                 # latent width (GEMM1 K, GEMM2 M)
INTER = 3072                  # expert intermediate (GEMM2 K)
NUM_LOCAL = 112
TOPK = 16
G1_OUT = 2 * INTER            # 6144 stored gate/up rows
KB = 128                      # K elements per stage
NKB1 = HIDDEN // KB           # 28
NKB2 = INTER // KB            # 24
RT1 = G1_OUT // 128           # 48 GEMM1 row tiles per expert
RT2 = HIDDEN // 128           # 28 GEMM2 row tiles per expert
import os as _os

CAP = 384                     # bucket slots per expert (the most rows a call has)
CH = int(_os.environ.get("K3_CH", 64))   # token chunk (the widest MMA N): 64, or 32 (smaller B stages, more stages)
NCH = CAP // CH               # 6
N_LIST = (16, 32, 64) if CH == 64 else (16, 32, 32)   # MMA N variants, chosen per tile from its row count
STAGES = int(_os.environ.get("K3_STAGES", 8))
TRING = 4                     # tile ring depth
SF1_PER_EXPERT = G1_OUT * (HIDDEN // 32)   # 688128 scale bytes
SF2_PER_EXPERT = HIDDEN * (INTER // 32)    # 344064
NUM_THREADS = 192             # warps 0-3 epilogue, 4 MMA, 5 TMA/scheduler (+ warp 6 = scheduler: SCHED_WARP)
BAR_EPI = 1
# ctl (int32): [0, 112) per-expert GEMM1 tiles done, [112] tile counter, [113] grid barrier (generation << 16 | count),
# [114] "the 2-CTA kernel takes this call" flag (auto mode, see DEFER_*). This kernel's tile counter is ctl[115] (the
# 2-CTA kernel's is ctl[112]): a deferred call still runs its shared-expert phase here and leaves its counter for the
# 2-CTA kernel to reset (sharing one counter deadlocks: the 2-CTA kernel would start mid-sequence and skip tiles).
CTL_TILE, CTL_DONE, CTL_V4 = 115, 113, 114
# auto mode (kernel.py K3_EXPERTS=auto): this kernel leaves the call to the 2-CTA kernel (k3m_moe2, launched next) when
# the experts are heavy: at least DEFER_MIN_ACT active experts with DEFER_MIN_ROWS rows on average (the wide MMAs and
# halved token traffic of the 2-CTA tiles win there; on light experts its coupled pair loads lose)
DEFER_MIN_ROWS = int(_os.environ.get("K3_DEFER_ROWS", 72))
DEFER_MIN_ACT = int(_os.environ.get("K3_DEFER_ACT", 4))
# auto mode, call not deferred: split the experts between the kernels when the hot ones carry enough work -- the
# experts with more than SPLIT_ROWS rows go to the 2-CTA kernel (192-row chunks, one weight pass per 192 rows) if
# together they hold at least SPLIT_MIN rows, the rest stay here (both kernels add into latent: ATOMIC_FIN).
# ctl[CTL_V4]: 0 = this kernel takes every expert, 1 = the 2-CTA kernel takes every expert, 2 = split
SPLIT_ROWS = int(_os.environ.get("K3_SPLIT_ROWS", 64))
SPLIT_MIN = int(_os.environ.get("K3_SPLIT_MIN", 1536))
FGROUP = 8                     # finalize: y rows (7 KB) per ring slot
FSLOTS = 3                     # finalize ring: 3 slots of 8 rows (56 KB each), aliased on sA / sB
FSLOT_BYTES = FGROUP * HIDDEN * 2
MAX_CHUNKS = (CAP * TOPK) // CH + NUM_LOCAL   # 208: act2 rows are chunk-aligned (cbase(e) * 64 + slot)
MAX_PAIRS = CAP * TOPK                         # 6144: y rows (BF16) are compact (base(e) + slot)
IKET = bool(int(_os.environ.get("K3_IKET", 0)))  # in-kernel event tracing (dev profiling only)
# L2 prefetch of the next tile's weights (contiguous 128-row slab + its scales) when a tile starts (A/B knob)
PREFETCH_NEXT = bool(int(_os.environ.get("K3_PREFETCH_NEXT", 0)))
WBLOCKS = bool(int(_os.environ.get("K3_WBLOCKS", 1)))
BLOCK_BYTES = 128 * KB // 2
# Paced per-row L2 prefetch of the current tile's weights: every PF_GRAN k-blocks the TMA warp prefetches k-blocks
# [kb + PF_DIST, kb + PF_DIST + PF_GRAN) of the tile's 128 weight rows (4 rows per lane) and their scale blocks, so
# more HBM bytes are in flight than the smem ring holds (A/B knob; 0 = off)
PF_DIST = int(_os.environ.get("K3_PF_DIST", 0))
PF_GRAN = int(_os.environ.get("K3_PF_GRAN", 4))
# GEMM2 tiles of active expert a are inserted after the GEMM1 tiles of active expert a + LAG (>= 112: all GEMM2 tiles
# after all GEMM1 tiles, so a GEMM2 tile practically never waits for its expert's GEMM1)
LAG = int(_os.environ.get("K3_LAG", 1000))
# consumer-side proxy fence per stage: unnecessary here (every operand is written by TMA / bulk copies, i.e. already
# in the async proxy); kept as an A/B knob
MMA_FENCE = bool(int(_os.environ.get("K3_MMA_FENCE", 0)))
# GEMM1 epilogue version: 1 = original (3 tanh per x0 lane, shuffle amax, byte stores), 2 = lane-split SiTU (2 tanh
# per lane), redux amax, smem-transposed 16-byte act2 stores, one scale store per lane
EPI1 = int(_os.environ.get("K3_EPI1", 2))
# fetch the next tile id this many k-blocks before the end of the current tile's issue (0 = at the tile's start)
FETCH_AHEAD = int(_os.environ.get("K3_FETCH_AHEAD", 6))
# grid barrier on a monotonic 64-bit counter at ctl[116:118] (shared by both expert kernels: exactly one of them runs
# the barrier per call); 0: the generation-word barrier on ctl[113]
BAR64 = bool(int(_os.environ.get("K3_BAR64", 1)))
CTL_BAR64 = 116
# auto mode: no grid barrier in this kernel. Every GEMM2 tile publishes ctl[CTL2 + e] (y rows of expert e stored),
# and each token's finalize waits only for its own experts' GEMM2 tiles; the 2-CTA kernel (always launched next in
# auto mode, after this grid has completed) resets the per-call counters when it does not take the call.
NOBAR = bool(int(_os.environ.get("K3_NOBAR", 1)))
CTL2 = 128
# epilogue token chunk: 16 (light tiles hold <= 16 tokens: half the work of 32-token chunks) or 32
EPI_CW = int(_os.environ.get("K3_EPI_CW", 16))
# The shared expert's down GEMM (act [N, 768] @ w_shared_down^T -> shared [N, 7168], BF16 kind::f16 MMAs on the same
# smem ring: a 128 x 64 BF16 A stage and n x 64 B rows occupy the FP4-unpacked / FP8 stage bytes) runs in this
# kernel as a phase after the expert tiles: 56 row tiles x ceil(N / 64) token chunks of 12 k-blocks, tile ids
# continuing the expert tiles' counter, so CTAs that run out of expert tiles fill the tail with them. Separate loops
# after the expert loops: the expert loops' code is unchanged. A deferred call (auto mode) runs only these here.
SHARED_PHASE = bool(int(_os.environ.get("K3_SHARED_PHASE", 1)))
SH_M, SH_K = 7168, 768
SH_RT = SH_M // 128           # 56
SH_KB = 64
SH_NKB = SH_K // SH_KB        # 12
N_MAX_TOK = 384
# GEMM2 tiles: issue this many stages of weights before waiting for the expert's GEMM1 (act2) to be complete
PRE_A = int(_os.environ.get("K3_PRE_A", 0))
PROBE = bool(int(_os.environ.get("K3_PROBE", 0)))
# measurement knob: the producer sleeps this many ns at every tile start (does a longer inter-tile gap cost?)
GAP_NS = int(_os.environ.get("K3_GAP_NS", 0))
SCHED_WARP = bool(int(_os.environ.get("K3_SCHED_WARP", 1)))
# decode_tile (LAG >= 112): the active-expert search as 4 independent lane-parallel loads + ballots (count of tile-range
# starts <= the tile) instead of lane 0's 7-step dependent binary search (~0.4 us per tile on the producer's path)
FAST_DECODE = bool(int(_os.environ.get("K3_FAST_DECODE", 0)))
SCHED_FA = int(_os.environ.get("K3_SCHED_FA", 8))
# Atomic finalize: the GEMM2 epilogue adds bf16(w * bf16(y)) of each (token, expert) pair straight into the token's
# latent row (zeroed by the route kernel) with 16-byte vector BF16 reductions in L2 (bucket slot -> (weight, token)
# from the route kernel's btok words) -- no y rows, no grid barrier, no finalize phase. The per-call counters are
# zeroed by the next call's front GEMM (k3m_gemm.Gemm2Sm zero_ptr): no kernel resets them at its end.
# (Rounding: each term once to BF16, then the BF16 sums -- vs one FP32 sum: ~1 BF16 ulp per local expert.)
ATOMIC_FIN = bool(int(_os.environ.get("K3_ATOMIC_FIN", 1)))
if IKET:
    import cutlass.cute.experimental.iket as iket


# K3_IKET=1: coarse ranges only (phases per CTA); 2: also the per-tile / per-stage ranges
IKET_FINE = int(_os.environ.get("K3_IKET", 0)) >= 2
_FINE = ("tma_twait", "tma_tile", "tma_ewait", "tma_dwait", "mma_twait", "mma_tile", "mma_fwait", "mma_await",
         "epi_tile", "epi_await")
_ik_stack = []


def _ik_push(name, payload=None):
    on = IKET and (IKET_FINE or name not in _FINE)
    _ik_stack.append(on)
    if on:
        iket.range_push(name, payload)


def _ik_pop():
    if _ik_stack.pop():
        iket.range_pop()


class K3MoeV2:
    def __init__(self, defer: bool = False, shared_phase: bool = SHARED_PHASE, n_experts_w: int = NUM_LOCAL):
        self.defer = defer
        # shared_phase: the shared expert's down GEMM runs as tiles after the expert tiles (else the caller runs it)
        self.shared_phase = shared_phase
        self.n_ew = n_experts_w
        self.a_dtype = cutlass.Float4E2M1FN
        self.a_smem_dtype = cutlass.Uint8
        self.b_dtype = cutlass.Float8E4M3FN
        self.sf_dtype = cutlass.Float8E8M0FNU
        self.sf_vec_size = 32
        self.acc_dtype = cutlass.Float32
        self.cta_group = tcgen05.CtaGroup.ONE
        self.mma_tiler = (128, CH, KB)
        self.num_tmem_cols = 256

    def _mma(self, n):
        return sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
            self.sf_dtype, self.sf_vec_size, self.cta_group, (128, n))

    @cute.jit
    def __call__(self, cnt_ptr: cute.Pointer, bx_ptr: cute.Pointer, bsf_ptr: cute.Pointer, tok_ptr: cute.Pointer,
                 pinfo_ptr: cute.Pointer, pwt_ptr: cute.Pointer, nloc_ptr: cute.Pointer, w1_ptr: cute.Pointer,
                 w1_sf_ptr: cute.Pointer, alpha_ptr: cute.Pointer, beta_ptr: cute.Pointer, w2_ptr: cute.Pointer,
                 w2_sf_ptr: cute.Pointer, act2_ptr: cute.Pointer, a2sf_ptr: cute.Pointer, y_ptr: cute.Pointer,
                 ctl_ptr: cute.Pointer, out_ptr: cute.Pointer, wsd_ptr: cute.Pointer, act_ptr: cute.Pointer,
                 shared_ptr: cute.Pointer, emap_ptr: cute.Pointer, n_tok: Int32, grid_size: Int32,
                 stream: cuda.CUstream):
        tiled_mma = self._mma(CH)
        mma_v = [self._mma(n) for n in N_LIST]
        # BF16 MMAs of the shared-expert tiles (kind::f16), one per N variant
        mma_s = [sm100_utils.make_trivial_tiled_mma(cutlass.BFloat16, tcgen05.OperandMajorMode.K,
                                                    tcgen05.OperandMajorMode.K, cutlass.Float32,
                                                    tcgen05.CtaGroup.ONE, (128, n)) for n in N_LIST]
        if cutlass.const_expr(WBLOCKS):
            w1_tensor = cute.make_tensor(w1_ptr, cute.make_layout((128, KB, self.n_ew * RT1 * NKB1),
                                                                  stride=(KB, 1, 128 * KB)))
            w2_tensor = cute.make_tensor(w2_ptr, cute.make_layout((128, KB, self.n_ew * RT2 * NKB2),
                                                                  stride=(KB, 1, 128 * KB)))
        else:
            w1_tensor = cute.make_tensor(w1_ptr, cute.make_ordered_layout((self.n_ew * G1_OUT, HIDDEN, 1),
                                                                          order=(1, 0, 2)))
            w2_tensor = cute.make_tensor(w2_ptr, cute.make_ordered_layout((self.n_ew * HIDDEN, INTER, 1),
                                                                          order=(1, 0, 2)))
        bx_tensor = cute.make_tensor(bx_ptr, cute.make_ordered_layout((NUM_LOCAL * CAP, HIDDEN, 1), order=(1, 0, 2)))
        ba_tensor = cute.make_tensor(act2_ptr, cute.make_ordered_layout((MAX_CHUNKS * CH, INTER, 1), order=(1, 0, 2)))

        a_smem_layout_staged = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_smem_dtype, STAGES)
        b_smem_layout_staged = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, STAGES)
        sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(tiled_mma, self.mma_tiler, self.sf_vec_size,
                                                                        STAGES)
        sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(tiled_mma, self.mma_tiler, self.sf_vec_size,
                                                                        STAGES)
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
        cluster_layout_vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))
        tma_atom_w1, tma_tensor_w1 = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(), w1_tensor, a_smem_layout, self.mma_tiler, tiled_mma,
            cluster_layout_vmnk.shape, internal_type=cutlass.Uint8)
        tma_atom_w2, tma_tensor_w2 = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(), w2_tensor, a_smem_layout, self.mma_tiler, tiled_mma,
            cluster_layout_vmnk.shape, internal_type=cutlass.Uint8)
        # one B TMA atom per MMA-N variant (box n rows x 128 K), for the bucketed rows and for act2
        tb = []
        for i, n in enumerate(N_LIST):
            tiler_n = (128, n, KB)
            bl = cute.slice_(sm100_utils.make_smem_layout_b(mma_v[i], tiler_n, self.b_dtype, 1), (None, None, None, 0))
            ax, tx = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(), bx_tensor, bl, tiler_n,
                                                      mma_v[i], cluster_layout_vmnk.shape)
            aa, ta = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(), ba_tensor, bl, tiler_n,
                                                      mma_v[i], cluster_layout_vmnk.shape)
            tb.extend([ax, tx, aa, ta])
        # shared-expert tiles: A = w_shared_down rows (BF16, 128 x 64 per stage), B = act rows (BF16, n x 64)
        tiler_s = (128, CH, SH_KB)
        a_s_layout = sm100_utils.make_smem_layout_a(mma_s[-1], tiler_s, cutlass.BFloat16, STAGES)
        wsd_tensor = cute.make_tensor(wsd_ptr, cute.make_ordered_layout((SH_M, SH_K, 1), order=(1, 0, 2)))
        act_tensor = cute.make_tensor(act_ptr, cute.make_ordered_layout((N_MAX_TOK, SH_K, 1), order=(1, 0, 2)))
        tma_wsd, tma_tensor_wsd = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(), wsd_tensor, cute.slice_(a_s_layout, (None, None, None, 0)), tiler_s,
            mma_s[-1], cluster_layout_vmnk.shape)
        tsh = []
        for i, n in enumerate(N_LIST):
            tiler_n = (128, n, SH_KB)
            bl = cute.slice_(sm100_utils.make_smem_layout_b(mma_s[i], tiler_n, cutlass.BFloat16, 1),
                             (None, None, None, 0))
            at, tt = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(), act_tensor, bl, tiler_n,
                                                      mma_s[i], cluster_layout_vmnk.shape)
            tsh.extend([at, tt])
        assert cute.size_in_bytes(cutlass.BFloat16, cute.slice_(a_s_layout, (None, None, None, 0))) == 128 * KB

        self.a_stage_bytes = cute.size_in_bytes(self.a_smem_dtype, a_smem_layout)
        self.b_stage_bytes = cute.size_in_bytes(self.b_dtype, cute.slice_(b_smem_layout_staged, (None, None, None, 0)))
        # expect-tx counts bytes moved by the copy engines: the packed FP4 weights (half the smem containers)
        self.a_tx_bytes = self.a_stage_bytes // 2 + 512 + 512
        assert self.a_stage_bytes == 128 * KB and self.b_stage_bytes == CH * KB
        assert cute.cosize(sfa_smem_layout_staged) == STAGES * 512, cute.cosize(sfa_smem_layout_staged)
        assert cute.cosize(sfb_smem_layout_staged) == STAGES * 512, cute.cosize(sfb_smem_layout_staged)
        # the finalize ring (FSLOTS x 8 rows x 7 KB) overlays sA followed by sB
        assert FSLOTS * FSLOT_BYTES <= STAGES * (self.a_stage_bytes + self.b_stage_bytes)
        assert self.a_stage_bytes * STAGES % 1024 == 0

        @cute.struct
        class SharedStorage:
            full_mbar: cute.struct.MemRange[cutlass.Int64, STAGES]
            empty_mbar: cute.struct.MemRange[cutlass.Int64, STAGES]
            acc_full_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            acc_empty_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tfull_mbar: cute.struct.MemRange[cutlass.Int64, TRING]
            tempty_mbar: cute.struct.MemRange[cutlass.Int64, TRING + (1 if SCHED_WARP else 0)]   # (+ fetch)
            tile_ids: cute.struct.MemRange[cutlass.Int32, TRING]
            tile_meta: cute.struct.MemRange[cutlass.Int32, TRING]
            tmem_holding_buf: cutlass.Int32
            misc: cute.struct.MemRange[cutlass.Int32, 8]
            cntE: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL]
            emapS: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL]
            chunksE: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL]
            baseE: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL]
            cbaseE: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL]
            act_list: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL]
            prefix1: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL + 1]
            prefix2: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL + 1]
            seg_start: cute.struct.MemRange[cutlass.Int32, 2 * NUM_LOCAL + 1]   # tile-order segments (see below)
            seg_info: cute.struct.MemRange[cutlass.Int32, 2 * NUM_LOCAL]        # active index a | is_gemm2 << 16
            amax_x: cute.struct.MemRange[cutlass.Float32, 4 * 32]
            fin_full: cute.struct.MemRange[cutlass.Int64, FSLOTS]
            fin_empty: cute.struct.MemRange[cutlass.Int64, FSLOTS]
            fin_cnt: cute.struct.MemRange[cutlass.Int32, FSLOTS]
            fin_w: cute.struct.MemRange[cutlass.Float32, FSLOTS * FGROUP]
            ystage: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 4 * 32 * 33], 16]
            sA: cute.struct.Align[cute.struct.MemRange[self.a_smem_dtype, cute.cosize(a_smem_layout_staged.outer)], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(b_smem_layout_staged.outer)], 1024]
            sSFA: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfa_smem_layout_staged)], 1024]
            sSFB: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfb_smem_layout_staged)], 1024]

        self.shared_storage = SharedStorage

        self.kernel(
            tiled_mma, mma_v[0], mma_v[1], mma_v[2],
            tma_atom_w1, tma_tensor_w1, tma_atom_w2, tma_tensor_w2,
            tb[0], tb[1], tb[2], tb[3], tb[4], tb[5], tb[6], tb[7], tb[8], tb[9], tb[10], tb[11],
            a_smem_layout_staged, b_smem_layout_staged, sfa_smem_layout_staged, sfb_smem_layout_staged,
            cnt_ptr, bsf_ptr, tok_ptr, pinfo_ptr, pwt_ptr, nloc_ptr, w1_sf_ptr, alpha_ptr, beta_ptr, w2_sf_ptr,
            act2_ptr, a2sf_ptr, y_ptr, ctl_ptr, out_ptr, n_tok, w1_ptr, w2_ptr,
            mma_s[0], mma_s[1], mma_s[2], tma_wsd, tma_tensor_wsd, tsh[0], tsh[1], tsh[2], tsh[3], tsh[4], tsh[5],
            a_s_layout, shared_ptr, emap_ptr,
        ).launch(grid=[grid_size, 1, 1], block=[NUM_THREADS + (32 if SCHED_WARP else 0), 1, 1], stream=stream,
                 min_blocks_per_mp=1,
                 use_pdl=True)

    # ---------------------------------------------------------------- views
    def _sB_view(self, i, storage, b_smem_layout_staged):
        """B smem view for MMA-N variant i: the first n rows of every 64-row stage (same swizzle)."""
        n = N_LIST[i]
        if n == CH:
            return storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        outer_n = cute.make_layout(((n, 32), 1, 4, STAGES), stride=((128, 1), 0, 32, self.b_stage_bytes))
        return storage.sB.get_tensor(outer_n, swizzle=b_smem_layout_staged.inner)

    def _acc_view(self, i, acc_tmem_ptr):
        n = N_LIST[i]
        return cute.make_tensor(acc_tmem_ptr, cute.make_layout(((128, n), 1, 1, 2), stride=((1 << 16, 1), 0, 0, CH)))

    # ---------------------------------------------------------------- device side
    @cute.kernel
    def kernel(
        self, tiled_mma, mma_v0, mma_v1, mma_v2, tma_atom_w1, mW1, tma_atom_w2, mW2,
        tma_bx0, mBX0, tma_ba0, mBA0, tma_bx1, mBX1, tma_ba1, mBA1, tma_bx2, mBX2, tma_ba2, mBA2,
        a_smem_layout_staged, b_smem_layout_staged, sfa_smem_layout_staged, sfb_smem_layout_staged,
        cnt_ptr, bsf_ptr, tok_ptr, pinfo_ptr, pwt_ptr, nloc_ptr, w1_sf_ptr, alpha_ptr, beta_ptr, w2_sf_ptr,
        act2_ptr, a2sf_ptr, y_ptr, ctl_ptr, out_ptr, n_tok: Int32, w1_raw, w2_raw,
        mma_s0, mma_s1, mma_s2, tma_wsd, mWSD, tma_act0, mACT0, tma_act1, mACT1, tma_act2, mACT2, a_s_layout,
        shared_ptr, emap_ptr,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        G = Int32(gdim)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        full_mbar = storage.full_mbar.data_ptr()
        empty_mbar = storage.empty_mbar.data_ptr()
        acc_full_mbar = storage.acc_full_mbar.data_ptr()
        acc_empty_mbar = storage.acc_empty_mbar.data_ptr()
        tfull_mbar = storage.tfull_mbar.data_ptr()
        tempty_mbar = storage.tempty_mbar.data_ptr()
        fetch_mbar = tempty_mbar + TRING             # (SCHED_WARP only: the fetch-request barrier)
        tile_ids = storage.tile_ids.get_tensor(cute.make_layout(TRING))
        tmem_holding_buf = storage.tmem_holding_buf.ptr
        misc = storage.misc.get_tensor(cute.make_layout(8))
        cntE = storage.cntE.get_tensor(cute.make_layout(NUM_LOCAL))
        emapS = storage.emapS.get_tensor(cute.make_layout(NUM_LOCAL))
        chunksE = storage.chunksE.get_tensor(cute.make_layout(NUM_LOCAL))
        baseE = storage.baseE.get_tensor(cute.make_layout(NUM_LOCAL))
        cbaseE = storage.cbaseE.get_tensor(cute.make_layout(NUM_LOCAL))
        act_list = storage.act_list.get_tensor(cute.make_layout(NUM_LOCAL))
        prefix1 = storage.prefix1.get_tensor(cute.make_layout(NUM_LOCAL + 1))
        prefix2 = storage.prefix2.get_tensor(cute.make_layout(NUM_LOCAL + 1))
        seg_start = storage.seg_start.get_tensor(cute.make_layout(2 * NUM_LOCAL + 1))
        seg_info = storage.seg_info.get_tensor(cute.make_layout(2 * NUM_LOCAL))
        tile_meta = storage.tile_meta.get_tensor(cute.make_layout(TRING))
        amax_x = storage.amax_x.get_tensor(cute.make_layout(4 * 32))

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        sSFA_base = Int32(storage.sSFA.data_ptr().toint())
        sSFB_base = Int32(storage.sSFB.data_ptr().toint())
        ctl_base = Int64(ctl_ptr.toint())

        if cutlass.const_expr(PROBE):
            probe = Int64(tok_ptr.toint()) + Int64(bidx) * 64
            if tidx == 0:
                ptx_st_global_u64(probe + 8, ptx_globaltimer())
                ptx_st_global_u64(probe, Int64(ptx_smid()))
        _ik_push("lifetime")
        _ik_push("prologue")
        # ------------------------------------------------------------ barrier init / TMEM
        if warp_idx == 5:
            cpasync.prefetch_descriptor(tma_atom_w1)
            cpasync.prefetch_descriptor(tma_atom_w2)
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(STAGES):
                    cute.arch.mbarrier_init(full_mbar + s, 1)      # expect-tx arrival; bytes complete it
                    cute.arch.mbarrier_init(empty_mbar + s, 1)     # tcgen05.commit
                for s in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(acc_full_mbar + s, 1)
                    cute.arch.mbarrier_init(acc_empty_mbar + s, 4)  # one lane per epilogue warp
                for s in cutlass.range_constexpr(TRING):
                    cute.arch.mbarrier_init(tfull_mbar + s, 1)
                    # MMA warp + 4 epilogue warps (+ the TMA warp when warp 6 schedules)
                    cute.arch.mbarrier_init(tempty_mbar + s, 6 if SCHED_WARP else 5)
                if cutlass.const_expr(SCHED_WARP):
                    cute.arch.mbarrier_init(fetch_mbar, 1)
            cute.arch.mbarrier_init_fence()
        if warp_idx == 0:
            cute.arch.alloc_tmem(self.num_tmem_cols, tmem_holding_buf)
        # programmatic dependent launch: the above overlaps the route kernel; its outputs are read below
        ptx_griddep_wait()
        if cutlass.const_expr(PROBE):
            if tidx == 0:
                ptx_st_global_u64(probe + 16, ptx_globaltimer())
        cute.arch.sync_threads()

        # ------------------------------------------------------------ expert tables (warp 0)
        if warp_idx == 0:
            mode = Int32(0)                    # (CTL_V4 semantics, see SPLIT_ROWS)
            run_c = Int32(0)
            run_ch = Int32(0)
            run_act = Int32(0)
            run_t1 = Int32(0)
            run_t2 = Int32(0)
            c_hot_l = Int32(0)
            for r in cutlass.range_constexpr((NUM_LOCAL + 31) // 32):
                e = r * 32 + lane
                c = Int32(0)
                if e < NUM_LOCAL:
                    c = cute.arch.load(cnt_ptr + e, Int32)
                if cutlass.const_expr(self.defer and ATOMIC_FIN and SPLIT_ROWS > 0):
                    if c > SPLIT_ROWS:
                        c_hot_l = c_hot_l + c
                act = Int32(0)
                if c > 0:
                    act = Int32(1)
                nch = (c + CH - 1) // CH
                t1 = nch * RT1
                t2 = nch * RT2
                sc = c
                sch = nch
                sa = act
                s1 = t1
                s2 = t2
                for off in cutlass.range_constexpr(5):
                    d = 1 << off
                    vc = cute.arch.shuffle_sync_up(sc, d, mask_and_clamp=0)
                    vh = cute.arch.shuffle_sync_up(sch, d, mask_and_clamp=0)
                    va = cute.arch.shuffle_sync_up(sa, d, mask_and_clamp=0)
                    v1 = cute.arch.shuffle_sync_up(s1, d, mask_and_clamp=0)
                    v2 = cute.arch.shuffle_sync_up(s2, d, mask_and_clamp=0)
                    if lane >= d:
                        sc = sc + vc
                        sch = sch + vh
                        sa = sa + va
                        s1 = s1 + v1
                        s2 = s2 + v2
                if e < NUM_LOCAL:
                    cntE[e] = c
                    if cutlass.const_expr(self.n_ew == NUM_LOCAL):
                        emapS[e] = e
                    else:
                        emapS[e] = cute.arch.load(emap_ptr + e, Int32)
                    chunksE[e] = nch
                    baseE[e] = run_c + sc - c
                    cbaseE[e] = run_ch + sch - nch
                    if c > 0:
                        a = run_act + sa - 1
                        act_list[a] = e
                        prefix1[a] = run_t1 + s1 - t1
                        prefix2[a] = run_t2 + s2 - t2
                run_c = run_c + cute.arch.shuffle_sync(sc, 31)
                run_ch = run_ch + cute.arch.shuffle_sync(sch, 31)
                run_act = run_act + cute.arch.shuffle_sync(sa, 31)
                run_t1 = run_t1 + cute.arch.shuffle_sync(s1, 31)
                run_t2 = run_t2 + cute.arch.shuffle_sync(s2, 31)
            if cutlass.const_expr(self.defer and ATOMIC_FIN and SPLIT_ROWS > 0):
                c_hot = cute.arch.warp_redux_sync(c_hot_l, "add")
                if run_act >= DEFER_MIN_ACT:
                    if run_c >= DEFER_MIN_ROWS * run_act:
                        mode = Int32(1)
                if mode == 0:
                    if c_hot >= SPLIT_MIN:
                        mode = Int32(2)
                if mode == 2:
                    # split call (rare: very skewed heavy routing): the table again, without the hot experts
                    run_c, run_ch, run_act, run_t1, run_t2 = self.expert_tables(cnt_ptr, lane, cntE, chunksE, baseE,
                                                                                cbaseE, act_list, prefix1, prefix2)
            if lane == 0:
                misc[0] = run_act
                misc[1] = run_t1
                misc[2] = run_t2
                prefix1[run_act] = run_t1
                prefix2[run_act] = run_t2
                misc[5] = Int32(0)
                if cutlass.const_expr(self.defer and ATOMIC_FIN and SPLIT_ROWS > 0):
                    misc[5] = mode
                elif cutlass.const_expr(self.defer):
                    if run_act >= DEFER_MIN_ACT:
                        if run_c >= DEFER_MIN_ROWS * run_act:
                            misc[5] = Int32(1)          # leave this call to the 2-CTA kernel
                if cutlass.const_expr(LAG < NUM_LOCAL):
                    # Tile order: the GEMM1 tiles of the active experts in order, with active expert a's GEMM2 tiles
                    # inserted right after the GEMM1 tiles of expert a + LAG; the remaining GEMM2 tiles at the end.
                    # Segments: (a, is_gemm2) ranges.
                    pos = Int32(0)
                    ns = Int32(0)
                    for a in cutlass.range(run_act + LAG, unroll=1):
                        if a < run_act:
                            seg_start[ns] = pos
                            seg_info[ns] = a
                            pos = pos + (prefix1[a + 1] - prefix1[a])
                            ns = ns + 1
                        b = a - LAG
                        if b >= 0:
                            seg_start[ns] = pos
                            seg_info[ns] = b | (1 << 16)
                            pos = pos + (prefix2[b + 1] - prefix2[b])
                            ns = ns + 1
                    seg_start[ns] = pos
                    misc[3] = ns
        cute.arch.sync_threads()
        n_act = misc[0]
        T1 = misc[1]
        T2 = misc[2]
        T_all = T1 + T2
        deferred = misc[5] == 1
        if deferred:
            T_all = Int32(0)                            # no tiles: every warp loop exits at once
        if misc[5] != 0:
            if bidx == 0:
                if tidx == 0:
                    cute.arch.store(ctl_ptr + CTL_V4, misc[5])    # (1: the whole call, 2: its hot experts)
        n_seg = n_act
        if cutlass.const_expr(LAG < NUM_LOCAL):
            n_seg = misc[3]
        nchs = (n_tok + CH - 1) // CH               # token chunks of the shared-expert tiles
        T3 = Int32(0)
        if cutlass.const_expr(self.shared_phase):
            T3 = nchs * SH_RT
        _ik_pop()  # prologue

        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, alignment=16,
                                                   ptr_to_buffer_holding_addr=tmem_holding_buf)
        acc_shape = tiled_mma.partition_shape_C((128, CH))
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))
        tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

        # ============================================================ scheduler + TMA warp
        if cutlass.const_expr(not SCHED_WARP):
            if warp_idx == 5:
                gW1 = cute.local_tile(mW1, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
                gW2 = cute.local_tile(mW2, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
                thr_mma = tiled_mma.get_slice(0)
                one = cute.make_layout(1)
                tAsA1, tAgW1 = cpasync.tma_partition(tma_atom_w1, 0, one, cute.group_modes(sA, 0, 3),
                                                     cute.group_modes(thr_mma.partition_A(gW1), 0, 3))
                tAsA2, tAgW2 = cpasync.tma_partition(tma_atom_w2, 0, one, cute.group_modes(sA, 0, 3),
                                                     cute.group_modes(thr_mma.partition_A(gW2), 0, 3))
                sB0 = self._sB_view(0, storage, b_smem_layout_staged)
                sB1 = self._sB_view(1, storage, b_smem_layout_staged)
                sB2 = self._sB_view(2, storage, b_smem_layout_staged)
                tX0s, tX0g = self._tma_b(tma_bx0, mBX0, mma_v0, sB0, 0, one)
                tA0s, tA0g = self._tma_b(tma_ba0, mBA0, mma_v0, sB0, 0, one)
                tX1s, tX1g = self._tma_b(tma_bx1, mBX1, mma_v1, sB1, 1, one)
                tA1s, tA1g = self._tma_b(tma_ba1, mBA1, mma_v1, sB1, 1, one)
                tX2s, tX2g = self._tma_b(tma_bx2, mBX2, mma_v2, sB2, 2, one)
                tA2s, tA2g = self._tma_b(tma_ba2, mBA2, mma_v2, sB2, 2, one)
                w1_sf_base = Int64(w1_sf_ptr.toint())
                w2_sf_base = Int64(w2_sf_ptr.toint())
                w1_base = Int64(w1_raw.toint())
                w2_base = Int64(w2_raw.toint())
                bsf_base = Int64(bsf_ptr.toint())
                a2sf_base = Int64(a2sf_ptr.toint())
                stage = Int32(0)
                phase = Int32(1)
                ts = Int32(0)
                tph = Int32(1)
                t = Int32(bidx)
                go = Int32(1)
                if cutlass.const_expr(PROBE):
                    plog = Int64(tok_ptr.toint()) + Int64(49152) + Int64(bidx) * (16 * 16)
                    plog_j = Int32(0)
                    plog_t0 = Int64(0)
                    plog_t1 = Int64(0)
                    plog_t2 = Int64(0)
                _ik_push("tma_main")
                while go == 1:
                    if cutlass.const_expr(PROBE):
                        plog_t0 = ptx_globaltimer()
                    meta = Int32(0)
                    is_p2 = Boolean(False)
                    e = Int32(0)
                    rowtile = Int32(0)
                    chunk = Int32(0)
                    nrow = Int32(0)
                    if t < T_all:
                        is_p2, e, rowtile, chunk = self.decode_tile(t, n_seg, seg_start, seg_info, prefix1, prefix2,
                                                                    act_list, chunksE, lane)
                        nrow = cntE[e] - chunk * CH
                        if nrow > CH:
                            nrow = Int32(CH)
                        meta = e | (rowtile << 7) | (chunk << 13) | (nrow << 17) | (Int32(is_p2) << 24)
                    if cutlass.const_expr(PROBE):
                        plog_t1 = ptx_globaltimer()
                    # publish tile t (or the end sentinel) to the MMA / epilogue warps
                    _ik_push("tma_twait")
                    cute.arch.mbarrier_wait(tempty_mbar + ts, tph)
                    _ik_pop()
                    if lane == 0:
                        tile_ids[ts] = t
                        tile_meta[ts] = meta
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(tfull_mbar + ts)
                    ts = ts + 1
                    if ts == TRING:
                        ts = Int32(0)
                        tph = tph ^ 1
                    if cutlass.const_expr(PROBE):
                        plog_t2 = ptx_globaltimer()
                    if t >= T_all:
                        go = Int32(0)
                    else:
                        t_next = Int32(0)
                        if cutlass.const_expr(FETCH_AHEAD == 0):
                            # fetch the next tile now: the atomic's latency overlaps this tile's issue
                            tn = Int32(0)
                            if lane == 0:
                                tn = ptx_atom_add_u32(ctl_base + CTL_TILE * 4, Int32(1))
                            t_next = G + cute.arch.shuffle_sync(tn, 0)
                        if cutlass.const_expr(PREFETCH_NEXT):
                            if t_next < T_all:
                                p2n, en, rtn, chn = self.decode_tile(t_next, n_seg, seg_start, seg_info, prefix1,
                                                                     prefix2, act_list, chunksE, lane)
                                if chn == 0:
                                    # chunk > 0 re-reads weights the chunk-0 tile already pulled through L2
                                    egn = emapS[en]
                                    w_src = w1_base + (Int64(egn) * G1_OUT + Int64(rtn) * 128) * (HIDDEN // 2)
                                    if cutlass.const_expr(WBLOCKS):
                                        w_src = w1_base + Int64(egn * RT1 + rtn) * (NKB1 * BLOCK_BYTES)
                                    w_bytes = 128 * (HIDDEN // 2)
                                    s_src = w1_sf_base + Int64(egn) * SF1_PER_EXPERT + Int64(rtn * NKB1) * 512
                                    s_bytes = NKB1 * 512
                                    if p2n:
                                        w_src = w2_base + (Int64(egn) * HIDDEN + Int64(rtn) * 128) * (INTER // 2)
                                        if cutlass.const_expr(WBLOCKS):
                                            w_src = w2_base + Int64(egn * RT2 + rtn) * (NKB2 * BLOCK_BYTES)
                                        w_bytes = 128 * (INTER // 2)
                                        s_src = w2_sf_base + Int64(egn) * SF2_PER_EXPERT + Int64(rtn * NKB2) * 512
                                        s_bytes = NKB2 * 512
                                    # lanes 0..7 each prefetch one eighth of the slab, lane 8 the scales
                                    if lane < 8:
                                        ptx_prefetch_l2(w_src + Int64(lane) * (w_bytes // 8), Int32(w_bytes // 8))
                                    if lane == 8:
                                        ptx_prefetch_l2(s_src, Int32(s_bytes))
                        n_sel = Int32(0)
                        if nrow > 16:
                            n_sel = Int32(1)
                        if nrow > 32:
                            n_sel = Int32(2)
                        nkb = Int32(NKB1)
                        eg = emapS[e]
                        blk = eg * RT1 + rowtile
                        sfa_src = w1_sf_base + Int64(eg) * SF1_PER_EXPERT + Int64(rowtile * NKB1) * 512
                        brow = e * CAP + chunk * CH
                        sfb_src = bsf_base + Int64((e * NCH + chunk) * NKB1) * 512
                        tx = self.a_tx_bytes + N_LIST[0] * KB
                        if n_sel == 1:
                            tx = self.a_tx_bytes + N_LIST[1] * KB
                        if n_sel == 2:
                            tx = self.a_tx_bytes + N_LIST[2] * KB
                        kb0 = Int32(0)
                        if is_p2:
                            nkb = Int32(NKB2)
                            blk = eg * RT2 + rowtile
                            sfa_src = w2_sf_base + Int64(eg) * SF2_PER_EXPERT + Int64(rowtile * NKB2) * 512
                            brow = (cbaseE[e] + chunk) * CH
                            sfb_src = a2sf_base + Int64((cbaseE[e] + chunk) * NKB2) * 512
                            # GEMM2 needs all of this expert's GEMM1 tiles (act2 rows and scales). The weights do not:
                            # issue the first PRE_A stages' weights (and their scales) before waiting, then their tokens.
                            need = chunksE[e] * RT1
                            daddr = ctl_base + Int64(e) * 4
                            v = ptx_ld_acquire_u32(daddr)
                            if v < need:
                                if cutlass.const_expr(PRE_A > 0):
                                    s0 = stage
                                    ph0 = phase
                                    for kb in cutlass.range_constexpr(PRE_A):
                                        cute.arch.mbarrier_wait(empty_mbar + stage, phase)
                                        with cute.arch.elect_one():
                                            cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + stage, tx)
                                        if cutlass.const_expr(WBLOCKS):
                                            cute.copy(tma_atom_w2, tAgW2[(None, 0, 0, blk * NKB2 + kb)],
                                                      tAsA2[(None, stage)], tma_bar_ptr=full_mbar + stage)
                                        else:
                                            cute.copy(tma_atom_w2, tAgW2[(None, blk, kb, 0)], tAsA2[(None, stage)],
                                                      tma_bar_ptr=full_mbar + stage)
                                        with cute.arch.elect_one():
                                            ptx_bulk_g2s(sSFA_base + stage * 512, sfa_src + Int64(kb) * 512, Int32(512),
                                                         Int32((full_mbar + stage).toint()))
                                        stage = stage + 1
                                        if stage == STAGES:
                                            stage = Int32(0)
                                            phase = phase ^ 1
                                    kb0 = Int32(PRE_A)
                                _ik_push("tma_dwait")
                                while v < need:
                                    ptx_nanosleep(Int32(64))
                                    v = ptx_ld_acquire_u32(daddr)
                                _ik_pop()
                                ptx_fence_proxy_async_global()
                                if cutlass.const_expr(PRE_A > 0):
                                    # the pre-issued stages' token rows and scales
                                    st2 = s0
                                    for kb in cutlass.range_constexpr(PRE_A):
                                        fb = full_mbar + st2
                                        if n_sel == 0:
                                            cute.copy(tma_ba0, tA0g[(None, brow // N_LIST[0], kb, 0)], tA0s[(None, st2)],
                                                      tma_bar_ptr=fb)
                                        if n_sel == 1:
                                            cute.copy(tma_ba1, tA1g[(None, brow // N_LIST[1], kb, 0)], tA1s[(None, st2)],
                                                      tma_bar_ptr=fb)
                                        if n_sel == 2:
                                            cute.copy(tma_ba2, tA2g[(None, brow // N_LIST[2], kb, 0)], tA2s[(None, st2)],
                                                      tma_bar_ptr=fb)
                                        with cute.arch.elect_one():
                                            ptx_bulk_g2s(sSFB_base + st2 * 512, sfb_src + Int64(kb) * 512, Int32(512),
                                                         Int32(fb.toint()))
                                        st2 = st2 + 1
                                        if st2 == STAGES:
                                            st2 = Int32(0)
                            else:
                                ptx_fence_proxy_async_global()
                        if cutlass.const_expr(PROBE):
                            if lane == 0:
                                if plog_j < 16:
                                    pe = plog + Int64(plog_j) * 16
                                    t3 = ptx_globaltimer()
                                    # (loop start, tile id << 32 | decode ns << 20 | publish ns << 10 | setup ns), us/16
                                    ptx_st_global_u64(pe, plog_t0)
                                    d1 = (plog_t1 - plog_t0) >> 4
                                    d2 = (plog_t2 - plog_t1) >> 4
                                    d3 = (t3 - plog_t2) >> 4
                                    if d1 > 1023:
                                        d1 = Int64(1023)
                                    if d2 > 1023:
                                        d2 = Int64(1023)
                                    if d3 > 1023:
                                        d3 = Int64(1023)
                                    ptx_st_global_u64(pe + 8, (Int64(t) << 32) | (d1 << 20) | (d2 << 10) | d3)
                            plog_j = plog_j + 1
                        if cutlass.const_expr(GAP_NS > 0):
                            ptx_nanosleep(Int32(GAP_NS))
                        _ik_push("tma_tile", t)
                        row_bytes = Int64(HIDDEN // 2)
                        w_tile = w1_base + (Int64(e) * G1_OUT + Int64(rowtile) * 128) * (HIDDEN // 2)
                        if cutlass.const_expr(WBLOCKS):
                            w_tile = w1_base + Int64(blk) * (NKB1 * BLOCK_BYTES)
                        if is_p2:
                            row_bytes = Int64(INTER // 2)
                            w_tile = w2_base + (Int64(e) * HIDDEN + Int64(rowtile) * 128) * (INTER // 2)
                            if cutlass.const_expr(WBLOCKS):
                                w_tile = w2_base + Int64(blk) * (NKB2 * BLOCK_BYTES)
                        for kb in cutlass.range(kb0, nkb, unroll=1):
                            if cutlass.const_expr(FETCH_AHEAD > 0):
                                fk = nkb - FETCH_AHEAD
                                if fk < kb0:
                                    fk = kb0
                                if kb == fk:
                                    tn2 = Int32(0)
                                    if lane == 0:
                                        tn2 = ptx_atom_add_u32(ctl_base + CTL_TILE * 4, Int32(1))
                                    t_next = G + cute.arch.shuffle_sync(tn2, 0)
                            if cutlass.const_expr(PF_DIST > 0):
                                if chunk == 0:
                                    if kb % PF_GRAN == 0:
                                        kp = kb + PF_DIST
                                        if kp < nkb:
                                            nb = Int32(PF_GRAN)
                                            if kp + nb > nkb:
                                                nb = nkb - kp
                                            if cutlass.const_expr(WBLOCKS):
                                                if lane < 8:
                                                    ptx_prefetch_l2(w_tile + Int64(kp) * BLOCK_BYTES
                                                                    + Int64(lane) * Int64(nb) * (BLOCK_BYTES // 8),
                                                                    nb * (BLOCK_BYTES // 8))
                                            else:
                                                for r4 in cutlass.range_constexpr(4):
                                                    ptx_prefetch_l2(w_tile + Int64(lane * 4 + r4) * row_bytes
                                                                    + Int64(kp) * 64, nb * 64)
                                            if lane == 0:
                                                ptx_prefetch_l2(sfa_src + Int64(kp) * 512, nb * 512)
                            _ik_push("tma_ewait")
                            cute.arch.mbarrier_wait(empty_mbar + stage, phase)
                            _ik_pop()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + stage, tx)
                            fb = full_mbar + stage
                            if is_p2:
                                if cutlass.const_expr(WBLOCKS):
                                    cute.copy(tma_atom_w2, tAgW2[(None, 0, 0, blk * NKB2 + kb)], tAsA2[(None, stage)],
                                              tma_bar_ptr=fb)
                                else:
                                    cute.copy(tma_atom_w2, tAgW2[(None, blk, kb, 0)], tAsA2[(None, stage)],
                                              tma_bar_ptr=fb)
                                if n_sel == 0:
                                    cute.copy(tma_ba0, tA0g[(None, brow // N_LIST[0], kb, 0)], tA0s[(None, stage)],
                                              tma_bar_ptr=fb)
                                if n_sel == 1:
                                    cute.copy(tma_ba1, tA1g[(None, brow // N_LIST[1], kb, 0)], tA1s[(None, stage)],
                                              tma_bar_ptr=fb)
                                if n_sel == 2:
                                    cute.copy(tma_ba2, tA2g[(None, brow // N_LIST[2], kb, 0)], tA2s[(None, stage)],
                                              tma_bar_ptr=fb)
                            else:
                                if cutlass.const_expr(WBLOCKS):
                                    cute.copy(tma_atom_w1, tAgW1[(None, 0, 0, blk * NKB1 + kb)], tAsA1[(None, stage)],
                                              tma_bar_ptr=fb)
                                else:
                                    cute.copy(tma_atom_w1, tAgW1[(None, blk, kb, 0)], tAsA1[(None, stage)],
                                              tma_bar_ptr=fb)
                                if n_sel == 0:
                                    cute.copy(tma_bx0, tX0g[(None, brow // N_LIST[0], kb, 0)], tX0s[(None, stage)],
                                              tma_bar_ptr=fb)
                                if n_sel == 1:
                                    cute.copy(tma_bx1, tX1g[(None, brow // N_LIST[1], kb, 0)], tX1s[(None, stage)],
                                              tma_bar_ptr=fb)
                                if n_sel == 2:
                                    cute.copy(tma_bx2, tX2g[(None, brow // N_LIST[2], kb, 0)], tX2s[(None, stage)],
                                              tma_bar_ptr=fb)
                            with cute.arch.elect_one():
                                ptx_bulk_g2s(sSFA_base + stage * 512, sfa_src + Int64(kb) * 512, Int32(512),
                                             Int32(fb.toint()))
                                ptx_bulk_g2s(sSFB_base + stage * 512, sfb_src + Int64(kb) * 512, Int32(512),
                                             Int32(fb.toint()))
                            stage = stage + 1
                            if stage == STAGES:
                                stage = Int32(0)
                                phase = phase ^ 1
                        _ik_pop()  # tma_tile
                        t = t_next
                _ik_pop()  # tma_main
                if cutlass.const_expr(PROBE):
                    if lane == 0:
                        ptx_st_global_u64(probe + 24, ptx_globaltimer())
                if cutlass.const_expr(self.shared_phase):
                    # ---------------- shared-expert tiles: ids T_all .. T_all + T3 - 1 of the same counter (t is the
                    # first id this CTA fetched past the expert tiles)
                    sA_s = storage.sA.get_tensor(a_s_layout.outer, swizzle=a_s_layout.inner, dtype=cutlass.BFloat16)
                    gWS = cute.local_tile(mWSD, cute.slice_((128, CH, SH_KB), (None, 0, None)), (None, None, None))
                    tAsAS, tAgWS = cpasync.tma_partition(tma_wsd, 0, one, cute.group_modes(sA_s, 0, 3),
                                                         cute.group_modes(mma_s2.get_slice(0).partition_A(gWS), 0, 3))
                    tS0s, tS0g = self._tma_b_s(tma_act0, mACT0, mma_s0, self._sB_view_s(0, storage), 0, one)
                    tS1s, tS1g = self._tma_b_s(tma_act1, mACT1, mma_s1, self._sB_view_s(1, storage), 1, one)
                    tS2s, tS2g = self._tma_b_s(tma_act2, mACT2, mma_s2, self._sB_view_s(2, storage), 2, one)
                    go2 = Int32(1)
                    while go2 == 1:
                        cute.arch.mbarrier_wait(tempty_mbar + ts, tph)
                        if lane == 0:
                            tile_ids[ts] = t
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(tfull_mbar + ts)
                        ts = ts + 1
                        if ts == TRING:
                            ts = Int32(0)
                            tph = tph ^ 1
                        st = t - T_all
                        if st >= T3:
                            go2 = Int32(0)
                        else:
                            t_next2 = Int32(0)
                            rowtile = st // nchs
                            chunk = st - rowtile * nchs
                            nrow = n_tok - chunk * CH
                            if nrow > CH:
                                nrow = Int32(CH)
                            n_sel = self.nsel(nrow)
                            tx = self.a_stage_bytes + N_LIST[0] * KB
                            if n_sel == 1:
                                tx = self.a_stage_bytes + N_LIST[1] * KB
                            if n_sel == 2:
                                tx = self.a_stage_bytes + N_LIST[2] * KB
                            brow = chunk * CH
                            tn3 = Int32(0)
                            for kb in cutlass.range(SH_NKB, unroll=1):
                                if kb == max(0, SH_NKB - FETCH_AHEAD):
                                    if lane == 0:
                                        tn3 = ptx_atom_add_u32(ctl_base + CTL_TILE * 4, Int32(1))
                                cute.arch.mbarrier_wait(empty_mbar + stage, phase)
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + stage, tx)
                                fb = full_mbar + stage
                                cute.copy(tma_wsd, tAgWS[(None, rowtile, kb, 0)], tAsAS[(None, stage)], tma_bar_ptr=fb)
                                if n_sel == 0:
                                    cute.copy(tma_act0, tS0g[(None, brow // N_LIST[0], kb, 0)], tS0s[(None, stage)],
                                              tma_bar_ptr=fb)
                                if n_sel == 1:
                                    cute.copy(tma_act1, tS1g[(None, brow // N_LIST[1], kb, 0)], tS1s[(None, stage)],
                                              tma_bar_ptr=fb)
                                if n_sel == 2:
                                    cute.copy(tma_act2, tS2g[(None, brow // N_LIST[2], kb, 0)], tS2s[(None, stage)],
                                              tma_bar_ptr=fb)
                                stage = stage + 1
                                if stage == STAGES:
                                    stage = Int32(0)
                                    phase = phase ^ 1
                            t_next2 = G + cute.arch.shuffle_sync(tn3, 0)
                            t = t_next2

        else:
            self.sched_and_tma(warp_idx, lane, bidx, G, T_all, T3, nchs, n_tok, n_seg, seg_start, seg_info, prefix1,
                               prefix2, act_list, chunksE, cntE, cbaseE, tile_ids, tile_meta, tfull_mbar, tempty_mbar,
                               fetch_mbar, full_mbar, empty_mbar, ctl_base, storage, tiled_mma, sA, sSFA_base,
                               sSFB_base, b_smem_layout_staged, a_s_layout, mma_v0, mma_v1, mma_v2, mma_s0, mma_s1,
                               mma_s2, tma_atom_w1, mW1, tma_atom_w2, mW2, tma_bx0, mBX0, tma_ba0, mBA0, tma_bx1, mBX1,
                               tma_ba1, mBA1, tma_bx2, mBX2, tma_ba2, mBA2, tma_wsd, mWSD, tma_act0, mACT0, tma_act1,
                               mACT1, tma_act2, mACT2, w1_sf_ptr, w2_sf_ptr, bsf_ptr, a2sf_ptr, emapS)

        # ============================================================ MMA warp
        if warp_idx == 4:
            sB0 = self._sB_view(0, storage, b_smem_layout_staged)
            sB1 = self._sB_view(1, storage, b_smem_layout_staged)
            sB2 = self._sB_view(2, storage, b_smem_layout_staged)
            tCrA_0 = mma_v0.make_fragment_A(sA)
            tCrA_1 = mma_v1.make_fragment_A(sA)
            tCrA_2 = mma_v2.make_fragment_A(sA)
            tCrB_0 = mma_v0.make_fragment_B(sB0)
            tCrB_1 = mma_v1.make_fragment_B(sB1)
            tCrB_2 = mma_v2.make_fragment_B(sB2)
            tCtAcc_0 = self._acc_view(0, acc_tmem_ptr)
            tCtAcc_1 = self._acc_view(1, acc_tmem_ptr)
            tCtAcc_2 = self._acc_view(2, acc_tmem_ptr)
            sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + tcgen05.find_tmem_tensor_col_offset(tCtAcc_base),
                                           dtype=self.sf_dtype)
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)))
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + tcgen05.find_tmem_tensor_col_offset(tCtAcc_base)
                + tcgen05.find_tmem_tensor_col_offset(tCtSFA), dtype=self.sf_dtype)
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)))
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
            tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = self.s2t_partition(sSFA, tCtSFA)
            tiled_copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = self.s2t_partition(sSFB, tCtSFB)

            stage = Int32(0)
            phase = Int32(0)
            acc_buf = Int32(0)
            acc_phase = Int32(1)
            ts = Int32(0)
            tph = Int32(0)
            go = Int32(1)
            _ik_push("mma_main")
            while go == 1:
                _ik_push("mma_twait")
                cute.arch.mbarrier_wait(tfull_mbar + ts, tph)
                _ik_pop()
                t = tile_ids[ts]
                meta = tile_meta[ts]
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(tempty_mbar + ts)
                ts = ts + 1
                if ts == TRING:
                    ts = Int32(0)
                    tph = tph ^ 1
                if t >= T_all:
                    go = Int32(0)
                else:
                    is_p2 = ((meta >> 24) & 1) != 0
                    nkb = Int32(NKB1)
                    if is_p2:
                        nkb = Int32(NKB2)
                    nrow = (meta >> 17) & 127
                    n_sel = Int32(0)
                    if nrow > 16:
                        n_sel = Int32(1)
                    if nrow > 32:
                        n_sel = Int32(2)
                    _ik_push("mma_await")
                    cute.arch.mbarrier_wait(acc_empty_mbar + acc_buf, acc_phase)
                    _ik_pop()
                    ptx_tcgen05_fence_after()
                    _ik_push("mma_tile", t)
                    acc_0 = tCtAcc_0[(None, None, None, acc_buf)]
                    acc_1 = tCtAcc_1[(None, None, None, acc_buf)]
                    acc_2 = tCtAcc_2[(None, None, None, acc_buf)]
                    # A/B descriptors are identical across N variants. Select the instruction descriptor once
                    # per tile instead of dispatching three MMA atoms four times in every K stage.
                    mma_n = Int32(16)
                    if n_sel == 1:
                        mma_n = Int32(N_LIST[1])
                    if n_sel == 2:
                        mma_n = Int32(N_LIST[2])
                    idesc = Int32((5 << 7) | (1 << 23) | (8 << 24)) | ((mma_n >> 3) << 17)
                    acc_addr = Int32(acc_0.iterator.toint())
                    for kb in cutlass.range(nkb, unroll=1):
                        _ik_push("mma_fwait")
                        cute.arch.mbarrier_wait(full_mbar + stage, phase)
                        _ik_pop()
                        if cutlass.const_expr(MMA_FENCE):
                            ptx_fence_proxy_async_shared()
                        cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t[(None, None, None, None, stage)], tCtSFA_s2t)
                        cute.copy(tiled_copy_s2t_sfb, tCsSFB_s2t[(None, None, None, None, stage)], tCtSFB_s2t)
                        for k in cutlass.range_constexpr(4):
                            sfa_k = tCtSFA[(None, None, k)].iterator
                            sfb_k = tCtSFB[(None, None, k)].iterator
                            a_desc = tcgen05.smem_descriptor_to_int(tCrA_0[(None, None, k, stage)].iterator)
                            b_desc = tcgen05.smem_descriptor_to_int(tCrB_0[(None, None, k, stage)].iterator)
                            sa = Int32(sfa_k.toint())
                            sb = Int32(sfb_k.toint())
                            desc_k = idesc | (((sa >> 30) & 3) << 29) | (((sb >> 30) & 3) << 4)
                            accum = Int32(1)
                            if cutlass.const_expr(k == 0):
                                accum = Int32(kb > 0)
                            with cute.arch.elect_one():
                                ptx_mxf8_mma(acc_addr, a_desc, b_desc, desc_k, sa, sb, accum)
                        with cute.arch.elect_one():
                            tcgen05.commit(empty_mbar + stage)
                        stage = stage + 1
                        if stage == STAGES:
                            stage = Int32(0)
                            phase = phase ^ 1
                    with cute.arch.elect_one():
                        tcgen05.commit(acc_full_mbar + acc_buf)
                    _ik_pop()  # mma_tile
                    acc_buf = acc_buf ^ 1
                    if acc_buf == 0:
                        acc_phase = acc_phase ^ 1
            _ik_pop()  # mma_main
            if cutlass.const_expr(self.shared_phase):
                sA_s = storage.sA.get_tensor(a_s_layout.outer, swizzle=a_s_layout.inner, dtype=cutlass.BFloat16)
                # (plain named atoms mma_s0..2: the ACCUMULATE flag must be carried through the dynamic loops)
                tSrA_0 = mma_s0.make_fragment_A(sA_s)
                tSrA_1 = mma_s1.make_fragment_A(sA_s)
                tSrA_2 = mma_s2.make_fragment_A(sA_s)
                tSrB_0 = mma_s0.make_fragment_B(self._sB_view_s(0, storage))
                tSrB_1 = mma_s1.make_fragment_B(self._sB_view_s(1, storage))
                tSrB_2 = mma_s2.make_fragment_B(self._sB_view_s(2, storage))
                go2 = Int32(1)
                while go2 == 1:
                    cute.arch.mbarrier_wait(tfull_mbar + ts, tph)
                    t = tile_ids[ts]
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(tempty_mbar + ts)
                    ts = ts + 1
                    if ts == TRING:
                        ts = Int32(0)
                        tph = tph ^ 1
                    st = t - T_all
                    if st >= T3:
                        go2 = Int32(0)
                    else:
                        rowtile = st // nchs
                        chunk = st - rowtile * nchs
                        nrow = n_tok - chunk * CH
                        if nrow > CH:
                            nrow = Int32(CH)
                        n_sel = self.nsel(nrow)
                        cute.arch.mbarrier_wait(acc_empty_mbar + acc_buf, acc_phase)
                        ptx_tcgen05_fence_after()
                        acc_0 = tCtAcc_0[(None, None, None, acc_buf)]
                        acc_1 = tCtAcc_1[(None, None, None, acc_buf)]
                        acc_2 = tCtAcc_2[(None, None, None, acc_buf)]
                        mma_s0.set(tcgen05.Field.ACCUMULATE, False)
                        mma_s1.set(tcgen05.Field.ACCUMULATE, False)
                        mma_s2.set(tcgen05.Field.ACCUMULATE, False)
                        for kb in cutlass.range(SH_NKB, unroll=1):
                            cute.arch.mbarrier_wait(full_mbar + stage, phase)
                            for k in cutlass.range_constexpr(SH_KB // 16):
                                if n_sel == 0:
                                    cute.gemm(mma_s0, acc_0, tSrA_0[(None, None, k, stage)],
                                              tSrB_0[(None, None, k, stage)], acc_0)
                                if n_sel == 1:
                                    cute.gemm(mma_s1, acc_1, tSrA_1[(None, None, k, stage)],
                                              tSrB_1[(None, None, k, stage)], acc_1)
                                if n_sel == 2:
                                    cute.gemm(mma_s2, acc_2, tSrA_2[(None, None, k, stage)],
                                              tSrB_2[(None, None, k, stage)], acc_2)
                                mma_s0.set(tcgen05.Field.ACCUMULATE, True)
                                mma_s1.set(tcgen05.Field.ACCUMULATE, True)
                                mma_s2.set(tcgen05.Field.ACCUMULATE, True)
                            with cute.arch.elect_one():
                                tcgen05.commit(empty_mbar + stage)
                            stage = stage + 1
                            if stage == STAGES:
                                stage = Int32(0)
                                phase = phase ^ 1
                        with cute.arch.elect_one():
                            tcgen05.commit(acc_full_mbar + acc_buf)
                        acc_buf = acc_buf ^ 1
                        if acc_buf == 0:
                            acc_phase = acc_phase ^ 1

        # ============================================================ epilogue warps
        if warp_idx < 4:
            act2_base = Int64(act2_ptr.toint())
            a2sf_base = Int64(a2sf_ptr.toint())
            y_base = Int64(y_ptr.toint())
            out_base = Int64(out_ptr.toint())
            atom_t2r = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), self.acc_dtype)
            n = warp_idx * 32 + lane          # accumulator lane = stored weight row within the tile
            n32 = n & 31
            is_x1 = (lane & 15) >= 8
            # GEMM1: intermediate column of x0 lanes (gate/up pairs: lane n with lane n + 8)
            jcol_local = Int32(16 * (n >> 5) + 2 * n32)
            if n32 >= 16:
                jcol_local = Int32(16 * (n >> 5) + 2 * (n32 - 16) + 1)
            # GEMM2: hidden column (undo the trtllm 32-row shuffle)
            hcol_local = Int32(32 * (n >> 5) + (n32 & 7) * 4 + (n32 >> 3))
            acc_buf = Int32(0)
            acc_phase = Int32(0)
            ts = Int32(0)
            tph = Int32(0)
            go = Int32(1)
            if cutlass.const_expr(PROBE):
                elog = Int64(tok_ptr.toint()) + Int64(90112) + Int64(bidx) * (16 * 16)
                elog_j = Int32(0)
                elog_t0 = Int64(0)
            _ik_push("epi_main")
            while go == 1:
                cute.arch.mbarrier_wait(tfull_mbar + ts, tph)
                t = tile_ids[ts]
                meta = tile_meta[ts]
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(tempty_mbar + ts)
                ts = ts + 1
                if ts == TRING:
                    ts = Int32(0)
                    tph = tph ^ 1
                if t >= T_all:
                    go = Int32(0)
                else:
                    e = meta & 127
                    rowtile = (meta >> 7) & 63
                    chunk = (meta >> 13) & 15
                    nrow = (meta >> 17) & 127
                    is_p2 = ((meta >> 24) & 1) != 0
                    nchunk32 = (nrow + 31) >> 5
                    _ik_push("epi_await")
                    cute.arch.mbarrier_wait(acc_full_mbar + acc_buf, acc_phase)
                    _ik_pop()
                    if cutlass.const_expr(PROBE):
                        elog_t0 = ptx_globaltimer()
                    ptx_tcgen05_fence_after()
                    _ik_push("epi_tile", t)
                    acc_stage_ptr = tCtAcc_base[(None, None, None, acc_buf)].iterator
                    if cutlass.const_expr(EPI_CW == 16):
                        self.epilogue16(is_p2, e, emapS[e], rowtile, chunk, nrow, acc_stage_ptr, warp_idx, lane, is_x1,
                                        jcol_local, hcol_local, storage, amax_x, baseE, cbaseE, alpha_ptr, beta_ptr,
                                        act2_base, a2sf_base, y_base, Int64(tok_ptr.toint()), out_base)
                    else:
                        if is_p2:
                            # ---------------- GEMM2: BF16 y rows (compact pair index base(e) + slot). The warp's 32
                            # accumulator lanes are hidden columns 32 w .. 32 w + 31 (trtllm's row shuffle permutes them
                            # within the group); transposed through smem so lane l stores token col + l's 64 bytes.
                            p0 = baseE[e] + chunk * CH
                            stg = Int32(storage.ystage.data_ptr().toint()) + warp_idx * (32 * 33 * 4)
                            for cc in cutlass.range(nchunk32, unroll=1):
                                col = cc * 32
                                t_ptr = acc_stage_ptr + cute.assume(((warp_idx * 32) << 16) + col, divby=16)
                                tmem_t = cute.make_tensor(t_ptr, cute.make_layout((((32, 32), 1),),
                                                                                  stride=(((1 << 16, 1), 0),)))
                                r_acc = cute.make_rmem_tensor(cute.make_layout((((32,), 1),), stride=(((1,), 0),)).shape,
                                                              self.acc_dtype)
                                cute.copy(atom_t2r, tmem_t, r_acc)
                                cute.arch.fence_view_async_tmem_load()
                                hl = hcol_local & 31
                                for i in cutlass.range_constexpr(32):
                                    ptx_st_shared_f32(stg + (i * 33 + hl) * 4, r_acc[i])
                                cute.arch.sync_warp()
                                tok = col + lane
                                if tok < nrow:
                                    ya = y_base + (Int64(p0 + tok) * HIDDEN + rowtile * 128 + warp_idx * 32) * 2
                                    wds = []
                                    for q in cutlass.range_constexpr(16):
                                        wds.append(ptx_pack_bf16x2(ptx_ld_shared_f32(stg + (lane * 33 + 2 * q) * 4),
                                                                   ptx_ld_shared_f32(stg + (lane * 33 + 2 * q + 1) * 4)))
                                    for v4 in cutlass.range_constexpr(4):
                                        ptx_st_global_v4_u32(ya + 16 * v4, wds[4 * v4], wds[4 * v4 + 1], wds[4 * v4 + 2],
                                                             wds[4 * v4 + 3])
                                cute.arch.sync_warp()
                        else:
                            # ---------------- GEMM1: SiTU -> MXFP8 requant -> act2 (chunk-aligned rows) + scale blocks
                            alpha = cute.arch.load(alpha_ptr + emapS[e], Float32)
                            beta = cute.arch.load(beta_ptr + emapS[e], Float32)
                            inv_alpha = Float32(1.0) / alpha
                            inv_beta = Float32(1.0) / beta
                            jcol = Int64(rowtile * 64 + jcol_local)
                            sfg = rowtile * 2 + (warp_idx >> 1)
                            arow0 = (cbaseE[e] + chunk) * CH
                            sf_blk = a2sf_base + Int64((cbaseE[e] + chunk) * NKB2 + (sfg >> 2)) * 512 + (sfg & 3)
                            if cutlass.const_expr(EPI1 == 1):
                                for cc in cutlass.range(nchunk32, unroll=1):
                                    col = cc * 32
                                    t_ptr = acc_stage_ptr + cute.assume(((warp_idx * 32) << 16) + col, divby=16)
                                    tmem_t = cute.make_tensor(t_ptr, cute.make_layout((((32, 32), 1),),
                                                                                      stride=(((1 << 16, 1), 0),)))
                                    r_acc = cute.make_rmem_tensor(cute.make_layout((((32,), 1),), stride=(((1,), 0),)).shape,
                                                                  self.acc_dtype)
                                    cute.copy(atom_t2r, tmem_t, r_acc)
                                    cute.arch.fence_view_async_tmem_load()
                                    h = cute.make_rmem_tensor(cute.make_layout(32), self.acc_dtype)
                                    for i in cutlass.range_constexpr(32):
                                        x0 = r_acc[i]
                                        x1 = cute.arch.shuffle_sync_down(x0, 8)
                                        if is_x1:
                                            h[i] = Float32(0.0)
                                        else:
                                            g = alpha * ptx_tanh(x1 * inv_alpha)
                                            sg = Float32(0.5) + Float32(0.5) * ptx_tanh(x1 * Float32(0.5))
                                            u = beta * ptx_tanh(x0 * inv_beta)
                                            h[i] = g * sg * u
                                    for i in cutlass.range_constexpr(32):
                                        hv = h[i]
                                        v = cute.arch.fmax(hv, Float32(0.0) - hv)
                                        v = cute.arch.fmax(v, cute.arch.shuffle_sync_bfly(v, 1))
                                        v = cute.arch.fmax(v, cute.arch.shuffle_sync_bfly(v, 2))
                                        v = cute.arch.fmax(v, cute.arch.shuffle_sync_bfly(v, 4))
                                        v = cute.arch.fmax(v, cute.arch.shuffle_sync_bfly(v, 16))
                                        if lane == 0:
                                            amax_x[warp_idx * 32 + i] = v
                                    cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)
                                    for i in cutlass.range_constexpr(32):
                                        tok = col + i
                                        if tok < nrow:
                                            am = cute.arch.fmax(amax_x[warp_idx * 32 + i], amax_x[(warp_idx ^ 1) * 32 + i])
                                            # OCP MX (trtllm-gen): shared exponent = floor(log2(amax)) - emax(e4m3)
                                            sf_byte = (ptx_bits_from_f32(am) >> 23) - Int32(8)
                                            if sf_byte < 0:
                                                sf_byte = Int32(0)
                                            if not is_x1:
                                                inv_scale = ptx_f32_from_bits((Int32(254) - sf_byte) << 23)
                                                q = ptx_e4m3_from_f32(h[i] * inv_scale)
                                                ptx_st_global_u8(act2_base + Int64(arow0 + tok) * INTER + jcol, q)
                                            if lane == 0:
                                                if (warp_idx & 1) == 0:
                                                    ptx_st_global_u8(sf_blk + (tok & 31) * 16 + (tok >> 5) * 4, sf_byte)
                                    cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)
                            else:
                                # lane-split SiTU: x1 lanes (gate rows) evaluate 4 tanh(g / 4) sigmoid(g), x0 lanes (up
                                # rows) 25 tanh(u / 25): two tanh per lane and token, no divergence
                                c1 = beta
                                s1 = inv_beta
                                if is_x1:
                                    c1 = alpha
                                    s1 = inv_alpha
                                ccol = jcol_local - 16 * warp_idx          # this x0 lane's byte within the warp's 16
                                stg = Int32(storage.ystage.data_ptr().toint()) + warp_idx * (32 * 16)
                                for cc in cutlass.range(nchunk32, unroll=1):
                                    col = cc * 32
                                    t_ptr = acc_stage_ptr + cute.assume(((warp_idx * 32) << 16) + col, divby=16)
                                    tmem_t = cute.make_tensor(t_ptr, cute.make_layout((((32, 32), 1),),
                                                                                      stride=(((1 << 16, 1), 0),)))
                                    r_acc = cute.make_rmem_tensor(
                                        cute.make_layout((((32,), 1),), stride=(((1,), 0),)).shape, self.acc_dtype)
                                    cute.copy(atom_t2r, tmem_t, r_acc)
                                    cute.arch.fence_view_async_tmem_load()
                                    h = cute.make_rmem_tensor(cute.make_layout(32), self.acc_dtype)
                                    my_am = Int32(0)
                                    for i in cutlass.range_constexpr(32):
                                        x = r_acc[i]
                                        t1 = ptx_tanh(x * s1)
                                        t2 = ptx_tanh(x * Float32(0.5))
                                        gout = c1 * t1
                                        if is_x1:
                                            gout = gout * (Float32(0.5) + Float32(0.5) * t2)
                                        gate = cute.arch.shuffle_sync_down(gout, 8)
                                        hv = gout * gate
                                        h[i] = hv
                                        ab = ptx_bits_from_f32(cute.arch.fmax(hv, Float32(0.0) - hv))
                                        if is_x1:
                                            ab = Int32(0)
                                        am = cute.arch.warp_redux_sync(ab, "umax")
                                        if lane == i:
                                            my_am = am
                                    # per-token amax over this warp's 16 columns -> smem; the scale group spans warp pair
                                    amax_x[warp_idx * 32 + lane] = ptx_f32_from_bits(my_am)
                                    cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)
                                    for i in cutlass.range_constexpr(32):
                                        amg = cute.arch.fmax(amax_x[warp_idx * 32 + i], amax_x[(warp_idx ^ 1) * 32 + i])
                                        # OCP MX (trtllm-gen): shared exponent = floor(log2(amax)) - emax(e4m3)
                                        sf_byte = (ptx_bits_from_f32(amg) >> 23) - Int32(8)
                                        if sf_byte < 0:
                                            sf_byte = Int32(0)
                                        inv_scale = ptx_f32_from_bits((Int32(254) - sf_byte) << 23)
                                        q = ptx_e4m3_from_f32(h[i] * inv_scale)
                                        if not is_x1:
                                            ptx_st_shared_u8(stg + i * 16 + ccol, q)
                                    cute.arch.sync_warp()
                                    tk1 = col + lane
                                    if tk1 < nrow:
                                        w4 = ptx_ld_shared_v4_b32(stg + lane * 16)
                                        ptx_st_global_v4_u32(act2_base + Int64(arow0 + tk1) * INTER + rowtile * 64
                                                             + warp_idx * 16, w4[0], w4[1], w4[2], w4[3])
                                        if (warp_idx & 1) == 0:
                                            amt = cute.arch.fmax(amax_x[warp_idx * 32 + lane],
                                                                 amax_x[(warp_idx ^ 1) * 32 + lane])
                                            sft = (ptx_bits_from_f32(amt) >> 23) - Int32(8)
                                            if sft < 0:
                                                sft = Int32(0)
                                            ptx_st_global_u8(sf_blk + (tk1 & 31) * 16 + (tk1 >> 5) * 4, sft)
                                    cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)
                    # release the accumulator buffer
                    ptx_tcgen05_fence_before()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(acc_empty_mbar + acc_buf)
                    acc_buf = acc_buf ^ 1
                    if acc_buf == 0:
                        acc_phase = acc_phase ^ 1
                    _ik_pop()  # epi_tile
                    if not is_p2:
                        # publish this GEMM1 tile (act2 rows + scales visible before the counter)
                        cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)
                        if tidx == 0:
                            # (the barrier orders the four warps' stores before this release, which is cumulative:
                            # no separate fence -- fence.acq_rel would add a second MEMBAR.GPU and an L1 flush)
                            ptx_red_release_add(ctl_base + Int64(e) * 4, Int32(1))
                    if cutlass.const_expr(PROBE):
                        if tidx == 0:
                            if elog_j < 16:
                                ee_ = elog + Int64(elog_j) * 16
                                ptx_st_global_u64(ee_, elog_t0)
                                ptx_st_global_u64(ee_ + 8, (Int64(t) << 32) | Int64(ptx_globaltimer() - elog_t0))
                        elog_j = elog_j + 1
                    if cutlass.const_expr(self.defer and NOBAR and not ATOMIC_FIN):
                        if is_p2:
                            # publish this GEMM2 tile (its y rows) for the finalize
                            cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)
                            if tidx == 0:
                                ptx_red_release_add(ctl_base + Int64(CTL2 + e) * 4, Int32(1))
            _ik_pop()  # epi_main
            if cutlass.const_expr(self.shared_phase):
                sh_base = Int64(shared_ptr.toint())
                go2 = Int32(1)
                while go2 == 1:
                    cute.arch.mbarrier_wait(tfull_mbar + ts, tph)
                    t = tile_ids[ts]
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(tempty_mbar + ts)
                    ts = ts + 1
                    if ts == TRING:
                        ts = Int32(0)
                        tph = tph ^ 1
                    st = t - T_all
                    if st >= T3:
                        go2 = Int32(0)
                    else:
                        rowtile = st // nchs
                        chunk = st - rowtile * nchs
                        nrow = n_tok - chunk * CH
                        if nrow > CH:
                            nrow = Int32(CH)
                        cute.arch.mbarrier_wait(acc_full_mbar + acc_buf, acc_phase)
                        ptx_tcgen05_fence_after()
                        acc_stage_ptr = tCtAcc_base[(None, None, None, acc_buf)].iterator
                        self.epilogue_shared(rowtile, chunk, nrow, acc_stage_ptr, warp_idx, lane, storage, sh_base)
                        ptx_tcgen05_fence_before()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(acc_empty_mbar + acc_buf)
                        acc_buf = acc_buf ^ 1
                        if acc_buf == 0:
                            acc_phase = acc_phase ^ 1

        # ============================================================ grid barrier
        _ik_push("gridbar")
        nobar = Boolean(False)
        if cutlass.const_expr(self.defer and NOBAR):
            nobar = Boolean(True)
        cute.arch.sync_threads()
        if cutlass.const_expr(PROBE):
            if tidx == 0:
                ptx_st_global_u64(probe + 56, ptx_globaltimer())
        if cutlass.const_expr(ATOMIC_FIN):
            nobar = Boolean(True)
        if tidx == 0 and not deferred and not nobar:
            if cutlass.const_expr(BAR64):
                # Monotonic 64-bit arrival counter: every barrier adds exactly G arrivals, so this CTA's target is the
                # next multiple of G above its own arrival -- no generation word, no release store by the last CTA. The
                # atomic's release half (after the CTA barrier: cumulative) publishes this CTA's writes, its acquire
                # half and the polling acquire loads order everything after the barrier behind every CTA's arrival.
                old64 = ptx_atom_add_acq_rel_u64(ctl_base + CTL_BAR64 * 4, Int64(1))
                target = old64 - old64 % Int64(G) + Int64(G)
                v64 = old64 + 1
                while v64 < target:
                    ptx_nanosleep(Int32(32))
                    v64 = ptx_ld_acquire_u64(ctl_base + CTL_BAR64 * 4)
            else:
                ptx_fence_acq_rel_gpu()
                old = ptx_atom_add_acq_rel(ctl_base + CTL_DONE * 4, Int32(1))
                gen = old >> 16
                if (old & 0xFFFF) == G - 1:
                    # last CTA: release the barrier (the counters are reset after it, see below)
                    ptx_st_release_u32(ctl_base + CTL_DONE * 4, (gen + 1) << 16)
                else:
                    v = ptx_ld_acquire_u32(ctl_base + CTL_DONE * 4)
                    while (v >> 16) == gen:
                        ptx_nanosleep(Int32(32))
                        v = ptx_ld_acquire_u32(ctl_base + CTL_DONE * 4)
                ptx_fence_acq_rel_gpu()
        cute.arch.sync_threads()
        _ik_pop()  # gridbar
        if cutlass.const_expr(PROBE):
            if tidx == 0:
                ptx_st_global_u64(probe + 48, ptx_globaltimer())
        # Every read of the per-call counters (bucket counts in the prologue, GEMM1-done counters and the tile
        # counter in the producer loops) happened before its CTA reached the barrier: CTA 0 resets them for the next
        # call, one thread per word. (The barrier word keeps counting generations.) A deferred call leaves the
        # counters (the bucket counts are the 2-CTA kernel's input) to the 2-CTA kernel.
        if bidx == 0 and not deferred and not nobar:
            if tidx < NUM_LOCAL:
                cute.arch.store(ctl_ptr + tidx, Int32(0))
                cute.arch.store(cnt_ptr + tidx, Int32(0))
            if tidx == NUM_LOCAL:
                cute.arch.store(ctl_ptr + CTL_TILE, Int32(0))

        # ============================================================ finalize
        # Items: this CTA's tokens (bidx, bidx + G, ...), each split into groups of up to 8 local pairs (at least one
        # group). Warp 5 streams each group's y rows (7 KB each, one bulk copy per row) into a 3-slot smem ring
        # (aliased on the operand ring, idle now); warps 0-4 reduce them (rows in topk order: deterministic) and
        # write the BF16 latent row (exact zeros without a local pair).
        _ik_push("finalize")
        n_fin = n_tok
        if deferred:
            n_fin = Int32(0)
        if cutlass.const_expr(ATOMIC_FIN):
            n_fin = Int32(0)                # (the GEMM2 epilogues added the weighted rows into latent)
        ptx_griddep_launch()                # the next kernel may launch on SMs as this grid's CTAs finish
        ptx_fence_proxy_async_global()      # y was written by generic stores (other CTAs) before the grid barrier
        y_base2 = Int64(y_ptr.toint())
        out_base2 = Int64(out_ptr.toint())
        fslot0 = Int32(storage.sA.data_ptr().toint())
        ffull = storage.fin_full.data_ptr()
        fempty = storage.fin_empty.data_ptr()
        f_cnt = storage.fin_cnt.get_tensor(cute.make_layout(FSLOTS))
        f_w = storage.fin_w.get_tensor(cute.make_layout(FSLOTS * FGROUP))
        if warp_idx == 5:
            with cute.arch.elect_one():
                for j in cutlass.range_constexpr(FSLOTS):
                    cute.arch.mbarrier_init(ffull + j, 1)
                    cute.arch.mbarrier_init(fempty + j, 5)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        if warp_idx == 5:
            # ---- producer
            slot = Int32(0)
            ph = Int32(1)
            for tk in cutlass.range(Int32(bidx), n_fin, G, unroll=1):
                info = Int32(-1)
                wt = Int32(0)
                if lane < TOPK:
                    info = cute.arch.load(pinfo_ptr + (tk * TOPK + lane), Int32)
                    wt = cute.arch.load(pwt_ptr + (tk * TOPK + lane), Int32)
                is_l = info >= 0
                m = Int32(cute.arch.vote_ballot_sync(is_l))
                nl = Int32(cute.arch.popc(m))
                rank = Int32(cute.arch.popc(m & ((Int32(1) << lane) - 1)))
                prow = Int32(0)
                if is_l:
                    prow = baseE[info >> 16] + (info & 0xFFFF)
                if cutlass.const_expr(self.defer and NOBAR):
                    # wait for every GEMM2 tile of this token's local experts (their y rows), then order the bulk
                    # copies (async proxy) after the acquire
                    if is_l:
                        ee = info >> 16
                        need2 = chunksE[ee] * RT2
                        v2c = ptx_ld_acquire_u32(ctl_base + Int64(CTL2 + ee) * 4)
                        while v2c < need2:
                            ptx_nanosleep(Int32(64))
                            v2c = ptx_ld_acquire_u32(ctl_base + Int64(CTL2 + ee) * 4)
                    cute.arch.sync_warp()
                    ptx_fence_proxy_async_global()
                ngrp = (nl + FGROUP - 1) // FGROUP
                if ngrp == 0:
                    ngrp = Int32(1)
                for g in cutlass.range(ngrp, unroll=1):
                    cute.arch.mbarrier_wait(fempty + slot, ph)
                    cnt = nl - g * FGROUP
                    if cnt > FGROUP:
                        cnt = Int32(FGROUP)
                    if cnt < 0:
                        cnt = Int32(0)
                    mine = Boolean(False)
                    if is_l:
                        if rank >= g * FGROUP:
                            if rank < g * FGROUP + FGROUP:
                                mine = Boolean(True)
                    if mine:
                        f_w[slot * FGROUP + rank - g * FGROUP] = ptx_bf16_bits_to_f32(wt)
                    if lane == 0:
                        f_cnt[slot] = cnt
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(ffull + slot, cnt * (HIDDEN * 2))
                    cute.arch.sync_warp()
                    if mine:
                        ptx_bulk_g2s(fslot0 + slot * FSLOT_BYTES + (rank - g * FGROUP) * (HIDDEN * 2),
                                     y_base2 + Int64(prow) * (HIDDEN * 2), Int32(HIDDEN * 2),
                                     Int32((ffull + slot).toint()))
                    slot = slot + 1
                    if slot == FSLOTS:
                        slot = Int32(0)
                        ph = ph ^ 1
        else:
            # ---- consumers: 160 threads, 448 chunks of 8 columns -> chunks tidx, tidx + 160, tidx + 320
            slot = Int32(0)
            ph = Int32(0)
            n_items = Int32(0)
            if cutlass.const_expr(SCHED_WARP):
                n_fin_c = Int32(0)
                if warp_idx < 5:
                    n_fin_c = n_fin              # (the scheduler warp is not a finalize consumer)
            else:
                n_fin_c = n_fin
            for tk in cutlass.range(Int32(bidx), n_fin_c, G, unroll=1):
                info = Int32(-1)
                if lane < TOPK:
                    info = cute.arch.load(pinfo_ptr + (tk * TOPK + lane), Int32)
                nl = Int32(cute.arch.popc(Int32(cute.arch.vote_ballot_sync(info >= 0))))
                ngrp = (nl + FGROUP - 1) // FGROUP
                if ngrp == 0:
                    ngrp = Int32(1)
                acc = [Float32(0.0)] * 24
                for g in cutlass.range(ngrp, unroll=1):
                    cute.arch.mbarrier_wait(ffull + slot, ph)
                    cnt = f_cnt[slot] & 0xFFFF
                    sb = fslot0 + slot * FSLOT_BYTES
                    for r in cutlass.range(cnt, unroll=1):
                        wr = f_w[slot * FGROUP + r]
                        for i in cutlass.range_constexpr(3):
                            c = tidx + i * 160
                            if c < HIDDEN // 8:
                                v = ptx_ld_shared_v4_b32(sb + r * (HIDDEN * 2) + c * 16)
                                for q in cutlass.range_constexpr(4):
                                    acc[8 * i + 2 * q] = acc[8 * i + 2 * q] + wr * ptx_bf16x2_lo(v[q])
                                    acc[8 * i + 2 * q + 1] = acc[8 * i + 2 * q + 1] + wr * ptx_bf16x2_hi(v[q])
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(fempty + slot)
                    slot = slot + 1
                    if slot == FSLOTS:
                        slot = Int32(0)
                        ph = ph ^ 1
                for i in cutlass.range_constexpr(3):
                    c = tidx + i * 160
                    if c < HIDDEN // 8:
                        ptx_st_global_v4_u32(out_base2 + (Int64(tk) * HIDDEN + c * 8) * 2,
                                             ptx_pack_bf16x2(acc[8 * i], acc[8 * i + 1]),
                                             ptx_pack_bf16x2(acc[8 * i + 2], acc[8 * i + 3]),
                                             ptx_pack_bf16x2(acc[8 * i + 4], acc[8 * i + 5]),
                                             ptx_pack_bf16x2(acc[8 * i + 6], acc[8 * i + 7]))
        _ik_pop()  # finalize
        _ik_pop()  # lifetime
        if cutlass.const_expr(PROBE):
            if tidx == 0:
                ptx_st_global_u64(probe + 32, ptx_globaltimer())
        if warp_idx == 0:
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(acc_tmem_ptr, self.num_tmem_cols)

    # ---------------------------------------------------------------- helpers
    def _tma_b(self, atom, mB, mma_i, sB_i, i, one):
        tiler_n = (128, N_LIST[i], KB)
        gB = cute.local_tile(mB, cute.slice_(tiler_n, (0, None, None)), (None, None, None))
        tCgB = mma_i.get_slice(0).partition_B(gB)
        return cpasync.tma_partition(atom, 0, one, cute.group_modes(sB_i, 0, 3), cute.group_modes(tCgB, 0, 3))

    @cute.jit
    def nth_set_bit(self, m, k):
        """Index of the (k+1)-th set bit of m (0 if m has fewer): fns."""
        return Int32(ptx_fns(m, k))

    def _sB_view_s(self, i, storage):
        """BF16 B smem view (shared-expert tiles) for MMA-N variant i: the first n rows (64 BF16 = 128 B each) of
        every stage, the same bytes / swizzle as the FP8 view."""
        n = N_LIST[i]
        outer_n = cute.make_layout(((n, 16), 1, 4, STAGES), stride=((64, 1), 0, 16, self.b_stage_bytes // 2))
        return storage.sB.get_tensor(outer_n, swizzle=cute.make_swizzle(3, 4, 3), dtype=cutlass.BFloat16)

    def _tma_b_s(self, atom, mB, mma_i, sB_i, i, one):
        tiler_n = (128, N_LIST[i], SH_KB)
        gB = cute.local_tile(mB, cute.slice_(tiler_n, (0, None, None)), (None, None, None))
        tCgB = mma_i.get_slice(0).partition_B(gB)
        return cpasync.tma_partition(atom, 0, one, cute.group_modes(sB_i, 0, 3), cute.group_modes(tCgB, 0, 3))

    @cute.jit
    def nsel(self, nrow):
        """Index of the smallest MMA-N variant covering nrow rows."""
        n_sel = Int32(0)
        for i in cutlass.range_constexpr(1, len(N_LIST)):
            if nrow > N_LIST[i - 1]:
                n_sel = Int32(i)
        return n_sel

    @cute.jit
    def epilogue_shared(self, rowtile, chunk, nrow, acc_stage_ptr, warp_idx, lane, storage, sh_base):
        """Shared-expert tile epilogue: BF16 rows shared[token, rowtile * 128 + ..] in 16-token chunks (accumulator
        lane = output column in order), transposed through smem like the GEMM2 epilogue."""
        atom_t2r = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), self.acc_dtype)
        nch16 = (nrow + 15) >> 4
        p0 = chunk * CH
        stg = Int32(storage.ystage.data_ptr().toint()) + warp_idx * (16 * 34 * 4)
        for cc in cutlass.range(nch16, unroll=1):
            col = cc * 16
            t_ptr = acc_stage_ptr + cute.assume(((warp_idx * 32) << 16) + col, divby=16)
            tmem_t = cute.make_tensor(t_ptr, cute.make_layout((((32, 16), 1),), stride=(((1 << 16, 1), 0),)))
            r_acc = cute.make_rmem_tensor(cute.make_layout((((16,), 1),), stride=(((1,), 0),)).shape, self.acc_dtype)
            cute.copy(atom_t2r, tmem_t, r_acc)
            cute.arch.fence_view_async_tmem_load()
            for i in cutlass.range_constexpr(16):
                ptx_st_shared_f32(stg + (i * 34 + lane) * 4, r_acc[i])
            cute.arch.sync_warp()
            tok = col + lane
            if lane < 16:
                if tok < nrow:
                    ya = sh_base + (Int64(p0 + tok) * SH_M + rowtile * 128 + warp_idx * 32) * 2
                    wds = []
                    for q in cutlass.range_constexpr(16):
                        v2 = ptx_ld_shared_v2_f32(stg + (lane * 34 + 2 * q) * 4)
                        wds.append(ptx_pack_bf16x2_p(v2[0], v2[1]))
                    for v4 in cutlass.range_constexpr(4):
                        ptx_st_global_v4_u32(ya + 16 * v4, wds[4 * v4], wds[4 * v4 + 1], wds[4 * v4 + 2],
                                             wds[4 * v4 + 3])
            cute.arch.sync_warp()

    @cute.jit
    def epilogue16(self, is_p2, e, eg, rowtile, chunk, nrow, acc_stage_ptr, warp_idx, lane, is_x1, jcol_local,
                   hcol_local, storage, amax_x, baseE, cbaseE, alpha_ptr, beta_ptr, act2_base, a2sf_base, y_base,
                   tok_base, lat_base):
        """One tile's epilogue in 16-token chunks (light tiles hold <= 16 tokens). Pure register math, per-lane scale
        computation broadcast by shuffles (no per-token smem reads)."""
        atom_t2r = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), self.acc_dtype)
        nch16 = (nrow + 15) >> 4
        if is_p2:
            # ---------------- GEMM2: BF16 y rows (compact pair index base(e) + slot). The warp's 32 accumulator lanes
            # are hidden columns 32 w .. 32 w + 31 (trtllm's row shuffle permutes them within the group); transposed
            # through smem (16 tokens x 34 floats: 8-byte aligned rows, conflict-free) so lane l < 16 stores token
            # col + l's 64 bytes.
            p0 = baseE[e] + chunk * CH
            stg = Int32(storage.ystage.data_ptr().toint()) + warp_idx * (16 * 34 * 4)
            hl = hcol_local & 31
            for cc in cutlass.range(nch16, unroll=1):
                col = cc * 16
                tok = col + lane
                if cutlass.const_expr(ATOMIC_FIN):
                    # this lane's pair: (bf16 routing weight << 16 | token) of bucket slot chunk * CH + tok
                    pw = Int32(0)
                    if lane < 16:
                        if tok < nrow:
                            pw = ptx_ld_global_nc_b32(tok_base + Int64(e * CAP + chunk * CH + tok) * 4)
                t_ptr = acc_stage_ptr + cute.assume(((warp_idx * 32) << 16) + col, divby=16)
                tmem_t = cute.make_tensor(t_ptr, cute.make_layout((((32, 16), 1),), stride=(((1 << 16, 1), 0),)))
                r_acc = cute.make_rmem_tensor(cute.make_layout((((16,), 1),), stride=(((1,), 0),)).shape,
                                              self.acc_dtype)
                cute.copy(atom_t2r, tmem_t, r_acc)
                cute.arch.fence_view_async_tmem_load()
                for i in cutlass.range_constexpr(16):
                    ptx_st_shared_f32(stg + (i * 34 + hl) * 4, r_acc[i])
                cute.arch.sync_warp()
                if lane < 16:
                    if tok < nrow:
                        if cutlass.const_expr(ATOMIC_FIN):
                            # latent[token, cols] += bf16(w * bf16(y)) (y rounded as TRT-LLM's BF16 GEMM2 output)
                            wv = ptx_f32_p((pw >> 16) << 16)
                            la = lat_base + (Int64(pw & 0xFFFF) * HIDDEN + rowtile * 128 + warp_idx * 32) * 2
                            wds = []
                            for q in cutlass.range_constexpr(16):
                                v2 = ptx_ld_shared_v2_f32(stg + (lane * 34 + 2 * q) * 4)
                                wds.append(ptx_pack_bf16x2_p(wv * ptx_bf16_round_p(v2[0]),
                                                             wv * ptx_bf16_round_p(v2[1])))
                            for v4 in cutlass.range_constexpr(4):
                                ptx_red_add_v4_bf16x2(la + 16 * v4, wds[4 * v4], wds[4 * v4 + 1], wds[4 * v4 + 2],
                                                      wds[4 * v4 + 3])
                        else:
                            ya = y_base + (Int64(p0 + tok) * HIDDEN + rowtile * 128 + warp_idx * 32) * 2
                            wds = []
                            for q in cutlass.range_constexpr(16):
                                v2 = ptx_ld_shared_v2_f32(stg + (lane * 34 + 2 * q) * 4)
                                wds.append(ptx_pack_bf16x2_p(v2[0], v2[1]))
                            for v4 in cutlass.range_constexpr(4):
                                ptx_st_global_v4_u32(ya + 16 * v4, wds[4 * v4], wds[4 * v4 + 1], wds[4 * v4 + 2],
                                                     wds[4 * v4 + 3])
                cute.arch.sync_warp()
        else:
            # ---------------- GEMM1: SiTU -> MXFP8 requant -> act2 (chunk-aligned rows) + scale blocks
            alpha = cute.arch.load(alpha_ptr + eg, Float32)
            beta = cute.arch.load(beta_ptr + eg, Float32)
            inv_alpha = Float32(1.0) / alpha
            inv_beta = Float32(1.0) / beta
            sfg = rowtile * 2 + (warp_idx >> 1)
            arow0 = (cbaseE[e] + chunk) * CH
            sf_blk = a2sf_base + Int64((cbaseE[e] + chunk) * NKB2 + (sfg >> 2)) * 512 + (sfg & 3)
            # lane-split SiTU: x1 lanes (gate rows) evaluate 4 tanh(g / 4) sigmoid(g), x0 lanes (up rows)
            # 25 tanh(u / 25): two tanh per lane and token, no divergence
            c1 = beta
            s1 = inv_beta
            if is_x1:
                c1 = alpha
                s1 = inv_alpha
            ccol = jcol_local - 16 * warp_idx          # this x0 lane's byte within the warp's 16
            stg = Int32(storage.ystage.data_ptr().toint()) + warp_idx * (16 * 16)
            tl = lane & 15
            for cc in cutlass.range(nch16, unroll=1):
                col = cc * 16
                t_ptr = acc_stage_ptr + cute.assume(((warp_idx * 32) << 16) + col, divby=16)
                tmem_t = cute.make_tensor(t_ptr, cute.make_layout((((32, 16), 1),), stride=(((1 << 16, 1), 0),)))
                r_acc = cute.make_rmem_tensor(cute.make_layout((((16,), 1),), stride=(((1,), 0),)).shape,
                                              self.acc_dtype)
                cute.copy(atom_t2r, tmem_t, r_acc)
                cute.arch.fence_view_async_tmem_load()
                h = cute.make_rmem_tensor(cute.make_layout(16), self.acc_dtype)
                my_am = Int32(0)
                for i in cutlass.range_constexpr(16):
                    x = r_acc[i]
                    t1 = ptx_tanh_p(x * s1)
                    t2 = ptx_tanh_p(x * Float32(0.5))
                    gout = c1 * t1
                    if is_x1:
                        gout = gout * (Float32(0.5) + Float32(0.5) * t2)
                    gate = cute.arch.shuffle_sync_down(gout, 8)
                    hv = gout * gate
                    h[i] = hv
                    ab = ptx_bits_p(cute.arch.fmax(hv, Float32(0.0) - hv))
                    if is_x1:
                        ab = Int32(0)
                    am = cute.arch.warp_redux_sync(ab, "umax")
                    if lane == i:
                        my_am = am
                # per-token amax over this warp's 16 columns -> smem; the scale group spans a warp pair
                amax_x[warp_idx * 32 + lane] = ptx_f32_p(my_am)
                cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)
                # lane l computes token (l & 15)'s scale once; the quantization loop broadcasts it
                amg = cute.arch.fmax(amax_x[warp_idx * 32 + tl], amax_x[(warp_idx ^ 1) * 32 + tl])
                # OCP MX (trtllm-gen): shared exponent = floor(log2(amax)) - emax(e4m3)
                sf_byte = (ptx_bits_p(amg) >> 23) - Int32(8)
                if sf_byte < 0:
                    sf_byte = Int32(0)
                inv_scale = ptx_f32_p((Int32(254) - sf_byte) << 23)
                for i in cutlass.range_constexpr(16):
                    q = ptx_e4m3_p(h[i] * cute.arch.shuffle_sync(inv_scale, i))
                    if not is_x1:
                        ptx_st_shared_u8(stg + i * 16 + ccol, q)
                cute.arch.sync_warp()
                tk1 = col + lane
                if lane < 16:
                    if tk1 < nrow:
                        w4 = ptx_ld_shared_v4_b32(stg + lane * 16)
                        ptx_st_global_v4_u32(act2_base + Int64(arow0 + tk1) * INTER + rowtile * 64 + warp_idx * 16,
                                             w4[0], w4[1], w4[2], w4[3])
                        if (warp_idx & 1) == 0:
                            ptx_st_global_u8(sf_blk + (tk1 & 31) * 16 + (tk1 >> 5) * 4, sf_byte)
                cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)

    @cute.jit
    def sched_and_tma(self, warp_idx, lane, bidx, G, T_all, T3, nchs, n_tok, n_seg, seg_start, seg_info, prefix1,
                      prefix2, act_list, chunksE, cntE, cbaseE, tile_ids, tile_meta, tfull_mbar, tempty_mbar,
                      fetch_mbar, full_mbar, empty_mbar, ctl_base, storage, tiled_mma, sA, sSFA_base, sSFB_base,
                      b_smem_layout_staged, a_s_layout, mma_v0, mma_v1, mma_v2, mma_s0, mma_s1, mma_s2, tma_atom_w1,
                      mW1, tma_atom_w2, mW2, tma_bx0, mBX0, tma_ba0, mBA0, tma_bx1, mBX1, tma_ba1, mBA1, tma_bx2, mBX2,
                      tma_ba2, mBA2, tma_wsd, mWSD, tma_act0, mACT0, tma_act1, mACT1, tma_act2, mACT2, w1_sf_ptr,
                      w2_sf_ptr, bsf_ptr, a2sf_ptr, emapS):
        """SCHED_WARP: warp 6 schedules (tile ids -> decoded metadata -> GEMM2 dependency -> tile ring), warp 5 streams
        the operands of the tiles it reads from the ring. Tile order, operands and stages are as in the default path."""
        if warp_idx == 6:
            # ---------------- scheduler
            ts = Int32(0)
            tph = Int32(1)
            fph = Int32(0)
            t = Int32(bidx)
            go = Int32(1)
            _ik_push("sched_main")
            while go == 1:
                meta = Int32(0)
                if t < T_all:
                    is_p2, e, rowtile, chunk = self.decode_tile(t, n_seg, seg_start, seg_info, prefix1, prefix2,
                                                                act_list, chunksE, lane)
                    nrow = cntE[e] - chunk * CH
                    if nrow > CH:
                        nrow = Int32(CH)
                    meta = e | (rowtile << 7) | (chunk << 13) | (nrow << 17) | (Int32(is_p2) << 24)
                    if is_p2:
                        # GEMM2 needs all of this expert's GEMM1 tiles (act2 rows and scales): acquire the counter
                        # here; the ring's mbarrier (release / acquire, cta) passes the ordering on to the TMA warp
                        need = chunksE[e] * RT1
                        daddr = ctl_base + Int64(e) * 4
                        v = ptx_ld_acquire_u32(daddr)
                        while v < need:
                            ptx_nanosleep(Int32(64))
                            v = ptx_ld_acquire_u32(daddr)
                # publish tile t (or the end sentinel)
                cute.arch.mbarrier_wait(tempty_mbar + ts, tph)
                if lane == 0:
                    tile_ids[ts] = t
                    tile_meta[ts] = meta
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(tfull_mbar + ts)
                ts = ts + 1
                if ts == TRING:
                    ts = Int32(0)
                    tph = tph ^ 1
                if t >= T_all:
                    go = Int32(0)
                else:
                    # the TMA warp asks for the next tile SCHED_FA stages before this one's end (lazy fetching)
                    cute.arch.mbarrier_wait(fetch_mbar, fph)
                    fph = fph ^ 1
                    tn = Int32(0)
                    if lane == 0:
                        tn = ptx_atom_add_u32(ctl_base + CTL_TILE * 4, Int32(1))
                    t = G + cute.arch.shuffle_sync(tn, 0)
            _ik_pop()  # sched_main
            if cutlass.const_expr(self.shared_phase):
                go2 = Int32(1)
                while go2 == 1:
                    cute.arch.mbarrier_wait(tempty_mbar + ts, tph)
                    if lane == 0:
                        tile_ids[ts] = t
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(tfull_mbar + ts)
                    ts = ts + 1
                    if ts == TRING:
                        ts = Int32(0)
                        tph = tph ^ 1
                    if t - T_all >= T3:
                        go2 = Int32(0)
                    else:
                        cute.arch.mbarrier_wait(fetch_mbar, fph)
                        fph = fph ^ 1
                        tn3 = Int32(0)
                        if lane == 0:
                            tn3 = ptx_atom_add_u32(ctl_base + CTL_TILE * 4, Int32(1))
                        t = G + cute.arch.shuffle_sync(tn3, 0)
        if warp_idx == 5:
            # ---------------- TMA producer (tiles from the ring)
            gW1 = cute.local_tile(mW1, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
            gW2 = cute.local_tile(mW2, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
            thr_mma = tiled_mma.get_slice(0)
            one = cute.make_layout(1)
            tAsA1, tAgW1 = cpasync.tma_partition(tma_atom_w1, 0, one, cute.group_modes(sA, 0, 3),
                                                 cute.group_modes(thr_mma.partition_A(gW1), 0, 3))
            tAsA2, tAgW2 = cpasync.tma_partition(tma_atom_w2, 0, one, cute.group_modes(sA, 0, 3),
                                                 cute.group_modes(thr_mma.partition_A(gW2), 0, 3))
            sB0 = self._sB_view(0, storage, b_smem_layout_staged)
            sB1 = self._sB_view(1, storage, b_smem_layout_staged)
            sB2 = self._sB_view(2, storage, b_smem_layout_staged)
            tX0s, tX0g = self._tma_b(tma_bx0, mBX0, mma_v0, sB0, 0, one)
            tA0s, tA0g = self._tma_b(tma_ba0, mBA0, mma_v0, sB0, 0, one)
            tX1s, tX1g = self._tma_b(tma_bx1, mBX1, mma_v1, sB1, 1, one)
            tA1s, tA1g = self._tma_b(tma_ba1, mBA1, mma_v1, sB1, 1, one)
            tX2s, tX2g = self._tma_b(tma_bx2, mBX2, mma_v2, sB2, 2, one)
            tA2s, tA2g = self._tma_b(tma_ba2, mBA2, mma_v2, sB2, 2, one)
            w1_sf_base = Int64(w1_sf_ptr.toint())
            w2_sf_base = Int64(w2_sf_ptr.toint())
            bsf_base = Int64(bsf_ptr.toint())
            a2sf_base = Int64(a2sf_ptr.toint())
            stage = Int32(0)
            phase = Int32(1)
            ts = Int32(0)
            tph = Int32(0)
            go = Int32(1)
            _ik_push("tma_main")
            while go == 1:
                _ik_push("tma_twait")
                cute.arch.mbarrier_wait(tfull_mbar + ts, tph)
                _ik_pop()
                t = tile_ids[ts]
                meta = tile_meta[ts]
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(tempty_mbar + ts)
                ts = ts + 1
                if ts == TRING:
                    ts = Int32(0)
                    tph = tph ^ 1
                if t >= T_all:
                    go = Int32(0)
                else:
                    e = meta & 127
                    rowtile = (meta >> 7) & 63
                    chunk = (meta >> 13) & 15
                    nrow = (meta >> 17) & 127
                    is_p2 = ((meta >> 24) & 1) != 0
                    n_sel = Int32(0)
                    if nrow > 16:
                        n_sel = Int32(1)
                    if nrow > 32:
                        n_sel = Int32(2)
                    nkb = Int32(NKB1)
                    eg = emapS[e]
                    blk = eg * RT1 + rowtile
                    sfa_src = w1_sf_base + Int64(eg) * SF1_PER_EXPERT + Int64(rowtile * NKB1) * 512
                    brow = e * CAP + chunk * CH
                    sfb_src = bsf_base + Int64((e * NCH + chunk) * NKB1) * 512
                    tx = self.a_tx_bytes + N_LIST[0] * KB
                    if n_sel == 1:
                        tx = self.a_tx_bytes + N_LIST[1] * KB
                    if n_sel == 2:
                        tx = self.a_tx_bytes + N_LIST[2] * KB
                    if is_p2:
                        nkb = Int32(NKB2)
                        blk = eg * RT2 + rowtile
                        sfa_src = w2_sf_base + Int64(eg) * SF2_PER_EXPERT + Int64(rowtile * NKB2) * 512
                        brow = (cbaseE[e] + chunk) * CH
                        sfb_src = a2sf_base + Int64((cbaseE[e] + chunk) * NKB2) * 512
                        ptx_fence_proxy_async_global()   # (the scheduler acquired the GEMM1 counter)
                    fk = nkb - SCHED_FA
                    if fk < 0:
                        fk = Int32(0)
                    _ik_push("tma_tile", t)
                    for kb in cutlass.range(nkb, unroll=1):
                        if kb == fk:
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(fetch_mbar)
                        _ik_push("tma_ewait")
                        cute.arch.mbarrier_wait(empty_mbar + stage, phase)
                        _ik_pop()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + stage, tx)
                        fb = full_mbar + stage
                        if is_p2:
                            if cutlass.const_expr(WBLOCKS):
                                cute.copy(tma_atom_w2, tAgW2[(None, 0, 0, blk * NKB2 + kb)], tAsA2[(None, stage)],
                                          tma_bar_ptr=fb)
                            else:
                                cute.copy(tma_atom_w2, tAgW2[(None, blk, kb, 0)], tAsA2[(None, stage)],
                                          tma_bar_ptr=fb)
                            if n_sel == 0:
                                cute.copy(tma_ba0, tA0g[(None, brow // N_LIST[0], kb, 0)], tA0s[(None, stage)],
                                          tma_bar_ptr=fb)
                            if n_sel == 1:
                                cute.copy(tma_ba1, tA1g[(None, brow // N_LIST[1], kb, 0)], tA1s[(None, stage)],
                                          tma_bar_ptr=fb)
                            if n_sel == 2:
                                cute.copy(tma_ba2, tA2g[(None, brow // N_LIST[2], kb, 0)], tA2s[(None, stage)],
                                          tma_bar_ptr=fb)
                        else:
                            if cutlass.const_expr(WBLOCKS):
                                cute.copy(tma_atom_w1, tAgW1[(None, 0, 0, blk * NKB1 + kb)], tAsA1[(None, stage)],
                                          tma_bar_ptr=fb)
                            else:
                                cute.copy(tma_atom_w1, tAgW1[(None, blk, kb, 0)], tAsA1[(None, stage)],
                                          tma_bar_ptr=fb)
                            if n_sel == 0:
                                cute.copy(tma_bx0, tX0g[(None, brow // N_LIST[0], kb, 0)], tX0s[(None, stage)],
                                          tma_bar_ptr=fb)
                            if n_sel == 1:
                                cute.copy(tma_bx1, tX1g[(None, brow // N_LIST[1], kb, 0)], tX1s[(None, stage)],
                                          tma_bar_ptr=fb)
                            if n_sel == 2:
                                cute.copy(tma_bx2, tX2g[(None, brow // N_LIST[2], kb, 0)], tX2s[(None, stage)],
                                          tma_bar_ptr=fb)
                        with cute.arch.elect_one():
                            ptx_bulk_g2s(sSFA_base + stage * 512, sfa_src + Int64(kb) * 512, Int32(512),
                                         Int32(fb.toint()))
                            ptx_bulk_g2s(sSFB_base + stage * 512, sfb_src + Int64(kb) * 512, Int32(512),
                                         Int32(fb.toint()))
                        stage = stage + 1
                        if stage == STAGES:
                            stage = Int32(0)
                            phase = phase ^ 1
                    _ik_pop()  # tma_tile
            _ik_pop()  # tma_main
            if cutlass.const_expr(self.shared_phase):
                sA_s = storage.sA.get_tensor(a_s_layout.outer, swizzle=a_s_layout.inner, dtype=cutlass.BFloat16)
                gWS = cute.local_tile(mWSD, cute.slice_((128, CH, SH_KB), (None, 0, None)), (None, None, None))
                tAsAS, tAgWS = cpasync.tma_partition(tma_wsd, 0, one, cute.group_modes(sA_s, 0, 3),
                                                     cute.group_modes(mma_s2.get_slice(0).partition_A(gWS), 0, 3))
                tS0s, tS0g = self._tma_b_s(tma_act0, mACT0, mma_s0, self._sB_view_s(0, storage), 0, one)
                tS1s, tS1g = self._tma_b_s(tma_act1, mACT1, mma_s1, self._sB_view_s(1, storage), 1, one)
                tS2s, tS2g = self._tma_b_s(tma_act2, mACT2, mma_s2, self._sB_view_s(2, storage), 2, one)
                go2 = Int32(1)
                while go2 == 1:
                    cute.arch.mbarrier_wait(tfull_mbar + ts, tph)
                    t = tile_ids[ts]
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(tempty_mbar + ts)
                    ts = ts + 1
                    if ts == TRING:
                        ts = Int32(0)
                        tph = tph ^ 1
                    st = t - T_all
                    if st >= T3:
                        go2 = Int32(0)
                    else:
                        rowtile = st // nchs
                        chunk = st - rowtile * nchs
                        nrow = n_tok - chunk * CH
                        if nrow > CH:
                            nrow = Int32(CH)
                        n_sel = self.nsel(nrow)
                        tx = self.a_stage_bytes + N_LIST[0] * KB
                        if n_sel == 1:
                            tx = self.a_stage_bytes + N_LIST[1] * KB
                        if n_sel == 2:
                            tx = self.a_stage_bytes + N_LIST[2] * KB
                        brow = chunk * CH
                        for kb in cutlass.range(SH_NKB, unroll=1):
                            if kb == max(0, SH_NKB - SCHED_FA):
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive(fetch_mbar)
                            cute.arch.mbarrier_wait(empty_mbar + stage, phase)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + stage, tx)
                            fb = full_mbar + stage
                            cute.copy(tma_wsd, tAgWS[(None, rowtile, kb, 0)], tAsAS[(None, stage)], tma_bar_ptr=fb)
                            if n_sel == 0:
                                cute.copy(tma_act0, tS0g[(None, brow // N_LIST[0], kb, 0)], tS0s[(None, stage)],
                                          tma_bar_ptr=fb)
                            if n_sel == 1:
                                cute.copy(tma_act1, tS1g[(None, brow // N_LIST[1], kb, 0)], tS1s[(None, stage)],
                                          tma_bar_ptr=fb)
                            if n_sel == 2:
                                cute.copy(tma_act2, tS2g[(None, brow // N_LIST[2], kb, 0)], tS2s[(None, stage)],
                                          tma_bar_ptr=fb)
                            stage = stage + 1
                            if stage == STAGES:
                                stage = Int32(0)
                                phase = phase ^ 1

    @cute.jit
    def expert_tables(self, cnt_ptr, lane, cntE, chunksE, baseE, cbaseE, act_list, prefix1, prefix2):
        """The expert tables (warp 0) of the experts with at most SPLIT_ROWS rows (a split call): the others get no
        tiles here. Returns the running totals (rows, chunks, active experts, GEMM1 / GEMM2 tiles)."""
        run_c = Int32(0)
        run_ch = Int32(0)
        run_act = Int32(0)
        run_t1 = Int32(0)
        run_t2 = Int32(0)
        for r in cutlass.range_constexpr((NUM_LOCAL + 31) // 32):
            e = r * 32 + lane
            c = Int32(0)
            if e < NUM_LOCAL:
                c = cute.arch.load(cnt_ptr + e, Int32)
            if c > SPLIT_ROWS:
                c = Int32(0)
            act = Int32(0)
            if c > 0:
                act = Int32(1)
            nch = (c + CH - 1) // CH
            t1 = nch * RT1
            t2 = nch * RT2
            sc = c
            sch = nch
            sa = act
            s1 = t1
            s2 = t2
            for off in cutlass.range_constexpr(5):
                d = 1 << off
                vc = cute.arch.shuffle_sync_up(sc, d, mask_and_clamp=0)
                vh = cute.arch.shuffle_sync_up(sch, d, mask_and_clamp=0)
                va = cute.arch.shuffle_sync_up(sa, d, mask_and_clamp=0)
                v1 = cute.arch.shuffle_sync_up(s1, d, mask_and_clamp=0)
                v2 = cute.arch.shuffle_sync_up(s2, d, mask_and_clamp=0)
                if lane >= d:
                    sc = sc + vc
                    sch = sch + vh
                    sa = sa + va
                    s1 = s1 + v1
                    s2 = s2 + v2
            if e < NUM_LOCAL:
                cntE[e] = c
                chunksE[e] = nch
                baseE[e] = run_c + sc - c
                cbaseE[e] = run_ch + sch - nch
                if c > 0:
                    a = run_act + sa - 1
                    act_list[a] = e
                    prefix1[a] = run_t1 + s1 - t1
                    prefix2[a] = run_t2 + s2 - t2
            run_c = run_c + cute.arch.shuffle_sync(sc, 31)
            run_ch = run_ch + cute.arch.shuffle_sync(sch, 31)
            run_act = run_act + cute.arch.shuffle_sync(sa, 31)
            run_t1 = run_t1 + cute.arch.shuffle_sync(s1, 31)
            run_t2 = run_t2 + cute.arch.shuffle_sync(s2, 31)
        return run_c, run_ch, run_act, run_t1, run_t2

    @cute.jit
    def decode_tile(self, t, n_seg, seg_start, seg_info, prefix1, prefix2, act_list, chunks, lane):
        """Linear tile index -> (is_gemm2, expert id, weight row tile, token chunk). Without interleaving (LAG >= 112)
        the tile order is all GEMM1 tiles (prefix1) then all GEMM2 tiles (prefix2); otherwise the segment table."""
        if cutlass.const_expr(LAG >= NUM_LOCAL):
            T1 = prefix1[n_seg]                 # n_seg holds n_act here
            is_p2 = t >= T1
            tt = t
            if is_p2:
                tt = t - T1
            a = Int32(0)
            if cutlass.const_expr(FAST_DECODE):
                # a = (number of active experts whose tile range starts at or before tt) - 1: prefix[0 .. n_act) is
                # strictly increasing from 0 (only active experts are listed), so this is the binary search's result
                cnt = Int32(0)
                for j in cutlass.range_constexpr((NUM_LOCAL + 31) // 32):
                    i = lane + 32 * j
                    le = Boolean(False)
                    if i < n_seg:
                        pv = prefix1[i]
                        if is_p2:
                            pv = prefix2[i]
                        le = pv <= tt
                    cnt = cnt + Int32(cute.arch.popc(Int32(cute.arch.vote_ballot_sync(le))))
                a = cnt - 1
            else:
                if lane == 0:
                    lo = Int32(0)
                    hi = n_seg
                    for _ in cutlass.range_constexpr(7):
                        mid = (lo + hi) >> 1
                        pv = prefix1[mid]
                        if is_p2:
                            pv = prefix2[mid]
                        if pv <= tt:
                            lo = mid + 1
                        else:
                            hi = mid
                    a = lo - 1
                a = cute.arch.shuffle_sync(a, 0)
            pa = prefix1[a]
            if is_p2:
                pa = prefix2[a]
            local = tt - pa
            e = act_list[a]
            nch = chunks[e]
            rowtile = local // nch
            chunk = local - rowtile * nch
            return is_p2, e, rowtile, chunk
        else:
            sg = Int32(0)
            if lane == 0:
                lo = Int32(0)
                hi = n_seg
                for _ in cutlass.range_constexpr(8):
                    mid = (lo + hi) >> 1
                    if seg_start[mid] <= t:
                        lo = mid + 1
                    else:
                        hi = mid
                sg = lo - 1
            sg = cute.arch.shuffle_sync(sg, 0)
            info = seg_info[sg]
            a = info & 0xFFFF
            is_p2 = (info >> 16) != 0
            local = t - seg_start[sg]
            e = act_list[a]
            nch = chunks[e]
            rowtile = local // nch
            chunk = local - rowtile * nch
            return is_p2, e, rowtile, chunk

    def s2t_partition(self, sSF, tSF):
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        copy_atom_s2t = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(self.cta_group), self.sf_dtype)
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_compact_s2t_)
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t

