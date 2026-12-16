"""Kimi-K3 KDA layer (TP8 rank 0: 12 heads x 128) for the DSPARK target verify, in CuTe-DSL for NVIDIA sm103.

Four kernels per call, all programmatic-dependent-launch (PDL) chained on the caller's stream:

  1. bfa GEMM     F_partial[s] = hidden[., k-split s] @ w_bfa[., k-split s]^T   (tcgen05, split-K, FP32 partials)
  2. qkvg GEMM    P = hidden @ w_qkvg^T                                        (tcgen05 128x128x64, TMA, BF16 out)
  3. core         per (request, head) CTA: sum of the F partials -> f = F_a @ w_fb^T, gates and beta, the short
                  causal conv1d (+ conv_window / conv_state writes), the replay-SSM ring writes, the FP32 gated
                  delta-rule recurrence over the 8 verify steps from the BF16 state (read only), the gated RMSNorm
  4. o_proj GEMM  partial = Y @ w_o^T                                           (tcgen05, BF16 out)
"""
import math
import os

import cuda.bindings.driver as cuda
import torch

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T
from cutlass._mlir.dialects import llvm

HEADS, HEAD_DIM, ROWS = 12, 128, 8
QKV = 3 * HEADS * HEAD_DIM           # 4608
QKVG = 4 * HEADS * HEAD_DIM          # 6144
HID = 7168
FA, BL, BFA_ROWS = 128, 12, 144      # [f_a | b | 4 zero rows]
EPS_NORM = 1e-5
EPS_L2 = 1e-6
LOWER_BOUND = -5.0
SCALE = HEAD_DIM ** -0.5
BFA_SPLITS = 8                       # split-K factor of the bfa GEMM (K = 7168 -> 14 k-tiles of 64 per split)
TILE_M, TILE_K = 128, 64
BFA_TILE = 160                       # N tile of the bfa GEMM (144 rows padded; tcgen05 N must be a multiple of 16)
AUX_N = 160                          # the fused bfa accumulator width (w_bfa's 144 rows padded)
AUX_COPIES = int(os.environ.get("K3_AUX_COPIES", "1"))   # reduce-add targets: CTA n adds into copy n % AUX_COPIES
USE_PDL = os.environ.get("K3_PDL", "1") != "0"   # dev knob: K3_PDL=0 launches without programmatic dependent launch


# ----------------------------------------------------------------------------------------------------------------------
# GEMM: D[M, N] = A[M, K] @ B[N, K]^T, BF16 operands (K-major), FP32 accumulation in TMEM, tcgen05 MMA 128 x tile_n x 16,
# TMA loads (optionally multicast across a cluster), warp specialized (4 epilogue warps, 1 MMA warp, 1 TMA warp),
# TMA store epilogue.  grid = (m_tiles, n_tiles, splits); split z computes k-tiles [z * kps, (z + 1) * kps) and writes
# C rows [z * m_tiles * 128 ...) of a C tensor that stacks the splits along M (C is [splits * m_tiles * 128, N]).
# ----------------------------------------------------------------------------------------------------------------------
class GemmSm100:
    def __init__(self, c_dtype, cluster_mn=(1, 1), tile_n=128, stages=6, epi_stages=2, pdl_wait="before_a",
                 pdl_trigger="early", tile_k=64, prefetch=0, two_cta=False, iket=False, tile_m=TILE_M,
                 epi="tma", counter="none", aux=False, zero_buf=False, aux_swap=False, b2=False, b2_a=False,
                 split_n=False, n_blocks=1, c_reduce=False, sched="grid", epi_alias=False):
        # pdl_wait: "before_a" -- griddepcontrol.wait before the first A load (A is the previous kernel's output);
        #           "tail"     -- A is older than the previous kernel: only wait before exiting, so that this grid's
        #                         completion still implies the previous kernel's (the next kernel waits on us only).
        # pdl_trigger: "early" -- launch_dependents at kernel start; "after_wait" -- only once the previous kernel
        #                         has completed (so a dependent that skips its own wait cannot overtake it).
        self.pdl_wait = pdl_wait
        self.pdl_trigger = pdl_trigger
        self.tile_k = tile_k
        self.prefetch = prefetch          # TMA L2 prefetch distance in k-tiles (0: off)
        self.two_cta = two_cta            # cta_group::2 MMA (256 x tile_n per CTA pair, B halves shared)
        self.iket = iket                  # in-kernel event tracing ranges (profiling only)
        self.c_dtype = c_dtype
        self.acc_dtype = Float32
        self.ab_dtype = cutlass.BFloat16
        self.cta_m = 2 if two_cta else 1
        self.tile_m = tile_m              # rows per CTA (64 or 128)
        self.epi = epi                    # "tma": TMEM -> RMEM -> SMEM -> TMA store; "direct": TMEM -> RMEM -> GMEM
        # counter: "signal" -- each CTA adds 1 to counter[0] once its output is globally visible (a software
        #          dependency for a kernel two launches down the PDL chain); "reset" -- CTA (0,0,0) subtracts
        #          counter_val after its PDL wait; "none".
        self.counter = counter
        # aux: fuse the bfa GEMM: CTA (m, n) also multiplies its A stages with the w_bfa k-tiles k = n (mod n_tiles)
        #      into a second TMEM accumulator (128 x AUX_N) and red.adds it into aux_out[m-tile rows, 0:AUX_N] (FP32,
        #      zeroed beforehand) -- a split-K bfa GEMM spread over every CTA of this kernel at ~2 % extra MMA.
        # zero_buf: after the PDL wait, the CTAs zero `zbuf` (the aux_out of the next call) before triggering.
        self.aux = aux
        self.aux_swap = aux_swap          # swapped orientation: the fused bfa's A operand is the w_bfa tile and its
        #                                   B operand the (pair-shared) token tile; spread over the M (weight) pairs
        self.zero_buf = zero_buf
        # b2: a second B operand (aux_b, same K) serves the n-tiles >= n_main -- w_bfa's 160 rows appended to the 6144
        #     qkvg features, so one GEMM produces [P | F] (FP32 split-K partials) and no bfa kernel is needed
        self.b2 = b2
        # b2_a: the second operand replaces A (not B) for the m-tiles >= m_main -- the swapped orientation's
        #       [w_qkvg ; w_bfa] pair-rows, so one 2-CTA swap GEMM produces [P | F]^T in one wave
        self.b2_a = b2_a
        self.split_n = split_n            # split-K partial z goes to C columns [z * n_tiles * tile_n ...) (not rows)
        # n_blocks: the CTA tile spans n_blocks consecutive n-tiles of tile_n (one B box and one MMA per block per
        #           k-tile, n_blocks accumulators side by side in TMEM): a 2-CTA pair covers all N = n_blocks * tile_n
        #           tokens (> 256) of the swapped GEMM with one A (weight) stream
        self.n_blocks = n_blocks
        # c_reduce: the epilogue reduce-adds (cp.reduce.async.bulk.tensor .add.f32) into C instead of storing, so
        #           split-K partials accumulate in L2 into one zeroed FP32 buffer
        self.c_reduce = c_reduce
        # sched: "grid" -- CTA (x, y, z) = (m-tile [x pair], n-tile, k-split), uniform k_tiles_per_split;
        #        "rows" -- a 1-D grid of 2-CTA pairs: pair-rows < n_main (the main A) are split `splits` ways along K,
        #                  the last pair-row (b2_a: w_bfa) `splits_aux` ways; every pair covers all n_blocks n-tiles
        self.sched = sched
        # epi_alias: the epilogue staging buffers live in the (dead) mainloop stage memory, so every byte of smem is
        #            a pipeline stage and the whole accumulator is staged at once (epi_stages = all subtiles)
        self.epi_alias = epi_alias
        self.cluster_shape_mnk = (cluster_mn[0] * self.cta_m, cluster_mn[1], 1)
        self.mma_tiler_mnk = (tile_m * self.cta_m, tile_n, tile_k)
        self.ab_stages = stages
        self.epi_stages = epi_stages
        self.threads = 192
        self.epilogue_warp_ids = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5

    @cute.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, k_tiles_per_split: Int32, m_tiles: Int32,
                 n_tiles: Int32, splits: Int32, counter: cute.Tensor, counter_val: Int32, aux_b: cute.Tensor,
                 aux_out: cute.Tensor, zbuf: cute.Tensor, stream: cuda.CUstream, splits_aux: Int32 = 1):
        cta_group = tcgen05.CtaGroup.TWO if self.two_cta else tcgen05.CtaGroup.ONE
        op = tcgen05.MmaF16BF16Op(self.ab_dtype, self.acc_dtype, (self.mma_tiler_mnk[0], self.mma_tiler_mnk[1], 16),
                                  cta_group, tcgen05.OperandSource.SMEM,
                                  tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K)
        tiled_mma = cute.make_tiled_mma(op)
        a_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler_mnk, self.ab_dtype, self.ab_stages)
        # n_blocks B boxes per stage: stage s, block j lives at "stage" s * n_blocks + j
        b_smem_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler_mnk, self.ab_dtype,
                                                       self.ab_stages * self.n_blocks)
        c_layout_kind = utils.LayoutEnum.from_tensor(c)
        cta_layout_mnk = cute.make_layout(self.cluster_shape_mnk)
        cta_layout_vmnk = cute.tiled_divide(cta_layout_mnk, (tiled_mma.thr_id,))

        tma_op = cpasync.CopyBulkTensorTileG2SMulticastOp(cta_group)
        a_tma_atom, a_tma_tensor = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op, a, cute.slice_(a_smem_layout, (None, None, None, 0)), self.mma_tiler_mnk, tiled_mma,
            cta_layout_vmnk.shape)
        b_tma_atom, b_tma_tensor = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, b, cute.slice_(b_smem_layout, (None, None, None, 0)), self.mma_tiler_mnk, tiled_mma,
            cta_layout_vmnk.shape)

        cta_tile_shape_mnk = (self.tile_m, self.mma_tiler_mnk[1], self.tile_k)
        epi_tile = utils.compute_epilogue_tile_shape(cta_tile_shape_mnk, self.two_cta, c_layout_kind, self.c_dtype)
        epi_smem_layout_staged = sm100_utils.make_smem_layout_epi(self.c_dtype, c_layout_kind, epi_tile,
                                                                  self.epi_stages)
        epi_smem_layout = cute.slice_(epi_smem_layout_staged, (None, None, 0))
        c_tma_atom, c_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyReduceBulkTensorTileS2GOp() if self.c_reduce else cpasync.CopyBulkTensorTileS2GOp(), c,
            epi_smem_layout, epi_tile)
        tmem_load_atom = sm100_utils.get_tmem_load_op(cta_tile_shape_mnk, c_layout_kind, self.c_dtype, self.acc_dtype,
                                                      epi_tile, self.two_cta)
        # the fused bfa GEMM's own MMA / smem layout / TMA atom (dummies = the main ones when aux is off)
        aux_tiled_mma = tiled_mma
        aux_tma_atom, aux_tma_tensor = b_tma_atom, b_tma_tensor
        aux_smem_layout = b_smem_layout
        aux_epi_tile = epi_tile
        if cutlass.const_expr(self.b2):
            aux_tiled_mma = tiled_mma
            if cutlass.const_expr(self.b2_a):
                aux_smem_layout = a_smem_layout
                aux_tma_atom, aux_tma_tensor = cute.nvgpu.make_tiled_tma_atom_A(
                    tma_op, aux_b, cute.slice_(a_smem_layout, (None, None, None, 0)), self.mma_tiler_mnk, tiled_mma,
                    cta_layout_vmnk.shape)
            else:
                aux_smem_layout = b_smem_layout
                aux_tma_atom, aux_tma_tensor = cute.nvgpu.make_tiled_tma_atom_B(
                    tma_op, aux_b, cute.slice_(b_smem_layout, (None, None, None, 0)), self.mma_tiler_mnk, tiled_mma,
                    cta_layout_vmnk.shape)
            aux_layout_kind = c_layout_kind
            aux_epi_tile = epi_tile
            aux_epi_smem_layout_staged = epi_smem_layout_staged
            aux_red_atom, aux_red_tensor = c_tma_atom, c_tma_tensor
            aux_t2r_atom = tmem_load_atom
        elif cutlass.const_expr(self.aux and self.aux_swap):
            # same MMA / smem layout / TMA atom family as the main A operand, on w_bfa
            aux_tiled_mma = tiled_mma
            aux_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler_mnk, self.ab_dtype, 1)
            aux_tma_atom, aux_tma_tensor = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, aux_b, cute.slice_(aux_smem_layout, (None, None, None, 0)), self.mma_tiler_mnk, tiled_mma,
                cta_layout_vmnk.shape)
            aux_layout_kind = utils.LayoutEnum.from_tensor(aux_out)
            aux_cta_tile = (self.tile_m, self.mma_tiler_mnk[1], self.tile_k)
            aux_epi_tile = utils.compute_epilogue_tile_shape(aux_cta_tile, self.two_cta, aux_layout_kind, Float32)
            aux_epi_smem_layout_staged = sm100_utils.make_smem_layout_epi(Float32, aux_layout_kind, aux_epi_tile, 1)
            aux_red_atom, aux_red_tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyReduceBulkTensorTileS2GOp(), aux_out,
                cute.slice_(aux_epi_smem_layout_staged, (None, None, 0)), aux_epi_tile)
            aux_t2r_atom = sm100_utils.get_tmem_load_op(aux_cta_tile, aux_layout_kind, Float32, Float32,
                                                        aux_epi_tile, self.two_cta)
        elif cutlass.const_expr(self.aux):
            aux_op = tcgen05.MmaF16BF16Op(self.ab_dtype, self.acc_dtype, (TILE_M, AUX_N, 16), tcgen05.CtaGroup.ONE,
                                          tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K,
                                          tcgen05.OperandMajorMode.K)
            aux_tiled_mma = cute.make_tiled_mma(aux_op)
            aux_smem_layout = sm100_utils.make_smem_layout_b(aux_tiled_mma, (TILE_M, AUX_N, self.tile_k),
                                                             self.ab_dtype, 1)
            aux_tma_atom, aux_tma_tensor = cute.nvgpu.make_tiled_tma_atom_B(
                cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), aux_b,
                cute.slice_(aux_smem_layout, (None, None, None, 0)), (TILE_M, AUX_N, self.tile_k), aux_tiled_mma,
                (1, 1, 1, 1))
            aux_layout_kind = utils.LayoutEnum.from_tensor(aux_out)
            aux_epi_tile = utils.compute_epilogue_tile_shape((TILE_M, AUX_N, self.tile_k), False, aux_layout_kind,
                                                             Float32)
            aux_epi_smem_layout_staged = sm100_utils.make_smem_layout_epi(Float32, aux_layout_kind, aux_epi_tile, 1)
            aux_red_atom, aux_red_tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyReduceBulkTensorTileS2GOp(), aux_out,
                cute.slice_(aux_epi_smem_layout_staged, (None, None, 0)), aux_epi_tile)
            aux_t2r_atom = sm100_utils.get_tmem_load_op((TILE_M, AUX_N, self.tile_k), aux_layout_kind, Float32,
                                                        Float32, aux_epi_tile, False)
        else:
            aux_layout_kind = c_layout_kind
            aux_epi_smem_layout_staged = epi_smem_layout_staged
            aux_red_atom, aux_red_tensor = c_tma_atom, c_tma_tensor
            aux_t2r_atom = tmem_load_atom
        self.kernel(tiled_mma, a_tma_atom, a_tma_tensor, b_tma_atom, b_tma_tensor, c_tma_atom, c_tma_tensor,
                    a_smem_layout, b_smem_layout, c_layout_kind, epi_smem_layout_staged, epi_tile, cta_layout_vmnk,
                    k_tiles_per_split, m_tiles, tmem_load_atom, counter, counter_val, aux_tiled_mma, aux_tma_atom,
                    aux_tma_tensor, aux_smem_layout, aux_epi_tile, aux_red_tensor,
                    ((m_tiles - 1) if self.b2_a else (n_tiles - 1)) if self.b2
                    else (m_tiles if self.aux_swap else n_tiles), zbuf, aux_red_atom,
                    aux_epi_smem_layout_staged, aux_layout_kind, aux_t2r_atom, n_tiles, splits, splits_aux).launch(
            grid=(((((m_tiles - 1 + self.cluster_shape_mnk[0] // self.cta_m - 1) // (self.cluster_shape_mnk[0] // self.cta_m))
                     * splits + splits_aux) * self.cluster_shape_mnk[0], 1, 1) if self.sched == "rows"
                  else (m_tiles * self.cta_m, n_tiles, splits)),
            block=[self.threads, 1, 1], cluster=self.cluster_shape_mnk, stream=stream, use_pdl=USE_PDL)

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_atom_a: cute.CopyAtom, mA_mk: cute.Tensor,
               tma_atom_b: cute.CopyAtom, mB_nk: cute.Tensor, tma_atom_c: cute.CopyAtom, mC_mn: cute.Tensor,
               a_smem_layout: cute.ComposedLayout, b_smem_layout: cute.ComposedLayout,
               c_layout_kind: cutlass.Constexpr, epi_smem_layout_staged: cute.ComposedLayout, epi_tile: cute.Tile,
               cta_layout_vmnk: cute.Layout, k_tiles_per_split: Int32, m_tiles: Int32,
               tmem_load_atom: cute.CopyAtom, counter: cute.Tensor, counter_val: Int32,
               aux_tiled_mma: cute.TiledMma, aux_tma_atom: cute.CopyAtom, mAuxB: cute.Tensor,
               aux_smem_layout: cute.ComposedLayout, aux_epi_tile: cute.Tile, mAux: cute.Tensor, aux_period: Int32,
               zbuf: cute.Tensor, aux_red_atom: cute.CopyAtom, aux_epi_smem_layout_staged: cute.ComposedLayout,
               aux_layout_kind: cutlass.Constexpr, aux_t2r_atom: cute.CopyAtom, aux_ntiles: Int32, splits: Int32,
               splits_aux: Int32):
        ab_stages = self.ab_stages
        epi_stages = self.epi_stages
        nb = self.n_blocks

        @cute.struct
        class SharedStorage:
            ab_mbar_ptr: cute.struct.MemRange[cutlass.Int64, ab_stages * 2]
            acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            aux_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            aux_acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buffer: cutlass.Int32

        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        lane_idx_tma = tidx % 32

        if cutlass.const_expr(self.pdl_trigger == "early"):
            # Let the next kernel launch early (its prologue / independent loads overlap this kernel).
            cute.arch.griddepcontrol_launch_dependents()

        cta_rank_in_cluster = cute.arch.block_idx_in_cluster()
        cta_in_cluster_coord_vmnk = cta_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        cta_m = cute.size(cta_layout_vmnk, mode=[0])             # CTAs per MMA tile along M (1, or 2 for cta_group 2)
        v_idx = bidx % cta_m
        m_idx = bidx // cta_m
        k_begin = bidz * k_tiles_per_split
        k_count = k_tiles_per_split
        store_ok = cutlass.Boolean(True)
        if cutlass.const_expr(self.sched == "rows"):
            # 1-D grid of clusters of cm pairs (cm = cluster_mn[0]; the pairs of a cluster share the token tile by TMA
            # multicast, so they take cm consecutive pair-rows and the same k range): cluster q < G * splits ->
            # (row group q // splits, split q % splits) of the main A, G = ceil(n_main / cm); the rest -> the last
            # pair-row (m = n_main, b2_a: w_bfa) in splits_aux splits, its cm - 1 partner pairs recompute the same
            # tile and do not store (store_ok).  k_tiles_per_split = ALL k-tiles here.
            cm = cute.size(cta_layout_vmnk, mode=[1])
            pair = bidx // cta_m
            q = pair // cm
            pi = pair % cm
            n_main_rows = m_tiles - 1
            G = (n_main_rows + cm - 1) // cm
            s_cnt = splits
            sp = q % splits
            m_idx = (q // splits) * cm + pi
            if q >= G * splits:
                m_idx = n_main_rows
                sp = q - G * splits
                s_cnt = splits_aux
                store_ok = pi == 0
            k_begin = (k_tiles_per_split * sp) // s_cnt
            k_count = (k_tiles_per_split * (sp + 1)) // s_cnt - k_begin
        is_leader_cta = v_idx == 0
        mma_coord_vmnk = (v_idx, m_idx, bidy, None)
        mma_coord_mnk = (m_idx, bidy, None)
        if cutlass.const_expr(self.sched == "rows"):
            c_coord_mn = (m_idx, bidy, None)                       # the splits reduce-add into the same tile
        elif cutlass.const_expr(self.split_n):
            c_coord_mn = (m_idx, bidz * aux_ntiles + bidy, None)
        else:
            c_coord_mn = (bidz * m_tiles + m_idx, bidy, None)

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = smem.allocate_tensor(self.ab_dtype, a_smem_layout.outer, 128, a_smem_layout.inner)
        sB = smem.allocate_tensor(self.ab_dtype, b_smem_layout.outer, 128, b_smem_layout.inner)
        if cutlass.const_expr(self.epi_alias):
            # staged over the A/B stage region: only touched after the accumulator barrier, when every stage is dead
            sC = cute.make_tensor(cute.recast_ptr(sA.iterator, epi_smem_layout_staged.inner, dtype=self.c_dtype),
                                  epi_smem_layout_staged.outer)
        else:
            sC = smem.allocate_tensor(self.c_dtype, epi_smem_layout_staged.outer, 128, epi_smem_layout_staged.inner)
        if cutlass.const_expr(self.aux):
            sAuxB = smem.allocate_tensor(self.ab_dtype, aux_smem_layout.outer, 128, aux_smem_layout.inner)
            # the FP32 staging of the aux drain reuses the aux B stage: by then its last MMA has completed
            sAuxC = cute.make_tensor(cute.recast_ptr(sAuxB.iterator, aux_epi_smem_layout_staged.inner, dtype=Float32),
                                     aux_epi_smem_layout_staged.outer)

        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_c)
            if cutlass.const_expr(self.b2):
                cpasync.prefetch_descriptor(aux_tma_atom)

        num_mcast_participants = cute.size(cta_layout_vmnk, mode=[1]) + cute.size(cta_layout_vmnk, mode=[2]) - 1
        tma_mcast_mask_a = cpasync.create_tma_multicast_mask(cta_layout_vmnk, cta_in_cluster_coord_vmnk, mcast_mode=2)
        tma_mcast_mask_b = cpasync.create_tma_multicast_mask(cta_layout_vmnk, cta_in_cluster_coord_vmnk, mcast_mode=1)

        gA = cute.local_tile(mA_mk, self.mma_tiler_mnk, mma_coord_mnk, proj=(1, None, 1))      # (bM, bK, RestK)
        thr_mma = tiled_mma.get_slice(mma_coord_vmnk[0])
        tCgA = thr_mma.partition_A(gA)
        # the n-blocks of this CTA tile: block j is n-tile bidy * nb + j (nb = 1: just bidy)
        tCgB_blk = []
        tCgC_blk = []
        for j in cutlass.range_constexpr(nb):
            gB_j = cute.local_tile(mB_nk, self.mma_tiler_mnk, (m_idx, bidy * nb + j, None), proj=(None, 1, 1))
            gC_j = cute.local_tile(mC_mn, self.mma_tiler_mnk, (c_coord_mn[0], c_coord_mn[1] * nb + j, None),
                                   proj=(1, 1, None))                                      # (bN, bK, RestK) / (bM, bN)
            tCgB_blk.append(thr_mma.partition_B(gB_j))
            tCgC_blk.append(thr_mma.partition_C(gC_j))
        tCgB = tCgB_blk[0]
        tCgC = tCgC_blk[0]
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler_mnk[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)

        epilogue_sync_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=128)
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * 5)
        tmem = utils.TmemAllocator(storage.tmem_holding_buffer, barrier_for_retrieve=tmem_alloc_barrier,
                                   allocator_warp_id=self.epilogue_warp_ids[0], is_two_cta=self.two_cta,
                                   two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar)

        if cutlass.const_expr(self.b2 and self.b2_a):
            n_main = aux_period                                         # m-tiles (pairs) served by the main A
            use_b2 = m_idx >= n_main
            gA2 = cute.local_tile(mAuxB, self.mma_tiler_mnk, (m_idx - n_main, bidy, None), proj=(1, None, 1))
            tCgA2 = thr_mma.partition_A(gA2)
            tA2sA, tA2gA = cpasync.tma_partition(aux_tma_atom, cta_in_cluster_coord_vmnk[2],
                                                 cute.make_layout(cute.size(cta_layout_vmnk, mode=[2])),
                                                 cute.group_modes(sA, 0, 3), cute.group_modes(tCgA2, 0, 3))
        elif cutlass.const_expr(self.b2):
            n_main = aux_period                                         # n-tiles served by the main B
            use_b2 = bidy >= n_main
            gB2 = cute.local_tile(mAuxB, self.mma_tiler_mnk, (m_idx, bidy - n_main, None), proj=(None, 1, 1))
            tCgB2 = thr_mma.partition_B(gB2)
            tB2sB, tB2gB = cpasync.tma_partition(aux_tma_atom, cta_in_cluster_coord_vmnk[1],
                                                 cute.make_layout(cute.size(cta_layout_vmnk, mode=[1])),
                                                 cute.group_modes(sB, 0, 3), cute.group_modes(tCgB2, 0, 3))
        tAsA, tAgA = cpasync.tma_partition(tma_atom_a, cta_in_cluster_coord_vmnk[2],
                                           cute.make_layout(cute.size(cta_layout_vmnk, mode=[2])),
                                           cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3))
        tBsB, tBgB = cpasync.tma_partition(tma_atom_b, cta_in_cluster_coord_vmnk[1],
                                           cute.make_layout(cute.size(cta_layout_vmnk, mode=[1])),
                                           cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3))
        tBgB_blk = [tBgB]
        for j in cutlass.range_constexpr(1, nb):
            tBgB_blk.append(cpasync.tma_partition(tma_atom_b, cta_in_cluster_coord_vmnk[1],
                                                  cute.make_layout(cute.size(cta_layout_vmnk, mode=[1])),
                                                  cute.group_modes(sB, 0, 3), cute.group_modes(tCgB_blk[j], 0, 3))[1])
        tCgC_epi_blk = []
        tCgC_tma_blk = []
        for j in cutlass.range_constexpr(nb):
            tCgC_epi_j = cute.flat_divide(tCgC_blk[j][((None, None), 0, 0)], epi_tile)       # (EPI_M, EPI_N, M, N)
            tCsC, tCgC_tma_j = cpasync.tma_partition(tma_atom_c, 0, cute.make_layout(1), cute.group_modes(sC, 0, 2),
                                                     cute.group_modes(tCgC_epi_j, 0, 2))
            tCgC_epi_blk.append(tCgC_epi_j)
            tCgC_tma_blk.append(tCgC_tma_j)
        tCgC_epi = tCgC_epi_blk[0]
        tCgC_tma = tCgC_tma_blk[0]

        num_tma_copy_bytes = (cute.size_in_bytes(self.ab_dtype, cute.select(a_smem_layout, mode=[0, 1, 2]))
                              + nb * cute.size_in_bytes(self.ab_dtype, cute.select(b_smem_layout, mode=[0, 1, 2]))
                              ) * cta_m
        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar_ptr.data_ptr(), num_stages=ab_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=num_mcast_participants),
            tx_count=num_tma_copy_bytes, cta_layout_vmnk=cta_layout_vmnk).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar_ptr.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=cta_m * len(self.epilogue_warp_ids)),
            cta_layout_vmnk=cta_layout_vmnk).make_participants()
        if cutlass.const_expr(self.aux and self.aux_swap):
            n_idx = m_idx                  # the aux k-tiles are spread over the weight pairs: k == m (mod pairs)
            # the fused bfa GEMM: aux A = w_bfa rows [256 v .. ) (pair-row 0 of mAuxB), aux B = the shared token tile
            gAuxA = cute.local_tile(mAuxB, self.mma_tiler_mnk, (0, bidy, None), proj=(1, None, 1))
            gAuxC = cute.local_tile(mAux, self.mma_tiler_mnk, (0, (m_idx % AUX_COPIES) * aux_ntiles + bidy, None),
                                    proj=(1, 1, None))
            tAuxgA = thr_mma.partition_A(gAuxA)
            gAux = thr_mma.partition_C(gAuxC)[((None, None), 0, 0)]                         # this CTA's (128, tn)
            tAuxrA = tiled_mma.make_fragment_A(sAuxB)
            tAuxrB = tCrB
            aux_acc_fake = tCtAcc_fake
            tAuxsB, tAuxgB_tma = cpasync.tma_partition(aux_tma_atom, cta_in_cluster_coord_vmnk[2],
                                                       cute.make_layout(cute.size(cta_layout_vmnk, mode=[2])),
                                                       cute.group_modes(sAuxB, 0, 3), cute.group_modes(tAuxgA, 0, 3))
            aux_bytes = cute.size_in_bytes(self.ab_dtype, cute.select(aux_smem_layout, mode=[0, 1, 2])) * cta_m
            aux_producer, aux_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.aux_mbar_ptr.data_ptr(), num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=num_mcast_participants),
                tx_count=aux_bytes, cta_layout_vmnk=cta_layout_vmnk).make_participants()
            aux_mcast = tma_mcast_mask_a
        elif cutlass.const_expr(self.aux):
            n_idx = bidy
            # the fused bfa GEMM: CTA (m, n) handles k-tiles k == n (mod aux_period) of hidden @ w_bfa^T
            gAuxB = cute.local_tile(mAuxB, (TILE_M, AUX_N, self.tile_k), (m_idx, 0, None), proj=(None, 1, 1))
            gAux = cute.local_tile(mAux, (TILE_M, AUX_N), ((bidy % AUX_COPIES) * m_tiles + m_idx, 0))   # (128, AUX_N)
            thr_aux = aux_tiled_mma.get_slice(0)
            tAuxgB = thr_aux.partition_B(gAuxB)
            tAuxrA = aux_tiled_mma.make_fragment_A(sA)
            tAuxrB = aux_tiled_mma.make_fragment_B(sAuxB)
            aux_acc_fake = aux_tiled_mma.make_fragment_C(aux_tiled_mma.partition_shape_C((TILE_M, AUX_N)))
            tAuxsB, tAuxgB_tma = cpasync.tma_partition(aux_tma_atom, 0, cute.make_layout(1),
                                                       cute.group_modes(sAuxB, 0, 3), cute.group_modes(tAuxgB, 0, 3))
            aux_bytes = cute.size_in_bytes(self.ab_dtype, cute.select(aux_smem_layout, mode=[0, 1, 2]))
            aux_producer, aux_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.aux_mbar_ptr.data_ptr(), num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
                tx_count=aux_bytes, cta_layout_vmnk=cta_layout_vmnk).make_participants()
            aux_mcast = None
        if cutlass.const_expr(self.aux):
            aux_acc_producer, aux_acc_consumer = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.aux_acc_mbar_ptr.data_ptr(), num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread,
                                                         size=cta_m * len(self.epilogue_warp_ids)),
                cta_layout_vmnk=cta_layout_vmnk).make_participants()
            # this CTA's aux k-tiles (k == n_idx mod period) are processed FIRST so that the aux drain overlaps
            # the rest of the mainloop; n_aux of them
            n_aux = (k_tiles_per_split - 1 - n_idx) // aux_period + 1

        if warp_idx == self.tma_warp_id:
            pf = self.prefetch
            # B (weights) never depends on the previous kernel: stream the first stages before the PDL wait.
            if cutlass.const_expr(pf > 0 and self.sched != "rows"):
                for s in cutlass.range_constexpr(ab_stages + pf):
                    cute.prefetch(tma_atom_b, tBgB[(None, k_begin + s)])
            if cutlass.const_expr(pf > 0 and self.sched == "rows"):
                # the weights (A) are inputs: warm L2 with the first ab_stages + pf k-tiles before anything else
                for s in cutlass.range_constexpr(ab_stages + pf):
                    if use_b2:
                        cute.prefetch(aux_tma_atom, tA2gA[(None, k_begin + s)])
                    else:
                        cute.prefetch(tma_atom_a, tAgA[(None, k_begin + s)])
            if cutlass.const_expr(self.pdl_wait == "before_b"):
                cute.arch.griddepcontrol_wait()           # B is the previous kernel's output (swapped o_proj)
            handles = []
            kks = []
            if cutlass.const_expr(self.aux):
                p_plain_k = Int32(0)              # next non-aux k-tile (the aux k's n_idx, n_idx + period, ... are skipped)
                p_next_skip = n_idx
            for s in cutlass.range_constexpr(ab_stages):
                handle = ab_producer.acquire_and_advance()
                if cutlass.const_expr(self.aux):
                    if p_plain_k == p_next_skip:
                        p_plain_k = p_plain_k + 1
                        p_next_skip = p_next_skip + aux_period
                    kk = k_begin + p_plain_k
                    p_plain_k = p_plain_k + 1
                else:
                    kk = k_begin + s
                kks.append(kk)
                if cutlass.const_expr(self.b2 and not self.b2_a):
                    if use_b2:
                        cute.copy(aux_tma_atom, tB2gB[(None, kk)], tB2sB[(None, handle.index)],
                                  tma_bar_ptr=handle.barrier, mcast_mask=tma_mcast_mask_b)
                    else:
                        cute.copy(tma_atom_b, tBgB[(None, kk)], tBsB[(None, handle.index)],
                                  tma_bar_ptr=handle.barrier, mcast_mask=tma_mcast_mask_b)
                else:
                    for j in cutlass.range_constexpr(nb):
                        cute.copy(tma_atom_b, tBgB_blk[j][(None, kk)], tBsB[(None, handle.index * nb + j)],
                                  tma_bar_ptr=handle.barrier, mcast_mask=tma_mcast_mask_b)
                handles.append(handle)
            if cutlass.const_expr(self.pdl_wait == "before_a"):
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.pdl_trigger == "after_wait"):
                cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(self.counter == "reset"):
                if bidx == 0 and bidy == 0 and bidz == 0:
                    with cute.arch.elect_one():
                        cute.arch.atomic_add(counter.iterator, Int32(0) - counter_val, sem="acq_rel", scope="gpu")
            if cutlass.const_expr(pf > 0 and self.sched != "rows"):
                for s in cutlass.range_constexpr(ab_stages + pf):
                    cute.prefetch(tma_atom_a, tAgA[(None, k_begin + s)])
            for s in cutlass.range_constexpr(ab_stages):
                if cutlass.const_expr(self.b2 and self.b2_a):
                    if use_b2:
                        cute.copy(aux_tma_atom, tA2gA[(None, kks[s])], tA2sA[(None, handles[s].index)],
                                  tma_bar_ptr=handles[s].barrier, mcast_mask=tma_mcast_mask_a)
                    else:
                        cute.copy(tma_atom_a, tAgA[(None, kks[s])], tAsA[(None, handles[s].index)],
                                  tma_bar_ptr=handles[s].barrier, mcast_mask=tma_mcast_mask_a)
                else:
                    cute.copy(tma_atom_a, tAgA[(None, kks[s])], tAsA[(None, handles[s].index)],
                              tma_bar_ptr=handles[s].barrier, mcast_mask=tma_mcast_mask_a)
            if cutlass.const_expr(self.aux):
                p_aux_cd = Int32(0)               # positions until the next aux position (every ab_stages)
                p_aux_done = Int32(0)
            for k_tile in range(ab_stages, k_count):
                if cutlass.const_expr(self.iket):
                    cute.experimental.iket.range_push("tma_acquire")
                handle = ab_producer.acquire_and_advance()
                if cutlass.const_expr(self.iket):
                    cute.experimental.iket.range_pop()
                if cutlass.const_expr(self.aux):
                    p_is_aux = (p_aux_cd == 0) & (p_aux_done < n_aux)
                    if p_is_aux:
                        kk = k_begin + n_idx + p_aux_done * aux_period
                        p_aux_done = p_aux_done + 1
                        p_aux_cd = Int32(ab_stages - 1)
                    else:
                        if p_plain_k == p_next_skip:
                            p_plain_k = p_plain_k + 1
                            p_next_skip = p_next_skip + aux_period
                        kk = k_begin + p_plain_k
                        p_plain_k = p_plain_k + 1
                        p_aux_cd = p_aux_cd - 1
                else:
                    kk = k_begin + k_tile
                if cutlass.const_expr(self.b2 and self.b2_a):
                    if use_b2:
                        cute.copy(aux_tma_atom, tA2gA[(None, kk)], tA2sA[(None, handle.index)],
                                  tma_bar_ptr=handle.barrier, mcast_mask=tma_mcast_mask_a)
                    else:
                        cute.copy(tma_atom_a, tAgA[(None, kk)], tAsA[(None, handle.index)],
                                  tma_bar_ptr=handle.barrier, mcast_mask=tma_mcast_mask_a)
                else:
                    cute.copy(tma_atom_a, tAgA[(None, kk)], tAsA[(None, handle.index)],
                              tma_bar_ptr=handle.barrier, mcast_mask=tma_mcast_mask_a)
                if cutlass.const_expr(self.b2 and not self.b2_a):
                    if use_b2:
                        cute.copy(aux_tma_atom, tB2gB[(None, kk)], tB2sB[(None, handle.index)],
                                  tma_bar_ptr=handle.barrier, mcast_mask=tma_mcast_mask_b)
                    else:
                        cute.copy(tma_atom_b, tBgB[(None, kk)], tBsB[(None, handle.index)],
                                  tma_bar_ptr=handle.barrier, mcast_mask=tma_mcast_mask_b)
                else:
                    for j in cutlass.range_constexpr(nb):
                        cute.copy(tma_atom_b, tBgB_blk[j][(None, kk)], tBsB[(None, handle.index * nb + j)],
                                  tma_bar_ptr=handle.barrier, mcast_mask=tma_mcast_mask_b)
                if cutlass.const_expr(self.aux):
                    if p_is_aux:
                        if cutlass.const_expr(self.iket):
                            cute.experimental.iket.range_push("aux_acq")
                        ah = aux_producer.acquire_and_advance()
                        if cutlass.const_expr(self.iket):
                            cute.experimental.iket.range_pop()
                        if cutlass.const_expr(self.aux_swap):
                            cute.copy(aux_tma_atom, tAuxgB_tma[(None, kk)], tAuxsB[(None, ah.index)],
                                      tma_bar_ptr=ah.barrier, mcast_mask=aux_mcast)
                        else:
                            cute.copy(aux_tma_atom, tAuxgB_tma[(None, kk)], tAuxsB[(None, ah.index)],
                                      tma_bar_ptr=ah.barrier)
                if cutlass.const_expr(pf > 0 and self.sched == "rows"):
                    if k_tile + pf < k_count:
                        if use_b2:
                            cute.prefetch(aux_tma_atom, tA2gA[(None, k_begin + k_tile + pf)])
                        else:
                            cute.prefetch(tma_atom_a, tAgA[(None, k_begin + k_tile + pf)])
                elif cutlass.const_expr(pf > 0):
                    if k_tile + pf < k_count:
                        cute.prefetch(tma_atom_a, tAgA[(None, k_begin + k_tile + pf)])
                        cute.prefetch(tma_atom_b, tBgB[(None, k_begin + k_tile + pf)])
            ab_producer.tail()
            if cutlass.const_expr(self.aux):
                aux_producer.tail()
            if cutlass.const_expr(self.pdl_wait == "tail"):
                cute.arch.griddepcontrol_wait()

        elif warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            tCtAcc_blk = []
            for j in cutlass.range_constexpr(nb):
                tCtAcc_blk.append(cute.make_tensor(tmem_ptr + j * self.mma_tiler_mnk[1], tCtAcc_fake.layout))
            if cutlass.const_expr(self.aux):
                tAuxAcc = cute.make_tensor(tmem_ptr + self.mma_tiler_mnk[1], aux_acc_fake.layout)
                aux_count = Int32(0)
                m_aux_cd = Int32(ab_stages)       # the first aux position is ab_stages (same sequence as the producer)
            if is_leader_cta:
                acc_empty = acc_producer.acquire_and_advance()
                if cutlass.const_expr(self.aux):
                    aux_acc_empty = aux_acc_producer.acquire_and_advance()
                for k_tile in range(k_count):
                    if cutlass.const_expr(self.iket):
                        cute.experimental.iket.range_push("mma_wait")
                    handle = ab_consumer.wait_and_advance()
                    if cutlass.const_expr(self.iket):
                        cute.experimental.iket.range_pop()
                        cute.experimental.iket.range_push("mma_issue")
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                    tile_crd = (None, None, None, handle.index)
                    for j in cutlass.range_constexpr(nb):
                        cute.gemm(tiled_mma, tCtAcc_blk[j], tCrA[tile_crd],
                                  tCrB[(None, None, None, handle.index * nb + j)], tCtAcc_blk[j])
                    if cutlass.const_expr(self.aux):                       # (aux sets its own ACCUMULATE field)
                        m_is_aux = (m_aux_cd == 0) & (aux_count < n_aux)
                        m_aux_cd = Int32(ab_stages - 1) if m_is_aux else m_aux_cd - 1
                        if m_is_aux:
                            if cutlass.const_expr(self.iket):
                                cute.experimental.iket.range_push("aux_wait")
                            ah = aux_consumer.wait_and_advance()
                            if cutlass.const_expr(self.iket):
                                cute.experimental.iket.range_pop()
                                cute.experimental.iket.range_push("aux_mma")
                            aux_tiled_mma.set(tcgen05.Field.ACCUMULATE, aux_count != 0)
                            if cutlass.const_expr(self.aux_swap):
                                cute.gemm(aux_tiled_mma, tAuxAcc, tAuxrA[(None, None, None, ah.index)],
                                          tAuxrB[tile_crd], tAuxAcc)
                            else:
                                cute.gemm(aux_tiled_mma, tAuxAcc, tAuxrA[tile_crd],
                                          tAuxrB[(None, None, None, ah.index)], tAuxAcc)
                            ah.release()
                            aux_count = aux_count + 1
                            if aux_count == n_aux:
                                aux_acc_empty.commit()
                            if cutlass.const_expr(self.iket):
                                cute.experimental.iket.range_pop()
                    handle.release()
                    if cutlass.const_expr(self.iket):
                        cute.experimental.iket.range_pop()
                acc_empty.commit()

        elif warp_idx < self.mma_warp_id:
            tmem_cols = self.mma_tiler_mnk[1] * nb + (AUX_N if self.aux else 0)
            tmem.allocate(max(32, 1 << (tmem_cols - 1).bit_length()))              # power of two >= the columns
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            if cutlass.const_expr(self.zero_buf):
                # zero the next call's reduce-add target (the previous kernel, which read it, is complete after our
                # PDL wait; the next call's GEMM reduce-adds only after its own wait, i.e. after we completed).  The
                # 128 epilogue threads do it while the mainloop runs: 16-float vectors, the CTAs split the buffer.
                cute.arch.griddepcontrol_wait()
                gdx, gdy, gdz = cute.arch.grid_dim()
                n_ctas = gdx * gdy * gdz
                cta_id = bidx + gdx * (bidy + gdy * bidz)
                zero16 = cute.make_rmem_tensor((16,), Float32)
                for e in cutlass.range_constexpr(16):
                    zero16[e] = Float32(0.0)
                if cutlass.const_expr(cute.rank(zbuf) == 2):
                    # a (rows, cols) slab with cols a multiple of 16 (the F / beta columns of the reduce-add buffer)
                    vpr = cute.size(zbuf, mode=[1]) // 16
                    n_vec = cute.size(zbuf, mode=[0]) * vpr
                    per_cta = (n_vec + n_ctas - 1) // n_ctas
                    for v in range(tidx, per_cta, 128):
                        vec = cta_id * per_cta + v
                        if vec < n_vec:
                            cute.autovec_copy(zero16, cute.make_tensor(
                                zbuf.iterator + (vec // vpr) * cute.size(zbuf.stride, mode=[0]) + (vec % vpr) * 16,
                                cute.make_layout((16,))))
                else:
                    n_vec = cute.size(zbuf) // 16
                    per_cta = (n_vec + n_ctas - 1) // n_ctas
                    for v in range(tidx, per_cta, 128):
                        vec = cta_id * per_cta + v
                        if vec < n_vec:
                            cute.autovec_copy(zero16, cute.make_tensor(zbuf.iterator + vec * 16,
                                                                       cute.make_layout((16,))))
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            tCtAcc_blk = []
            for j in cutlass.range_constexpr(nb):
                tCtAcc_blk.append(cute.make_tensor(tmem_ptr + j * self.mma_tiler_mnk[1], tCtAcc_fake.layout))

            epilogue_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=epi_stages, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=128))
            if cutlass.const_expr(self.aux):
                # drain the fused-bfa accumulator while the mainloop is still running:
                # TMEM -> RMEM -> SMEM -> TMA reduce-add (cp.reduce.async.bulk.tensor .add.f32) into mAux
                tAuxAcc = cute.make_tensor(tmem_ptr + self.mma_tiler_mnk[1], aux_acc_fake.layout)
                if cutlass.const_expr(self.iket):
                    cute.experimental.iket.range_push("aux_accwait")
                aux_acc_consumer.wait_and_advance()
                if cutlass.const_expr(self.iket):
                    cute.experimental.iket.range_pop()
                    cute.experimental.iket.range_push("aux_drain")
                aux_store_pipe = pipeline.PipelineTmaStore.create(
                    num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=128))
                tAuxAcc_epi = cute.flat_divide(tAuxAcc[((None, None), 0, 0)], aux_epi_tile)
                gAux_epi = cute.flat_divide(gAux, aux_epi_tile)
                aux_tiled_t2r = tcgen05.make_tmem_copy(aux_t2r_atom, tAuxAcc_epi[(None, None, 0, 0)])
                aux_thr_t2r = aux_tiled_t2r.get_slice(tidx)
                tAR_tAux = aux_thr_t2r.partition_S(tAuxAcc_epi)
                tAR_gAux = aux_thr_t2r.partition_D(gAux_epi)
                tAR_rAux = cute.make_rmem_tensor(tAR_gAux[(None, None, None, 0, 0)].shape, Float32)
                tAR_tAux = cute.group_modes(tAR_tAux, 3, cute.rank(tAR_tAux))
                aux_r2s_atom = sm100_utils.get_smem_store_op(aux_layout_kind, Float32, Float32, aux_tiled_t2r)
                aux_tiled_r2s = cute.make_tiled_copy_D(aux_r2s_atom, aux_tiled_t2r)
                aux_thr_r2s = aux_tiled_r2s.get_slice(tidx)
                tARS_sAux = aux_thr_r2s.partition_D(sAuxC)
                tARS_rAux = aux_tiled_r2s.retile(tAR_rAux)
                tAuxsC, tAuxgC = cpasync.tma_partition(aux_red_atom, 0, cute.make_layout(1),
                                                       cute.group_modes(sAuxC, 0, 2), cute.group_modes(gAux_epi, 0, 2))
                tAuxgC_grouped = cute.group_modes(tAuxgC, 1, cute.rank(tAuxgC))
                n_aux_sub = cute.size(tAR_tAux.shape, mode=[3])
                for sub in cutlass.range(n_aux_sub):
                    cute.copy(aux_tiled_t2r, tAR_tAux[(None, None, None, sub)], tAR_rAux)
                    cute.copy(aux_tiled_r2s, tARS_rAux, tARS_sAux[(None, None, None, 0)])
                    cute.arch.fence_view_async_shared()
                    epilogue_sync_barrier.arrive_and_wait()
                    if warp_idx == self.epilogue_warp_ids[0]:
                        cute.copy(aux_red_atom, tAuxsC[(None, 0)], tAuxgC_grouped[(None, sub)])
                        aux_store_pipe.producer_commit()
                        aux_store_pipe.producer_acquire()
                    epilogue_sync_barrier.arrive_and_wait()
                aux_store_pipe.producer_tail()
                if cutlass.const_expr(self.iket):
                    cute.experimental.iket.range_pop()
            if cutlass.const_expr(self.iket):
                cute.experimental.iket.range_push("acc_wait")
            acc_consumer.wait_and_advance()
            if cutlass.const_expr(self.pdl_wait == "tail" and self.c_reduce):
                cute.arch.griddepcontrol_wait()           # the previous kernel zeroed the reduce-add target
            if cutlass.const_expr(self.iket):
                cute.experimental.iket.range_pop()
                cute.experimental.iket.range_push("epilogue")

            copy_atom_t2r = tmem_load_atom
            tCtAcc_epi = cute.flat_divide(tCtAcc[((None, None), 0, 0)], epi_tile)
            tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tCtAcc_epi[(None, None, 0, 0)])
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
            tTR_tAcc = thr_copy_t2r.partition_S(tCtAcc_epi)
            tTR_gC = thr_copy_t2r.partition_D(tCgC_epi)
            tTR_rAcc = cute.make_rmem_tensor(tTR_gC[(None, None, None, 0, 0)].shape, self.acc_dtype)
            tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

            subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
            if cutlass.const_expr(self.epi == "direct"):
                # registers straight to global memory; with the 32x32b TMEM load each epilogue thread owns one row
                # (row tidx of the tile), so rows past M are skipped by a per-thread predicate
                tTR_gC_grouped = cute.group_modes(tTR_gC, 3, cute.rank(tTR_gC))
                tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
                row_ok = c_coord_mn[0] * self.tile_m + tidx < cute.size(mC_mn, mode=[0])
                for subtile_idx in cutlass.range(subtile_cnt):
                    cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc)
                    tTR_rC.store(tTR_rAcc.load().to(self.c_dtype))
                    if row_ok:
                        cute.autovec_copy(tTR_rC, tTR_gC_grouped[(None, None, None, subtile_idx)])
            else:
                copy_atom_r2s = sm100_utils.get_smem_store_op(c_layout_kind, self.c_dtype, self.acc_dtype,
                                                              tiled_copy_t2r)
                tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
                thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
                tRS_sC = thr_copy_r2s.partition_D(sC)
                tRS_rAcc = tiled_copy_r2s.retile(tTR_rAcc)
                tRS_rC = cute.make_rmem_tensor(tRS_rAcc.shape, self.c_dtype)
                for j in cutlass.range_constexpr(nb):
                    # n-block j: accumulator j (TMEM columns [j * tile_n, ...)) -> C tile j
                    if cutlass.const_expr(j == 0):
                        tTR_tAcc_j = tTR_tAcc
                        tCgC_grouped = cute.group_modes(tCgC_tma, 1, cute.rank(tCgC_tma))
                    else:
                        tCtAcc_epi_j = cute.flat_divide(tCtAcc_blk[j][((None, None), 0, 0)], epi_tile)
                        pS_j = thr_copy_t2r.partition_S(tCtAcc_epi_j)
                        tTR_tAcc_j = cute.group_modes(pS_j, 3, cute.rank(pS_j))
                        tCgC_grouped = cute.group_modes(tCgC_tma_blk[j], 1, cute.rank(tCgC_tma_blk[j]))
                    for subtile_idx in cutlass.range(subtile_cnt):
                        cute.copy(tiled_copy_t2r, tTR_tAcc_j[(None, None, None, subtile_idx)], tTR_rAcc)
                        c_buffer = (j * subtile_cnt + subtile_idx) % epi_stages
                        tRS_rC.store(tRS_rAcc.load().to(self.c_dtype))
                        cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
                        cute.arch.fence_view_async_shared()
                        epilogue_sync_barrier.arrive_and_wait()
                        if warp_idx == self.epilogue_warp_ids[0]:
                            if store_ok:
                                cute.copy(tma_atom_c, tCsC[(None, c_buffer)], tCgC_grouped[(None, subtile_idx)])
                            epilogue_pipeline.producer_commit()
                            epilogue_pipeline.producer_acquire()
                        epilogue_sync_barrier.arrive_and_wait()
                epilogue_pipeline.producer_tail()
            if cutlass.const_expr(self.iket):
                cute.experimental.iket.range_pop()
            if cutlass.const_expr(self.counter == "signal"):
                # the tile is complete and globally visible -> count it (release); the consumer acquires
                if warp_idx == self.epilogue_warp_ids[0]:
                    cute.arch.cp_async_bulk_wait_group(0)
                    cute.arch.fence_proxy("async.global")
                    cute.arch.fence_acq_rel_gpu()
                    cute.arch.sync_warp()
                    if tidx == 0:
                        cute.arch.atomic_add(counter.iterator, Int32(1), sem="release", scope="gpu")
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


# ----------------------------------------------------------------------------------------------------------------------
# Full-N swapped split-K GEMM over all 148 SMs:  [P | F]^T = [w_qkvg ; w_bfa] @ hidden^T  (FP32 partials reduce-added)
#
# 2-CTA MMA pairs over the weight rows (M = 256 per pair, the MMA A operand), every pair covers ALL N tokens as nb
# n-blocks of tile_n (nb MMAs per k-tile share one A stage; nb accumulators side by side in TMEM).  1-D grid of pairs:
# pair p < splits_aux -> the w_bfa pair-row (144 rows, TMA zero-fills the rest), K split p of splits_aux; the others ->
# main pair-row (p - splits_aux) // splits, K split (p - splits_aux) % splits.  With splits = 3 and splits_aux = 2:
# 2 x (2 + 72) = 148 CTAs, one per SM.  The bfa pairs do 1.5x the k-tiles of the others and come FIRST in the grid so
# that they are the first CTAs to land on the SMs the previous kernel (o_proj, 112-135 CTAs) leaves free: under PDL
# they start inside the o_proj's shadow and still finish with the main pairs.
# A (weights, from HBM, ~3 us latency under load) and B (hidden, L2-resident) have separate smem rings so that most of
# the bytes in flight serve the weight stream: a_stages x 16 KB and b_stages x nb x (tile_n / 2 x 128 B).
# ----------------------------------------------------------------------------------------------------------------------
class GemmFullN:
    """Full-width split-K projection with a PDL wait before reading the normalized input.

    The producer depends on the preceding attention-residual aggregation. The
    epilogue also waits before reducing into scratch cleared by the prior call.
    """

    def __init__(self, tile_n, nb, a_stages, b_stages, tile_k=64, iket=False, prefetch=0, l2warm=0, aux_fused=False,
                 n_main=QKVG // 256, c_reduce=True, aux_early=False, evict_first=False, aux_stages=1,
                 pdl_trigger_early=False, aux_drain_ring=False, defer_sync=False, f_epi=False, f_defer=False,
                 f_umma=False, pf_early=0, pf_duty=8, pf_chunk=6, pf_skip=0, pf_b=False, cs_stage=False,
                 pre_a=False):
        self.cs_stage = cs_stage and f_epi
        # pre_a: the producer issues the A (weight) lead stages before griddepcontrol.wait -- only hidden (B) is the
        #        previous kernel's output -- so the weight ring fills in the previous kernel's tail
        self.pre_a = pre_a
        self.pf_early = pf_early
        self.pf_duty = pf_duty
        self.pf_chunk = pf_chunk
        self.pf_skip = pf_skip      # the first pf_skip pairs (the early arrivals themselves) are not prefetched
        self.pf_b = pf_b            # ... and the duty CTAs also warm all of hidden (the B operand) in L2
        # c_reduce: the splits reduce-add (TMA .add.f32) into one zeroed buffer; else every split TMA-stores its FP32
        #           partial into its own slab of C (the token dimension stacks the splits: tile (sp, j) at column
        #           tile sp * nb + j) and the consumer sums the splits
        self.c_reduce = c_reduce
        # f_epi: the epilogue warps (idle during the mainloop) compute f = bf16(F_a) @ w_fb^T for one (head, 32-row
        #        block) per CTA once every CTA's early aux drain has landed in P32R (an FP32 counter in P32R's last
        #        F / beta column: release-add after the bulk group completes, acquire-poll), and write bf16 f into
        #        fbuf for the core -- which then needs no w_fb slice and loads its recurrent state at kernel start.
        #        Needs aux_fused + aux_early + c_reduce.  Relies on all CTAs of the grid being co-resident (144 CTAs,
        #        one per SM, nothing else running on the device), as the whole PDL chain already does.
        self.f_epi = f_epi
        self.f_umma = f_epi and f_umma
        assert not self.f_umma or aux_stages >= 2
        assert not f_epi or (aux_fused and aux_early and c_reduce)
        # f_defer: the f block's HMMAs run after the main accumulator barrier (idle tensor pipe) instead of during the
        #          mainloop; the staged operands (aux ring, registers) must survive until then: the epilogue staging
        #          slots must not reach into the aux ring (checked in __init__)
        self.f_defer = f_defer and f_epi and not self.f_umma
        self.tile_n = tile_n
        self.nb = nb
        self.a_stages = a_stages
        self.b_stages = b_stages
        self.tile_k = tile_k
        self.iket = iket
        # aux_fused: no dedicated w_bfa pairs; the (n-block, k-tile) units of the w_bfa pair-row are spread over the
        #            n_main x splits main pairs: pair (row r, split s) computes the units (j = r // G, k with
        #            k_local % G == r % G), G = n_main // nb, with the w_bfa k-tile in a 1-stage aux A ring and the
        #            token block j already in its B stage, into an extra TMEM accumulator (drained with the others).
        #            Every pair then does k_count + ~k_count / G MMA k-tiles: balanced, 2 x n_main x splits CTAs.
        self.aux_fused = aux_fused
        self.n_main = n_main
        assert not aux_fused or n_main % nb == 0
        # aux_early: the aux k-tiles come FIRST in the pair's k order, the aux accumulator is committed to its own
        #            barrier after the last of them, and the epilogue warps drain it (through a dedicated 16 KB
        #            staging slot: the rings are live) while the mainloop continues; only the main blocks' drain
        #            stays exposed after the mainloop
        self.aux_early = aux_early and aux_fused
        self.aux_stages = aux_stages      # depth of the w_bfa k-tile ring (2 lets consecutive aux k-tiles overlap)
        self.pdl_trigger_early = pdl_trigger_early
        # aux_drain_ring: the early aux block is staged through the (dead) aux A ring instead of a dedicated 16 KB
        #                 slot: after the aux accumulator's UMMA barrier every aux MMA has consumed the ring and no
        #                 further aux load is issued, so its first 16 KB are free -> one more A stage
        self.aux_drain_ring = aux_drain_ring and aux_early
        # defer_sync: the 4-5 pipelines skip their own init fence + cluster barrier; one fence + cluster barrier
        #             after the last creation covers them all (saves ~3-4 cluster round trips at kernel start)
        self.defer_sync = defer_sync
        # evict_first: the weight (A) TMA loads carry an L2::evict_first policy (streamed once; keeps the re-read
        #              hidden rows resident) -- the opposite of retention
        self.evict_first = evict_first
        self.prefetch = prefetch
        # l2warm (= unroll factor U): the 4 epilogue warps (idle during the mainloop) pull this CTA's weight rows
        #         into L2 with ld.global.relaxed.L2::128B loads, U independent loads in flight per thread (one 4-byte
        #         load per 128 B row segment, k ascending from a_stages on), so the TMA weight loads find their lines
        #         in L2.  Not an L2 retention policy: nothing survives the call.
        self.l2warm = l2warm
        self.c_dtype = Float32
        self.acc_dtype = Float32
        self.ab_dtype = cutlass.BFloat16
        self.cta_m = 2
        self.tile_m = TILE_M
        self.cluster_shape_mnk = (2, 1, 1)
        self.mma_tiler_mnk = (256, tile_n, tile_k)
        self.threads = 192
        self.epilogue_warp_ids = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5

    @cute.jit
    def __call__(self, a: cute.Tensor, a2: cute.Tensor, b: cute.Tensor, c: cute.Tensor, k_total: Int32,
                 n_main: Int32, splits: Int32, splits_aux: Int32, stream: cuda.CUstream, fbuf_bf: cute.Tensor,
                 w_fb32: cute.Tensor, mP: cute.Tensor, n_rows: Int32, f_target: Int32, ctr: cute.Tensor,
                 cache_idx: cute.Tensor, conv_state: cute.Tensor, cs_stage: cute.Tensor):
        # fbuf_bf: f as BF16 [rows, 1536] (f_epi); w_fb32: w_fb as bf16 pairs [1536, 64]; mP: P32R as [N, 6304]
        # FP32 (F_a in columns QKVG .. QKVG + 127, the counter at column QKVG + 159); f_target: CTAs to wait for
        # cache_idx [bs], conv_state [S, 3, 4608], cs_stage [bs, 3, 4608]: the conv-state staging (cs_stage)
        op = tcgen05.MmaF16BF16Op(self.ab_dtype, self.acc_dtype, (256, self.tile_n, 16), tcgen05.CtaGroup.TWO,
                                  tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K)
        tiled_mma = cute.make_tiled_mma(op)
        a_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler_mnk, self.ab_dtype, self.a_stages)
        b_smem_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler_mnk, self.ab_dtype,
                                                       self.b_stages * self.nb)
        c_layout_kind = utils.LayoutEnum.from_tensor(c)
        cta_layout_mnk = cute.make_layout(self.cluster_shape_mnk)
        cta_layout_vmnk = cute.tiled_divide(cta_layout_mnk, (tiled_mma.thr_id,))
        tma_op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
        a_tma_atom, a_tma_tensor = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op, a, cute.slice_(a_smem_layout, (None, None, None, 0)), self.mma_tiler_mnk, tiled_mma,
            cta_layout_vmnk.shape)
        a2_tma_atom, a2_tma_tensor = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op, a2, cute.slice_(a_smem_layout, (None, None, None, 0)), self.mma_tiler_mnk, tiled_mma,
            cta_layout_vmnk.shape)
        b_tma_atom, b_tma_tensor = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, b, cute.slice_(b_smem_layout, (None, None, None, 0)), self.mma_tiler_mnk, tiled_mma,
            cta_layout_vmnk.shape)
        aux_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler_mnk, self.ab_dtype,
                                                         self.aux_stages)
        cta_tile_shape_mnk = (self.tile_m, self.tile_n, self.tile_k)
        epi_tile = utils.compute_epilogue_tile_shape(cta_tile_shape_mnk, True, c_layout_kind, self.c_dtype)
        # 128 x 32 FP32 subtiles (16 KB) per CTA, staged in the (dead) ring memory: as many slots as the rings hold
        n_sub = (self.nb + (1 if (self.aux_fused and not self.aux_early) else 0)) * self.tile_n // 32
        ring_bytes = (self.a_stages * self.tile_m * self.tile_k * 2
                      + self.b_stages * self.nb * (self.tile_n // 2) * self.tile_k * 2
                      + (self.aux_stages * self.tile_m * self.tile_k * 2 if self.aux_fused else 0))
        n_slots = min(n_sub, ring_bytes // (self.tile_m * 32 * 4))
        if self.f_defer:
            ab_bytes = (self.a_stages * self.tile_m * self.tile_k * 2
                        + self.b_stages * self.nb * (self.tile_n // 2) * self.tile_k * 2)
            assert n_slots * self.tile_m * 32 * 4 <= ab_bytes, "f_defer: the epilogue staging would overwrite the aux ring"
        epi_smem_layout_staged = sm100_utils.make_smem_layout_epi(self.c_dtype, c_layout_kind, epi_tile, n_slots)
        epi_smem_layout_1 = sm100_utils.make_smem_layout_epi(self.c_dtype, c_layout_kind, epi_tile, 1)
        epi_smem_layout = cute.slice_(epi_smem_layout_staged, (None, None, 0))
        c_tma_atom, c_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyReduceBulkTensorTileS2GOp() if self.c_reduce else cpasync.CopyBulkTensorTileS2GOp(), c,
            epi_smem_layout, epi_tile)
        tmem_load_atom = sm100_utils.get_tmem_load_op(cta_tile_shape_mnk, c_layout_kind, self.c_dtype, self.acc_dtype,
                                                      epi_tile, True)
        self.kernel(tiled_mma, a_tma_atom, a_tma_tensor, a2_tma_atom, a2_tma_tensor, b_tma_atom, b_tma_tensor,
                    c_tma_atom, c_tma_tensor, a_smem_layout, b_smem_layout, c_layout_kind, epi_smem_layout_staged,
                    epi_tile, cta_layout_vmnk, tmem_load_atom, k_total, n_main, splits, splits_aux, a, a2, b,
                    aux_smem_layout, epi_smem_layout_1, fbuf_bf, w_fb32, mP, n_rows, f_target, ctr, cache_idx,
                    conv_state, cs_stage).launch(
            grid=((n_main * splits * 2) if self.aux_fused else ((n_main * splits + splits_aux) * 2), 1, 1),
            block=[self.threads, 1, 1], cluster=(2, 1, 1), stream=stream, use_pdl=USE_PDL)

    @cute.jit
    def _f_umma(self, auxiliary, tmem_ptr, completion, input_ready, weights, projection, output, n_rows,
                block_index, thread_index, barrier, counter, target):
        """Reuse the drained auxiliary ring and allocated TMEM for the gate GEMM."""
        token_block = block_index // 24
        channel_block = block_index % 24
        if token_block * 64 < n_rows:
            matrix = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(
                cutlass.BFloat16, Float32, (128, 64, 16), tcgen05.CtaGroup.TWO,
                tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K))
            weight_layout = sm100_utils.make_smem_layout_a(matrix, (128, 64, 128), cutlass.BFloat16, 1)
            input_layout = sm100_utils.make_smem_layout_b(matrix, (128, 64, 128), cutlass.BFloat16, 1)
            weight_pointer = cute.recast_ptr(auxiliary.iterator + 8192, weight_layout.inner, dtype=cutlass.BFloat16)
            input_pointer = cute.recast_ptr(auxiliary.iterator, input_layout.inner, dtype=cutlass.BFloat16)
            shared_weights = cute.make_tensor(weight_pointer, weight_layout.outer)
            shared_inputs = cute.make_tensor(input_pointer, input_layout.outer)
            physical_weight_layout = cute.make_composed_layout(weight_layout.inner, 0,
                cute.make_layout((64, (64, 2)), stride=(128, (2, 8192))))
            input_rows = cute.make_tensor(input_pointer,
                cute.make_layout((32, (64, 2)), stride=(64, (1, 2048))))
            if cutlass.const_expr(self.iket):
                cute.experimental.iket.range_push("f_umma_weights")
            weight_base = weights.iterator.toint()
            for chunk in cutlass.range_constexpr(8):
                offset = thread_index * 8 + chunk * 1024
                local_row = offset // 128
                column = offset % 128
                global_offset = ((channel_block * 64 + local_row) * 128 + column) * 2
                shared_offset = physical_weight_layout((local_row, column))
                destination = weight_pointer.toint() + shared_offset
                _cp_async_16(weight_base + cutlass.Int64(global_offset), destination)
            cute.arch.cp_async_commit_group()
            if cutlass.const_expr(self.iket):
                cute.experimental.iket.range_pop()
                cute.experimental.iket.range_push("f_wait")
            if thread_index == 0:
                _spin_until_ge_f32(cutlass.Int64(counter.toint()), target.to(Float32))
            barrier.arrive_and_wait()
            if cutlass.const_expr(self.iket):
                cute.experimental.iket.range_pop()
                cute.experimental.iket.range_push("f_umma_inputs")
            loaded = cute.make_rmem_tensor((8, 4), Float32)
            for chunk in cutlass.range_constexpr(8):
                offset = thread_index * 4 + chunk * 512
                local_row = offset // 128
                column = offset % 128
                global_row = cutlass.min(token_block * 64 + (block_index % 2) * 32 + local_row, n_rows - 1)
                address = projection.iterator.toint() + cutlass.Int64(
                    (global_row * (QKVG + BFA_TILE) + QKVG + column) * 4)
                first, second, third, fourth = _ld_cg_v4_f32(address)
                loaded[chunk, 0] = first
                loaded[chunk, 1] = second
                loaded[chunk, 2] = third
                loaded[chunk, 3] = fourth
            for chunk in cutlass.range_constexpr(8):
                offset = thread_index * 4 + chunk * 512
                local_row = offset // 128
                column = offset % 128
                for element in cutlass.range_constexpr(4):
                    input_rows[(local_row, column + element)] = loaded[chunk, element].to(cutlass.BFloat16)
            cute.arch.cp_async_wait_group(0)
            cute.arch.fence_view_async_shared()
            barrier.arrive_and_wait()
            if thread_index == 0:
                cute.arch.mbarrier_arrive(input_ready)
                cute.arch.mbarrier_arrive(input_ready, peer_cta_rank_in_cluster=1 - block_index % 2)
            cute.arch.mbarrier_wait(input_ready, 0)
            if cutlass.const_expr(self.iket):
                cute.experimental.iket.range_pop()
                cute.experimental.iket.range_push("f_umma_compute")
            accumulator = matrix.make_fragment_C(matrix.partition_shape_C((128, 64)))
            accumulator = cute.make_tensor(tmem_ptr + self.nb * self.tile_n, accumulator.layout)
            weight_fragment = matrix.make_fragment_A(shared_weights)
            input_fragment = matrix.make_fragment_B(shared_inputs)
            if thread_index < 32 and block_index % 2 == 0:
                matrix.set(tcgen05.Field.ACCUMULATE, False)
                cute.gemm(matrix, accumulator, weight_fragment[(None, None, None, 0)],
                          input_fragment[(None, None, None, 0)], accumulator)
                with cute.arch.elect_one():
                    tcgen05.commit(completion, mask=3, cta_group=tcgen05.CtaGroup.TWO)
            cute.arch.mbarrier_wait(completion, 0)
            if cutlass.const_expr(self.iket):
                cute.experimental.iket.range_pop()
                cute.experimental.iket.range_push("f_umma_store")
            output_view = cute.make_tensor(output.iterator,
                cute.make_layout((1536, n_rows), stride=(1, 1536)))
            output_tile = cute.local_tile(output_view, (128, 64), (channel_block // 2, token_block))
            output_fragment = matrix.get_slice(block_index % 2).partition_C(output_tile)
            coordinates = cute.make_identity_tensor((1536, n_rows))
            coordinate_tile = cute.local_tile(coordinates, (128, 64), (channel_block // 2, token_block))
            coordinate_fragment = matrix.get_slice(block_index % 2).partition_C(coordinate_tile)
            load_atom = sm100_utils.get_tmem_load_op(
                (64, 64, 128), utils.LayoutEnum.COL_MAJOR, cutlass.BFloat16, Float32, (64, 64), True)
            tiled_load = tcgen05.make_tmem_copy(load_atom, accumulator)
            thread_load = tiled_load.get_slice(thread_index)
            source = thread_load.partition_S(accumulator)
            destination = thread_load.partition_D(output_fragment)
            locations = thread_load.partition_D(coordinate_fragment)
            values = cute.make_rmem_tensor(destination.shape, Float32)
            cute.copy(tiled_load, source, values)
            for element in cutlass.range_constexpr(cute.size(values)):
                if locations[element][1] < n_rows:
                    destination[element] = values[element].to(cutlass.BFloat16)
            barrier.arrive_and_wait()
            if cutlass.const_expr(self.iket):
                cute.experimental.iket.range_pop()

    @cute.jit
    def _f_hmma(self, sFa, bfr, fb32, r0, wrow, eg, et, n_rows):
        """The f block's 256 HMMAs (per CTA): fragments from the staged bf16 F_a block and the w_fb registers, bf16
        pairs of f stored to fb32 [n_rows, 768]."""
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_push("f_mma")
        for mt in cutlass.range_constexpr(2):
            afr = cute.make_rmem_tensor((8, 4), Int32)
            for ks in cutlass.range_constexpr(8):
                afr[ks, 0] = sFa[(mt * 16 + eg, 16 * et + 2 * ks)]
                afr[ks, 1] = sFa[(mt * 16 + eg + 8, 16 * et + 2 * ks)]
                afr[ks, 2] = sFa[(mt * 16 + eg, 16 * et + 2 * ks + 1)]
                afr[ks, 3] = sFa[(mt * 16 + eg + 8, 16 * et + 2 * ks + 1)]
            for nt in cutlass.range_constexpr(4):
                c0 = Float32(0.0)
                c1 = Float32(0.0)
                c2 = Float32(0.0)
                c3 = Float32(0.0)
                for ks in cutlass.range_constexpr(8):
                    c0, c1, c2, c3 = _mma_bf16_16x8x16(afr[ks, 0], afr[ks, 1], afr[ks, 2], afr[ks, 3],
                                                       bfr[nt, ks, 0], bfr[nt, ks, 1], c0, c1, c2, c3)
                ro = r0 + mt * 16 + eg
                colp = (wrow + nt * 8 + 2 * et) // 2          # bf16 pair column of f
                if ro < n_rows:
                    fb32[(ro, colp)] = _cvt_bf16x2(c0, c1)
                if ro + 8 < n_rows:
                    fb32[(ro + 8, colp)] = _cvt_bf16x2(c2, c3)
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_atom_a: cute.CopyAtom, mA_mk: cute.Tensor,
               tma_atom_a2: cute.CopyAtom, mA2_mk: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_nk: cute.Tensor,
               tma_atom_c: cute.CopyAtom, mC_mn: cute.Tensor, a_smem_layout: cute.ComposedLayout,
               b_smem_layout: cute.ComposedLayout, c_layout_kind: cutlass.Constexpr,
               epi_smem_layout_staged: cute.ComposedLayout, epi_tile: cute.Tile, cta_layout_vmnk: cute.Layout,
               tmem_load_atom: cute.CopyAtom, k_total: Int32, n_main: Int32, splits: Int32, splits_aux: Int32,
               a_raw: cute.Tensor, a2_raw: cute.Tensor, b_raw: cute.Tensor, aux_smem_layout: cute.ComposedLayout,
               epi_smem_layout_1: cute.ComposedLayout, fbuf_bf: cute.Tensor, w_fb32: cute.Tensor, mP: cute.Tensor,
               n_rows: Int32, f_target: Int32, ctr: cute.Tensor, cache_idx: cute.Tensor, conv_state: cute.Tensor,
               cs_stage: cute.Tensor):
        a_stages = self.a_stages
        b_stages = self.b_stages
        nb = self.nb
        lead = max(0, a_stages - b_stages)  # the A stream runs this many k-tiles ahead of the B stream ...
        lead_b = max(0, b_stages - a_stages)  # ... or the B stream ahead of A when the B ring is the deeper one
        aux_fused = self.aux_fused
        aux_early = self.aux_early
        G = self.n_main // nb               # aux unit groups: pair r handles n-block r // G, k_local % G == r % G

        @cute.struct
        class SharedStorage:
            a_mbar_ptr: cute.struct.MemRange[cutlass.Int64, a_stages * 2]
            b_mbar_ptr: cute.struct.MemRange[cutlass.Int64, b_stages * 2]
            aux_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * 2]
            acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            aux_acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buffer: cutlass.Int32

        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.pdl_trigger_early):
            # let the core launch as soon as SMs free up (it reads our output only after its griddepcontrol.wait)
            cute.arch.griddepcontrol_launch_dependents()

        cta_rank_in_cluster = cute.arch.block_idx_in_cluster()
        cta_in_cluster_coord_vmnk = cta_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        v_idx = bidx % 2
        pair = bidx // 2
        is_leader_cta = v_idx == 0
        # the pair's weight row and K range
        if cutlass.const_expr(aux_fused):
            use_aux = cutlass.Boolean(False)
            m_idx = pair // splits
            sp = pair % splits
            s_cnt = splits
        else:
            use_aux = pair < splits_aux
            m_idx = n_main
            sp = pair
            s_cnt = splits_aux
            if not use_aux:
                m_idx = (pair - splits_aux) // splits
                sp = (pair - splits_aux) % splits
                s_cnt = splits
        k_begin = (k_total * sp) // s_cnt
        k_count = (k_total * (sp + 1)) // s_cnt - k_begin
        j_aux = m_idx // G                  # (aux_fused) this pair's w_bfa n-block and k phase
        phase = m_idx % G
        has_aux = phase < k_count
        n_aux = Int32(0)
        if has_aux:
            n_aux = (k_count - 1 - phase) // G + 1
        c_blk0 = Int32(0) if self.c_reduce else sp * nb       # the split's slab of C (stores) or the one target

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        f_completion = smem.allocate(cutlass.Int64, byte_alignment=8)
        f_input_ready = smem.allocate(cutlass.Int64, byte_alignment=8)
        pf_order_ptr = smem.allocate(cutlass.Int32, byte_alignment=8)
        if cutlass.const_expr(self.f_umma):
            if tidx == 0:
                cute.arch.mbarrier_init(f_completion, 1)
                cute.arch.mbarrier_init(f_input_ready, 2)
        sA = smem.allocate_tensor(self.ab_dtype, a_smem_layout.outer, 1024, a_smem_layout.inner)
        sB = smem.allocate_tensor(self.ab_dtype, b_smem_layout.outer, 1024, b_smem_layout.inner)
        if cutlass.const_expr(aux_fused):
            sAux = smem.allocate_tensor(self.ab_dtype, aux_smem_layout.outer, 1024, aux_smem_layout.inner)
        else:
            sAux = sA
        if cutlass.const_expr(aux_early and self.aux_drain_ring):
            sAuxC = cute.make_tensor(cute.recast_ptr(sAux.iterator, epi_smem_layout_1.inner, dtype=self.c_dtype),
                                     epi_smem_layout_1.outer)
        elif cutlass.const_expr(aux_early):
            sAuxC = smem.allocate_tensor(self.c_dtype, epi_smem_layout_1.outer, 1024, epi_smem_layout_1.inner)
        # the epilogue staging aliases the rings (dead once the accumulator is complete)
        sC = cute.make_tensor(cute.recast_ptr(sA.iterator, epi_smem_layout_staged.inner, dtype=self.c_dtype),
                              epi_smem_layout_staged.outer)

        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_a2)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_c)

        num_mcast_participants = cute.size(cta_layout_vmnk, mode=[1]) + cute.size(cta_layout_vmnk, mode=[2]) - 1
        tma_mcast_mask_a = cpasync.create_tma_multicast_mask(cta_layout_vmnk, cta_in_cluster_coord_vmnk, mcast_mode=2)
        tma_mcast_mask_b = cpasync.create_tma_multicast_mask(cta_layout_vmnk, cta_in_cluster_coord_vmnk, mcast_mode=1)

        thr_mma = tiled_mma.get_slice(v_idx)
        gA = cute.local_tile(mA_mk, self.mma_tiler_mnk, (m_idx, 0, None), proj=(1, None, 1))      # (bM, bK, RestK)
        gA2 = cute.local_tile(mA2_mk, self.mma_tiler_mnk, (0, 0, None), proj=(1, None, 1))
        tCgA = thr_mma.partition_A(gA)
        tCgA2 = thr_mma.partition_A(gA2)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler_mnk[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        tAsA, tAgA = cpasync.tma_partition(tma_atom_a, cta_in_cluster_coord_vmnk[2],
                                           cute.make_layout(cute.size(cta_layout_vmnk, mode=[2])),
                                           cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3))
        tA2sA, tA2gA = cpasync.tma_partition(tma_atom_a2, cta_in_cluster_coord_vmnk[2],
                                             cute.make_layout(cute.size(cta_layout_vmnk, mode=[2])),
                                             cute.group_modes(sAux, 0, 3), cute.group_modes(tCgA2, 0, 3))
        tAuxrA = tiled_mma.make_fragment_A(sAux)
        gC_aux = cute.local_tile(mC_mn, self.mma_tiler_mnk, (n_main, c_blk0 + j_aux, None), proj=(1, 1, None))
        tCgC_aux = thr_mma.partition_C(gC_aux)
        tBgB_blk = []
        tCgC_blk = []
        for j in cutlass.range_constexpr(nb):
            gB_j = cute.local_tile(mB_nk, self.mma_tiler_mnk, (0, j, None), proj=(None, 1, 1))   # (bN, bK, RestK)
            tBsB, tBgB_j = cpasync.tma_partition(tma_atom_b, cta_in_cluster_coord_vmnk[1],
                                                 cute.make_layout(cute.size(cta_layout_vmnk, mode=[1])),
                                                 cute.group_modes(sB, 0, 3),
                                                 cute.group_modes(thr_mma.partition_B(gB_j), 0, 3))
            tBgB_blk.append(tBgB_j)
            gC_j = cute.local_tile(mC_mn, self.mma_tiler_mnk, (m_idx, c_blk0 + j, None), proj=(1, 1, None))  # (bM, bN)
            tCgC_blk.append(thr_mma.partition_C(gC_j))

        epilogue_sync_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=128)
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * 5)
        tmem = utils.TmemAllocator(storage.tmem_holding_buffer, barrier_for_retrieve=tmem_alloc_barrier,
                                   allocator_warp_id=self.epilogue_warp_ids[0], is_two_cta=True,
                                   two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar)

        a_bytes = cute.size_in_bytes(self.ab_dtype, cute.select(a_smem_layout, mode=[0, 1, 2])) * 2
        b_bytes = nb * cute.size_in_bytes(self.ab_dtype, cute.select(b_smem_layout, mode=[0, 1, 2])) * 2
        ds = self.defer_sync
        a_producer, a_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.a_mbar_ptr.data_ptr(), num_stages=a_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=num_mcast_participants),
            tx_count=a_bytes, cta_layout_vmnk=cta_layout_vmnk, defer_sync=ds).make_participants()
        b_producer, b_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.b_mbar_ptr.data_ptr(), num_stages=b_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=num_mcast_participants),
            tx_count=b_bytes, cta_layout_vmnk=cta_layout_vmnk, defer_sync=ds).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar_ptr.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=2 * len(self.epilogue_warp_ids)),
            cta_layout_vmnk=cta_layout_vmnk, defer_sync=ds).make_participants()
        if cutlass.const_expr(aux_fused):
            aux_producer, aux_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.aux_mbar_ptr.data_ptr(), num_stages=self.aux_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=num_mcast_participants),
                tx_count=a_bytes, cta_layout_vmnk=cta_layout_vmnk, defer_sync=ds).make_participants()
        if cutlass.const_expr(aux_early):
            aux_acc_producer, aux_acc_consumer = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.aux_acc_mbar_ptr.data_ptr(), num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread,
                                                         size=2 * len(self.epilogue_warp_ids)),
                cta_layout_vmnk=cta_layout_vmnk, defer_sync=ds).make_participants()
        if cutlass.const_expr(ds):
            cute.arch.mbarrier_init_fence()
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

        # the pair's k order: with aux_early the n_aux aux k-tiles (phase, phase + G, ...) take the even positions
        # 0, 2, .. 2 n_aux - 2 (spaced so the 2-deep aux ring never throttles the producer's initial fill), the plain
        # k-tiles the other positions ascending; otherwise ascending (the aux k-tiles in place).  Stateless:
        # position i -> (k, is_aux); G is a compile-time constant (block b of G k-tiles holds G - 1 plain k's and
        # the aux one at offset phase).
        Gm1 = max(1, G - 1)

        if warp_idx == self.tma_warp_id:
            if cutlass.const_expr(not self.pre_a):
                cute.arch.griddepcontrol_wait()
            policy = Int64(0)
            if cutlass.const_expr(self.evict_first):
                policy = Int64(llvm.inline_asm(T.i64(), [], "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
                                               "=l", has_side_effects=False, is_align_stack=False,
                                               asm_dialect=llvm.AsmDialect.AD_ATT))
            pf = self.prefetch
            ia = Int32(0)                         # the A stream position
            ib = Int32(0)                         # the B stream position
            if cutlass.const_expr(pf > 0):
                for s in cutlass.range_constexpr(pf):
                    if s < k_count:
                        if use_aux:
                            cute.prefetch(tma_atom_a2, tA2gA[(None, k_begin + s)])
                        else:
                            cute.prefetch(tma_atom_a, tAgA[(None, k_begin + s)])
            if cutlass.const_expr(lead > 0):
                for s in cutlass.range_constexpr(lead):
                    if s < k_count:
                        ka = Int32(0)
                        is_aux_a = cutlass.Boolean(False)
                        if cutlass.const_expr(aux_early):
                            is_aux_a = (ia < 2 * n_aux) & ((ia & 1) == 0)
                            ka = phase + (ia >> 1) * G
                            if not is_aux_a:
                                jj = (ia >> 1) if ia < 2 * n_aux else ia - n_aux
                                bb = jj // Gm1
                                oo = jj - bb * Gm1
                                ka = bb * G + oo
                                if oo >= phase and bb * G + phase < k_count:
                                    ka = ka + 1
                        else:
                            ka = ia
                            is_aux_a = cutlass.Boolean(False)
                            if cutlass.const_expr(aux_fused):
                                is_aux_a = (ia % G) == phase
                        ia = ia + 1
                        ah = a_producer.acquire_and_advance()
                        if use_aux:
                            cute.copy(tma_atom_a2, tA2gA[(None, k_begin + ka)], tA2sA[(None, ah.index)],
                                      tma_bar_ptr=ah.barrier, mcast_mask=tma_mcast_mask_a)
                        elif cutlass.const_expr(self.evict_first):
                            cute.copy(tma_atom_a, tAgA[(None, k_begin + ka)], tAsA[(None, ah.index)],
                                      tma_bar_ptr=ah.barrier, mcast_mask=tma_mcast_mask_a, cache_policy=policy)
                        else:
                            cute.copy(tma_atom_a, tAgA[(None, k_begin + ka)], tAsA[(None, ah.index)],
                                      tma_bar_ptr=ah.barrier, mcast_mask=tma_mcast_mask_a)
            if cutlass.const_expr(self.pre_a):
                cute.arch.griddepcontrol_wait()           # hidden (B) is the previous kernel's output
            if cutlass.const_expr(lead_b > 0):
                for s in cutlass.range_constexpr(lead_b):
                    if s < k_count:
                        kb = Int32(0)
                        is_aux_b = cutlass.Boolean(False)
                        if cutlass.const_expr(aux_early):
                            is_aux_b = (ib < 2 * n_aux) & ((ib & 1) == 0)
                            kb = phase + (ib >> 1) * G
                            if not is_aux_b:
                                jj = (ib >> 1) if ib < 2 * n_aux else ib - n_aux
                                bb = jj // Gm1
                                oo = jj - bb * Gm1
                                kb = bb * G + oo
                                if oo >= phase and bb * G + phase < k_count:
                                    kb = kb + 1
                        else:
                            kb = ib
                            is_aux_b = cutlass.Boolean(False)
                            if cutlass.const_expr(aux_fused):
                                is_aux_b = (ib % G) == phase
                        ib = ib + 1
                        bh = b_producer.acquire_and_advance()
                        for j in cutlass.range_constexpr(nb):
                            cute.copy(tma_atom_b, tBgB_blk[j][(None, k_begin + kb)], tBsB[(None, bh.index * nb + j)],
                                      tma_bar_ptr=bh.barrier, mcast_mask=tma_mcast_mask_b)
                        if cutlass.const_expr(aux_fused):
                            if is_aux_b:
                                xh = aux_producer.acquire_and_advance()
                                cute.copy(tma_atom_a2, tA2gA[(None, k_begin + kb)], tA2sA[(None, xh.index)],
                                          tma_bar_ptr=xh.barrier, mcast_mask=tma_mcast_mask_a)
            for k_tile in range(k_count):
                if ib < k_count:
                    kb = Int32(0)
                    is_aux_b = cutlass.Boolean(False)
                    if cutlass.const_expr(aux_early):
                        is_aux_b = (ib < 2 * n_aux) & ((ib & 1) == 0)
                        kb = phase + (ib >> 1) * G
                        if not is_aux_b:
                            jj = (ib >> 1) if ib < 2 * n_aux else ib - n_aux
                            bb = jj // Gm1
                            oo = jj - bb * Gm1
                            kb = bb * G + oo
                            if oo >= phase and bb * G + phase < k_count:
                                kb = kb + 1
                    else:
                        kb = ib
                        is_aux_b = cutlass.Boolean(False)
                        if cutlass.const_expr(aux_fused):
                            is_aux_b = (ib % G) == phase
                    ib = ib + 1
                    if cutlass.const_expr(self.iket):
                        cute.experimental.iket.range_push("b_acquire")
                    bh = b_producer.acquire_and_advance()
                    if cutlass.const_expr(self.iket):
                        cute.experimental.iket.range_pop()
                    for j in cutlass.range_constexpr(nb):
                        cute.copy(tma_atom_b, tBgB_blk[j][(None, k_begin + kb)], tBsB[(None, bh.index * nb + j)],
                                  tma_bar_ptr=bh.barrier, mcast_mask=tma_mcast_mask_b)
                    if cutlass.const_expr(aux_fused):
                        if is_aux_b:
                            xh = aux_producer.acquire_and_advance()
                            cute.copy(tma_atom_a2, tA2gA[(None, k_begin + kb)], tA2sA[(None, xh.index)],
                                      tma_bar_ptr=xh.barrier, mcast_mask=tma_mcast_mask_a)
                if cutlass.const_expr(pf > 0):
                    kp = k_tile + pf
                    if kp < k_count:
                        if use_aux:
                            cute.prefetch(tma_atom_a2, tA2gA[(None, k_begin + kp)])
                        else:
                            cute.prefetch(tma_atom_a, tAgA[(None, k_begin + kp)])
                if ia < k_count:
                    ka = Int32(0)
                    is_aux_a = cutlass.Boolean(False)
                    if cutlass.const_expr(aux_early):
                        is_aux_a = (ia < 2 * n_aux) & ((ia & 1) == 0)
                        ka = phase + (ia >> 1) * G
                        if not is_aux_a:
                            jj = (ia >> 1) if ia < 2 * n_aux else ia - n_aux
                            bb = jj // Gm1
                            oo = jj - bb * Gm1
                            ka = bb * G + oo
                            if oo >= phase and bb * G + phase < k_count:
                                ka = ka + 1
                    else:
                        ka = ia
                        is_aux_a = cutlass.Boolean(False)
                        if cutlass.const_expr(aux_fused):
                            is_aux_a = (ia % G) == phase
                    ia = ia + 1
                    if cutlass.const_expr(self.iket):
                        cute.experimental.iket.range_push("a_acquire")
                    ah = a_producer.acquire_and_advance()
                    if cutlass.const_expr(self.iket):
                        cute.experimental.iket.range_pop()
                    if use_aux:
                        cute.copy(tma_atom_a2, tA2gA[(None, k_begin + ka)], tA2sA[(None, ah.index)],
                                  tma_bar_ptr=ah.barrier, mcast_mask=tma_mcast_mask_a)
                    elif cutlass.const_expr(self.evict_first):
                        cute.copy(tma_atom_a, tAgA[(None, k_begin + ka)], tAsA[(None, ah.index)],
                                  tma_bar_ptr=ah.barrier, mcast_mask=tma_mcast_mask_a, cache_policy=policy)
                    else:
                        cute.copy(tma_atom_a, tAgA[(None, k_begin + ka)], tAsA[(None, ah.index)],
                                  tma_bar_ptr=ah.barrier, mcast_mask=tma_mcast_mask_a)
            a_producer.tail()
            b_producer.tail()
            if cutlass.const_expr(aux_fused):
                aux_producer.tail()
            cute.arch.griddepcontrol_wait()           # this grid's completion must imply the previous kernel's

        elif warp_idx == self.mma_warp_id:
            if cutlass.const_expr(self.iket):
                cute.experimental.iket.range_push("mma_setup")
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_blk = []
            for j in cutlass.range_constexpr(nb):
                tCtAcc_blk.append(cute.make_tensor(tmem_ptr + j * self.tile_n, tCtAcc_fake.layout))
            tCtAcc_aux = cute.make_tensor(tmem_ptr + nb * self.tile_n, tCtAcc_fake.layout)
            aux_count = Int32(0)
            if is_leader_cta:
                acc_empty = acc_producer.acquire_and_advance()
                if cutlass.const_expr(aux_early):
                    aux_acc_empty = aux_acc_producer.acquire_and_advance()
                    if n_aux == 0:
                        aux_acc_empty.commit()
                if cutlass.const_expr(self.iket):
                    cute.experimental.iket.range_pop()
                for k_tile in range(k_count):
                    km = Int32(0)
                    is_aux_m = cutlass.Boolean(False)
                    if cutlass.const_expr(aux_early):
                        is_aux_m = (k_tile < 2 * n_aux) & ((k_tile & 1) == 0)
                        km = phase + (k_tile >> 1) * G
                        if not is_aux_m:
                            jj = (k_tile >> 1) if k_tile < 2 * n_aux else k_tile - n_aux
                            bb = jj // Gm1
                            oo = jj - bb * Gm1
                            km = bb * G + oo
                            if oo >= phase and bb * G + phase < k_count:
                                km = km + 1
                    else:
                        km = k_tile
                        is_aux_m = cutlass.Boolean(False)
                        if cutlass.const_expr(aux_fused):
                            is_aux_m = (k_tile % G) == phase

                    if cutlass.const_expr(self.iket):
                        cute.experimental.iket.range_push("a_wait")
                    ah = a_consumer.wait_and_advance()
                    if cutlass.const_expr(self.iket):
                        cute.experimental.iket.range_pop()
                        cute.experimental.iket.range_push("b_wait")
                    bh = b_consumer.wait_and_advance()
                    if cutlass.const_expr(self.iket):
                        cute.experimental.iket.range_pop()
                        cute.experimental.iket.range_push("mma_issue")
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                    for j in cutlass.range_constexpr(nb):
                        cute.gemm(tiled_mma, tCtAcc_blk[j], tCrA[(None, None, None, ah.index)],
                                  tCrB[(None, None, None, bh.index * nb + j)], tCtAcc_blk[j])
                    if cutlass.const_expr(aux_fused):
                        if is_aux_m:
                            xh = aux_consumer.wait_and_advance()
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, aux_count != 0)
                            cute.gemm(tiled_mma, tCtAcc_aux, tAuxrA[(None, None, None, xh.index)],
                                      tCrB[(None, None, None, bh.index * nb + j_aux)], tCtAcc_aux)
                            xh.release()
                            aux_count = aux_count + 1
                            if cutlass.const_expr(aux_early):
                                if aux_count == n_aux:
                                    aux_acc_empty.commit()
                    ah.release()
                    bh.release()
                    if cutlass.const_expr(self.iket):
                        cute.experimental.iket.range_pop()
                acc_empty.commit()
            else:
                if cutlass.const_expr(self.iket):
                    cute.experimental.iket.range_pop()

        elif warp_idx < self.mma_warp_id:
            tmem_cols = self.tile_n * (nb + (1 if aux_fused else 0))
            tmem.allocate(max(32, 1 << (tmem_cols - 1).bit_length()))
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            epilogue_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=cute.size(epi_smem_layout_staged, mode=[2]),
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=128))
            if cutlass.const_expr(self.l2warm > 0):
                # warm L2 with this CTA's 128 weight rows x its K range (from a_stages on: the first stages are
                # already in flight through TMA), U independent loads per thread in flight
                if cutlass.const_expr(self.iket):
                    cute.experimental.iket.range_push("l2warm")
                U = self.l2warm
                acc_w = Int32(0)
                if use_aux:
                    r = v_idx * 128 + tidx
                    if r < cute.size(a2_raw, mode=[0]):
                        p32 = cute.recast_ptr(a2_raw.iterator, dtype=Int32) + r * (HID // 2)
                        for k0 in range(a_stages, k_count, U):
                            for u in cutlass.range_constexpr(U):
                                kk = cutlass.min(k0 + u, k_count - 1)
                                acc_w = acc_w ^ cute.arch.load(p32 + (k_begin + kk) * (self.tile_k // 2), Int32,
                                                               sem="relaxed", scope="gpu",
                                                               level_prefetch_size="size_128b")
                else:
                    r = m_idx * 256 + v_idx * 128 + tidx
                    p32 = cute.recast_ptr(a_raw.iterator, dtype=Int32) + r * (HID // 2)
                    for k0 in range(a_stages, k_count, U):
                        for u in cutlass.range_constexpr(U):
                            kk = cutlass.min(k0 + u, k_count - 1)
                            acc_w = acc_w ^ cute.arch.load(p32 + (k_begin + kk) * (self.tile_k // 2), Int32,
                                                           sem="relaxed", scope="gpu", level_prefetch_size="size_128b")
                # relaxed (atomic) loads are not dead-code-eliminated; acc_w is unused on purpose
                if cutlass.const_expr(self.iket):
                    cute.experimental.iket.range_pop()
            if cutlass.const_expr(self.pf_early > 0):
                if cutlass.const_expr(self.iket):
                    cute.experimental.iket.range_push("pf_early")
                pf_order_t = cute.make_tensor(pf_order_ptr, cute.make_layout((1,)))
                if tidx == 0:
                    gdx_, _, _ = cute.arch.grid_dim()
                    old = cute.arch.atomic_add(ctr.iterator, Int32(1), sem="relaxed", scope="gpu")
                    pf_order_t[0] = (old & Int32(0x7FFFFFFF)) % gdx_     # wrap-safe: a hint, never a dependency
                epilogue_sync_barrier.arrive_and_wait()
                order = pf_order_t[0]
                if order < self.pf_duty:
                    if cutlass.const_expr(self.pf_b):
                        # hidden [n_rows, HID] bf16 (contiguous): every CTA's B tiles come from it, so warm all of it
                        # too -- one bulk op per duty CTA over its contiguous 1 / pf_duty share (16 B granules)
                        if tidx == 0:
                            total_b = n_rows * Int32(HID * 2)
                            chunk_b = ((total_b + self.pf_duty - 1) // self.pf_duty + 15) // 16 * 16
                            off_b = order * chunk_b
                            if off_b < total_b:
                                _bulk_prefetch_l2(b_raw.iterator.toint() + cutlass.Int64(off_b),
                                                  cutlass.min(chunk_b, total_b - off_b))
                    n_pairs = n_main * splits - self.pf_skip
                    p_lo = self.pf_skip + (order * n_pairs) // self.pf_duty
                    p_hi = self.pf_skip + ((order + 1) * n_pairs) // self.pf_duty
                    total = (p_hi - p_lo) * 256
                    a_base = a_raw.iterator.toint()
                    n_it = (total + 127) // 128
                    for c0 in cutlass.range_constexpr(0, self.pf_early, self.pf_chunk):
                        nk = min(self.pf_chunk, self.pf_early - c0)
                        for it in range(n_it):
                            g = it * 128 + tidx
                            if g < total:
                                p = p_lo + g // 256
                                i_row = g % 256
                                m_p = p // splits
                                sp_p = p % splits
                                kb_p = (k_total * sp_p) // splits
                                row = m_p * 256 + i_row
                                addr = (a_base + cutlass.Int64(row) * cutlass.Int64(HID * 2)
                                        + cutlass.Int64((kb_p + c0) * (self.tile_k * 2)))
                                _bulk_prefetch_l2(addr, Int32(nk * self.tile_k * 2))
                if cutlass.const_expr(self.iket):
                    cute.experimental.iket.range_pop()

            n_slots = cute.size(epi_smem_layout_staged, mode=[2])
            sub_per_block = self.tile_n // 32
            n_blocks_epi = nb + (1 if aux_fused else 0)
            if cutlass.const_expr(aux_early):
                aux_store_pipe = pipeline.PipelineTmaStore.create(
                    num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=128))
            # block order: (aux_early) the aux block first, through its own slot while the rings live; then after
            # the main accumulator barrier the nb main blocks (and the aux block, when not early) through the rings
            for jb in cutlass.range_constexpr(n_blocks_epi):
                if cutlass.const_expr(aux_early):
                    is_aux_blk = jb == 0
                    j = jb - 1
                else:
                    is_aux_blk = jb == nb
                    j = jb
                if cutlass.const_expr(aux_early and jb == 0):
                    if cutlass.const_expr(self.iket):
                        cute.experimental.iket.range_push("aux_acc_wait")
                    aux_acc_consumer.wait_and_advance()
                    cute.arch.griddepcontrol_wait()   # the previous kernel zeroed the reduce-add target (F / beta)
                    if cutlass.const_expr(self.iket):
                        cute.experimental.iket.range_pop()
                        cute.experimental.iket.range_push("aux_drain")
                if cutlass.const_expr((aux_early and jb == 1) or (not aux_early and jb == 0)):
                    if cutlass.const_expr(self.iket):
                        cute.experimental.iket.range_push("acc_wait")
                    acc_consumer.wait_and_advance()
                    if cutlass.const_expr(self.iket):
                        cute.experimental.iket.range_pop()
                        cute.experimental.iket.range_push("pdl_wait")
                    cute.arch.griddepcontrol_wait()   # the previous kernel zeroed the reduce-add target / read slabs
                    if cutlass.const_expr(self.iket):
                        cute.experimental.iket.range_pop()
                    if cutlass.const_expr(self.f_epi and self.f_defer):
                        # the mainloop is over: the tensor pipe is idle for the f block's HMMAs (operands staged above)
                        if do_f:
                            self._f_hmma(sFa, bfr, fb32, r0, wrow, eg, et, n_rows)
                    if cutlass.const_expr(self.iket):
                        cute.experimental.iket.range_push("epilogue")
                if cutlass.const_expr(is_aux_blk):
                    tCtAcc = cute.make_tensor(tmem_ptr + nb * self.tile_n, tCtAcc_fake.layout)
                    tCgC_tile = tCgC_aux
                else:
                    tCtAcc = cute.make_tensor(tmem_ptr + j * self.tile_n, tCtAcc_fake.layout)
                    tCgC_tile = tCgC_blk[j]
                if cutlass.const_expr(aux_early and jb == 0):
                    sStage = sAuxC
                    n_stage_slots = 1
                    store_pipe = aux_store_pipe
                    sub_base = 0
                else:
                    sStage = sC
                    n_stage_slots = n_slots
                    store_pipe = epilogue_pipeline
                    sub_base = j * sub_per_block if not is_aux_blk else nb * sub_per_block
                do_block = has_aux if is_aux_blk else cutlass.Boolean(True)
                tCtAcc_epi = cute.flat_divide(tCtAcc[((None, None), 0, 0)], epi_tile)
                tCgC_epi = cute.flat_divide(tCgC_tile[((None, None), 0, 0)], epi_tile)      # (EPI_M, EPI_N, M, N)
                tCsC, tCgC_tma = cpasync.tma_partition(tma_atom_c, 0, cute.make_layout(1),
                                                       cute.group_modes(sStage, 0, 2), cute.group_modes(tCgC_epi, 0, 2))
                tiled_copy_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tCtAcc_epi[(None, None, 0, 0)])
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
                tTR_tAcc = thr_copy_t2r.partition_S(tCtAcc_epi)
                tTR_gC = thr_copy_t2r.partition_D(tCgC_epi)
                tTR_rAcc = cute.make_rmem_tensor(tTR_gC[(None, None, None, 0, 0)].shape, self.acc_dtype)
                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
                copy_atom_r2s = sm100_utils.get_smem_store_op(c_layout_kind, self.c_dtype, self.acc_dtype,
                                                              tiled_copy_t2r)
                tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
                thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
                tRS_sC = thr_copy_r2s.partition_D(sStage)
                tRS_rAcc = tiled_copy_r2s.retile(tTR_rAcc)
                tCgC_grouped = cute.group_modes(tCgC_tma, 1, cute.rank(tCgC_tma))
                reuse = (sub_base + subtile_cnt) > n_stage_slots          # some slots serve two subtiles
                if do_block:
                    for subtile_idx in cutlass.range(subtile_cnt):
                        slot = (sub_base + subtile_idx) % n_stage_slots
                        if cutlass.const_expr(self.iket):
                            cute.experimental.iket.range_push("epi_t2r")
                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc)
                        if cutlass.const_expr(self.iket):
                            cute.experimental.iket.range_pop()
                            cute.experimental.iket.range_push("epi_r2s")
                        cute.copy(tiled_copy_r2s, tRS_rAcc, tRS_sC[(None, None, None, slot)])
                        cute.arch.fence_view_async_shared()
                        if cutlass.const_expr(self.iket):
                            cute.experimental.iket.range_pop()
                            cute.experimental.iket.range_push("epi_bar")
                        epilogue_sync_barrier.arrive_and_wait()
                        if cutlass.const_expr(self.iket):
                            cute.experimental.iket.range_pop()
                            cute.experimental.iket.range_push("epi_tma")
                        if warp_idx == self.epilogue_warp_ids[0]:
                            cute.copy(tma_atom_c, tCsC[(None, slot)], tCgC_grouped[(None, subtile_idx)])
                            store_pipe.producer_commit()
                            store_pipe.producer_acquire()
                        if cutlass.const_expr(reuse):
                            epilogue_sync_barrier.arrive_and_wait()   # the next slot may be one being recycled
                        if cutlass.const_expr(self.iket):
                            cute.experimental.iket.range_pop()
                if cutlass.const_expr(aux_early and jb == 0):
                    aux_store_pipe.producer_tail()
                    if cutlass.const_expr(self.f_epi):
                        # -- publish: this CTA's F / beta partial has landed in L2.  producer_tail only waited for the
                        # smem reads (.read); wait for the bulk group's completion, order the async-proxy writes before
                        # the generic proxy, then one release-add on the FP32 counter (P32R row 0, column QKVG + 159:
                        # a zero-filled w_bfa row, so the reduce-adds add 0.0 to it; the o_proj zeroes it per call).
                        cnt_ptr = mP.iterator + (QKVG + BFA_TILE - 1)
                        if warp_idx == self.epilogue_warp_ids[0]:
                            cute.arch.cp_async_bulk_wait_group(0, read=False)
                            cute.arch.fence_proxy("async.global")
                            cute.arch.sync_warp()
                            if tidx == 0:
                                cute.arch.red(cnt_ptr, Float32(1.0), op="add", dtype="f32", sem="release", scope="gpu")
                        if cutlass.const_expr(self.cs_stage):
                            if cutlass.const_expr(self.iket):
                                cute.experimental.iket.range_push("cs_stage")
                            req_c = bidx // 3
                            part_c = bidx % 3
                            if req_c < cute.size(cache_idx):
                                slot_c = cache_idx[req_c]
                                dst_c = (cs_stage.iterator.toint() + cutlass.Int64(req_c) * cutlass.Int64(3 * QKV * 2)
                                         + cutlass.Int64(part_c * (QKV * 2)))
                                if slot_c >= 0:
                                    src_c = (conv_state.iterator.toint()
                                             + cutlass.Int64(slot_c) * cutlass.Int64(3 * QKV * 2)
                                             + cutlass.Int64(part_c * (QKV * 2)))
                                    cs_r = cute.make_rmem_tensor((5, 4), Int32)
                                    for it in cutlass.range_constexpr(5):
                                        g = it * 128 + tidx
                                        if g < QKV * 2 // 16:
                                            w0, w1, w2, w3 = _ld_v4_b32(src_c + cutlass.Int64(g * 16))
                                            cs_r[it, 0] = w0
                                            cs_r[it, 1] = w1
                                            cs_r[it, 2] = w2
                                            cs_r[it, 3] = w3
                                    for it in cutlass.range_constexpr(5):
                                        g = it * 128 + tidx
                                        if g < QKV * 2 // 16:
                                            _st_v4_b32(dst_c + cutlass.Int64(g * 16), cs_r[it, 0], cs_r[it, 1],
                                                       cs_r[it, 2], cs_r[it, 3])
                                else:
                                    for it in cutlass.range_constexpr(5):
                                        g = it * 128 + tidx
                                        if g < QKV * 2 // 16:
                                            _st_v4_b32(dst_c + cutlass.Int64(g * 16), Int32(0), Int32(0), Int32(0),
                                                       Int32(0))
                            if cutlass.const_expr(self.iket):
                                cute.experimental.iket.range_pop()
                        if cutlass.const_expr(self.f_umma):
                            self._f_umma(sAux, tmem_ptr, f_completion, f_input_ready, w_fb32, mP, fbuf_bf, n_rows,
                                         bidx, tidx, epilogue_sync_barrier, cnt_ptr, f_target)
                        else:
                            n_blk = (n_rows + 31) // 32
                            do_f = bidx < HEADS * n_blk
                            h_f = bidx % HEADS
                            r0 = (bidx // HEADS) * 32
                            ew = tidx // 32
                            el = tidx % 32
                            eg = el // 4
                            et = el % 4
                            sFa = cute.make_tensor(cute.recast_ptr(sAux.iterator, dtype=Int32),
                                                   cute.make_layout((32, 64), stride=(68, 1)))
                            fb32 = cute.make_tensor(cute.recast_ptr(fbuf_bf.iterator, dtype=Int32),
                                                    cute.make_layout((n_rows, HEADS * HEAD_DIM // 2),
                                                                     stride=(HEADS * HEAD_DIM // 2, 1)))
                            wrow = h_f * HEAD_DIM + ew * 32
                            bfr = cute.make_rmem_tensor((4, 8, 2), Int32)
                            if do_f:
                                if cutlass.const_expr(self.iket):
                                    cute.experimental.iket.range_push("f_ldb")
                                wbase_i = w_fb32.iterator.toint()
                                for nt in cutlass.range_constexpr(4):
                                    pw = wbase_i + cutlass.Int64(((wrow + nt * 8 + eg) * 64 + 16 * et) * 4)
                                    for c in cutlass.range_constexpr(4):
                                        w0, w1, w2, w3 = _ld_v4_b32(pw + cutlass.Int64(c * 16))
                                        bfr[nt, 2 * c, 0] = w0
                                        bfr[nt, 2 * c, 1] = w1
                                        bfr[nt, 2 * c + 1, 0] = w2
                                        bfr[nt, 2 * c + 1, 1] = w3
                                if cutlass.const_expr(self.iket):
                                    cute.experimental.iket.range_pop()
                                    cute.experimental.iket.range_push("f_wait")
                                if tidx == 0:
                                    _spin_until_ge_f32(cutlass.Int64(cnt_ptr.toint()), f_target.to(Float32))
                                epilogue_sync_barrier.arrive_and_wait()
                                if cutlass.const_expr(self.iket):
                                    cute.experimental.iket.range_pop()
                                    cute.experimental.iket.range_push("f_lda")
                                # A block [32 x 128] FP32 -> bf16 pairs in smem: thread t loads row t / 4, floats 32 (t % 4) ..
                                lr = tidx // 4
                                lq = tidx % 4
                                ra = cutlass.min(r0 + lr, n_rows - 1)
                                pa = mP.iterator.toint() + cutlass.Int64((ra * (QKVG + BFA_TILE) + QKVG + 32 * lq) * 4)
                                araw = cute.make_rmem_tensor((8, 4), Float32)
                                for c in cutlass.range_constexpr(8):
                                    x0, x1, x2, x3 = _ld_cg_v4_f32(pa + cutlass.Int64(c * 16))
                                    araw[c, 0] = x0
                                    araw[c, 1] = x1
                                    araw[c, 2] = x2
                                    araw[c, 3] = x3
                                for c in cutlass.range_constexpr(8):
                                    sFa[(lr, 16 * lq + 2 * c)] = _cvt_bf16x2(araw[c, 0], araw[c, 1])
                                    sFa[(lr, 16 * lq + 2 * c + 1)] = _cvt_bf16x2(araw[c, 2], araw[c, 3])
                                # generic stores -> generic loads (the mma fragments): the named barrier orders them
                                epilogue_sync_barrier.arrive_and_wait()
                                if cutlass.const_expr(self.iket):
                                    cute.experimental.iket.range_pop()
                                if cutlass.const_expr(not self.f_defer):
                                    self._f_hmma(sFa, bfr, fb32, r0, wrow, eg, et, n_rows)
                    if cutlass.const_expr(self.iket):
                        cute.experimental.iket.range_pop()
            if cutlass.const_expr(self.iket):
                cute.experimental.iket.range_push("epi_tail")
            epilogue_pipeline.producer_tail()
            if cutlass.const_expr(self.iket):
                cute.experimental.iket.range_pop()
                cute.experimental.iket.range_pop()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


# ----------------------------------------------------------------------------------------------------------------------
# Core kernel: one CTA (128 threads) per (request b, head h); thread j owns value column j of the head's 128 x 128
# recurrent state (all 128 k's in registers).
# ----------------------------------------------------------------------------------------------------------------------
class KdaCore:
    def __init__(self):
        self.threads = HEAD_DIM

    @cute.jit
    def __call__(self, P: cute.Tensor, Fp: cute.Tensor, w_fb: cute.Tensor, conv_w: cute.Tensor, A_log: cute.Tensor,
                 dt_bias: cute.Tensor, o_norm: cute.Tensor, conv_state: cute.Tensor, ssm_state: cute.Tensor,
                 cache_indices: cute.Tensor, conv_window: cute.Tensor, ring_rawv: cute.Tensor, ring_rawk: cute.Tensor,
                 ring_g: cute.Tensor, ring_beta: cute.Tensor, Y: cute.Tensor, bs: Int32, stream: cuda.CUstream):
        self.kernel(P, Fp, w_fb, conv_w, A_log, dt_bias, o_norm, conv_state, ssm_state, cache_indices, conv_window,
                    ring_rawv, ring_rawk, ring_g, ring_beta, Y).launch(
            grid=(HEADS, bs, 1), block=[self.threads, 1, 1], stream=stream, use_pdl=USE_PDL)

    @cute.kernel
    def kernel(self, P: cute.Tensor, Fp: cute.Tensor, w_fb: cute.Tensor, conv_w: cute.Tensor, A_log: cute.Tensor,
               dt_bias: cute.Tensor, o_norm: cute.Tensor, conv_state: cute.Tensor, ssm_state: cute.Tensor,
               cache_indices: cute.Tensor, conv_window: cute.Tensor, ring_rawv: cute.Tensor, ring_rawk: cute.Tensor,
               ring_g: cute.Tensor, ring_beta: cute.Tensor, Y: cute.Tensor):
        bf16 = cutlass.BFloat16
        D = HEAD_DIM
        T = ROWS

        @cute.struct
        class SharedStorage:
            sF: cute.struct.MemRange[Float32, T * D]       # F (f_a part) rows of this request, BF16-rounded
            sQn: cute.struct.MemRange[Float32, T * D]      # L2-normed, scaled q
            sKn: cute.struct.MemRange[Float32, T * D]      # L2-normed k
            sV: cute.struct.MemRange[Float32, T * D]       # post-conv v
            sEG: cute.struct.MemRange[Float32, T * D]      # exp(gk)
            sG: cute.struct.MemRange[Float32, T * D]       # output gate logits g
            sQ: cute.struct.MemRange[Float32, T * D]       # post-conv q (pre-norm)
            sK: cute.struct.MemRange[Float32, T * D]       # post-conv k (pre-norm)
            sBl: cute.struct.MemRange[Float32, T]          # beta logits
            sBeta: cute.struct.MemRange[Float32, T]
            sRq: cute.struct.MemRange[Float32, T]          # 1 / ||q_t||
            sRk: cute.struct.MemRange[Float32, T]
            sRed: cute.struct.MemRange[Float32, T * 4]     # per-warp partial sums of the RMSNorm

        smem = utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        lay = cute.make_layout((T, D), stride=(D, 1))
        sF = st.sF.get_tensor(lay)
        sQn = st.sQn.get_tensor(lay)
        sKn = st.sKn.get_tensor(lay)
        sV = st.sV.get_tensor(lay)
        sEG = st.sEG.get_tensor(lay)
        sG = st.sG.get_tensor(lay)
        sQ = st.sQ.get_tensor(lay)
        sK = st.sK.get_tensor(lay)
        lay1 = cute.make_layout((T,), stride=(1,))
        sBl = st.sBl.get_tensor(lay1)
        sBeta = st.sBeta.get_tensor(lay1)
        sRq = st.sRq.get_tensor(lay1)
        sRk = st.sRk.get_tensor(lay1)
        sRed = st.sRed.get_tensor(cute.make_layout((T, 4), stride=(4, 1)))

        tidx, _, _ = cute.arch.thread_idx()
        h, b, _ = cute.arch.block_idx()
        j = tidx
        warp = j // 32
        lane = j % 32
        slot = cache_indices[b]
        has_state = slot >= 0
        row0 = b * T
        nsplit = Fp.shape[0]

        # --- recurrent state (independent of the previous kernel): h[k] = ssm_state[slot, h, j, k], FP32 -------------
        hreg = cute.make_rmem_tensor((D,), Float32)
        if has_state:
            hraw = cute.make_rmem_tensor((D,), bf16)
            cute.autovec_copy(ssm_state[(slot, h, j, None)], hraw)
            hreg.store(hraw.load().to(Float32))
        else:
            for k in cutlass.range_constexpr(D):
                hreg[k] = Float32(0.0)

        # conv state rows of this thread's three channels (q, k, v channel j of head h)
        cq = h * D + j
        ck = QKV // 3 + h * D + j
        cv = 2 * (QKV // 3) + h * D + j
        xq = cute.make_rmem_tensor((T + 3,), Float32)
        xk = cute.make_rmem_tensor((T + 3,), Float32)
        xv = cute.make_rmem_tensor((T + 3,), Float32)
        for w in cutlass.range_constexpr(3):
            if has_state:
                xq[w] = conv_state[(slot, w, cq)].to(Float32)
                xk[w] = conv_state[(slot, w, ck)].to(Float32)
                xv[w] = conv_state[(slot, w, cv)].to(Float32)
            else:
                xq[w] = Float32(0.0)
                xk[w] = Float32(0.0)
                xv[w] = Float32(0.0)

        # --- everything below reads the GEMM outputs ---------------------------------------------------------------
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        # F = hidden @ w_bfa^T as the sum of the split-K partials, rounded to BF16 like the baseline's GEMM output
        for t in cutlass.range_constexpr(T):
            acc = Float32(0.0)
            for s in range(nsplit):
                acc = acc + Fp[(s, row0 + t, j)]
            sF[(t, j)] = acc.to(bf16).to(Float32)
        if j < T:
            acc = Float32(0.0)
            for s in range(nsplit):
                acc = acc + Fp[(s, row0 + j, FA + h)]
            sBl[j] = acc.to(bf16).to(Float32)

        # raw projection rows and the causal conv (width 4, SiLU), conv_window / conv_state / ring writes
        for i in cutlass.range_constexpr(T):
            xq[3 + i] = P[(row0 + i, cq)].to(Float32)
            xk[3 + i] = P[(row0 + i, ck)].to(Float32)
            xv[3 + i] = P[(row0 + i, cv)].to(Float32)
            sG[(i, j)] = P[(row0 + i, QKV + h * D + j)].to(Float32)
        wq = cute.make_rmem_tensor((4,), Float32)
        wk = cute.make_rmem_tensor((4,), Float32)
        wv = cute.make_rmem_tensor((4,), Float32)
        for w in cutlass.range_constexpr(4):
            wq[w] = conv_w[(cq, w)]
            wk[w] = conv_w[(ck, w)]
            wv[w] = conv_w[(cv, w)]
        for i in cutlass.range_constexpr(T):
            aq = Float32(0.0)
            ak = Float32(0.0)
            av = Float32(0.0)
            for w in cutlass.range_constexpr(4):
                aq = aq + xq[i + w] * wq[w]
                ak = ak + xk[i + w] * wk[w]
                av = av + xv[i + w] * wv[w]
            aq = aq / (Float32(1.0) + cute.math.exp(-aq))
            ak = ak / (Float32(1.0) + cute.math.exp(-ak))
            av = av / (Float32(1.0) + cute.math.exp(-av))
            qb = aq.to(bf16)
            kb = ak.to(bf16)
            vb = av.to(bf16)
            sQ[(i, j)] = qb.to(Float32)
            sK[(i, j)] = kb.to(Float32)
            sV[(i, j)] = vb.to(Float32)
            for w in cutlass.range_constexpr(3):
                conv_window[(b, i, w, cq)] = xq[i + 1 + w].to(bf16)
                conv_window[(b, i, w, ck)] = xk[i + 1 + w].to(bf16)
                conv_window[(b, i, w, cv)] = xv[i + 1 + w].to(bf16)
            if has_state:
                ring_rawv[(slot, h, i, j)] = vb
                ring_rawk[(slot, h, i, j)] = kb
        if has_state:
            for w in cutlass.range_constexpr(3):
                conv_state[(slot, w, cq)] = xq[T + w].to(bf16)
                conv_state[(slot, w, ck)] = xk[T + w].to(bf16)
                conv_state[(slot, w, cv)] = xv[T + w].to(bf16)
        cute.arch.sync_threads()

        # f = F_a @ w_fb^T for this head's output column j (BF16 like the baseline), the per-K log decay and beta
        facc = cute.make_rmem_tensor((T,), Float32)
        for t in cutlass.range_constexpr(T):
            facc[t] = Float32(0.0)
        wrow = cute.make_rmem_tensor((8,), bf16)
        wfb_row = w_fb[(h * D + j, None)]                                          # (128,) contiguous
        for c0 in cutlass.range_constexpr(0, D, 8):
            cute.autovec_copy(cute.make_tensor(wfb_row.iterator + c0, cute.make_layout((8,))), wrow)
            wf = wrow.load().to(Float32)
            for c in cutlass.range_constexpr(8):
                wc = wf[c]
                for t in cutlass.range_constexpr(T):
                    facc[t] = facc[t] + sF[(t, c0 + c)] * wc
        a_exp = cute.math.exp(A_log[h])
        dtb = dt_bias[h * D + j]
        for t in cutlass.range_constexpr(T):
            f = facc[t].to(bf16).to(Float32)
            x = f + dtb
            gk = Float32(LOWER_BOUND) * (Float32(1.0) / (Float32(1.0) + cute.math.exp(-(a_exp * x))))
            sEG[(t, j)] = cute.math.exp(gk)
            if has_state:
                ring_g[(slot, h, t, j)] = gk
        if j < T:
            beta = Float32(1.0) / (Float32(1.0) + cute.math.exp(-sBl[j]))
            sBeta[j] = beta
            if has_state:
                ring_beta[(slot, h, j)] = beta

        # L2 norms of q_t and k_t: warp w handles steps 2w and 2w + 1
        for u in cutlass.range_constexpr(2):
            t = warp * 2 + u
            sq = Float32(0.0)
            sk = Float32(0.0)
            for c in cutlass.range_constexpr(4):
                qv = sQ[(t, lane * 4 + c)]
                kv = sK[(t, lane * 4 + c)]
                sq = sq + qv * qv
                sk = sk + kv * kv
            sq = cute.arch.warp_reduction_sum(sq)
            sk = cute.arch.warp_reduction_sum(sk)
            if lane == 0:
                sRq[t] = Float32(1.0) / cute.math.sqrt(sq + Float32(EPS_L2))
                sRk[t] = Float32(1.0) / cute.math.sqrt(sk + Float32(EPS_L2))
        cute.arch.sync_threads()
        for t in cutlass.range_constexpr(T):
            sQn[(t, j)] = sQ[(t, j)] * sRq[t] * Float32(SCALE)
            sKn[(t, j)] = sK[(t, j)] * sRk[t]
        cute.arch.sync_threads()

        # --- the recurrence: 8 dependent steps on the FP32 state column ----------------------------------------------
        onorm = o_norm[j].to(Float32)
        C = 8
        egc = cute.make_rmem_tensor((C,), Float32)
        knc = cute.make_rmem_tensor((C,), Float32)
        qnc = cute.make_rmem_tensor((C,), Float32)
        for t in range(T):
            dot = Float32(0.0)
            for k0 in cutlass.range_constexpr(0, D, C):
                cute.autovec_copy(cute.make_tensor(sEG[(t, None)].iterator + k0, cute.make_layout((C,))), egc)
                cute.autovec_copy(cute.make_tensor(sKn[(t, None)].iterator + k0, cute.make_layout((C,))), knc)
                for k in cutlass.range_constexpr(C):
                    hv = hreg[k0 + k] * egc[k]
                    hreg[k0 + k] = hv
                    dot = dot + hv * knc[k]
            u = sBeta[t] * (sV[(t, j)] - dot)
            o = Float32(0.0)
            for k0 in cutlass.range_constexpr(0, D, C):
                cute.autovec_copy(cute.make_tensor(sKn[(t, None)].iterator + k0, cute.make_layout((C,))), knc)
                cute.autovec_copy(cute.make_tensor(sQn[(t, None)].iterator + k0, cute.make_layout((C,))), qnc)
                for k in cutlass.range_constexpr(C):
                    hv = hreg[k0 + k] + knc[k] * u
                    hreg[k0 + k] = hv
                    o = o + hv * qnc[k]
            ob = o.to(bf16).to(Float32)
            # gated RMSNorm over the head's 128 values (block reduction)
            ss = cute.arch.warp_reduction_sum(ob * ob)
            if lane == 0:
                sRed[(t, warp)] = ss
            cute.arch.sync_threads()
            tot = sRed[(t, 0)] + sRed[(t, 1)] + sRed[(t, 2)] + sRed[(t, 3)]
            rstd = Float32(1.0) / cute.math.sqrt(tot * Float32(1.0 / D) + Float32(EPS_NORM))
            g = sG[(t, j)]
            y = ob * rstd * onorm * (Float32(1.0) / (Float32(1.0) + cute.math.exp(-g)))
            Y[(row0 + t, h * D + j)] = y.to(bf16)


# ----------------------------------------------------------------------------------------------------------------------
# Core kernel, chunked (WY) form: the 8 verify steps of the gated delta rule as tensor-core products with the BF16
# state.  With G_t = sum_{j<=t} g_j (per k), D_t = diag(e^{G_t}):
#     H_t = D_t H_0 + sum_{j<=t} (e^{G_t - G_j} * kn_j) u_j^T
#     u_t = beta_t (v_t - H_0^T (e^{G_t} kn_t) - sum_{j<t} B_tj u_j),   B_tj = (e^{G_t} kn_t) . (e^{-G_j} kn_j)
#     o_t = H_0^T (e^{G_t} qn_t) + sum_{j<=t} A_tj u_j,                 A_tj = (e^{G_t} qn_t) . (e^{-G_j} kn_j)
# Z = K~ H_0 and R = Q~ H_0 ([8 x 128] each) are one mma.sync m16n8k8 TF32 product (A = [K~; Q~], B = H_0 from smem);
# A and B (8 x 8) are a second tiny product; the rest is per-thread (thread j = value column j).
# ----------------------------------------------------------------------------------------------------------------------
from cutlass._mlir.dialects import llvm  # noqa: E402
from cutlass.cutlass_dsl import T as mlir_T  # noqa: E402


CORE_TF32X3 = os.environ.get("K3_CORE_TF32X3", "1") == "1"
STRICT = os.environ.get("K3_STRICT", "1") == "1"


def _tf32_bits(x: Float32) -> Int32:
    """Preserve FP32 operand bits for compensation, or round for the legacy TF32 path."""
    if CORE_TF32X3:
        return _f32_bits(x)
    return Int32(cute.arch.cvt_f32_tf32(x))


def _f32_bits(x: Float32) -> Int32:
    return Int32(llvm.bitcast(mlir_T.i32(), x.ir_value()))


def _mma_tf32_raw(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3):
    """D = A (16x8, row) * B (8x8, col) + C for TF32 operands held as Int32 registers; FP32 accumulators."""
    r = llvm.inline_asm(
        llvm.StructType.get_literal([mlir_T.f32(), mlir_T.f32(), mlir_T.f32(), mlir_T.f32()]),
        [a0.ir_value(), a1.ir_value(), a2.ir_value(), a3.ir_value(), b0.ir_value(), b1.ir_value(),
         c0.ir_value(), c1.ir_value(), c2.ir_value(), c3.ir_value()],
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return (Float32(llvm.extractvalue(mlir_T.f32(), r, [0])), Float32(llvm.extractvalue(mlir_T.f32(), r, [1])),
            Float32(llvm.extractvalue(mlir_T.f32(), r, [2])), Float32(llvm.extractvalue(mlir_T.f32(), r, [3])))


def _tf32_parts(bits):
    value = Float32(llvm.bitcast(mlir_T.f32(), bits.ir_value()))
    high = Int32(cute.arch.cvt_f32_tf32(value))
    high_value = Float32(llvm.bitcast(mlir_T.f32(), high.ir_value()))
    low = Int32(cute.arch.cvt_f32_tf32(value - high_value))
    return high, low


def _mma_tf32_16x8x8(left0, left1, left2, left3, right0, right1, accum0, accum1, accum2, accum3,
                     right_exact=False):
    if not CORE_TF32X3:
        return _mma_tf32_raw(left0, left1, left2, left3, right0, right1, accum0, accum1, accum2, accum3)
    left_parts = [_tf32_parts(value) for value in (left0, left1, left2, left3)]
    right_parts = [(value, Int32(0)) if right_exact else _tf32_parts(value) for value in (right0, right1)]
    result = _mma_tf32_raw(*(value[1] for value in left_parts), *(value[0] for value in right_parts),
                          accum0, accum1, accum2, accum3)
    if not right_exact:
        result = _mma_tf32_raw(*(value[0] for value in left_parts), *(value[1] for value in right_parts), *result)
    return _mma_tf32_raw(*(value[0] for value in left_parts), *(value[0] for value in right_parts), *result)


class KdaCoreWY:
    def __init__(self):
        self.threads = HEAD_DIM

    @cute.jit
    def __call__(self, P: cute.Tensor, Fp: cute.Tensor, w_fb: cute.Tensor, conv_w: cute.Tensor, A_log: cute.Tensor,
                 dt_bias: cute.Tensor, o_norm: cute.Tensor, conv_state: cute.Tensor, ssm_state: cute.Tensor,
                 cache_indices: cute.Tensor, conv_window: cute.Tensor, ring_rawv: cute.Tensor, ring_rawk: cute.Tensor,
                 ring_g: cute.Tensor, ring_beta: cute.Tensor, Y: cute.Tensor, bs: Int32, stream: cuda.CUstream):
        self.kernel(P, Fp, w_fb, conv_w, A_log, dt_bias, o_norm, conv_state, ssm_state, cache_indices, conv_window,
                    ring_rawv, ring_rawk, ring_g, ring_beta, Y).launch(
            grid=(HEADS, bs, 1), block=[self.threads, 1, 1], stream=stream, use_pdl=USE_PDL)

    @cute.kernel
    def kernel(self, P: cute.Tensor, Fp: cute.Tensor, w_fb: cute.Tensor, conv_w: cute.Tensor, A_log: cute.Tensor,
               dt_bias: cute.Tensor, o_norm: cute.Tensor, conv_state: cute.Tensor, ssm_state: cute.Tensor,
               cache_indices: cute.Tensor, conv_window: cute.Tensor, ring_rawv: cute.Tensor, ring_rawk: cute.Tensor,
               ring_g: cute.Tensor, ring_beta: cute.Tensor, Y: cute.Tensor):
        bf16 = cutlass.BFloat16
        D = HEAD_DIM
        T = ROWS
        HP = D + 8          # padded state row (bf16 elements): conflict-free fragment loads
        AP = D + 4          # padded operand row (f32)

        @cute.struct
        class SharedStorage:
            sH: cute.struct.MemRange[cutlass.BFloat16, D * HP]   # state [v][k] (k contiguous), rows padded
            sA: cute.struct.MemRange[Int32, 2 * T * AP]          # TF32 bits: rows 0..7 = e^G kn, rows 8..15 = e^G qn
            sKc: cute.struct.MemRange[Int32, T * AP]             # TF32 bits: e^{-G} kn
            sZ: cute.struct.MemRange[Float32, T * D]
            sR: cute.struct.MemRange[Float32, T * D]
            sAB: cute.struct.MemRange[Float32, 2 * T * T]        # [0]: B_tj = k~_t . kc_j, [1]: A_tj = q~_t . kc_j
            sF: cute.struct.MemRange[Float32, T * D]
            sQ: cute.struct.MemRange[Float32, T * D]
            sK: cute.struct.MemRange[Float32, T * D]
            sV: cute.struct.MemRange[Float32, T * D]
            sG: cute.struct.MemRange[Float32, T * D]
            sBl: cute.struct.MemRange[Float32, T]
            sBeta: cute.struct.MemRange[Float32, T]
            sRq: cute.struct.MemRange[Float32, T]
            sRk: cute.struct.MemRange[Float32, T]
            sRed: cute.struct.MemRange[Float32, T * 4]

        smem = utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        lay = cute.make_layout((T, D), stride=(D, 1))
        sH = st.sH.get_tensor(cute.make_layout((D, D), stride=(HP, 1)))
        sA = st.sA.get_tensor(cute.make_layout((2 * T, D), stride=(AP, 1)))
        sKc = st.sKc.get_tensor(cute.make_layout((T, D), stride=(AP, 1)))
        sZ = st.sZ.get_tensor(lay)
        sR = st.sR.get_tensor(lay)
        sAB = st.sAB.get_tensor(cute.make_layout((2, T, T), stride=(T * T, T, 1)))
        sF = st.sF.get_tensor(lay)
        sQ = st.sQ.get_tensor(lay)
        sK = st.sK.get_tensor(lay)
        sV = st.sV.get_tensor(lay)
        sG = st.sG.get_tensor(lay)
        lay1 = cute.make_layout((T,), stride=(1,))
        sBl = st.sBl.get_tensor(lay1)
        sBeta = st.sBeta.get_tensor(lay1)
        sRq = st.sRq.get_tensor(lay1)
        sRk = st.sRk.get_tensor(lay1)
        sRed = st.sRed.get_tensor(cute.make_layout((T, 4), stride=(4, 1)))

        tidx, _, _ = cute.arch.thread_idx()
        h, b, _ = cute.arch.block_idx()
        j = tidx
        warp = j // 32
        lane = j % 32
        slot = cache_indices[b]
        has_state = slot >= 0
        row0 = b * T
        nsplit = Fp.shape[0]

        # --- state row j (value column j, all k) -> smem, before the PDL wait --------------------------------------
        hraw = cute.make_rmem_tensor((D,), bf16)
        if has_state:
            cute.autovec_copy(ssm_state[(slot, h, j, None)], hraw)
        else:
            for k in cutlass.range_constexpr(D):
                hraw[k] = bf16(0.0)
        cute.autovec_copy(hraw, sH[(j, None)])

        cq = h * D + j
        ck = QKV // 3 + h * D + j
        cv = 2 * (QKV // 3) + h * D + j
        xq = cute.make_rmem_tensor((T + 3,), Float32)
        xk = cute.make_rmem_tensor((T + 3,), Float32)
        xv = cute.make_rmem_tensor((T + 3,), Float32)
        for w in cutlass.range_constexpr(3):
            if has_state:
                xq[w] = conv_state[(slot, w, cq)].to(Float32)
                xk[w] = conv_state[(slot, w, ck)].to(Float32)
                xv[w] = conv_state[(slot, w, cv)].to(Float32)
            else:
                xq[w] = Float32(0.0)
                xk[w] = Float32(0.0)
                xv[w] = Float32(0.0)

        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        for t in cutlass.range_constexpr(T):
            acc = Float32(0.0)
            for s in range(nsplit):
                acc = acc + Fp[(s, row0 + t, j)]
            sF[(t, j)] = acc.to(bf16).to(Float32)
        if j < T:
            acc = Float32(0.0)
            for s in range(nsplit):
                acc = acc + Fp[(s, row0 + j, FA + h)]
            sBl[j] = acc.to(bf16).to(Float32)

        for i in cutlass.range_constexpr(T):
            xq[3 + i] = P[(row0 + i, cq)].to(Float32)
            xk[3 + i] = P[(row0 + i, ck)].to(Float32)
            xv[3 + i] = P[(row0 + i, cv)].to(Float32)
            sG[(i, j)] = P[(row0 + i, QKV + h * D + j)].to(Float32)
        wq = cute.make_rmem_tensor((4,), Float32)
        wk = cute.make_rmem_tensor((4,), Float32)
        wv = cute.make_rmem_tensor((4,), Float32)
        for w in cutlass.range_constexpr(4):
            wq[w] = conv_w[(cq, w)]
            wk[w] = conv_w[(ck, w)]
            wv[w] = conv_w[(cv, w)]
        for i in cutlass.range_constexpr(T):
            aq = Float32(0.0)
            ak = Float32(0.0)
            av = Float32(0.0)
            for w in cutlass.range_constexpr(4):
                aq = aq + xq[i + w] * wq[w]
                ak = ak + xk[i + w] * wk[w]
                av = av + xv[i + w] * wv[w]
            aq = aq / (Float32(1.0) + cute.math.exp(-aq))
            ak = ak / (Float32(1.0) + cute.math.exp(-ak))
            av = av / (Float32(1.0) + cute.math.exp(-av))
            qb = aq.to(bf16)
            kb = ak.to(bf16)
            vb = av.to(bf16)
            sQ[(i, j)] = qb.to(Float32)
            sK[(i, j)] = kb.to(Float32)
            sV[(i, j)] = vb.to(Float32)
            for w in cutlass.range_constexpr(3):
                conv_window[(b, i, w, cq)] = xq[i + 1 + w].to(bf16)
                conv_window[(b, i, w, ck)] = xk[i + 1 + w].to(bf16)
                conv_window[(b, i, w, cv)] = xv[i + 1 + w].to(bf16)
            if has_state:
                ring_rawv[(slot, h, i, j)] = vb
                ring_rawk[(slot, h, i, j)] = kb
        if has_state:
            for w in cutlass.range_constexpr(3):
                conv_state[(slot, w, cq)] = xq[T + w].to(bf16)
                conv_state[(slot, w, ck)] = xk[T + w].to(bf16)
                conv_state[(slot, w, cv)] = xv[T + w].to(bf16)
        cute.arch.sync_threads()

        # f = F_a @ w_fb^T (column j), per-K log decay gk_t[j], beta_t
        facc = cute.make_rmem_tensor((T,), Float32)
        for t in cutlass.range_constexpr(T):
            facc[t] = Float32(0.0)
        wrow = cute.make_rmem_tensor((8,), bf16)
        wfb_row = w_fb[(h * D + j, None)]
        for c0 in cutlass.range_constexpr(0, D, 8):
            cute.autovec_copy(cute.make_tensor(wfb_row.iterator + c0, cute.make_layout((8,))), wrow)
            wf = wrow.load().to(Float32)
            for c in cutlass.range_constexpr(8):
                wc = wf[c]
                for t in cutlass.range_constexpr(T):
                    facc[t] = facc[t] + sF[(t, c0 + c)] * wc
        a_exp = cute.math.exp(A_log[h])
        dtb = dt_bias[h * D + j]
        gk = cute.make_rmem_tensor((T,), Float32)
        for t in cutlass.range_constexpr(T):
            f = facc[t].to(bf16).to(Float32)
            x = f + dtb
            g_t = Float32(LOWER_BOUND) * (Float32(1.0) / (Float32(1.0) + cute.math.exp(-(a_exp * x))))
            gk[t] = g_t
            if has_state:
                ring_g[(slot, h, t, j)] = g_t
        if j < T:
            beta = Float32(1.0) / (Float32(1.0) + cute.math.exp(-sBl[j]))
            sBeta[j] = beta
            if has_state:
                ring_beta[(slot, h, j)] = beta

        # L2 norms (warp w: steps 2w, 2w + 1)
        for u in cutlass.range_constexpr(2):
            t = warp * 2 + u
            sq = Float32(0.0)
            sk = Float32(0.0)
            for c in cutlass.range_constexpr(4):
                qv = sQ[(t, lane * 4 + c)]
                kv = sK[(t, lane * 4 + c)]
                sq = sq + qv * qv
                sk = sk + kv * kv
            sq = cute.arch.warp_reduction_sum(sq)
            sk = cute.arch.warp_reduction_sum(sk)
            if lane == 0:
                sRq[t] = Float32(1.0) / cute.math.sqrt(sq + Float32(EPS_L2))
                sRk[t] = Float32(1.0) / cute.math.sqrt(sk + Float32(EPS_L2))
        cute.arch.sync_threads()

        # operands: K~_t[j] = e^{G_t[j]} kn_t[j], Q~_t[j] = e^{G_t[j]} qn_t[j], Kc_t[j] = e^{-G_t[j]} kn_t[j]
        G = Float32(0.0)
        for t in cutlass.range_constexpr(T):
            G = G + gk[t]
            eg = cute.math.exp(G)
            emg = cute.math.exp(-G)
            kn = sK[(t, j)] * sRk[t]
            qn = sQ[(t, j)] * sRq[t] * Float32(SCALE)
            sA[(t, j)] = _tf32_bits(kn * eg)
            sA[(T + t, j)] = _tf32_bits(qn * eg)
            sKc[(t, j)] = _tf32_bits(kn * emg)
        cute.arch.sync_threads()

        # --- tensor-core products -------------------------------------------------------------------------------------
        # [Z; R] (16 x 128) = [K~; Q~] (16 x 128) x H_0 (128 x 128); warp w owns value columns 32w .. 32w + 31.
        r_hi = lane // 4
        r_lo = lane % 4
        accs = cute.make_rmem_tensor((4, 4), Float32)
        for i in cutlass.range_constexpr(16):
            accs[i // 4, i % 4] = Float32(0.0)
        for ks in cutlass.range_constexpr(D // 8):
            k0 = ks * 8
            a0 = sA[(r_hi, k0 + r_lo)]
            a1 = sA[(r_hi + T, k0 + r_lo)]
            a2 = sA[(r_hi, k0 + r_lo + 4)]
            a3 = sA[(r_hi + T, k0 + r_lo + 4)]
            for nt in cutlass.range_constexpr(4):
                n0 = warp * 32 + nt * 8
                b0 = _f32_bits(sH[(n0 + r_hi, k0 + r_lo)].to(Float32))
                b1 = _f32_bits(sH[(n0 + r_hi, k0 + r_lo + 4)].to(Float32))
                d0, d1, d2, d3 = _mma_tf32_16x8x8(a0, a1, a2, a3, b0, b1, accs[nt, 0], accs[nt, 1], accs[nt, 2],
                                                  accs[nt, 3], right_exact=True)
                accs[nt, 0] = d0
                accs[nt, 1] = d1
                accs[nt, 2] = d2
                accs[nt, 3] = d3
        for nt in cutlass.range_constexpr(4):
            col = warp * 32 + nt * 8 + 2 * r_lo
            sZ[(r_hi, col)] = accs[nt, 0]
            sZ[(r_hi, col + 1)] = accs[nt, 1]
            sR[(r_hi, col)] = accs[nt, 2]
            sR[(r_hi, col + 1)] = accs[nt, 3]
        # [B; A] (16 x 8) = [K~; Q~] x Kc^T on warp 0
        if warp == 0:
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            for ks in cutlass.range_constexpr(D // 8):
                k0 = ks * 8
                a0 = sA[(r_hi, k0 + r_lo)]
                a1 = sA[(r_hi + T, k0 + r_lo)]
                a2 = sA[(r_hi, k0 + r_lo + 4)]
                a3 = sA[(r_hi + T, k0 + r_lo + 4)]
                b0 = sKc[(r_hi, k0 + r_lo)]
                b1 = sKc[(r_hi, k0 + r_lo + 4)]
                c0, c1, c2, c3 = _mma_tf32_16x8x8(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)
            sAB[(0, r_hi, 2 * r_lo)] = c0
            sAB[(0, r_hi, 2 * r_lo + 1)] = c1
            sAB[(1, r_hi, 2 * r_lo)] = c2
            sAB[(1, r_hi, 2 * r_lo + 1)] = c3
        cute.arch.sync_threads()

        # --- per value column j: the corrections u_t and the outputs o_t ---------------------------------------------
        uu = cute.make_rmem_tensor((T,), Float32)
        ob = cute.make_rmem_tensor((T,), Float32)
        for t in cutlass.range_constexpr(T):
            acc = sV[(t, j)] - sZ[(t, j)]
            for i in cutlass.range_constexpr(t):
                acc = acc - sAB[(0, t, i)] * uu[i]
            uu[t] = sBeta[t] * acc
        for t in cutlass.range_constexpr(T):
            o = sR[(t, j)]
            for i in cutlass.range_constexpr(t + 1):
                o = o + sAB[(1, t, i)] * uu[i]
            ob[t] = o.to(bf16).to(Float32)
        # gated RMSNorm per step (block reductions of the 8 sums of squares at once)
        for t in cutlass.range_constexpr(T):
            ss = cute.arch.warp_reduction_sum(ob[t] * ob[t])
            if lane == 0:
                sRed[(t, warp)] = ss
        cute.arch.sync_threads()
        onorm = o_norm[j].to(Float32)
        for t in cutlass.range_constexpr(T):
            tot = sRed[(t, 0)] + sRed[(t, 1)] + sRed[(t, 2)] + sRed[(t, 3)]
            rstd = Float32(1.0) / cute.math.sqrt(tot * Float32(1.0 / D) + Float32(EPS_NORM))
            g = sG[(t, j)]
            y = ob[t] * rstd * onorm * (Float32(1.0) / (Float32(1.0) + cute.math.exp(-g)))
            Y[(row0 + t, h * D + j)] = y.to(bf16)


# ----------------------------------------------------------------------------------------------------------------------
# Core kernel v2: the WY form again, with a smem diet (4 CTAs / SM), cp.async coalesced state load, f = F_a w_fb^T
# on mma.sync BF16, and per-thread v / g kept in registers.
# ----------------------------------------------------------------------------------------------------------------------
def _cvt_bf16x2(lo: Float32, hi: Float32) -> Int32:
    """Two f32 -> one packed bf16x2 register (round to nearest even), lo in the low half."""
    r = llvm.inline_asm(mlir_T.i32(), [hi.ir_value(), lo.ir_value()], "cvt.rn.bf16x2.f32 $0, $1, $2;", "=r,f,f",
                        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)
    return Int32(r)


def _mma_bf16_16x8x16(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3):
    r = llvm.inline_asm(
        llvm.StructType.get_literal([mlir_T.f32(), mlir_T.f32(), mlir_T.f32(), mlir_T.f32()]),
        [a0.ir_value(), a1.ir_value(), a2.ir_value(), a3.ir_value(), b0.ir_value(), b1.ir_value(),
         c0.ir_value(), c1.ir_value(), c2.ir_value(), c3.ir_value()],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)
    return (Float32(llvm.extractvalue(mlir_T.f32(), r, [0])), Float32(llvm.extractvalue(mlir_T.f32(), r, [1])),
            Float32(llvm.extractvalue(mlir_T.f32(), r, [2])), Float32(llvm.extractvalue(mlir_T.f32(), r, [3])))


def _prefetch_l2(gmem_addr: cutlass.Int64) -> None:
    """prefetch.global.L2 of the 128 B line at gmem_addr (no data returned; purely a cache hint)."""
    llvm.inline_asm(None, [gmem_addr.ir_value()], "prefetch.global.L2 [$0];", "l",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


def _bulk_prefetch_l2(gmem_addr: cutlass.Int64, nbytes: Int32) -> None:
    """cp.async.bulk.prefetch.L2.global of nbytes (a multiple of 16) at gmem_addr (16 B aligned): a cache hint."""
    llvm.inline_asm(None, [gmem_addr.ir_value(), nbytes.ir_value()], "cp.async.bulk.prefetch.L2.global [$0], $1;",
                    "l,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


def _cp_async_16(gmem_addr: cutlass.Int64, smem_addr: Int32) -> None:
    """cp.async.cg of 16 bytes, global -> shared (bypasses L1)."""
    llvm.inline_asm(mlir_T.i32(), [smem_addr.ir_value(), gmem_addr.ir_value()],
                    "{ cp.async.cg.shared.global [$1], [$2], 16; mov.u32 $0, 0; }", "=r,r,l",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


def _ld_cg_v4_f32(gmem_addr: cutlass.Int64):
    """ld.global.cg.v4.f32 (L2, past L1) of 16 aligned bytes -> four Float32."""
    f32 = mlir_T.f32()
    r = llvm.inline_asm(llvm.StructType.get_literal([f32, f32, f32, f32]), [gmem_addr.ir_value()],
                        "ld.global.cg.v4.f32 {$0,$1,$2,$3}, [$4];", "=f,=f,=f,=f,l",
                        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)
    return (Float32(llvm.extractvalue(f32, r, [0])), Float32(llvm.extractvalue(f32, r, [1])),
            Float32(llvm.extractvalue(f32, r, [2])), Float32(llvm.extractvalue(f32, r, [3])))


def _ld_v4_b32(gmem_addr: cutlass.Int64):
    """ld.global.v4.b32 of 16 aligned bytes -> four Int32."""
    i32 = mlir_T.i32()
    r = llvm.inline_asm(llvm.StructType.get_literal([i32, i32, i32, i32]), [gmem_addr.ir_value()],
                        "ld.global.v4.b32 {$0,$1,$2,$3}, [$4];", "=r,=r,=r,=r,l",
                        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)
    return (Int32(llvm.extractvalue(i32, r, [0])), Int32(llvm.extractvalue(i32, r, [1])),
            Int32(llvm.extractvalue(i32, r, [2])), Int32(llvm.extractvalue(i32, r, [3])))


def _st_v4_b32(gmem_addr: cutlass.Int64, a: Int32, b: Int32, c: Int32, d: Int32) -> None:
    """st.global.v4.b32 of 16 aligned bytes."""
    llvm.inline_asm(None, [gmem_addr.ir_value(), a.ir_value(), b.ir_value(), c.ir_value(), d.ir_value()],
                    "st.global.v4.b32 [$0], {$1,$2,$3,$4};", "l,r,r,r,r",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


def _spin_until_ge_f32(gmem_addr: cutlass.Int64, target: Float32) -> None:
    """One thread polls the FP32 counter at gmem_addr with gpu-scope acquire loads until it is >= target (sleeping
    ~256 ns between polls).  Labels inside the brace block are local to it, so the asm can be instantiated freely."""
    llvm.inline_asm(None, [gmem_addr.ir_value(), target.ir_value()],
                    "{\n\t.reg .f32 spin_v;\n\t.reg .pred spin_p;\n\tSPIN_GE_F32:\n\t"
                    "ld.acquire.gpu.global.f32 spin_v, [$0];\n\tsetp.lt.f32 spin_p, spin_v, $1;\n\t"
                    "@spin_p nanosleep.u32 256;\n\t@spin_p bra SPIN_GE_F32;\n}", "l,f",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@cute.jit
def _pf_wo_bulk(wo_flat: cute.Tensor, b, h, j):
    """Core CTA (b, h) = unit u prefetches its contiguous 1 / n_ctas share of w_o (bf16, flat) into L2 for the o_proj:
    one cp.async.bulk.prefetch.L2 by thread 0 (16 B granularity; the base is aligned down to 16 B).  A cache hint
    only: nothing is retained across calls (the next layer's weights evict it)."""
    if j == 0:
        gdx, gdy, _ = cute.arch.grid_dim()
        n_ctas = gdx * gdy
        u = b * gdx + h
        total = Int32(cute.size(wo_flat) * 2)
        chunk = ((total + n_ctas - 1) // n_ctas + 15) // 16 * 16
        off = u * chunk
        if off < total:
            nbytes = cutlass.min(chunk, total - off)
            base = wo_flat.iterator.toint() // 16 * 16
            _bulk_prefetch_l2(base + cutlass.Int64(off), nbytes)


class KdaCoreV2:
    def __init__(self, iket=False, f_bf16=False):
        self.threads = HEAD_DIM
        self.iket = iket
        self.f_bf16 = f_bf16              # F partials tensor is BF16 (the GEMM wrote F directly) instead of FP32

    @cute.jit
    def __call__(self, P: cute.Tensor, Fp: cute.Tensor, w_fb32: cute.Tensor, conv_w: cute.Tensor, A_log: cute.Tensor,
                 dt_bias: cute.Tensor, o_norm: cute.Tensor, conv_state: cute.Tensor, ssm_state: cute.Tensor,
                 cache_indices: cute.Tensor, conv_window: cute.Tensor, ring_rawv: cute.Tensor, ring_rawk: cute.Tensor,
                 ring_g: cute.Tensor, ring_beta: cute.Tensor, Y: cute.Tensor, bs: Int32, stream: cuda.CUstream):
        self.kernel(P, Fp, w_fb32, conv_w, A_log, dt_bias, o_norm, conv_state, ssm_state, cache_indices, conv_window,
                    ring_rawv, ring_rawk, ring_g, ring_beta, Y).launch(
            grid=(HEADS, bs, 1), block=[self.threads, 1, 1], stream=stream, use_pdl=USE_PDL)

    @cute.kernel
    def kernel(self, P: cute.Tensor, Fp: cute.Tensor, w_fb32: cute.Tensor, conv_w: cute.Tensor, A_log: cute.Tensor,
               dt_bias: cute.Tensor, o_norm: cute.Tensor, conv_state: cute.Tensor, ssm_state: cute.Tensor,
               cache_indices: cute.Tensor, conv_window: cute.Tensor, ring_rawv: cute.Tensor, ring_rawk: cute.Tensor,
               ring_g: cute.Tensor, ring_beta: cute.Tensor, Y: cute.Tensor):
        bf16 = cutlass.BFloat16
        D = HEAD_DIM
        T = ROWS
        HP = D + 8          # padded state row (bf16 elements)
        AP = D + 4          # padded operand row (32-bit words)
        FP = D // 2 + 4     # padded F row in bf16 pairs (68 words)

        @cute.struct
        class SharedStorage:
            sH: cute.struct.MemRange[cutlass.BFloat16, D * HP]   # state [v][k], k contiguous
            sA: cute.struct.MemRange[Int32, 2 * T * AP]          # rows 0..7: k (f32 bits, then TF32 K~); 8..15: q / Q~
            sKc: cute.struct.MemRange[Int32, T * AP]             # TF32 bits: e^{-G} kn
            sZ: cute.struct.MemRange[Int32, T * D]               # first: F_a as bf16 pairs [8 x 68]; then Z (f32)
            sR: cute.struct.MemRange[Float32, T * D]             # first: f = F_a w_fb^T (f32); then R
            sAB: cute.struct.MemRange[Float32, 2 * T * T]
            sBl: cute.struct.MemRange[Float32, T]
            sBeta: cute.struct.MemRange[Float32, T]
            sRq: cute.struct.MemRange[Float32, T]
            sRk: cute.struct.MemRange[Float32, T]
            sRed: cute.struct.MemRange[Float32, T * 4]

        smem = utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        sH = st.sH.get_tensor(cute.make_layout((D, D), stride=(HP, 1)))
        sA = st.sA.get_tensor(cute.make_layout((2 * T, D), stride=(AP, 1)))
        sKc = st.sKc.get_tensor(cute.make_layout((T, D), stride=(AP, 1)))
        sF32 = st.sZ.get_tensor(cute.make_layout((T, D // 2), stride=(FP, 1)))
        sZ = cute.make_tensor(cute.recast_ptr(st.sZ.data_ptr(), dtype=Float32), cute.make_layout((T, D), stride=(D, 1)))
        sR = st.sR.get_tensor(cute.make_layout((T, D), stride=(D, 1)))
        sFo = sR
        sAB = st.sAB.get_tensor(cute.make_layout((2, T, T), stride=(T * T, T, 1)))
        lay1 = cute.make_layout((T,), stride=(1,))
        sBl = st.sBl.get_tensor(lay1)
        sBeta = st.sBeta.get_tensor(lay1)
        sRq = st.sRq.get_tensor(lay1)
        sRk = st.sRk.get_tensor(lay1)
        sRed = st.sRed.get_tensor(cute.make_layout((T, 4), stride=(4, 1)))

        tidx, _, _ = cute.arch.thread_idx()
        h, b, _ = cute.arch.block_idx()
        j = tidx
        warp = j // 32
        lane = j % 32
        g_id = lane // 4
        tig = lane % 4
        slot = cache_indices[b]
        has_state = slot >= 0
        row0 = b * T
        nsplit = Fp.shape[0]

        # --- prologue (independent of the previous kernel): the state tile -> smem, conv state, conv weights --------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_push("prologue")
        if has_state:
            gbase = ssm_state[(slot, h, None, None)].iterator.toint()      # byte address of the [128 x 128] tile
            sbase = sH.iterator.toint()
            for i in cutlass.range_constexpr(D // 8):
                c = i * D + j                                              # 16-byte chunk index 0 .. 2047
                row = c // 16
                col = c % 16
                _cp_async_16(gbase + cutlass.Int64(c * 16), sbase + Int32(row * (HP * 2) + col * 16))
        if not has_state:
            zero8 = cute.make_rmem_tensor((8,), bf16)
            for e in cutlass.range_constexpr(8):
                zero8[e] = bf16(0.0)
            for i in cutlass.range_constexpr(D // 8):
                c = i * D + j
                row = c // 16
                col = c % 16
                cute.autovec_copy(zero8, cute.make_tensor(sH[(row, None)].iterator + col * 8, cute.make_layout((8,))))
        cute.arch.cp_async_commit_group()

        cq = h * D + j
        ck = QKV // 3 + h * D + j
        cv = 2 * (QKV // 3) + h * D + j
        xq = cute.make_rmem_tensor((T + 3,), Float32)
        xk = cute.make_rmem_tensor((T + 3,), Float32)
        xv = cute.make_rmem_tensor((T + 3,), Float32)
        for w in cutlass.range_constexpr(3):
            if has_state:
                xq[w] = conv_state[(slot, w, cq)].to(Float32)
                xk[w] = conv_state[(slot, w, ck)].to(Float32)
                xv[w] = conv_state[(slot, w, cv)].to(Float32)
            else:
                xq[w] = Float32(0.0)
                xk[w] = Float32(0.0)
                xv[w] = Float32(0.0)
        wq = cute.make_rmem_tensor((4,), Float32)
        wk = cute.make_rmem_tensor((4,), Float32)
        wv = cute.make_rmem_tensor((4,), Float32)
        for w in cutlass.range_constexpr(4):
            wq[w] = conv_w[(cq, w)]
            wk[w] = conv_w[(ck, w)]
            wv[w] = conv_w[(cv, w)]
        a_exp = cute.math.exp(A_log[h])
        dtb = dt_bias[h * D + j]
        onorm = o_norm[j].to(Float32)

        # --- everything below reads the GEMM outputs ---------------------------------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("pdl_wait")
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("loads_conv")

        # F_a (BF16-rounded sum of the split-K partials) as bf16 pairs for the mma A operand.  Static loops: every
        # partial load is independent and issued up front (a dynamic loop serialized them).
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("f_loads")
        foff = QKVG if self.f_bf16 else 0                 # f_bf16: Fp is the whole [1, N, 6304] P|F tensor
        fp = cute.make_rmem_tensor((T, nsplit), Float32)
        for t in cutlass.range_constexpr(T):
            for sp in cutlass.range_constexpr(nsplit):
                fp[t, sp] = Fp[(sp, row0 + t, foff + j)].to(Float32)
        blp = cute.make_rmem_tensor((nsplit,), Float32)
        if j < T:
            for sp in cutlass.range_constexpr(nsplit):
                blp[sp] = Fp[(sp, row0 + j, foff + FA + h)].to(Float32)
        for t in cutlass.range_constexpr(T):
            acc = Float32(0.0)
            for sp in cutlass.range_constexpr(nsplit):
                acc = acc + fp[t, sp]
            nb = cute.arch.shuffle_sync_bfly(acc, offset=1)
            if lane % 2 == 0:
                sF32[(t, j // 2)] = _cvt_bf16x2(acc, nb)
        if j < T:
            acc = Float32(0.0)
            for sp in cutlass.range_constexpr(nsplit):
                acc = acc + blp[sp]
            sBl[j] = acc.to(bf16).to(Float32)

        # raw projection rows, the output gate, the causal conv (width 4, SiLU), the state / window / ring writes
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("p_loads")
        greg = cute.make_rmem_tensor((T,), Float32)
        vreg = cute.make_rmem_tensor((T,), Float32)
        for i in cutlass.range_constexpr(T):
            xq[3 + i] = P[(row0 + i, cq)].to(Float32)
            xk[3 + i] = P[(row0 + i, ck)].to(Float32)
            xv[3 + i] = P[(row0 + i, cv)].to(Float32)
            greg[i] = P[(row0 + i, QKV + h * D + j)].to(Float32)
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("conv_stores")
        for i in cutlass.range_constexpr(T):
            aq = Float32(0.0)
            ak = Float32(0.0)
            av = Float32(0.0)
            for w in cutlass.range_constexpr(4):
                aq = aq + xq[i + w] * wq[w]
                ak = ak + xk[i + w] * wk[w]
                av = av + xv[i + w] * wv[w]
            aq = aq * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-aq, fastmath=True))
            ak = ak * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-ak, fastmath=True))
            av = av * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-av, fastmath=True))
            qb = aq.to(bf16)
            kb = ak.to(bf16)
            vb = av.to(bf16)
            sA[(i, j)] = _f32_bits(kb.to(Float32))
            sA[(T + i, j)] = _f32_bits(qb.to(Float32))
            vreg[i] = vb.to(Float32)
            for w in cutlass.range_constexpr(3):
                conv_window[(b, i, w, cq)] = xq[i + 1 + w].to(bf16)
                conv_window[(b, i, w, ck)] = xk[i + 1 + w].to(bf16)
                conv_window[(b, i, w, cv)] = xv[i + 1 + w].to(bf16)
            if has_state:
                ring_rawv[(slot, h, i, j)] = vb
                ring_rawk[(slot, h, i, j)] = kb
        if has_state:
            for w in cutlass.range_constexpr(3):
                conv_state[(slot, w, cq)] = xq[T + w].to(bf16)
                conv_state[(slot, w, ck)] = xk[T + w].to(bf16)
                conv_state[(slot, w, cv)] = xv[T + w].to(bf16)
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("state_wait")
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("f_norms")

        # --- f = F_a @ w_fb^T on the tensor cores: warp w computes columns 32w .. 32w + 31 for the 8 steps -----------
        wrow0 = h * D + warp * 32
        for nt in cutlass.range_constexpr(4):
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            n0 = warp * 32 + nt * 8
            for ks in cutlass.range_constexpr(D // 16):
                a0 = sF32[(g_id, ks * 8 + tig)]
                a2 = sF32[(g_id, ks * 8 + 4 + tig)]
                b0 = w_fb32[(wrow0 + nt * 8 + g_id, ks * 8 + tig)]
                b1 = w_fb32[(wrow0 + nt * 8 + g_id, ks * 8 + 4 + tig)]
                c0, c1, c2, c3 = _mma_bf16_16x8x16(a0, a0, a2, a2, b0, b1, c0, c1, c2, c3)
            sFo[(g_id, n0 + 2 * tig)] = c0
            sFo[(g_id, n0 + 2 * tig + 1)] = c1
        # L2 norms of q_t, k_t (warp w: steps 2w, 2w + 1); sA holds f32 bit patterns
        for u in cutlass.range_constexpr(2):
            t = warp * 2 + u
            sq = Float32(0.0)
            sk = Float32(0.0)
            for c in cutlass.range_constexpr(4):
                kv = Float32(llvm.bitcast(mlir_T.f32(), sA[(t, lane * 4 + c)].ir_value()))
                qv = Float32(llvm.bitcast(mlir_T.f32(), sA[(T + t, lane * 4 + c)].ir_value()))
                sq = sq + qv * qv
                sk = sk + kv * kv
            sq = cute.arch.warp_reduction_sum(sq)
            sk = cute.arch.warp_reduction_sum(sk)
            if lane == 0:
                sRq[t] = cute.math.rsqrt(sq + Float32(EPS_L2), fastmath=True)
                sRk[t] = cute.math.rsqrt(sk + Float32(EPS_L2), fastmath=True)
        cute.arch.sync_threads()

        # --- per-K log decay, beta, the TF32 operands (in place) -----------------------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("gates")
        G = Float32(0.0)
        for t in cutlass.range_constexpr(T):
            f = sFo[(t, j)].to(bf16).to(Float32)
            x = f + dtb
            g_t = Float32(LOWER_BOUND) * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-(a_exp * x), fastmath=True))
            if has_state:
                ring_g[(slot, h, t, j)] = g_t
            G = G + g_t
            eg = cute.math.exp(G, fastmath=True)
            emg = cute.math.exp(-G, fastmath=True)
            kv = Float32(llvm.bitcast(mlir_T.f32(), sA[(t, j)].ir_value()))
            qv = Float32(llvm.bitcast(mlir_T.f32(), sA[(T + t, j)].ir_value()))
            kn = kv * sRk[t]
            qn = qv * sRq[t] * Float32(SCALE)
            sA[(t, j)] = _tf32_bits(kn * eg)
            sA[(T + t, j)] = _tf32_bits(qn * eg)
            sKc[(t, j)] = _tf32_bits(kn * emg)
        if j < T:
            beta = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-sBl[j], fastmath=True))
            sBeta[j] = beta
            if has_state:
                ring_beta[(slot, h, j)] = beta
        cute.arch.sync_threads()

        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("zr_mma")
        accs = cute.make_rmem_tensor((4, 4), Float32)
        for i in cutlass.range_constexpr(16):
            accs[i // 4, i % 4] = Float32(0.0)
        for ks in cutlass.range_constexpr(D // 8):
            k0 = ks * 8
            a0 = sA[(g_id, k0 + tig)]
            a1 = sA[(g_id + T, k0 + tig)]
            a2 = sA[(g_id, k0 + tig + 4)]
            a3 = sA[(g_id + T, k0 + tig + 4)]
            for nt in cutlass.range_constexpr(4):
                n0 = warp * 32 + nt * 8
                b0 = _f32_bits(sH[(n0 + g_id, k0 + tig)].to(Float32))
                b1 = _f32_bits(sH[(n0 + g_id, k0 + tig + 4)].to(Float32))
                d0, d1, d2, d3 = _mma_tf32_16x8x8(a0, a1, a2, a3, b0, b1, accs[nt, 0], accs[nt, 1], accs[nt, 2],
                                                  accs[nt, 3], right_exact=True)
                accs[nt, 0] = d0
                accs[nt, 1] = d1
                accs[nt, 2] = d2
                accs[nt, 3] = d3
        for nt in cutlass.range_constexpr(4):
            col = warp * 32 + nt * 8 + 2 * tig
            sZ[(g_id, col)] = accs[nt, 0]
            sZ[(g_id, col + 1)] = accs[nt, 1]
            sR[(g_id, col)] = accs[nt, 2]
            sR[(g_id, col + 1)] = accs[nt, 3]
        if warp == 0:
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            for ks in cutlass.range_constexpr(D // 8):
                k0 = ks * 8
                a0 = sA[(g_id, k0 + tig)]
                a1 = sA[(g_id + T, k0 + tig)]
                a2 = sA[(g_id, k0 + tig + 4)]
                a3 = sA[(g_id + T, k0 + tig + 4)]
                b0 = sKc[(g_id, k0 + tig)]
                b1 = sKc[(g_id, k0 + tig + 4)]
                c0, c1, c2, c3 = _mma_tf32_16x8x8(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)
            sAB[(0, g_id, 2 * tig)] = c0
            sAB[(0, g_id, 2 * tig + 1)] = c1
            sAB[(1, g_id, 2 * tig)] = c2
            sAB[(1, g_id, 2 * tig + 1)] = c3
        cute.arch.sync_threads()

        # --- per value column j: corrections u_t, outputs o_t, gated RMSNorm ---------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("epilogue")
        uu = cute.make_rmem_tensor((T,), Float32)
        ob = cute.make_rmem_tensor((T,), Float32)
        for t in cutlass.range_constexpr(T):
            acc = vreg[t] - sZ[(t, j)]
            for i in cutlass.range_constexpr(t):
                acc = acc - sAB[(0, t, i)] * uu[i]
            uu[t] = sBeta[t] * acc
        for t in cutlass.range_constexpr(T):
            o = sR[(t, j)]
            for i in cutlass.range_constexpr(t + 1):
                o = o + sAB[(1, t, i)] * uu[i]
            ob[t] = o.to(bf16).to(Float32)
        for t in cutlass.range_constexpr(T):
            ss = cute.arch.warp_reduction_sum(ob[t] * ob[t])
            if lane == 0:
                sRed[(t, warp)] = ss
        cute.arch.sync_threads()
        for t in cutlass.range_constexpr(T):
            tot = sRed[(t, 0)] + sRed[(t, 1)] + sRed[(t, 2)] + sRed[(t, 3)]
            rstd = cute.math.rsqrt(tot * Float32(1.0 / D) + Float32(EPS_NORM), fastmath=True)
            y = ob[t] * rstd * onorm * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-greg[t], fastmath=True))
            Y[(row0 + t, h * D + j)] = y.to(bf16)
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()


# ----------------------------------------------------------------------------------------------------------------------
# Core kernel v3: as v2, but F = hidden w_bfa^T (BF16) and f = F_a w_fb^T (BF16) come from two small GEMMs that run
# beside the qkvg GEMM, so the per-CTA chain is: state + conv-state prologue -> P rows / f / beta loads -> conv ->
# norms -> gates -> TF32 products -> corrections -> gated RMSNorm.
# ----------------------------------------------------------------------------------------------------------------------
class KdaCoreV5:
    """Core v2 with the w_fb head slice staged through the state-tile smem region in the prologue (the f mma reads
    its B fragments from smem); the recurrent state is loaded into that region only after the f mma."""
    def __init__(self, iket=False, f_bf16=False, state_tma=False):
        self.threads = HEAD_DIM
        self.iket = iket
        self.state_tma = state_tma
        self.f_bf16 = f_bf16              # F partials tensor is BF16 (the GEMM wrote F directly) instead of FP32

    @cute.jit
    def __call__(self, P: cute.Tensor, Fp: cute.Tensor, w_fb32: cute.Tensor, conv_w: cute.Tensor, A_log: cute.Tensor,
                 dt_bias: cute.Tensor, o_norm: cute.Tensor, conv_state: cute.Tensor, ssm_state: cute.Tensor,
                 cache_indices: cute.Tensor, conv_window: cute.Tensor, ring_rawv: cute.Tensor, ring_rawk: cute.Tensor,
                 ring_g: cute.Tensor, ring_beta: cute.Tensor, Y: cute.Tensor, bs: Int32, stream: cuda.CUstream):
        state_atom = None
        state_tensor = ssm_state
        if cutlass.const_expr(self.state_tma):
            state_view = cute.make_tensor(ssm_state.iterator, cute.select(ssm_state.layout, mode=[2, 3, 1, 0]))
            state_layout = cute.tile_to_shape(tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128,
                                                                           cutlass.BFloat16), (128, 128), order=(0, 1))
            state_atom, state_tensor = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), state_view,
                                                                   state_layout, (128, 128))
        self.kernel(P, Fp, w_fb32, conv_w, A_log, dt_bias, o_norm, conv_state, ssm_state, cache_indices, conv_window,
                    ring_rawv, ring_rawk, ring_g, ring_beta, Y, state_atom, state_tensor).launch(
            grid=(HEADS, bs, 1), block=[self.threads, 1, 1], stream=stream, use_pdl=USE_PDL)

    @cute.kernel
    def kernel(self, P: cute.Tensor, Fp: cute.Tensor, w_fb32: cute.Tensor, conv_w: cute.Tensor, A_log: cute.Tensor,
               dt_bias: cute.Tensor, o_norm: cute.Tensor, conv_state: cute.Tensor, ssm_state: cute.Tensor,
               cache_indices: cute.Tensor, conv_window: cute.Tensor, ring_rawv: cute.Tensor, ring_rawk: cute.Tensor,
               ring_g: cute.Tensor, ring_beta: cute.Tensor, Y: cute.Tensor, state_atom,
               state_tensor: cute.Tensor):
        bf16 = cutlass.BFloat16
        D = HEAD_DIM
        T = ROWS
        HP = D + 8          # padded state row (bf16 elements)
        AP = D + 4          # padded operand row (32-bit words)
        FP = D // 2 + 4     # padded F row in bf16 pairs (68 words)

        @cute.struct
        class SharedStorage:
            sH: cute.struct.MemRange[cutlass.BFloat16, D * HP]   # state [v][k], k contiguous
            sA: cute.struct.MemRange[Int32, 2 * T * AP]          # rows 0..7: k (f32 bits, then TF32 K~); 8..15: q / Q~
            sKc: cute.struct.MemRange[Int32, T * AP]             # TF32 bits: e^{-G} kn
            sZ: cute.struct.MemRange[Int32, T * D]               # first: F_a as bf16 pairs [8 x 68]; then Z (f32)
            sR: cute.struct.MemRange[Float32, T * D]             # first: f = F_a w_fb^T (f32); then R
            sAB: cute.struct.MemRange[Float32, 2 * T * T]
            sBl: cute.struct.MemRange[Float32, T]
            sBeta: cute.struct.MemRange[Float32, T]
            sRq: cute.struct.MemRange[Float32, T]
            sRk: cute.struct.MemRange[Float32, T]
            sRed: cute.struct.MemRange[Float32, T * 4]

        smem = utils.SmemAllocator()
        st = smem.allocate(SharedStorage, byte_alignment=128 if self.state_tma else 1)
        sH = st.sH.get_tensor(cute.make_layout((D, D), stride=(HP, 1)))
        sA = st.sA.get_tensor(cute.make_layout((2 * T, D), stride=(AP, 1)))
        sKc = st.sKc.get_tensor(cute.make_layout((T, D), stride=(AP, 1)))
        sF32 = st.sZ.get_tensor(cute.make_layout((T, D // 2), stride=(FP, 1)))
        sZ = cute.make_tensor(cute.recast_ptr(st.sZ.data_ptr(), dtype=Float32), cute.make_layout((T, D), stride=(D, 1)))
        sR = st.sR.get_tensor(cute.make_layout((T, D), stride=(D, 1)))
        sFo = sR
        sAB = st.sAB.get_tensor(cute.make_layout((2, T, T), stride=(T * T, T, 1)))
        lay1 = cute.make_layout((T,), stride=(1,))
        sBl = st.sBl.get_tensor(lay1)
        sBeta = st.sBeta.get_tensor(lay1)
        sRq = st.sRq.get_tensor(lay1)
        sRk = st.sRk.get_tensor(lay1)
        sRed = st.sRed.get_tensor(cute.make_layout((T, 4), stride=(4, 1)))

        tidx, _, _ = cute.arch.thread_idx()
        h, b, _ = cute.arch.block_idx()
        j = tidx
        warp = j // 32
        lane = j % 32
        g_id = lane // 4
        tig = lane % 4
        slot = cache_indices[b]
        has_state = slot >= 0
        row0 = b * T
        nsplit = Fp.shape[0]

        # --- prologue (independent of the previous kernel): the state tile -> smem, conv state, conv weights --------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_push("prologue")
        # w_fb's head slice (128 rows x 256 B) -> the state-tile region (rows padded to 272 B, like the state)
        sbase = sH.iterator.toint()
        wbase = w_fb32[(h * D, None)].iterator.toint()
        for i in cutlass.range_constexpr(D // 8):
            c = i * D + j                                                  # 16-byte chunk index 0 .. 2047
            row = c // 16
            col = c % 16
            _cp_async_16(wbase + cutlass.Int64(c * 16), sbase + Int32(row * (HP * 2) + col * 16))
        cute.arch.cp_async_commit_group()
        sWf = cute.make_tensor(cute.recast_ptr(st.sH.data_ptr(), dtype=Int32),
                               cute.make_layout((D, HP // 2), stride=(HP // 2, 1)))

        cq = h * D + j
        ck = QKV // 3 + h * D + j
        cv = 2 * (QKV // 3) + h * D + j
        xq = cute.make_rmem_tensor((T + 3,), Float32)
        xk = cute.make_rmem_tensor((T + 3,), Float32)
        xv = cute.make_rmem_tensor((T + 3,), Float32)
        for w in cutlass.range_constexpr(3):
            if has_state:
                xq[w] = conv_state[(slot, w, cq)].to(Float32)
                xk[w] = conv_state[(slot, w, ck)].to(Float32)
                xv[w] = conv_state[(slot, w, cv)].to(Float32)
            else:
                xq[w] = Float32(0.0)
                xk[w] = Float32(0.0)
                xv[w] = Float32(0.0)
        wq = cute.make_rmem_tensor((4,), Float32)
        wk = cute.make_rmem_tensor((4,), Float32)
        wv = cute.make_rmem_tensor((4,), Float32)
        for w in cutlass.range_constexpr(4):
            wq[w] = conv_w[(cq, w)]
            wk[w] = conv_w[(ck, w)]
            wv[w] = conv_w[(cv, w)]
        a_exp = cute.math.exp(A_log[h])
        dtb = dt_bias[h * D + j]
        onorm = o_norm[j].to(Float32)

        # --- everything below reads the GEMM outputs ---------------------------------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("pdl_wait")
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("loads_conv")

        # F_a (BF16-rounded sum of the split-K partials) as bf16 pairs for the mma A operand.  Static loops: every
        # partial load is independent and issued up front (a dynamic loop serialized them).
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("f_loads")
        foff = QKVG if self.f_bf16 else 0                 # f_bf16: Fp is the whole [1, N, 6304] P|F tensor
        fp = cute.make_rmem_tensor((T, nsplit), Float32)
        for t in cutlass.range_constexpr(T):
            for sp in cutlass.range_constexpr(nsplit):
                fp[t, sp] = Fp[(sp, row0 + t, foff + j)].to(Float32)
        blp = cute.make_rmem_tensor((nsplit,), Float32)
        if j < T:
            for sp in cutlass.range_constexpr(nsplit):
                blp[sp] = Fp[(sp, row0 + j, foff + FA + h)].to(Float32)
        for t in cutlass.range_constexpr(T):
            acc = Float32(0.0)
            for sp in cutlass.range_constexpr(nsplit):
                acc = acc + fp[t, sp]
            nb = cute.arch.shuffle_sync_bfly(acc, offset=1)
            if lane % 2 == 0:
                sF32[(t, j // 2)] = _cvt_bf16x2(acc, nb)
        if j < T:
            acc = Float32(0.0)
            for sp in cutlass.range_constexpr(nsplit):
                acc = acc + blp[sp]
            sBl[j] = acc.to(bf16).to(Float32)

        # raw projection rows, the output gate, the causal conv (width 4, SiLU), the state / window / ring writes
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("p_loads")
        greg = cute.make_rmem_tensor((T,), Float32)
        vreg = cute.make_rmem_tensor((T,), Float32)
        for i in cutlass.range_constexpr(T):
            xq[3 + i] = P[(row0 + i, cq)].to(Float32)
            xk[3 + i] = P[(row0 + i, ck)].to(Float32)
            xv[3 + i] = P[(row0 + i, cv)].to(Float32)
            greg[i] = P[(row0 + i, QKV + h * D + j)].to(Float32)
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("conv_stores")
        for i in cutlass.range_constexpr(T):
            aq = Float32(0.0)
            ak = Float32(0.0)
            av = Float32(0.0)
            for w in cutlass.range_constexpr(4):
                aq = aq + xq[i + w] * wq[w]
                ak = ak + xk[i + w] * wk[w]
                av = av + xv[i + w] * wv[w]
            aq = aq * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-aq, fastmath=True))
            ak = ak * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-ak, fastmath=True))
            av = av * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-av, fastmath=True))
            qb = aq.to(bf16)
            kb = ak.to(bf16)
            vb = av.to(bf16)
            sA[(i, j)] = _f32_bits(kb.to(Float32))
            sA[(T + i, j)] = _f32_bits(qb.to(Float32))
            vreg[i] = vb.to(Float32)
            for w in cutlass.range_constexpr(3):
                conv_window[(b, i, w, cq)] = xq[i + 1 + w].to(bf16)
                conv_window[(b, i, w, ck)] = xk[i + 1 + w].to(bf16)
                conv_window[(b, i, w, cv)] = xv[i + 1 + w].to(bf16)
            if has_state:
                ring_rawv[(slot, h, i, j)] = vb
                ring_rawk[(slot, h, i, j)] = kb
        if has_state:
            for w in cutlass.range_constexpr(3):
                conv_state[(slot, w, cq)] = xq[T + w].to(bf16)
                conv_state[(slot, w, ck)] = xk[T + w].to(bf16)
                conv_state[(slot, w, cv)] = xv[T + w].to(bf16)
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("state_wait")
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("f_norms")

        # --- f = F_a @ w_fb^T on the tensor cores: warp w computes columns 32w .. 32w + 31 for the 8 steps -----------
        wrow0 = h * D + warp * 32
        for nt in cutlass.range_constexpr(4):
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            n0 = warp * 32 + nt * 8
            for ks in cutlass.range_constexpr(D // 16):
                a0 = sF32[(g_id, ks * 8 + tig)]
                a2 = sF32[(g_id, ks * 8 + 4 + tig)]
                b0 = sWf[(warp * 32 + nt * 8 + g_id, ks * 8 + tig)]
                b1 = sWf[(warp * 32 + nt * 8 + g_id, ks * 8 + 4 + tig)]
                c0, c1, c2, c3 = _mma_bf16_16x8x16(a0, a0, a2, a2, b0, b1, c0, c1, c2, c3)
            sFo[(g_id, n0 + 2 * tig)] = c0
            sFo[(g_id, n0 + 2 * tig + 1)] = c1
        # L2 norms of q_t, k_t (warp w: steps 2w, 2w + 1); sA holds f32 bit patterns
        for u in cutlass.range_constexpr(2):
            t = warp * 2 + u
            sq = Float32(0.0)
            sk = Float32(0.0)
            for c in cutlass.range_constexpr(4):
                kv = Float32(llvm.bitcast(mlir_T.f32(), sA[(t, lane * 4 + c)].ir_value()))
                qv = Float32(llvm.bitcast(mlir_T.f32(), sA[(T + t, lane * 4 + c)].ir_value()))
                sq = sq + qv * qv
                sk = sk + kv * kv
            sq = cute.arch.warp_reduction_sum(sq)
            sk = cute.arch.warp_reduction_sum(sk)
            if lane == 0:
                sRq[t] = cute.math.rsqrt(sq + Float32(EPS_L2), fastmath=True)
                sRk[t] = cute.math.rsqrt(sk + Float32(EPS_L2), fastmath=True)
        if cutlass.const_expr(self.state_tma):
            # The weight slice is dead after the barrier. Reuse its storage with a compact 128-B TMA swizzle;
            # padded rows would turn a 32-KiB transfer into 128 separate TMA instructions.
            state_layout = cute.tile_to_shape(tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128,
                                                                           bf16), (D, D), order=(0, 1))
            sH = cute.make_tensor(cute.recast_ptr(st.sH.data_ptr(), state_layout.inner), state_layout.outer)
            state_bar = smem.allocate(cutlass.Int64, byte_alignment=8)
            if j == 0:
                cute.arch.mbarrier_init(state_bar, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()                       # every warp is done with the w_fb slice: load the state
        if cutlass.const_expr(self.state_tma):
            if has_state:
                gH = cute.local_tile(state_tensor, (D, D), (0, 0, h, slot))
                tHsH, tHgH = cpasync.tma_partition(state_atom, 0, cute.make_layout(1),
                                                    cute.group_modes(sH, 0, 2), cute.group_modes(gH, 0, 2))
                if warp == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(state_bar, D * D * 2)
                    cute.copy(state_atom, tHgH, tHsH, tma_bar_ptr=state_bar)
            else:
                for i in cutlass.range_constexpr(D):
                    sH[(i, j)] = bf16(0.0)
        else:
            if has_state:
                gbase = ssm_state[(slot, h, None, None)].iterator.toint()
                for i in cutlass.range_constexpr(D // 8):
                    c = i * D + j
                    row = c // 16
                    col = c % 16
                    _cp_async_16(gbase + cutlass.Int64(c * 16), sbase + Int32(row * (HP * 2) + col * 16))
            if not has_state:
                zero8 = cute.make_rmem_tensor((8,), bf16)
                for e in cutlass.range_constexpr(8):
                    zero8[e] = bf16(0.0)
                for i in cutlass.range_constexpr(D // 8):
                    c = i * D + j
                    row = c // 16
                    col = c % 16
                    cute.autovec_copy(zero8, cute.make_tensor(sH[(row, None)].iterator + col * 8, cute.make_layout((8,))))
            cute.arch.cp_async_commit_group()

        # --- per-K log decay, beta, the TF32 operands (in place) -----------------------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("gates")
        G = Float32(0.0)
        for t in cutlass.range_constexpr(T):
            f = sFo[(t, j)].to(bf16).to(Float32)
            x = f + dtb
            g_t = Float32(LOWER_BOUND) * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-(a_exp * x), fastmath=True))
            if has_state:
                ring_g[(slot, h, t, j)] = g_t
            G = G + g_t
            eg = cute.math.exp(G, fastmath=True)
            emg = cute.math.exp(-G, fastmath=True)
            kv = Float32(llvm.bitcast(mlir_T.f32(), sA[(t, j)].ir_value()))
            qv = Float32(llvm.bitcast(mlir_T.f32(), sA[(T + t, j)].ir_value()))
            kn = kv * sRk[t]
            qn = qv * sRq[t] * Float32(SCALE)
            sA[(t, j)] = _tf32_bits(kn * eg)
            sA[(T + t, j)] = _tf32_bits(qn * eg)
            sKc[(t, j)] = _tf32_bits(kn * emg)
        if j < T:
            beta = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-sBl[j], fastmath=True))
            sBeta[j] = beta
            if has_state:
                ring_beta[(slot, h, j)] = beta
        if cutlass.const_expr(self.state_tma):
            if has_state:
                cute.arch.mbarrier_wait(state_bar, 0)
        else:
            cute.arch.cp_async_wait_group(0)           # the state tile
        cute.arch.sync_threads()

        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("zr_mma")
        accs = cute.make_rmem_tensor((4, 4), Float32)
        for i in cutlass.range_constexpr(16):
            accs[i // 4, i % 4] = Float32(0.0)
        for ks in cutlass.range_constexpr(D // 8):
            k0 = ks * 8
            a0 = sA[(g_id, k0 + tig)]
            a1 = sA[(g_id + T, k0 + tig)]
            a2 = sA[(g_id, k0 + tig + 4)]
            a3 = sA[(g_id + T, k0 + tig + 4)]
            for nt in cutlass.range_constexpr(4):
                n0 = warp * 32 + nt * 8
                b0 = _f32_bits(sH[(n0 + g_id, k0 + tig)].to(Float32))
                b1 = _f32_bits(sH[(n0 + g_id, k0 + tig + 4)].to(Float32))
                d0, d1, d2, d3 = _mma_tf32_16x8x8(a0, a1, a2, a3, b0, b1, accs[nt, 0], accs[nt, 1], accs[nt, 2],
                                                  accs[nt, 3], right_exact=True)
                accs[nt, 0] = d0
                accs[nt, 1] = d1
                accs[nt, 2] = d2
                accs[nt, 3] = d3
        for nt in cutlass.range_constexpr(4):
            col = warp * 32 + nt * 8 + 2 * tig
            sZ[(g_id, col)] = accs[nt, 0]
            sZ[(g_id, col + 1)] = accs[nt, 1]
            sR[(g_id, col)] = accs[nt, 2]
            sR[(g_id, col + 1)] = accs[nt, 3]
        if warp == 0:
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            for ks in cutlass.range_constexpr(D // 8):
                k0 = ks * 8
                a0 = sA[(g_id, k0 + tig)]
                a1 = sA[(g_id + T, k0 + tig)]
                a2 = sA[(g_id, k0 + tig + 4)]
                a3 = sA[(g_id + T, k0 + tig + 4)]
                b0 = sKc[(g_id, k0 + tig)]
                b1 = sKc[(g_id, k0 + tig + 4)]
                c0, c1, c2, c3 = _mma_tf32_16x8x8(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)
            sAB[(0, g_id, 2 * tig)] = c0
            sAB[(0, g_id, 2 * tig + 1)] = c1
            sAB[(1, g_id, 2 * tig)] = c2
            sAB[(1, g_id, 2 * tig + 1)] = c3
        cute.arch.sync_threads()

        # --- per value column j: corrections u_t, outputs o_t, gated RMSNorm ---------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("epilogue")
        uu = cute.make_rmem_tensor((T,), Float32)
        ob = cute.make_rmem_tensor((T,), Float32)
        for t in cutlass.range_constexpr(T):
            acc = vreg[t] - sZ[(t, j)]
            for i in cutlass.range_constexpr(t):
                acc = acc - sAB[(0, t, i)] * uu[i]
            uu[t] = sBeta[t] * acc
        for t in cutlass.range_constexpr(T):
            o = sR[(t, j)]
            for i in cutlass.range_constexpr(t + 1):
                o = o + sAB[(1, t, i)] * uu[i]
            ob[t] = o.to(bf16).to(Float32)
        for t in cutlass.range_constexpr(T):
            ss = cute.arch.warp_reduction_sum(ob[t] * ob[t])
            if lane == 0:
                sRed[(t, warp)] = ss
        cute.arch.sync_threads()
        for t in cutlass.range_constexpr(T):
            tot = sRed[(t, 0)] + sRed[(t, 1)] + sRed[(t, 2)] + sRed[(t, 3)]
            rstd = cute.math.rsqrt(tot * Float32(1.0 / D) + Float32(EPS_NORM), fastmath=True)
            y = ob[t] * rstd * onorm * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-greg[t], fastmath=True))
            Y[(row0 + t, h * D + j)] = y.to(bf16)
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()


# ----------------------------------------------------------------------------------------------------------------------
# Core kernel v3: as v2, but F = hidden w_bfa^T (BF16) and f = F_a w_fb^T (BF16) come from two small GEMMs that run
# beside the qkvg GEMM, so the per-CTA chain is: state + conv-state prologue -> P rows / f / beta loads -> conv ->
# norms -> gates -> TF32 products -> corrections -> gated RMSNorm.
# ----------------------------------------------------------------------------------------------------------------------
class KdaCoreV2S:
    """Core v2 reading the split-K FP32 partials [S, Mpad, 6304] of the [qkvg | bfa] GEMM instead of BF16 P."""
    def __init__(self, iket=False):
        self.threads = HEAD_DIM
        self.iket = iket

    @cute.jit
    def __call__(self, P: cute.Tensor, Fp: cute.Tensor, w_fb32: cute.Tensor, conv_w: cute.Tensor, A_log: cute.Tensor,
                 dt_bias: cute.Tensor, o_norm: cute.Tensor, conv_state: cute.Tensor, ssm_state: cute.Tensor,
                 cache_indices: cute.Tensor, conv_window: cute.Tensor, ring_rawv: cute.Tensor, ring_rawk: cute.Tensor,
                 ring_g: cute.Tensor, ring_beta: cute.Tensor, Y: cute.Tensor, bs: Int32, stream: cuda.CUstream):
        self.kernel(P, Fp, w_fb32, conv_w, A_log, dt_bias, o_norm, conv_state, ssm_state, cache_indices, conv_window,
                    ring_rawv, ring_rawk, ring_g, ring_beta, Y).launch(
            grid=(HEADS, bs, 1), block=[self.threads, 1, 1], stream=stream, use_pdl=USE_PDL)

    @cute.kernel
    def kernel(self, P: cute.Tensor, Fp: cute.Tensor, w_fb32: cute.Tensor, conv_w: cute.Tensor, A_log: cute.Tensor,
               dt_bias: cute.Tensor, o_norm: cute.Tensor, conv_state: cute.Tensor, ssm_state: cute.Tensor,
               cache_indices: cute.Tensor, conv_window: cute.Tensor, ring_rawv: cute.Tensor, ring_rawk: cute.Tensor,
               ring_g: cute.Tensor, ring_beta: cute.Tensor, Y: cute.Tensor):
        bf16 = cutlass.BFloat16
        D = HEAD_DIM
        T = ROWS
        HP = D + 8          # padded state row (bf16 elements)
        AP = D + 4          # padded operand row (32-bit words)
        FP = D // 2 + 4     # padded F row in bf16 pairs (68 words)

        @cute.struct
        class SharedStorage:
            sH: cute.struct.MemRange[cutlass.BFloat16, D * HP]   # state [v][k], k contiguous
            sA: cute.struct.MemRange[Int32, 2 * T * AP]          # rows 0..7: k (f32 bits, then TF32 K~); 8..15: q / Q~
            sKc: cute.struct.MemRange[Int32, T * AP]             # TF32 bits: e^{-G} kn
            sZ: cute.struct.MemRange[Int32, T * D]               # first: F_a as bf16 pairs [8 x 68]; then Z (f32)
            sR: cute.struct.MemRange[Float32, T * D]             # first: f = F_a w_fb^T (f32); then R
            sAB: cute.struct.MemRange[Float32, 2 * T * T]
            sBl: cute.struct.MemRange[Float32, T]
            sBeta: cute.struct.MemRange[Float32, T]
            sRq: cute.struct.MemRange[Float32, T]
            sRk: cute.struct.MemRange[Float32, T]
            sRed: cute.struct.MemRange[Float32, T * 4]

        smem = utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        sH = st.sH.get_tensor(cute.make_layout((D, D), stride=(HP, 1)))
        sA = st.sA.get_tensor(cute.make_layout((2 * T, D), stride=(AP, 1)))
        sKc = st.sKc.get_tensor(cute.make_layout((T, D), stride=(AP, 1)))
        sF32 = st.sZ.get_tensor(cute.make_layout((T, D // 2), stride=(FP, 1)))
        sZ = cute.make_tensor(cute.recast_ptr(st.sZ.data_ptr(), dtype=Float32), cute.make_layout((T, D), stride=(D, 1)))
        sR = st.sR.get_tensor(cute.make_layout((T, D), stride=(D, 1)))
        sFo = sR
        sAB = st.sAB.get_tensor(cute.make_layout((2, T, T), stride=(T * T, T, 1)))
        lay1 = cute.make_layout((T,), stride=(1,))
        sBl = st.sBl.get_tensor(lay1)
        sBeta = st.sBeta.get_tensor(lay1)
        sRq = st.sRq.get_tensor(lay1)
        sRk = st.sRk.get_tensor(lay1)
        sRed = st.sRed.get_tensor(cute.make_layout((T, 4), stride=(4, 1)))

        tidx, _, _ = cute.arch.thread_idx()
        h, b, _ = cute.arch.block_idx()
        j = tidx
        warp = j // 32
        lane = j % 32
        g_id = lane // 4
        tig = lane % 4
        slot = cache_indices[b]
        has_state = slot >= 0
        row0 = b * T
        nsplit = P.shape[0]

        # --- prologue (independent of the previous kernel): the state tile -> smem, conv state, conv weights --------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_push("prologue")
        if has_state:
            gbase = ssm_state[(slot, h, None, None)].iterator.toint()      # byte address of the [128 x 128] tile
            sbase = sH.iterator.toint()
            for i in cutlass.range_constexpr(D // 8):
                c = i * D + j                                              # 16-byte chunk index 0 .. 2047
                row = c // 16
                col = c % 16
                _cp_async_16(gbase + cutlass.Int64(c * 16), sbase + Int32(row * (HP * 2) + col * 16))
        if not has_state:
            zero8 = cute.make_rmem_tensor((8,), bf16)
            for e in cutlass.range_constexpr(8):
                zero8[e] = bf16(0.0)
            for i in cutlass.range_constexpr(D // 8):
                c = i * D + j
                row = c // 16
                col = c % 16
                cute.autovec_copy(zero8, cute.make_tensor(sH[(row, None)].iterator + col * 8, cute.make_layout((8,))))
        cute.arch.cp_async_commit_group()

        cq = h * D + j
        ck = QKV // 3 + h * D + j
        cv = 2 * (QKV // 3) + h * D + j
        xq = cute.make_rmem_tensor((T + 3,), Float32)
        xk = cute.make_rmem_tensor((T + 3,), Float32)
        xv = cute.make_rmem_tensor((T + 3,), Float32)
        for w in cutlass.range_constexpr(3):
            if has_state:
                xq[w] = conv_state[(slot, w, cq)].to(Float32)
                xk[w] = conv_state[(slot, w, ck)].to(Float32)
                xv[w] = conv_state[(slot, w, cv)].to(Float32)
            else:
                xq[w] = Float32(0.0)
                xk[w] = Float32(0.0)
                xv[w] = Float32(0.0)
        wq = cute.make_rmem_tensor((4,), Float32)
        wk = cute.make_rmem_tensor((4,), Float32)
        wv = cute.make_rmem_tensor((4,), Float32)
        for w in cutlass.range_constexpr(4):
            wq[w] = conv_w[(cq, w)]
            wk[w] = conv_w[(ck, w)]
            wv[w] = conv_w[(cv, w)]
        a_exp = cute.math.exp(A_log[h])
        dtb = dt_bias[h * D + j]
        onorm = o_norm[j].to(Float32)

        # --- everything below reads the GEMM outputs ---------------------------------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("pdl_wait")
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("loads_conv")

        # F_a (BF16-rounded sum of the split-K partials) as bf16 pairs for the mma A operand.  Static loops: every
        # partial load is independent and issued up front (a dynamic loop serialized them).
        fp = cute.make_rmem_tensor((T, nsplit), Float32)
        for t in cutlass.range_constexpr(T):
            for sp in cutlass.range_constexpr(nsplit):
                fp[t, sp] = P[(sp, row0 + t, QKVG + j)]
        blp = cute.make_rmem_tensor((nsplit,), Float32)
        if j < T:
            for sp in cutlass.range_constexpr(nsplit):
                blp[sp] = P[(sp, row0 + j, QKVG + FA + h)]
        for t in cutlass.range_constexpr(T):
            acc = Float32(0.0)
            for sp in cutlass.range_constexpr(nsplit):
                acc = acc + fp[t, sp]
            nb = cute.arch.shuffle_sync_bfly(acc, offset=1)
            if lane % 2 == 0:
                sF32[(t, j // 2)] = _cvt_bf16x2(acc, nb)
        if j < T:
            acc = Float32(0.0)
            for sp in cutlass.range_constexpr(nsplit):
                acc = acc + blp[sp]
            sBl[j] = acc.to(bf16).to(Float32)

        # raw projection rows, the output gate, the causal conv (width 4, SiLU), the state / window / ring writes
        greg = cute.make_rmem_tensor((T,), Float32)
        vreg = cute.make_rmem_tensor((T,), Float32)
        S = P.shape[0]
        for i in cutlass.range_constexpr(T):
            aq = Float32(0.0)
            ak = Float32(0.0)
            av = Float32(0.0)
            ag = Float32(0.0)
            for sp in cutlass.range_constexpr(S):
                aq = aq + P[(sp, row0 + i, cq)]
                ak = ak + P[(sp, row0 + i, ck)]
                av = av + P[(sp, row0 + i, cv)]
                ag = ag + P[(sp, row0 + i, QKV + h * D + j)]
            xq[3 + i] = aq.to(bf16).to(Float32)                 # the GEMM's BF16 output, as the baseline rounds it
            xk[3 + i] = ak.to(bf16).to(Float32)
            xv[3 + i] = av.to(bf16).to(Float32)
            greg[i] = ag.to(bf16).to(Float32)
        for i in cutlass.range_constexpr(T):
            aq = Float32(0.0)
            ak = Float32(0.0)
            av = Float32(0.0)
            for w in cutlass.range_constexpr(4):
                aq = aq + xq[i + w] * wq[w]
                ak = ak + xk[i + w] * wk[w]
                av = av + xv[i + w] * wv[w]
            aq = aq * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-aq, fastmath=True))
            ak = ak * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-ak, fastmath=True))
            av = av * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-av, fastmath=True))
            qb = aq.to(bf16)
            kb = ak.to(bf16)
            vb = av.to(bf16)
            sA[(i, j)] = _f32_bits(kb.to(Float32))
            sA[(T + i, j)] = _f32_bits(qb.to(Float32))
            vreg[i] = vb.to(Float32)
            for w in cutlass.range_constexpr(3):
                conv_window[(b, i, w, cq)] = xq[i + 1 + w].to(bf16)
                conv_window[(b, i, w, ck)] = xk[i + 1 + w].to(bf16)
                conv_window[(b, i, w, cv)] = xv[i + 1 + w].to(bf16)
            if has_state:
                ring_rawv[(slot, h, i, j)] = vb
                ring_rawk[(slot, h, i, j)] = kb
        if has_state:
            for w in cutlass.range_constexpr(3):
                conv_state[(slot, w, cq)] = xq[T + w].to(bf16)
                conv_state[(slot, w, ck)] = xk[T + w].to(bf16)
                conv_state[(slot, w, cv)] = xv[T + w].to(bf16)
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("state_wait")
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("f_norms")

        # --- f = F_a @ w_fb^T on the tensor cores: warp w computes columns 32w .. 32w + 31 for the 8 steps -----------
        wrow0 = h * D + warp * 32
        for nt in cutlass.range_constexpr(4):
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            n0 = warp * 32 + nt * 8
            for ks in cutlass.range_constexpr(D // 16):
                a0 = sF32[(g_id, ks * 8 + tig)]
                a2 = sF32[(g_id, ks * 8 + 4 + tig)]
                b0 = w_fb32[(wrow0 + nt * 8 + g_id, ks * 8 + tig)]
                b1 = w_fb32[(wrow0 + nt * 8 + g_id, ks * 8 + 4 + tig)]
                c0, c1, c2, c3 = _mma_bf16_16x8x16(a0, a0, a2, a2, b0, b1, c0, c1, c2, c3)
            sFo[(g_id, n0 + 2 * tig)] = c0
            sFo[(g_id, n0 + 2 * tig + 1)] = c1
        # L2 norms of q_t, k_t (warp w: steps 2w, 2w + 1); sA holds f32 bit patterns
        for u in cutlass.range_constexpr(2):
            t = warp * 2 + u
            sq = Float32(0.0)
            sk = Float32(0.0)
            for c in cutlass.range_constexpr(4):
                kv = Float32(llvm.bitcast(mlir_T.f32(), sA[(t, lane * 4 + c)].ir_value()))
                qv = Float32(llvm.bitcast(mlir_T.f32(), sA[(T + t, lane * 4 + c)].ir_value()))
                sq = sq + qv * qv
                sk = sk + kv * kv
            sq = cute.arch.warp_reduction_sum(sq)
            sk = cute.arch.warp_reduction_sum(sk)
            if lane == 0:
                sRq[t] = cute.math.rsqrt(sq + Float32(EPS_L2), fastmath=True)
                sRk[t] = cute.math.rsqrt(sk + Float32(EPS_L2), fastmath=True)
        cute.arch.sync_threads()

        # --- per-K log decay, beta, the TF32 operands (in place) -----------------------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("gates")
        G = Float32(0.0)
        for t in cutlass.range_constexpr(T):
            f = sFo[(t, j)].to(bf16).to(Float32)
            x = f + dtb
            g_t = Float32(LOWER_BOUND) * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-(a_exp * x), fastmath=True))
            if has_state:
                ring_g[(slot, h, t, j)] = g_t
            G = G + g_t
            eg = cute.math.exp(G, fastmath=True)
            emg = cute.math.exp(-G, fastmath=True)
            kv = Float32(llvm.bitcast(mlir_T.f32(), sA[(t, j)].ir_value()))
            qv = Float32(llvm.bitcast(mlir_T.f32(), sA[(T + t, j)].ir_value()))
            kn = kv * sRk[t]
            qn = qv * sRq[t] * Float32(SCALE)
            sA[(t, j)] = _tf32_bits(kn * eg)
            sA[(T + t, j)] = _tf32_bits(qn * eg)
            sKc[(t, j)] = _tf32_bits(kn * emg)
        if j < T:
            beta = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-sBl[j], fastmath=True))
            sBeta[j] = beta
            if has_state:
                ring_beta[(slot, h, j)] = beta
        cute.arch.sync_threads()

        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("zr_mma")
        accs = cute.make_rmem_tensor((4, 4), Float32)
        for i in cutlass.range_constexpr(16):
            accs[i // 4, i % 4] = Float32(0.0)
        for ks in cutlass.range_constexpr(D // 8):
            k0 = ks * 8
            a0 = sA[(g_id, k0 + tig)]
            a1 = sA[(g_id + T, k0 + tig)]
            a2 = sA[(g_id, k0 + tig + 4)]
            a3 = sA[(g_id + T, k0 + tig + 4)]
            for nt in cutlass.range_constexpr(4):
                n0 = warp * 32 + nt * 8
                b0 = _f32_bits(sH[(n0 + g_id, k0 + tig)].to(Float32))
                b1 = _f32_bits(sH[(n0 + g_id, k0 + tig + 4)].to(Float32))
                d0, d1, d2, d3 = _mma_tf32_16x8x8(a0, a1, a2, a3, b0, b1, accs[nt, 0], accs[nt, 1], accs[nt, 2],
                                                  accs[nt, 3], right_exact=True)
                accs[nt, 0] = d0
                accs[nt, 1] = d1
                accs[nt, 2] = d2
                accs[nt, 3] = d3
        for nt in cutlass.range_constexpr(4):
            col = warp * 32 + nt * 8 + 2 * tig
            sZ[(g_id, col)] = accs[nt, 0]
            sZ[(g_id, col + 1)] = accs[nt, 1]
            sR[(g_id, col)] = accs[nt, 2]
            sR[(g_id, col + 1)] = accs[nt, 3]
        if warp == 0:
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            for ks in cutlass.range_constexpr(D // 8):
                k0 = ks * 8
                a0 = sA[(g_id, k0 + tig)]
                a1 = sA[(g_id + T, k0 + tig)]
                a2 = sA[(g_id, k0 + tig + 4)]
                a3 = sA[(g_id + T, k0 + tig + 4)]
                b0 = sKc[(g_id, k0 + tig)]
                b1 = sKc[(g_id, k0 + tig + 4)]
                c0, c1, c2, c3 = _mma_tf32_16x8x8(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)
            sAB[(0, g_id, 2 * tig)] = c0
            sAB[(0, g_id, 2 * tig + 1)] = c1
            sAB[(1, g_id, 2 * tig)] = c2
            sAB[(1, g_id, 2 * tig + 1)] = c3
        cute.arch.sync_threads()

        # --- per value column j: corrections u_t, outputs o_t, gated RMSNorm ---------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("epilogue")
        uu = cute.make_rmem_tensor((T,), Float32)
        ob = cute.make_rmem_tensor((T,), Float32)
        for t in cutlass.range_constexpr(T):
            acc = vreg[t] - sZ[(t, j)]
            for i in cutlass.range_constexpr(t):
                acc = acc - sAB[(0, t, i)] * uu[i]
            uu[t] = sBeta[t] * acc
        for t in cutlass.range_constexpr(T):
            o = sR[(t, j)]
            for i in cutlass.range_constexpr(t + 1):
                o = o + sAB[(1, t, i)] * uu[i]
            ob[t] = o.to(bf16).to(Float32)
        for t in cutlass.range_constexpr(T):
            ss = cute.arch.warp_reduction_sum(ob[t] * ob[t])
            if lane == 0:
                sRed[(t, warp)] = ss
        cute.arch.sync_threads()
        for t in cutlass.range_constexpr(T):
            tot = sRed[(t, 0)] + sRed[(t, 1)] + sRed[(t, 2)] + sRed[(t, 3)]
            rstd = cute.math.rsqrt(tot * Float32(1.0 / D) + Float32(EPS_NORM), fastmath=True)
            y = ob[t] * rstd * onorm * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-greg[t], fastmath=True))
            Y[(row0 + t, h * D + j)] = y.to(bf16)
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()


# ----------------------------------------------------------------------------------------------------------------------
# Core kernel v3: as v2, but F = hidden w_bfa^T (BF16) and f = F_a w_fb^T (BF16) come from two small GEMMs that run
# beside the qkvg GEMM, so the per-CTA chain is: state + conv-state prologue -> P rows / f / beta loads -> conv ->
# norms -> gates -> TF32 products -> corrections -> gated RMSNorm.
# ----------------------------------------------------------------------------------------------------------------------
class KdaCoreV2S5:
    """Core v2s (split-K FP32 partials of the [qkvg | bfa] GEMM) with v5's smem staging of the w_fb head slice.
    zero_p: the partials buffer is a reduce-add target that must be zero for the next call: this CTA zeroes the
    q / k / v / g columns of its head for its 8 rows after reading them (the F / beta columns, read by every head's
    CTA, are zeroed by the o_proj)."""
    def __init__(self, iket=False, state_tma=False, zero_p=False, pf_wo=0, wfb_tma=False):
        self.threads = HEAD_DIM
        self.wfb_tma = wfb_tma
        self.iket = iket
        self.state_tma = state_tma
        self.zero_p = zero_p
        self.pf_wo = pf_wo

    @cute.jit
    def __call__(self, P: cute.Tensor, Fp: cute.Tensor, w_fb32: cute.Tensor, conv_w: cute.Tensor, A_log: cute.Tensor,
                 dt_bias: cute.Tensor, o_norm: cute.Tensor, conv_state: cute.Tensor, ssm_state: cute.Tensor,
                 cache_indices: cute.Tensor, conv_window: cute.Tensor, ring_rawv: cute.Tensor, ring_rawk: cute.Tensor,
                 ring_g: cute.Tensor, ring_beta: cute.Tensor, Y: cute.Tensor, bs: Int32, stream: cuda.CUstream,
                 wo_flat: cute.Tensor):
        state_atom = None
        state_tensor = ssm_state
        if cutlass.const_expr(self.state_tma):
            state_view = cute.make_tensor(ssm_state.iterator, cute.select(ssm_state.layout, mode=[2, 3, 1, 0]))
            state_layout = cute.tile_to_shape(tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128,
                                                                           cutlass.BFloat16), (128, 128), order=(0, 1))
            state_atom, state_tensor = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), state_view,
                                                                   state_layout, (128, 128))
        wfb_atom = None
        wfb_tensor = w_fb32
        if cutlass.const_expr(self.wfb_tma):
            wfb_layout = cute.tile_to_shape(tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128,
                                                                         cutlass.BFloat16), (128, 128), order=(0, 1))
            wfb_atom, wfb_tensor = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(),
                                                               cute.recast_tensor(w_fb32, cutlass.BFloat16),
                                                               wfb_layout, (128, 128))
        self.kernel(P, Fp, w_fb32, conv_w, A_log, dt_bias, o_norm, conv_state, ssm_state, cache_indices, conv_window,
                    ring_rawv, ring_rawk, ring_g, ring_beta, Y, state_atom, state_tensor, wo_flat, wfb_atom,
                    wfb_tensor).launch(
            grid=(HEADS, bs, 1), block=[self.threads, 1, 1], stream=stream, use_pdl=USE_PDL)

    @cute.kernel
    def kernel(self, P: cute.Tensor, Fp: cute.Tensor, w_fb32: cute.Tensor, conv_w: cute.Tensor, A_log: cute.Tensor,
               dt_bias: cute.Tensor, o_norm: cute.Tensor, conv_state: cute.Tensor, ssm_state: cute.Tensor,
               cache_indices: cute.Tensor, conv_window: cute.Tensor, ring_rawv: cute.Tensor, ring_rawk: cute.Tensor,
               ring_g: cute.Tensor, ring_beta: cute.Tensor, Y: cute.Tensor, state_atom,
               state_tensor: cute.Tensor, wo_flat: cute.Tensor, wfb_atom, wfb_tensor: cute.Tensor):
        bf16 = cutlass.BFloat16
        D = HEAD_DIM
        T = ROWS
        HP = D + 8          # padded state row (bf16 elements)
        AP = D + 4          # padded operand row (32-bit words)
        FP = D // 2 + 4     # padded F row in bf16 pairs (68 words)

        @cute.struct
        class SharedStorage:
            sH: cute.struct.MemRange[cutlass.BFloat16, D * HP]   # state [v][k], k contiguous
            sA: cute.struct.MemRange[Int32, 2 * T * AP]          # rows 0..7: k (f32 bits, then TF32 K~); 8..15: q / Q~
            sKc: cute.struct.MemRange[Int32, T * AP]             # TF32 bits: e^{-G} kn
            sZ: cute.struct.MemRange[Int32, T * D]               # first: F_a as bf16 pairs [8 x 68]; then Z (f32)
            sR: cute.struct.MemRange[Float32, T * D]             # first: f = F_a w_fb^T (f32); then R
            sAB: cute.struct.MemRange[Float32, 2 * T * T]
            sBl: cute.struct.MemRange[Float32, T]
            sBeta: cute.struct.MemRange[Float32, T]
            sRq: cute.struct.MemRange[Float32, T]
            sRk: cute.struct.MemRange[Float32, T]
            sRed: cute.struct.MemRange[Float32, T * 4]

        smem = utils.SmemAllocator()
        st = smem.allocate(SharedStorage, byte_alignment=128 if (self.state_tma or self.wfb_tma) else 1)
        sH = st.sH.get_tensor(cute.make_layout((D, D), stride=(HP, 1)))
        sA = st.sA.get_tensor(cute.make_layout((2 * T, D), stride=(AP, 1)))
        sKc = st.sKc.get_tensor(cute.make_layout((T, D), stride=(AP, 1)))
        sF32 = st.sZ.get_tensor(cute.make_layout((T, D // 2), stride=(FP, 1)))
        sZ = cute.make_tensor(cute.recast_ptr(st.sZ.data_ptr(), dtype=Float32), cute.make_layout((T, D), stride=(D, 1)))
        sR = st.sR.get_tensor(cute.make_layout((T, D), stride=(D, 1)))
        sFo = sR
        sAB = st.sAB.get_tensor(cute.make_layout((2, T, T), stride=(T * T, T, 1)))
        lay1 = cute.make_layout((T,), stride=(1,))
        sBl = st.sBl.get_tensor(lay1)
        sBeta = st.sBeta.get_tensor(lay1)
        sRq = st.sRq.get_tensor(lay1)
        sRk = st.sRk.get_tensor(lay1)
        sRed = st.sRed.get_tensor(cute.make_layout((T, 4), stride=(4, 1)))

        tidx, _, _ = cute.arch.thread_idx()
        h, b, _ = cute.arch.block_idx()
        j = tidx
        warp = j // 32
        lane = j % 32
        g_id = lane // 4
        tig = lane % 4
        slot = cache_indices[b]
        has_state = slot >= 0
        row0 = b * T
        nsplit = P.shape[0]

        # --- prologue (independent of the previous kernel): the state tile -> smem, conv state, conv weights --------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_push("prologue")
        # w_fb's head slice (128 rows x 256 B) -> the state-tile region (rows padded to 272 B, like the state)
        sbase = sH.iterator.toint()
        if cutlass.const_expr(self.wfb_tma):
            wfb_layout = cute.tile_to_shape(tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128,
                                                                         bf16), (D, D), order=(0, 1))
            sWb = cute.make_tensor(cute.recast_ptr(st.sH.data_ptr(), wfb_layout.inner), wfb_layout.outer)
            # recast_tensor drops the pointer swizzle in DSL 4.6.2; preserve it explicitly for the BF16 pairs
            sWf = cute.make_tensor(cute.recast_ptr(st.sH.data_ptr(), wfb_layout.inner, dtype=Int32),
                                   cute.recast_layout(32, 16, wfb_layout.outer))
            wfb_bar = smem.allocate(cutlass.Int64, byte_alignment=8)
            if j == 0:
                cute.arch.mbarrier_init(wfb_bar, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            gW = cute.local_tile(wfb_tensor, (D, D), (h, 0))
            tWsW, tWgW = cpasync.tma_partition(wfb_atom, 0, cute.make_layout(1),
                                                cute.group_modes(sWb, 0, 2), cute.group_modes(gW, 0, 2))
            if warp == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(wfb_bar, D * D * 2)
                cute.copy(wfb_atom, tWgW, tWsW, tma_bar_ptr=wfb_bar)
        else:
            wbase = w_fb32[(h * D, None)].iterator.toint()
            for i in cutlass.range_constexpr(D // 8):
                c = i * D + j                                                  # 16-byte chunk index 0 .. 2047
                row = c // 16
                col = c % 16
                _cp_async_16(wbase + cutlass.Int64(c * 16), sbase + Int32(row * (HP * 2) + col * 16))
            cute.arch.cp_async_commit_group()
            sWf = cute.make_tensor(cute.recast_ptr(st.sH.data_ptr(), dtype=Int32),
                                   cute.make_layout((D, HP // 2), stride=(HP // 2, 1)))

        cq = h * D + j
        ck = QKV // 3 + h * D + j
        cv = 2 * (QKV // 3) + h * D + j
        xq = cute.make_rmem_tensor((T + 3,), Float32)
        xk = cute.make_rmem_tensor((T + 3,), Float32)
        xv = cute.make_rmem_tensor((T + 3,), Float32)
        for w in cutlass.range_constexpr(3):
            if has_state:
                xq[w] = conv_state[(slot, w, cq)].to(Float32)
                xk[w] = conv_state[(slot, w, ck)].to(Float32)
                xv[w] = conv_state[(slot, w, cv)].to(Float32)
            else:
                xq[w] = Float32(0.0)
                xk[w] = Float32(0.0)
                xv[w] = Float32(0.0)
        wq = cute.make_rmem_tensor((4,), Float32)
        wk = cute.make_rmem_tensor((4,), Float32)
        wv = cute.make_rmem_tensor((4,), Float32)
        for w in cutlass.range_constexpr(4):
            wq[w] = conv_w[(cq, w)]
            wk[w] = conv_w[(ck, w)]
            wv[w] = conv_w[(cv, w)]
        a_exp = cute.math.exp(A_log[h])
        dtb = dt_bias[h * D + j]
        onorm = o_norm[j].to(Float32)

        # --- everything below reads the GEMM outputs ---------------------------------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("pdl_wait")
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.pf_wo > 0):
            # warm L2 with w_o for the o_proj: thread g of the grid takes lines g, g + nthreads, ...
            gdx, gdy, _ = cute.arch.grid_dim()
            nthr = gdx * gdy * D
            gthr = (b * gdx + h) * D + j
            n_lines = cute.size(wo_flat) * 2 // 128                  # wo_flat: bf16 elements
            wo_base = wo_flat.iterator.toint()
            for k in cutlass.range_constexpr(self.pf_wo):
                line = gthr + k * nthr
                if line < n_lines:
                    _prefetch_l2(wo_base + cutlass.Int64(line) * 128)
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("loads_conv")

        # F_a (BF16-rounded sum of the split-K partials) as bf16 pairs for the mma A operand.  Static loops: every
        # partial load is independent and issued up front (a dynamic loop serialized them).
        fp = cute.make_rmem_tensor((T, nsplit), Float32)
        for t in cutlass.range_constexpr(T):
            for sp in cutlass.range_constexpr(nsplit):
                fp[t, sp] = P[(sp, row0 + t, QKVG + j)]
        blp = cute.make_rmem_tensor((nsplit,), Float32)
        if j < T:
            for sp in cutlass.range_constexpr(nsplit):
                blp[sp] = P[(sp, row0 + j, QKVG + FA + h)]
        for t in cutlass.range_constexpr(T):
            acc = Float32(0.0)
            for sp in cutlass.range_constexpr(nsplit):
                acc = acc + fp[t, sp]
            nb = cute.arch.shuffle_sync_bfly(acc, offset=1)
            if lane % 2 == 0:
                sF32[(t, j // 2)] = _cvt_bf16x2(acc, nb)
        if j < T:
            acc = Float32(0.0)
            for sp in cutlass.range_constexpr(nsplit):
                acc = acc + blp[sp]
            sBl[j] = acc.to(bf16).to(Float32)

        # raw projection rows, the output gate, the causal conv (width 4, SiLU), the state / window / ring writes
        greg = cute.make_rmem_tensor((T,), Float32)
        vreg = cute.make_rmem_tensor((T,), Float32)
        S = P.shape[0]
        for i in cutlass.range_constexpr(T):
            aq = Float32(0.0)
            ak = Float32(0.0)
            av = Float32(0.0)
            ag = Float32(0.0)
            for sp in cutlass.range_constexpr(S):
                aq = aq + P[(sp, row0 + i, cq)]
                ak = ak + P[(sp, row0 + i, ck)]
                av = av + P[(sp, row0 + i, cv)]
                ag = ag + P[(sp, row0 + i, QKV + h * D + j)]
            xq[3 + i] = aq.to(bf16).to(Float32)                 # the GEMM's BF16 output, as the baseline rounds it
            xk[3 + i] = ak.to(bf16).to(Float32)
            xv[3 + i] = av.to(bf16).to(Float32)
            greg[i] = ag.to(bf16).to(Float32)
            if cutlass.const_expr(self.zero_p):
                P[(0, row0 + i, cq)] = Float32(0.0)
                P[(0, row0 + i, ck)] = Float32(0.0)
                P[(0, row0 + i, cv)] = Float32(0.0)
                P[(0, row0 + i, QKV + h * D + j)] = Float32(0.0)
        for i in cutlass.range_constexpr(T):
            aq = Float32(0.0)
            ak = Float32(0.0)
            av = Float32(0.0)
            for w in cutlass.range_constexpr(4):
                aq = aq + xq[i + w] * wq[w]
                ak = ak + xk[i + w] * wk[w]
                av = av + xv[i + w] * wv[w]
            aq = aq * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-aq, fastmath=True))
            ak = ak * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-ak, fastmath=True))
            av = av * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-av, fastmath=True))
            qb = aq.to(bf16)
            kb = ak.to(bf16)
            vb = av.to(bf16)
            sA[(i, j)] = _f32_bits(kb.to(Float32))
            sA[(T + i, j)] = _f32_bits(qb.to(Float32))
            vreg[i] = vb.to(Float32)
            for w in cutlass.range_constexpr(3):
                conv_window[(b, i, w, cq)] = xq[i + 1 + w].to(bf16)
                conv_window[(b, i, w, ck)] = xk[i + 1 + w].to(bf16)
                conv_window[(b, i, w, cv)] = xv[i + 1 + w].to(bf16)
            if has_state:
                ring_rawv[(slot, h, i, j)] = vb
                ring_rawk[(slot, h, i, j)] = kb
        if has_state:
            for w in cutlass.range_constexpr(3):
                conv_state[(slot, w, cq)] = xq[T + w].to(bf16)
                conv_state[(slot, w, ck)] = xk[T + w].to(bf16)
                conv_state[(slot, w, cv)] = xv[T + w].to(bf16)
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("state_wait")
        if cutlass.const_expr(self.wfb_tma):
            cute.arch.mbarrier_wait(wfb_bar, 0)
        else:
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("f_norms")

        # --- f = F_a @ w_fb^T on the tensor cores: warp w computes columns 32w .. 32w + 31 for the 8 steps -----------
        wrow0 = h * D + warp * 32
        for nt in cutlass.range_constexpr(4):
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            n0 = warp * 32 + nt * 8
            for ks in cutlass.range_constexpr(D // 16):
                a0 = sF32[(g_id, ks * 8 + tig)]
                a2 = sF32[(g_id, ks * 8 + 4 + tig)]
                b0 = sWf[(warp * 32 + nt * 8 + g_id, ks * 8 + tig)]
                b1 = sWf[(warp * 32 + nt * 8 + g_id, ks * 8 + 4 + tig)]
                c0, c1, c2, c3 = _mma_bf16_16x8x16(a0, a0, a2, a2, b0, b1, c0, c1, c2, c3)
            sFo[(g_id, n0 + 2 * tig)] = c0
            sFo[(g_id, n0 + 2 * tig + 1)] = c1
        # L2 norms of q_t, k_t (warp w: steps 2w, 2w + 1); sA holds f32 bit patterns
        for u in cutlass.range_constexpr(2):
            t = warp * 2 + u
            sq = Float32(0.0)
            sk = Float32(0.0)
            for c in cutlass.range_constexpr(4):
                kv = Float32(llvm.bitcast(mlir_T.f32(), sA[(t, lane * 4 + c)].ir_value()))
                qv = Float32(llvm.bitcast(mlir_T.f32(), sA[(T + t, lane * 4 + c)].ir_value()))
                sq = sq + qv * qv
                sk = sk + kv * kv
            sq = cute.arch.warp_reduction_sum(sq)
            sk = cute.arch.warp_reduction_sum(sk)
            if lane == 0:
                sRq[t] = cute.math.rsqrt(sq + Float32(EPS_L2), fastmath=True)
                sRk[t] = cute.math.rsqrt(sk + Float32(EPS_L2), fastmath=True)
        if cutlass.const_expr(self.state_tma):
            # The weight slice is dead after the barrier. Reuse its storage with a compact 128-B TMA swizzle;
            # padded rows would turn a 32-KiB transfer into 128 separate TMA instructions.
            state_layout = cute.tile_to_shape(tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128,
                                                                           bf16), (D, D), order=(0, 1))
            sH = cute.make_tensor(cute.recast_ptr(st.sH.data_ptr(), state_layout.inner), state_layout.outer)
            state_bar = smem.allocate(cutlass.Int64, byte_alignment=8)
            if j == 0:
                cute.arch.mbarrier_init(state_bar, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()                       # every warp is done with the w_fb slice: load the state
        if cutlass.const_expr(self.state_tma):
            if has_state:
                gH = cute.local_tile(state_tensor, (D, D), (0, 0, h, slot))
                tHsH, tHgH = cpasync.tma_partition(state_atom, 0, cute.make_layout(1),
                                                    cute.group_modes(sH, 0, 2), cute.group_modes(gH, 0, 2))
                if warp == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(state_bar, D * D * 2)
                    cute.copy(state_atom, tHgH, tHsH, tma_bar_ptr=state_bar)
            else:
                for i in cutlass.range_constexpr(D):
                    sH[(i, j)] = bf16(0.0)
        else:
            if has_state:
                gbase = ssm_state[(slot, h, None, None)].iterator.toint()
                for i in cutlass.range_constexpr(D // 8):
                    c = i * D + j
                    row = c // 16
                    col = c % 16
                    _cp_async_16(gbase + cutlass.Int64(c * 16), sbase + Int32(row * (HP * 2) + col * 16))
            if not has_state:
                zero8 = cute.make_rmem_tensor((8,), bf16)
                for e in cutlass.range_constexpr(8):
                    zero8[e] = bf16(0.0)
                for i in cutlass.range_constexpr(D // 8):
                    c = i * D + j
                    row = c // 16
                    col = c % 16
                    cute.autovec_copy(zero8, cute.make_tensor(sH[(row, None)].iterator + col * 8, cute.make_layout((8,))))
            cute.arch.cp_async_commit_group()

        # --- per-K log decay, beta, the TF32 operands (in place) -----------------------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("gates")
        G = Float32(0.0)
        for t in cutlass.range_constexpr(T):
            f = sFo[(t, j)].to(bf16).to(Float32)
            x = f + dtb
            g_t = Float32(LOWER_BOUND) * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-(a_exp * x), fastmath=True))
            if has_state:
                ring_g[(slot, h, t, j)] = g_t
            G = G + g_t
            eg = cute.math.exp(G, fastmath=True)
            emg = cute.math.exp(-G, fastmath=True)
            kv = Float32(llvm.bitcast(mlir_T.f32(), sA[(t, j)].ir_value()))
            qv = Float32(llvm.bitcast(mlir_T.f32(), sA[(T + t, j)].ir_value()))
            kn = kv * sRk[t]
            qn = qv * sRq[t] * Float32(SCALE)
            sA[(t, j)] = _tf32_bits(kn * eg)
            sA[(T + t, j)] = _tf32_bits(qn * eg)
            sKc[(t, j)] = _tf32_bits(kn * emg)
        if j < T:
            beta = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-sBl[j], fastmath=True))
            sBeta[j] = beta
            if has_state:
                ring_beta[(slot, h, j)] = beta
        if cutlass.const_expr(self.state_tma):
            if has_state:
                cute.arch.mbarrier_wait(state_bar, 0)
        else:
            cute.arch.cp_async_wait_group(0)           # the state tile
        cute.arch.sync_threads()

        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("zr_mma")
        accs = cute.make_rmem_tensor((4, 4), Float32)
        for i in cutlass.range_constexpr(16):
            accs[i // 4, i % 4] = Float32(0.0)
        for ks in cutlass.range_constexpr(D // 8):
            k0 = ks * 8
            a0 = sA[(g_id, k0 + tig)]
            a1 = sA[(g_id + T, k0 + tig)]
            a2 = sA[(g_id, k0 + tig + 4)]
            a3 = sA[(g_id + T, k0 + tig + 4)]
            for nt in cutlass.range_constexpr(4):
                n0 = warp * 32 + nt * 8
                b0 = _f32_bits(sH[(n0 + g_id, k0 + tig)].to(Float32))
                b1 = _f32_bits(sH[(n0 + g_id, k0 + tig + 4)].to(Float32))
                d0, d1, d2, d3 = _mma_tf32_16x8x8(a0, a1, a2, a3, b0, b1, accs[nt, 0], accs[nt, 1], accs[nt, 2],
                                                  accs[nt, 3], right_exact=True)
                accs[nt, 0] = d0
                accs[nt, 1] = d1
                accs[nt, 2] = d2
                accs[nt, 3] = d3
        for nt in cutlass.range_constexpr(4):
            col = warp * 32 + nt * 8 + 2 * tig
            sZ[(g_id, col)] = accs[nt, 0]
            sZ[(g_id, col + 1)] = accs[nt, 1]
            sR[(g_id, col)] = accs[nt, 2]
            sR[(g_id, col + 1)] = accs[nt, 3]
        if warp == 0:
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            for ks in cutlass.range_constexpr(D // 8):
                k0 = ks * 8
                a0 = sA[(g_id, k0 + tig)]
                a1 = sA[(g_id + T, k0 + tig)]
                a2 = sA[(g_id, k0 + tig + 4)]
                a3 = sA[(g_id + T, k0 + tig + 4)]
                b0 = sKc[(g_id, k0 + tig)]
                b1 = sKc[(g_id, k0 + tig + 4)]
                c0, c1, c2, c3 = _mma_tf32_16x8x8(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)
            sAB[(0, g_id, 2 * tig)] = c0
            sAB[(0, g_id, 2 * tig + 1)] = c1
            sAB[(1, g_id, 2 * tig)] = c2
            sAB[(1, g_id, 2 * tig + 1)] = c3
        cute.arch.sync_threads()

        # --- per value column j: corrections u_t, outputs o_t, gated RMSNorm ---------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("epilogue")
        uu = cute.make_rmem_tensor((T,), Float32)
        ob = cute.make_rmem_tensor((T,), Float32)
        for t in cutlass.range_constexpr(T):
            acc = vreg[t] - sZ[(t, j)]
            for i in cutlass.range_constexpr(t):
                acc = acc - sAB[(0, t, i)] * uu[i]
            uu[t] = sBeta[t] * acc
        for t in cutlass.range_constexpr(T):
            o = sR[(t, j)]
            for i in cutlass.range_constexpr(t + 1):
                o = o + sAB[(1, t, i)] * uu[i]
            ob[t] = o.to(bf16).to(Float32)
        for t in cutlass.range_constexpr(T):
            ss = cute.arch.warp_reduction_sum(ob[t] * ob[t])
            if lane == 0:
                sRed[(t, warp)] = ss
        cute.arch.sync_threads()
        for t in cutlass.range_constexpr(T):
            tot = sRed[(t, 0)] + sRed[(t, 1)] + sRed[(t, 2)] + sRed[(t, 3)]
            rstd = cute.math.rsqrt(tot * Float32(1.0 / D) + Float32(EPS_NORM), fastmath=True)
            y = ob[t] * rstd * onorm * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-greg[t], fastmath=True))
            Y[(row0 + t, h * D + j)] = y.to(bf16)
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()


# ----------------------------------------------------------------------------------------------------------------------
# Core kernel v3: as v2, but F = hidden w_bfa^T (BF16) and f = F_a w_fb^T (BF16) come from two small GEMMs that run
# beside the qkvg GEMM, so the per-CTA chain is: state + conv-state prologue -> P rows / f / beta loads -> conv ->
# norms -> gates -> TF32 products -> corrections -> gated RMSNorm.
# ----------------------------------------------------------------------------------------------------------------------
class KdaCoreV2S6:
    """Core v2s5 with f = F_a w_fb^T computed by the GEMM (GemmFullN f_epi -> fbuf, BF16 [rows, 1536]): no w_fb head
    slice in smem, so the recurrent-state tile is loaded into sH at kernel start (before the PDL wait) and the chain is
    loads_conv -> norms -> gates -> [Z; R] mma -> epilogue with the state latency hidden behind the first three."""
    def __init__(self, iket=False, state_tma=True, zero_p=False, pf_wo=0, state_at="prologue", pf_mode="lines",
                 pf_at="wait", pro=False, zero_late=False, slot_mode="bar", smem_pad=0):
        self.smem_pad = smem_pad
        self.pf_mode = pf_mode
        self.pf_at = pf_at
        self.pro = pro
        self.slot_mode = slot_mode                 # "bar": thread 0 loads the slot, smem + CTA barrier; "all": every thread
        self.zero_late = zero_late and zero_p      # the P zeroing stores at the kernel's end instead of inline
        assert not pro or state_at == "prologue"
        self.threads = HEAD_DIM
        self.iket = iket
        self.state_tma = state_tma
        self.zero_p = zero_p
        self.pf_wo = pf_wo
        # state_at: where the state tile's load is issued -- "prologue" (kernel start, before the PDL wait) or
        #           "loads" (after the P-row loads are issued, before the conv) or "norms" (after the L2-norm
        #           barrier, as v2s5 did once the w_fb slice was dead)
        self.state_at = state_at

    @cute.jit
    def __call__(self, P: cute.Tensor, Fp: cute.Tensor, w_fb32: cute.Tensor, conv_w: cute.Tensor, A_log: cute.Tensor,
                 dt_bias: cute.Tensor, o_norm: cute.Tensor, conv_state: cute.Tensor, ssm_state: cute.Tensor,
                 cache_indices: cute.Tensor, conv_window: cute.Tensor, ring_rawv: cute.Tensor, ring_rawk: cute.Tensor,
                 ring_g: cute.Tensor, ring_beta: cute.Tensor, Y: cute.Tensor, bs: Int32, stream: cuda.CUstream,
                 wo_flat: cute.Tensor, fbuf: cute.Tensor, cs_stage: cute.Tensor):
        state_atom = None
        state_tensor = ssm_state
        if cutlass.const_expr(self.state_tma):
            state_view = cute.make_tensor(ssm_state.iterator, cute.select(ssm_state.layout, mode=[2, 3, 1, 0]))
            state_layout = cute.tile_to_shape(tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128,
                                                                           cutlass.BFloat16), (128, 128), order=(0, 1))
            state_atom, state_tensor = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), state_view,
                                                                   state_layout, (128, 128))
        self.kernel(P, conv_w, A_log, dt_bias, o_norm, conv_state, ssm_state, cache_indices, conv_window,
                    ring_rawv, ring_rawk, ring_g, ring_beta, Y, state_atom, state_tensor, wo_flat, fbuf,
                    cs_stage).launch(
            grid=(HEADS, bs, 1), block=[self.threads, 1, 1], stream=stream, use_pdl=USE_PDL)

    @cute.kernel
    def kernel(self, P: cute.Tensor, conv_w: cute.Tensor, A_log: cute.Tensor, dt_bias: cute.Tensor,
               o_norm: cute.Tensor, conv_state: cute.Tensor, ssm_state: cute.Tensor, cache_indices: cute.Tensor,
               conv_window: cute.Tensor, ring_rawv: cute.Tensor, ring_rawk: cute.Tensor, ring_g: cute.Tensor,
               ring_beta: cute.Tensor, Y: cute.Tensor, state_atom, state_tensor: cute.Tensor, wo_flat: cute.Tensor,
               fbuf: cute.Tensor, cs_stage: cute.Tensor):
        bf16 = cutlass.BFloat16
        D = HEAD_DIM
        T = ROWS
        HP = D + 8          # padded state row (bf16 elements; cp.async variant)
        AP = D + 4          # padded operand row (32-bit words)

        @cute.struct
        class SharedStorage:
            sH: cute.struct.MemRange[cutlass.BFloat16, D * HP]   # state [v][k], k contiguous
            sA: cute.struct.MemRange[Int32, 2 * T * AP]          # rows 0..7: k (f32 bits, then TF32 K~); 8..15: q / Q~
            sKc: cute.struct.MemRange[Int32, T * AP]             # TF32 bits: e^{-G} kn
            sZ: cute.struct.MemRange[Float32, T * D]
            sR: cute.struct.MemRange[Float32, T * D]
            sAB: cute.struct.MemRange[Float32, 2 * T * T]
            sBl: cute.struct.MemRange[Float32, T]
            sBeta: cute.struct.MemRange[Float32, T]
            sRq: cute.struct.MemRange[Float32, T]
            sRk: cute.struct.MemRange[Float32, T]
            sRed: cute.struct.MemRange[Float32, T * 4]

        smem = utils.SmemAllocator()
        st = smem.allocate(SharedStorage, byte_alignment=128 if self.state_tma else 1)
        if cutlass.const_expr(self.smem_pad > 0):
            smem.allocate_tensor(Float32, cute.make_layout((self.smem_pad // 4,)), 16)   # occupancy padding only
        sA = st.sA.get_tensor(cute.make_layout((2 * T, D), stride=(AP, 1)))
        sKc = st.sKc.get_tensor(cute.make_layout((T, D), stride=(AP, 1)))
        sZ = st.sZ.get_tensor(cute.make_layout((T, D), stride=(D, 1)))
        sR = st.sR.get_tensor(cute.make_layout((T, D), stride=(D, 1)))
        sAB = st.sAB.get_tensor(cute.make_layout((2, T, T), stride=(T * T, T, 1)))
        lay1 = cute.make_layout((T,), stride=(1,))
        sBl = st.sBl.get_tensor(lay1)
        sBeta = st.sBeta.get_tensor(lay1)
        sRq = st.sRq.get_tensor(lay1)
        sRk = st.sRk.get_tensor(lay1)
        sRed = st.sRed.get_tensor(cute.make_layout((T, 4), stride=(4, 1)))

        tidx, _, _ = cute.arch.thread_idx()
        h, b, _ = cute.arch.block_idx()
        j = tidx
        warp = j // 32
        lane = j % 32
        g_id = lane // 4
        tig = lane % 4
        row0 = b * T
        nsplit = P.shape[0]
        cq = h * D + j
        ck = QKV // 3 + h * D + j
        cv = 2 * (QKV // 3) + h * D + j
        if cutlass.const_expr(self.pro):
            if cutlass.const_expr(self.iket):
                cute.experimental.iket.range_push("prologue")
            wq = cute.make_rmem_tensor((4,), Float32)
            wk = cute.make_rmem_tensor((4,), Float32)
            wv = cute.make_rmem_tensor((4,), Float32)
            for w in cutlass.range_constexpr(4):
                wq[w] = conv_w[(cq, w)]
                wk[w] = conv_w[(ck, w)]
                wv[w] = conv_w[(cv, w)]
            a_log_h = A_log[h]
            dtb = dt_bias[h * D + j]
            onorm_b = o_norm[j]
            slot_s = smem.allocate(Int32, byte_alignment=8)
            slot_r = Int32(0)
            if cutlass.const_expr(self.slot_mode == "bar"):
                if j == 0:
                    slot_r = cache_indices[b]
            else:
                slot_r = cache_indices[b]
            slot = Int32(0)
            has_state = cutlass.Boolean(True)
        else:
            slot = cache_indices[b]
            has_state = slot >= 0

        # --- prologue (independent of the previous kernel): the state tile -> smem first, conv state, conv weights --
        if cutlass.const_expr(self.iket and not self.pro):
            cute.experimental.iket.range_push("prologue")
        state_bar = None
        if cutlass.const_expr(self.state_tma):
            if warp == 0:
                cpasync.prefetch_descriptor(state_atom)
            state_layout = cute.tile_to_shape(tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128,
                                                                           bf16), (D, D), order=(0, 1))
            sH = cute.make_tensor(cute.recast_ptr(st.sH.data_ptr(), state_layout.inner), state_layout.outer)
            state_bar = smem.allocate(cutlass.Int64, byte_alignment=8)
            if j == 0:
                cute.arch.mbarrier_init(state_bar, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
        else:
            sH = st.sH.get_tensor(cute.make_layout((D, D), stride=(HP, 1)))

        if cutlass.const_expr(self.pro):
            # -- the PDL wait, then every load that reads the GEMM's output or the staged conv state: P rows, fbuf,
            # the beta logit, cs_stage[b]; the slot-dependent state TMA follows once they are in flight
            if cutlass.const_expr(self.iket):
                cute.experimental.iket.range_pop()
                cute.experimental.iket.range_push("pdl_wait")
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(self.iket):
                cute.experimental.iket.range_pop()
                cute.experimental.iket.range_push("loads_conv")
            freg = cute.make_rmem_tensor((T,), Float32)
            for t in cutlass.range_constexpr(T):
                freg[t] = fbuf[(row0 + t, h * D + j)].to(Float32)
            blp = cute.make_rmem_tensor((nsplit,), Float32)
            jb_ = cutlass.min(j, T - 1)
            for sp in cutlass.range_constexpr(nsplit):
                blp[sp] = P[(sp, row0 + jb_, QKVG + FA + h)]
            praw = cute.make_rmem_tensor((T, 4), Float32)
            S = P.shape[0]
            for i in cutlass.range_constexpr(T):
                aq = Float32(0.0)
                ak = Float32(0.0)
                av = Float32(0.0)
                ag = Float32(0.0)
                for sp in cutlass.range_constexpr(S):
                    aq = aq + P[(sp, row0 + i, cq)]
                    ak = ak + P[(sp, row0 + i, ck)]
                    av = av + P[(sp, row0 + i, cv)]
                    ag = ag + P[(sp, row0 + i, QKV + h * D + j)]
                praw[i, 0] = aq
                praw[i, 1] = ak
                praw[i, 2] = av
                praw[i, 3] = ag
            xqb = cute.make_rmem_tensor((3,), bf16)
            xkb = cute.make_rmem_tensor((3,), bf16)
            xvb = cute.make_rmem_tensor((3,), bf16)
            for w in cutlass.range_constexpr(3):
                xqb[w] = cs_stage[(b, w, cq)]
                xkb[w] = cs_stage[(b, w, ck)]
                xvb[w] = cs_stage[(b, w, cv)]
            # the slot (loaded by thread 0 at kernel start) through smem; the state TMA / the padded zero fill
            if cutlass.const_expr(self.slot_mode == "bar"):
                if j == 0:
                    slot_s[0] = slot_r
                cute.arch.sync_threads()
                slot = slot_s[0]
            else:
                slot = slot_r
            has_state = slot >= 0
            if cutlass.const_expr(self.state_tma):
                if has_state:
                    gH = cute.local_tile(state_tensor, (D, D), (0, 0, h, slot))
                    tHsH, tHgH = cpasync.tma_partition(state_atom, 0, cute.make_layout(1),
                                                        cute.group_modes(sH, 0, 2), cute.group_modes(gH, 0, 2))
                    if warp == 0:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(state_bar, D * D * 2)
                        cute.copy(state_atom, tHgH, tHsH, tma_bar_ptr=state_bar)
                else:
                    zero8 = cute.make_rmem_tensor((8,), bf16)
                    for e in cutlass.range_constexpr(8):
                        zero8[e] = bf16(0.0)
                    hflat = cute.make_tensor(cute.recast_ptr(st.sH.data_ptr(), dtype=bf16),
                                             cute.make_layout((D * D,), stride=(1,)))
                    for i in cutlass.range_constexpr(D // 8):
                        cute.autovec_copy(zero8, cute.make_tensor(hflat.iterator + (i * D + j) * 8,
                                                                  cute.make_layout((8,))))
            else:
                sbase = sH.iterator.toint()
                if has_state:
                    gbase = ssm_state[(slot, h, None, None)].iterator.toint()
                    for i in cutlass.range_constexpr(D // 8):
                        c = i * D + j
                        row = c // 16
                        col = c % 16
                        _cp_async_16(gbase + cutlass.Int64(c * 16), sbase + Int32(row * (HP * 2) + col * 16))
                if not has_state:
                    zero8 = cute.make_rmem_tensor((8,), bf16)
                    for e in cutlass.range_constexpr(8):
                        zero8[e] = bf16(0.0)
                    for i in cutlass.range_constexpr(D // 8):
                        c = i * D + j
                        row = c // 16
                        col = c % 16
                        cute.autovec_copy(zero8, cute.make_tensor(sH[(row, None)].iterator + col * 8,
                                                                  cute.make_layout((8,))))
                cute.arch.cp_async_commit_group()
            # the values: conv state, the GEMM's BF16-rounded rows (the in-place zeroing of P as before, or late)
            xq = cute.make_rmem_tensor((T + 3,), Float32)
            xk = cute.make_rmem_tensor((T + 3,), Float32)
            xv = cute.make_rmem_tensor((T + 3,), Float32)
            for w in cutlass.range_constexpr(3):
                xq[w] = xqb[w].to(Float32)
                xk[w] = xkb[w].to(Float32)
                xv[w] = xvb[w].to(Float32)
            a_exp = cute.math.exp(a_log_h)
            onorm = onorm_b.to(Float32)
            if j < T:
                acc = Float32(0.0)
                for sp in cutlass.range_constexpr(nsplit):
                    acc = acc + blp[sp]
                sBl[j] = acc.to(bf16).to(Float32)
            greg = cute.make_rmem_tensor((T,), Float32)
            vreg = cute.make_rmem_tensor((T,), Float32)
            for i in cutlass.range_constexpr(T):
                xq[3 + i] = praw[i, 0].to(bf16).to(Float32)
                xk[3 + i] = praw[i, 1].to(bf16).to(Float32)
                xv[3 + i] = praw[i, 2].to(bf16).to(Float32)
                greg[i] = praw[i, 3].to(bf16).to(Float32)
                if cutlass.const_expr(self.zero_p and not self.zero_late):
                    P[(0, row0 + i, cq)] = Float32(0.0)
                    P[(0, row0 + i, ck)] = Float32(0.0)
                    P[(0, row0 + i, cv)] = Float32(0.0)
                    P[(0, row0 + i, QKV + h * D + j)] = Float32(0.0)
            if cutlass.const_expr(self.pf_wo > 0 and self.pf_mode == "bulk" and self.pf_at == "wait"):
                _pf_wo_bulk(wo_flat, b, h, j)

        if cutlass.const_expr(self.state_at == "prologue" and not self.pro):
            if cutlass.const_expr(self.state_tma):
                if has_state:
                    gH = cute.local_tile(state_tensor, (D, D), (0, 0, h, slot))
                    tHsH, tHgH = cpasync.tma_partition(state_atom, 0, cute.make_layout(1),
                                                        cute.group_modes(sH, 0, 2), cute.group_modes(gH, 0, 2))
                    if warp == 0:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(state_bar, D * D * 2)
                        cute.copy(state_atom, tHgH, tHsH, tma_bar_ptr=state_bar)
                else:
                    # a padded request: zero the 32 KB tile as 16 x 16 B per thread (the swizzle is irrelevant for
                    # zeros; 128 swizzled scalar stores per thread cost ~1 us on the grid's last CTAs)
                    zero8 = cute.make_rmem_tensor((8,), bf16)
                    for e in cutlass.range_constexpr(8):
                        zero8[e] = bf16(0.0)
                    hflat = cute.make_tensor(cute.recast_ptr(st.sH.data_ptr(), dtype=bf16),
                                             cute.make_layout((D * D,), stride=(1,)))
                    for i in cutlass.range_constexpr(D // 8):
                        cute.autovec_copy(zero8, cute.make_tensor(hflat.iterator + (i * D + j) * 8,
                                                                  cute.make_layout((8,))))
            else:
                sbase = sH.iterator.toint()
                if has_state:
                    gbase = ssm_state[(slot, h, None, None)].iterator.toint()
                    for i in cutlass.range_constexpr(D // 8):
                        c = i * D + j
                        row = c // 16
                        col = c % 16
                        _cp_async_16(gbase + cutlass.Int64(c * 16), sbase + Int32(row * (HP * 2) + col * 16))
                if not has_state:
                    zero8 = cute.make_rmem_tensor((8,), bf16)
                    for e in cutlass.range_constexpr(8):
                        zero8[e] = bf16(0.0)
                    for i in cutlass.range_constexpr(D // 8):
                        c = i * D + j
                        row = c // 16
                        col = c % 16
                        cute.autovec_copy(zero8, cute.make_tensor(sH[(row, None)].iterator + col * 8,
                                                                  cute.make_layout((8,))))
                cute.arch.cp_async_commit_group()


        if cutlass.const_expr(not self.pro):
            # the conv state / weights, A_log, dt_bias, o_norm: issued here, converted / used only after the PDL wait so
            # that their (HBM) latency overlaps the wait and the P-row loads instead of stalling the prologue
            xqb = cute.make_rmem_tensor((3,), bf16)
            xkb = cute.make_rmem_tensor((3,), bf16)
            xvb = cute.make_rmem_tensor((3,), bf16)
            for w in cutlass.range_constexpr(3):
                if has_state:
                    xqb[w] = conv_state[(slot, w, cq)]
                    xkb[w] = conv_state[(slot, w, ck)]
                    xvb[w] = conv_state[(slot, w, cv)]
                else:
                    xqb[w] = bf16(0.0)
                    xkb[w] = bf16(0.0)
                    xvb[w] = bf16(0.0)
            wq = cute.make_rmem_tensor((4,), Float32)
            wk = cute.make_rmem_tensor((4,), Float32)
            wv = cute.make_rmem_tensor((4,), Float32)
            for w in cutlass.range_constexpr(4):
                wq[w] = conv_w[(cq, w)]
                wk[w] = conv_w[(ck, w)]
                wv[w] = conv_w[(cv, w)]
            a_log_h = A_log[h]
            dtb = dt_bias[h * D + j]
            onorm_b = o_norm[j]

            # --- everything below reads the GEMM outputs -----------------------------------------------------------
            if cutlass.const_expr(self.iket):
                cute.experimental.iket.range_pop()
                cute.experimental.iket.range_push("pdl_wait")
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            xq = cute.make_rmem_tensor((T + 3,), Float32)
            xk = cute.make_rmem_tensor((T + 3,), Float32)
            xv = cute.make_rmem_tensor((T + 3,), Float32)
            for w in cutlass.range_constexpr(3):
                xq[w] = xqb[w].to(Float32)
                xk[w] = xkb[w].to(Float32)
                xv[w] = xvb[w].to(Float32)
            a_exp = cute.math.exp(a_log_h)
            onorm = onorm_b.to(Float32)
            if cutlass.const_expr(self.pf_wo > 0 and self.pf_mode == "lines"):
                gdx, gdy, _ = cute.arch.grid_dim()
                nthr = gdx * gdy * D
                gthr = (b * gdx + h) * D + j
                n_lines = cute.size(wo_flat) * 2 // 128
                wo_base = wo_flat.iterator.toint()
                for k in cutlass.range_constexpr(self.pf_wo):
                    line = gthr + k * nthr
                    if line < n_lines:
                        _prefetch_l2(wo_base + cutlass.Int64(line) * 128)
            if cutlass.const_expr(self.pf_wo > 0 and self.pf_mode == "bulk" and self.pf_at == "wait"):
                _pf_wo_bulk(wo_flat, b, h, j)
            if cutlass.const_expr(self.iket):
                cute.experimental.iket.range_pop()
                cute.experimental.iket.range_push("loads_conv")

            # f (BF16, from the GEMM's epilogue) and the beta logits
            freg = cute.make_rmem_tensor((T,), Float32)
            for t in cutlass.range_constexpr(T):
                freg[t] = fbuf[(row0 + t, h * D + j)].to(Float32)
            blp = cute.make_rmem_tensor((nsplit,), Float32)
            if j < T:
                for sp in cutlass.range_constexpr(nsplit):
                    blp[sp] = P[(sp, row0 + j, QKVG + FA + h)]
                acc = Float32(0.0)
                for sp in cutlass.range_constexpr(nsplit):
                    acc = acc + blp[sp]
                sBl[j] = acc.to(bf16).to(Float32)

            # raw projection rows, the output gate, the causal conv (width 4, SiLU), the state / window / ring writes
            greg = cute.make_rmem_tensor((T,), Float32)
            vreg = cute.make_rmem_tensor((T,), Float32)
            S = P.shape[0]
            for i in cutlass.range_constexpr(T):
                aq = Float32(0.0)
                ak = Float32(0.0)
                av = Float32(0.0)
                ag = Float32(0.0)
                for sp in cutlass.range_constexpr(S):
                    aq = aq + P[(sp, row0 + i, cq)]
                    ak = ak + P[(sp, row0 + i, ck)]
                    av = av + P[(sp, row0 + i, cv)]
                    ag = ag + P[(sp, row0 + i, QKV + h * D + j)]
                xq[3 + i] = aq.to(bf16).to(Float32)                 # the GEMM's BF16 output, as the baseline rounds it
                xk[3 + i] = ak.to(bf16).to(Float32)
                xv[3 + i] = av.to(bf16).to(Float32)
                greg[i] = ag.to(bf16).to(Float32)
                if cutlass.const_expr(self.zero_p):
                    P[(0, row0 + i, cq)] = Float32(0.0)
                    P[(0, row0 + i, ck)] = Float32(0.0)
                    P[(0, row0 + i, cv)] = Float32(0.0)
                    P[(0, row0 + i, QKV + h * D + j)] = Float32(0.0)
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("conv_stores")
        if cutlass.const_expr(self.state_at == "loads"):
            if cutlass.const_expr(self.state_tma):
                if has_state:
                    gH = cute.local_tile(state_tensor, (D, D), (0, 0, h, slot))
                    tHsH, tHgH = cpasync.tma_partition(state_atom, 0, cute.make_layout(1),
                                                        cute.group_modes(sH, 0, 2), cute.group_modes(gH, 0, 2))
                    if warp == 0:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(state_bar, D * D * 2)
                        cute.copy(state_atom, tHgH, tHsH, tma_bar_ptr=state_bar)
                else:
                    # a padded request: zero the 32 KB tile as 16 x 16 B per thread (the swizzle is irrelevant for
                    # zeros; 128 swizzled scalar stores per thread cost ~1 us on the grid's last CTAs)
                    zero8 = cute.make_rmem_tensor((8,), bf16)
                    for e in cutlass.range_constexpr(8):
                        zero8[e] = bf16(0.0)
                    hflat = cute.make_tensor(cute.recast_ptr(st.sH.data_ptr(), dtype=bf16),
                                             cute.make_layout((D * D,), stride=(1,)))
                    for i in cutlass.range_constexpr(D // 8):
                        cute.autovec_copy(zero8, cute.make_tensor(hflat.iterator + (i * D + j) * 8,
                                                                  cute.make_layout((8,))))
            else:
                sbase = sH.iterator.toint()
                if has_state:
                    gbase = ssm_state[(slot, h, None, None)].iterator.toint()
                    for i in cutlass.range_constexpr(D // 8):
                        c = i * D + j
                        row = c // 16
                        col = c % 16
                        _cp_async_16(gbase + cutlass.Int64(c * 16), sbase + Int32(row * (HP * 2) + col * 16))
                if not has_state:
                    zero8 = cute.make_rmem_tensor((8,), bf16)
                    for e in cutlass.range_constexpr(8):
                        zero8[e] = bf16(0.0)
                    for i in cutlass.range_constexpr(D // 8):
                        c = i * D + j
                        row = c // 16
                        col = c % 16
                        cute.autovec_copy(zero8, cute.make_tensor(sH[(row, None)].iterator + col * 8,
                                                                  cute.make_layout((8,))))
                cute.arch.cp_async_commit_group()


        for i in cutlass.range_constexpr(T):
            aq = Float32(0.0)
            ak = Float32(0.0)
            av = Float32(0.0)
            for w in cutlass.range_constexpr(4):
                aq = aq + xq[i + w] * wq[w]
                ak = ak + xk[i + w] * wk[w]
                av = av + xv[i + w] * wv[w]
            aq = aq * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-aq, fastmath=True))
            ak = ak * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-ak, fastmath=True))
            av = av * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-av, fastmath=True))
            qb = aq.to(bf16)
            kb = ak.to(bf16)
            vb = av.to(bf16)
            sA[(i, j)] = _f32_bits(kb.to(Float32))
            sA[(T + i, j)] = _f32_bits(qb.to(Float32))
            vreg[i] = vb.to(Float32)
            for w in cutlass.range_constexpr(3):
                conv_window[(b, i, w, cq)] = xq[i + 1 + w].to(bf16)
                conv_window[(b, i, w, ck)] = xk[i + 1 + w].to(bf16)
                conv_window[(b, i, w, cv)] = xv[i + 1 + w].to(bf16)
            if has_state:
                ring_rawv[(slot, h, i, j)] = vb
                ring_rawk[(slot, h, i, j)] = kb
        if has_state:
            for w in cutlass.range_constexpr(3):
                conv_state[(slot, w, cq)] = xq[T + w].to(bf16)
                conv_state[(slot, w, ck)] = xk[T + w].to(bf16)
                conv_state[(slot, w, cv)] = xv[T + w].to(bf16)
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("conv_sync")
        cute.arch.sync_threads()
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("norms")

        # L2 norms of q_t, k_t (warp w: steps 2w, 2w + 1); sA holds f32 bit patterns
        for u in cutlass.range_constexpr(2):
            t = warp * 2 + u
            sq = Float32(0.0)
            sk = Float32(0.0)
            for c in cutlass.range_constexpr(4):
                kv = Float32(llvm.bitcast(mlir_T.f32(), sA[(t, lane * 4 + c)].ir_value()))
                qv = Float32(llvm.bitcast(mlir_T.f32(), sA[(T + t, lane * 4 + c)].ir_value()))
                sq = sq + qv * qv
                sk = sk + kv * kv
            sq = cute.arch.warp_reduction_sum(sq)
            sk = cute.arch.warp_reduction_sum(sk)
            if lane == 0:
                sRq[t] = cute.math.rsqrt(sq + Float32(EPS_L2), fastmath=True)
                sRk[t] = cute.math.rsqrt(sk + Float32(EPS_L2), fastmath=True)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.pf_wo > 0 and self.pf_mode == "bulk" and self.pf_at == "norms"):
            _pf_wo_bulk(wo_flat, b, h, j)
        if cutlass.const_expr(self.state_at == "norms"):
            if cutlass.const_expr(self.state_tma):
                if has_state:
                    gH = cute.local_tile(state_tensor, (D, D), (0, 0, h, slot))
                    tHsH, tHgH = cpasync.tma_partition(state_atom, 0, cute.make_layout(1),
                                                        cute.group_modes(sH, 0, 2), cute.group_modes(gH, 0, 2))
                    if warp == 0:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(state_bar, D * D * 2)
                        cute.copy(state_atom, tHgH, tHsH, tma_bar_ptr=state_bar)
                else:
                    # a padded request: zero the 32 KB tile as 16 x 16 B per thread (the swizzle is irrelevant for
                    # zeros; 128 swizzled scalar stores per thread cost ~1 us on the grid's last CTAs)
                    zero8 = cute.make_rmem_tensor((8,), bf16)
                    for e in cutlass.range_constexpr(8):
                        zero8[e] = bf16(0.0)
                    hflat = cute.make_tensor(cute.recast_ptr(st.sH.data_ptr(), dtype=bf16),
                                             cute.make_layout((D * D,), stride=(1,)))
                    for i in cutlass.range_constexpr(D // 8):
                        cute.autovec_copy(zero8, cute.make_tensor(hflat.iterator + (i * D + j) * 8,
                                                                  cute.make_layout((8,))))
            else:
                sbase = sH.iterator.toint()
                if has_state:
                    gbase = ssm_state[(slot, h, None, None)].iterator.toint()
                    for i in cutlass.range_constexpr(D // 8):
                        c = i * D + j
                        row = c // 16
                        col = c % 16
                        _cp_async_16(gbase + cutlass.Int64(c * 16), sbase + Int32(row * (HP * 2) + col * 16))
                if not has_state:
                    zero8 = cute.make_rmem_tensor((8,), bf16)
                    for e in cutlass.range_constexpr(8):
                        zero8[e] = bf16(0.0)
                    for i in cutlass.range_constexpr(D // 8):
                        c = i * D + j
                        row = c // 16
                        col = c % 16
                        cute.autovec_copy(zero8, cute.make_tensor(sH[(row, None)].iterator + col * 8,
                                                                  cute.make_layout((8,))))
                cute.arch.cp_async_commit_group()


        # --- per-K log decay, beta, the TF32 operands (in place) -----------------------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("gates")
        G = Float32(0.0)
        for t in cutlass.range_constexpr(T):
            f = freg[t]
            x = f + dtb
            g_t = Float32(LOWER_BOUND) * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-(a_exp * x), fastmath=True))
            if has_state:
                ring_g[(slot, h, t, j)] = g_t
            G = G + g_t
            eg = cute.math.exp(G, fastmath=True)
            emg = cute.math.exp(-G, fastmath=True)
            kv = Float32(llvm.bitcast(mlir_T.f32(), sA[(t, j)].ir_value()))
            qv = Float32(llvm.bitcast(mlir_T.f32(), sA[(T + t, j)].ir_value()))
            kn = kv * sRk[t]
            qn = qv * sRq[t] * Float32(SCALE)
            sA[(t, j)] = _tf32_bits(kn * eg)
            sA[(T + t, j)] = _tf32_bits(qn * eg)
            sKc[(t, j)] = _tf32_bits(kn * emg)
        if j < T:
            beta = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-sBl[j], fastmath=True))
            sBeta[j] = beta
            if has_state:
                ring_beta[(slot, h, j)] = beta
        if cutlass.const_expr(self.pf_wo > 0 and self.pf_mode == "bulk" and self.pf_at == "gates"):
            _pf_wo_bulk(wo_flat, b, h, j)
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("state_wait")
        if cutlass.const_expr(self.state_tma):
            if has_state:
                cute.arch.mbarrier_wait(state_bar, 0)
        else:
            cute.arch.cp_async_wait_group(0)           # the state tile
        cute.arch.sync_threads()

        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("zr_mma")
        if cutlass.const_expr(self.pf_wo > 0 and self.pf_mode == "bulk" and self.pf_at == "zr"):
            _pf_wo_bulk(wo_flat, b, h, j)
        accs = cute.make_rmem_tensor((4, 4), Float32)
        for i in cutlass.range_constexpr(16):
            accs[i // 4, i % 4] = Float32(0.0)
        for ks in cutlass.range_constexpr(D // 8):
            k0 = ks * 8
            a0 = sA[(g_id, k0 + tig)]
            a1 = sA[(g_id + T, k0 + tig)]
            a2 = sA[(g_id, k0 + tig + 4)]
            a3 = sA[(g_id + T, k0 + tig + 4)]
            for nt in cutlass.range_constexpr(4):
                n0 = warp * 32 + nt * 8
                b0 = _f32_bits(sH[(n0 + g_id, k0 + tig)].to(Float32))
                b1 = _f32_bits(sH[(n0 + g_id, k0 + tig + 4)].to(Float32))
                d0, d1, d2, d3 = _mma_tf32_16x8x8(a0, a1, a2, a3, b0, b1, accs[nt, 0], accs[nt, 1], accs[nt, 2],
                                                  accs[nt, 3], right_exact=True)
                accs[nt, 0] = d0
                accs[nt, 1] = d1
                accs[nt, 2] = d2
                accs[nt, 3] = d3
        for nt in cutlass.range_constexpr(4):
            col = warp * 32 + nt * 8 + 2 * tig
            sZ[(g_id, col)] = accs[nt, 0]
            sZ[(g_id, col + 1)] = accs[nt, 1]
            sR[(g_id, col)] = accs[nt, 2]
            sR[(g_id, col + 1)] = accs[nt, 3]
        if warp == 0:
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            for ks in cutlass.range_constexpr(D // 8):
                k0 = ks * 8
                a0 = sA[(g_id, k0 + tig)]
                a1 = sA[(g_id + T, k0 + tig)]
                a2 = sA[(g_id, k0 + tig + 4)]
                a3 = sA[(g_id + T, k0 + tig + 4)]
                b0 = sKc[(g_id, k0 + tig)]
                b1 = sKc[(g_id, k0 + tig + 4)]
                c0, c1, c2, c3 = _mma_tf32_16x8x8(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)
            sAB[(0, g_id, 2 * tig)] = c0
            sAB[(0, g_id, 2 * tig + 1)] = c1
            sAB[(1, g_id, 2 * tig)] = c2
            sAB[(1, g_id, 2 * tig + 1)] = c3
        cute.arch.sync_threads()

        # --- per value column j: corrections u_t, outputs o_t, gated RMSNorm ---------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("epilogue")
        uu = cute.make_rmem_tensor((T,), Float32)
        ob = cute.make_rmem_tensor((T,), Float32)
        for t in cutlass.range_constexpr(T):
            acc = vreg[t] - sZ[(t, j)]
            for i in cutlass.range_constexpr(t):
                acc = acc - sAB[(0, t, i)] * uu[i]
            uu[t] = sBeta[t] * acc
        for t in cutlass.range_constexpr(T):
            o = sR[(t, j)]
            for i in cutlass.range_constexpr(t + 1):
                o = o + sAB[(1, t, i)] * uu[i]
            ob[t] = o.to(bf16).to(Float32)
        for t in cutlass.range_constexpr(T):
            ss = cute.arch.warp_reduction_sum(ob[t] * ob[t])
            if lane == 0:
                sRed[(t, warp)] = ss
        cute.arch.sync_threads()
        for t in cutlass.range_constexpr(T):
            tot = sRed[(t, 0)] + sRed[(t, 1)] + sRed[(t, 2)] + sRed[(t, 3)]
            rstd = cute.math.rsqrt(tot * Float32(1.0 / D) + Float32(EPS_NORM), fastmath=True)
            y = ob[t] * rstd * onorm * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-greg[t], fastmath=True))
            Y[(row0 + t, h * D + j)] = y.to(bf16)
        if cutlass.const_expr(self.zero_late):
            for i in cutlass.range_constexpr(T):
                P[(0, row0 + i, cq)] = Float32(0.0)
                P[(0, row0 + i, ck)] = Float32(0.0)
                P[(0, row0 + i, cv)] = Float32(0.0)
                P[(0, row0 + i, QKV + h * D + j)] = Float32(0.0)
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()


class KdaCoreV3:
    def __init__(self, iket=False):
        self.threads = HEAD_DIM
        self.iket = iket

    @cute.jit
    def __call__(self, P: cute.Tensor, Fb: cute.Tensor, fbuf: cute.Tensor, conv_w: cute.Tensor, A_log: cute.Tensor,
                 dt_bias: cute.Tensor, o_norm: cute.Tensor, conv_state: cute.Tensor, ssm_state: cute.Tensor,
                 cache_indices: cute.Tensor, conv_window: cute.Tensor, ring_rawv: cute.Tensor, ring_rawk: cute.Tensor,
                 ring_g: cute.Tensor, ring_beta: cute.Tensor, Y: cute.Tensor, counter: cute.Tensor, target: Int32,
                 bs: Int32, stream: cuda.CUstream):
        self.kernel(P, Fb, fbuf, conv_w, A_log, dt_bias, o_norm, conv_state, ssm_state, cache_indices, conv_window,
                    ring_rawv, ring_rawk, ring_g, ring_beta, Y, counter, target).launch(
            grid=(HEADS, bs, 1), block=[self.threads, 1, 1], stream=stream, use_pdl=USE_PDL)

    @cute.kernel
    def kernel(self, P: cute.Tensor, Fb: cute.Tensor, fbuf: cute.Tensor, conv_w: cute.Tensor, A_log: cute.Tensor,
               dt_bias: cute.Tensor, o_norm: cute.Tensor, conv_state: cute.Tensor, ssm_state: cute.Tensor,
               cache_indices: cute.Tensor, conv_window: cute.Tensor, ring_rawv: cute.Tensor, ring_rawk: cute.Tensor,
               ring_g: cute.Tensor, ring_beta: cute.Tensor, Y: cute.Tensor, counter: cute.Tensor, target: Int32):
        bf16 = cutlass.BFloat16
        D = HEAD_DIM
        T = ROWS
        HP = D + 8          # padded state row (bf16 elements)
        AP = D + 4          # padded operand row (32-bit words)

        @cute.struct
        class SharedStorage:
            sH: cute.struct.MemRange[cutlass.BFloat16, D * HP]   # state [v][k], k contiguous
            sA: cute.struct.MemRange[Int32, 2 * T * AP]          # rows 0..7: k (f32 bits, then TF32 K~); 8..15: q / Q~
            sKc: cute.struct.MemRange[Int32, T * AP]             # TF32 bits: e^{-G} kn
            sZ: cute.struct.MemRange[Float32, T * D]
            sR: cute.struct.MemRange[Float32, T * D]
            sAB: cute.struct.MemRange[Float32, 2 * T * T]
            sBeta: cute.struct.MemRange[Float32, T]
            sRq: cute.struct.MemRange[Float32, T]
            sRk: cute.struct.MemRange[Float32, T]
            sRed: cute.struct.MemRange[Float32, T * 4]

        smem = utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        sH = st.sH.get_tensor(cute.make_layout((D, D), stride=(HP, 1)))
        sA = st.sA.get_tensor(cute.make_layout((2 * T, D), stride=(AP, 1)))
        sKc = st.sKc.get_tensor(cute.make_layout((T, D), stride=(AP, 1)))
        sZ = st.sZ.get_tensor(cute.make_layout((T, D), stride=(D, 1)))
        sR = st.sR.get_tensor(cute.make_layout((T, D), stride=(D, 1)))
        sAB = st.sAB.get_tensor(cute.make_layout((2, T, T), stride=(T * T, T, 1)))
        lay1 = cute.make_layout((T,), stride=(1,))
        sBeta = st.sBeta.get_tensor(lay1)
        sRq = st.sRq.get_tensor(lay1)
        sRk = st.sRk.get_tensor(lay1)
        sRed = st.sRed.get_tensor(cute.make_layout((T, 4), stride=(4, 1)))

        tidx, _, _ = cute.arch.thread_idx()
        h, b, _ = cute.arch.block_idx()
        j = tidx
        warp = j // 32
        lane = j % 32
        g_id = lane // 4
        tig = lane % 4
        slot = cache_indices[b]
        has_state = slot >= 0
        row0 = b * T

        # --- prologue (independent of the previous kernel): state tile -> smem (cp.async), conv state, weights -----
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_push("prologue")
        if has_state:
            gbase = ssm_state[(slot, h, None, None)].iterator.toint()      # byte address of the [128 x 128] tile
            sbase = sH.iterator.toint()
            for i in cutlass.range_constexpr(D // 8):
                c = i * D + j                                              # 16-byte chunk index 0 .. 2047
                row = c // 16
                col = c % 16
                _cp_async_16(gbase + cutlass.Int64(c * 16), sbase + Int32(row * (HP * 2) + col * 16))
        else:
            zero8 = cute.make_rmem_tensor((8,), bf16)
            for e in cutlass.range_constexpr(8):
                zero8[e] = bf16(0.0)
            for i in cutlass.range_constexpr(D // 8):
                c = i * D + j
                row = c // 16
                col = c % 16
                cute.autovec_copy(zero8, cute.make_tensor(sH[(row, None)].iterator + col * 8, cute.make_layout((8,))))
        cute.arch.cp_async_commit_group()

        cq = h * D + j
        ck = QKV // 3 + h * D + j
        cv = 2 * (QKV // 3) + h * D + j
        xq = cute.make_rmem_tensor((T + 3,), Float32)
        xk = cute.make_rmem_tensor((T + 3,), Float32)
        xv = cute.make_rmem_tensor((T + 3,), Float32)
        for w in cutlass.range_constexpr(3):
            if has_state:
                xq[w] = conv_state[(slot, w, cq)].to(Float32)
                xk[w] = conv_state[(slot, w, ck)].to(Float32)
                xv[w] = conv_state[(slot, w, cv)].to(Float32)
            else:
                xq[w] = Float32(0.0)
                xk[w] = Float32(0.0)
                xv[w] = Float32(0.0)
        wq = cute.make_rmem_tensor((4,), Float32)
        wk = cute.make_rmem_tensor((4,), Float32)
        wv = cute.make_rmem_tensor((4,), Float32)
        cute.autovec_copy(conv_w[(cq, None)], wq)
        cute.autovec_copy(conv_w[(ck, None)], wk)
        cute.autovec_copy(conv_w[(cv, None)], wv)
        a_exp = cute.math.exp(A_log[h])
        dtb = dt_bias[h * D + j]
        onorm = o_norm[j].to(Float32)

        # --- everything below reads the previous kernels' outputs --------------------------------------------------
        # PDL covers the f GEMM (and through it the reduce and bfa kernels); the qkvg GEMM is two launches up the
        # chain, so its completion is a software counter: every qkvg CTA adds one once its tile is visible.
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("pdl_wait")
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if tidx == 0:
            seen = Int32(cute.arch.load(counter.iterator, Int32, sem="acquire", scope="gpu"))
            while seen < target:
                seen = Int32(cute.arch.load(counter.iterator, Int32, sem="acquire", scope="gpu"))
        cute.arch.sync_threads()
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("loads_conv")

        # raw projection rows, the output gate, f (BF16) and the beta logits
        greg = cute.make_rmem_tensor((T,), Float32)
        vreg = cute.make_rmem_tensor((T,), Float32)
        freg = cute.make_rmem_tensor((T,), Float32)
        for i in cutlass.range_constexpr(T):
            xq[3 + i] = P[(row0 + i, cq)].to(Float32)
            xk[3 + i] = P[(row0 + i, ck)].to(Float32)
            xv[3 + i] = P[(row0 + i, cv)].to(Float32)
            greg[i] = P[(row0 + i, QKV + h * D + j)].to(Float32)
            freg[i] = fbuf[(row0 + i, h * D + j)].to(Float32)
        if j < T:
            blv = Float32(0.0)
            for sp in cutlass.range_constexpr(Fb.shape[0]):
                blv = blv + Fb[(sp, row0 + j, FA + h)]
            blv = blv.to(bf16).to(Float32)                   # the baseline's BF16 GEMM output
            sBeta[j] = Float32(1.0) / (Float32(1.0) + cute.math.exp(-blv))
        # the causal conv (width 4, SiLU) and the state / window / ring writes
        for i in cutlass.range_constexpr(T):
            aq = Float32(0.0)
            ak = Float32(0.0)
            av = Float32(0.0)
            for w in cutlass.range_constexpr(4):
                aq = aq + xq[i + w] * wq[w]
                ak = ak + xk[i + w] * wk[w]
                av = av + xv[i + w] * wv[w]
            aq = aq / (Float32(1.0) + cute.math.exp(-aq))
            ak = ak / (Float32(1.0) + cute.math.exp(-ak))
            av = av / (Float32(1.0) + cute.math.exp(-av))
            qb = aq.to(bf16)
            kb = ak.to(bf16)
            vb = av.to(bf16)
            sA[(i, j)] = _f32_bits(kb.to(Float32))
            sA[(T + i, j)] = _f32_bits(qb.to(Float32))
            vreg[i] = vb.to(Float32)
            for w in cutlass.range_constexpr(3):
                conv_window[(b, i, w, cq)] = xq[i + 1 + w].to(bf16)
                conv_window[(b, i, w, ck)] = xk[i + 1 + w].to(bf16)
                conv_window[(b, i, w, cv)] = xv[i + 1 + w].to(bf16)
            if has_state:
                ring_rawv[(slot, h, i, j)] = vb
                ring_rawk[(slot, h, i, j)] = kb
        if has_state:
            for w in cutlass.range_constexpr(3):
                conv_state[(slot, w, cq)] = xq[T + w].to(bf16)
                conv_state[(slot, w, ck)] = xk[T + w].to(bf16)
                conv_state[(slot, w, cv)] = xv[T + w].to(bf16)
            if j < T:
                ring_beta[(slot, h, j)] = sBeta[j]
        cute.arch.sync_threads()

        # --- L2 norms of q_t, k_t (warp w: steps 2w, 2w + 1); sA holds f32 bit patterns ------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("norms")
        for u in cutlass.range_constexpr(2):
            t = warp * 2 + u
            sq = Float32(0.0)
            sk = Float32(0.0)
            for c in cutlass.range_constexpr(4):
                kv = Float32(llvm.bitcast(mlir_T.f32(), sA[(t, lane * 4 + c)].ir_value()))
                qv = Float32(llvm.bitcast(mlir_T.f32(), sA[(T + t, lane * 4 + c)].ir_value()))
                sq = sq + qv * qv
                sk = sk + kv * kv
            sq = cute.arch.warp_reduction_sum(sq)
            sk = cute.arch.warp_reduction_sum(sk)
            if lane == 0:
                sRq[t] = Float32(1.0) / cute.math.sqrt(sq + Float32(EPS_L2))
                sRk[t] = Float32(1.0) / cute.math.sqrt(sk + Float32(EPS_L2))
        cute.arch.sync_threads()

        # --- per-K log decay, the TF32 operands (in place) ------------------------------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("gates")
        G = Float32(0.0)
        for t in cutlass.range_constexpr(T):
            x = freg[t] + dtb
            g_t = Float32(LOWER_BOUND) * (Float32(1.0) / (Float32(1.0) + cute.math.exp(-(a_exp * x))))
            if has_state:
                ring_g[(slot, h, t, j)] = g_t
            G = G + g_t
            eg = cute.math.exp(G)
            emg = cute.math.exp(-G)
            kv = Float32(llvm.bitcast(mlir_T.f32(), sA[(t, j)].ir_value()))
            qv = Float32(llvm.bitcast(mlir_T.f32(), sA[(T + t, j)].ir_value()))
            kn = kv * sRk[t]
            qn = qv * sRq[t] * Float32(SCALE)
            sA[(t, j)] = _tf32_bits(kn * eg)
            sA[(T + t, j)] = _tf32_bits(qn * eg)
            sKc[(t, j)] = _tf32_bits(kn * emg)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("zr_mma")
        accs = cute.make_rmem_tensor((4, 4), Float32)
        for i in cutlass.range_constexpr(16):
            accs[i // 4, i % 4] = Float32(0.0)
        for ks in cutlass.range_constexpr(D // 8):
            k0 = ks * 8
            a0 = sA[(g_id, k0 + tig)]
            a1 = sA[(g_id + T, k0 + tig)]
            a2 = sA[(g_id, k0 + tig + 4)]
            a3 = sA[(g_id + T, k0 + tig + 4)]
            for nt in cutlass.range_constexpr(4):
                n0 = warp * 32 + nt * 8
                b0 = _f32_bits(sH[(n0 + g_id, k0 + tig)].to(Float32))
                b1 = _f32_bits(sH[(n0 + g_id, k0 + tig + 4)].to(Float32))
                d0, d1, d2, d3 = _mma_tf32_16x8x8(a0, a1, a2, a3, b0, b1, accs[nt, 0], accs[nt, 1], accs[nt, 2],
                                                  accs[nt, 3], right_exact=True)
                accs[nt, 0] = d0
                accs[nt, 1] = d1
                accs[nt, 2] = d2
                accs[nt, 3] = d3
        for nt in cutlass.range_constexpr(4):
            col = warp * 32 + nt * 8 + 2 * tig
            sZ[(g_id, col)] = accs[nt, 0]
            sZ[(g_id, col + 1)] = accs[nt, 1]
            sR[(g_id, col)] = accs[nt, 2]
            sR[(g_id, col + 1)] = accs[nt, 3]
        if warp == 0:
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            for ks in cutlass.range_constexpr(D // 8):
                k0 = ks * 8
                a0 = sA[(g_id, k0 + tig)]
                a1 = sA[(g_id + T, k0 + tig)]
                a2 = sA[(g_id, k0 + tig + 4)]
                a3 = sA[(g_id + T, k0 + tig + 4)]
                b0 = sKc[(g_id, k0 + tig)]
                b1 = sKc[(g_id, k0 + tig + 4)]
                c0, c1, c2, c3 = _mma_tf32_16x8x8(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)
            sAB[(0, g_id, 2 * tig)] = c0
            sAB[(0, g_id, 2 * tig + 1)] = c1
            sAB[(1, g_id, 2 * tig)] = c2
            sAB[(1, g_id, 2 * tig + 1)] = c3
        cute.arch.sync_threads()

        # --- per value column j: corrections u_t, outputs o_t, gated RMSNorm ---------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("epilogue")
        uu = cute.make_rmem_tensor((T,), Float32)
        ob = cute.make_rmem_tensor((T,), Float32)
        for t in cutlass.range_constexpr(T):
            acc = vreg[t] - sZ[(t, j)]
            for i in cutlass.range_constexpr(t):
                acc = acc - sAB[(0, t, i)] * uu[i]
            uu[t] = sBeta[t] * acc
        for t in cutlass.range_constexpr(T):
            o = sR[(t, j)]
            for i in cutlass.range_constexpr(t + 1):
                o = o + sAB[(1, t, i)] * uu[i]
            ob[t] = o.to(bf16).to(Float32)
        for t in cutlass.range_constexpr(T):
            ss = cute.arch.warp_reduction_sum(ob[t] * ob[t])
            if lane == 0:
                sRed[(t, warp)] = ss
        cute.arch.sync_threads()
        for t in cutlass.range_constexpr(T):
            tot = sRed[(t, 0)] + sRed[(t, 1)] + sRed[(t, 2)] + sRed[(t, 3)]
            rstd = Float32(1.0) / cute.math.sqrt(tot * Float32(1.0 / D) + Float32(EPS_NORM))
            y = ob[t] * rstd * onorm * (Float32(1.0) / (Float32(1.0) + cute.math.exp(-greg[t])))
            Y[(row0 + t, h * D + j)] = y.to(bf16)
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()


# ----------------------------------------------------------------------------------------------------------------------
# F = sum of the bfa split-K partials, rounded to BF16 (one CTA of 128 threads per token tile; thread = row).
# ----------------------------------------------------------------------------------------------------------------------
class ReduceF:
    @cute.jit
    def __call__(self, Fp: cute.Tensor, Fb: cute.Tensor, m_tiles: Int32, stream: cuda.CUstream):
        self.kernel(Fp, Fb).launch(grid=(m_tiles, 1, 1), block=[TILE_M, 1, 1], stream=stream, use_pdl=USE_PDL)

    @cute.kernel
    def kernel(self, Fp: cute.Tensor, Fb: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        row = bidx * TILE_M + tidx
        S = Fp.shape[0]
        W = Fb.shape[1]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        chunk = cute.make_rmem_tensor((8,), Float32)
        acc = cute.make_rmem_tensor((8,), Float32)
        out = cute.make_rmem_tensor((8,), cutlass.BFloat16)
        for c0 in cutlass.range_constexpr(0, W, 8):
            for e in cutlass.range_constexpr(8):
                acc[e] = Float32(0.0)
            for sp in cutlass.range_constexpr(S):
                cute.autovec_copy(cute.make_tensor(Fp[(sp, row, None)].iterator + c0, cute.make_layout((8,))), chunk)
                for e in cutlass.range_constexpr(8):
                    acc[e] = acc[e] + chunk[e]
            out.store(acc.load().to(cutlass.BFloat16))
            cute.autovec_copy(out, cute.make_tensor(Fb[(row, None)].iterator + c0, cute.make_layout((8,))))


# ----------------------------------------------------------------------------------------------------------------------
# FGate: F = sum of the bfa partials (FP32) rounded to BF16, f = F_a @ w_fb^T (BF16 out) for one (token tile, head)
# per CTA on mma.sync m16n8k16 BF16.  grid (m_tiles, 12), 128 threads.
# ----------------------------------------------------------------------------------------------------------------------
class FGate:
    @cute.jit
    def __call__(self, Fp: cute.Tensor, w_fb32: cute.Tensor, fbuf: cute.Tensor, m_tiles: Int32,
                 stream: cuda.CUstream):
        self.kernel(Fp, w_fb32, fbuf).launch(grid=(m_tiles, HEADS, 1), block=[128, 1, 1], stream=stream,
                                             use_pdl=USE_PDL)

    @cute.kernel
    def kernel(self, Fp: cute.Tensor, w_fb32: cute.Tensor, fbuf: cute.Tensor):
        D = HEAD_DIM
        AP = D // 2 + 4                      # padded row in 32-bit words (bf16 pairs): 272 B, conflict-free frags
        S = Fp.shape[0]

        @cute.struct
        class SharedStorage:
            sA: cute.struct.MemRange[Int32, TILE_M * AP]      # F_a rows as bf16 pairs
            sB: cute.struct.MemRange[Int32, D * AP]           # w_fb head slice as bf16 pairs ([n][k])

        smem = utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        sA = st.sA.get_tensor(cute.make_layout((TILE_M, D // 2), stride=(AP, 1)))
        sB = st.sB.get_tensor(cute.make_layout((D, D // 2), stride=(AP, 1)))
        tidx, _, _ = cute.arch.thread_idx()
        m, h, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        g_id = lane // 4
        tig = lane % 4
        row0 = m * TILE_M

        # w_fb head slice -> smem (weights: before the PDL wait), 16 chunks of 16 B per thread, coalesced
        for i in cutlass.range_constexpr(16):
            c = i * 128 + tidx
            r = c // 16
            c4 = c % 16
            cute.autovec_copy(cute.make_tensor(w_fb32[(h * D + r, None)].iterator + c4 * 4, cute.make_layout((4,))),
                              cute.make_tensor(sB[(r, None)].iterator + c4 * 4, cute.make_layout((4,))))
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        # F_a tile: sum the S partials, round to BF16 pairs -> smem; 32 chunks of 4 floats per thread, coalesced
        chunk = cute.make_rmem_tensor((4,), Float32)
        acc = cute.make_rmem_tensor((4,), Float32)
        for i in cutlass.range_constexpr(32):
            c = i * 128 + tidx
            r = c // 32
            c4 = c % 32
            for e in cutlass.range_constexpr(4):
                acc[e] = Float32(0.0)
            for sp in cutlass.range_constexpr(S):
                cute.autovec_copy(cute.make_tensor(Fp[(sp, row0 + r, None)].iterator + c4 * 4, cute.make_layout((4,))),
                                  chunk)
                for e in cutlass.range_constexpr(4):
                    acc[e] = acc[e] + chunk[e]
            sA[(r, c4 * 2)] = _cvt_bf16x2(acc[0], acc[1])
            sA[(r, c4 * 2 + 1)] = _cvt_bf16x2(acc[2], acc[3])
        cute.arch.sync_threads()

        # f[rows 32w .. 32w+31, 0..127] = A[rows, :] @ B[:, :]^T, 4 column groups of 32
        for ng in cutlass.range_constexpr(4):
            accs = cute.make_rmem_tensor((2, 4, 4), Float32)
            for i in cutlass.range_constexpr(32):
                accs[i // 16, (i // 4) % 4, i % 4] = Float32(0.0)
            for ks in cutlass.range_constexpr(D // 16):
                kw = ks * 8                                   # k-step base in bf16 pairs
                for nt in cutlass.range_constexpr(4):
                    n0 = ng * 32 + nt * 8
                    b0 = sB[(n0 + g_id, kw + tig)]
                    b1 = sB[(n0 + g_id, kw + 4 + tig)]
                    for mb in cutlass.range_constexpr(2):
                        ra = warp * 32 + mb * 16 + g_id
                        a0 = sA[(ra, kw + tig)]
                        a1 = sA[(ra + 8, kw + tig)]
                        a2 = sA[(ra, kw + 4 + tig)]
                        a3 = sA[(ra + 8, kw + 4 + tig)]
                        d0, d1, d2, d3 = _mma_bf16_16x8x16(a0, a1, a2, a3, b0, b1, accs[mb, nt, 0], accs[mb, nt, 1],
                                                           accs[mb, nt, 2], accs[mb, nt, 3])
                        accs[mb, nt, 0] = d0
                        accs[mb, nt, 1] = d1
                        accs[mb, nt, 2] = d2
                        accs[mb, nt, 3] = d3
            fb32 = cute.recast_tensor(fbuf, Int32)            # bf16 pairs
            for nt in cutlass.range_constexpr(4):
                for mb in cutlass.range_constexpr(2):
                    ra = row0 + warp * 32 + mb * 16 + g_id
                    colw = (h * D + ng * 32 + nt * 8) // 2 + tig
                    fb32[(ra, colw)] = _cvt_bf16x2(accs[mb, nt, 0], accs[mb, nt, 1])
                    fb32[(ra + 8, colw)] = _cvt_bf16x2(accs[mb, nt, 2], accs[mb, nt, 3])


class KdaCoreV4:
    def __init__(self, iket=False):
        self.threads = HEAD_DIM
        self.iket = iket

    @cute.jit
    def __call__(self, P: cute.Tensor, Fp: cute.Tensor, w_fb32: cute.Tensor, conv_w: cute.Tensor, A_log: cute.Tensor,
                 dt_bias: cute.Tensor, o_norm: cute.Tensor, conv_state: cute.Tensor, ssm_state: cute.Tensor,
                 cache_indices: cute.Tensor, conv_window: cute.Tensor, ring_rawv: cute.Tensor, ring_rawk: cute.Tensor,
                 ring_g: cute.Tensor, ring_beta: cute.Tensor, Y: cute.Tensor, bs: Int32, stream: cuda.CUstream):
        self.kernel(P, Fp, w_fb32, conv_w, A_log, dt_bias, o_norm, conv_state, ssm_state, cache_indices, conv_window,
                    ring_rawv, ring_rawk, ring_g, ring_beta, Y).launch(
            grid=(HEADS, bs, 1), block=[self.threads, 1, 1], stream=stream, use_pdl=USE_PDL)

    @cute.kernel
    def kernel(self, P: cute.Tensor, Fp: cute.Tensor, w_fb32: cute.Tensor, conv_w: cute.Tensor, A_log: cute.Tensor,
               dt_bias: cute.Tensor, o_norm: cute.Tensor, conv_state: cute.Tensor, ssm_state: cute.Tensor,
               cache_indices: cute.Tensor, conv_window: cute.Tensor, ring_rawv: cute.Tensor, ring_rawk: cute.Tensor,
               ring_g: cute.Tensor, ring_beta: cute.Tensor, Y: cute.Tensor):
        bf16 = cutlass.BFloat16
        D = HEAD_DIM
        T = ROWS
        HP = D + 8               # state row stride (bf16): 272 B, 16 B aligned, conflict-free fragment loads
        AP = D + 4               # TF32 / f32 operand row stride (words): 528 B -> banks 4 g_id + tig distinct
        PP = D // 2 + 4          # bf16-pair row stride (words): 272 B
        XR = 3 * 16              # sX row = q | k | v chunks of 16 B (3 x 256 B)
        S = Fp.shape[0]
        QW = D // 2              # words per 128-channel bf16 row

        @cute.struct
        class SharedStorage:
            r1: cute.struct.MemRange[cutlass.BFloat16, D * HP]       # state tile; later Z / R (f32)
            sx: cute.struct.MemRange[Int32, 11 * XR * 4]             # 11 raw rows x (q|k|v) as bf16 pairs; later K~/Q~
            sf: cute.struct.MemRange[Int32, T * PP]                  # F_a rows as bf16 pairs
            sa: cute.struct.MemRange[Int32, 2 * T * AP]              # k rows 0..7, q rows 8..15 (f32 bits); later Kc
            sab: cute.struct.MemRange[Float32, 2 * T * T]
            sbl: cute.struct.MemRange[Float32, T]
            sbeta: cute.struct.MemRange[Float32, T]
            srq: cute.struct.MemRange[Float32, T]
            srk: cute.struct.MemRange[Float32, T]
            sred: cute.struct.MemRange[Float32, T * 4]

        smem = utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        sH = st.r1.get_tensor(cute.make_layout((D, HP), stride=(HP, 1)))
        r1_f32 = cute.recast_ptr(st.r1.data_ptr(), dtype=Float32)
        sZ = cute.make_tensor(r1_f32, cute.make_layout((T, D), stride=(D, 1)))
        sR = cute.make_tensor(r1_f32 + T * D, cute.make_layout((T, D), stride=(D, 1)))
        sX = st.sx.get_tensor(cute.make_layout((11, XR * 4), stride=(XR * 4, 1)))        # [row][word]
        sKQ = st.sx.get_tensor(cute.make_layout((2 * T, AP), stride=(AP, 1)))             # K~ rows 0..7, Q~ 8..15
        sF = st.sf.get_tensor(cute.make_layout((T, PP), stride=(PP, 1)))
        sA = st.sa.get_tensor(cute.make_layout((2 * T, AP), stride=(AP, 1)))
        sKc = st.sa.get_tensor(cute.make_layout((T, AP), stride=(AP, 1)))
        sAB = st.sab.get_tensor(cute.make_layout((2, T, T), stride=(T * T, T, 1)))
        lay1 = cute.make_layout((T,), stride=(1,))
        sBl = st.sbl.get_tensor(lay1)
        sBeta = st.sbeta.get_tensor(lay1)
        sRq = st.srq.get_tensor(lay1)
        sRk = st.srk.get_tensor(lay1)
        sRed = st.sred.get_tensor(cute.make_layout((T, 4), stride=(4, 1)))
        # f (8 x 128 f32) lives in the raw-row region once the conv is done (sKQ overwrites it only after the
        # gates have read it)
        sFo = cute.make_tensor(cute.recast_ptr(st.sx.data_ptr(), dtype=Float32), cute.make_layout((T, D), stride=(D, 1)))

        tidx, _, _ = cute.arch.thread_idx()
        h, b, _ = cute.arch.block_idx()
        j = tidx
        warp = j // 32
        lane = j % 32
        g_id = lane // 4
        tig = lane % 4
        slot = cache_indices[b]
        has_state = slot >= 0
        row0 = b * T
        c_q = h * D                       # channel bases of this head in the 4608-wide q | k | v rows
        c_k = QKV // 3 + h * D
        c_v = 2 * (QKV // 3) + h * D
        sx_base = sX.iterator.toint()

        # ---- phase A ------------------------------------------------------------------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_push("prologue")
        if has_state:
            gbase = ssm_state[(slot, h, None, None)].iterator.toint()
            sbase = sH.iterator.toint()
            for i in cutlass.range_constexpr(D // 8):
                c = i * D + j
                _cp_async_16(gbase + cutlass.Int64(c * 16), sbase + Int32((c // 16) * (HP * 2) + (c % 16) * 16))
            # conv-state rows: 3 w x 3 tensors x 16 chunks = 144 chunks
            cs_base = conv_state[(slot, 0, None)].iterator.toint()
            for m in cutlass.range_constexpr(2):
                c = m * 128 + j
                if c < 144:
                    w = c // 48
                    tau = (c // 16) % 3
                    c16 = c % 16
                    goff = w * QKV + (c_q if tau == 0 else (c_k if tau == 1 else c_v)) + c16 * 8
                    _cp_async_16(cs_base + cutlass.Int64(goff * 2), sx_base + Int32((w * XR + tau * 16 + c16) * 16))
        else:
            zero4 = cute.make_rmem_tensor((4,), Int32)
            for e in cutlass.range_constexpr(4):
                zero4[e] = Int32(0)
            for i in cutlass.range_constexpr(D // 8):
                c = i * D + j
                cute.autovec_copy(zero4, cute.make_tensor(cute.recast_ptr(sH.iterator, dtype=Int32)
                                                          + (c // 16) * (HP // 2) + (c % 16) * 4,
                                                          cute.make_layout((4,))))
            for m in cutlass.range_constexpr(2):
                c = m * 128 + j
                if c < 144:
                    cute.autovec_copy(zero4, cute.make_tensor(sX.iterator + c * 4, cute.make_layout((4,))))
        cute.arch.cp_async_commit_group()
        wq = cute.make_rmem_tensor((4,), Float32)
        wk = cute.make_rmem_tensor((4,), Float32)
        wv = cute.make_rmem_tensor((4,), Float32)
        cute.autovec_copy(conv_w[(c_q + j, None)], wq)
        cute.autovec_copy(conv_w[(c_k + j, None)], wk)
        cute.autovec_copy(conv_w[(c_v + j, None)], wv)
        a_exp = cute.math.exp(A_log[h])
        dtb = dt_bias[h * D + j]
        onorm = o_norm[j].to(Float32)

        # ---- phase B ------------------------------------------------------------------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("pdl_wait")
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("loads")
        p_base = P[(row0, None)].iterator.toint()
        for m in cutlass.range_constexpr(3):                       # 8 rows x 48 chunks = 384 chunks
            c = m * 128 + j
            i = c // 48
            tau = (c // 16) % 3
            c16 = c % 16
            goff = i * QKVG + (c_q if tau == 0 else (c_k if tau == 1 else c_v)) + c16 * 8
            _cp_async_16(p_base + cutlass.Int64(goff * 2), sx_base + Int32(((3 + i) * XR + tau * 16 + c16) * 16))
        cute.arch.cp_async_commit_group()
        greg = cute.make_rmem_tensor((T,), Float32)
        for i in cutlass.range_constexpr(T):
            greg[i] = P[(row0 + i, QKV + h * D + j)].to(Float32)
        # F_a: 8 rows x 32 chunks of 4 floats; thread handles chunks j and 128 + j (rows j // 32 and 4 + j // 32)
        f4 = cute.make_rmem_tensor((4,), Float32)
        acc4 = cute.make_rmem_tensor((4,), Float32)
        for m in cutlass.range_constexpr(2):
            r = m * 4 + j // 32
            c4 = j % 32
            for e in cutlass.range_constexpr(4):
                acc4[e] = Float32(0.0)
            for sp in cutlass.range_constexpr(S):
                cute.autovec_copy(cute.make_tensor(Fp[(sp, row0 + r, None)].iterator + c4 * 4, cute.make_layout((4,))),
                                  f4)
                for e in cutlass.range_constexpr(4):
                    acc4[e] = acc4[e] + f4[e]
            sF[(r, c4 * 2)] = _cvt_bf16x2(acc4[0], acc4[1])
            sF[(r, c4 * 2 + 1)] = _cvt_bf16x2(acc4[2], acc4[3])
        if j < T:
            blv = Float32(0.0)
            for sp in cutlass.range_constexpr(S):
                blv = blv + Fp[(sp, row0 + j, FA + h)]
            sBl[j] = blv.to(bf16).to(Float32)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        # ---- phase C: the causal conv (thread j = channel j of q, k, v) -----------------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("conv")
        sXh = cute.make_tensor(cute.recast_ptr(sX.iterator, dtype=bf16), cute.make_layout((11, XR * 8), stride=(XR * 8, 1)))
        xq = cute.make_rmem_tensor((11,), Float32)
        xk = cute.make_rmem_tensor((11,), Float32)
        xv = cute.make_rmem_tensor((11,), Float32)
        for r in cutlass.range_constexpr(11):
            xq[r] = sXh[(r, j)].to(Float32)
            xk[r] = sXh[(r, 128 + j)].to(Float32)
            xv[r] = sXh[(r, 256 + j)].to(Float32)
        vreg = cute.make_rmem_tensor((T,), Float32)
        for i in cutlass.range_constexpr(T):
            aq = Float32(0.0)
            ak = Float32(0.0)
            av = Float32(0.0)
            for w in cutlass.range_constexpr(4):
                aq = aq + xq[i + w] * wq[w]
                ak = ak + xk[i + w] * wk[w]
                av = av + xv[i + w] * wv[w]
            aq = aq * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-aq, fastmath=True))
            ak = ak * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-ak, fastmath=True))
            av = av * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-av, fastmath=True))
            qb = aq.to(bf16)
            kb = ak.to(bf16)
            vb = av.to(bf16)
            vreg[i] = vb.to(Float32)
            sA[(i, j)] = _f32_bits(kb.to(Float32))
            sA[(T + i, j)] = _f32_bits(qb.to(Float32))
            if has_state:
                ring_rawv[(slot, h, i, j)] = vb
                ring_rawk[(slot, h, i, j)] = kb
        # conv_window[b, i, w] = x[i + 1 + w] (16 B chunks straight out of sX): 8 x 3 x 3 x 16 = 1152 chunks
        cw_base = conv_window[(b, 0, 0, None)].iterator.toint()
        chunk = cute.make_rmem_tensor((4,), Int32)
        for m in cutlass.range_constexpr(9):
            c = m * 128 + j
            i = c // 144
            w = (c // 48) % 3
            tau = (c // 16) % 3
            c16 = c % 16
            cute.autovec_copy(cute.make_tensor(sX.iterator + ((i + 1 + w) * XR + tau * 16 + c16) * 4,
                                               cute.make_layout((4,))), chunk)
            goff = (i * 3 + w) * QKV + (c_q if tau == 0 else (c_k if tau == 1 else c_v)) + c16 * 8
            cute.autovec_copy(chunk, cute.make_tensor(cute.recast_ptr(conv_window.iterator, dtype=Int32)
                                                      + (cw_base - conv_window.iterator.toint()) // 4 + goff // 2,
                                                      cute.make_layout((4,))))
        if has_state:
            # conv_state[slot, w] = x[8 + w]: 3 x 3 x 16 = 144 chunks
            cs_base = conv_state[(slot, 0, None)].iterator.toint()
            for m in cutlass.range_constexpr(2):
                c = m * 128 + j
                if c < 144:
                    w = c // 48
                    tau = (c // 16) % 3
                    c16 = c % 16
                    cute.autovec_copy(cute.make_tensor(sX.iterator + ((8 + w) * XR + tau * 16 + c16) * 4,
                                                       cute.make_layout((4,))), chunk)
                    goff = w * QKV + (c_q if tau == 0 else (c_k if tau == 1 else c_v)) + c16 * 8
                    cute.autovec_copy(chunk, cute.make_tensor(cute.recast_ptr(conv_state.iterator, dtype=Int32)
                                                              + (cs_base - conv_state.iterator.toint()) // 4 + goff // 2,
                                                              cute.make_layout((4,))))
        cute.arch.sync_threads()

        # ---- phase D: f^T = w_fb[head] @ F_a^T (m16n8k16 BF16): warp w owns feature rows 32w .. 32w + 31 (two m16
        # tiles), the 8 tokens are the n8 tile.  k is permuted so that each thread's A fragments for all 8 k-steps are
        # 16 contiguous words of its two rows (one 64 B stretch each -> 8 x 16 B loads, issued together); the B
        # fragments (F_a, smem) follow the same permutation.
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("f_mma")
        wrow0 = h * D + warp * 32
        w32 = w_fb32
        chunk4 = cute.make_rmem_tensor((4,), Int32)
        fac = cute.make_rmem_tensor((2, 4), Float32)
        for i in cutlass.range_constexpr(8):
            fac[i // 4, i % 4] = Float32(0.0)
        wa = cute.make_rmem_tensor((2, 2, 16), Int32)            # [m16 tile][row half][word 0..15]
        for mt in cutlass.range_constexpr(2):
            for half in cutlass.range_constexpr(2):
                rsel = wrow0 + mt * 16 + half * 8 + g_id
                for q in cutlass.range_constexpr(4):
                    cute.autovec_copy(cute.make_tensor(w32[(rsel, None)].iterator + 16 * tig + 4 * q,
                                                       cute.make_layout((4,))), chunk4)
                    for e in cutlass.range_constexpr(4):
                        wa[mt, half, 4 * q + e] = chunk4[e]
        for ks in cutlass.range_constexpr(D // 16):
            # k-step ks of thread tig covers k words 16 tig + 2 ks (a0 / a1) and 16 tig + 2 ks + 1 (a2 / a3)
            b0 = sF[(g_id, 16 * tig + 2 * ks)]
            b1 = sF[(g_id, 16 * tig + 2 * ks + 1)]
            for mt in cutlass.range_constexpr(2):
                d0, d1, d2, d3 = _mma_bf16_16x8x16(wa[mt, 0, 2 * ks], wa[mt, 1, 2 * ks], wa[mt, 0, 2 * ks + 1],
                                                   wa[mt, 1, 2 * ks + 1], b0, b1, fac[mt, 0], fac[mt, 1], fac[mt, 2],
                                                   fac[mt, 3])
                fac[mt, 0] = d0
                fac[mt, 1] = d1
                fac[mt, 2] = d2
                fac[mt, 3] = d3
        cute.arch.sync_threads()                       # sX (raw rows) is dead: f goes there
        for mt in cutlass.range_constexpr(2):
            frow = warp * 32 + mt * 16 + g_id
            sFo[(2 * tig, frow)] = fac[mt, 0]
            sFo[(2 * tig + 1, frow)] = fac[mt, 1]
            sFo[(2 * tig, frow + 8)] = fac[mt, 2]
            sFo[(2 * tig + 1, frow + 8)] = fac[mt, 3]

        # ---- phase E: L2 norms of q_t, k_t (warp w: steps 2w, 2w + 1) ------------------------------------------------
        for u in cutlass.range_constexpr(2):
            t = warp * 2 + u
            sq = Float32(0.0)
            sk = Float32(0.0)
            for c in cutlass.range_constexpr(4):
                kf = Float32(llvm.bitcast(mlir_T.f32(), sA[(t, lane * 4 + c)].ir_value()))
                qf = Float32(llvm.bitcast(mlir_T.f32(), sA[(T + t, lane * 4 + c)].ir_value()))
                sk = sk + kf * kf
                sq = sq + qf * qf
            sq = cute.arch.warp_reduction_sum(sq)
            sk = cute.arch.warp_reduction_sum(sk)
            if lane == 0:
                sRq[t] = cute.math.rsqrt(sq + Float32(EPS_L2), fastmath=True)
                sRk[t] = cute.math.rsqrt(sk + Float32(EPS_L2), fastmath=True)
        cute.arch.sync_threads()

        # ---- phase F: gates, cumulative decay, TF32 operands ------------------------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("gates")
        kreg = cute.make_rmem_tensor((T,), Float32)
        qreg = cute.make_rmem_tensor((T,), Float32)
        freg = cute.make_rmem_tensor((T,), Float32)
        for t in cutlass.range_constexpr(T):
            kreg[t] = Float32(llvm.bitcast(mlir_T.f32(), sA[(t, j)].ir_value()))
            qreg[t] = Float32(llvm.bitcast(mlir_T.f32(), sA[(T + t, j)].ir_value()))
            freg[t] = sFo[(t, j)].to(bf16).to(Float32)
        if j < T:
            beta = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-sBl[j], fastmath=True))
            sBeta[j] = beta
            if has_state:
                ring_beta[(slot, h, j)] = beta
        cute.arch.sync_threads()                       # everyone has read sA / sX before they are overwritten
        G = Float32(0.0)
        for t in cutlass.range_constexpr(T):
            x = freg[t] + dtb
            g_t = Float32(LOWER_BOUND) * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-(a_exp * x), fastmath=True))
            if has_state:
                ring_g[(slot, h, t, j)] = g_t
            G = G + g_t
            eg = cute.math.exp(G, fastmath=True)
            emg = cute.math.exp(-G, fastmath=True)
            kn = kreg[t] * sRk[t]
            qn = qreg[t] * sRq[t] * Float32(SCALE)
            sKQ[(t, j)] = _tf32_bits(kn * eg)
            sKQ[(T + t, j)] = _tf32_bits(qn * eg)
            sKc[(t, j)] = _tf32_bits(kn * emg)
        cute.arch.sync_threads()

        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("zr_mma")
        accs = cute.make_rmem_tensor((4, 4), Float32)
        for i in cutlass.range_constexpr(16):
            accs[i // 4, i % 4] = Float32(0.0)
        for ks in cutlass.range_constexpr(D // 8):
            k0 = ks * 8
            a0 = sKQ[(g_id, k0 + tig)]
            a1 = sKQ[(g_id + T, k0 + tig)]
            a2 = sKQ[(g_id, k0 + tig + 4)]
            a3 = sKQ[(g_id + T, k0 + tig + 4)]
            for nt in cutlass.range_constexpr(4):
                n0 = warp * 32 + nt * 8
                b0 = _f32_bits(sH[(n0 + g_id, k0 + tig)].to(Float32))
                b1 = _f32_bits(sH[(n0 + g_id, k0 + tig + 4)].to(Float32))
                d0, d1, d2, d3 = _mma_tf32_16x8x8(a0, a1, a2, a3, b0, b1, accs[nt, 0], accs[nt, 1], accs[nt, 2],
                                                  accs[nt, 3], right_exact=True)
                accs[nt, 0] = d0
                accs[nt, 1] = d1
                accs[nt, 2] = d2
                accs[nt, 3] = d3
        if warp == 0:
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            for ks in cutlass.range_constexpr(D // 8):
                k0 = ks * 8
                a0 = sKQ[(g_id, k0 + tig)]
                a1 = sKQ[(g_id + T, k0 + tig)]
                a2 = sKQ[(g_id, k0 + tig + 4)]
                a3 = sKQ[(g_id + T, k0 + tig + 4)]
                b0 = sKc[(g_id, k0 + tig)]
                b1 = sKc[(g_id, k0 + tig + 4)]
                c0, c1, c2, c3 = _mma_tf32_16x8x8(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)
            sAB[(0, g_id, 2 * tig)] = c0
            sAB[(0, g_id, 2 * tig + 1)] = c1
            sAB[(1, g_id, 2 * tig)] = c2
            sAB[(1, g_id, 2 * tig + 1)] = c3
        cute.arch.sync_threads()                       # the state tile is dead: Z / R go into its space
        for nt in cutlass.range_constexpr(4):
            col = warp * 32 + nt * 8 + 2 * tig
            sZ[(g_id, col)] = accs[nt, 0]
            sZ[(g_id, col + 1)] = accs[nt, 1]
            sR[(g_id, col)] = accs[nt, 2]
            sR[(g_id, col + 1)] = accs[nt, 3]
        cute.arch.sync_threads()

        # ---- phase H: corrections, outputs, gated RMSNorm --------------------------------------------------------
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()
            cute.experimental.iket.range_push("epilogue")
        uu = cute.make_rmem_tensor((T,), Float32)
        ob = cute.make_rmem_tensor((T,), Float32)
        for t in cutlass.range_constexpr(T):
            acc = vreg[t] - sZ[(t, j)]
            for i in cutlass.range_constexpr(t):
                acc = acc - sAB[(0, t, i)] * uu[i]
            uu[t] = sBeta[t] * acc
        for t in cutlass.range_constexpr(T):
            o = sR[(t, j)]
            for i in cutlass.range_constexpr(t + 1):
                o = o + sAB[(1, t, i)] * uu[i]
            ob[t] = o.to(bf16).to(Float32)
        for t in cutlass.range_constexpr(T):
            ss = cute.arch.warp_reduction_sum(ob[t] * ob[t])
            if lane == 0:
                sRed[(t, warp)] = ss
        cute.arch.sync_threads()
        for t in cutlass.range_constexpr(T):
            tot = sRed[(t, 0)] + sRed[(t, 1)] + sRed[(t, 2)] + sRed[(t, 3)]
            rstd = cute.math.rsqrt(tot * Float32(1.0 / D) + Float32(EPS_NORM), fastmath=True)
            y = ob[t] * rstd * onorm * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-greg[t], fastmath=True))
            Y[(row0 + t, h * D + j)] = y.to(bf16)
        if cutlass.const_expr(self.iket):
            cute.experimental.iket.range_pop()


# ----------------------------------------------------------------------------------------------------------------------
# Host side
# ----------------------------------------------------------------------------------------------------------------------
_COMPILED = {}
_SCRATCH = {}


def _dyn(t: torch.Tensor):
    """Fully dynamic layout (GEMM operands: the TMA descriptors are built from the live layout anyway)."""
    return from_dlpack(t, assumed_align=16).mark_layout_dynamic()


def _dyn0(t: torch.Tensor, mode: int = 0):
    """Only ``mode``'s extent dynamic; the inner extents stay static so row slices vectorize."""
    return from_dlpack(t, assumed_align=16).mark_compact_shape_dynamic(mode=mode, stride_order=t.dim_order(),
                                                                       divisibility=1)


def _st(t: torch.Tensor):
    """Static layout (weights)."""
    return from_dlpack(t, assumed_align=16)


SMEM_BUDGET = 232448 - 2048          # sm_103 opt-in max minus barriers / TMEM holder / alignment slack


def _max_stages(tile_n, c_bytes, want, tile_k=TILE_K, two_cta=False, tile_m=TILE_M, extra=0, n_blocks=1,
                epi_stages=None):
    """Largest stage count <= want whose A/B stages plus the epilogue stages (+ extra bytes) fit in shared memory.
    The epilogue subtile is tile_m x 32 (compute_epilogue_tile_size: 4096 elements, or n = 32 for 32-bit C)."""
    stage = tile_m * tile_k * 2 + n_blocks * (tile_n // (2 if two_cta else 1)) * tile_k * 2
    epi = (1 if extra else (EPI_STAGES if epi_stages is None else epi_stages)) * tile_m * 32 * c_bytes
    return max(2, min(want, (SMEM_BUDGET - epi - extra) // stage))


IKET = os.environ.get("K3_IKET", "0") == "1"     # dev knob: in-kernel event tracing ranges in the GEMMs
CORE_KIND = os.environ.get("K3_CORE", "v2")      # v2 (default) | v4 | wy | fp32
CORE5 = os.environ.get("K3_CORE5", "1") == "1"   # v5: w_fb slice staged in smem before the PDL wait, state after f
STATE_TMA = os.environ.get("K3_STATE_TMA", "auto")   # TMA state loads pay only at <= 32 requests
GEMM_AUXDR = os.environ.get("K3_GEMM_AUXDR", "1") == "1"  # GemmFullN: aux block drained through the dead aux ring
GEMM_DEFER = os.environ.get("K3_GEMM_DEFER", "1") == "1"  # GemmFullN: one cluster barrier for all pipeline inits
WFB_TMA = os.environ.get("K3_WFB_TMA", "1") == "1"       # core: w_fb head slice via one TMA transfer
F_EPI = os.environ.get("K3_F_EPI", "")                   # "1" / "0": force the f_epi path on / off at every width;
F_UMMA = os.environ.get("K3_F_UMMA", "")
#                                                          "" (default): per width, FEPI_BS below
F_DEFER = os.environ.get("K3_F_DEFER", "")               # "1" / "0": force the deferred HMMAs on / off; "": per width
CORE6_STATE = os.environ.get("K3_CORE6_STATE", "prologue")   # v2s6: state load issued at "prologue" | "norms"
CORE_PFWO = int(os.environ.get("K3_CORE_PFWO", "3"))     # w_o L2 prefetch lines per core thread (0: off)
CORE_PFWO_BS = int(os.environ.get("K3_CORE_PFWO_BS", "32"))   # ... only up to this batch width (the "lines" mode)
PFB_MODE = os.environ.get("K3_PFB_MODE", "bulk")                # "bulk" (v2s6 widths) | "lines"
PFB_AT = os.environ.get("K3_PFB_AT", "gates")                    # "wait" | "norms" | "gates" | "zr"
AUX_DEBUG = os.environ.get("K3_AUX_DEBUG", "")   # dev: "nored" stores the fused-bfa partial instead of red.add
PRO = os.environ.get("K3_PRO", "1") == "1"
ZERO_LATE = os.environ.get("K3_ZERO_LATE", "0") == "1"
PRO_SLOT = os.environ.get("K3_PRO_SLOT", "bar")
PAD3 = int(os.environ.get("K3_PAD3", "2560"))
PRO_BS = int(os.environ.get("K3_PRO_BS", "32"))
PRE_A = os.environ.get("K3_PRE_A", "0") == "1"            # GemmFullN: weight lead stages before the PDL wait
PRO_TRIG = os.environ.get("K3_PRO_TRIG", "")


GEMM_EPI = os.environ.get("K3_EPI", "tma")           # dev knob: "tma" | "direct" epilogue for all GEMMs
EPI_STAGES = int(os.environ.get("K3_EPI_STAGES", "2"))   # TMA-store staging buffers (1 frees smem for a mainloop stage)


def _gemm(key, c_dtype, cluster_mn, tile_n=128, stages=6, pdl_wait="before_a", pdl_trigger="early", tile_k=TILE_K,
          prefetch=0, two_cta=False, tile_m=TILE_M, counter="none", aux=False, zero_buf=False, aux_swap=False,
          b2=False, b2_a=False, split_n=False, n_blocks=1, c_reduce=False, sched="grid", epi_stages=None,
          epi_alias=False):
    epi = GEMM_EPI if (tile_m == TILE_M and not two_cta and n_blocks == 1) else "tma"   # direct: one row per thread
    c_bytes = 4 if c_dtype is Float32 else 2
    if epi_alias:
        epi_stages = n_blocks * tile_n // (4096 // tile_m)        # every subtile staged at once (16 KB each for FP32)
    else:
        epi_stages = 1 if aux else (EPI_STAGES if epi_stages is None else epi_stages)
    key = key + (tile_k, prefetch, two_cta, IKET, tile_m, epi, counter, pdl_wait, pdl_trigger, aux, zero_buf,
                 aux_swap, b2, b2_a, split_n, n_blocks, c_reduce, sched, epi_stages, epi_alias)
    if key not in _COMPILED:
        extra = ((tile_m if aux_swap else AUX_N) * tile_k * 2) if aux else 0   # the fused-bfa operand stage
        stages = _max_stages(tile_n, c_bytes, stages, tile_k, two_cta, tile_m, extra, n_blocks,
                             0 if epi_alias else epi_stages)
        if epi_alias:
            stage_bytes = tile_m * tile_k * 2 + n_blocks * (tile_n // (2 if two_cta else 1)) * tile_k * 2
            assert stages * stage_bytes >= epi_stages * tile_m * 32 * c_bytes, "epilogue staging exceeds the stages"
        _COMPILED[key] = GemmSm100(c_dtype, cluster_mn=cluster_mn, tile_n=tile_n, stages=stages, pdl_wait=pdl_wait,
                                   pdl_trigger=pdl_trigger, tile_k=tile_k, prefetch=prefetch, two_cta=two_cta,
                                   iket=IKET, tile_m=tile_m, epi=epi, counter=counter, aux=aux, zero_buf=zero_buf,
                                   epi_stages=epi_stages, aux_swap=aux_swap, b2=b2, b2_a=b2_a,
                                   split_n=split_n, n_blocks=n_blocks, c_reduce=c_reduce, sched=sched,
                                   epi_alias=epi_alias)
    return _COMPILED[key]


def _env_pair(name, default):
    """Dev knob: ``K3_<name>=AxB`` overrides a (m, n) pair; absent in production (the judge sets nothing)."""
    v = os.environ.get("K3_" + name)
    if not v:
        return default
    a, b = v.lower().split("x")
    return int(a), int(b)


def _env_int(name, default):
    v = os.environ.get("K3_" + name)
    return int(v) if v else default


def _compiled(name, obj, *args):
    """Compile ``obj(*args)`` once per name and return the compiled callable."""
    ck = ("fn", name, CORE_TF32X3 if name[0] == "core" else None)
    if ck not in _COMPILED:
        _COMPILED[ck] = cute.compile(obj, *args)
    return _COMPILED[ck]


FULLN2_BS = frozenset(range(17, 49))
FEPI_BS = frozenset(range(17, 49))
F_UMMA_BS = frozenset(range(41, 49))
FDEFER_BS = frozenset()


def _fulln_tiles(N: int, aux_fused: bool = True):
    """GemmFullN n-blocking for N token rows: (nb, tn) with nb x tn >= N, tn <= 256 and tn % 32 == 0 (the 2-CTA B tile
    is tn / 2 rows per CTA and the DSL only tiles multiples of 16 rows), nb <= 3 (and nb | 24 pair-rows, (nb + 1) x tn
    <= 512 TMEM columns when the w_bfa units are fused); exact first, then the least padding (TMA zero-fills the
    padded hidden rows and clips the padded output rows).  None when nothing fits."""
    best = None
    for nb in (1, 2, 3):
        tn = -(-N // nb)
        tn = (tn + 31) // 32 * 32
        if tn < 32 or tn > 256:
            continue
        if aux_fused and (nb + 1) * tn > 512:
            continue
        pad = nb * tn - N
        if best is None or pad < best[0]:
            best = (pad, nb, tn)
    return None if best is None else (best[1], best[2])


def _plan(bs: int):
    """Static launch parameters for a batch of ``bs`` requests (N = 8 bs rows)."""
    N = bs * ROWS
    m_tiles = (N + TILE_M - 1) // TILE_M
    fulln2_aux = _env_int("FULLN2_AUX", 1)
    fnt = _fulln_tiles(N, bool(fulln2_aux))
    fulln2_default = 1 if (fnt is not None and bs in FULLN2_BS) else 0
    # SMs the o_proj's 2-CTA grid leaves free (128x128 pairs at <= 2 token tiles: 112 CTAs; 64x320 pairs at 3: 138)
    free_sms = (148 - 2 * (-(-N // (2 * (64 if bs >= 33 else 128))))
                * (-(-HID // ((160 if m_tiles >= 3 else 128) * (2 if bs >= 33 else 1)))))
    return {"N": N, "m_tiles": m_tiles,
            "qkvg_cluster": _env_pair("QKVG_CLUSTER", (1, 1)), "oproj_cluster": _env_pair("OPROJ_CLUSTER", (1, 1)),
            "qkvg_tile_n": _env_int("QKVG_TILE_N", 128),
            # o_proj: 7168 / 160 -> 45 n-tiles x 3 m-tiles = 135 CTAs (one wave at bs 36..48); 128 would give 168
            "oproj_tile_n": _env_int("OPROJ_TILE_N", 160 if m_tiles >= 3 else 128),
            "oproj_nb": _env_int("OPROJ_NB", 2 if bs >= 33 else 1),
            "oproj_alias": _env_int("OPROJ_ALIAS", 1 if bs >= 41 else 0),
            "qkvg_stages": _env_int("QKVG_STAGES", 8 if m_tiles <= 2 else 6),
            "oproj_stages": _env_int("OPROJ_STAGES", 8),
            "bfa_tile_n": _env_int("BFA_TILE_N", 160),
            "bfa_splits": _env_int("BFA_SPLITS", 4 if m_tiles <= 2 else 14),
            "bfa_mode": os.environ.get("K3_BFA_MODE", "beside" if STRICT or m_tiles <= 2 else "fused"),
            "bfa_stages": _env_int("BFA_STAGES", 4 if m_tiles <= 2 else 6),
            "order": os.environ.get("K3_ORDER", "qkvg_first"),
            "qkvg_tile_k": _env_int("QKVG_TILE_K", 64), "qkvg_prefetch": _env_int("QKVG_PREFETCH", 0),
            "oproj_tile_k": _env_int("OPROJ_TILE_K", 64), "oproj_prefetch": _env_int("OPROJ_PREFETCH", 0),
            # <= 256 rows: one row of 2-CTA pairs (48 pairs = 96 CTAs, 24 KB of smem fill per 128x128x64 MMA tile)
            "qkvg_two": _env_int("QKVG_TWO", 1 if m_tiles <= 2 else 0),
            # o_proj: <= 2 token tiles -> 2-CTA 128x128 pairs (56 pairs = 112 CTAs, 24 KB of ingress per k-tile)
            "oproj_two": _env_int("OPROJ_TWO", 1),
            "qkvg_tile_m": _env_int("QKVG_TILE_M", 128),
            "oproj_tile_m": _env_int("OPROJ_TILE_M", 64 if bs >= 33 else 128),
            "fgemm_tile_n": _env_int("FGEMM_TILE_N", 256),
            # swapped orientation: weights as the MMA A operand (M = output features, 2-CTA pairs of 256 rows),
            # the activations as B (N = token rows), C = out^T (M-major): the pair shares the activation tile, so
            # per-SM ingress is 24 KB per 128x128x64 instead of 32 KB, with one wave at every bs
            "qkvg_swap": _env_int("QKVG_SWAP", 0), "oproj_swap": _env_int("OPROJ_SWAP", 0),
            "qkvg_swap_tn": _env_int("QKVG_SWAP_TN", 128), "oproj_swap_tn": _env_int("OPROJ_SWAP_TN", 128),
            # <= 2 token tiles: one [qkvg | bfa] 2-CTA GEMM (pair = 256 tokens, B = w_qkvg or w_bfa per n-tile),
            # split-K into FP32 partials (264 CTAs = 2 waves on 148 SMs), the core sums the partials
            "splitk": _env_int("SPLITK", 1 if m_tiles <= 2 and not STRICT else 0),
            "splitk_s": _env_int("SPLITK_S", 2), "splitk_tn": _env_int("SPLITK_TN", 192),
            "splitk_stages": _env_int("SPLITK_STAGES", 8), "splitk_tk": _env_int("SPLITK_TK", 64),
            # <= 2 token tiles, swapped: pairs over the 6304 weight rows x ONE token tile of tn = N (16-aligned) x
            # S k-splits -> 25 x S x 2 CTAs (S = 2: 100), FP32 partials [S, N, 6304] (splits stacked along the tokens)
            "splitk_swap": _env_int("SPLITK_SWAP", 1 if 160 <= N <= 192 and N % 32 == 0 else 0),
            # Smaller/unaligned widths use the token-major path: some legal MMA N values (e.g. 48) do not have
            # a valid 2-CTA B shared layout in this DSL version. The scored 160/192-row swapped plans are unchanged.
            # 3 token tiles: one 2-CTA swapped GEMM over [w_qkvg ; w_bfa] pair-rows (25 pairs x 2 token tiles of 192
            # = 100 CTAs, one wave), BF16 [P | F] out; no fused aux, no bfa kernel
            "swapb2": _env_int("SWAPB2", 1 if m_tiles >= 3 and not STRICT else 0),
            # 3 token tiles, alternative: token-major 2-CTA GEMM with 64 x 256 per CTA (3 pair-rows x 24 = 144 CTAs,
            # 2.75 MB of ingress per SM) + the bfa as a swapped split-K GEMM on the 4 spare SMs (FP32 partials)
            "tm64": _env_int("TM64", 0), "tm64_bfa_s": _env_int("TM64_BFA_S", 4),
            "swapb2_tn": _env_int("SWAPB2_TN", 192), "swapb2_stages": _env_int("SWAPB2_STAGES", 8),
            "swapb2_tk": _env_int("SWAPB2_TK", 64),
            # full-N swapped split-K over all 148 SMs: 2-CTA pairs over the 25 weight pair-rows, every pair covers ALL
            # N tokens (one n-block of tn = N, or two of N / 2 when N > 256: two B boxes and two MMAs per k-tile),
            # the 24 w_qkvg pair-rows split 3 ways along K and the w_bfa pair-row 2 ways -> 74 pairs = 148 CTAs; the
            # splits reduce-add (TMA .add.f32) into one zeroed FP32 buffer P32R[N, 6304] that the core (v2s5, one
            # "partial") reads and the o_proj zeroes again for the next call.
            "fulln": _env_int("FULLN", 0),
            # fulln_cm = 2: clusters of 2 pairs (adjacent pair-rows, same k range) share the token tile by TMA multicast
            # (half the hidden traffic through L2); 13 x S clusters of 4 CTAs (S = 2: 104 CTAs, 56 k-tiles per pair)
            "fulln_cm": _env_int("FULLN_CM", 2),
            "fulln_s": _env_int("FULLN_S", 2), "fulln_saux": _env_int("FULLN_SAUX", 2),
            "fulln_stages": _env_int("FULLN_STAGES", 8), "fulln_tk": _env_int("FULLN_TK", 64),
            "fulln_epi": _env_int("FULLN_EPI", 2),
            # fulln_alias: epilogue staging in the stage memory (all smem = stages); fulln_pf: L2 prefetch distance
            # (k-tiles) of the weight tiles ahead of their TMA loads; fulln_wait: PDL wait placement
            "fulln_alias": _env_int("FULLN_ALIAS", 1), "fulln_pf": _env_int("FULLN_PF", 8),
            "fulln_wait": os.environ.get("K3_FULLN_WAIT", "tail"),
            # GemmFullN (K3_FULLN2=1, default): 148 CTAs = 2 x (24 x 3 + 2) pairs, decoupled A / B rings (the weight
            # ring takes whatever the B ring of fulln2_b stages leaves, up to fulln2_a), the core zeroes its P columns
            "fulln2": _env_int("FULLN2", 0 if STRICT else fulln2_default),
            "fulln2_nb": fnt[0] if fnt else 0, "fulln2_tn": fnt[1] if fnt else 0,
            "fulln2_s": _env_int("FULLN2_S", 3), "fulln2_saux": _env_int("FULLN2_SAUX", 2),
            "fulln2_a": _env_int("FULLN2_A", 12), "fulln2_b": _env_int("FULLN2_B", 4),
            "fulln2_pf": _env_int("FULLN2_PF", 0), "fulln2_warm": _env_int("FULLN2_WARM", 0),
            "fulln2_aux": fulln2_aux,
            # fulln2_red = 1: the K splits reduce-add into one zeroed FP32 buffer (the core zeroes its columns, the
            # o_proj the F / beta ones); 0: each split stores its partial slab (P32S[S, Npad, 6304]), the core sums
            "fulln2_red": _env_int("FULLN2_RED", 1),
            # fulln2_early: aux k-tiles first, aux block drained during the mainloop (own 16 KB staging slot);
            # fulln2_ef: L2::evict_first policy on the weight TMA loads
            "fulln2_early": _env_int("FULLN2_EARLY", 1), "fulln2_ef": _env_int("FULLN2_EF", 1),
            "fulln2_auxst": _env_int("FULLN2_AUXST", 2),
            "fulln2_trig": _env_int("FULLN2_TRIG", 1 if bs >= 33 else 0),
            "fulln2_pfe": _env_int("PFE", 5 if bs <= 32 else 0),
            # ... one bulk op per weight row (pfe_c = pfe k-tiles = pfe x 128 B contiguous)
            "fulln2_pfe_d": _env_int("PFE_D", free_sms),
            "fulln2_pfe_c": _env_int("PFE_C", 0),
            "fulln2_pfe_skip": _env_int("PFE_SKIP", free_sms // 2),
            # ... and (dev) the duty CTAs also warm all of hidden
            "fulln2_pfe_b": _env_int("PFE_B", 0),
            "fulln2_smem": _env_int("FULLN2_SMEM", SMEM_BUDGET)}


def _scratch(bs: int, device):
    key = (bs, device)
    if key not in _SCRATCH:
        plan = _plan(bs)
        N, m_tiles = plan["N"], plan["m_tiles"]
        _SCRATCH[key] = {
            "P": torch.empty(N, QKVG, dtype=torch.bfloat16, device=device),
            "Fp": torch.empty(plan["bfa_splits"], m_tiles * TILE_M, BFA_ROWS, dtype=torch.float32, device=device),
            "Fb": torch.empty(m_tiles * TILE_M, BFA_TILE, dtype=torch.bfloat16, device=device),
            "fbuf": torch.empty(m_tiles * TILE_M, HEADS * HEAD_DIM, dtype=torch.bfloat16, device=device),
            "Y": torch.empty(N, HEADS * HEAD_DIM, dtype=torch.bfloat16, device=device),
            "counter": torch.zeros(4, dtype=torch.int32, device=device),
            "Faux": torch.zeros(AUX_COPIES * m_tiles * TILE_M, AUX_N, dtype=torch.float32, device=device),
            "P32": (torch.empty(plan["splitk_s"], N if plan["splitk_swap"] else 256, QKVG + BFA_TILE,
                                dtype=torch.float32, device=device) if plan["splitk"] else None),
            "PF": (torch.empty(N, QKVG + BFA_TILE, dtype=torch.bfloat16, device=device) if plan["swapb2"] else None),
            "P32F": (torch.empty(plan["tm64_bfa_s"], N, 256, dtype=torch.float32, device=device) if plan["tm64"]
                     else None),
            # the full-N GEMM's reduce-add target: must be zero before every call (o_proj re-zeroes it, rearm too)
            "P32R": (torch.zeros(1, N, QKVG + BFA_TILE, dtype=torch.float32, device=device)
                     if (plan["fulln"] or plan["fulln2"]) else None),
            # ... or its per-split partial slabs (padded token rows: nb x tn >= N)
            "P32S": (torch.empty(plan["fulln2_s"], plan["fulln2_nb"] * plan["fulln2_tn"], QKVG + BFA_TILE,
                                 dtype=torch.float32, device=device)
                     if (plan["fulln2"] and not plan["fulln2_red"]) else None),
            "CS": torch.zeros(bs, 3, QKV, dtype=torch.bfloat16, device=device),
        }
    return _SCRATCH[key]


REARM_FULL = os.environ.get("K3_REARM_FULL", "0") == "1"   # dev: defensive zeroing of every scratch buffer in rearm


# ZERO_TAIL (K3_ZERO_TAIL): neither the core nor the o_proj zero the reduce-add target P32R; the layer's tail
# (k3_tail.UpFused's idle producer warps, HBM idle) zeroes the whole buffer for the next call instead, so its dirty
# zero lines drain to HBM under the next call's aggregation / GemmFullN (HBM headroom) rather than under this call's
# HBM-bound expert kernel (9.7 MB at bs 48, ~1.5 us). The caller must zero p32r(bs, device) (all N rows) every call.
ZERO_TAIL = os.environ.get("K3_ZERO_TAIL", "0") == "1"


def p32r(bs: int, device):
    """The fulln2 reduce-add target of width bs (FP32 [1, N, 6304]; None for plans without it)."""
    return _scratch(bs, device)["P32R"]


def rearm(device):
    if not REARM_FULL:
        return
    for (bs, dev), sc in _SCRATCH.items():
        if dev == device or str(dev) == str(device):
            sc["counter"].zero_()
            sc["Faux"].zero_()
            if sc["P32R"] is not None:
                sc["P32R"].zero_()


def _run_core_v2(core_kind, P, Fp, w_fb, conv_w, A_log, dt_bias, o_norm, conv_state, ssm_state, cache_indices,
                 conv_window, ring_rawv, ring_rawk, ring_g, ring_beta, Y, bs, stream):
    """The older cores (K3_CORE=v2 | wy | fp32): they sum the split-K F partials themselves."""
    if ("core_obj", core_kind) not in _COMPILED:
        _COMPILED[("core_obj", core_kind)] = (KdaCoreV2(iket=IKET) if core_kind == "v2"
                                              else {"wy": KdaCoreWY, "fp32": KdaCore}[core_kind]())
    wfb = _st(w_fb.view(torch.int32)) if core_kind == "v2" else _st(w_fb)    # bf16 pairs for the mma B fragments
    args = (_dyn0(P), _dyn0(Fp, 1), wfb, _st(conv_w), _st(A_log), _st(dt_bias), _st(o_norm), _dyn0(conv_state),
            _dyn0(ssm_state), _dyn0(cache_indices), _dyn0(conv_window), _dyn0(ring_rawv), _dyn0(ring_rawk),
            _dyn0(ring_g), _dyn0(ring_beta), _dyn0(Y), Int32(bs), stream)
    # the partial count and row width are static in the compiled kernel: key on them (4 x 144 split-K vs 1 x 160 fused)
    _compiled(("core", core_kind, Fp.shape[0], Fp.shape[2]), _COMPILED[("core_obj", core_kind)], *args)(*args)


def run(hidden, w_qkvg, w_bfa, w_fb, conv_w, A_log, dt_bias, o_norm, w_o, conv_state, ssm_state, cache_indices,
        conv_window, ring_rawv, ring_rawk, ring_g, ring_beta, out=None):
    N = hidden.shape[0]
    bs = N // ROWS
    device = hidden.device
    plan = _plan(bs)
    m_tiles = plan["m_tiles"]
    sc = _scratch(bs, device)
    P, Fp, Y, Fb, fbuf, counter, Faux = sc["P"], sc["Fp"], sc["Y"], sc["Fb"], sc["fbuf"], sc["counter"], sc["Faux"]
    P32 = sc["P32"]
    PF = sc["PF"]
    P32F = sc["P32F"]
    P32R = sc["P32R"]
    cnt = _dyn0(counter)
    faux = _dyn0(Faux)
    if out is None:
        out = torch.empty(N, HID, dtype=torch.bfloat16, device=device)
    stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    zbuf = faux                       # what the o_proj zeroes for the next call (zero_buf plans only)

    if plan["fulln2"]:
        # 1. [P | F]^T = [w_qkvg ; w_bfa] @ hidden^T over all 148 SMs (GemmFullN): 24 main pair-rows x S k-splits +
        #    the w_bfa pair-row x Sa splits, every pair over all N tokens (nb n-blocks of tn, padded rows zero-filled
        #    / clipped by TMA); FP32 reduce-add into P32R (zero on entry)
        S_, Sa, a_want, b_st = plan["fulln2_s"], plan["fulln2_saux"], plan["fulln2_a"], plan["fulln2_b"]
        nb, tn = plan["fulln2_nb"], plan["fulln2_tn"]
        auxf = bool(plan["fulln2_aux"])
        n_main = QKVG // 256
        b_stage_bytes = nb * (tn // 2) * TILE_K * 2
        a_stage_bytes = TILE_M * TILE_K * 2
        early, ef = bool(plan["fulln2_early"]) and auxf, bool(plan["fulln2_ef"])
        auxst = plan["fulln2_auxst"] if early else 1
        adr = early and GEMM_AUXDR
        budget = plan["fulln2_smem"]
        slot_bytes = TILE_M * 32 * 4 if (early and not adr) else 0
        fixed = b_st * b_stage_bytes + (auxst * a_stage_bytes if auxf else 0) + slot_bytes
        a_st = max(2, min(a_want, (budget - fixed) // a_stage_bytes))
        # the B stream must never run ahead of the A stream: with the aux ring full, the producer would block on
        # an aux acquire before issuing the A tile that the pending MMA needs (deadlock) -> b_st <= a_st
        while b_st > a_st and b_st > 2:
            b_st -= 1
            fixed = b_st * b_stage_bytes + (auxst * a_stage_bytes if auxf else 0) + slot_bytes
            a_st = max(2, min(a_want, (budget - fixed) // a_stage_bytes))
        assert a_st >= 2 and b_st >= 2 and a_st >= b_st
        pf, warm, red = plan["fulln2_pf"], plan["fulln2_warm"], bool(plan["fulln2_red"])
        trig = bool(plan["fulln2_trig"])
        # f_epi: the GEMM's epilogue warps compute f = bf16(F_a) @ w_fb^T into fbuf (BF16 [rows, 1536]) once every
        # CTA's early aux drain has landed (FP32 counter in P32R's last F / beta column, zeroed by the o_proj with the
        # rest of that block); the core (v2s6) then needs no w_fb slice and loads its state tile at kernel start
        fe_default = bs in FEPI_BS
        fe = (fe_default if F_EPI == "" else F_EPI == "1") and red and auxf and early
        fd = fe and (bs in FDEFER_BS if F_DEFER == "" else F_DEFER == "1")
        fu = fe and (bs in F_UMMA_BS if F_UMMA == "" else F_UMMA == "1")
        pfe, pfe_d, pfe_c = plan["fulln2_pfe"], plan["fulln2_pfe_d"], plan["fulln2_pfe_c"] or max(1, plan["fulln2_pfe"])
        pfe_k, pfe_b = plan["fulln2_pfe_skip"], bool(plan["fulln2_pfe_b"]) and pfe > 0
        pro = PRO and fe and bs <= PRO_BS
        assert bs <= 48 or not pro, "cs_stage: 144 GEMM CTAs stage at most 48 requests"
        if pro and PRO_TRIG == "0":
            trig = False
        qkey = ("qkvg_fulln2", N, S_, Sa, a_st, b_st, pf, warm, auxf, red, early, ef, auxst, trig, adr, GEMM_DEFER, fe, fd, fu,
                pfe, pfe_d, pfe_c, pfe_k, pfe_b, pro, PRE_A)
        if qkey not in _COMPILED:
            _COMPILED[qkey] = GemmFullN(tn, nb, a_st, b_st, TILE_K, IKET, pf, warm, auxf, QKVG // 256, red, early, ef,
                                        auxst, trig, adr, GEMM_DEFER, fe, fd, fu, pfe, pfe_d, pfe_c, pfe_k, pfe_b, pro,
                                        pre_a=PRE_A)
        P32S = sc["P32S"]
        if red:
            C32t = P32R.view(N, QKVG + BFA_TILE).t()
            mP = P32R.view(N, QKVG + BFA_TILE)
        else:
            C32t = P32S.view(S_ * nb * tn, QKVG + BFA_TILE).t()
            mP = P32S[0]
        f_target = (n_main * S_ * 2) if auxf else (n_main * S_ + Sa) * 2        # every CTA of the grid publishes
        CS = sc["CS"]
        args = (_dyn(w_qkvg), _dyn(w_bfa), _dyn(hidden), _dyn(C32t), Int32(HID // TILE_K), Int32(n_main), Int32(S_),
                Int32(Sa), stream, _dyn0(fbuf), _st(w_fb.view(torch.int32)), _dyn0(mP), Int32(N), Int32(f_target), cnt,
                _dyn0(cache_indices), _dyn0(conv_state), _dyn0(CS))
        _compiled(qkey, _COMPILED[qkey], *args)(*args)
        # 2. the core on the FP32 partial(s); with the reduce-add buffer it zeroes the q / k / v / g columns it read
        pfw = CORE_PFWO if bs <= CORE_PFWO_BS else 0
        Pin = P32R if red else P32S
        if fe:
            pfw6 = CORE_PFWO if PFB_MODE == "bulk" else pfw          # bulk: every f_epi width
            pad3 = PAD3 if 33 <= bs <= 37 else 0
            zp = red and not ZERO_TAIL        # (ZERO_TAIL: the layer's tail zeroes the whole P32R instead)
            ck = ("core_obj", "v2s6", STATE_TMA, pfw6, CORE6_STATE, PFB_MODE, PFB_AT, pro, ZERO_LATE, PRO_SLOT, pad3,
                  zp)
            if ck not in _COMPILED:
                _COMPILED[ck] = KdaCoreV2S6(iket=IKET, state_tma=STATE_TMA != "0", zero_p=zp, pf_wo=pfw6,
                                            state_at=CORE6_STATE, pf_mode=PFB_MODE, pf_at=PFB_AT, pro=pro,
                                            zero_late=ZERO_LATE, slot_mode=PRO_SLOT, smem_pad=pad3)
            cargs = (_dyn0(Pin, 1), _dyn0(Fp, 1), _st(w_fb.view(torch.int32)), _st(conv_w), _st(A_log), _st(dt_bias),
                     _st(o_norm), _dyn0(conv_state), _dyn0(ssm_state), _dyn0(cache_indices), _dyn0(conv_window),
                     _dyn0(ring_rawv), _dyn0(ring_rawk), _dyn0(ring_g), _dyn0(ring_beta), _dyn0(Y), Int32(bs), stream,
                     _st(w_o.view(-1)), _dyn0(fbuf), _dyn0(CS))
            _compiled(("core", "v2s6", Pin.shape[0], STATE_TMA, pfw6, CORE6_STATE, PFB_MODE, PFB_AT, pro, ZERO_LATE,
                       PRO_SLOT, pad3, zp), _COMPILED[ck], *cargs)(*cargs)
        else:
            zp = red and not ZERO_TAIL
            ck = ("core_obj", "v2s_zp" if zp else "v2s", STATE_TMA, pfw, WFB_TMA)
            if ck not in _COMPILED:
                _COMPILED[ck] = KdaCoreV2S5(iket=IKET, state_tma=STATE_TMA != "0", zero_p=zp, pf_wo=pfw,
                                            wfb_tma=WFB_TMA)
            cargs = (_dyn0(Pin, 1), _dyn0(Fp, 1), _st(w_fb.view(torch.int32)), _st(conv_w), _st(A_log), _st(dt_bias),
                     _st(o_norm), _dyn0(conv_state), _dyn0(ssm_state), _dyn0(cache_indices), _dyn0(conv_window),
                     _dyn0(ring_rawv), _dyn0(ring_rawk), _dyn0(ring_g), _dyn0(ring_beta), _dyn0(Y), Int32(bs), stream,
                     _st(w_o.view(-1)))
            _compiled(("core", "v2s_zp" if zp else "v2s", Pin.shape[0], STATE_TMA, pfw, WFB_TMA), _COMPILED[ck],
                      *cargs)(*cargs)
        fused = False
        core_v3 = False
        if red:
            zbuf = _dyn(P32R[0, :, QKVG:QKVG + BFA_TILE])      # the o_proj zeroes the F / beta columns
        else:
            plan = dict(plan, fulln2=0, fulln=0)               # nothing to zero: a plain o_proj
    elif plan["fulln"]:
        # 1. [P | F]^T = [w_qkvg ; w_bfa] @ hidden^T over all 148 SMs: 25 weight pair-rows x all N tokens, the K range
        #    of the w_qkvg rows split S ways and w_bfa's Sa ways (74 pairs); the splits reduce-add into P32R (zero)
        S_, Sa, sst, stk, sepi, cm = (plan["fulln_s"], plan["fulln_saux"], plan["fulln_stages"], plan["fulln_tk"],
                                      plan["fulln_epi"], plan["fulln_cm"])
        alias, pf, wait = bool(plan["fulln_alias"]), plan["fulln_pf"], plan["fulln_wait"]
        nb = 2 if N > 256 else 1
        n_main = QKVG // 256
        qkey = ("qkvg_fulln", N, sst, S_, Sa, stk, sepi, cm, alias, pf, wait)
        qkvg = _gemm(qkey, Float32, (cm, 1), N // nb, sst, wait, "after_wait", stk, pf, True, TILE_M, "none",
                     False, False, False, True, True, False, nb, True, "rows", sepi, alias)
        C32t = P32R.view(N, QKVG + BFA_TILE).t()
        args = (_dyn(w_qkvg), _dyn(hidden), _dyn(C32t), Int32(HID // stk), Int32(n_main + 1), Int32(nb), Int32(S_),
                cnt, Int32(0), _dyn(w_bfa), faux, faux, stream, Int32(Sa))
        _compiled(qkey, qkvg, *args)(*args)
        # 2. the core on the one FP32 "partial" (q / k / v / g / F / beta logits all from P32R)
        if ("core_obj", "v2s", STATE_TMA) not in _COMPILED:
            _COMPILED[("core_obj", "v2s", STATE_TMA)] = (KdaCoreV2S5(iket=IKET, state_tma=STATE_TMA != "0") if CORE5
                                              else KdaCoreV2S(iket=IKET))
        cargs = (_dyn0(P32R, 1), _dyn0(Fp, 1), _st(w_fb.view(torch.int32)), _st(conv_w), _st(A_log), _st(dt_bias),
                 _st(o_norm), _dyn0(conv_state), _dyn0(ssm_state), _dyn0(cache_indices), _dyn0(conv_window),
                 _dyn0(ring_rawv), _dyn0(ring_rawk), _dyn0(ring_g), _dyn0(ring_beta), _dyn0(Y), Int32(bs), stream,
                 _st(w_o.view(-1)))
        _compiled(("core", "v2s", 1, STATE_TMA), _COMPILED[("core_obj", "v2s", STATE_TMA)], *cargs)(*cargs)
        fused = False
        core_v3 = False
        zbuf = _dyn0(P32R.view(-1))
    elif plan["tm64"]:
        # 1. P = hidden @ w_qkvg^T: token-major 2-CTA pairs of 128 tokens (64 per CTA) x 256 features -> 144 CTAs
        qkey = ("qkvg_tm64",)
        qkvg = _gemm(qkey, cutlass.BFloat16, (1, 1), 256, 8, "before_a", "after_wait", TILE_K, 0, True, 64)
        args = (_dyn(hidden), _dyn(w_qkvg), _dyn(P), Int32(HID // TILE_K), Int32((N + 127) // 128),
                Int32(QKVG // 256), Int32(1), cnt, Int32(0), _dyn(w_bfa), faux, faux, stream)
        _compiled(qkey, qkvg, *args)(*args)
        # 2. F^T partials = w_bfa (one pair of 256 rows, 144 valid) @ hidden^T over K / S on the spare SMs: no wait
        #    of its own (inputs only), waits for the qkvg GEMM at its tail so the core's PDL wait covers both
        S_ = plan["tm64_bfa_s"]
        b_nt = (N + 255) // 256                       # tcgen05 N <= 256: token tiles of N / b_nt (16-aligned)
        b_tn = ((N + b_nt - 1) // b_nt + 15) // 16 * 16
        bkey = ("bfa_tm64", b_tn, S_)
        bfa = _gemm(bkey, Float32, (1, 1), b_tn, 5, "tail", "early", TILE_K, 0, True, TILE_M, "none", False, False,
                    False, False, False, True)
        bargs = (_dyn(w_bfa), _dyn(hidden), _dyn(P32F.view(S_ * N, 256).t()), Int32(HID // TILE_K // S_), Int32(1),
                 Int32(b_nt), Int32(S_), cnt, Int32(0), _dyn(w_bfa), faux, faux, stream)
        _compiled(bkey, bfa, *bargs)(*bargs)
        # 3. core v2 on BF16 P and the FP32 F partials
        if ("core_obj", "v2") not in _COMPILED:
            _COMPILED[("core_obj", "v2")] = KdaCoreV2(iket=IKET)
        cargs = (_dyn0(P), _dyn0(P32F, 1), _st(w_fb.view(torch.int32)), _st(conv_w), _st(A_log), _st(dt_bias),
                 _st(o_norm), _dyn0(conv_state), _dyn0(ssm_state), _dyn0(cache_indices), _dyn0(conv_window),
                 _dyn0(ring_rawv), _dyn0(ring_rawk), _dyn0(ring_g), _dyn0(ring_beta), _dyn0(Y), Int32(bs), stream)
        _compiled(("core", "v2", S_, 256), _COMPILED[("core_obj", "v2")], *cargs)(*cargs)
        fused = False
        core_v3 = False
    elif plan["swapb2"]:
        # 1. [P | F]^T = [w_qkvg ; w_bfa] @ hidden^T: 2-CTA pairs over the 6304 weight rows (25 pairs, the last one
        #    w_bfa's 144 rows zero-filled by TMA), token tiles of 192, BF16 out written M-major = PF row-major
        stn, sst, stk = plan["swapb2_tn"], plan["swapb2_stages"], plan["swapb2_tk"]
        n_main = QKVG // 256
        qkey = ("qkvg_swapb2", stn, sst, stk)
        qkvg = _gemm(qkey, cutlass.BFloat16, (1, 1), stn, sst, "before_a", "after_wait", stk, 0, True, TILE_M,
                     "none", False, False, False, True, True)
        args = (_dyn(w_qkvg), _dyn(hidden), _dyn(PF.t()), Int32(HID // stk), Int32(n_main + 1),
                Int32((N + stn - 1) // stn), Int32(1), cnt, Int32(0), _dyn(w_bfa), faux, faux, stream)
        _compiled(qkey, qkvg, *args)(*args)
        # 2. core v2 on BF16 P (first 6144 columns) and BF16 F (columns 6144 .. 6304, as one "partial")
        if ("core_obj", "v2f", STATE_TMA) not in _COMPILED:
            _COMPILED[("core_obj", "v2f", STATE_TMA)] = (KdaCoreV5(iket=IKET, f_bf16=True, state_tma=STATE_TMA == "1") if CORE5
                                              else KdaCoreV2(iket=IKET, f_bf16=True))
        cargs = (_dyn0(PF), _dyn0(PF.unsqueeze(0), 1), _st(w_fb.view(torch.int32)), _st(conv_w), _st(A_log), _st(dt_bias),
                 _st(o_norm), _dyn0(conv_state), _dyn0(ssm_state), _dyn0(cache_indices), _dyn0(conv_window),
                 _dyn0(ring_rawv), _dyn0(ring_rawk), _dyn0(ring_g), _dyn0(ring_beta), _dyn0(Y), Int32(bs), stream)
        _compiled(("core", "v2f", STATE_TMA), _COMPILED[("core_obj", "v2f", STATE_TMA)], *cargs)(*cargs)
        fused = False
        core_v3 = False
    elif plan["splitk"]:
        S_, stn, sst = plan["splitk_s"], plan["splitk_tn"], plan["splitk_stages"]
        if plan["splitk_swap"]:
            # 1. [P | F]^T partials = [w_qkvg ; w_bfa] @ hidden^T over K / S: 25 weight pairs x 1 token tile (tn = N)
            #    x S splits; partial z lands in P32[z] (the splits stacked along the token dimension of C^T)
            n_main = QKVG // 256
            stk = plan["splitk_tk"]
            qkey = ("qkvg_splitk_swap", N, sst, S_, stk)
            qkvg = _gemm(qkey, Float32, (1, 1), N, sst, "before_a", "after_wait", stk, 0, True, TILE_M, "none",
                         False, False, False, True, True, True)
            C32t = P32.view(S_ * N, QKVG + BFA_TILE).t()
            args = (_dyn(w_qkvg), _dyn(hidden), _dyn(C32t), Int32(HID // stk // S_), Int32(n_main + 1), Int32(1),
                    Int32(S_), cnt, Int32(0), _dyn(w_bfa), faux, faux, stream)
            _compiled(qkey, qkvg, *args)(*args)
        else:
            # 1. [P | F] = hidden @ [w_qkvg | w_bfa]^T as S FP32 split-K partials, one 2-CTA GEMM (pair = 256 tokens):
            #    n-tiles 0 .. n_main - 1 read w_qkvg, n-tile n_main reads w_bfa (160 rows, zero-filled to the tile).
            n_main = (QKVG + stn - 1) // stn
            stk = plan["splitk_tk"]
            qkey = ("qkvg_splitk", stn, sst, S_, stk)
            qkvg = _gemm(qkey, Float32, (1, 1), stn, sst, "before_a", "after_wait", stk, 0, True, TILE_M, "none",
                         False, False, False, True)
            C32 = P32.view(S_ * 256, QKVG + BFA_TILE)
            args = (_dyn(hidden), _dyn(w_qkvg), _dyn(C32), Int32(HID // stk // S_), Int32(1), Int32(n_main + 1),
                    Int32(S_), cnt, Int32(0), _dyn(w_bfa), faux, faux, stream)
            _compiled(qkey, qkvg, *args)(*args)
        # 2. the core on the partials (q / k / v / g / F / beta logits all from P32)
        if ("core_obj", "v2s", STATE_TMA) not in _COMPILED:
            _COMPILED[("core_obj", "v2s", STATE_TMA)] = (KdaCoreV2S5(iket=IKET, state_tma=STATE_TMA != "0") if CORE5
                                              else KdaCoreV2S(iket=IKET))
        cargs = (_dyn0(P32, 1), _dyn0(Fp, 1), _st(w_fb.view(torch.int32)), _st(conv_w), _st(A_log), _st(dt_bias),
                 _st(o_norm), _dyn0(conv_state), _dyn0(ssm_state), _dyn0(cache_indices), _dyn0(conv_window),
                 _dyn0(ring_rawv), _dyn0(ring_rawk), _dyn0(ring_g), _dyn0(ring_beta), _dyn0(Y), Int32(bs), stream,
                 _st(w_o.view(-1)))
        _compiled(("core", "v2s", S_, STATE_TMA), _COMPILED[("core_obj", "v2s", STATE_TMA)], *cargs)(*cargs)
        fused = False
        core_v3 = False
    else:
        qc, qtn, qst = plan["qkvg_cluster"], plan["qkvg_tile_n"], plan["qkvg_stages"]
        qtk, qpf, qtwo, qtm = plan["qkvg_tile_k"], plan["qkvg_prefetch"], bool(plan["qkvg_two"]), plan["qkvg_tile_m"]
        q_pair = qtm * (2 if qtwo else 1)
        q_mt = (N + q_pair - 1) // q_pair
        q_nt = (QKVG + qtn - 1) // qtn
        bsp, btn = plan["bfa_splits"], plan["bfa_tile_n"]
        fused = plan["bfa_mode"] == "fused"
        # 1. qkvg GEMM: waits for the previous kernel before touching hidden, lets the next kernel launch only then.
        #    3 token tiles: the bfa GEMM rides inside it (FP32 reduce-add into Faux); <= 2 (2-CTA pairs, 52 SMs free):
        #    a separate split-K bfa GEMM runs beside it and waits for it at its tail.
        if STRICT and bs <= 8:
            from ..op_kda import projection

            projection.run(hidden, w_qkvg, P)
        elif plan["qkvg_swap"]:
            stn = plan["qkvg_swap_tn"]
            qkey = ("qkvg_swap", stn, qst, fused)
            qkvg = _gemm(qkey, cutlass.BFloat16, (1, 1), stn, qst, "before_a", "after_wait", TILE_K, 0, True, TILE_M,
                         "none", fused, False, True)
            args = (_dyn(w_qkvg), _dyn(hidden), _dyn(P.t()), Int32(HID // TILE_K), Int32(QKVG // 256),
                    Int32((N + stn - 1) // stn), Int32(1), cnt, Int32(0), _dyn(w_bfa), _dyn(Faux.t()), faux, stream)
            _compiled(qkey, qkvg, *args)(*args)
        else:
            qkey = ("qkvg", qc, qtn, qst, qtk, qpf, qtwo, qtm, fused)
            qkvg = _gemm(qkey, cutlass.BFloat16, qc, qtn, qst, "before_a", "after_wait", qtk, qpf, qtwo, qtm, "none",
                         fused)
            args = (_dyn(hidden), _dyn(w_qkvg), _dyn(P), Int32(HID // qtk), Int32(q_mt), Int32(q_nt), Int32(1), cnt,
                    Int32(0), _dyn(w_bfa), faux, faux, stream)
            _compiled(qkey, qkvg, *args)(*args)
        if fused:
            Fp = Faux.view(AUX_COPIES, m_tiles * TILE_M, AUX_N)
        else:
            Fp2d = Fp.view(bsp * m_tiles * TILE_M, BFA_ROWS)
            bargs = (_dyn(hidden), _dyn(w_bfa), _dyn(Fp2d), Int32(HID // TILE_K // bsp), Int32(m_tiles),
                     Int32((BFA_ROWS + btn - 1) // btn), Int32(bsp), cnt, Int32(0), _dyn(w_bfa), faux, faux, stream)
            b_wait = "tail" if plan["bfa_mode"] == "beside" else "before_a"      # fused -> "after" when swapped
            bkey = ("bfa", btn, bsp, b_wait, plan["bfa_stages"])
            bfa = _gemm(bkey, Float32, (1, 1), btn, plan["bfa_stages"], b_wait, "early")
            _compiled(bkey, bfa, *bargs)(*bargs)

        # 2. conv + f + recurrence + rings + gated RMSNorm (waits for the bfa / qkvg GEMM)
        core_v3 = False
        if CORE_KIND == "v4":
            if ("core_obj", "v4") not in _COMPILED:
                _COMPILED[("core_obj", "v4")] = KdaCoreV4(iket=IKET)
            args = (_dyn0(P), _dyn0(Fp, 1), _st(w_fb.view(torch.int32)), _st(conv_w), _st(A_log), _st(dt_bias),
                    _st(o_norm), _dyn0(conv_state), _dyn0(ssm_state), _dyn0(cache_indices), _dyn0(conv_window),
                    _dyn0(ring_rawv), _dyn0(ring_rawk), _dyn0(ring_g), _dyn0(ring_beta), _dyn0(Y), Int32(bs), stream)
            _compiled(("core", "v4", Fp.shape[0], Fp.shape[2]), _COMPILED[("core_obj", "v4")], *args)(*args)
        else:
            _run_core_v2(CORE_KIND, P, Fp, w_fb, conv_w, A_log, dt_bias, o_norm, conv_state, ssm_state, cache_indices,
                         conv_window, ring_rawv, ring_rawk, ring_g, ring_beta, Y, bs, stream)


    # 4. o_proj GEMM

    # 4. o_proj GEMM
    oc, otn, ost = plan["oproj_cluster"], plan["oproj_tile_n"], plan["oproj_stages"]
    otk, opf, otwo, otm = plan["oproj_tile_k"], plan["oproj_prefetch"], bool(plan["oproj_two"]), plan["oproj_tile_m"]
    if plan["oproj_swap"]:
        stn = plan["oproj_swap_tn"]
        okey = ("oproj_swap", stn, ost, fused)
        oproj = _gemm(okey, cutlass.BFloat16, (1, 1), stn, ost, "before_b", "after_wait" if fused else "early",
                      TILE_K, 0, True, TILE_M, "none", False, fused)
        args = (_dyn(w_o), _dyn(Y), _dyn(out.t()), Int32(HEADS * HEAD_DIM // TILE_K), Int32(HID // 256),
                Int32((N + stn - 1) // stn), Int32(1), cnt, Int32(0), _dyn(w_bfa), faux, faux, stream)
        _compiled(okey, oproj, *args)(*args)
    else:
        zero = (fused or bool(plan["fulln"]) or bool(plan["fulln2"])) and not ZERO_TAIL
        onb, oalias = plan["oproj_nb"], bool(plan["oproj_alias"])
        okey = ("oproj", oc, otn, ost, otk, opf, otwo, otm, zero, onb, oalias,
                "p32r_fb" if plan["fulln2"] else ("p32r" if plan["fulln"] else "faux"))
        oproj = _gemm(okey, cutlass.BFloat16, oc, otn, ost, "before_a", "after_wait" if fused else "early", otk,
                      opf, otwo, otm, "none", False, zero, n_blocks=onb, epi_alias=oalias)
        o_pair = otm * (2 if otwo else 1)
        o_mt = (N + o_pair - 1) // o_pair
        args = (_dyn(Y), _dyn(w_o), _dyn(out), Int32(HEADS * HEAD_DIM // otk), Int32(o_mt),
                Int32((HID + otn * onb - 1) // (otn * onb)), Int32(1), cnt, Int32(0), _dyn(w_bfa), faux, zbuf, stream)
        _compiled(okey, oproj, *args)(*args)
    return out

