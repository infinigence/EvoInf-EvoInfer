"""Skinny BF16 GEMMs of the K3 latent MoE block (the merged front GEMM, the shared expert's down GEMM, the up
projection), CuTe-DSL, tcgen05 on Blackwell.

    C[n, m] = sum_k B[n, k] * A[m, k]        A = weights [M, K] BF16 (K-major), B = activations [N, K] BF16 (K-major)

Swap-AB: the MMA's M is 128 weight rows, its N a tile of up to 256 activation rows (tokens), K 64 per stage (one
128-byte swizzle atom of BF16). One CTA computes one (weight-row tile, token tile, K-split) output tile:

    warp 5     TMA producer: A and B k-blocks into a STAGES-deep smem ring (full / empty mbarriers)
    warp 4     MMA issuer: 4 x tcgen05.mma kind::f16 per stage into one TMEM accumulator, commits to acc_full
    warps 0-3  epilogue: tcgen05.ld 32x32b (lane = weight row, column = token), convert, store C^T rows

Epilogues (compile-time):
    EPI_F32   out_f32[s, n, m] = acc                          (split-K partials: s = K-split index)
    EPI_BF16  out_bf16[n, m] = bf16(acc)
    EPI_ADD3  out_bf16[n, m] = bf16(bf16(bf16(acc) + d1[n, m]) + d2[n, m])   (the block output's add3)
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import Float32, Int32, Int64

from .k3m_ptx import (ptx_bulk_red_add_f32_s2g, ptx_bulk_commit, ptx_bulk_wait_all, ptx_fence_proxy_async_shared,
                     ptx_atom_add_acq_rel, ptx_fence_proxy_async_global, ptx_ld_acquire_u32, ptx_nanosleep,
                     ptx_fence_acq_rel_gpu, ptx_red_release_add,
                     ptx_globaltimer, ptx_smid, ptx_st_global_u64, ptx_bf16x2_add, ptx_griddep_launch, ptx_griddep_wait, ptx_ld_global_nc_v4_b32,
                     ptx_prefetch_global_l2,
                     ptx_ld_shared_f32, ptx_pack_bf16x2, ptx_st_global_f32, ptx_st_global_v4_u32, ptx_st_shared_f32,
                     ptx_st_global_b32)

EPI_F32, EPI_BF16, EPI_ADD3 = 0, 1, 2
# EPI_F32_RED (Gemm2Sm): the FP32 tile is staged in the dead operand ring and reduce-added (cp.reduce.async.bulk
# .add.f32, one per token row) into ONE zeroed out_f32[n, m]: the K-splits accumulate in L2 (the consumer re-zeroes)
EPI_F32_RED = 3
import os as _os
G2_EARLY_TRIGGER = bool(int(_os.environ.get("K3_G2_EARLY", 1)))   # Gemm2Sm: launch_dependents at start (A/B)
G2_PDL = bool(int(_os.environ.get("K3_G2_PDL", 1)))
G2_PREFETCH_ADD = bool(int(_os.environ.get("K3_G2_PF_ADD", 0)))  # Gemm2Sm ADD3: L2-prefetch the add operands
# Gemm2Sm EPI_F32 (the front GEMM): the TMA warp issues the weight (A) loads of the first ring fill before
# griddepcontrol.wait -- only the token operand is the previous kernel's output -- so the weight stream starts in the
# previous kernel's tail (its collective barriers)
G2_PRE_A = bool(int(_os.environ.get("K3_G2_PRE_A", 0)))
IKET = bool(int(_os.environ.get("K3_IKET", 0)))  # in-kernel event tracing (dev profiling only)
ADD_LOOKAHEAD = int(_os.environ.get("K3_ADD_LA", 3))  # Gemm2Sm ADD3: addend chunks kept in flight (0 = on demand)
G2_SMEM_KB = {EPI: int(_os.environ.get(f"K3_G2_SMEM_{nm}", _os.environ.get("K3_G2_SMEM", 190)))
              for EPI, nm in ((0, "F32"), (1, "BF16"), (2, "ADD3"))}
G2_PROBE = bool(int(_os.environ.get("K3_PROBE", 0)))
AW_PROBE = False
AW_PROBE_BUF = 0
if IKET:
    import cutlass.cute.experimental.iket as iket


# K3_IKET=1: coarse ranges only; 2: also the per-stage waits
IKET_FINE = int(_os.environ.get("K3_IKET", 0)) >= 2
_ik_stack = []


def _ik_push(name, payload=None):
    on = IKET and (IKET_FINE or name not in ("g_tma_ew", "g_mma_fw"))
    _ik_stack.append(on)
    if on:
        iket.range_push(name, payload)


def _ik_pop():
    if _ik_stack.pop():
        iket.range_pop()
KBLK = 64                      # K elements per stage (128 B of BF16)


class SkinnyGemm:
    def __init__(self, M: int, K: int, n_tile: int, k_split: int, epi: int, stages: int | None = None,
                 pdl: bool = True):
        assert M % 128 == 0 and K % (KBLK * k_split) == 0 and n_tile % 16 == 0 and 16 <= n_tile <= 256
        self.M, self.K, self.n_tile, self.k_split, self.epi = M, K, n_tile, k_split, epi
        self.kc = K // k_split
        self.nkb = self.kc // KBLK
        self.mma_tiler = (128, n_tile, KBLK)
        self.ab_dtype = cutlass.BFloat16
        self.acc_dtype = cutlass.Float32
        stage_bytes = (128 + n_tile) * KBLK * 2
        self.stages = stages or min(12, (196 * 1024) // stage_bytes)
        self.tmem_cols = 32
        while self.tmem_cols < n_tile:
            self.tmem_cols *= 2
        self.pdl = pdl

    @cute.jit
    def __call__(self, a_ptr: cute.Pointer, b_ptr: cute.Pointer, c_ptr: cute.Pointer, d1_ptr: cute.Pointer,
                 d2_ptr: cute.Pointer, n_rows: Int32, stream: cuda.CUstream):
        a = cute.make_tensor(a_ptr, cute.make_layout((self.M, self.kc, self.k_split), stride=(self.K, 1, self.kc)))
        b = cute.make_tensor(b_ptr, cute.make_layout((n_rows, self.kc, self.k_split), stride=(self.K, 1, self.kc)))
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.ab_dtype, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K, self.acc_dtype,
            tcgen05.CtaGroup.ONE, (128, self.n_tile))
        a_smem_layout_staged = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.ab_dtype, self.stages)
        b_smem_layout_staged = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.ab_dtype, self.stages)
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
        cluster_layout_vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(), a, a_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape)
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(), b, b_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape)
        self.tx_bytes = cute.size_in_bytes(self.ab_dtype, a_smem_layout) + cute.size_in_bytes(self.ab_dtype,
                                                                                               b_smem_layout)

        @cute.struct
        class SharedStorage:
            full_mbar: cute.struct.MemRange[cutlass.Int64, self.stages]
            empty_mbar: cute.struct.MemRange[cutlass.Int64, self.stages]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_holding_buf: cutlass.Int32
            sA: cute.struct.Align[cute.struct.MemRange[self.ab_dtype, cute.cosize(a_smem_layout_staged.outer)], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[self.ab_dtype, cute.cosize(b_smem_layout_staged.outer)], 1024]
            sEpi: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 4 * 32 * 33], 16]

        self.shared_storage = SharedStorage
        n_tiles = (n_rows + self.n_tile - 1) // self.n_tile
        self.kernel(tiled_mma, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, a_smem_layout_staged,
                    b_smem_layout_staged, c_ptr, d1_ptr, d2_ptr, n_rows).launch(
            grid=[self.M // 128, n_tiles, self.k_split], block=[192, 1, 1], stream=stream, use_pdl=self.pdl)

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_atom_a: cute.CopyAtom, mA: cute.Tensor, tma_atom_b: cute.CopyAtom,
               mB: cute.Tensor, a_smem_layout_staged: cute.ComposedLayout, b_smem_layout_staged: cute.ComposedLayout,
               c_ptr: cute.Pointer, d1_ptr: cute.Pointer, d2_ptr: cute.Pointer, n_rows: Int32):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        bm, bn, bs = cute.arch.block_idx()

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        full_mbar = storage.full_mbar.data_ptr()
        empty_mbar = storage.empty_mbar.data_ptr()
        acc_mbar = storage.acc_mbar.data_ptr()
        tmem_holding_buf = storage.tmem_holding_buf.ptr
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)

        if warp_idx == 5:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(full_mbar + s, 1)
                    cute.arch.mbarrier_init(empty_mbar + s, 1)
                cute.arch.mbarrier_init(acc_mbar, 1)
            cute.arch.mbarrier_init_fence()
        if warp_idx == 0:
            cute.arch.alloc_tmem(self.tmem_cols, tmem_holding_buf)
        cute.arch.sync_threads()

        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, alignment=16,
                                                   ptr_to_buffer_holding_addr=tmem_holding_buf)
        # wait for the producer kernel's outputs (B and the epilogue inputs) only now: the prologue above overlaps it
        if cutlass.const_expr(self.pdl):
            ptx_griddep_wait()

        # ------------------------------------------------------------ TMA warp
        if warp_idx == 5:
            gA = cute.local_tile(mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
            gB = cute.local_tile(mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
            thr_mma = tiled_mma.get_slice(0)
            tCgA = thr_mma.partition_A(gA)
            tCgB = thr_mma.partition_B(gB)
            one = cute.make_layout(1)
            tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, one, cute.group_modes(sA, 0, 3),
                                               cute.group_modes(tCgA, 0, 3))
            tBsB, tBgB = cpasync.tma_partition(tma_atom_b, 0, one, cute.group_modes(sB, 0, 3),
                                               cute.group_modes(tCgB, 0, 3))
            stage = Int32(0)
            phase = Int32(1)
            for kb in cutlass.range(self.nkb, unroll=1):
                cute.arch.mbarrier_wait(empty_mbar + stage, phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + stage, self.tx_bytes)
                cute.copy(tma_atom_a, tAgA[(None, bm, kb, bs)], tAsA[(None, stage)], tma_bar_ptr=full_mbar + stage)
                cute.copy(tma_atom_b, tBgB[(None, bn, kb, bs)], tBsB[(None, stage)], tma_bar_ptr=full_mbar + stage)
                stage = stage + 1
                if stage == self.stages:
                    stage = Int32(0)
                    phase = phase ^ 1

        # ------------------------------------------------------------ MMA warp
        if warp_idx == 4:
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            acc_shape = tiled_mma.partition_shape_C((128, self.n_tile))
            tCtAcc = cute.make_tensor(acc_tmem_ptr, tiled_mma.make_fragment_C(acc_shape).layout)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            stage = Int32(0)
            phase = Int32(0)
            for kb in cutlass.range(self.nkb, unroll=1):
                cute.arch.mbarrier_wait(full_mbar + stage, phase)
                for k in cutlass.range_constexpr(KBLK // 16):
                    cute.gemm(tiled_mma, tCtAcc, tCrA[(None, None, k, stage)], tCrB[(None, None, k, stage)], tCtAcc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(empty_mbar + stage)
                stage = stage + 1
                if stage == self.stages:
                    stage = Int32(0)
                    phase = phase ^ 1
            with cute.arch.elect_one():
                tcgen05.commit(acc_mbar)

        # ------------------------------------------------------------ epilogue warps
        if warp_idx < 4:
            atom_t2r = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), self.acc_dtype)
            m = Int64(bm * 128 + warp_idx * 32 + lane)
            n0 = bn * self.n_tile
            c_base = Int64(c_ptr.toint())
            d1_base = Int64(d1_ptr.toint())
            d2_base = Int64(d2_ptr.toint())
            stg = Int32(storage.sEpi.data_ptr().toint()) + warp_idx * (32 * 33 * 4)
            cute.arch.mbarrier_wait(acc_mbar, 0)
            for cc in cutlass.range_constexpr(self.n_tile // 32):
                col = cc * 32
                if n0 + col < n_rows:
                    t_ptr = acc_tmem_ptr + cute.assume(((warp_idx * 32) << 16) + col, divby=16)
                    tmem_t = cute.make_tensor(t_ptr, cute.make_layout((((32, 32), 1),), stride=(((1 << 16, 1), 0),)))
                    r_acc = cute.make_rmem_tensor(cute.make_layout((((32,), 1),), stride=(((1,), 0),)).shape,
                                                  self.acc_dtype)
                    cute.copy(atom_t2r, tmem_t, r_acc)
                    cute.arch.fence_view_async_tmem_load()
                    if cutlass.const_expr(self.epi == EPI_F32):
                        for i in cutlass.range_constexpr(32):
                            n = n0 + col + i
                            if n < n_rows:
                                off = (Int64(bs) * Int64(n_rows) + Int64(n)) * self.M + m
                                ptx_st_global_f32(c_base + off * 4, r_acc[i])
                    else:
                        # transpose the warp's 32 x 32 block through padded smem (conflict-free both ways): lane l
                        # then owns token n0 + col + l and the warp's 32 weight rows of it (64 contiguous bytes)
                        for i in cutlass.range_constexpr(32):
                            ptx_st_shared_f32(stg + (i * 33 + lane) * 4, r_acc[i])
                        cute.arch.sync_warp()
                        n = n0 + col + lane
                        if n < n_rows:
                            off = (Int64(n) * self.M + Int64(bm * 128 + warp_idx * 32)) * 2
                            words = []
                            for q in cutlass.range_constexpr(16):
                                words.append(ptx_pack_bf16x2(ptx_ld_shared_f32(stg + (lane * 33 + 2 * q) * 4),
                                                             ptx_ld_shared_f32(stg + (lane * 33 + 2 * q + 1) * 4)))
                            if cutlass.const_expr(self.epi == EPI_ADD3):
                                d1w = []
                                d2w = []
                                for v in cutlass.range_constexpr(4):
                                    d1w.extend(ptx_ld_global_nc_v4_b32(d1_base + off + 16 * v))
                                    d2w.extend(ptx_ld_global_nc_v4_b32(d2_base + off + 16 * v))
                                for q in cutlass.range_constexpr(16):
                                    words[q] = ptx_bf16x2_add(ptx_bf16x2_add(words[q], d1w[q]), d2w[q])
                            for v in cutlass.range_constexpr(4):
                                ptx_st_global_v4_u32(c_base + off + 16 * v, words[4 * v], words[4 * v + 1],
                                                     words[4 * v + 2], words[4 * v + 3])
                        cute.arch.sync_warp()
            if cutlass.const_expr(self.pdl):
                ptx_griddep_launch()

        cute.arch.sync_threads()
        if warp_idx == 0:
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(acc_tmem_ptr, self.tmem_cols)


class Gemm2Sm:
    """C[n, m] = sum_k B[n, k] A[m, k] with 2-CTA tcgen05 MMA (cta_group::2): a CTA pair computes a 256-row weight
    tile x n_tile tokens; each CTA streams its 128 weight rows and half of the token tile (the MMA reads the other
    half from the peer's smem), which halves the per-SM ingress of the token operand. One tile per pair; grid
    (2 x ceil(M / 256), ceil(N / n_tile), k_split), cluster (2, 1, 1). Weight rows >= M are zero-filled by TMA and
    never stored. Epilogues as SkinnyGemm (EPI_F32 split-K partials / EPI_BF16 / EPI_ADD3)."""

    def __init__(self, M: int, K: int, n_mma: int, k_split: int, epi: int, n_sub: int = 1,
                 stages: int | None = None, pdl: bool = G2_PDL, kpart: int = 0, zero: tuple = (),
                 act_wait: bool = False, arrive: int = 0):
        """n_mma: tokens per MMA (multiple of 32, <= 256); n_sub: MMAs per k-step on consecutive token sub-tiles
        (the pair's token tile is n_sub x n_mma, TMEM n_sub x n_mma columns); k_split: K-splits (uneven allowed)."""
        assert K % KBLK == 0 and n_mma % 32 == 0 and 32 <= n_mma <= 256 and n_sub * n_mma <= 512
        self.M, self.K, self.n_mma, self.n_sub, self.k_split, self.epi = M, K, n_mma, n_sub, k_split, epi
        # arrive (EPI_F32, the front GEMM): every CTA release-adds 1 to the int32 word d1[arrive] once its output
        # tile (and CTA 0's zeroing) is stored, so a kernel that is not this grid's stream successor (the fused route
        # kernel behind the shared down GEMM, op_moe FUSED_EP) can acquire-poll for the grid's output instead of
        # griddepcontrol.wait; the poller resets the word
        self.arrive = arrive
        assert not arrive or epi == EPI_F32
        # K partition of the splits: 0 = floor (split s: [s * nkb // S, (s + 1) * nkb // S)), 1 = ceil chunks
        # (k = ceil(nkb / S) k-blocks per split, the last one shorter)
        self.kpart = kpart
        # (n1, n2): CTA 0 zeroes int32 words d1[0:n1] and d2[0:n2] after griddepcontrol.wait (EPI_F32 only: the front
        # GEMM resets the expert kernels' per-call counters, k3m_moe.ATOMIC_FIN; the next kernel's griddepcontrol.wait
        # orders this before any of their uses)
        self.zero = zero
        assert not zero or epi in (EPI_F32, EPI_F32_RED)
        # act_wait (EPI_BF16, the shared down GEMM after the route kernel): no griddepcontrol.wait before the
        # mainloop. B (act) is produced by the previous kernel row by row: the TMA warp issues the first ring fill of
        # weights, then waits until d1[2 bn] (int32, release arrivals of the route kernel, one per token row of
        # this token tile) reaches the tile's row count; the last of the tile's CTAs to pass resets d1[2 bn] and
        # its pass counter d1[2 bn + 1]. griddepcontrol.wait at the very end: this grid's completion still implies
        # the previous kernel's, so the next kernel's wait covers both.
        self.act_wait = act_wait
        assert not act_wait or (epi == EPI_BF16 and k_split == 1 and pdl)
        self.n_tile = n_mma * n_sub
        self.m_pairs = (M + 255) // 256
        self.nkb_total = K // KBLK
        self.mma_tiler = (256, n_mma, KBLK)
        self.ab_dtype = cutlass.BFloat16
        self.acc_dtype = cutlass.Float32
        stage_bytes = (128 + self.n_tile // 2) * KBLK * 2
        self.stages = stages or min(12, (G2_SMEM_KB[EPI_F32 if epi == EPI_F32_RED else epi] * 1024) // stage_bytes)
        # EPI_F32_RED stages the 128 x n_tile FP32 tile (token-major) in the A ring (stages x 16 KB)
        assert epi != EPI_F32_RED or self.n_tile * 512 <= self.stages * 128 * KBLK * 2, "red epilogue: A ring too small"
        self.tmem_cols = 32
        while self.tmem_cols < self.n_tile:
            self.tmem_cols *= 2
        self.pdl = pdl

    @cute.jit
    def __call__(self, a_ptr: cute.Pointer, b_ptr: cute.Pointer, c_ptr: cute.Pointer, d1_ptr: cute.Pointer,
                 d2_ptr: cute.Pointer, n_rows: Int32, stream: cuda.CUstream):
        a = cute.make_tensor(a_ptr, cute.make_layout((self.M, self.K, 1), stride=(self.K, 1, 0)))
        b = cute.make_tensor(b_ptr, cute.make_layout((n_rows, self.K, 1), stride=(self.K, 1, 0)))
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.ab_dtype, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K, self.acc_dtype,
            tcgen05.CtaGroup.TWO, (256, self.n_mma))
        cluster_layout_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        a_smem_layout_staged = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.ab_dtype, self.stages)
        # B sub-tile j of stage s lives in "stage" s * n_sub + j
        b_smem_layout_staged = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.ab_dtype,
                                                              self.stages * self.n_sub)
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, 1, 1), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((2, 1, 1), tiled_mma.thr_id)
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a, a_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape)
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b, b_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape)
        # the leader's full barrier counts both CTAs' bytes
        self.tx_bytes = (cute.size_in_bytes(self.ab_dtype, a_smem_layout)
                         + self.n_sub * cute.size_in_bytes(self.ab_dtype, b_smem_layout)) * 2

        @cute.struct
        class SharedStorage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            sA: cute.struct.Align[cute.struct.MemRange[self.ab_dtype, cute.cosize(a_smem_layout_staged.outer)], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[self.ab_dtype, cute.cosize(b_smem_layout_staged.outer)], 1024]
            sEpi: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 4 * 32 * 33], 16]

        self.shared_storage = SharedStorage
        n_tiles = (n_rows + self.n_tile - 1) // self.n_tile
        self.kernel(tiled_mma, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, cluster_layout_vmnk,
                    a_smem_layout_staged, b_smem_layout_staged, c_ptr, d1_ptr, d2_ptr, n_rows).launch(
            grid=[2 * self.m_pairs, n_tiles, self.k_split], block=[192, 1, 1], cluster=(2, 1, 1), stream=stream,
            use_pdl=self.pdl)

    @cute.jit
    def load_add(self, cc, n0, lane, n_rows, m_row0, d1_base, d2_base):
        """The two addends (64 bytes each) of chunk cc for this lane's token (clamped to the last valid row)."""
        nl = n0 + cc * 32 + lane
        if nl >= n_rows:
            nl = n_rows - 1
        offl = (Int64(nl) * self.M + Int64(m_row0)) * 2
        d1w = []
        d2w = []
        for v in cutlass.range_constexpr(4):
            d1w.extend(ptx_ld_global_nc_v4_b32(d1_base + offl + 16 * v))
            d2w.extend(ptx_ld_global_nc_v4_b32(d2_base + offl + 16 * v))
        return d1w, d2w

    def tcol(self, col):
        """TMEM column of token column col of the pair's tile (sub-tile accumulators are n_mma columns apart)."""
        return (col // self.n_mma) * self.n_mma + col % self.n_mma

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_atom_a: cute.CopyAtom, mA: cute.Tensor, tma_atom_b: cute.CopyAtom,
               mB: cute.Tensor, cluster_layout_vmnk: cute.Layout, a_smem_layout_staged: cute.ComposedLayout,
               b_smem_layout_staged: cute.ComposedLayout, c_ptr: cute.Pointer, d1_ptr: cute.Pointer,
               d2_ptr: cute.Pointer, n_rows: Int32):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        tidx, _, _ = cute.arch.thread_idx()
        bx, bn, bs = cute.arch.block_idx()
        if cutlass.const_expr(G2_PROBE and self.epi == EPI_F32):
            gx, gy, _ = cute.arch.grid_dim()
            probe = Int64(d1_ptr.toint()) + (Int64(2048) + Int64((bs * gy + bn) * gx + bx) * 4) * 8
            if tidx == 0:
                ptx_st_global_u64(probe + 8, ptx_globaltimer())
                ptx_st_global_u64(probe, Int64(ptx_smid()))
        aw_probe = Int64(AW_PROBE_BUF)
        if cutlass.const_expr(AW_PROBE and self.act_wait):
            gx_, gy_, _ = cute.arch.grid_dim()
            aw_probe = Int64(AW_PROBE_BUF) + Int64(bn * gx_ + bx) * 32
            if tidx == 0:
                ptx_st_global_u64(aw_probe, Int64(ptx_smid()))
                ptx_st_global_u64(aw_probe + 8, ptx_globaltimer())
        cta_v = bx % 2
        pair = bx // 2
        is_leader = cta_v == 0
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        if warp_idx == 5:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar.data_ptr(), num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.tx_bytes, cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True).make_participants()
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4 * 2),
            cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=2, num_threads=32 * 5),
            allocator_warp_id=0, is_two_cta=True, two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr)
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        gA = cute.local_tile(mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gB = cute.local_tile(mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        thr_mma = tiled_mma.get_slice(cta_v)
        tCgA = thr_mma.partition_A(gA)
        tCgB = thr_mma.partition_B(gB)
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(tma_atom_a, coord_vmnk[2], a_cta_layout, cute.group_modes(sA, 0, 3),
                                           cute.group_modes(tCgA, 0, 3))
        tBsB, tBgB = cpasync.tma_partition(tma_atom_b, coord_vmnk[1], b_cta_layout, cute.group_modes(sB, 0, 3),
                                           cute.group_modes(tCgB, 0, 3))
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.n_sub))
        kb0 = (bs * self.nkb_total) // self.k_split
        nkb = ((bs + 1) * self.nkb_total) // self.k_split - kb0
        if cutlass.const_expr(self.kpart == 1):
            kper = -(-self.nkb_total // self.k_split)
            kb0 = bs * kper
            nkb = kper
            if kb0 + nkb > self.nkb_total:
                nkb = self.nkb_total - kb0

        _ik_push("g_life")
        _ik_push("g_init")
        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)
        # PDL: let the next kernel launch now (it waits for this grid's completion before reading our outputs);
        # everything above overlapped the previous kernel, whose outputs (B, epilogue inputs) are read below
        pre_a = (G2_PRE_A and self.epi == EPI_F32 and self.pdl) or self.act_wait
        n_pre_a = min(self.stages, self.nkb_total // self.k_split) if pre_a else 0
        if cutlass.const_expr(self.pdl):
            if cutlass.const_expr(G2_EARLY_TRIGGER):
                ptx_griddep_launch()
            if cutlass.const_expr(self.act_wait):
                pass                             # (the TMA warp waits for act; the grid waits at its end)
            elif cutlass.const_expr(n_pre_a > 0):
                if warp_idx != 5:
                    ptx_griddep_wait()           # (the TMA warp waits after issuing its first weight loads)
            else:
                ptx_griddep_wait()
        if cutlass.const_expr(len(self.zero) == 2):
            if bx == 0:
                if bn == 0:
                    if bs == 0:
                        if warp_idx < 4:
                            for i in cutlass.range_constexpr((self.zero[0] + 127) // 128):
                                if tidx + 128 * i < self.zero[0]:
                                    ptx_st_global_b32(Int64(d1_ptr.toint()) + (tidx + 128 * i) * 4, Int32(0))
                            for i in cutlass.range_constexpr((self.zero[1] + 127) // 128):
                                if tidx + 128 * i < self.zero[1]:
                                    ptx_st_global_b32(Int64(d2_ptr.toint()) + (tidx + 128 * i) * 4, Int32(0))
        _ik_pop()  # g_init

        # ------------------------------------------------------------ TMA warp (both CTAs: own A rows, half of B)
        if warp_idx == 5:
            _ik_push("g_tma")
            ab_producer.reset()
            first = []
            for s in cutlass.range_constexpr(n_pre_a):
                hd = ab_producer.acquire_and_advance()
                cute.copy(tma_atom_a, tAgA[(None, pair, kb0 + hd.count, 0)], tAsA[(None, hd.index)],
                          tma_bar_ptr=hd.barrier)
                first.append(hd)
            if cutlass.const_expr(self.act_wait):
                # this token tile's act rows: every lane polls (acquire), then the async-proxy loads may read them
                ctr = Int64(d1_ptr.toint()) + Int64(bn) * 8
                need = n_rows - bn * self.n_tile
                if need > self.n_tile:
                    need = Int32(self.n_tile)
                v = ptx_ld_acquire_u32(ctr)
                while v < need:
                    ptx_nanosleep(Int32(32))
                    v = ptx_ld_acquire_u32(ctr)
                ptx_fence_proxy_async_global()
                if cutlass.const_expr(AW_PROBE):
                    if lane == 0:
                        ptx_st_global_u64(aw_probe + 16, ptx_globaltimer())
                aw_gx, aw_gy, aw_gz = cute.arch.grid_dim()
                n_cta = Int32(aw_gx)
                if lane == 0:
                    old_n = ptx_atom_add_acq_rel(ctr + 4, Int32(1))
                    if old_n == n_cta - 1:
                        # every CTA of the tile has passed: reset both words for the next call
                        ptx_st_global_b32(ctr, Int32(0))
                        ptx_st_global_b32(ctr + 4, Int32(0))
                for hd in first:
                    for j in cutlass.range_constexpr(self.n_sub):
                        cute.copy(tma_atom_b, tBgB[(None, bn * self.n_sub + j, kb0 + hd.count, 0)],
                                  tBsB[(None, hd.index * self.n_sub + j)], tma_bar_ptr=hd.barrier)
            elif cutlass.const_expr(n_pre_a > 0):
                ptx_griddep_wait()
                for hd in first:
                    for j in cutlass.range_constexpr(self.n_sub):
                        cute.copy(tma_atom_b, tBgB[(None, bn * self.n_sub + j, kb0 + hd.count, 0)],
                                  tBsB[(None, hd.index * self.n_sub + j)], tma_bar_ptr=hd.barrier)
            peek = ab_producer.try_acquire()
            for kb in cutlass.range(n_pre_a, nkb, unroll=1):
                _ik_push("g_tma_ew")
                handle = ab_producer.acquire_and_advance(peek)
                _ik_pop()
                cute.copy(tma_atom_a, tAgA[(None, pair, kb0 + handle.count, 0)], tAsA[(None, handle.index)],
                          tma_bar_ptr=handle.barrier)
                for j in cutlass.range_constexpr(self.n_sub):
                    cute.copy(tma_atom_b, tBgB[(None, bn * self.n_sub + j, kb0 + handle.count, 0)],
                              tBsB[(None, handle.index * self.n_sub + j)], tma_bar_ptr=handle.barrier)
                peek = cutlass.Boolean(1)
                if handle.count + 1 < nkb:
                    peek = ab_producer.try_acquire()
            _ik_pop()  # g_tma
            ab_producer.tail()

        # ------------------------------------------------------------ MMA warp (leader CTA issues for the pair)
        if warp_idx == 4:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            ab_consumer.reset()
            peek = cutlass.Boolean(1)
            if is_leader:
                peek = ab_consumer.try_wait()
                acc_pipeline.producer_acquire(acc_state)
            for kb in cutlass.range(nkb, unroll=1):
                if is_leader:
                    _ik_push("g_mma_fw")
                    handle = ab_consumer.wait_and_advance(peek)
                    _ik_pop()
                    for j in cutlass.range_constexpr(self.n_sub):
                        acc_j = tCtAcc[(None, None, None, j)]
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, kb != 0)
                        for k in cutlass.range_constexpr(KBLK // 16):
                            cute.gemm(tiled_mma, acc_j, tCrA[(None, None, k, handle.index)],
                                      tCrB[(None, None, k, handle.index * self.n_sub + j)], acc_j)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    handle.release()
                    peek = cutlass.Boolean(1)
                    if handle.count + 1 < nkb:
                        peek = ab_consumer.try_wait()
            if is_leader:
                acc_pipeline.producer_commit(acc_state)
            acc_state.advance()
            acc_pipeline.producer_tail(acc_state)

        # ------------------------------------------------------------ epilogue warps (each CTA: its 128 rows)
        if warp_idx < 4:
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            acc_cstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            atom_t2r = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), self.acc_dtype)
            m_row0 = pair * 256 + cta_v * 128 + warp_idx * 32
            m = Int64(m_row0 + lane)
            n0 = bn * self.n_tile
            c_base = Int64(c_ptr.toint())
            d1_base = Int64(d1_ptr.toint())
            d2_base = Int64(d2_ptr.toint())
            stg = Int32(storage.sEpi.data_ptr().toint()) + warp_idx * (32 * 33 * 4)
            if cutlass.const_expr(self.epi == EPI_ADD3 and G2_PREFETCH_ADD):
                # the add3 operands do not depend on the GEMM: pull this warp's 64-byte row segments into L2 while
                # the mainloop runs (per-thread prefetches, not the TMA engine)
                if m_row0 < self.M:
                    for cc in cutlass.range_constexpr(self.n_tile // 32):
                        n = n0 + cc * 32 + lane
                        if n < n_rows:
                            off = (Int64(n) * self.M + Int64(m_row0)) * 2
                            ptx_prefetch_global_l2(d1_base + off)
                            ptx_prefetch_global_l2(d2_base + off)
            nch = self.n_tile // 32
            red_stage = Int32(storage.sA.data_ptr().toint())          # (EPI_F32_RED: the dead A ring)
            # ADD3: the two addends of chunk cc (token n0 + 32 cc + lane, this warp's 32 rows m_row0 ..) do not depend
            # on the GEMM: keep ADD_LOOKAHEAD chunks of them in flight, the first ones issued before the mainloop ends
            # (token index clamped to the last valid row: unconditional loads, predicated stores)
            pre = {}

            if cutlass.const_expr(self.epi == EPI_ADD3 and ADD_LOOKAHEAD > 0):
                for cc in cutlass.range_constexpr(min(ADD_LOOKAHEAD, nch)):
                    pre[cc] = self.load_add(cc, n0, lane, n_rows, m_row0, d1_base, d2_base)
            _ik_push("g_epi_w")
            acc_pipeline.consumer_wait(acc_cstate)
            _ik_pop()
            _ik_push("g_epi")
            for cc in cutlass.range_constexpr(nch):
                col = cc * 32
                if cutlass.const_expr(self.epi == EPI_ADD3 and ADD_LOOKAHEAD > 0):
                    if cutlass.const_expr(cc + ADD_LOOKAHEAD < nch):
                        pre[cc + ADD_LOOKAHEAD] = self.load_add(cc + ADD_LOOKAHEAD, n0, lane, n_rows, m_row0, d1_base,
                                                                d2_base)
                if n0 + col < n_rows:
                    t_ptr = tmem_ptr + cute.assume(((warp_idx * 32) << 16) + self.tcol(col), divby=16)
                    tmem_t = cute.make_tensor(t_ptr, cute.make_layout((((32, 32), 1),), stride=(((1 << 16, 1), 0),)))
                    r_acc = cute.make_rmem_tensor(cute.make_layout((((32,), 1),), stride=(((1,), 0),)).shape,
                                                  self.acc_dtype)
                    cute.copy(atom_t2r, tmem_t, r_acc)
                    cute.arch.fence_view_async_tmem_load()
                    if cutlass.const_expr(self.epi == EPI_F32):
                        if m_row0 + lane < self.M:
                            for i in cutlass.range_constexpr(32):
                                n = n0 + col + i
                                if n < n_rows:
                                    off = (Int64(bs) * Int64(n_rows) + Int64(n)) * self.M + m
                                    ptx_st_global_f32(c_base + off * 4, r_acc[i])
                    elif cutlass.const_expr(self.epi == EPI_F32_RED):
                        # token-major staging: row (col + i) of the tile, this warp's 32 weight rows (conflict-free)
                        for i in cutlass.range_constexpr(32):
                            ptx_st_shared_f32(red_stage + ((col + i) * 128 + warp_idx * 32 + lane) * 4, r_acc[i])
                    else:
                        for i in cutlass.range_constexpr(32):
                            ptx_st_shared_f32(stg + (i * 33 + lane) * 4, r_acc[i])
                        cute.arch.sync_warp()
                        n = n0 + col + lane
                        if n < n_rows:
                            if m_row0 < self.M:
                                off = (Int64(n) * self.M + Int64(m_row0)) * 2
                                words = []
                                for q in cutlass.range_constexpr(16):
                                    words.append(ptx_pack_bf16x2(ptx_ld_shared_f32(stg + (lane * 33 + 2 * q) * 4),
                                                                 ptx_ld_shared_f32(stg + (lane * 33 + 2 * q + 1) * 4)))
                                if cutlass.const_expr(self.epi == EPI_ADD3):
                                    if cutlass.const_expr(ADD_LOOKAHEAD > 0):
                                        d1w, d2w = pre[cc]
                                    else:
                                        d1w, d2w = self.load_add(cc, n0, lane, n_rows, m_row0, d1_base, d2_base)
                                    for q in cutlass.range_constexpr(16):
                                        words[q] = ptx_bf16x2_add(ptx_bf16x2_add(words[q], d1w[q]), d2w[q])
                                for v in cutlass.range_constexpr(4):
                                    ptx_st_global_v4_u32(c_base + off + 16 * v, words[4 * v], words[4 * v + 1],
                                                         words[4 * v + 2], words[4 * v + 3])
                        cute.arch.sync_warp()
            if cutlass.const_expr(self.epi == EPI_F32_RED):
                # the staged tile -> one bulk reduce-add per token row into out[n, m_cta0 .. m_cta0 + 128) (clipped to
                # the valid weight rows of the last pair; the CTA with none skips)
                ptx_fence_proxy_async_shared()
                pipeline.NamedBarrier(barrier_id=4, num_threads=128).arrive_and_wait()
                m_cta0 = pair * 256 + cta_v * 128
                if m_cta0 < self.M:
                    nb = Int32(512)
                    if m_cta0 + 128 > self.M:
                        nb = (self.M - m_cta0) * 4
                    for n in cutlass.range(tidx, self.n_tile, 128, unroll=1):
                        if n0 + n < n_rows:
                            ptx_bulk_red_add_f32_s2g(c_base + (Int64(n0 + n) * self.M + m_cta0) * 4,
                                                     red_stage + n * 512, nb)
                    ptx_bulk_commit()
                    ptx_bulk_wait_all()
            with cute.arch.elect_one():
                acc_pipeline.consumer_release(acc_cstate)
            if cutlass.const_expr(self.pdl and not G2_EARLY_TRIGGER):
                ptx_griddep_launch()
            tmem.relinquish_alloc_permit()
            pipeline.NamedBarrier(barrier_id=3, num_threads=128).arrive_and_wait()
            _ik_pop()  # g_epi
            tmem.free(tmem_ptr)
            if cutlass.const_expr(self.arrive > 0):
                # this CTA's output tile is stored (the four epilogue warps passed the barrier above): one gpu-scope
                # release arrival for the pollers of this grid's output
                if tidx == 0:
                    ptx_fence_acq_rel_gpu()
                    ptx_red_release_add(Int64(d1_ptr.toint()) + Int64(self.arrive) * 4, Int32(1))
            if cutlass.const_expr(G2_PROBE and self.epi == EPI_F32):
                if tidx == 0:
                    ptx_st_global_u64(probe + 16, ptx_globaltimer())
        if cutlass.const_expr(self.act_wait):
            if tidx == 0:
                ptx_griddep_wait()               # (this grid completes only after the previous one)
                if cutlass.const_expr(AW_PROBE):
                    ptx_st_global_u64(aw_probe + 24, ptx_globaltimer())
        _ik_pop()  # g_life

