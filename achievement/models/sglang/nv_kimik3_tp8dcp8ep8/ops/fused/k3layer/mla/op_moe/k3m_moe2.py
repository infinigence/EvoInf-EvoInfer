"""Routed MXFP4 experts of the K3 latent MoE block (EP8 rank-local), v4: 2-CTA (cta_group::2) tiles, CuTe DSL.

Same contract and data flow as k3m_moe.K3MoeV2 (bucketed operands from the route kernel, GEMM1 -> SiTU -> MXFP8
act2 -> GEMM2 -> BF16 y rows -> grid barrier -> routing-weighted finalize), but every tile is computed by a CTA pair
(cluster of 2) with block-scaled tcgen05 MMAs of M = 256 weight rows and N = 32 / 64 / 96 / 192 tokens:

  - each CTA streams its own 128 weight rows (A, MXFP4 TMA-unpacked) and half of the tile's token rows (B): A 16 KB +
    B 12 KB + 512 B SFA + 2 x 512 B SFB per stage, 7 stages; one MMA instruction covers 256 x 192 instead of 128 x 64:
    a third of the B traffic and of the weight re-reads (192-token chunks: an expert with all 384 rows streams its
    weights twice, not six times) and far fewer MMA instructions per unit of work;
  - every operand is a TMA load (2-SM variant: the peer's loads complete on the leader's barrier): weights, token
    rows (bucket rows / act2), SFA (weight scales, TRT-LLM's layout = the canonical 512-byte blocks) and SFB (bucket /
    act2 scales: two canonical 128-row blocks per 192-row chunk and K-block, one 256-row TMA box), SFB multicast to
    the pair;
  - the leader CTA (rank 0) schedules (atomic tile counter, published to both CTAs' tile rings through DSMEM),
    issues the MMAs (tcgen05.cp / mma cta_group::2) and commits to both CTAs' barriers; both CTAs run the epilogue
    on their own 128 accumulator rows (= the 128-row tile 2 rt + rank of v2's numbering).

The kernel assumes it owns every SM (persistent grid of 148 CTAs = 74 pairs, flag spins, grid barrier): nothing else
may run concurrently with it.
"""
from __future__ import annotations

import os as _os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import Boolean, Float32, Int32, Int64

from .k3m_ptx import (ptx_mxf8_mma, ptx_mbar_arrive_remote, ptx_mbar_wait_cta, ptx_st_async_b32, ptx_mbar_arrive_expect_tx,
                     ptx_atom_add_acq_rel_u64, ptx_ld_acquire_u64, ptx_atom_add_acq_rel, ptx_atom_add_u32, ptx_bf16_bits_to_f32, ptx_bf16x2_hi, ptx_bf16x2_lo,
                     ptx_bits_from_f32, ptx_bulk_g2s, ptx_e4m3_from_f32, ptx_f32_from_bits, ptx_fence_acq_rel_cluster,
                     ptx_fence_acq_rel_gpu, ptx_fence_proxy_async_global, ptx_fence_proxy_async_shared,
                     ptx_griddep_launch, ptx_griddep_wait, ptx_ld_acquire_u32, ptx_ld_shared_f32,
                     ptx_ld_shared_v4_b32, ptx_mapa, ptx_mbar_arrive_cluster, ptx_mbar_wait_cluster, ptx_nanosleep,
                     ptx_pack_bf16x2, ptx_red_release_add, ptx_st_cluster_u32, ptx_st_global_u8, ptx_st_global_v4_u32,
                     ptx_st_release_u32, ptx_st_shared_f32, ptx_st_shared_u8, ptx_tanh, ptx_tcgen05_fence_after,
                     ptx_tcgen05_fence_before, ptx_tanh_p, ptx_bits_p, ptx_f32_p, ptx_e4m3_p, ptx_pack_bf16x2_p,
                     ptx_red_add_v4_bf16x2, ptx_bf16_round_p, ptx_ld_global_nc_b32, ptx_pack_bf16x2_p as _pk,
                     ptx_st_shared_b16, ptx_ld_shared_b32, ptx_bf16_bits)

HIDDEN = 3584                 # latent width (GEMM1 K, GEMM2 M)
INTER = 3072                  # expert intermediate (GEMM2 K)
NUM_LOCAL = 112
TOPK = 16
G1_OUT = 2 * INTER            # 6144 stored gate/up rows
KB = 128                      # K elements per stage
NKB1 = HIDDEN // KB           # 28
NKB2 = INTER // KB            # 24
RT1 = G1_OUT // 128           # 48 128-row GEMM1 tiles per expert (epilogue / counter granularity)
RT2 = HIDDEN // 128           # 28
RT1P = RT1 // 2               # 24 pair tiles (256 rows)
RT2P = RT2 // 2               # 14
CAP = 384                     # bucket slots per expert (the most rows a call has)
CH = 192                      # token chunk (pair MMA N max)
NCH = CAP // CH               # 2
SFB_BLK = (CH + 127) // 128   # canonical 128-row scale blocks per chunk and K-block (2): the scales of chunk c live in
                              # a virtual row space of SFB_BLK * 128 rows per chunk, so a chunk never straddles a block
N_LIST = (32, 64, 96, 128, 160, 192)
N_ALIGNED = tuple(CH % n == 0 for n in N_LIST)
STAGES = 7
TRING = 4                     # tile ring depth
NUM_THREADS = 192             # warps 0-3 epilogue, 4 MMA (leader), 5 scheduler (leader) + TMA producer
BAR_EPI = 1
CTL_TILE, CTL_DONE, CTL_V4 = 112, 113, 114   # ctl[0:112] GEMM1 128-row tiles done per expert, tile counter,
                                              # grid barrier word, "this call is mine" flag (auto mode)
CTL_TILE_V2 = 115                             # the 1-CTA kernel's tile counter (reset here after a deferred call)
CTL2 = 128                                    # the 1-CTA kernel's GEMM2-done counters (k3m_moe.NOBAR)
FGROUP = 8                     # finalize: y rows (7 KB) per ring slot
FSLOTS = 3
FSLOT_BYTES = FGROUP * HIDDEN * 2
MAX_CHUNKS = (CAP * TOPK) // CH + NUM_LOCAL   # 144: act2 rows are chunk-aligned (cbase(e) * CH + slot)
MAX_PAIRS = CAP * TOPK
FETCH_AHEAD = int(_os.environ.get("K3_FETCH_AHEAD", 6))
# grid barrier on a monotonic 64-bit counter at ctl[116:118] (shared by both expert kernels: exactly one of them runs
# the barrier per call); 0: the generation-word barrier on ctl[113]
BAR64 = bool(int(_os.environ.get("K3_BAR64", 1)))
CTL_BAR64 = 116
IKET = bool(int(_os.environ.get("K3_IKET", 0)))
V4_LIGHT = bool(int(_os.environ.get("K3_V4_LIGHT", 1)))
V4_SCHED = bool(int(_os.environ.get("K3_V4_SCHED", 1))) and V4_LIGHT
V4_SCHED_FA = int(_os.environ.get("K3_V4_SCHED_FA", 8))
EPI8 = bool(int(_os.environ.get("K3_V4_EPI8", 1))) and V4_SCHED
EPI_G1 = 7                    # first warp of the second epilogue group
BAR_EPI2, BAR_EPI_ALL = 5, 6  # named barriers: group 1's chunk barrier, both groups (GEMM1 tile publish)
EPI_STG = 16 * 34 * 2         # per-warp epilogue staging bytes (>= GEMM1's 32 tokens x 16 B)
PRINT_SMEM = bool(int(_os.environ.get("K3_PRINT_SMEM", 0)))     # dev: write the smem footprint at compile time
# atomic finalize (k3m_moe.ATOMIC_FIN, same knob): GEMM2 epilogues add bf16(w * bf16(y)) into latent (zeroed by the
# route kernel); no y rows, grid barrier, counter resets (the next call's front GEMM zeroes them) or finalize
ATOMIC_FIN = bool(int(_os.environ.get("K3_ATOMIC_FIN", 1)))
# the 1-CTA kernel's split decision (k3m_moe.SPLIT_ROWS, same knob): ctl[CTL_V4] = 2 -> this kernel takes the experts
# with more than SPLIT_ROWS rows, 1 -> all of them
SPLIT_ROWS = int(_os.environ.get("K3_SPLIT_ROWS", 64))
if IKET:
    import cutlass.cute.experimental.iket as iket


def _ik_push(name, payload=None):
    if IKET:
        iket.range_push(name, payload)


def _ik_pop():
    if IKET:
        iket.range_pop()


class K3MoeV4:
    def __init__(self, auto: bool = False):
        self.auto = auto              # auto mode: run only when the v2 kernel launched before deferred this call
        self.a_dtype = cutlass.Float4E2M1FN
        self.a_smem_dtype = cutlass.Uint8
        self.b_dtype = cutlass.Float8E4M3FN
        self.sf_dtype = cutlass.Float8E8M0FNU
        self.sf_vec_size = 32
        self.acc_dtype = cutlass.Float32
        self.mma_tiler = (256, CH, KB)
        self.num_tmem_cols = 512

    def _mma(self, n, group=tcgen05.CtaGroup.TWO, m=256):
        return sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
            self.sf_dtype, self.sf_vec_size, group, (m, n))

    @cute.jit
    def __call__(self, cnt_ptr: cute.Pointer, bx_ptr: cute.Pointer, bsf_ptr: cute.Pointer, pinfo_ptr: cute.Pointer,
                 pwt_ptr: cute.Pointer, w1_ptr: cute.Pointer, w1_sf_ptr: cute.Pointer, alpha_ptr: cute.Pointer,
                 beta_ptr: cute.Pointer, w2_ptr: cute.Pointer, w2_sf_ptr: cute.Pointer, act2_ptr: cute.Pointer,
                 a2sf_ptr: cute.Pointer, y_ptr: cute.Pointer, ctl_ptr: cute.Pointer, out_ptr: cute.Pointer,
                 tok_ptr: cute.Pointer, n_tok: Int32, grid_size: Int32, stream: cuda.CUstream):
        tiled_mma = self._mma(CH)
        mma_v = [self._mma(n) for n in N_LIST]
        tiled_mma_sfb = self._mma(SFB_BLK * 128, tcgen05.CtaGroup.ONE, 128)
        mma_tiler_sfb = (128, SFB_BLK * 128, KB)
        from .k3m_moe import weight_layout
        w1 = cute.make_tensor(w1_ptr, weight_layout(NUM_LOCAL * G1_OUT, HIDDEN))
        w2 = cute.make_tensor(w2_ptr, weight_layout(NUM_LOCAL * HIDDEN, INTER))
        bx = cute.make_tensor(bx_ptr, cute.make_ordered_layout((NUM_LOCAL * CAP, HIDDEN, 1), order=(1, 0, 2)))
        ba = cute.make_tensor(act2_ptr, cute.make_ordered_layout((MAX_CHUNKS * CH, INTER, 1), order=(1, 0, 2)))
        sfa1 = cute.make_tensor(w1_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF((NUM_LOCAL * G1_OUT, HIDDEN, 1), 32))
        sfa2 = cute.make_tensor(w2_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF((NUM_LOCAL * HIDDEN, INTER, 1), 32))
        # scales of the bucket rows / act2 rows: rows of chunk c at c * SFB_BLK * 128 + (row - c * CH) (k3m_route)
        sfb1 = cute.make_tensor(bsf_ptr, blockscaled_utils.tile_atom_to_shape_SF(
            (NUM_LOCAL * NCH * SFB_BLK * 128, HIDDEN, 1), 32))
        sfb2 = cute.make_tensor(a2sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(
            (MAX_CHUNKS * SFB_BLK * 128, INTER, 1), 32))

        cl_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        cl_sfb_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma_sfb.thr_id.shape,))
        a_l = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_smem_dtype, STAGES)
        b_l = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, STAGES)
        sfa_l = blockscaled_utils.make_smem_layout_sfa(tiled_mma, self.mma_tiler, self.sf_vec_size, STAGES)
        sfb_l = blockscaled_utils.make_smem_layout_sfb(tiled_mma, self.mma_tiler, self.sf_vec_size, STAGES)
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, 1, 1), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((2, 1, 1), tiled_mma.thr_id)
        sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB((2, 1, 1), tiled_mma.thr_id)
        a1 = cute.slice_(a_l, (None, None, None, 0))
        tma_w1, tw1 = cute.nvgpu.make_tiled_tma_atom_A(a_op, w1, a1, self.mma_tiler, tiled_mma, cl_vmnk.shape,
                                                       internal_type=cutlass.Uint8)
        tma_w2, tw2 = cute.nvgpu.make_tiled_tma_atom_A(a_op, w2, a1, self.mma_tiler, tiled_mma, cl_vmnk.shape,
                                                       internal_type=cutlass.Uint8)
        sfa1_l = cute.slice_(sfa_l, (None, None, None, 0))
        tma_sfa1, tsfa1 = cute.nvgpu.make_tiled_tma_atom_A(a_op, sfa1, sfa1_l, self.mma_tiler, tiled_mma,
                                                           cl_vmnk.shape, internal_type=cutlass.Int16)
        tma_sfa2, tsfa2 = cute.nvgpu.make_tiled_tma_atom_A(a_op, sfa2, sfa1_l, self.mma_tiler, tiled_mma,
                                                           cl_vmnk.shape, internal_type=cutlass.Int16)
        sfb1_l = cute.slice_(sfb_l, (None, None, None, 0))
        tma_sfb1, tsfb1 = cute.nvgpu.make_tiled_tma_atom_B(sfb_op, sfb1, sfb1_l, mma_tiler_sfb, tiled_mma_sfb,
                                                           cl_sfb_vmnk.shape, internal_type=cutlass.Int16)
        tma_sfb2, tsfb2 = cute.nvgpu.make_tiled_tma_atom_B(sfb_op, sfb2, sfb1_l, mma_tiler_sfb, tiled_mma_sfb,
                                                           cl_sfb_vmnk.shape, internal_type=cutlass.Int16)
        # token-row atoms per N variant (box N / 2 rows per CTA), for the bucket rows and for act2
        tb = []
        for i, n in enumerate(N_LIST):
            tiler_n = (256, n, KB)
            bl = cute.slice_(sm100_utils.make_smem_layout_b(mma_v[i], tiler_n, self.b_dtype, 1), (None, None, None, 0))
            ax, tx = cute.nvgpu.make_tiled_tma_atom_B(b_op, bx, bl, tiler_n, mma_v[i], cl_vmnk.shape)
            aa, ta = cute.nvgpu.make_tiled_tma_atom_B(b_op, ba, bl, tiler_n, mma_v[i], cl_vmnk.shape)
            tb.extend([ax, tx, aa, ta])

        self.a_stage_bytes = cute.size_in_bytes(self.a_smem_dtype, a1)
        self.b_stage_bytes = cute.size_in_bytes(self.b_dtype, cute.slice_(b_l, (None, None, None, 0)))
        assert self.a_stage_bytes == 128 * KB and self.b_stage_bytes == (CH // 2) * KB
        assert cute.cosize(sfa_l) == STAGES * 512 and cute.cosize(sfb_l) == STAGES * 512 * SFB_BLK
        assert FSLOTS * FSLOT_BYTES <= STAGES * (self.a_stage_bytes + self.b_stage_bytes)
        # bytes landing on the leader's full barrier per stage, without the token rows: both CTAs' packed weights,
        # SFA and SFB blocks (the token rows add 2 x (N / 2) x 128 = N x 128)
        self.tx_base = 2 * (self.a_stage_bytes // 2 + 512 + 512 * SFB_BLK)

        @cute.struct
        class SharedStorage:
            full_mbar: cute.struct.MemRange[cutlass.Int64, STAGES]
            empty_mbar: cute.struct.MemRange[cutlass.Int64, STAGES]
            acc_full_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            acc_empty_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tfull_mbar: cute.struct.MemRange[cutlass.Int64, TRING]
            tempty_mbar: cute.struct.MemRange[cutlass.Int64, TRING + (1 if V4_SCHED else 0)]   # (+ fetch request)
            tmem_dealloc_mbar: cutlass.Int64
            tile_ids: cute.struct.MemRange[cutlass.Int32, TRING]
            tmem_holding_buf: cutlass.Int32
            misc: cute.struct.MemRange[cutlass.Int32, 8]
            cntE: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL]
            chunksE: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL]
            baseE: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL]
            cbaseE: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL]
            act_list: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL]
            prefix1: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL + 1]
            prefix2: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL + 1]
            amax_x: cute.struct.MemRange[cutlass.Float32, (8 if EPI8 else 4) * 32]
            fin_full: cute.struct.MemRange[cutlass.Int64, FSLOTS]
            fin_empty: cute.struct.MemRange[cutlass.Int64, FSLOTS]
            fin_cnt: cute.struct.MemRange[cutlass.Int32, FSLOTS]
            fin_w: cute.struct.MemRange[cutlass.Float32, FSLOTS * FGROUP]
            ystage: cute.struct.Align[cute.struct.MemRange[cutlass.Float32,
                                                            (8 * EPI_STG // 4) if EPI8 else 4 * 16 * 33], 16]
            sA: cute.struct.Align[cute.struct.MemRange[self.a_smem_dtype, cute.cosize(a_l.outer)], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(b_l.outer)], 1024]
            sSFA: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfa_l)], 1024]
            sSFB: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfb_l)], 1024]
            tile_meta: cute.struct.MemRange[cutlass.Int32, TRING if V4_SCHED else 1]     # (V4_SCHED)

        self.shared_storage = SharedStorage
        if cutlass.const_expr(PRINT_SMEM):
            with open("/tmp/k3_smem.txt", "a") as _f:
                _f.write(f"K3MoeV4 smem bytes {SharedStorage.size_in_bytes()}\n")
        self.kernel(
            tiled_mma, tiled_mma_sfb, mma_v[0], mma_v[1], mma_v[2], mma_v[3], mma_v[4], mma_v[5], cl_vmnk, cl_sfb_vmnk,
            tma_w1, tw1, tma_w2, tw2, tma_sfa1, tsfa1, tma_sfa2, tsfa2, tma_sfb1, tsfb1, tma_sfb2, tsfb2, *tb,
            a_l, b_l, sfa_l, sfb_l,
            cnt_ptr, pinfo_ptr, pwt_ptr, alpha_ptr, beta_ptr, act2_ptr, a2sf_ptr, y_ptr, ctl_ptr, out_ptr, tok_ptr,
            n_tok,
        ).launch(grid=[grid_size, 1, 1], block=[NUM_THREADS + (32 if V4_SCHED else 0) + (128 if EPI8 else 0), 1, 1],
                 cluster=(2, 1, 1),
                 stream=stream,
                 min_blocks_per_mp=1, use_pdl=True)

    # ---------------------------------------------------------------- views
    def _sB_view(self, i, storage, b_l):
        """B smem view for MMA-N variant i: the first N / 2 rows of every CH / 2-row stage (same swizzle)."""
        n = N_LIST[i] // 2
        if n == CH // 2:
            return storage.sB.get_tensor(b_l.outer, swizzle=b_l.inner)
        outer_n = cute.make_layout(((n, 32), 1, 4, STAGES), stride=((128, 1), 0, 32, self.b_stage_bytes))
        return storage.sB.get_tensor(outer_n, swizzle=b_l.inner)

    def _acc_view(self, i, acc_tmem_ptr):
        n = N_LIST[i]
        return cute.make_tensor(acc_tmem_ptr, cute.make_layout(((128, n), 1, 1, 2), stride=((1 << 16, 1), 0, 0, CH)))

    def _tma_b(self, atom, mB, mma_i, sB_i, i, cta_v, coord_n, b_cta_layout):
        tiler_n = (256, N_LIST[i], KB)
        gB = cute.local_tile(mB, cute.slice_(tiler_n, (0, None, None)), (None, None, None))
        tCgB = mma_i.get_slice(cta_v).partition_B(gB)
        return cpasync.tma_partition(atom, coord_n, b_cta_layout, cute.group_modes(sB_i, 0, 3),
                                     cute.group_modes(tCgB, 0, 3))

    # ---------------------------------------------------------------- device side
    @cute.kernel
    def kernel(
        self, tiled_mma, tiled_mma_sfb, mma_v0, mma_v1, mma_v2, mma_v3, mma_v4, mma_v5, cl_vmnk, cl_sfb_vmnk,
        tma_w1, mW1, tma_w2, mW2, tma_sfa1, mSFA1, tma_sfa2, mSFA2, tma_sfb1, mSFB1, tma_sfb2, mSFB2,
        tma_bx0, mBX0, tma_ba0, mBA0, tma_bx1, mBX1, tma_ba1, mBA1, tma_bx2, mBX2, tma_ba2, mBA2,
        tma_bx3, mBX3, tma_ba3, mBA3, tma_bx4, mBX4, tma_ba4, mBA4, tma_bx5, mBX5, tma_ba5, mBA5,
        a_l, b_l, sfa_l, sfb_l,
        cnt_ptr, pinfo_ptr, pwt_ptr, alpha_ptr, beta_ptr, act2_ptr, a2sf_ptr, y_ptr, ctl_ptr, out_ptr, tok_ptr,
        n_tok: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        G = Int32(gdim)
        NP = G // 2                                    # CTA pairs
        cta_v = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        is_leader = cta_v == 0
        pair = bidx // 2
        coord_vmnk = cl_vmnk.get_flat_coord(cta_v)
        coord_sfb_vmnk = cl_sfb_vmnk.get_flat_coord(cta_v)

        # auto mode: the 1-CTA kernel launched before decides; if it kept this call, exit at once (PDL successors
        # must not start before the predecessor completes: wait for it first, then read its decision)
        takes_call = Boolean(True)
        v4_mode = Int32(1)
        if cutlass.const_expr(self.auto):
            ptx_griddep_wait()
            v4_mode = cute.arch.load(ctl_ptr + CTL_V4, Int32)
            takes_call = v4_mode != 0
            if not takes_call and not ATOMIC_FIN:
                # the 1-CTA kernel ran this call without a grid barrier (k3m_moe.NOBAR): it has completed now, so
                # reset its per-call counters (GEMM1 / GEMM2 done, bucket counts, tile counter) for the next call
                if bidx == 0:
                    if tidx < NUM_LOCAL:
                        cute.arch.store(ctl_ptr + tidx, Int32(0))
                        cute.arch.store(ctl_ptr + CTL2 + tidx, Int32(0))
                        cute.arch.store(cnt_ptr + tidx, Int32(0))
                    if tidx == NUM_LOCAL:
                        cute.arch.store(ctl_ptr + CTL_TILE_V2, Int32(0))
        if takes_call:
            smem = utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            full_mbar = storage.full_mbar.data_ptr()
            empty_mbar = storage.empty_mbar.data_ptr()
            acc_full_mbar = storage.acc_full_mbar.data_ptr()
            acc_empty_mbar = storage.acc_empty_mbar.data_ptr()
            tfull_mbar = storage.tfull_mbar.data_ptr()
            tempty_mbar = storage.tempty_mbar.data_ptr()
            tile_ids = storage.tile_ids.get_tensor(cute.make_layout(TRING))
            tile_ids_base = Int32(storage.tile_ids.data_ptr().toint())
            if cutlass.const_expr(V4_SCHED):
                tile_meta = storage.tile_meta.get_tensor(cute.make_layout(TRING))
                tile_meta_peer = ptx_mapa(Int32(storage.tile_meta.data_ptr().toint()), Int32(1))
                fetch_mbar = tempty_mbar + TRING
            misc = storage.misc.get_tensor(cute.make_layout(8))
            cntE = storage.cntE.get_tensor(cute.make_layout(NUM_LOCAL))
            chunksE = storage.chunksE.get_tensor(cute.make_layout(NUM_LOCAL))
            baseE = storage.baseE.get_tensor(cute.make_layout(NUM_LOCAL))
            cbaseE = storage.cbaseE.get_tensor(cute.make_layout(NUM_LOCAL))
            act_list = storage.act_list.get_tensor(cute.make_layout(NUM_LOCAL))
            prefix1 = storage.prefix1.get_tensor(cute.make_layout(NUM_LOCAL + 1))
            prefix2 = storage.prefix2.get_tensor(cute.make_layout(NUM_LOCAL + 1))
            amax_x = storage.amax_x.get_tensor(cute.make_layout(4 * 32))
            sA = storage.sA.get_tensor(a_l.outer, swizzle=a_l.inner)
            sSFA = storage.sSFA.get_tensor(sfa_l)
            sSFB = storage.sSFB.get_tensor(sfb_l)
            ctl_base = Int64(ctl_ptr.toint())
            # shared::cluster addresses of the leader's tile-ring "empty" barriers and of the peer's ring
            tempty0 = Int32(tempty_mbar.toint())
            tempty_leader = ptx_mapa(tempty0, Int32(0))
            acc_empty_leader = ptx_mapa(Int32(acc_empty_mbar.toint()), Int32(0))
            tfull_peer = ptx_mapa(Int32(tfull_mbar.toint()), Int32(1))
            tile_ids_peer = ptx_mapa(tile_ids_base, Int32(1))

            _ik_push("lifetime")
            _ik_push("prologue")
            # ------------------------------------------------------------ barrier init / TMEM
            if warp_idx == 5:
                cpasync.prefetch_descriptor(tma_w1)
                cpasync.prefetch_descriptor(tma_w2)
                with cute.arch.elect_one():
                    for s in cutlass.range_constexpr(STAGES):
                        cute.arch.mbarrier_init(full_mbar + s, 1)      # leader: its expect-tx arrival; bytes complete it
                        cute.arch.mbarrier_init(empty_mbar + s, 1)     # the leader's multicast tcgen05.commit
                    for s in cutlass.range_constexpr(2):
                        cute.arch.mbarrier_init(acc_full_mbar + s, 1)   # the leader's multicast tcgen05.commit
                        # leader: the epilogue warps of the pair (4 + 4, or 8 + 8 with EPI8)
                        cute.arch.mbarrier_init(acc_empty_mbar + s, 16 if EPI8 else 8)
                    for s in cutlass.range_constexpr(TRING):
                        cute.arch.mbarrier_init(tfull_mbar + s, 1)      # the leader's scheduler
                        # leader: MMA + 4 epi (+ TMA with V4_SCHED), peer: TMA + 4 epi
                        cute.arch.mbarrier_init(tempty_mbar + s, (11 if V4_SCHED else 10) + (8 if EPI8 else 0))
                    if cutlass.const_expr(V4_SCHED):
                        cute.arch.mbarrier_init(fetch_mbar, 1)
                cute.arch.mbarrier_init_fence()
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=2, num_threads=32 * (9 if EPI8 else 5)),
                allocator_warp_id=0, is_two_cta=True, two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr)
            tmem.allocate(self.num_tmem_cols)          # the allocator warp (0) of each CTA, cta_group::2
            # both CTAs' barriers are initialized before any cross-CTA arrive / TMA
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
            # programmatic dependent launch: the above overlaps the route kernel; its outputs are read below
            ptx_griddep_wait()

            # ------------------------------------------------------------ expert tables (warp 0, both CTAs)
            if warp_idx == 0:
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
                    if cutlass.const_expr(self.auto and ATOMIC_FIN and SPLIT_ROWS > 0):
                        if v4_mode == 2:
                            if c <= SPLIT_ROWS:
                                c = Int32(0)           # (the 1-CTA kernel's expert)
                    act = Int32(0)
                    if c > 0:
                        act = Int32(1)
                    nch = (c + CH - 1) // CH
                    t1 = nch * RT1P
                    t2 = nch * RT2P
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
                if lane == 0:
                    misc[0] = run_act
                    misc[1] = run_t1
                    misc[2] = run_t2
                    prefix1[run_act] = run_t1
                    prefix2[run_act] = run_t2
            cute.arch.sync_threads()
            n_act = misc[0]
            T1 = misc[1]
            T2 = misc[2]
            T_all = T1 + T2
            if warp_idx < 5 or (EPI8 and warp_idx >= EPI_G1):
                tmem.wait_for_alloc()                  # warps 0-4 (+ 7-10) of both CTAs (the peer's MMA warp included)
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            _ik_pop()  # prologue

            # ============================================================ scheduler (leader) + TMA producer (both)
            if warp_idx == 5:
                gW1 = cute.local_tile(mW1, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
                gW2 = cute.local_tile(mW2, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
                gS1 = cute.local_tile(mSFA1, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
                gS2 = cute.local_tile(mSFA2, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
                mma_tiler_sfb = (128, SFB_BLK * 128, KB)
                gT1 = cute.local_tile(mSFB1, cute.slice_(mma_tiler_sfb, (0, None, None)), (None, None, None))
                gT2 = cute.local_tile(mSFB2, cute.slice_(mma_tiler_sfb, (0, None, None)), (None, None, None))
                thr_mma = tiled_mma.get_slice(cta_v)
                thr_mma_sfb = tiled_mma_sfb.get_slice(cta_v)
                a_cta_layout = cute.make_layout(cute.slice_(cl_vmnk, (0, 0, None, 0)).shape)
                b_cta_layout = cute.make_layout(cute.slice_(cl_vmnk, (0, None, 0, 0)).shape)
                sfb_cta_layout = cute.make_layout(cute.slice_(cl_sfb_vmnk, (0, None, 0, 0)).shape)
                tAsA1, tAgW1 = cpasync.tma_partition(tma_w1, coord_vmnk[2], a_cta_layout, cute.group_modes(sA, 0, 3),
                                                     cute.group_modes(thr_mma.partition_A(gW1), 0, 3))
                tAsA2, tAgW2 = cpasync.tma_partition(tma_w2, coord_vmnk[2], a_cta_layout, cute.group_modes(sA, 0, 3),
                                                     cute.group_modes(thr_mma.partition_A(gW2), 0, 3))
                tSs1, tSg1 = cpasync.tma_partition(tma_sfa1, coord_vmnk[2], a_cta_layout, cute.group_modes(sSFA, 0, 3),
                                                   cute.group_modes(thr_mma.partition_A(gS1), 0, 3))
                tSs2, tSg2 = cpasync.tma_partition(tma_sfa2, coord_vmnk[2], a_cta_layout, cute.group_modes(sSFA, 0, 3),
                                                   cute.group_modes(thr_mma.partition_A(gS2), 0, 3))
                tSs1 = cute.filter_zeros(tSs1)
                tSg1 = cute.filter_zeros(tSg1)
                tSs2 = cute.filter_zeros(tSs2)
                tSg2 = cute.filter_zeros(tSg2)
                tTs1, tTg1 = cpasync.tma_partition(tma_sfb1, coord_sfb_vmnk[1], sfb_cta_layout,
                                                   cute.group_modes(sSFB, 0, 3),
                                                   cute.group_modes(thr_mma_sfb.partition_B(gT1), 0, 3))
                tTs2, tTg2 = cpasync.tma_partition(tma_sfb2, coord_sfb_vmnk[1], sfb_cta_layout,
                                                   cute.group_modes(sSFB, 0, 3),
                                                   cute.group_modes(thr_mma_sfb.partition_B(gT2), 0, 3))
                tTs1 = cute.filter_zeros(tTs1)
                tTg1 = cute.filter_zeros(tTg1)
                tTs2 = cute.filter_zeros(tTs2)
                tTg2 = cute.filter_zeros(tTg2)
                sfb_mask = cpasync.create_tma_multicast_mask(cl_sfb_vmnk, coord_sfb_vmnk, mcast_mode=1)
                sB0 = self._sB_view(0, storage, b_l)
                sB1 = self._sB_view(1, storage, b_l)
                sB2 = self._sB_view(2, storage, b_l)
                sB3 = self._sB_view(3, storage, b_l)
                sB4 = self._sB_view(4, storage, b_l)
                sB5 = self._sB_view(5, storage, b_l)
                tX0s, tX0g = self._tma_b(tma_bx0, mBX0, mma_v0, sB0, 0, cta_v, coord_vmnk[1], b_cta_layout)
                tA0s, tA0g = self._tma_b(tma_ba0, mBA0, mma_v0, sB0, 0, cta_v, coord_vmnk[1], b_cta_layout)
                tX1s, tX1g = self._tma_b(tma_bx1, mBX1, mma_v1, sB1, 1, cta_v, coord_vmnk[1], b_cta_layout)
                tA1s, tA1g = self._tma_b(tma_ba1, mBA1, mma_v1, sB1, 1, cta_v, coord_vmnk[1], b_cta_layout)
                tX2s, tX2g = self._tma_b(tma_bx2, mBX2, mma_v2, sB2, 2, cta_v, coord_vmnk[1], b_cta_layout)
                tA2s, tA2g = self._tma_b(tma_ba2, mBA2, mma_v2, sB2, 2, cta_v, coord_vmnk[1], b_cta_layout)
                tX5s, tX5g = self._tma_b(tma_bx5, mBX5, mma_v5, sB5, 5, cta_v, coord_vmnk[1], b_cta_layout)
                tA5s, tA5g = self._tma_b(tma_ba5, mBA5, mma_v5, sB5, 5, cta_v, coord_vmnk[1], b_cta_layout)
                stage = Int32(0)
                phase = Int32(1)
                ts = Int32(0)
                tph = Int32(1)            # leader: waits on tempty
                tph_c = Int32(0)          # peer: waits on tfull
                t = pair
                go = Int32(1)
                _ik_push("tma_main")
                while go == 1:
                    if cutlass.const_expr(V4_SCHED):
                        # tile t (or the end sentinel) from this CTA's ring, decoded by the leader's scheduler
                        if not is_leader:
                            if lane == 0:
                                # arm this slot's phase: the leader's two st.async complete its 8 bytes
                                ptx_mbar_arrive_expect_tx(Int32((tfull_mbar + ts).toint()), Int32(8))
                        ptx_mbar_wait_cta(Int32((tfull_mbar + ts).toint()), tph_c)
                        t = tile_ids[ts]
                        meta = tile_meta[ts]
                        cute.arch.sync_warp()
                        if lane == 0:
                            if is_leader:
                                cute.arch.mbarrier_arrive(tempty_mbar + ts)
                            else:
                                ptx_mbar_arrive_remote(tempty_leader + ts * 8)
                        ts = ts + 1
                        if ts == TRING:
                            ts = Int32(0)
                            tph_c = tph_c ^ 1
                    elif is_leader:
                        # publish tile t (or the end sentinel) to both CTAs' rings
                        if cutlass.const_expr(V4_LIGHT):
                            ptx_mbar_wait_cta(tempty0 + ts * 8, tph)
                            if lane == 0:
                                tile_ids[ts] = t
                                cute.arch.mbarrier_arrive(tfull_mbar + ts)
                                ptx_st_async_b32(tile_ids_peer + ts * 4, t, tfull_peer + ts * 8)
                        else:
                            ptx_mbar_wait_cluster(tempty0 + ts * 8, tph)
                            if lane == 0:
                                tile_ids[ts] = t
                                ptx_st_cluster_u32(tile_ids_peer + ts * 4, t)
                                ptx_fence_acq_rel_cluster()
                                cute.arch.mbarrier_arrive(tfull_mbar + ts)
                                ptx_mbar_arrive_cluster(tfull_peer + ts * 8)
                        cute.arch.sync_warp()
                        ts = ts + 1
                        if ts == TRING:
                            ts = Int32(0)
                            tph = tph ^ 1
                    else:
                        if cutlass.const_expr(V4_LIGHT):
                            if lane == 0:
                                # arm this slot's phase: the leader's st.async completes its 4 bytes
                                ptx_mbar_arrive_expect_tx(Int32((tfull_mbar + ts).toint()), Int32(4))
                            ptx_mbar_wait_cta(Int32((tfull_mbar + ts).toint()), tph_c)
                        else:
                            ptx_mbar_wait_cluster(Int32((tfull_mbar + ts).toint()), tph_c)
                        t = tile_ids[ts]
                        cute.arch.sync_warp()
                        if lane == 0:
                            if cutlass.const_expr(V4_LIGHT):
                                ptx_mbar_arrive_remote(tempty_leader + ts * 8)
                            else:
                                ptx_mbar_arrive_cluster(tempty_leader + ts * 8)
                        ts = ts + 1
                        if ts == TRING:
                            ts = Int32(0)
                            tph_c = tph_c ^ 1
                    if t >= T_all:
                        go = Int32(0)
                    else:
                        if cutlass.const_expr(V4_SCHED):
                            is_p2, e, rp, chunk, nrow = self.unpack_meta(meta)
                        else:
                            t_next = Int32(0)
                            is_p2, e, rp, chunk = self.decode_tile(t, n_act, prefix1, prefix2, act_list, chunksE,
                                                                   lane)
                            nrow = cntE[e] - chunk * CH
                            if nrow > CH:
                                nrow = Int32(CH)
                        n_sel = self.nsel(nrow)
                        tx = self.tx_base + N_LIST[0] * KB
                        for i in cutlass.range_constexpr(1, len(N_LIST)):
                            if n_sel == i:
                                tx = self.tx_base + N_LIST[i] * KB
                        nkb = Int32(NKB1)
                        blk = e * RT1P + rp
                        brow = e * CAP + chunk * CH
                        sfb_blk = e * NCH + chunk
                        if is_p2:
                            nkb = Int32(NKB2)
                            blk = e * RT2P + rp
                            brow = (cbaseE[e] + chunk) * CH
                            sfb_blk = cbaseE[e] + chunk
                            # GEMM2 needs all of this expert's GEMM1 tiles (act2 rows and scales). (V4_SCHED: the
                            # leader's scheduler acquired the counter before publishing -- the ring's cta-scope
                            # release / acquire carries it to this warp; the peer acquires it itself, normally at
                            # the first load.)
                            need = chunksE[e] * RT1
                            daddr = ctl_base + Int64(e) * 4
                            _ik_push("tma_dwait")
                            if cutlass.const_expr(V4_SCHED):
                                if not is_leader:
                                    v = ptx_ld_acquire_u32(daddr)
                                    while v < need:
                                        ptx_nanosleep(Int32(64))
                                        v = ptx_ld_acquire_u32(daddr)
                            else:
                                v = ptx_ld_acquire_u32(daddr)
                                while v < need:
                                    ptx_nanosleep(Int32(64))
                                    v = ptx_ld_acquire_u32(daddr)
                            _ik_pop()
                            ptx_fence_proxy_async_global()
                        if cutlass.const_expr(V4_SCHED):
                            fks = nkb - V4_SCHED_FA
                            if fks < 0:
                                fks = Int32(0)
                        # N = 128 / 160 boxes start at the chunk's first row (not a multiple of N): offset views
                        tX3s, tX3g = self._tma_b(tma_bx3, cute.domain_offset((brow, 0, 0), mBX3), mma_v3, sB3, 3, cta_v,
                                                 coord_vmnk[1], b_cta_layout)
                        tA3s, tA3g = self._tma_b(tma_ba3, cute.domain_offset((brow, 0, 0), mBA3), mma_v3, sB3, 3, cta_v,
                                                 coord_vmnk[1], b_cta_layout)
                        tX4s, tX4g = self._tma_b(tma_bx4, cute.domain_offset((brow, 0, 0), mBX4), mma_v4, sB4, 4, cta_v,
                                                 coord_vmnk[1], b_cta_layout)
                        tA4s, tA4g = self._tma_b(tma_ba4, cute.domain_offset((brow, 0, 0), mBA4), mma_v4, sB4, 4, cta_v,
                                                 coord_vmnk[1], b_cta_layout)
                        _ik_push("tma_tile", t)
                        for kb in cutlass.range(nkb, unroll=1):
                            if cutlass.const_expr(V4_SCHED):
                                if is_leader:
                                    if kb == fks:
                                        with cute.arch.elect_one():
                                            cute.arch.mbarrier_arrive(fetch_mbar)
                            if cutlass.const_expr(FETCH_AHEAD > 0 and not V4_SCHED):
                                if is_leader:
                                    fk = nkb - FETCH_AHEAD
                                    if fk < 0:
                                        fk = Int32(0)
                                    if kb == fk:
                                        tn2 = Int32(0)
                                        if lane == 0:
                                            tn2 = ptx_atom_add_u32(ctl_base + CTL_TILE * 4, Int32(1))
                                        t_next = NP + cute.arch.shuffle_sync(tn2, 0)
                            cute.arch.mbarrier_wait(empty_mbar + stage, phase)
                            if is_leader:
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + stage, tx)
                            fb = full_mbar + stage
                            if is_p2:
                                cute.copy(tma_w2, tAgW2[(None, blk, kb, 0)], tAsA2[(None, stage)], tma_bar_ptr=fb)
                                cute.copy(tma_sfa2, tSg2[(None, blk, kb, 0)], tSs2[(None, stage)], tma_bar_ptr=fb)
                                cute.copy(tma_sfb2, tTg2[(None, sfb_blk, kb, 0)], tTs2[(None, stage)], tma_bar_ptr=fb,
                                          mcast_mask=sfb_mask)
                                if n_sel == 0:
                                    cute.copy(tma_ba0, tA0g[(None, brow // N_LIST[0], kb, 0)], tA0s[(None, stage)],
                                              tma_bar_ptr=fb)
                                if n_sel == 1:
                                    cute.copy(tma_ba1, tA1g[(None, brow // N_LIST[1], kb, 0)], tA1s[(None, stage)],
                                              tma_bar_ptr=fb)
                                if n_sel == 2:
                                    cute.copy(tma_ba2, tA2g[(None, brow // N_LIST[2], kb, 0)], tA2s[(None, stage)],
                                              tma_bar_ptr=fb)
                                if n_sel == 3:
                                    cute.copy(tma_ba3, tA3g[(None, 0, kb, 0)], tA3s[(None, stage)], tma_bar_ptr=fb)
                                if n_sel == 4:
                                    cute.copy(tma_ba4, tA4g[(None, 0, kb, 0)], tA4s[(None, stage)], tma_bar_ptr=fb)
                                if n_sel == 5:
                                    cute.copy(tma_ba5, tA5g[(None, brow // N_LIST[5], kb, 0)], tA5s[(None, stage)],
                                              tma_bar_ptr=fb)
                            else:
                                cute.copy(tma_w1, tAgW1[(None, blk, kb, 0)], tAsA1[(None, stage)], tma_bar_ptr=fb)
                                cute.copy(tma_sfa1, tSg1[(None, blk, kb, 0)], tSs1[(None, stage)], tma_bar_ptr=fb)
                                cute.copy(tma_sfb1, tTg1[(None, sfb_blk, kb, 0)], tTs1[(None, stage)], tma_bar_ptr=fb,
                                          mcast_mask=sfb_mask)
                                if n_sel == 0:
                                    cute.copy(tma_bx0, tX0g[(None, brow // N_LIST[0], kb, 0)], tX0s[(None, stage)],
                                              tma_bar_ptr=fb)
                                if n_sel == 1:
                                    cute.copy(tma_bx1, tX1g[(None, brow // N_LIST[1], kb, 0)], tX1s[(None, stage)],
                                              tma_bar_ptr=fb)
                                if n_sel == 2:
                                    cute.copy(tma_bx2, tX2g[(None, brow // N_LIST[2], kb, 0)], tX2s[(None, stage)],
                                              tma_bar_ptr=fb)
                                if n_sel == 3:
                                    cute.copy(tma_bx3, tX3g[(None, 0, kb, 0)], tX3s[(None, stage)], tma_bar_ptr=fb)
                                if n_sel == 4:
                                    cute.copy(tma_bx4, tX4g[(None, 0, kb, 0)], tX4s[(None, stage)], tma_bar_ptr=fb)
                                if n_sel == 5:
                                    cute.copy(tma_bx5, tX5g[(None, brow // N_LIST[5], kb, 0)], tX5s[(None, stage)],
                                              tma_bar_ptr=fb)
                            stage = stage + 1
                            if stage == STAGES:
                                stage = Int32(0)
                                phase = phase ^ 1
                        _ik_pop()  # tma_tile
                        if cutlass.const_expr(not V4_SCHED):
                            if is_leader:
                                t = t_next
                _ik_pop()  # tma_main

            # ============================================================ scheduler (leader warp 6, V4_SCHED)
            if cutlass.const_expr(V4_SCHED):
                if warp_idx == 6:
                    if is_leader:
                        ts = Int32(0)
                        tph = Int32(1)
                        fph = Int32(0)
                        t = pair
                        go = Int32(1)
                        _ik_push("sched_main")
                        while go == 1:
                            meta = Int32(0)
                            if t < T_all:
                                is_p2, e, rp, chunk = self.decode_tile(t, n_act, prefix1, prefix2, act_list,
                                                                       chunksE, lane)
                                nrow = cntE[e] - chunk * CH
                                if nrow > CH:
                                    nrow = Int32(CH)
                                meta = e | (rp << 7) | (chunk << 12) | (nrow << 14) | (Int32(is_p2) << 22)
                                if is_p2:
                                    # GEMM2 needs all of this expert's GEMM1 tiles (act2 rows and scales)
                                    need = chunksE[e] * RT1
                                    daddr = ctl_base + Int64(e) * 4
                                    v = ptx_ld_acquire_u32(daddr)
                                    while v < need:
                                        ptx_nanosleep(Int32(64))
                                        v = ptx_ld_acquire_u32(daddr)
                            # publish (t, meta) to both CTAs' rings
                            ptx_mbar_wait_cta(tempty0 + ts * 8, tph)
                            if lane == 0:
                                tile_ids[ts] = t
                                tile_meta[ts] = meta
                                cute.arch.mbarrier_arrive(tfull_mbar + ts)
                                ptx_st_async_b32(tile_ids_peer + ts * 4, t, tfull_peer + ts * 8)
                                ptx_st_async_b32(tile_meta_peer + ts * 4, meta, tfull_peer + ts * 8)
                            cute.arch.sync_warp()
                            ts = ts + 1
                            if ts == TRING:
                                ts = Int32(0)
                                tph = tph ^ 1
                            if t >= T_all:
                                go = Int32(0)
                            else:
                                # the leader's TMA warp asks for the next tile V4_SCHED_FA stages before this one ends
                                ptx_mbar_wait_cta(Int32(fetch_mbar.toint()), fph)
                                fph = fph ^ 1
                                tn = Int32(0)
                                if lane == 0:
                                    tn = ptx_atom_add_u32(ctl_base + CTL_TILE * 4, Int32(1))
                                t = NP + cute.arch.shuffle_sync(tn, 0)
                        _ik_pop()  # sched_main

            # ============================================================ MMA warp (leader issues for the pair)
            if warp_idx == 4:
                if is_leader:
                    acc_shape = tiled_mma.partition_shape_C((256, CH))
                    tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tiled_mma.make_fragment_C(cute.append(acc_shape, 2)).layout)
                    sB5 = self._sB_view(5, storage, b_l)
                    tCrA_5 = mma_v5.make_fragment_A(sA)
                    tCrB_5 = mma_v5.make_fragment_B(sB5)
                    tCtAcc_5 = self._acc_view(5, acc_tmem_ptr)
                    sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + tcgen05.find_tmem_tensor_col_offset(tCtAcc_base),
                                                   dtype=self.sf_dtype)
                    tCtSFA = cute.make_tensor(sfa_tmem_ptr, blockscaled_utils.make_tmem_layout_sfa(
                        tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfa_l, (None, None, None, 0))))
                    sfb_tmem_ptr = cute.recast_ptr(
                        acc_tmem_ptr + tcgen05.find_tmem_tensor_col_offset(tCtAcc_base)
                        + tcgen05.find_tmem_tensor_col_offset(tCtSFA), dtype=self.sf_dtype)
                    tCtSFB = cute.make_tensor(sfb_tmem_ptr, blockscaled_utils.make_tmem_layout_sfb(
                        tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfb_l, (None, None, None, 0))))
                    cpa, tCsSFA_s2t, tCtSFA_s2t = self.s2t_partition(sSFA, tCtSFA)
                    cpb, tCsSFB_s2t, tCtSFB_s2t = self.s2t_partition(sSFB, tCtSFB)

                    stage = Int32(0)
                    phase = Int32(0)
                    acc_buf = Int32(0)
                    acc_phase = Int32(1)
                    ts = Int32(0)
                    tph = Int32(0)
                    go = Int32(1)
                    _ik_push("mma_main")
                    while go == 1:
                        if cutlass.const_expr(V4_LIGHT):
                            ptx_mbar_wait_cta(Int32((tfull_mbar + ts).toint()), tph)
                        else:
                            ptx_mbar_wait_cluster(Int32((tfull_mbar + ts).toint()), tph)
                        t = tile_ids[ts]
                        if cutlass.const_expr(V4_SCHED):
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
                            if cutlass.const_expr(V4_SCHED):
                                is_p2, e, rp, chunk, nrow = self.unpack_meta(meta)
                            else:
                                is_p2, e, rp, chunk = self.decode_tile(t, n_act, prefix1, prefix2, act_list, chunksE,
                                                                       lane)
                                nrow = cntE[e] - chunk * CH
                                if nrow > CH:
                                    nrow = Int32(CH)
                            nkb = Int32(NKB1)
                            if is_p2:
                                nkb = Int32(NKB2)
                            n_sel = self.nsel(nrow)
                            _ik_push("mma_await")
                            if cutlass.const_expr(V4_LIGHT):
                                ptx_mbar_wait_cta(Int32((acc_empty_mbar + acc_buf).toint()), acc_phase)
                            else:
                                ptx_mbar_wait_cluster(Int32((acc_empty_mbar + acc_buf).toint()), acc_phase)
                            _ik_pop()
                            ptx_tcgen05_fence_after()
                            _ik_push("mma_tile", t)
                            mma_n = Int32(N_LIST[0])
                            for i in cutlass.range_constexpr(1, len(N_LIST)):
                                if n_sel == i:
                                    mma_n = Int32(N_LIST[i])
                            # kind::mxf8f6f4: A E2M1 (5 << 7), B E4M3, UE8M0 scales (1 << 23), M = 256 (16 << 24), N
                            idesc = Int32((5 << 7) | (1 << 23) | (16 << 24)) | ((mma_n >> 3) << 17)
                            acc_addr = Int32(tCtAcc_5[(None, None, None, acc_buf)].iterator.toint())
                            for kb in cutlass.range(nkb, unroll=1):
                                _ik_push("mma_fwait")
                                cute.arch.mbarrier_wait(full_mbar + stage, phase)
                                _ik_pop()
                                cute.copy(cpa, tCsSFA_s2t[(None, None, None, None, stage)], tCtSFA_s2t)
                                cute.copy(cpb, tCsSFB_s2t[(None, None, None, None, stage)], tCtSFB_s2t)
                                for k in cutlass.range_constexpr(4):
                                    sa = Int32(tCtSFA[(None, None, k)].iterator.toint())
                                    sb = Int32(tCtSFB[(None, None, k)].iterator.toint())
                                    a_desc = tcgen05.smem_descriptor_to_int(tCrA_5[(None, None, k, stage)].iterator)
                                    b_desc = tcgen05.smem_descriptor_to_int(tCrB_5[(None, None, k, stage)].iterator)
                                    desc_k = idesc | (((sa >> 30) & 3) << 29) | (((sb >> 30) & 3) << 4)
                                    accum = Int32(1)
                                    if cutlass.const_expr(k == 0):
                                        accum = Int32(kb > 0)
                                    with cute.arch.elect_one():
                                        ptx_mxf8_mma(acc_addr, a_desc, b_desc, desc_k, sa, sb, accum, group=2)
                                with cute.arch.elect_one():
                                    tcgen05.commit(empty_mbar + stage, Int32(3), tcgen05.CtaGroup.TWO)
                                stage = stage + 1
                                if stage == STAGES:
                                    stage = Int32(0)
                                    phase = phase ^ 1
                            with cute.arch.elect_one():
                                tcgen05.commit(acc_full_mbar + acc_buf, Int32(3), tcgen05.CtaGroup.TWO)
                            _ik_pop()  # mma_tile
                            acc_buf = acc_buf ^ 1
                            if acc_buf == 0:
                                acc_phase = acc_phase ^ 1
                    _ik_pop()  # mma_main

            # ============================================================ epilogue warps (both CTAs, own 128 rows)
            if warp_idx < 4 or (EPI8 and warp_idx >= EPI_G1):
                act2_base = Int64(act2_ptr.toint())
                a2sf_base = Int64(a2sf_ptr.toint())
                y_base = Int64(y_ptr.toint())
                atom_t2r = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), self.acc_dtype)
                # wq: the warp's TMEM lane quarter (= weight rows 32 wq ..), grp: its epilogue group, slot: its
                # staging / amax slot; group g takes the 32-token chunks g, g + G, ...
                wq = warp_idx % 4
                grp = Int32(0)
                if cutlass.const_expr(EPI8):
                    if warp_idx >= EPI_G1:
                        grp = Int32(1)
                eslot = grp * 4 + wq
                n_grp = 2 if EPI8 else 1
                bar_grp = BAR_EPI + grp * (BAR_EPI2 - BAR_EPI)
                n = wq * 32 + lane                # accumulator lane = stored weight row within the CTA's 128 rows
                n32 = n & 31
                is_x1 = (lane & 15) >= 8
                jcol_local = Int32(16 * (n >> 5) + 2 * n32)
                if n32 >= 16:
                    jcol_local = Int32(16 * (n >> 5) + 2 * (n32 - 16) + 1)
                hcol_local = Int32(32 * (n >> 5) + (n32 & 7) * 4 + (n32 >> 3))
                acc_buf = Int32(0)
                acc_phase = Int32(0)
                ts = Int32(0)
                tph = Int32(0)
                go = Int32(1)
                _ik_push("epi_main")
                while go == 1:
                    if cutlass.const_expr(V4_LIGHT):
                        ptx_mbar_wait_cta(Int32((tfull_mbar + ts).toint()), tph)
                    else:
                        ptx_mbar_wait_cluster(Int32((tfull_mbar + ts).toint()), tph)
                    t = tile_ids[ts]
                    if cutlass.const_expr(V4_SCHED):
                        meta = tile_meta[ts]
                    cute.arch.sync_warp()
                    if lane == 0:
                        if is_leader:
                            cute.arch.mbarrier_arrive(tempty_mbar + ts)
                        else:
                            if cutlass.const_expr(V4_LIGHT):
                                ptx_mbar_arrive_remote(tempty_leader + ts * 8)
                            else:
                                ptx_mbar_arrive_cluster(tempty_leader + ts * 8)
                    ts = ts + 1
                    if ts == TRING:
                        ts = Int32(0)
                        tph = tph ^ 1
                    if t >= T_all:
                        go = Int32(0)
                    else:
                        if cutlass.const_expr(V4_SCHED):
                            is_p2, e, rp, chunk, nrow = self.unpack_meta(meta)
                        else:
                            is_p2, e, rp, chunk = self.decode_tile(t, n_act, prefix1, prefix2, act_list, chunksE,
                                                                   lane)
                            nrow = cntE[e] - chunk * CH
                            if nrow > CH:
                                nrow = Int32(CH)
                        rowtile = 2 * rp + cta_v      # this CTA's 128-row tile in v2's numbering
                        nchunk32 = (nrow + 31) >> 5
                        _ik_push("epi_await")
                        cute.arch.mbarrier_wait(acc_full_mbar + acc_buf, acc_phase)
                        _ik_pop()
                        ptx_tcgen05_fence_after()
                        _ik_push("epi_tile", t)
                        acc_stage_ptr = acc_tmem_ptr + acc_buf * CH
                        if is_p2:
                            # ---------------- GEMM2: BF16 y rows (compact pair index base(e) + slot)
                            p0 = baseE[e] + chunk * CH
                            # (transpose stage: 16 tokens x 32 rows per warp, two halves per 32-token chunk; EPI8:
                            # BF16 values, 34-half rows)
                            if cutlass.const_expr(EPI8):
                                stg = Int32(storage.ystage.data_ptr().toint()) + eslot * EPI_STG
                            else:
                                stg = Int32(storage.ystage.data_ptr().toint()) + warp_idx * (16 * 33 * 4)
                            tok_base = Int64(tok_ptr.toint())
                            lat_base = Int64(out_ptr.toint())
                            for cc in cutlass.range(grp, nchunk32, n_grp, unroll=1):
                                col = cc * 32
                                if cutlass.const_expr(ATOMIC_FIN):
                                    # lane l < 16: the pairs (bf16 weight << 16 | token) of tokens col + l, col + 16 + l
                                    pw0 = Int32(0)
                                    pw1 = Int32(0)
                                    if lane < 16:
                                        if col + lane < nrow:
                                            pw0 = ptx_ld_global_nc_b32(
                                                tok_base + Int64(e * CAP + chunk * CH + col + lane) * 4)
                                        if col + 16 + lane < nrow:
                                            pw1 = ptx_ld_global_nc_b32(
                                                tok_base + Int64(e * CAP + chunk * CH + col + 16 + lane) * 4)
                                t_ptr = acc_stage_ptr + cute.assume(((wq * 32) << 16) + col, divby=16)
                                tmem_t = cute.make_tensor(t_ptr, cute.make_layout((((32, 32), 1),),
                                                                                  stride=(((1 << 16, 1), 0),)))
                                r_acc = cute.make_rmem_tensor(cute.make_layout((((32,), 1),), stride=(((1,), 0),)).shape,
                                                              self.acc_dtype)
                                cute.copy(atom_t2r, tmem_t, r_acc)
                                cute.arch.fence_view_async_tmem_load()
                                hl = hcol_local & 31
                                for hh in cutlass.range_constexpr(2):
                                    for i in cutlass.range_constexpr(16):
                                        if cutlass.const_expr(EPI8):
                                            ptx_st_shared_b16(stg + (i * 34 + hl) * 2, ptx_bf16_bits(r_acc[16 * hh + i]))
                                        else:
                                            ptx_st_shared_f32(stg + (i * 33 + hl) * 4, r_acc[16 * hh + i])
                                    cute.arch.sync_warp()
                                    tok = col + 16 * hh + lane
                                    if lane < 16:
                                        if tok < nrow:
                                            if cutlass.const_expr(ATOMIC_FIN):
                                                # latent[token, cols] += bf16(w * bf16(y))
                                                pw = pw0 if hh == 0 else pw1
                                                wv = ptx_f32_p((pw >> 16) << 16)
                                                la = lat_base + (Int64(pw & 0xFFFF) * HIDDEN + rowtile * 128
                                                                 + wq * 32) * 2
                                                wds = []
                                                for q in cutlass.range_constexpr(16):
                                                    if cutlass.const_expr(EPI8):
                                                        yw = ptx_ld_shared_b32(stg + (lane * 34 + 2 * q) * 2)
                                                        wds.append(_pk(wv * ptx_f32_p(yw << 16),
                                                                       wv * ptx_f32_p(yw & 0xFFFF0000)))
                                                    else:
                                                        wds.append(_pk(
                                                            wv * ptx_bf16_round_p(
                                                                ptx_ld_shared_f32(stg + (lane * 33 + 2 * q) * 4)),
                                                            wv * ptx_bf16_round_p(
                                                                ptx_ld_shared_f32(stg + (lane * 33 + 2 * q + 1) * 4))))
                                                for v4 in cutlass.range_constexpr(4):
                                                    ptx_red_add_v4_bf16x2(la + 16 * v4, wds[4 * v4], wds[4 * v4 + 1],
                                                                          wds[4 * v4 + 2], wds[4 * v4 + 3])
                                            else:
                                                ya = y_base + (Int64(p0 + tok) * HIDDEN + rowtile * 128
                                                               + wq * 32) * 2
                                                wds = []
                                                for q in cutlass.range_constexpr(16):
                                                    wds.append(ptx_pack_bf16x2(
                                                        ptx_ld_shared_f32(stg + (lane * 33 + 2 * q) * 4),
                                                        ptx_ld_shared_f32(stg + (lane * 33 + 2 * q + 1) * 4)))
                                                for v4 in cutlass.range_constexpr(4):
                                                    ptx_st_global_v4_u32(ya + 16 * v4, wds[4 * v4], wds[4 * v4 + 1],
                                                                         wds[4 * v4 + 2], wds[4 * v4 + 3])
                                    cute.arch.sync_warp()
                        else:
                            # ---------------- GEMM1: SiTU -> MXFP8 requant -> act2 (chunk-aligned rows) + scale blocks
                            alpha = cute.arch.load(alpha_ptr + e, Float32)
                            beta = cute.arch.load(beta_ptr + e, Float32)
                            inv_alpha = Float32(1.0) / alpha
                            inv_beta = Float32(1.0) / beta
                            sfg = rowtile * 2 + (wq >> 1)
                            arow0 = (cbaseE[e] + chunk) * CH
                            # act2 scales: chunk C's rows in SFB_BLK canonical 128-row blocks per K-block (sfb2)
                            sf_blk = (a2sf_base + Int64((cbaseE[e] + chunk) * SFB_BLK * NKB2 + (sfg >> 2)) * 512
                                      + (sfg & 3))
                            # lane-split SiTU: x1 lanes (gate rows) evaluate 4 tanh(g / 4) sigmoid(g), x0 lanes (up rows)
                            # 25 tanh(u / 25): two tanh per lane and token, no divergence
                            c1 = beta
                            s1 = inv_beta
                            if is_x1:
                                c1 = alpha
                                s1 = inv_alpha
                            ccol = jcol_local - 16 * wq
                            if cutlass.const_expr(EPI8):
                                stg = Int32(storage.ystage.data_ptr().toint()) + eslot * EPI_STG
                            else:
                                stg = Int32(storage.ystage.data_ptr().toint()) + warp_idx * (32 * 16)
                            for cc in cutlass.range(grp, nchunk32, n_grp, unroll=1):
                                col = cc * 32
                                t_ptr = acc_stage_ptr + cute.assume(((wq * 32) << 16) + col, divby=16)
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
                                amax_x[eslot * 32 + lane] = ptx_f32_p(my_am)
                                cute.arch.barrier(barrier_id=bar_grp, number_of_threads=128)
                                # lane l computes token l's scale once; the quantization loop broadcasts it
                                amg = cute.arch.fmax(amax_x[eslot * 32 + lane], amax_x[(eslot ^ 1) * 32 + lane])
                                # OCP MX (trtllm-gen): shared exponent = floor(log2(amax)) - emax(e4m3)
                                sf_byte = (ptx_bits_p(amg) >> 23) - Int32(8)
                                if sf_byte < 0:
                                    sf_byte = Int32(0)
                                inv_scale = ptx_f32_p((Int32(254) - sf_byte) << 23)
                                for i in cutlass.range_constexpr(32):
                                    q = ptx_e4m3_p(h[i] * cute.arch.shuffle_sync(inv_scale, i))
                                    if not is_x1:
                                        ptx_st_shared_u8(stg + i * 16 + ccol, q)
                                cute.arch.sync_warp()
                                tk1 = col + lane
                                if tk1 < nrow:
                                    w4 = ptx_ld_shared_v4_b32(stg + lane * 16)
                                    ptx_st_global_v4_u32(act2_base + Int64(arow0 + tk1) * INTER + rowtile * 64
                                                         + wq * 16, w4[0], w4[1], w4[2], w4[3])
                                    if (wq & 1) == 0:
                                        ptx_st_global_u8(sf_blk + Int64(tk1 >> 7) * (NKB2 * 512) + (tk1 & 31) * 16
                                                         + ((tk1 >> 5) & 3) * 4, sf_byte)
                                cute.arch.barrier(barrier_id=bar_grp, number_of_threads=128)
                        # release the accumulator buffer (the leader's acc_empty counts both CTAs' epilogue warps)
                        ptx_tcgen05_fence_before()
                        cute.arch.sync_warp()
                        if lane == 0:
                            if is_leader:
                                cute.arch.mbarrier_arrive(acc_empty_mbar + acc_buf)
                            else:
                                if cutlass.const_expr(V4_LIGHT):
                                    ptx_mbar_arrive_remote(acc_empty_leader + acc_buf * 8)
                                else:
                                    ptx_mbar_arrive_cluster(acc_empty_leader + acc_buf * 8)
                        acc_buf = acc_buf ^ 1
                        if acc_buf == 0:
                            acc_phase = acc_phase ^ 1
                        _ik_pop()  # epi_tile
                        if not is_p2:
                            # publish this CTA's 128 rows of the GEMM1 tile (act2 rows + scales before the counter;
                            # EPI8: after both groups' chunks)
                            if cutlass.const_expr(EPI8):
                                cute.arch.barrier(barrier_id=BAR_EPI_ALL, number_of_threads=256)
                            else:
                                cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)
                            if tidx == 0:
                                # (barrier + cumulative release: no separate fence, see k3m_moe)
                                ptx_red_release_add(ctl_base + Int64(e) * 4, Int32(1))
                _ik_pop()  # epi_main

            # ============================================================ grid barrier
            _ik_push("gridbar")
            cute.arch.sync_threads()
            if tidx == 0 and not ATOMIC_FIN:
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
                        ptx_st_release_u32(ctl_base + CTL_DONE * 4, (gen + 1) << 16)
                    else:
                        v = ptx_ld_acquire_u32(ctl_base + CTL_DONE * 4)
                        while (v >> 16) == gen:
                            ptx_nanosleep(Int32(32))
                            v = ptx_ld_acquire_u32(ctl_base + CTL_DONE * 4)
                    ptx_fence_acq_rel_gpu()
            cute.arch.sync_threads()
            _ik_pop()  # gridbar
            # every read of the per-call counters happened before the barrier: CTA 0 resets them for the next call
            # (in auto mode only when this call was ours: otherwise the v2 kernel already did)
            if bidx == 0 and not ATOMIC_FIN:
                if tidx < NUM_LOCAL:
                    cute.arch.store(ctl_ptr + tidx, Int32(0))
                    cute.arch.store(cnt_ptr + tidx, Int32(0))
                if tidx == NUM_LOCAL:
                    cute.arch.store(ctl_ptr + CTL_TILE, Int32(0))
                if tidx == NUM_LOCAL + 1:
                    cute.arch.store(ctl_ptr + CTL_V4, Int32(0))
                if tidx == NUM_LOCAL + 2:
                    cute.arch.store(ctl_ptr + CTL_TILE_V2, Int32(0))    # the 1-CTA kernel's counter (deferred call)

            # ============================================================ finalize (as v2)
            _ik_push("finalize")
            n_fin = n_tok
            if cutlass.const_expr(ATOMIC_FIN):
                n_fin = Int32(0)               # (the GEMM2 epilogues added the weighted rows into latent)
            ptx_griddep_launch()
            ptx_fence_proxy_async_global()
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
            if warp_idx < 5:
                slot = Int32(0)
                ph = Int32(0)
                for tk in cutlass.range(Int32(bidx), n_fin, G, unroll=1):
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
            # TMEM: both CTAs free together (the allocator's 2-CTA dealloc handshake)
            tmem.relinquish_alloc_permit()
            cute.arch.sync_threads()
            tmem.free(acc_tmem_ptr)

    # ---------------------------------------------------------------- helpers
    @cute.jit
    def nsel(self, nrow):
        n_sel = Int32(0)
        for i in cutlass.range_constexpr(1, len(N_LIST)):
            if nrow > N_LIST[i - 1]:
                n_sel = Int32(i)
        return n_sel

    @cute.jit
    def decode_tile(self, t, n_act, prefix1, prefix2, act_list, chunks, lane):
        """Pair tile index -> (is_gemm2, expert id, 256-row pair tile, token chunk): all GEMM1 tiles (prefix1)
        then all GEMM2 tiles (prefix2)."""
        T1 = prefix1[n_act]
        is_p2 = t >= T1
        tt = t
        if is_p2:
            tt = t - T1
        a = Int32(0)
        if lane == 0:
            lo = Int32(0)
            hi = n_act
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
        rp = local // nch
        chunk = local - rp * nch
        return is_p2, e, rp, chunk

    @cute.jit
    def unpack_meta(self, meta):
        """V4_SCHED: the scheduler's packed tile metadata -> (is_gemm2, expert, pair row tile, chunk, rows)."""
        e = meta & 127
        rp = (meta >> 7) & 31
        chunk = (meta >> 12) & 3
        nrow = (meta >> 14) & 255
        is_p2 = ((meta >> 22) & 1) != 0
        return is_p2, e, rp, chunk, nrow

    def s2t_partition(self, sSF, tSF):
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        copy_atom_s2t = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.TWO), self.sf_dtype)
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_compact_s2t_)
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t
