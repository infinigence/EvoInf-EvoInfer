"""One persistent fused kernel per call:
  prologue : every CTA redundantly scans the packed top-k ids and builds the
             expert-sorted pair list (deterministic, identical in every CTA);
  phase 1  : GEMM1 tiles (expert, 128 gate/up rows, <=128 token chunk) with a
             swap-AB tcgen05 kind::mxf8f6f4 MMA: A = mxfp4 weights (TMA, unpacked
             into 8-bit smem containers), B = gathered mxfp8 token rows (cp.async);
             epilogue applies SiTU and re-quantizes to mxfp8 (e4m3 + ue8m0 / 32);
  phase 2  : GEMM2 tiles (expert, 128 hidden rows, token chunk); a per-expert
             done counter gates them on the expert's GEMM1 tiles; epilogue writes
             fp32 partial rows;
  finalize : grid barrier, then each token row is reduced with its routing
             weights (exact zeros for tokens without a local expert).
"""
from __future__ import annotations

import torch

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import Boolean, Float32, Int32, Int64, T, dsl_user_op
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm

# --------------------------------------------------------------------------------------
# Model / parallelism constants (K3 at tp8/dcp8/ep8)
# --------------------------------------------------------------------------------------
HIDDEN = 3584
INTER = 3072
NUM_EXPERTS = 896
NUM_LOCAL = 112
TOPK = 16
G1_OUT = 2 * INTER  # 6144 stored gate/up rows
KB = 128  # K elements per pipeline stage
NKB1 = HIDDEN // KB  # 28
NKB2 = INTER // KB  # 24
RT1 = G1_OUT // 128  # 48 weight row tiles per expert (gemm1)
RT2 = HIDDEN // 128  # 28 weight row tiles per expert (gemm2)
import os as _os
# Verify routes are very thin (most experts receive only a few rows).  A 16-row
# atom avoids doing a half-empty 32-column MMA while keeping the same
# single-CTA shared-memory budget.  Keep the override for profiling.
N_PASS = int(_os.environ.get("K3_NPASS", 16))  # tokens per tile (MMA N)
STAGES = int(_os.environ.get("K3_STAGES", 9))
# The direct TMA stream already has enough in-flight traffic on sm103.  Extra
# per-stage L2 prefetch requests contend with the bulk copies, so keep them as
# an opt-in profiling knob rather than issuing them on the production path.
PREFETCH_L2 = bool(int(_os.environ.get("K3_PREFETCH", 0)))
IKET = bool(int(_os.environ.get("K3_IKET", 0)))  # in-kernel event tracing (dev profiling only)
EPI_N16 = bool(int(_os.environ.get("K3_EPI_N16", 1)))
TRIM_GEMM2_SF = bool(int(_os.environ.get("K3_TRIM_GEMM2_SF", 1)))
GAT_FENCE = bool(int(_os.environ.get("K3_GAT_FENCE", 0)))  # producer-side fence.proxy.async in the gather warp (consumer fence suffices)
MMA_FENCE = bool(int(_os.environ.get("K3_MMA_FENCE", 1)))  # consumer-side fence.proxy.async in the MMA warp
if IKET:
    import cutlass.cute.experimental.iket as iket
# Select a narrower MMA atom for the short per-expert row lists that dominate
# speculative verify.  Set K3_VARN=0 to force the fixed N_PASS atom.
VAR_N = bool(int(_os.environ.get("K3_VARN", 0)))
FAST_DECODE = bool(int(_os.environ.get("K3_FAST_DECODE", 1)))  # pick the MMA N per tile from its row count
N_LIST = ([n for n in (16, 32, 64, 128) if n < N_PASS] + [N_PASS]) if VAR_N else [N_PASS]
assert N_PASS % 16 == 0 and 16 <= N_PASS <= 256 and len(N_LIST) <= 4
MAX_TOKENS = 384
P_MAX = MAX_TOKENS * TOPK  # upper bound on local pairs
SF1_PER_EXPERT = G1_OUT * (HIDDEN // 32)  # 688128 bytes
SF2_PER_EXPERT = HIDDEN * (INTER // 32)  # 344064 bytes
SFB1_ROW = HIDDEN // 32  # 112 scale bytes per token row (gemm1 B)
SFB2_ROW = INTER // 32  # 96
NUM_THREADS = 224  # 7 warps: 0-3 epilogue, 4 mma, 5 tma, 6 gather
NUM_WARPS_SCAN = 6  # warps 0-4 and 6 do the scan passes (the TMA warp starts streaming early)
CH_MAX = (P_MAX // 32 + NUM_WARPS_SCAN - 1) // NUM_WARPS_SCAN  # 32-pair chunks per scan warp (27)
SF_ROW_BYTES = 112  # staged token-scale row (gemm1 needs 112 bytes, gemm2 96)
BAR_EPI = 1
BAR_SCAN = 2
CNT_GRID = 120  # counters[120] grid barrier word; counters[0:112] gemm1 tiles done


def _ik_push(name, payload=None):
    if IKET:
        iket.range_push(name, payload)


def _ik_pop():
    if IKET:
        iket.range_pop()


# --------------------------------------------------------------------------------------
# Inline PTX helpers
# --------------------------------------------------------------------------------------
def _asm(res, ops, s, cons, *, loc=None, ip=None):
    return llvm.inline_asm(res, ops, s, cons, has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


def _i32(v, loc, ip):
    return Int32(v).ir_value(loc=loc, ip=ip)


def _i64(v, loc, ip):
    return Int64(v).ir_value(loc=loc, ip=ip)


def _f32(v, loc, ip):
    return Float32(v).ir_value(loc=loc, ip=ip)


@dsl_user_op
def ptx_cp_async_16(dst_smem, src_gmem, *, loc=None, ip=None):
    _asm(None, [_i32(dst_smem, loc, ip), _i64(src_gmem, loc, ip)],
         "cp.async.cg.shared.global [$0], [$1], 16;", "r,l", loc=loc, ip=ip)


@dsl_user_op
def ptx_cp_async_16_if(dst_smem, src_gmem, cond, *, loc=None, ip=None):
    """cp.async of 16 bytes predicated on cond > 0 (no divergent branch)."""
    _asm(None, [_i32(dst_smem, loc, ip), _i64(src_gmem, loc, ip), _i32(cond, loc, ip)],
         "{\n\t.reg .pred p;\n\tsetp.gt.s32 p, $2, 0;\n\t@p cp.async.cg.shared.global [$0], [$1], 16;\n\t}",
         "r,l,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_cp_async_mbar_arrive(mbar_smem, *, loc=None, ip=None):
    _asm(None, [_i32(mbar_smem, loc, ip)], "cp.async.mbarrier.arrive.shared::cta.b64 [$0];", "r", loc=loc, ip=ip)


@dsl_user_op
def ptx_bulk_g2s(dst_smem, src_gmem, nbytes, mbar_smem, *, loc=None, ip=None):
    _asm(None, [_i32(dst_smem, loc, ip), _i64(src_gmem, loc, ip), _i32(nbytes, loc, ip), _i32(mbar_smem, loc, ip)],
         "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
         "r,l,r,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_prefetch_l2(src_gmem, nbytes, *, loc=None, ip=None):
    """cp.async.bulk.prefetch.L2: pull a contiguous global range into L2 (no smem needed)."""
    _asm(None, [_i64(src_gmem, loc, ip), _i32(nbytes, loc, ip)],
         "cp.async.bulk.prefetch.L2.global [$0], $1;", "l,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_fence_proxy_async_shared(*, loc=None, ip=None):
    _asm(None, [], "fence.proxy.async.shared::cta;", "", loc=loc, ip=ip)


@dsl_user_op
def ptx_fence_proxy_async_global(*, loc=None, ip=None):
    _asm(None, [], "fence.proxy.async.global;", "", loc=loc, ip=ip)


@dsl_user_op
def ptx_fence_acq_rel_gpu(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.gpu;", "", loc=loc, ip=ip)


@dsl_user_op
def ptx_tcgen05_fence_after(*, loc=None, ip=None):
    _asm(None, [], "tcgen05.fence::after_thread_sync;", "", loc=loc, ip=ip)


@dsl_user_op
def ptx_tcgen05_fence_before(*, loc=None, ip=None):
    _asm(None, [], "tcgen05.fence::before_thread_sync;", "", loc=loc, ip=ip)


@dsl_user_op
def ptx_red_release_add(addr, val, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i32(val, loc, ip)], "red.release.gpu.global.add.s32 [$0], $1;", "l,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_atom_add_acq_rel(addr, val, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_i64(addr, loc, ip), _i32(val, loc, ip)],
                      "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;", "=r,l,r", loc=loc, ip=ip))


@dsl_user_op
def ptx_ld_acquire_u32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_i64(addr, loc, ip)], "ld.acquire.gpu.global.u32 $0, [$1];", "=r,l", loc=loc, ip=ip))


@dsl_user_op
def ptx_ld_cg_u32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_i64(addr, loc, ip)], "ld.global.cg.u32 $0, [$1];", "=r,l", loc=loc, ip=ip))


@dsl_user_op
def ptx_st_release_u32(addr, val, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i32(val, loc, ip)], "st.release.gpu.global.u32 [$0], $1;", "l,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_st_global_u8(addr, val, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i32(val, loc, ip)], "st.global.b8 [$0], $1;", "l,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_st_global_f32(addr, val, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _f32(val, loc, ip)], "st.global.f32 [$0], $1;", "l,f", loc=loc, ip=ip)


@dsl_user_op
def ptx_st_shared_u32(addr, val, *, loc=None, ip=None):
    _asm(None, [_i32(addr, loc, ip), _i32(val, loc, ip)], "st.shared.u32 [$0], $1;", "r,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_ue8m0_from_f32(x, *, loc=None, ip=None) -> Int32:
    """Round-up (toward +inf) conversion fp32 -> UE8M0 byte (in low 8 bits)."""
    return Int32(_asm(T.i32(), [_f32(x, loc, ip)],
                      "{\n\t.reg .b16 t;\n\tcvt.rp.satfinite.ue8m0x2.f32 t, 0f00000000, $1;\n\tcvt.u32.u16 $0, t;\n\t}",
                      "=r,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_e4m3_from_f32(x, *, loc=None, ip=None) -> Int32:
    """RN saturating conversion fp32 -> E4M3 byte (in low 8 bits)."""
    return Int32(_asm(T.i32(), [_f32(x, loc, ip)],
                      "{\n\t.reg .b16 t;\n\tcvt.rn.satfinite.e4m3x2.f32 t, 0f00000000, $1;\n\tcvt.u32.u16 $0, t;\n\t}",
                      "=r,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_griddep_wait(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "", loc=loc, ip=ip)


@dsl_user_op
def ptx_nanosleep(ns, *, loc=None, ip=None):
    _asm(None, [_i32(ns, loc, ip)], "nanosleep.u32 $0;", "r", loc=loc, ip=ip)


@dsl_user_op
def ptx_tanh(x, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_f32(x, loc, ip)], "tanh.approx.f32 $0, $1;", "=f,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_f32_from_bits(b, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_i32(b, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def ptx_bits_from_f32(x, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_f32(x, loc, ip)], "mov.b32 $0, $1;", "=r,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_bf16_bits_to_f32(b, *, loc=None, ip=None) -> Float32:
    """Low 16 bits hold a bf16 value; return it as fp32 (shift into the high half)."""
    return Float32(_asm(T.f32(), [_i32(b, loc, ip)],
                        "{\n\t.reg .b32 t;\n\tshl.b32 t, $1, 16;\n\tmov.b32 $0, t;\n\t}", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def ptx_pack_bf16x2(lo, hi, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_f32(hi, loc, ip), _f32(lo, loc, ip)], "cvt.rn.bf16x2.f32 $0, $1, $2;", "=r,f,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_st_global_v4_u32(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip), _i32(c, loc, ip), _i32(d, loc, ip)],
         "st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_ld_global_v4_b32(addr, *, loc=None, ip=None):
    st = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
    r = _asm(st, [_i64(addr, loc, ip)], "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc=loc, ip=ip)
    return (
        Int32(llvm.extractvalue(T.i32(), r, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), r, [1], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), r, [2], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), r, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def ptx_st_shared_v4_b32(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(None, [_i32(addr, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip), _i32(c, loc, ip), _i32(d, loc, ip)],
         "st.shared.v4.b32 [$0], {$1, $2, $3, $4};", "r,r,r,r,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_ld_shared_u32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_i32(addr, loc, ip)], "ld.shared.u32 $0, [$1];", "=r,r", loc=loc, ip=ip))


@dsl_user_op
def ptx_ld_global_v4_f32(addr, *, loc=None, ip=None):
    st = ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>")
    r = _asm(st, [_i64(addr, loc, ip)], "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", loc=loc, ip=ip)
    return (
        Float32(llvm.extractvalue(T.f32(), r, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), r, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), r, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), r, [3], loc=loc, ip=ip)),
    )


# --------------------------------------------------------------------------------------
# The kernel
# --------------------------------------------------------------------------------------
class K3EpMoeKernel:
    def __init__(self):
        self.a_dtype = cutlass.Float4E2M1FN  # weights (MMA A operand)
        self.a_smem_dtype = cutlass.Uint8  # 8-bit containers in smem (kind::mxf8f6f4)
        self.b_dtype = cutlass.Float8E4M3FN  # activations (MMA B operand)
        self.sf_dtype = cutlass.Float8E8M0FNU
        self.sf_vec_size = 32
        self.acc_dtype = cutlass.Float32
        self.cta_group = tcgen05.CtaGroup.ONE
        self.mma_tiler = (128, N_PASS, KB)
        self.num_tmem_cols = 512

    # ---------------------------------------------------------------- host side
    @cute.jit
    def __call__(
        self,
        topk_ptr: cute.Pointer,  # Int32 [N*16]
        hs_ptr: cute.Pointer,  # Uint8 [N*3584]
        hs_sf_ptr: cute.Pointer,  # Uint8 [N*112]
        w1_ptr: cute.Pointer,  # Float4E2M1FN [112*6144, 3584]
        w1_sf_ptr: cute.Pointer,  # Uint8 [112*688128]
        alpha_ptr: cute.Pointer,  # Float32 [112]
        beta_ptr: cute.Pointer,  # Float32 [112]
        w2_ptr: cute.Pointer,  # Float4E2M1FN [112*3584, 3072]
        w2_sf_ptr: cute.Pointer,  # Uint8 [112*344064]
        act2_ptr: cute.Pointer,  # Uint8 [P_MAX*3072]
        act2_sf_ptr: cute.Pointer,  # Uint8 [P_MAX*96]
        y_ptr: cute.Pointer,  # Float32 [P_MAX*3584]
        pos_ptr: cute.Pointer,  # Int32 [P_MAX]
        cnt_ptr: cute.Pointer,  # Int32 [128] counters
        out_ptr: cute.Pointer,  # Uint32 [N*3584/2] (bf16 pairs)
        num_tokens: Int32,
        expert_offset: Int32,
        grid_size: Int32,
        stream: cuda.CUstream,
    ):
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype,
            tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
            self.sf_dtype, self.sf_vec_size, self.cta_group, (128, N_PASS),
        )
        # one MMA atom per candidate N (same smem/TMEM layouts, different instruction N)
        mma_v = self._mma_variants(tiled_mma)
        w1_tensor = cute.make_tensor(w1_ptr, cute.make_ordered_layout((NUM_LOCAL * G1_OUT, HIDDEN, 1), order=(1, 0, 2)))
        w2_tensor = cute.make_tensor(w2_ptr, cute.make_ordered_layout((NUM_LOCAL * HIDDEN, INTER, 1), order=(1, 0, 2)))

        a_smem_layout_staged = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_smem_dtype, STAGES)
        b_smem_layout_staged = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, STAGES)
        sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(tiled_mma, self.mma_tiler, self.sf_vec_size, STAGES)
        sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(tiled_mma, self.mma_tiler, self.sf_vec_size, STAGES)
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
        cluster_layout_vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))

        tma_atom_w1, tma_tensor_w1 = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(), w1_tensor, a_smem_layout, self.mma_tiler, tiled_mma,
            cluster_layout_vmnk.shape, internal_type=cutlass.Uint8,
        )
        tma_atom_w2, tma_tensor_w2 = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(), w2_tensor, a_smem_layout, self.mma_tiler, tiled_mma,
            cluster_layout_vmnk.shape, internal_type=cutlass.Uint8,
        )
        self.a_stage_bytes = cute.size_in_bytes(self.a_smem_dtype, a_smem_layout)
        self.b_stage_bytes = cute.size_in_bytes(self.b_dtype, cute.slice_(b_smem_layout_staged, (None, None, None, 0)))
        self.sf_stage_bytes = 512
        # The MXF4 TMA atom unpacks each 4-bit value into an 8-bit shared
        # memory container, so the shared-memory layout is twice the size of
        # the packed global transfer.  mbarrier.expect_tx counts bytes moved
        # over the copy engines, hence use the packed A payload here and add
        # the 512-byte scale bulk copy.
        self.tma_tx_bytes = self.a_stage_bytes - (128 * 128 // 2) + self.sf_stage_bytes

        @cute.struct
        class SharedStorage:
            full_mbar: cute.struct.MemRange[cutlass.Int64, STAGES]
            empty_mbar: cute.struct.MemRange[cutlass.Int64, STAGES]
            acc_full_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            acc_empty_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_holding_buf: cutlass.Int32
            misc: cute.struct.MemRange[cutlass.Int32, 8]  # n_act, T1, T2
            cnt: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL]
            base: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL]
            chunks: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL]
            act_list: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL]
            prefix1: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL + 1]
            prefix2: cute.struct.MemRange[cutlass.Int32, NUM_LOCAL + 1]
            cur: cute.struct.MemRange[cutlass.Int32, NUM_WARPS_SCAN * NUM_LOCAL]
            amax_x: cute.struct.MemRange[cutlass.Float32, 4 * 32]
            pair_token: cute.struct.MemRange[cutlass.Int16, P_MAX]
            # scratch: per-warp scan counters (prologue only) aliased with the staged token scales
            # (gather main loop only)
            scratch: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, max(NUM_WARPS_SCAN * NUM_LOCAL * 4, N_PASS * SF_ROW_BYTES)], 16]
            sA: cute.struct.Align[cute.struct.MemRange[self.a_smem_dtype, cute.cosize(a_smem_layout_staged.outer)], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(b_smem_layout_staged.outer)], 1024]
            sSFA: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfa_smem_layout_staged)], 1024]
            sSFB: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfb_smem_layout_staged)], 1024]

        self.shared_storage = SharedStorage

        self.kernel(
            tiled_mma, mma_v[0], mma_v[1], mma_v[2], mma_v[3],
            tma_atom_w1, tma_tensor_w1, tma_atom_w2, tma_tensor_w2,
            a_smem_layout_staged, b_smem_layout_staged, sfa_smem_layout_staged, sfb_smem_layout_staged,
            topk_ptr, hs_ptr, hs_sf_ptr, w1_ptr, w1_sf_ptr, alpha_ptr, beta_ptr, w2_ptr, w2_sf_ptr,
            act2_ptr, act2_sf_ptr, y_ptr, pos_ptr, cnt_ptr, out_ptr,
            num_tokens, expert_offset,
        ).launch(grid=[grid_size, 1, 1], block=[NUM_THREADS, 1, 1], stream=stream, min_blocks_per_mp=1,
                 use_pdl=True)

    # plain-Python helpers (static control flow only; called at trace time)
    def _mma_variants(self, tiled_mma):
        out = []
        for n in N_LIST:
            if n == N_PASS:
                out.append(tiled_mma)
            else:
                out.append(sm100_utils.make_blockscaled_trivial_tiled_mma(
                    self.a_dtype, self.b_dtype,
                    tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
                    self.sf_dtype, self.sf_vec_size, self.cta_group, (128, n),
                ))
        while len(out) < 4:
            out.append(out[-1])
        return out

    def _sB_view(self, i, sB, storage, b_smem_layout_staged):
        """B smem view for MMA-N variant i: the first n rows of every stage (same swizzle)."""
        n = N_LIST[min(i, len(N_LIST) - 1)]
        if n == N_PASS:
            return sB
        outer_n = cute.make_layout(((n, 32), 1, 4, STAGES), stride=((128, 1), 0, 32, self.b_stage_bytes))
        return storage.sB.get_tensor(outer_n, swizzle=b_smem_layout_staged.inner)

    def _acc_view(self, i, acc_tmem_ptr):
        """Accumulator view for MMA-N variant i: 128 lanes x n columns, both buffers at the
        same TMEM columns as the full-width accumulator."""
        n = N_LIST[min(i, len(N_LIST) - 1)]
        return cute.make_tensor(acc_tmem_ptr, cute.make_layout(((128, n), 1, 1, 2), stride=((1 << 16, 1), 0, 0, N_PASS)))

    # ---------------------------------------------------------------- device side
    @cute.kernel
    def kernel(
        self, tiled_mma, mma_v0, mma_v1, mma_v2, mma_v3, tma_atom_w1, mW1, tma_atom_w2, mW2,
        a_smem_layout_staged, b_smem_layout_staged, sfa_smem_layout_staged, sfb_smem_layout_staged,
        topk_ptr, hs_ptr, hs_sf_ptr, w1_ptr, w1_sf_ptr, alpha_ptr, beta_ptr, w2_ptr, w2_sf_ptr,
        act2_ptr, act2_sf_ptr, y_ptr, pos_ptr, cnt_ptr, out_ptr,
        num_tokens: Int32, expert_offset: Int32,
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
        tmem_holding_buf = storage.tmem_holding_buf.ptr
        misc = storage.misc.get_tensor(cute.make_layout(8))
        cnt = storage.cnt.get_tensor(cute.make_layout(NUM_LOCAL))
        base = storage.base.get_tensor(cute.make_layout(NUM_LOCAL))
        chunks = storage.chunks.get_tensor(cute.make_layout(NUM_LOCAL))
        act_list = storage.act_list.get_tensor(cute.make_layout(NUM_LOCAL))
        prefix1 = storage.prefix1.get_tensor(cute.make_layout(NUM_LOCAL + 1))
        prefix2 = storage.prefix2.get_tensor(cute.make_layout(NUM_LOCAL + 1))
        cntw = cute.make_tensor(cute.recast_ptr(storage.scratch.data_ptr(), dtype=Int32), cute.make_layout(NUM_WARPS_SCAN * NUM_LOCAL))
        cur = storage.cur.get_tensor(cute.make_layout(NUM_WARPS_SCAN * NUM_LOCAL))
        amax_x = storage.amax_x.get_tensor(cute.make_layout(4 * 32))
        pair_token = storage.pair_token.get_tensor(cute.make_layout(P_MAX))
        sfst_base = Int32(storage.scratch.data_ptr().toint())  # aliases cntw (dead after the scan)

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        sB_base = Int32(storage.sB.data_ptr().toint())
        sSFA_base = Int32(storage.sSFA.data_ptr().toint())
        sSFB_base = Int32(storage.sSFB.data_ptr().toint())

        topk = cute.make_tensor(topk_ptr, cute.make_layout(P_MAX))
        pos_g = cute.make_tensor(pos_ptr, cute.make_layout(P_MAX))
        alpha_t = cute.make_tensor(alpha_ptr, cute.make_layout(NUM_LOCAL))
        beta_t = cute.make_tensor(beta_ptr, cute.make_layout(NUM_LOCAL))
        npairs = num_tokens * TOPK

        # ------------------------------------------------------------ barrier init
        if warp_idx == 5:
            cpasync.prefetch_descriptor(tma_atom_w1)
            cpasync.prefetch_descriptor(tma_atom_w2)
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(STAGES):
                    cute.arch.mbarrier_init(full_mbar + s, 2)  # tma warp + gather warp elected arrivals
                    cute.arch.mbarrier_init(empty_mbar + s, 1)  # tcgen05.commit
                for s in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(acc_full_mbar + s, 1)  # tcgen05.commit
                    cute.arch.mbarrier_init(acc_empty_mbar + s, 4)  # one lane per epilogue warp
            cute.arch.mbarrier_init_fence()
        if warp_idx == 0:
            cute.arch.alloc_tmem(self.num_tmem_cols, tmem_holding_buf)
        for i in cutlass.range(tidx, NUM_WARPS_SCAN * NUM_LOCAL, NUM_THREADS):
            cntw[i] = Int32(0)
        # programmatic dependent launch: everything above overlaps the router kernel; its outputs are read below
        ptx_griddep_wait()
        cute.arch.sync_threads()
        _ik_push("lifetime")
        _ik_push("scan_a")

        # ------------------------------------------------------------ routing scan, pass 1 (counts)
        is_scan = Int32(1)
        if warp_idx == 5:
            is_scan = Int32(0)
        sw = Int32(warp_idx)
        if warp_idx == 6:
            sw = Int32(5)
        nchunk_total = (npairs + 31) >> 5
        chunks_per_warp = (nchunk_total + NUM_WARPS_SCAN - 1) // NUM_WARPS_SCAN
        lanemask_lt = (Int32(1) << lane) - 1
        c0 = sw * chunks_per_warp
        c1 = c0 + chunks_per_warp
        if c1 > nchunk_total:
            c1 = nchunk_total
        if is_scan == 1:
            # all of this warp's chunks are loaded up front (one memory latency, not one per chunk)
            vals = self.scan_load(topk, c0, c1, npairs, lane)
            for c in cutlass.range_constexpr(CH_MAX):
                if c0 + c < c1:
                    v = vals[c]
                    e = (v >> 16) - expert_offset
                    if e < 0:
                        e = Int32(-1)
                    if e >= NUM_LOCAL:
                        e = Int32(-1)
                    m = Int32(cute.arch.match_sync(0xFFFFFFFF, e))
                    if e >= 0:
                        rank = Int32(cute.arch.popc(m & lanemask_lt))
                        if rank == 0:
                            idx = sw * NUM_LOCAL + e
                            cntw[idx] = cntw[idx] + Int32(cute.arch.popc(m))
        cute.arch.sync_threads()

        # per-expert totals and per-warp offsets (thread e handles expert e)
        if tidx < NUM_LOCAL:
            tot = Int32(0)
            for w in cutlass.range_constexpr(NUM_WARPS_SCAN):
                c = cntw[w * NUM_LOCAL + tidx]
                cur[w * NUM_LOCAL + tidx] = tot
                tot = tot + c
            cnt[tidx] = tot
        cute.arch.sync_threads()

        # warp 0: exclusive scans over experts -> base, active list, tile prefixes
        if warp_idx == 0:
            run_base = Int32(0)
            run_act = Int32(0)
            run_t1 = Int32(0)
            run_t2 = Int32(0)
            for r in cutlass.range_constexpr((NUM_LOCAL + 31) // 32):
                e = r * 32 + lane
                c = Int32(0)
                if e < NUM_LOCAL:
                    c = cnt[e]
                act = Int32(0)
                if c > 0:
                    act = Int32(1)
                nch = (c + N_PASS - 1) // N_PASS
                t1 = nch * RT1
                t2 = nch * RT2
                sc = c
                sa = act
                s1 = t1
                s2 = t2
                for off in cutlass.range_constexpr(5):
                    d = 1 << off
                    vc = cute.arch.shuffle_sync_up(sc, d, mask_and_clamp=0)
                    va = cute.arch.shuffle_sync_up(sa, d, mask_and_clamp=0)
                    v1 = cute.arch.shuffle_sync_up(s1, d, mask_and_clamp=0)
                    v2 = cute.arch.shuffle_sync_up(s2, d, mask_and_clamp=0)
                    if lane >= d:
                        sc = sc + vc
                        sa = sa + va
                        s1 = s1 + v1
                        s2 = s2 + v2
                if e < NUM_LOCAL:
                    base[e] = run_base + sc - c
                    chunks[e] = nch
                    if c > 0:
                        a = run_act + sa - 1
                        act_list[a] = e
                        prefix1[a] = run_t1 + s1 - t1
                        prefix2[a] = run_t2 + s2 - t2
                tot_c = cute.arch.shuffle_sync(sc, 31)
                tot_a = cute.arch.shuffle_sync(sa, 31)
                tot_1 = cute.arch.shuffle_sync(s1, 31)
                tot_2 = cute.arch.shuffle_sync(s2, 31)
                run_base = run_base + tot_c
                run_act = run_act + tot_a
                run_t1 = run_t1 + tot_1
                run_t2 = run_t2 + tot_2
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

        # absolute cursors for the placement pass
        if tidx < NUM_LOCAL:
            b0 = base[tidx]
            for w in cutlass.range_constexpr(NUM_WARPS_SCAN):
                cur[w * NUM_LOCAL + tidx] = cur[w * NUM_LOCAL + tidx] + b0
        cute.arch.sync_threads()
        _ik_pop()  # scan_a

        # ------------------------------------------------------------ TMEM accumulator view (all warps)
        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf)
        acc_shape = tiled_mma.partition_shape_C((128, N_PASS))
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))
        tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

        # ============================================================ TMA warp (weights + weight scales)
        if warp_idx == 5:
            gW1 = cute.local_tile(mW1, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
            gW2 = cute.local_tile(mW2, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
            thr_mma = tiled_mma.get_slice(0)
            tCgW1 = thr_mma.partition_A(gW1)
            tCgW2 = thr_mma.partition_A(gW2)
            one = cute.make_layout(1)
            tAsA1, tAgW1 = cpasync.tma_partition(tma_atom_w1, 0, one, cute.group_modes(sA, 0, 3), cute.group_modes(tCgW1, 0, 3))
            tAsA2, tAgW2 = cpasync.tma_partition(tma_atom_w2, 0, one, cute.group_modes(sA, 0, 3), cute.group_modes(tCgW2, 0, 3))
            w1_sf_base = Int64(w1_sf_ptr.toint())
            w2_sf_base = Int64(w2_sf_ptr.toint())
            w1_base = Int64(w1_ptr.toint())
            w2_base = Int64(w2_ptr.toint())
            stage = Int32(0)
            phase = Int32(1)  # producer starts by passing the empty barriers
            _ik_push("tma_main")
            t = Int32(bidx)
            # L2 prefetch of this CTA's whole first tile beyond the smem pipeline window: the
            # per-stage prefetch below only covers the *next* tile, and with few tiles (local_1)
            # the first tile is the entire kernel.
            if PREFETCH_L2:
                if t < T_all:
                    is_p2f, ef, rowtilef, chunkf = self.decode_tile(t, T1, n_act, prefix1, prefix2, act_list, chunks, lane)
                    nkb_f, w_src_f, sf_src_f = self.tile_src(is_p2f, ef, rowtilef, w1_base, w2_base, w1_sf_base, w2_sf_base)
                    if chunkf > 0:
                        nkb_f = Int32(0)
                    with cute.arch.elect_one():
                        for kb in cutlass.range(STAGES, nkb_f, 1, unroll=1):
                            ptx_prefetch_l2(w_src_f + Int64(kb) * 8192, Int32(8192))
                            ptx_prefetch_l2(sf_src_f + Int64(kb) * 512, Int32(512))
            while t < T_all:
                is_p2, e, rowtile, chunk = self.decode_tile(t, T1, n_act, prefix1, prefix2, act_list, chunks, lane)
                _ik_push("tma_tile", t)
                nkb = Int32(NKB1)
                blk = e * RT1 + rowtile
                sf_src = w1_sf_base + Int64(e) * SF1_PER_EXPERT + Int64(rowtile * NKB1) * 512
                if is_p2:
                    nkb = Int32(NKB2)
                    blk = e * RT2 + rowtile
                    sf_src = w2_sf_base + Int64(e) * SF2_PER_EXPERT + Int64(rowtile * NKB2) * 512
                # L2 prefetch of this CTA's next weight tile (contiguous 128 rows), paced one
                # 8 KB piece per stage so a whole tile of HBM traffic stays in flight.
                nkb_n = Int32(0)
                w_src_n = Int64(0)
                sf_src_n = Int64(0)
                if PREFETCH_L2:
                    tn = t + G
                    if tn < T_all:
                        is_p2n, en, rowtilen, chunkn = self.decode_tile(tn, T1, n_act, prefix1, prefix2, act_list, chunks, lane)
                        nkb_n, w_src_n, sf_src_n = self.tile_src(is_p2n, en, rowtilen, w1_base, w2_base, w1_sf_base, w2_sf_base)
                        if chunkn > 0:
                            nkb_n = Int32(0)  # same weights as the previous chunk: already in L2
                for kb in cutlass.range(nkb, unroll=1):
                    _ik_push("tma_ewait")
                    cute.arch.mbarrier_wait(empty_mbar + stage, phase)
                    _ik_pop()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + stage, self.tma_tx_bytes)
                    if is_p2:
                        cute.copy(tma_atom_w2, tAgW2[(None, blk, kb, 0)], tAsA2[(None, stage)], tma_bar_ptr=full_mbar + stage)
                    else:
                        cute.copy(tma_atom_w1, tAgW1[(None, blk, kb, 0)], tAsA1[(None, stage)], tma_bar_ptr=full_mbar + stage)
                    with cute.arch.elect_one():
                        ptx_bulk_g2s(sSFA_base + stage * 512, sf_src + Int64(kb) * 512, Int32(512),
                                     Int32((full_mbar + stage).toint()))
                        if kb < nkb_n:
                            ptx_prefetch_l2(w_src_n + Int64(kb) * 8192, Int32(8192))
                            ptx_prefetch_l2(sf_src_n + Int64(kb) * 512, Int32(512))
                    stage = stage + 1
                    if stage == STAGES:
                        stage = Int32(0)
                        phase = phase ^ 1
                _ik_pop()  # tma_tile
                t = t + G
            _ik_pop()  # tma_main

        # ------------------------------------------------------------ routing scan, pass 2 (placement)
        if is_scan == 1:
            _ik_push("scan_b")
            vals2 = self.scan_load(topk, c0, c1, npairs, lane)
            for c in cutlass.range_constexpr(CH_MAX):
                if c0 + c < c1:
                    i = (c0 + c) * 32 + lane
                    v = vals2[c]
                    e = (v >> 16) - expert_offset
                    if e < 0:
                        e = Int32(-1)
                    if e >= NUM_LOCAL:
                        e = Int32(-1)
                    m = Int32(cute.arch.match_sync(0xFFFFFFFF, e))
                    if e >= 0:
                        rank = Int32(cute.arch.popc(m & lanemask_lt))
                        idx = sw * NUM_LOCAL + e
                        p = cur[idx] + rank
                        pair_token[p] = cutlass.Int16(i >> 4)
                        pos_g[i] = p
                        if rank == 0:
                            cur[idx] = p + Int32(cute.arch.popc(m))
            cute.arch.barrier(barrier_id=BAR_SCAN, number_of_threads=32 * NUM_WARPS_SCAN)
            _ik_pop()  # scan_b

        # ============================================================ gather warp (token rows + token scales)
        if warp_idx == 6:
            hs_base = Int64(hs_ptr.toint())
            hs_sf_base = Int64(hs_sf_ptr.toint())
            act2_base = Int64(act2_ptr.toint())
            act2_sf_base = Int64(act2_sf_ptr.toint())
            done_base = Int64(cnt_ptr.toint())
            lane_hi = lane >> 3  # row within a 4-row group (one cp.async instruction covers 4 rows)
            lane_lo = lane & 7  # 16-byte chunk within a row's 128-byte k-block slice
            stage = Int32(0)
            phase = Int32(1)
            _ik_push("gat_main")
            t = Int32(bidx)
            while t < T_all:
                is_p2, e, rowtile, chunk = self.decode_tile(t, T1, n_act, prefix1, prefix2, act_list, chunks, lane)
                _ik_push("gat_tile", t)
                row0 = base[e] + chunk * N_PASS
                nrow = cnt[e] - chunk * N_PASS
                if nrow > N_PASS:
                    nrow = Int32(N_PASS)
                nkb = Int32(NKB1)
                if is_p2:
                    nkb = Int32(NKB2)
                    # wait for all gemm1 tiles of this expert
                    need = chunks[e] * RT1
                    daddr = done_base + Int64(e) * 4
                    _ik_push("gat_dwait")
                    v = ptx_ld_acquire_u32(daddr)
                    while v < need:
                        ptx_nanosleep(Int32(64))
                        v = ptx_ld_acquire_u32(daddr)
                    _ik_pop()
                    ptx_fence_proxy_async_global()
                # Stage every k-block's token scales for this tile's rows in smem (row j at
                # j * 112): one memory latency per tile instead of one per k-block.  gemm2 rows
                # are 96 bytes; the seventh chunk is a harmless over-read (workspace is padded).
                # The N=16 verify atom still needs one 32-lane scale
                # transaction; lanes 16..31 are simply predicated off.
                for q in cutlass.range_constexpr((N_PASS + 31) // 32):
                    j = lane + q * 32
                    if j < nrow:
                        p = row0 + j
                        ss = Int64(0)
                        if is_p2:
                            ss = act2_sf_base + Int64(p) * SFB2_ROW
                        else:
                            ss = hs_sf_base + Int64(Int32(pair_token[p])) * SFB1_ROW
                        if TRIM_GEMM2_SF and is_p2:
                            # GEMM2 scales are 96 bytes per row.  Keep the
                            # shared stride at 112 for the GEMM1 path, but do
                            # not fetch/store its unused seventh vector.
                            for c in cutlass.range_constexpr(SFB2_ROW // 16):
                                v0, v1, v2, v3 = ptx_ld_global_v4_b32(ss + Int64(c * 16))
                                ptx_st_shared_v4_b32(sfst_base + j * SF_ROW_BYTES + c * 16, v0, v1, v2, v3)
                        else:
                            sfv = []
                            for c in cutlass.range_constexpr(SF_ROW_BYTES // 16):
                                sfv.append(ptx_ld_global_v4_b32(ss + Int64(c * 16)))
                            dst = sfst_base + j * SF_ROW_BYTES
                            for c in cutlass.range_constexpr(SF_ROW_BYTES // 16):
                                ptx_st_shared_v4_b32(dst + c * 16, sfv[c][0], sfv[c][1], sfv[c][2], sfv[c][3])
                # Per-lane row sources as 32-bit offsets from the row base: cp.async instruction i
                # moves rows 4i..4i+3 (lane>>3 picks the row, lane&7 the 16-byte chunk), so every
                # instruction covers whole 128-byte lines.  Rows beyond nrow are predicated off
                # inside the instruction (no divergent branches); whole 16-row blocks are skipped.
                rbase = hs_base
                if is_p2:
                    rbase = act2_base
                roff = []
                for i in cutlass.range_constexpr(N_PASS // 4):
                    r = 4 * i + lane_hi
                    off = Int32(0)
                    if r < nrow:
                        p = row0 + r
                        if is_p2:
                            off = p * INTER
                        else:
                            off = Int32(pair_token[p]) * HIDDEN
                    roff.append(off)
                r7_even = lane_hi  # r & 7 for even groups
                r7_odd = 4 + lane_hi  # r & 7 for odd groups
                dof_even = r7_even * 128 + ((lane_lo ^ r7_even) * 16)
                dof_odd = r7_odd * 128 + ((lane_lo ^ r7_odd) * 16)
                for kb in cutlass.range(nkb, unroll=1):
                    _ik_push("gat_ewait")
                    cute.arch.mbarrier_wait(empty_mbar + stage, phase)
                    _ik_pop()
                    sb_stage = sB_base + stage * self.b_stage_bytes
                    kbase = rbase + Int64(kb * KB + lane_lo * 16)
                    for blk in cutlass.range_constexpr(N_PASS // 16):
                        if blk * 16 < nrow:
                            for ii in cutlass.range_constexpr(4):
                                i = blk * 4 + ii
                                dof = dof_odd if (i & 1) else dof_even
                                ptx_cp_async_16_if(sb_stage + (i >> 1) * 1024 + dof, kbase + Int64(roff[i]),
                                                   nrow - (4 * i + lane_hi))
                    # The full barrier counts one arrival from the gather warp,
                    # not one per lane.  Elect a single lane after all of this
                    # warp's cp.async copies have been issued; the transaction
                    # itself keeps the barrier pending until the copies finish.
                    with cute.arch.elect_one():
                        ptx_cp_async_mbar_arrive(Int32((full_mbar + stage).toint()))
                    sfb_stage = sSFB_base + stage * 512
                    for q in cutlass.range_constexpr((N_PASS + 31) // 32):
                        j = lane + q * 32
                        if j < nrow:
                            w = ptx_ld_shared_u32(sfst_base + j * SF_ROW_BYTES + kb * 4)
                            ptx_st_shared_u32(sfb_stage + (j & 31) * 16 + ((j >> 5) & 3) * 4, w)
                    if GAT_FENCE:
                        ptx_fence_proxy_async_shared()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(full_mbar + stage)
                    stage = stage + 1
                    if stage == STAGES:
                        stage = Int32(0)
                        phase = phase ^ 1
                _ik_pop()  # gat_tile
                t = t + G
            _ik_pop()  # gat_main

        # ============================================================ MMA warp
        if warp_idx == 4:
            # NOTE: the MMA atoms must stay plain named variables (mma_v0..3): the DSL only
            # carries the ACCUMULATE flag through dynamic loops for mutations made on names.
            tCrA_0 = mma_v0.make_fragment_A(sA)
            tCrA_1 = mma_v1.make_fragment_A(sA)
            tCrA_2 = mma_v2.make_fragment_A(sA)
            tCrA_3 = mma_v3.make_fragment_A(sA)
            tCrB_0 = mma_v0.make_fragment_B(self._sB_view(0, sB, storage, b_smem_layout_staged))
            tCrB_1 = mma_v1.make_fragment_B(self._sB_view(1, sB, storage, b_smem_layout_staged))
            tCrB_2 = mma_v2.make_fragment_B(self._sB_view(2, sB, storage, b_smem_layout_staged))
            tCrB_3 = mma_v3.make_fragment_B(self._sB_view(3, sB, storage, b_smem_layout_staged))
            tCtAcc_0 = self._acc_view(0, acc_tmem_ptr)
            tCtAcc_1 = self._acc_view(1, acc_tmem_ptr)
            tCtAcc_2 = self._acc_view(2, acc_tmem_ptr)
            tCtAcc_3 = self._acc_view(3, acc_tmem_ptr)
            sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + tcgen05.find_tmem_tensor_col_offset(tCtAcc_base), dtype=self.sf_dtype)
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)))
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + tcgen05.find_tmem_tensor_col_offset(tCtAcc_base) + tcgen05.find_tmem_tensor_col_offset(tCtSFA),
                dtype=self.sf_dtype,
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)))
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
            tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = self.s2t_partition(sSFA, tCtSFA)
            tiled_copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = self.s2t_partition(sSFB, tCtSFB)

            stage = Int32(0)
            phase = Int32(0)
            acc_buf = Int32(0)
            acc_phase = Int32(1)
            _ik_push("mma_main")
            t = Int32(bidx)
            while t < T_all:
                is_p2, e, rowtile, chunk = self.decode_tile(t, T1, n_act, prefix1, prefix2, act_list, chunks, lane)
                _ik_push("mma_tile", t)
                nkb = Int32(NKB1)
                if is_p2:
                    nkb = Int32(NKB2)
                # MMA N for this tile: smallest candidate covering its row count
                nrow = cnt[e] - chunk * N_PASS
                n_sel = Int32(0)
                for i in cutlass.range_constexpr(1, len(N_LIST)):
                    if nrow > N_LIST[i - 1]:
                        n_sel = Int32(i)
                _ik_push("mma_await")
                cute.arch.mbarrier_wait(acc_empty_mbar + acc_buf, acc_phase)
                _ik_pop()
                ptx_tcgen05_fence_after()
                acc_0 = tCtAcc_0[(None, None, None, acc_buf)]
                acc_1 = tCtAcc_1[(None, None, None, acc_buf)]
                acc_2 = tCtAcc_2[(None, None, None, acc_buf)]
                acc_3 = tCtAcc_3[(None, None, None, acc_buf)]
                mma_v0.set(tcgen05.Field.ACCUMULATE, False)
                mma_v1.set(tcgen05.Field.ACCUMULATE, False)
                mma_v2.set(tcgen05.Field.ACCUMULATE, False)
                mma_v3.set(tcgen05.Field.ACCUMULATE, False)
                for kb in cutlass.range(nkb, unroll=1):
                    _ik_push("mma_fwait")
                    cute.arch.mbarrier_wait(full_mbar + stage, phase)
                    _ik_pop()
                    if MMA_FENCE:
                        ptx_fence_proxy_async_shared()
                    cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t[(None, None, None, None, stage)], tCtSFA_s2t)
                    cute.copy(tiled_copy_s2t_sfb, tCsSFB_s2t[(None, None, None, None, stage)], tCtSFB_s2t)
                    for k in cutlass.range_constexpr(4):
                        sfa_k = tCtSFA[(None, None, k)].iterator
                        sfb_k = tCtSFB[(None, None, k)].iterator
                        mma_v0.set(tcgen05.Field.SFA, sfa_k)
                        mma_v0.set(tcgen05.Field.SFB, sfb_k)
                        mma_v1.set(tcgen05.Field.SFA, sfa_k)
                        mma_v1.set(tcgen05.Field.SFB, sfb_k)
                        mma_v2.set(tcgen05.Field.SFA, sfa_k)
                        mma_v2.set(tcgen05.Field.SFB, sfb_k)
                        mma_v3.set(tcgen05.Field.SFA, sfa_k)
                        mma_v3.set(tcgen05.Field.SFB, sfb_k)
                        if len(N_LIST) == 1:
                            cute.gemm(mma_v0, acc_0, tCrA_0[(None, None, k, stage)], tCrB_0[(None, None, k, stage)], acc_0)
                        else:
                            if n_sel == 0:
                                cute.gemm(mma_v0, acc_0, tCrA_0[(None, None, k, stage)], tCrB_0[(None, None, k, stage)], acc_0)
                            if n_sel == 1:
                                cute.gemm(mma_v1, acc_1, tCrA_1[(None, None, k, stage)], tCrB_1[(None, None, k, stage)], acc_1)
                            if len(N_LIST) > 2:
                                if n_sel == 2:
                                    cute.gemm(mma_v2, acc_2, tCrA_2[(None, None, k, stage)], tCrB_2[(None, None, k, stage)], acc_2)
                            if len(N_LIST) > 3:
                                if n_sel == 3:
                                    cute.gemm(mma_v3, acc_3, tCrA_3[(None, None, k, stage)], tCrB_3[(None, None, k, stage)], acc_3)
                        mma_v0.set(tcgen05.Field.ACCUMULATE, True)
                        mma_v1.set(tcgen05.Field.ACCUMULATE, True)
                        mma_v2.set(tcgen05.Field.ACCUMULATE, True)
                        mma_v3.set(tcgen05.Field.ACCUMULATE, True)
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
                _ik_pop()  # mma_tile
                t = t + G
            _ik_pop()  # mma_main

        # ============================================================ epilogue warps
        if warp_idx < 4:
            act2_base = Int64(act2_ptr.toint())
            act2_sf_base = Int64(act2_sf_ptr.toint())
            y_base = Int64(y_ptr.toint())
            done_base = Int64(cnt_ptr.toint())
            # N=16 is the production verify atom.  Drain only its sixteen
            # token columns; retaining x32 handles the profiling override.
            epi_n = 16 if (N_PASS <= 16 and EPI_N16) else 32
            atom_t2r = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition.x16 if epi_n == 16 else tcgen05.Repetition.x32),
                self.acc_dtype,
            )
            n = warp_idx * 32 + lane  # stored weight row within the tile
            n32 = n & 31
            is_x1 = (lane & 15) >= 8
            # gemm1: pair index within the tile for x0 lanes
            jcol_local = Int32(16 * (n >> 5) + 2 * n32)
            if n32 >= 16:
                jcol_local = Int32(16 * (n >> 5) + 2 * (n32 - 16) + 1)
            # gemm2: original hidden index within the tile (undo the 32-row shuffle)
            hcol_local = Int32(32 * (n >> 5) + (n32 & 7) * 4 + (n32 >> 3))
            acc_buf = Int32(0)
            acc_phase = Int32(0)
            _ik_push("epi_main")
            t = Int32(bidx)
            while t < T_all:
                is_p2, e, rowtile, chunk = self.decode_tile(t, T1, n_act, prefix1, prefix2, act_list, chunks, lane)
                _ik_push("epi_tile", t)
                row0 = base[e] + chunk * N_PASS
                nrow = cnt[e] - chunk * N_PASS
                if nrow > N_PASS:
                    nrow = Int32(N_PASS)
                nchunk32 = (nrow + 31) >> 5
                _ik_push("epi_await")
                cute.arch.mbarrier_wait(acc_full_mbar + acc_buf, acc_phase)
                _ik_pop()
                ptx_tcgen05_fence_after()
                acc_stage_ptr = tCtAcc_base[(None, None, None, acc_buf)].iterator
                if is_p2:
                    hcol = Int64(rowtile * 128 + hcol_local)
                    for cc in cutlass.range(nchunk32, unroll=1):
                        col = cc * 32
                        t_ptr = acc_stage_ptr + cute.assume(((warp_idx * 32) << 16) + col, divby=16)
                        tmem_t = cute.make_tensor(t_ptr, cute.make_layout((((epi_n, 32), 1),), stride=(((1 << 16, 1), 0),)))
                        r_acc = cute.make_rmem_tensor(cute.make_layout((((epi_n,), 1),), stride=(((1,), 0),)).shape, self.acc_dtype)
                        cute.copy(atom_t2r, tmem_t, r_acc)
                        cute.arch.fence_view_async_tmem_load()
                        for i in cutlass.range_constexpr(epi_n):
                            tok = col + i
                            if tok < nrow:
                                p = Int64(row0 + tok)
                                ptx_st_global_f32(y_base + (p * HIDDEN + hcol) * 4, r_acc[i])
                else:
                    alpha = alpha_t[e]
                    beta = beta_t[e]
                    inv_alpha = Float32(1.0) / alpha
                    inv_beta = Float32(1.0) / beta
                    jcol = Int64(rowtile * 64 + jcol_local)
                    sfcol = Int64(rowtile * 2 + (warp_idx >> 1))
                    for cc in cutlass.range(nchunk32, unroll=1):
                        col = cc * 32
                        t_ptr = acc_stage_ptr + cute.assume(((warp_idx * 32) << 16) + col, divby=16)
                        tmem_t = cute.make_tensor(t_ptr, cute.make_layout((((epi_n, 32), 1),), stride=(((1 << 16, 1), 0),)))
                        r_acc = cute.make_rmem_tensor(cute.make_layout((((epi_n,), 1),), stride=(((1,), 0),)).shape, self.acc_dtype)
                        cute.copy(atom_t2r, tmem_t, r_acc)
                        cute.arch.fence_view_async_tmem_load()
                        h = cute.make_rmem_tensor(cute.make_layout(epi_n), self.acc_dtype)
                        for i in cutlass.range_constexpr(epi_n):
                            x0 = r_acc[i]
                            x1 = cute.arch.shuffle_sync_down(x0, 8)
                            # The x1 lanes provide the paired gate row for the
                            # producing x0 lane.  They do not write an output
                            # value and their amax contribution is explicitly
                            # masked below, so avoid evaluating SiTU there.
                            if is_x1:
                                h[i] = Float32(0.0)
                            else:
                                g = alpha * ptx_tanh(x1 * inv_alpha)
                                sg = Float32(0.5) + Float32(0.5) * ptx_tanh(x1 * Float32(0.5))
                                u = beta * ptx_tanh(x0 * inv_beta)
                                h[i] = g * sg * u
                        # per-token amax over the 32 pairs of the scale block (this warp pair)
                        for i in cutlass.range_constexpr(epi_n):
                            hv = h[i]
                            v = cute.arch.fmax(hv, Float32(0.0) - hv)
                            if is_x1:
                                v = Float32(0.0)
                            v = cute.arch.fmax(v, cute.arch.shuffle_sync_bfly(v, 1))
                            v = cute.arch.fmax(v, cute.arch.shuffle_sync_bfly(v, 2))
                            v = cute.arch.fmax(v, cute.arch.shuffle_sync_bfly(v, 4))
                            v = cute.arch.fmax(v, cute.arch.shuffle_sync_bfly(v, 16))
                            if lane == 0:
                                amax_x[warp_idx * 32 + i] = v
                        cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)
                        for i in cutlass.range_constexpr(epi_n):
                            tok = col + i
                            if tok < nrow:
                                am = cute.arch.fmax(amax_x[warp_idx * 32 + i], amax_x[(warp_idx ^ 1) * 32 + i])
                                # OCP MX recipe (matches trtllm-gen): shared exponent =
                                # floor(log2(amax)) - emax(e4m3) = biased exponent bits - 8.
                                if not is_x1:
                                    sf_byte = (ptx_bits_from_f32(am) >> 23) - Int32(8)
                                    if sf_byte < 0:
                                        sf_byte = Int32(0)
                                    inv_scale = ptx_f32_from_bits((Int32(254) - sf_byte) << 23)
                                    q = ptx_e4m3_from_f32(h[i] * inv_scale)
                                    p = Int64(row0 + tok)
                                    ptx_st_global_u8(act2_base + p * INTER + jcol, q)
                                if lane == 0:
                                    sf_byte = (ptx_bits_from_f32(am) >> 23) - Int32(8)
                                    if sf_byte < 0:
                                        sf_byte = Int32(0)
                                    if (warp_idx & 1) == 0:
                                        p_sf = Int64(row0 + tok)
                                        ptx_st_global_u8(act2_sf_base + p_sf * SFB2_ROW + sfcol, sf_byte)
                        cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)
                # release the accumulator buffer
                ptx_tcgen05_fence_before()
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(acc_empty_mbar + acc_buf)
                if is_p2:
                    pass
                else:
                    # publish this gemm1 tile
                    cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)
                    if tidx == 0:
                        ptx_fence_acq_rel_gpu()
                        ptx_red_release_add(done_base + Int64(e) * 4, Int32(1))
                acc_buf = acc_buf ^ 1
                if acc_buf == 0:
                    acc_phase = acc_phase ^ 1
                _ik_pop()  # epi_tile
                t = t + G
            _ik_pop()  # epi_main

        # ============================================================ grid barrier
        _ik_push("gridbar")
        cute.arch.sync_threads()
        if tidx == 0:
            ptx_fence_acq_rel_gpu()
            waddr = Int64(cnt_ptr.toint()) + Int64(CNT_GRID * 4)
            old = ptx_atom_add_acq_rel(waddr, Int32(1))
            gen = old >> 16
            if (old & 0xFFFF) == G - 1:
                ptx_st_release_u32(waddr, (gen + 1) << 16)
            else:
                v = ptx_ld_acquire_u32(waddr)
                while (v >> 16) == gen:
                    ptx_nanosleep(Int32(128))
                    v = ptx_ld_acquire_u32(waddr)
            ptx_fence_acq_rel_gpu()
        cute.arch.sync_threads()
        _ik_pop()  # gridbar
        if bidx == 0:
            if tidx < NUM_LOCAL:
                cute.arch.store(cnt_ptr + tidx, Int32(0))

        # ============================================================ finalize
        _ik_push("finalize")
        y_base2 = Int64(y_ptr.toint())
        out_base = Int64(out_ptr.toint())
        col0 = tidx * 16
        tk = Int32(bidx)
        while tk < num_tokens:
            acc = cute.make_rmem_tensor(cute.make_layout(16), Float32)
            for i in cutlass.range_constexpr(16):
                acc[i] = Float32(0.0)
            for s in cutlass.range_constexpr(TOPK):
                v = topk[tk * TOPK + s]
                e = (v >> 16) - expert_offset
                if e >= 0:
                    if e < NUM_LOCAL:
                        w = ptx_bf16_bits_to_f32(v & 0xFFFF)
                        p = pos_g[tk * TOPK + s]
                        yaddr = y_base2 + (Int64(p) * HIDDEN + Int64(col0)) * 4
                        for q in cutlass.range_constexpr(4):
                            v0, v1, v2, v3 = ptx_ld_global_v4_f32(yaddr + Int64(q * 16))
                            acc[4 * q + 0] = acc[4 * q + 0] + w * v0
                            acc[4 * q + 1] = acc[4 * q + 1] + w * v1
                            acc[4 * q + 2] = acc[4 * q + 2] + w * v2
                            acc[4 * q + 3] = acc[4 * q + 3] + w * v3
            oaddr = out_base + (Int64(tk) * HIDDEN + Int64(col0)) * 2
            ptx_st_global_v4_u32(
                oaddr,
                ptx_pack_bf16x2(acc[0], acc[1]), ptx_pack_bf16x2(acc[2], acc[3]),
                ptx_pack_bf16x2(acc[4], acc[5]), ptx_pack_bf16x2(acc[6], acc[7]),
            )
            ptx_st_global_v4_u32(
                oaddr + Int64(16),
                ptx_pack_bf16x2(acc[8], acc[9]), ptx_pack_bf16x2(acc[10], acc[11]),
                ptx_pack_bf16x2(acc[12], acc[13]), ptx_pack_bf16x2(acc[14], acc[15]),
            )
            tk = tk + G
        _ik_pop()  # finalize
        _ik_pop()  # lifetime

        cute.arch.sync_threads()
        if warp_idx == 0:
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(acc_tmem_ptr, self.num_tmem_cols)

    # ---------------------------------------------------------------- helpers
    @cute.jit
    def decode_tile(self, t, T1, n_act, prefix1, prefix2, act_list, chunks, lane):
        """Linear tile index -> (is_gemm2, expert id, weight row tile, token chunk)."""
        is_p2 = t >= T1
        tt = t
        if is_p2:
            tt = t - T1
        a = Int32(0)
        if FAST_DECODE:
            # One lane performs a bounded binary search in the monotone tile
            # prefixes, then broadcasts the result. This replaces four
            # warp-wide ballots and 128 prefix loads on every persistent-loop
            # iteration while preserving the exact expert-major schedule.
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
        else:
            for r in cutlass.range_constexpr((NUM_LOCAL + 31) // 32):
                idx = r * 32 + lane
                pred = Boolean(False)
                if idx < n_act:
                    pv = prefix1[idx]
                    if is_p2:
                        pv = prefix2[idx]
                    pred = pv <= tt
                m = Int32(cute.arch.vote_ballot_sync(pred))
                if m != 0:
                    a = r * 32 + 31 - Int32(cute.arch.clz(m))
        pa = prefix1[a]
        if is_p2:
            pa = prefix2[a]
        local = tt - pa
        e = act_list[a]
        nch = chunks[e]
        rowtile = local // nch
        chunk = local - rowtile * nch
        return is_p2, e, rowtile, chunk

    @cute.jit
    def scan_load(self, topk, c0, c1, npairs, lane):
        """Preload this warp's 32-pair chunks [c0, c1) into registers (one latency round).
        Slots past the end hold -65536, which decodes to an off-rank expert."""
        vals = cute.make_rmem_tensor(cute.make_layout(CH_MAX), Int32)
        for c in cutlass.range_constexpr(CH_MAX):
            vals[c] = Int32(-65536)
            ch = c0 + c
            if ch < c1:
                i = ch * 32 + lane
                if i < npairs:
                    vals[c] = topk[i]
        return vals

    @cute.jit
    def tile_src(self, is_p2, e, rowtile, w1_base, w2_base, w1_sf_base, w2_sf_base):
        """Global byte addresses of a tile's packed weights (128 contiguous rows) and scales."""
        nkb = Int32(NKB1)
        w_src = w1_base + (Int64(e) * G1_OUT + Int64(rowtile) * 128) * (HIDDEN // 2)
        sf_src = w1_sf_base + Int64(e) * SF1_PER_EXPERT + Int64(rowtile * NKB1) * 512
        if is_p2:
            nkb = Int32(NKB2)
            w_src = w2_base + (Int64(e) * HIDDEN + Int64(rowtile) * 128) * (INTER // 2)
            sf_src = w2_sf_base + Int64(e) * SF2_PER_EXPERT + Int64(rowtile * NKB2) * 512
        return nkb, w_src, sf_src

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


# --------------------------------------------------------------------------------------
# Host wrapper
# --------------------------------------------------------------------------------------
_STATE = {}


def _workspace(device):
    key = str(device)
    ws = _STATE.get(key)
    if ws is None:
        ws = {
            "act2": torch.empty(P_MAX * INTER, dtype=torch.uint8, device=device),
            "act2_sf": torch.empty(P_MAX * SFB2_ROW + 64, dtype=torch.uint8, device=device),  # +pad: 7th 16B chunk over-read
            "y": torch.empty(P_MAX * HIDDEN, dtype=torch.float32, device=device),
            "pos": torch.zeros(P_MAX, dtype=torch.int32, device=device),
            "cnt": torch.zeros(128, dtype=torch.int32, device=device),
            "grid": torch.cuda.get_device_properties(device).multi_processor_count,
        }
        _STATE[key] = ws
    return ws


def _ptr(dtype, tensor, align=16):
    return make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def _compiled():
    fn = _STATE.get("compiled")
    if fn is None:
        k = K3EpMoeKernel()
        dummy = [
            make_ptr(cutlass.Int32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Uint8, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Uint8, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float4E2M1FN, 0, cute.AddressSpace.gmem, assumed_align=32),
            make_ptr(cutlass.Uint8, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float4E2M1FN, 0, cute.AddressSpace.gmem, assumed_align=32),
            make_ptr(cutlass.Uint8, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Uint8, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Uint8, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Uint32, 0, cute.AddressSpace.gmem, assumed_align=16),
        ]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        fn = cute.compile(k, *dummy, Int32(0), Int32(0), Int32(0), stream)
        _STATE["compiled"] = fn
    return fn

