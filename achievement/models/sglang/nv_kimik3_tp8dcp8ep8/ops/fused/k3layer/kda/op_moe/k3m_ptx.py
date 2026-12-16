"""Inline-PTX helpers shared by the K3 MoE block's CuTe-DSL kernels."""
from __future__ import annotations

from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, dsl_user_op


def _asm(res, ops, s, cons, *, loc=None, ip=None):
    return llvm.inline_asm(res, ops, s, cons, has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


def _asm_pure(res, ops, s, cons, *, loc=None, ip=None):
    """Inline asm the compiler may reorder / batch (no side effects): read-only loads, conversions."""
    return llvm.inline_asm(res, ops, s, cons, has_side_effects=False, asm_dialect=0, loc=loc, ip=ip)


def _i32(v, loc, ip):
    return Int32(v).ir_value(loc=loc, ip=ip)


def _i64(v, loc, ip):
    return Int64(v).ir_value(loc=loc, ip=ip)


def _f32(v, loc, ip):
    return Float32(v).ir_value(loc=loc, ip=ip)


# ---------------------------------------------------------------- programmatic dependent launch
@dsl_user_op
def ptx_griddep_wait(*, loc=None, ip=None):
    """Block until the preceding grid (launched before this one on the stream) has completed and flushed."""
    _asm(None, [], "griddepcontrol.wait;", "", loc=loc, ip=ip)


@dsl_user_op
def ptx_griddep_launch(*, loc=None, ip=None):
    """Allow the dependent grid to be scheduled (it still waits for this grid's completion in griddepcontrol.wait)."""
    _asm(None, [], "griddepcontrol.launch_dependents;", "", loc=loc, ip=ip)


# ---------------------------------------------------------------- block-scaled MMA (runtime token width)
@dsl_user_op
def ptx_mxf8_mma(acc, a_desc, b_desc, idesc, sfa, sfb, accumulate, group=1, *, loc=None, ip=None):
    """MXFP4 x MXFP8, K=32; the instruction descriptor supplies the tile's M and N (group 2: the CTA pair)."""
    _asm(None, [_i32(acc, loc, ip), _i64(a_desc, loc, ip), _i64(b_desc, loc, ip), _i32(idesc, loc, ip),
                _i32(sfa, loc, ip), _i32(sfb, loc, ip), _i32(accumulate, loc, ip)],
         "{ .reg .pred p; setp.ne.b32 p, $6, 0; "
         f"tcgen05.mma.cta_group::{group}.kind::mxf8f6f4.block_scale.scale_vec::1X "
         "[$0], $1, $2, $3, [$4], [$5], p; }", "r,l,l,r,r,r,r", loc=loc, ip=ip)


# ---------------------------------------------------------------- async copies / fences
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
    _asm(None, [_i64(src_gmem, loc, ip), _i32(nbytes, loc, ip)],
         "cp.async.bulk.prefetch.L2.global [$0], $1;", "l,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_discard_l2(line_gmem, *, loc=None, ip=None):
    """Invalidate the 128-byte L2 line at the (128-aligned) address without writing it back: dead scratch whose
    dirty lines would otherwise drain to HBM under a later HBM-bound kernel (its contents become undefined)."""
    _asm(None, [_i64(line_gmem, loc, ip)], "discard.global.L2 [$0], 128;", "l", loc=loc, ip=ip)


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


# ---------------------------------------------------------------- global atomics / flags
@dsl_user_op
def ptx_red_release_add(addr, val, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i32(val, loc, ip)], "red.release.gpu.global.add.s32 [$0], $1;", "l,r",
         loc=loc, ip=ip)


@dsl_user_op
def ptx_atom_add_acq_rel(addr, val, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_i64(addr, loc, ip), _i32(val, loc, ip)],
                      "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;", "=r,l,r", loc=loc, ip=ip))


@dsl_user_op
def ptx_ld_acquire_u32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_i64(addr, loc, ip)], "ld.acquire.gpu.global.u32 $0, [$1];", "=r,l", loc=loc, ip=ip))


@dsl_user_op
def ptx_st_release_u32(addr, val, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i32(val, loc, ip)], "st.release.gpu.global.u32 [$0], $1;", "l,r", loc=loc,
         ip=ip)


@dsl_user_op
def ptx_nanosleep(ns, *, loc=None, ip=None):
    _asm(None, [_i32(ns, loc, ip)], "nanosleep.u32 $0;", "r", loc=loc, ip=ip)


# ---------------------------------------------------------------- plain global / shared accesses
@dsl_user_op
def ptx_st_global_u8(addr, val, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i32(val, loc, ip)], "st.global.b8 [$0], $1;", "l,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_st_global_f32(addr, val, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _f32(val, loc, ip)], "st.global.f32 [$0], $1;", "l,f", loc=loc, ip=ip)


@dsl_user_op
def ptx_st_global_b32(addr, val, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i32(val, loc, ip)], "st.global.b32 [$0], $1;", "l,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_ld_global_b32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_i64(addr, loc, ip)], "ld.global.b32 $0, [$1];", "=r,l", loc=loc, ip=ip))


@dsl_user_op
def ptx_ld_global_f32(addr, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_i64(addr, loc, ip)], "ld.global.f32 $0, [$1];", "=f,l", loc=loc, ip=ip))


@dsl_user_op
def ptx_st_global_v4_u32(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip), _i32(c, loc, ip), _i32(d, loc, ip)],
         "st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_ld_global_v4_b32(addr, *, loc=None, ip=None):
    st = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
    r = _asm(st, [_i64(addr, loc, ip)], "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), r, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ptx_ld_global_v4_f32(addr, *, loc=None, ip=None):
    st = ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>")
    r = _asm(st, [_i64(addr, loc, ip)], "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", loc=loc, ip=ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), r, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ptx_st_shared_u32(addr, val, *, loc=None, ip=None):
    _asm(None, [_i32(addr, loc, ip), _i32(val, loc, ip)], "st.shared.u32 [$0], $1;", "r,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_ld_shared_u32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_i32(addr, loc, ip)], "ld.shared.u32 $0, [$1];", "=r,r", loc=loc, ip=ip))


@dsl_user_op
def ptx_st_shared_v4_b32(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(None, [_i32(addr, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip), _i32(c, loc, ip), _i32(d, loc, ip)],
         "st.shared.v4.b32 [$0], {$1, $2, $3, $4};", "r,r,r,r,r", loc=loc, ip=ip)


# ---------------------------------------------------------------- conversions / math
@dsl_user_op
def ptx_e4m3_from_f32(x, *, loc=None, ip=None) -> Int32:
    """RN saturating conversion fp32 -> E4M3 byte (in low 8 bits)."""
    return Int32(_asm(T.i32(), [_f32(x, loc, ip)],
                      "{\n\t.reg .b16 t;\n\tcvt.rn.satfinite.e4m3x2.f32 t, 0f00000000, $1;\n\tcvt.u32.u16 $0, t;\n\t}",
                      "=r,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_e4m3x2_from_f32(lo, hi, *, loc=None, ip=None) -> Int32:
    """RN saturating conversion of two fp32 -> two E4M3 bytes (lo in bits 0..7, hi in bits 8..15)."""
    return Int32(_asm(T.i32(), [_f32(hi, loc, ip), _f32(lo, loc, ip)],
                      "{\n\t.reg .b16 t;\n\tcvt.rn.satfinite.e4m3x2.f32 t, $1, $2;\n\tcvt.u32.u16 $0, t;\n\t}",
                      "=r,f,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_tanh(x, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_f32(x, loc, ip)], "tanh.approx.f32 $0, $1;", "=f,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_ex2(x, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_f32(x, loc, ip)], "ex2.approx.ftz.f32 $0, $1;", "=f,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_rcp(x, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_f32(x, loc, ip)], "rcp.approx.ftz.f32 $0, $1;", "=f,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_div_approx(a, b, *, loc=None, ip=None) -> Float32:
    """a / b as CUDA's __fdividef (div.approx.f32)."""
    return Float32(_asm(T.f32(), [_f32(a, loc, ip), _f32(b, loc, ip)], "div.approx.f32 $0, $1, $2;", "=f,f,f",
                        loc=loc, ip=ip))


@dsl_user_op
def ptx_div_rn(a, b, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_f32(a, loc, ip), _f32(b, loc, ip)], "div.rn.f32 $0, $1, $2;", "=f,f,f",
                        loc=loc, ip=ip))


@dsl_user_op
def ptx_rsqrt(x, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_f32(x, loc, ip)], "rsqrt.approx.ftz.f32 $0, $1;", "=f,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_f32_from_bits(b, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_i32(b, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def ptx_bits_from_f32(x, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_f32(x, loc, ip)], "mov.b32 $0, $1;", "=r,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_bf16_bits_to_f32(b, *, loc=None, ip=None) -> Float32:
    """Low 16 bits hold a bf16 value; return it as fp32."""
    return Float32(_asm(T.f32(), [_i32(b, loc, ip)],
                        "{\n\t.reg .b32 t;\n\tshl.b32 t, $1, 16;\n\tmov.b32 $0, t;\n\t}", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def ptx_bf16_round(x, *, loc=None, ip=None) -> Float32:
    """fp32 -> bf16 (RN) -> fp32."""
    return Float32(_asm(T.f32(), [_f32(x, loc, ip)],
                        "{\n\t.reg .b16 h;\n\t.reg .b32 t;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.u32.u16 t, h;\n\t"
                        "shl.b32 t, t, 16;\n\tmov.b32 $0, t;\n\t}", "=f,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_bf16_bits(x, *, loc=None, ip=None) -> Int32:
    """fp32 -> bf16 (RN) bits in the low 16 bits."""
    return Int32(_asm(T.i32(), [_f32(x, loc, ip)],
                      "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.u32.u16 $0, h;\n\t}", "=r,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_pack_bf16x2(lo, hi, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_f32(hi, loc, ip), _f32(lo, loc, ip)], "cvt.rn.bf16x2.f32 $0, $1, $2;", "=r,f,f",
                      loc=loc, ip=ip))


@dsl_user_op
def ptx_bf16x2_add(a, b, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_i32(a, loc, ip), _i32(b, loc, ip)], "add.rn.bf16x2 $0, $1, $2;", "=r,r,r",
                      loc=loc, ip=ip))


@dsl_user_op
def ptx_bf16x2_lo(w, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_i32(w, loc, ip)], "{\n\t.reg .b32 t;\n\tshl.b32 t, $1, 16;\n\tmov.b32 $0, t;\n\t}", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def ptx_bf16x2_hi(w, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_i32(w, loc, ip)], "{\n\t.reg .b32 t;\n\tand.b32 t, $1, 0xffff0000;\n\tmov.b32 $0, t;\n\t}", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def ptx_ld_global_nc_v4_b32(addr, *, loc=None, ip=None):
    """Read-only 16-byte load the compiler may schedule freely (inputs no thread of this grid writes)."""
    st = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
    r = _asm_pure(st, [_i64(addr, loc, ip)], "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
                  loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), r, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ptx_st_shared_f32(addr, val, *, loc=None, ip=None):
    _asm(None, [_i32(addr, loc, ip), _f32(val, loc, ip)], "st.shared.f32 [$0], $1;", "r,f", loc=loc, ip=ip)


@dsl_user_op
def ptx_ld_shared_f32(addr, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_i32(addr, loc, ip)], "ld.shared.f32 $0, [$1];", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def ptx_ld_shared_v4_f32(addr, *, loc=None, ip=None):
    st = ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>")
    r = _asm(st, [_i32(addr, loc, ip)], "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,r", loc=loc, ip=ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), r, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ptx_atom_add_u32(addr, val, *, loc=None, ip=None) -> Int32:
    """Relaxed global atomic add returning the old value (slot allocation)."""
    return Int32(_asm(T.i32(), [_i64(addr, loc, ip), _i32(val, loc, ip)], "atom.global.add.u32 $0, [$1], $2;",
                      "=r,l,r", loc=loc, ip=ip))


@dsl_user_op
def ptx_st_global_v2_b32(addr, a, b, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip)], "st.global.v2.b32 [$0], {$1, $2};",
         "l,r,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_ld_global_cg_f32(addr, *, loc=None, ip=None) -> Float32:
    """L2-only (coherent across SMs) 4-byte load the compiler may schedule freely."""
    return Float32(_asm_pure(T.f32(), [_i64(addr, loc, ip)], "ld.global.cg.f32 $0, [$1];", "=f,l", loc=loc, ip=ip))


@dsl_user_op
def ptx_ld_global_nc_b32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm_pure(T.i32(), [_i64(addr, loc, ip)], "ld.global.nc.b32 $0, [$1];", "=r,l", loc=loc, ip=ip))


@dsl_user_op
def ptx_ld_global_cg_v4_f32(addr, *, loc=None, ip=None):
    """L2-only (coherent across SMs) 16-byte load the compiler may schedule freely."""
    st = ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>")
    r = _asm_pure(st, [_i64(addr, loc, ip)], "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l",
                  loc=loc, ip=ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), r, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ptx_ld_global_cg_v4_b32(addr, *, loc=None, ip=None):
    """L2-only (coherent across SMs) 16-byte load the compiler may schedule freely."""
    st = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
    r = _asm_pure(st, [_i64(addr, loc, ip)], "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
                  loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), r, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ptx_fns(mask, k, *, loc=None, ip=None) -> Int32:
    """Bit position of the (k+1)-th set bit of mask counting up from bit 0 (0xffffffff if none)."""
    return Int32(_asm_pure(T.i32(), [_i32(mask, loc, ip), _i32(k + 1, loc, ip)],
                           "fns.b32 $0, $1, 0, $2;", "=r,r,r", loc=loc, ip=ip))


@dsl_user_op
def ptx_ld_shared_v4_b32(addr, *, loc=None, ip=None):
    st = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
    r = _asm(st, [_i32(addr, loc, ip)], "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), r, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ptx_st_shared_v2_b32(addr, a, b, *, loc=None, ip=None):
    _asm(None, [_i32(addr, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip)], "st.shared.v2.b32 [$0], {$1, $2};",
         "r,r,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_st_shared_u8(addr, val, *, loc=None, ip=None):
    _asm(None, [_i32(addr, loc, ip), _i32(val, loc, ip)], "st.shared.b8 [$0], $1;", "r,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_prefetch_global_l2(addr, *, loc=None, ip=None):
    """Per-thread prefetch of the cache line holding addr into L2 (LSU path, not the TMA engine)."""
    _asm(None, [_i64(addr, loc, ip)], "prefetch.global.L2 [$0];", "l", loc=loc, ip=ip)


# ---------------------------------------------------------------- cluster (CTA pair) synchronization
@dsl_user_op
def ptx_mapa(addr, rank, *, loc=None, ip=None) -> Int32:
    """shared::cta address -> the shared::cluster address of the same offset in CTA `rank` of the cluster."""
    return Int32(_asm_pure(T.i32(), [_i32(addr, loc, ip), _i32(rank, loc, ip)],
                           "mapa.shared::cluster.u32 $0, $1, $2;", "=r,r,r", loc=loc, ip=ip))


@dsl_user_op
def ptx_st_cluster_u32(caddr, val, *, loc=None, ip=None):
    _asm(None, [_i32(caddr, loc, ip), _i32(val, loc, ip)], "st.shared::cluster.u32 [$0], $1;", "r,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_fence_acq_rel_cluster(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.cluster;", "", loc=loc, ip=ip)


@dsl_user_op
def ptx_mbar_arrive_cluster(caddr, *, loc=None, ip=None):
    """mbarrier arrive (release, cluster scope) on a barrier given by its shared::cluster address."""
    _asm(None, [_i32(caddr, loc, ip)], "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [$0];", "r",
         loc=loc, ip=ip)


@dsl_user_op
def ptx_mbar_wait_cluster(addr, phase, *, loc=None, ip=None):
    """Wait (acquire, cluster scope) for the phase `phase` of a local mbarrier to complete."""
    _asm(None, [_i32(addr, loc, ip), _i32(phase, loc, ip)],
         "{\n\t.reg .pred p;\n\tLAB_WAIT:\n\t"
         "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1;\n\t"
         "@!p bra LAB_WAIT;\n\t}", "r,r", loc=loc, ip=ip)


# ---------------------------------------------------------------- opaque integer helpers (no LLVM reassociation)
@dsl_user_op
def ptx_cnt_ge4(k0, k1, k2, k3, cand, *, loc=None, ip=None) -> Int32:
    """How many of k0..k3 are >= cand (unsigned). Opaque to LLVM, which would otherwise linearize a tree of such
    counts into one long dependent chain of predicated increments."""
    return Int32(_asm_pure(T.i32(), [_i32(k0, loc, ip), _i32(k1, loc, ip), _i32(k2, loc, ip), _i32(k3, loc, ip),
                                     _i32(cand, loc, ip)],
                           "{\n\t.reg .pred p0, p1, p2, p3;\n\t.reg .u32 a0, a1, a2, a3;\n\t"
                           "setp.ge.u32 p0, $1, $5;\n\tsetp.ge.u32 p1, $2, $5;\n\t"
                           "setp.ge.u32 p2, $3, $5;\n\tsetp.ge.u32 p3, $4, $5;\n\t"
                           "selp.u32 a0, 1, 0, p0;\n\tselp.u32 a1, 1, 0, p1;\n\t"
                           "selp.u32 a2, 1, 0, p2;\n\tselp.u32 a3, 1, 0, p3;\n\t"
                           "add.u32 a0, a0, a1;\n\tadd.u32 a2, a2, a3;\n\tadd.u32 $0, a0, a2;\n\t}",
                           "=r,r,r,r,r,r", loc=loc, ip=ip))


@dsl_user_op
def ptx_add_u32_opaque(a, b, *, loc=None, ip=None) -> Int32:
    return Int32(_asm_pure(T.i32(), [_i32(a, loc, ip), _i32(b, loc, ip)], "add.u32 $0, $1, $2;", "=r,r,r",
                           loc=loc, ip=ip))


@dsl_user_op
def ptx_max_u32_opaque(a, b, *, loc=None, ip=None) -> Int32:
    return Int32(_asm_pure(T.i32(), [_i32(a, loc, ip), _i32(b, loc, ip)], "max.u32 $0, $1, $2;", "=r,r,r",
                           loc=loc, ip=ip))


# ---------------------------------------------------------------- side-effect-free arithmetic (schedulable)
# (only for pure register math: never for memory accesses, which must stay ordered with the warp syncs)
@dsl_user_op
def ptx_tanh_p(x, *, loc=None, ip=None) -> Float32:
    return Float32(_asm_pure(T.f32(), [_f32(x, loc, ip)], "tanh.approx.f32 $0, $1;", "=f,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_bits_p(x, *, loc=None, ip=None) -> Int32:
    return Int32(_asm_pure(T.i32(), [_f32(x, loc, ip)], "mov.b32 $0, $1;", "=r,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_f32_p(b, *, loc=None, ip=None) -> Float32:
    return Float32(_asm_pure(T.f32(), [_i32(b, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def ptx_e4m3_p(x, *, loc=None, ip=None) -> Int32:
    """RN saturating conversion fp32 -> E4M3 byte (in low 8 bits)."""
    return Int32(_asm_pure(T.i32(), [_f32(x, loc, ip)],
                           "{\n\t.reg .b16 t;\n\tcvt.rn.satfinite.e4m3x2.f32 t, 0f00000000, $1;\n\tcvt.u32.u16 $0, t;\n\t}",
                           "=r,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_pack_bf16x2_p(lo, hi, *, loc=None, ip=None) -> Int32:
    return Int32(_asm_pure(T.i32(), [_f32(hi, loc, ip), _f32(lo, loc, ip)], "cvt.rn.bf16x2.f32 $0, $1, $2;",
                           "=r,f,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_ld_shared_v2_f32(addr, *, loc=None, ip=None):
    st = ir.Type.parse("!llvm.struct<(f32, f32)>")
    r = _asm(st, [_i32(addr, loc, ip)], "ld.shared.v2.f32 {$0, $1}, [$2];", "=f,=f,r", loc=loc, ip=ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), r, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def ptx_atom_add_acq_rel_u64(addr, val, *, loc=None, ip=None) -> Int64:
    return Int64(_asm(T.i64(), [_i64(addr, loc, ip), _i64(val, loc, ip)],
                      "atom.acq_rel.gpu.global.add.u64 $0, [$1], $2;", "=l,l,l", loc=loc, ip=ip))


@dsl_user_op
def ptx_ld_acquire_u64(addr, *, loc=None, ip=None) -> Int64:
    return Int64(_asm(T.i64(), [_i64(addr, loc, ip)], "ld.acquire.gpu.global.u64 $0, [$1];", "=l,l", loc=loc, ip=ip))


# ---------------------------------------------------------------- timing probes (dev builds only, K3_PROBE)
@dsl_user_op
def ptx_globaltimer(*, loc=None, ip=None) -> Int64:
    return Int64(_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", loc=loc, ip=ip))


@dsl_user_op
def ptx_smid(*, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %smid;", "=r", loc=loc, ip=ip))


@dsl_user_op
def ptx_st_global_u64(addr, v, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i64(v, loc, ip)], "st.global.u64 [$0], $1;", "l,l", loc=loc, ip=ip)


# ---------------------------------------------------------------- bulk smem -> global copies (TMA, bulk-group completion)
@dsl_user_op
def ptx_bulk_s2g(dst_gmem, src_smem, nbytes, *, loc=None, ip=None):
    _asm(None, [_i64(dst_gmem, loc, ip), _i32(src_smem, loc, ip), _i32(nbytes, loc, ip)],
         "cp.async.bulk.global.shared::cta.bulk_group [$0], [$1], $2;", "l,r,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_bulk_red_add_f32_s2g(dst_gmem, src_smem, nbytes, *, loc=None, ip=None):
    """nbytes / 4 FP32 values of smem added (in L2, .add.f32) into global memory: a 1-D bulk reduce of this thread's
    bulk group (commit / wait as for ptx_bulk_s2g)."""
    _asm(None, [_i64(dst_gmem, loc, ip), _i32(src_smem, loc, ip), _i32(nbytes, loc, ip)],
         "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [$0], [$1], $2;", "l,r,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_bulk_commit(*, loc=None, ip=None):
    _asm(None, [], "cp.async.bulk.commit_group;", "", loc=loc, ip=ip)


@dsl_user_op
def ptx_bulk_wait_all(*, loc=None, ip=None):
    """Wait until every bulk group of this thread has completed (source reads and global writes)."""
    _asm(None, [], "cp.async.bulk.wait_group 0;", "", loc=loc, ip=ip)


# ---------------------------------------------------------------- light cluster synchronization (CUTLASS's patterns)
@dsl_user_op
def ptx_mbar_arrive_remote(caddr, *, loc=None, ip=None):
    """mbarrier arrive on a barrier given by its shared::cluster address with the default semantics (release at cta
    scope: no MEMBAR.GPU), as CUTLASS's ClusterBarrier::arrive(cta_id) for consumer releases."""
    _asm(None, [_i32(caddr, loc, ip)], "mbarrier.arrive.shared::cluster.b64 _, [$0];", "r", loc=loc, ip=ip)


@dsl_user_op
def ptx_mbar_wait_cta(addr, phase, *, loc=None, ip=None):
    """Wait for phase `phase` of a local mbarrier (default try_wait: acquire at cta scope, no L1 invalidation)."""
    _asm(None, [_i32(addr, loc, ip), _i32(phase, loc, ip)],
         "{\n\t.reg .pred p;\n\tLAB_WAIT:\n\t"
         "mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1;\n\t"
         "@!p bra LAB_WAIT;\n\t}", "r,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_st_async_b32(caddr, val, cmbar, *, loc=None, ip=None):
    """4-byte asynchronous store into another CTA's shared memory (shared::cluster address) that completes 4
    transaction bytes on that CTA's mbarrier (shared::cluster address): data and signal ordered by construction."""
    _asm(None, [_i32(caddr, loc, ip), _i32(val, loc, ip), _i32(cmbar, loc, ip)],
         "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [$0], $1, [$2];", "r,r,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_mbar_arrive_expect_tx(addr, nbytes, *, loc=None, ip=None):
    _asm(None, [_i32(addr, loc, ip), _i32(nbytes, loc, ip)],
         "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r", loc=loc, ip=ip)


# ---------------------------------------------------------------- atomic finalize (routing-weighted sums in L2)
@dsl_user_op
def ptx_red_add_v4_bf16x2(addr, a, b, c, d, *, loc=None, ip=None):
    """16-byte vector reduction: 8 BF16 lanes added (RN, no flush) into global memory at addr (16-byte aligned), no
    return value (sm_90+: performed in L2)."""
    _asm(None, [_i64(addr, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip), _i32(c, loc, ip), _i32(d, loc, ip)],
         "red.global.add.noftz.v4.bf16x2 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_bf16_round_p(x, *, loc=None, ip=None) -> Float32:
    """fp32 -> bf16 (RN) -> fp32, side-effect free."""
    return Float32(_asm_pure(T.f32(), [_f32(x, loc, ip)],
                             "{\n\t.reg .b16 h;\n\t.reg .b32 t;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.u32.u16 t, h;\n\t"
                             "shl.b32 t, t, 16;\n\tmov.b32 $0, t;\n\t}", "=f,f", loc=loc, ip=ip))


@dsl_user_op
def ptx_st_shared_b16(addr, val, *, loc=None, ip=None):
    """2-byte shared store of the low 16 bits of val."""
    _asm(None, [_i32(addr, loc, ip), _i32(val, loc, ip)],
         "{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, $1;\n\tst.shared.b16 [$0], h;\n\t}", "r,r", loc=loc, ip=ip)


@dsl_user_op
def ptx_ld_shared_b32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_i32(addr, loc, ip)], "ld.shared.b32 $0, [$1];", "=r,r", loc=loc, ip=ip))

