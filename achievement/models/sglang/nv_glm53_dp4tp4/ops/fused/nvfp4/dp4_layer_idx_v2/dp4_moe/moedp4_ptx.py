from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.cute.math as cmath
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


def _p(ptr, loc, ip):
    return ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr


def _ir(vals, loc, ip):
    return [v.ir_value(loc=loc, ip=ip) for v in vals]


def _asm(ret, vals, body, cons, loc, ip, side=True):
    return llvm.inline_asm(ret, vals, body, cons, has_side_effects=side, is_align_stack=False,
                           asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


# ----------------------------------------------------------------------------- scalar bit tricks
@dsl_user_op
def f32_bits(a: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(_asm(T.i32(), [Float32(a).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=r,f", loc, ip, False))


@dsl_user_op
def bits_f32(a: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [Uint32(a).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=f,r", loc, ip, False))


@dsl_user_op
def f32_to_bf16_bits(a: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(_asm(T.i32(), [Float32(a).ir_value(loc=loc, ip=ip)],
                       "{\n.reg .b16 t;\ncvt.rn.bf16.f32 t, $1;\ncvt.u32.u16 $0, t;\n}", "=r,f", loc, ip, False))


@dsl_user_op
def bf16_bits_to_f32(a: Uint32, *, loc=None, ip=None) -> Float32:
    return bits_f32(a << 16, loc=loc, ip=ip)


@dsl_user_op
def bf16_round(a: Float32, *, loc=None, ip=None) -> Float32:
    """fp32 -> bf16 (RN) -> fp32."""
    return Float32(_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip)],
                        "{\n.reg .b16 t, z;\nmov.b16 z, 0;\ncvt.rn.bf16.f32 t, $1;\nmov.b32 $0, {z, t};\n}",
                        "=f,f", loc, ip, False))


@dsl_user_op
def rcp_ftz(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip)], "rcp.approx.ftz.f32 $0, $1;", "=f,f", loc, ip,
                        False))


@dsl_user_op
def exp2_approx_ftz(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip)], "ex2.approx.ftz.f32 $0, $1;", "=f,f", loc,
                        ip, False))


@dsl_user_op
def cvt_e4m3_bits(a: Float32, *, loc=None, ip=None) -> Uint32:
    """E4M3 (RN, satfinite) encoding of a as an 8-bit value."""
    return Uint32(_asm(T.i32(), [Float32(a).ir_value(loc=loc, ip=ip)],
                       "{\n.reg .b16 t;\ncvt.rn.satfinite.e4m3x2.f32 t, $1, $1;\ncvt.u32.u16 $0, t;\nand.b32 $0, $0, 255;\n}",
                       "=r,f", loc, ip, False))


@dsl_user_op
def cvt_e2m1x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """byte = e2m1(lo) | e2m1(hi) << 4  (RN, satfinite)."""
    return Uint32(_asm(T.i32(), [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
                       "{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, $2, $1;\ncvt.u32.u8 $0, t;\n}", "=r,f,f", loc, ip,
                       False))


@dsl_user_op
def pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """u32 = bf16(hi) << 16 | bf16(lo)   (RN)."""
    return Uint32(_asm(T.i32(), [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
                       "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", loc, ip, False))


@dsl_user_op
def bf16x2_lo(u: Uint32, *, loc=None, ip=None) -> Float32:
    return bits_f32(u << 16, loc=loc, ip=ip)


@dsl_user_op
def bf16x2_hi(u: Uint32, *, loc=None, ip=None) -> Float32:
    return bits_f32(u & Uint32(0xFFFF0000), loc=loc, ip=ip)


@dsl_user_op
def umax32(a, b, *, loc=None, ip=None) -> Uint32:
    return Uint32(_asm(T.i32(), [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
                       "max.u32 $0, $1, $2;", "=r,r,r", loc, ip, False))


@dsl_user_op
def umin32(a, b, *, loc=None, ip=None) -> Uint32:
    return Uint32(_asm(T.i32(), [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
                       "min.u32 $0, $1, $2;", "=r,r,r", loc, ip, False))


def sel_u32(c, a, b):
    return Uint32(cutlass.select_(c, a, b))


def sel_i32(c, a, b):
    return Int32(cutlass.select_(c, a, b))


def sel_f32(c, a, b):
    return Float32(cutlass.select_(c, a, b))


@cute.jit
def e4m3_bits_to_f32(bits: Uint32) -> Float32:
    ex = (bits >> 3) & Uint32(15)
    ma = bits & Uint32(7)
    sub = ma.to(Float32) * Float32(0.001953125)                    # subnormal: ma * 2^-9
    nrm = bits_f32(((ex + Uint32(120)) << 23) | (ma << 20))        # (1 + ma/8) * 2^(ex-7)
    return sel_f32(ex != Uint32(0), nrm, sub)


@cute.jit
def silu_f32(x: Float32) -> Float32:
    return x * rcp_ftz(Float32(1.0) + exp2_approx_ftz(-x * Float32(1.4426950408889634)))


# ----------------------------------------------------------------------------- memory
@dsl_user_op
def nanosleep(ns: int, *, loc=None, ip=None) -> None:
    _asm(None, [], f"nanosleep.u32 {ns};", "", loc, ip)


@dsl_user_op
def fence_proxy_async_global(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.proxy.async.global;", "", loc, ip)


@dsl_user_op
def fence_acquire_gpu(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.acquire.gpu;", "", loc, ip)


@dsl_user_op
def ld_v4_u32(ptr, *, loc=None, ip=None):
    """16-byte global load (L1-cacheable; only for data this kernel never writes)."""
    res = _asm(llvm.StructType.get_literal([T.i32()] * 4), [_p(ptr, loc, ip)],
               "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc, ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_v4_u32_cg(ptr, *, loc=None, ip=None):
    """ld.global.cg.v4.u32: 16 bytes from L2 (bypasses L1: sees other SMs' stores once they reached L2)."""
    res = _asm(llvm.StructType.get_literal([T.i32()] * 4), [_p(ptr, loc, ip)],
               "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc, ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_f32_cg(ptr, *, loc=None, ip=None) -> Float32:
    """4-byte global load through L2 (cg: data written by other SMs this call)."""
    return Float32(_asm(T.f32(), [_p(ptr, loc, ip)], "ld.global.cg.f32 $0, [$1];", "=f,l", loc, ip))


@dsl_user_op
def ld_v4_f32_cg(ptr, *, loc=None, ip=None):
    res = _asm(llvm.StructType.get_literal([T.f32()] * 4), [_p(ptr, loc, ip)],
               "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", loc, ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_u32_cg(ptr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_p(ptr, loc, ip)], "ld.global.cg.u32 $0, [$1];", "=r,l", loc, ip))


@dsl_user_op
def ld_relaxed_i32(ptr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_p(ptr, loc, ip)], "ld.relaxed.gpu.global.s32 $0, [$1];", "=r,l", loc, ip))


@dsl_user_op
def ld_acquire_i32(ptr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_p(ptr, loc, ip)], "ld.acquire.gpu.global.s32 $0, [$1];", "=r,l", loc, ip))


@dsl_user_op
def st_u32(ptr, v: Uint32, *, loc=None, ip=None) -> None:
    _asm(None, [_p(ptr, loc, ip), Uint32(v).ir_value(loc=loc, ip=ip)], "st.global.u32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def st_u32_pred(ptr, v: Uint32, pred: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [_p(ptr, loc, ip), Uint32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
         "{\n.reg .pred p;\nsetp.ne.s32 p, $2, 0;\n@p st.global.u32 [$0], $1;\n}", "l,r,r", loc, ip)


@dsl_user_op
def st_relaxed_u32(ptr, v: Uint32, *, loc=None, ip=None) -> None:
    _asm(None, [_p(ptr, loc, ip), Uint32(v).ir_value(loc=loc, ip=ip)], "st.relaxed.gpu.global.u32 [$0], $1;", "l,r",
         loc, ip)


@dsl_user_op
def st_v4_u32(ptr, a: Uint32, b: Uint32, c: Uint32, d: Uint32, *, loc=None, ip=None) -> None:
    _asm(None, [_p(ptr, loc, ip)] + _ir([Uint32(a), Uint32(b), Uint32(c), Uint32(d)], loc, ip),
         "st.global.v4.u32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", loc, ip)


@dsl_user_op
def st_v4_u32_pred(ptr, a: Uint32, b: Uint32, c: Uint32, d: Uint32, pred: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [_p(ptr, loc, ip)] + _ir([Uint32(a), Uint32(b), Uint32(c), Uint32(d), Int32(pred)], loc, ip),
         "{\n.reg .pred p;\nsetp.ne.s32 p, $5, 0;\n@p st.global.v4.u32 [$0], {$1, $2, $3, $4};\n}", "l,r,r,r,r,r",
         loc, ip)


@dsl_user_op
def st_v2_u32_pred(ptr, a: Uint32, b: Uint32, pred: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [_p(ptr, loc, ip)] + _ir([Uint32(a), Uint32(b), Int32(pred)], loc, ip),
         "{\n.reg .pred p;\nsetp.ne.s32 p, $3, 0;\n@p st.global.v2.u32 [$0], {$1, $2};\n}", "l,r,r,r", loc, ip)


@dsl_user_op
def st_v2_u32_pred_a(addr: Int64, a: Uint32, b: Uint32, pred: Int32, *, loc=None, ip=None) -> None:
    """st_v2_u32_pred at a raw (generic) address: a peer rank's buffer."""
    _asm(None, [Int64(addr).ir_value(loc=loc, ip=ip)] + _ir([Uint32(a), Uint32(b), Int32(pred)], loc, ip),
         "{\n.reg .pred p;\nsetp.ne.s32 p, $3, 0;\n@p st.global.v2.u32 [$0], {$1, $2};\n}", "l,r,r,r", loc, ip)


@dsl_user_op
def st_v2_u32_pred_a_lam(addr: Int64, a: Uint32, b: Uint32, pred: Int32, *, loc=None, ip=None) -> None:
    """st_v2_u32_pred_a of four BF16 with every -0.0 (0x8000, the receiver's Lamport sentinel) stored as +0.0."""
    w = ("and.b32 lo, {0}, 0xFFFF;\nand.b32 hi, {0}, 0xFFFF0000;\nsetp.eq.b32 pl, lo, 0x8000;\n"
         "setp.eq.b32 ph, hi, 0x80000000;\nselp.b32 lo, 0, lo, pl;\nselp.b32 hi, 0, hi, ph;\nor.b32 {1}, lo, hi;\n")
    _asm(None, [Int64(addr).ir_value(loc=loc, ip=ip)] + _ir([Uint32(a), Uint32(b), Int32(pred)], loc, ip),
         "{\n.reg .pred p, pl, ph;\n.reg .b32 lo, hi, x, y;\nsetp.ne.s32 p, $3, 0;\n" + w.format("$1", "x") +
         w.format("$2", "y") + "@p st.global.v2.u32 [$0], {x, y};\n}", "l,r,r,r", loc, ip)


@dsl_user_op
def st_u8_pred(ptr, v: Uint32, pred: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [_p(ptr, loc, ip), Uint32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
         "{\n.reg .pred p;\nsetp.ne.s32 p, $2, 0;\n@p st.global.u8 [$0], $1;\n}", "l,r,r", loc, ip)


@dsl_user_op
def red_add_f32(ptr, v: Float32, *, loc=None, ip=None) -> None:
    _asm(None, [_p(ptr, loc, ip), Float32(v).ir_value(loc=loc, ip=ip)], "red.global.add.f32 [$0], $1;", "l,f", loc,
         ip)


@dsl_user_op
def red_add_f32_pred(ptr, v: Float32, pred: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [_p(ptr, loc, ip), Float32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
         "{\n.reg .pred p;\nsetp.ne.s32 p, $2, 0;\n@p red.global.add.f32 [$0], $1;\n}", "l,f,r", loc, ip)


@dsl_user_op
def red_add_v4_f32_pred(ptr, a: Float32, b: Float32, c: Float32, d: Float32, pred: Int32, *, loc=None,
                        ip=None) -> None:
    """Predicated (pred != 0) 16-byte vector fp32 atomic add (sm_90+): one L2 atomic op for 4 consecutive floats."""
    _asm(None, [_p(ptr, loc, ip)] + _ir([Float32(a), Float32(b), Float32(c), Float32(d), Int32(pred)], loc, ip),
         "{\n.reg .pred p;\nsetp.ne.s32 p, $5, 0;\n@p red.global.add.v4.f32 [$0], {$1, $2, $3, $4};\n}",
         "l,f,f,f,f,r", loc, ip)


@dsl_user_op
def red_release_add_i32(ptr, v: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [_p(ptr, loc, ip), Int32(v).ir_value(loc=loc, ip=ip)], "red.release.gpu.global.add.s32 [$0], $1;",
         "l,r", loc, ip)


@dsl_user_op
def red_relaxed_add_i32_pred(ptr, v: Int32, pred: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [_p(ptr, loc, ip), Int32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
         "{\n.reg .pred p;\nsetp.ne.s32 p, $2, 0;\n@p red.relaxed.gpu.global.add.s32 [$0], $1;\n}", "l,r,r", loc, ip)


@dsl_user_op
def atom_add_relaxed_pred(ptr, v: Int32, pred: Int32, *, loc=None, ip=None) -> Int32:
    """Predicated relaxed gpu-scope fetch-add; lanes with pred == 0 get 0 (one asm block: no scf.if join)."""
    return Int32(_asm(T.i32(), [_p(ptr, loc, ip), Int32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
                      "{\n.reg .pred p;\nsetp.ne.s32 p, $3, 0;\nmov.u32 $0, 0;\n@p atom.relaxed.gpu.global.add.s32 $0, [$1], $2;\n}",
                      "=r,l,r,r", loc, ip))


@dsl_user_op
def atom_add_acqrel(ptr, v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_p(ptr, loc, ip), Int32(v).ir_value(loc=loc, ip=ip)],
                      "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;", "=r,l,r", loc, ip))


@dsl_user_op
def make_policy_evict_first(*, loc=None, ip=None) -> Int64:
    return Int64(_asm(T.i64(), [], "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;", "=l", loc, ip, False))


@dsl_user_op
def smem_u32(ptr, *, loc=None, ip=None) -> Int32:
    """Shared-memory address of ptr as a 32-bit integer."""
    return Int32(llvm.ptrtoint(T.i32(), ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def ld_shared_i32(addr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [Int32(addr).ir_value(loc=loc, ip=ip)], "ld.shared.u32 $0, [$1];", "=r,r", loc, ip))


@dsl_user_op
def ld_shared_v2_i32(addr: Int32, *, loc=None, ip=None):
    res = _asm(llvm.StructType.get_literal([T.i32(), T.i32()]), [Int32(addr).ir_value(loc=loc, ip=ip)],
               "ld.shared.v2.b32 {$0, $1}, [$2];", "=r,=r,r", loc, ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def st_shared_i32(addr: Int32, v: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [Int32(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)], "st.shared.u32 [$0], $1;",
         "r,r", loc, ip)


@dsl_user_op
def st_shared_v2_i32(addr: Int32, a: Int32, b: Int32, *, loc=None, ip=None) -> None:
    _asm(None, _ir([Int32(addr), Int32(a), Int32(b)], loc, ip), "st.shared.v2.b32 [$0], {$1, $2};", "r,r,r", loc, ip)


@cute.jit
def spin_geq(flag_ptr, target: Int32, ns: cutlass.Constexpr):
    """Single-thread acquire spin until *flag_ptr >= target."""
    v = ld_acquire_i32(flag_ptr)
    while v < target:
        nanosleep(ns)
        v = ld_acquire_i32(flag_ptr)


@cute.jit
def wait_flag(flag_ptr, target: Int32, lane: Int32):
    """Lane 0 acquire-spins until *flag >= target, then the warp synchronizes."""
    if lane == 0:
        spin_geq(flag_ptr, target, 64)
    cute.arch.sync_warp()


# ----------------------------------------------------------------------------- async copies (TMA, bulk, gather4)
@dsl_user_op
def tma_desc_addr(atom, *, loc=None, ip=None) -> Int64:
    """Generic address of a TMA atom's descriptor (the kernel's grid-constant parameter)."""
    from cutlass.cute.typing import AddressSpace, _to_mlir_address_space
    from cutlass._mlir.dialects import cute as _cute_ir, cute_nvgpu as _cute_nvgpu_ir
    ty = _cute_ir.PtrType.get(T.i8(), _to_mlir_address_space(AddressSpace.generic), 64)
    ex = _cute_nvgpu_ir.atom_make_exec_tma(atom._trait.value, loc=loc, ip=ip)
    p = _cute_nvgpu_ir.get_tma_desc_addr(ty, ex, loc=loc, ip=ip)
    pv = p.value if hasattr(p, "value") else p
    return Int64(_cute_ir.ptrtoint(T.i64(), pv, loc=loc, ip=ip))


_TMA3H = "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
_TMA3 = "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
_TMA2H = "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
_TMA2 = "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
_BULKH = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
_BULK = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
_ELECT = ".reg .pred p;\n.reg .b32 ev;\nelect.sync ev|p, 0xffffffff;\n"


@dsl_user_op
def tma_fp4_stage(mbar: Int32, tx: Int32, dA: Int32, descA: Int64, k: Int32, row: Int32, e: Int32,
                  dSA: Int32, srcSA: Int64, dSB: Int32, srcSB: Int64, pol: Int64, *, loc=None, ip=None) -> None:
    """One elected lane: arrive + expect_tx(tx) on the stage's full barrier, the 128-row weight tile {k, row, e}
    (evict-first), its 2 KB of scales (1-D bulk, evict-first) and 2 KB of activation scales (1-D bulk)."""
    _asm(None, _ir([Int32(mbar), Int32(tx), Int32(dA), Int64(descA), Int32(k), Int32(row), Int32(e), Int32(dSA),
                    Int64(srcSA), Int32(dSB), Int64(srcSB), Int64(pol)], loc, ip),
         "{\n" + _ELECT +
         "@p mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;\n"
         "@p " + _TMA3H + " [$2], [$3, {$4, $5, $6}], [$0], $11;\n"
         "@p " + _BULKH + " [$7], [$8], 2048, [$0], $11;\n"
         "@p " + _BULK + " [$9], [$10], 2048, [$0];\n}",
         "r,r,r,l,r,r,r,r,l,r,l,l", loc, ip)


@dsl_user_op
def bulk_g2s(dst: Int32, src: Int64, nbytes: Int32, mbar: Int32, *, loc=None, ip=None) -> None:
    """One elected lane: 1-D bulk copy of nbytes (multiple of 16) gmem -> smem, completing on mbar's tx count."""
    _asm(None, _ir([Int32(dst), Int64(src), Int32(nbytes), Int32(mbar)], loc, ip),
         "{\n" + _ELECT + "@p " + _BULK + " [$0], [$1], $2, [$3];\n}", "r,l,r,r", loc, ip)


@dsl_user_op
def tma_bf16_stage(mbar: Int32, tx: Int32, dA: Int32, descA: Int64, kA: Int32, rowA: Int32, dB: Int32, descB: Int64,
                   kB: Int32, rowB: Int32, pol: Int64, *, loc=None, ip=None) -> None:
    """One elected lane: arrive + expect_tx(tx), the weight tile {kA, rowA} (evict-first) and the token tile {kB, rowB}
    (rows past the tensor's M are zero-filled). The DSL builds 2-D maps for (rows, K, 1) tensors (the unit mode
    has stride 0)."""
    _asm(None, _ir([Int32(mbar), Int32(tx), Int32(dA), Int64(descA), Int32(kA), Int32(rowA), Int32(dB), Int64(descB),
                    Int32(kB), Int32(rowB), Int64(pol)], loc, ip),
         "{\n" + _ELECT +
         "@p mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;\n"
         "@p " + _TMA2H + " [$2], [$3, {$4, $5}], [$0], $10;\n"
         "@p " + _TMA2 + " [$6], [$7, {$8, $9}], [$0];\n}",
         "r,r,r,l,r,r,r,l,r,r,l", loc, ip)


@dsl_user_op
def gather4(dst: Int32, tmap: Int64, col: Int32, r0: Int32, r1: Int32, r2: Int32, r3: Int32, mbar: Int32,
            pred: Int32, *, loc=None, ip=None):
    """(pred != 0) TMA tile::gather4: rows r0..r3, bytes [col, col + 128) of the 2-D map -> 4 x 128 B at dst."""
    _asm(None, _ir([Int32(dst), Int64(tmap), Int32(col), Int32(r0), Int32(r1), Int32(r2), Int32(r3), Int32(mbar),
                    Int32(pred)], loc, ip),
         "{\n.reg .pred q;\nsetp.ne.s32 q, $8, 0;\n"
         "@q cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
         "[$0], [$1, {$2, $3, $4, $5, $6}], [$7];\n}",
         "r,l,r,r,r,r,r,r,r", loc, ip)


@dsl_user_op
def mbar_arrive_expect_tx(mbar: Int32, tx: Int32, *, loc=None, ip=None) -> None:
    """One elected lane: arrive + expect_tx(tx)."""
    _asm(None, _ir([Int32(mbar), Int32(tx)], loc, ip),
         "{\n" + _ELECT + "@p mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;\n}", "r,r", loc, ip)


@dsl_user_op
def prefetch_tensormap(addr: Int64, *, loc=None, ip=None) -> None:
    _asm(None, [Int64(addr).ir_value(loc=loc, ip=ip)], "prefetch.tensormap [$0];", "l", loc, ip)


# ----------------------------------------------------------------------------- tcgen05
DESC_HI_AB = 0x40004040   # smem descriptor high word of A / B stages: SBO 1024 B (8 rows x 128 B), version 1, SWIZZLE_128B
DESC_HI_SF = 0x4008       # ... of the scale-factor stages (tcgen05.cp 32x128b.warpx4 sources): SBO 128 B, version 1
IDESC_FP4 = 0x08000480    # kind::mxf4nvf4: E2M1 x E2M1, K-major A / B, M = 128, e4m3 scales; | (N >> 3) << 17
IDESC_BF16 = 0x08000490   # kind::f16: BF16 x BF16 -> F32, K-major A / B, M = 128; | (N >> 3) << 17

_SF_CP = """
@p tcgen05.cp.cta_group::1.32x128b.warpx4 [{t}], d0;
@p tcgen05.cp.cta_group::1.32x128b.warpx4 [{t}+4], d1;
@p tcgen05.cp.cta_group::1.32x128b.warpx4 [{t}+8], d2;
@p tcgen05.cp.cta_group::1.32x128b.warpx4 [{t}+12], d3;"""


def _sf_descs(lo):
    return ("mov.b32 hsf, " + hex(DESC_HI_SF) + ";\n"
            "mov.b64 d0, {" + lo + ", hsf};\n"
            "add.s64 d1, d0, 32;\nadd.s64 d2, d0, 64;\nadd.s64 d3, d0, 96;")


def _ab_descs(alo, blo):
    return ("mov.b32 hab, " + hex(DESC_HI_AB) + ";\n"
            "mov.b64 a0, {" + alo + ", hab};\nmov.b64 b0, {" + blo + ", hab};\n"
            "add.s64 a1, a0, 2;\nadd.s64 a2, a0, 4;\nadd.s64 a3, a0, 6;\n"
            "add.s64 b1, b0, 2;\nadd.s64 b2, b0, 4;\nadd.s64 b3, b0, 6;")


_DECL = """.reg .pred p, pacc, pt;
.reg .b32 hsf, hab, ev;
.reg .b64 d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, b2, b3;
elect.sync ev|p, 0xffffffff;
setp.eq.u32 pt, 0, 0;"""

_MMA4_FP4 = """
@p tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [{d}], a0, b0, {i}, [{sa}], [{sb}], pacc;
@p tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [{d}], a1, b1, {i}, [{sa}+4], [{sb}+4], pt;
@p tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [{d}], a2, b2, {i}, [{sa}+8], [{sb}+8], pt;
@p tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [{d}], a3, b3, {i}, [{sa}+12], [{sb}+12], pt;"""

_MMA4_BF16 = """
@p tcgen05.mma.cta_group::1.kind::f16 [{d}], a0, b0, {i}, pacc;
@p tcgen05.mma.cta_group::1.kind::f16 [{d}], a1, b1, {i}, pt;
@p tcgen05.mma.cta_group::1.kind::f16 [{d}], a2, b2, {i}, pt;
@p tcgen05.mma.cta_group::1.kind::f16 [{d}], a3, b3, {i}, pt;"""


@dsl_user_op
def umma_fp4_stage(d: Int32, alo: Int32, blo: Int32, sfalo: Int32, sfblo: Int32, tsfa: Int32, tsfb: Int32,
                   acc: Int32, idesc: Int32, empty_addr: Int32, *, loc=None, ip=None) -> None:
    """One FP4 stage on one elected lane: SFA and SFB (2 KB each) into TMEM (tsfa, tsfb), 4 K = 64 block-scaled MMAs
    (accumulate unless acc == 0 for the first), commit to the stage's empty barrier."""
    body = ("{\n" + _DECL + "\nsetp.ne.s32 pacc, $7, 0;\n"
            + _sf_descs("$3") + _SF_CP.format(t="$5")
            + "\n" + _sf_descs("$4") + _SF_CP.format(t="$6")
            + "\n" + _ab_descs("$1", "$2") + _MMA4_FP4.format(d="$0", i="$8", sa="$5", sb="$6")
            + "\n@p tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$9];\n}")
    _asm(None, _ir([Int32(v) for v in (d, alo, blo, sfalo, sfblo, tsfa, tsfb, acc, idesc, empty_addr)], loc, ip),
         body, "r,r,r,r,r,r,r,r,r,r", loc, ip)


@dsl_user_op
def umma_fp4_stage_nc(d: Int32, alo: Int32, blo: Int32, sfalo: Int32, sfblo: Int32, tsfa: Int32, tsfb: Int32,
                      acc: Int32, idesc: Int32, *, loc=None, ip=None) -> None:
    """umma_fp4_stage without the commit (the stage is released by a later commit)."""
    body = ("{\n" + _DECL + "\nsetp.ne.s32 pacc, $7, 0;\n"
            + _sf_descs("$3") + _SF_CP.format(t="$5")
            + "\n" + _sf_descs("$4") + _SF_CP.format(t="$6")
            + "\n" + _ab_descs("$1", "$2") + _MMA4_FP4.format(d="$0", i="$8", sa="$5", sb="$6") + "\n}")
    _asm(None, _ir([Int32(v) for v in (d, alo, blo, sfalo, sfblo, tsfa, tsfb, acc, idesc)], loc, ip),
         body, "r,r,r,r,r,r,r,r,r", loc, ip)


@dsl_user_op
def umma_bf16_stage(d: Int32, alo: Int32, blo: Int32, acc: Int32, idesc: Int32, empty_addr: Int32, *, loc=None,
                    ip=None) -> None:
    """One BF16 stage (K = 64) on one elected lane: 4 K = 16 MMAs, commit to the stage's empty barrier."""
    body = ("{\n" + _DECL + "\nsetp.ne.s32 pacc, $3, 0;\n"
            + _ab_descs("$1", "$2") + _MMA4_BF16.format(d="$0", i="$4")
            + "\n@p tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$5];\n}")
    _asm(None, _ir([Int32(v) for v in (d, alo, blo, acc, idesc, empty_addr)], loc, ip), body, "r,r,r,r,r,r", loc, ip)


@dsl_user_op
def umma_commit(mbar: Int32, *, loc=None, ip=None) -> None:
    """One elected lane: tcgen05.commit to mbar (arrives once every prior tcgen05 op of this thread completed)."""
    _asm(None, [Int32(mbar).ir_value(loc=loc, ip=ip)],
         "{\n" + _ELECT + "@p tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0];\n}", "r",
         loc, ip)


@dsl_user_op
def tmem_ld16(taddr: Int32, *, loc=None, ip=None):
    """tcgen05.ld 32x32b.x16: this thread's TMEM lane, 16 consecutive fp32 columns from taddr; waits for the load."""
    res = _asm(llvm.StructType.get_literal([T.f32()] * 16), [Int32(taddr).ir_value(loc=loc, ip=ip)],
               "tcgen05.ld.sync.aligned.32x32b.x16.b32 {$0, $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, "
               "$14, $15}, [$16];\ntcgen05.wait::ld.sync.aligned;",
               ",".join(["=f"] * 16) + ",r", loc, ip)
    return [Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(16)]


@dsl_user_op
def mbar_wait(mbar: Int32, phase: Int32, *, loc=None, ip=None) -> None:
    """Spin until the mbarrier's phase with parity `phase` completed (try_wait.parity loop)."""
    _asm(None, _ir([Int32(mbar), Int32(phase)], loc, ip),
         "{\n.reg .pred w;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 w, [$0], $1;\n@!w bra WAIT_%=;\n}",
         "r,r", loc, ip)


@dsl_user_op
def mbar_arrive(mbar: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [Int32(mbar).ir_value(loc=loc, ip=ip)], "mbarrier.arrive.shared::cta.b64 _, [$0];", "r", loc, ip)


@dsl_user_op
def mbar_init(mbar: Int32, count: Int32, *, loc=None, ip=None) -> None:
    _asm(None, _ir([Int32(mbar), Int32(count)], loc, ip), "mbarrier.init.shared::cta.b64 [$0], $1;", "r,r", loc, ip)


@dsl_user_op
def named_bar(bar_id: int, nthreads: int, *, loc=None, ip=None) -> None:
    _asm(None, [], f"bar.sync {bar_id}, {nthreads};", "", loc, ip)


# ----------------------------------------------------------------------------- routing / quantization math
def e_of(lane_u, j):
    """Expert id (Uint32) of slot j in lane lane_u: lane l holds experts 8 l .. 8 l + 7."""
    return lane_u * Uint32(8) + Uint32(j)


def slot_of(ge):
    return ge & Uint32(7)


def lane_of(ge):
    return ge >> 3


@cute.jit
def top8_redux(lane: Int32, scs, sigs):
    """Warp-cooperative exact top-8 (bsmoe_small's TOP8_LEAN): each lane holds the ordered 32-bit score keys of experts
    8 lane .. 8 lane + 7; a round takes the warp max key and the lowest expert id holding it (the TRT-LLM tie-break),
    kills it. Returns (expert, weight = s_k / sum s * 2.5) held by lane r < 8 = winner r."""
    k = []
    for j in cutlass.range_constexpr(8):
        b = f32_bits(scs[j])
        k.append(sel_u32((b & Uint32(0x80000000)) != Uint32(0), ~b, b | Uint32(0x80000000)))
    k0 = k[0]
    k1 = k[1]
    k2 = k[2]
    k3 = k[3]
    k4 = k[4]
    k5 = k[5]
    k6 = k[6]
    k7 = k[7]
    ee = Int32(0)
    lane_u = Uint32(lane)
    nf = Uint32(0xFFFF)
    for r in cutlass.range(TOPK_, unroll=1):
        lm = umax32(umax32(umax32(k0, k1), umax32(k2, k3)), umax32(umax32(k4, k5), umax32(k6, k7)))
        gm = Uint32(cute.arch.warp_redux_sync(lm, "umax"))
        c0 = sel_u32(k0 == gm, e_of(lane_u, 0), nf)
        c1 = sel_u32(k1 == gm, e_of(lane_u, 1), nf)
        c2 = sel_u32(k2 == gm, e_of(lane_u, 2), nf)
        c3 = sel_u32(k3 == gm, e_of(lane_u, 3), nf)
        c4 = sel_u32(k4 == gm, e_of(lane_u, 4), nf)
        c5 = sel_u32(k5 == gm, e_of(lane_u, 5), nf)
        c6 = sel_u32(k6 == gm, e_of(lane_u, 6), nf)
        c7 = sel_u32(k7 == gm, e_of(lane_u, 7), nf)
        me = umin32(umin32(umin32(c0, c1), umin32(c2, c3)), umin32(umin32(c4, c5), umin32(c6, c7)))
        ge = Uint32(cute.arch.warp_redux_sync(me, "umin"))
        jw = slot_of(ge)
        own = lane_of(ge) == lane_u
        k0 = sel_u32(own & (jw == Uint32(0)), Uint32(0), k0)
        k1 = sel_u32(own & (jw == Uint32(1)), Uint32(0), k1)
        k2 = sel_u32(own & (jw == Uint32(2)), Uint32(0), k2)
        k3 = sel_u32(own & (jw == Uint32(3)), Uint32(0), k3)
        k4 = sel_u32(own & (jw == Uint32(4)), Uint32(0), k4)
        k5 = sel_u32(own & (jw == Uint32(5)), Uint32(0), k5)
        k6 = sel_u32(own & (jw == Uint32(6)), Uint32(0), k6)
        k7 = sel_u32(own & (jw == Uint32(7)), Uint32(0), k7)
        ee = sel_i32(lane == r, ge.to(Int32), ee)
    # winner r's sigmoid from its owner lane's slot; the weight sum over lanes 0..7 by 3 xor steps. Lanes >= 8: weight
    # 1.0 and sum 8 x 0.125 = 1.0 (normal, non-zero operands keep the division on its fast path)
    ee_u = Uint32(ee)
    src = lane_of(ee_u).to(Int32)
    jw_l = slot_of(ee_u)
    gs = []
    for j in cutlass.range_constexpr(8):
        gs.append(cute.arch.shuffle_sync(sigs[j], src))
    sgw = gs[0]
    for j in cutlass.range_constexpr(1, 8):
        sgw = sel_f32(jw_l == Uint32(j), gs[j], sgw)
    is_w = lane < TOPK_
    ew = sel_f32(is_w, sgw, Float32(1.0))
    part = sel_f32(is_w, sgw, Float32(0.125))
    part = part + cute.arch.shuffle_sync_bfly(part, 1)
    part = part + cute.arch.shuffle_sync_bfly(part, 2)
    part = part + cute.arch.shuffle_sync_bfly(part, 4)
    return ee, ew * Float32(2.5) / part


TOPK_ = 8


@cute.jit
def quant16(ps, act_scale_inv: Float32):
    """NVFP4 of 16 bf16 (8 packed words) under the static global scale (FlashInfer fp4_quantize):
    (8 code bytes as u64, e4m3 scale bits)."""
    xv = []
    amax = Float32(0.0)
    for j in cutlass.range_constexpr(8):
        lo = bf16x2_lo(ps[j])
        hi = bf16x2_hi(ps[j])
        xv.append(lo)
        xv.append(hi)
        amax = cute.arch.fmax(amax, cmath.absf(lo))
        amax = cute.arch.fmax(amax, cmath.absf(hi))
    sfv = act_scale_inv * (amax * rcp_ftz(Float32(6.0)))
    sfbits = cvt_e4m3_bits(sfv)
    sf_f = e4m3_bits_to_f32(sfbits)
    scale = Float32(0.0)
    if amax != Float32(0.0):
        scale = rcp_ftz(sf_f * rcp_ftz(act_scale_inv))
    qword = Uint64(0)
    for j in cutlass.range_constexpr(8):
        b = cvt_e2m1x2(xv[2 * j] * scale, xv[2 * j + 1] * scale)
        qword = qword | (b.to(Uint64) << (8 * j))
    return qword, sfbits


@dsl_user_op
def st_f32_pred(ptr, v: Float32, pred: Int32, *, loc=None, ip=None) -> None:
    """Predicated (pred != 0) fp32 store."""
    _asm(None, [_p(ptr, loc, ip), Float32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
         "{\n.reg .pred p;\nsetp.ne.s32 p, $2, 0;\n@p st.global.f32 [$0], $1;\n}", "l,f,r", loc, ip)


@dsl_user_op
def st_f32(ptr, v: Float32, *, loc=None, ip=None) -> None:
    _asm(None, [_p(ptr, loc, ip), Float32(v).ir_value(loc=loc, ip=ip)], "st.global.f32 [$0], $1;", "l,f", loc, ip)


@dsl_user_op
def st_v2_u32(ptr, a: Uint32, b: Uint32, *, loc=None, ip=None) -> None:
    _asm(None, [_p(ptr, loc, ip)] + _ir([Uint32(a), Uint32(b)], loc, ip), "st.global.v2.u32 [$0], {$1, $2};", "l,r,r",
         loc, ip)


@dsl_user_op
def red_add_v4_f32(ptr, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> None:
    """16-byte vector fp32 atomic add (unconditional: padding lanes add zeros to a valid address)."""
    _asm(None, [_p(ptr, loc, ip)] + _ir([Float32(a), Float32(b), Float32(c), Float32(d)], loc, ip),
         "red.global.add.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f", loc, ip)


@dsl_user_op
def red_add_v2_f16x2(ptr, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> None:
    """8-byte vector fp16 atomic add of 4 consecutive halves: fp16(a), fp16(b), fp16(c), fp16(d) (RN conversions)."""
    _asm(None, [_p(ptr, loc, ip)] + _ir([Float32(a), Float32(b), Float32(c), Float32(d)], loc, ip),
         "{\n.reg .b32 h0, h1;\ncvt.rn.f16x2.f32 h0, $2, $1;\ncvt.rn.f16x2.f32 h1, $4, $3;\n"
         "red.global.add.noftz.v2.f16x2 [$0], {h0, h1};\n}", "l,f,f,f,f", loc, ip)


@dsl_user_op
def prmt_b32(a: Uint32, b: Uint32, sel: Uint32, *, loc=None, ip=None) -> Uint32:
    """prmt.b32: bytes of {b, a} (a = bytes 0-3, b = 4-7) picked by the 4 selector nibbles of sel."""
    return Uint32(_asm(T.i32(), [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip),
                                 Uint32(sel).ir_value(loc=loc, ip=ip)], "prmt.b32 $0, $1, $2, $3;", "=r,r,r,r", loc, ip,
                       False))


@dsl_user_op
def red_add_v2_f16x2_bf(ptr, r0: Uint32, r1: Uint32, w: Float32, *, loc=None, ip=None) -> None:
    """8-byte vector fp16 atomic add of w * (4 bf16 values packed in r0 (lo, hi), r1 (lo, hi)), the products in fp32
    and rounded to fp16 (RN)."""
    _asm(None, [_p(ptr, loc, ip)] + _ir([Uint32(r0), Uint32(r1), Float32(w)], loc, ip),
         "{\n.reg .b32 x0, x1, x2, x3, h0, h1;\n.reg .f32 f0, f1, f2, f3;\n"
         "shl.b32 x0, $1, 16;\nand.b32 x1, $1, 0xFFFF0000;\nshl.b32 x2, $2, 16;\nand.b32 x3, $2, 0xFFFF0000;\n"
         "mov.b32 f0, x0;\nmov.b32 f1, x1;\nmov.b32 f2, x2;\nmov.b32 f3, x3;\n"
         "mul.rn.f32 f0, f0, $3;\nmul.rn.f32 f1, f1, $3;\nmul.rn.f32 f2, f2, $3;\nmul.rn.f32 f3, f3, $3;\n"
         "cvt.rn.f16x2.f32 h0, f1, f0;\ncvt.rn.f16x2.f32 h1, f3, f2;\n"
         "red.global.add.noftz.v2.f16x2 [$0], {h0, h1};\n}", "l,r,r,f", loc, ip)


@dsl_user_op
def mul2_f32(a0: Float32, a1: Float32, b0: Float32, b1: Float32, *, loc=None, ip=None):
    """(a0 * b0, a1 * b1) by one mul.rn.f32x2 (FMUL2, sm_100+): the same IEEE results as two mul.rn.f32."""
    res = _asm(llvm.StructType.get_literal([T.f32()] * 2), _ir([Float32(a0), Float32(a1), Float32(b0), Float32(b1)], loc, ip),
               "{\n.reg .b64 x, y, z;\nmov.b64 x, {$2, $3};\nmov.b64 y, {$4, $5};\nmul.rn.f32x2 z, x, y;\n"
               "mov.b64 {$0, $1}, z;\n}", "=f,=f,f,f,f,f", loc, ip)
    return (Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)))


@dsl_user_op
def red_add_v2_f16x2_bf2(ptr, r0: Uint32, r1: Uint32, w: Float32, *, loc=None, ip=None) -> None:
    """red_add_v2_f16x2_bf with the 4 products by 2 mul.rn.f32x2 (same bits)."""
    _asm(None, [_p(ptr, loc, ip)] + _ir([Uint32(r0), Uint32(r1), Float32(w)], loc, ip),
         "{\n.reg .b32 x0, x1, x2, x3, h0, h1;\n.reg .b64 p01, p23, ww;\n"
         "shl.b32 x0, $1, 16;\nand.b32 x1, $1, 0xFFFF0000;\nshl.b32 x2, $2, 16;\nand.b32 x3, $2, 0xFFFF0000;\n"
         "mov.b64 p01, {x0, x1};\nmov.b64 p23, {x2, x3};\nmov.b64 ww, {$3, $3};\n"
         "mul.rn.f32x2 p01, p01, ww;\nmul.rn.f32x2 p23, p23, ww;\n"
         "mov.b64 {x0, x1}, p01;\nmov.b64 {x2, x3}, p23;\n"
         "cvt.rn.f16x2.f32 h0, x1, x0;\ncvt.rn.f16x2.f32 h1, x3, x2;\n"
         "red.global.add.noftz.v2.f16x2 [$0], {h0, h1};\n}", "l,r,r,f", loc, ip)


@dsl_user_op
def e4m3_and_f32(a: Float32, *, loc=None, ip=None):
    """(E4M3 (RN, satfinite) bits of a, their exact value as fp32) by the hardware e4m3x2 -> f16x2 conversion."""
    res = _asm(llvm.StructType.get_literal([T.i32(), T.f32()]), [Float32(a).ir_value(loc=loc, ip=ip)],
               "{\n.reg .b16 t, lo16, hi16;\n.reg .b32 h;\ncvt.rn.satfinite.e4m3x2.f32 t, $2, $2;\n"
               "cvt.rn.f16x2.e4m3x2 h, t;\nmov.b32 {lo16, hi16}, h;\ncvt.f32.f16 $1, lo16;\n"
               "cvt.u32.u16 $0, t;\nand.b32 $0, $0, 255;\n}", "=r,=f,f", loc, ip)
    return (Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)))


@dsl_user_op
def st_u8_xor_lt(ptr, v: Uint32, c: int, lim: Int32, *, loc=None, ip=None) -> None:
    """if c < lim: byte v at (ptr ^ (c << 4)) + 128 c (c a constant; the caller's ptr has the swizzle bits 4-6 set)."""
    _asm(None, [_p(ptr, loc, ip), Uint32(v).ir_value(loc=loc, ip=ip), Int32(lim).ir_value(loc=loc, ip=ip)],
         "{\n.reg .pred p;\n.reg .b64 a;\nsetp.lt.s32 p, %d, $2;\nxor.b64 a, $0, %d;\n@p st.global.u8 [a+%d], $1;\n}"
         % (c, c << 4, 128 * c), "l,r,r", loc, ip)


@dsl_user_op
def st_u8_off_lt(ptr, v: Uint32, c: int, off: int, lim: Int32, *, loc=None, ip=None) -> None:
    """if c < lim: byte v at ptr + off (constants c, off)."""
    _asm(None, [_p(ptr, loc, ip), Uint32(v).ir_value(loc=loc, ip=ip), Int32(lim).ir_value(loc=loc, ip=ip)],
         "{\n.reg .pred p;\nsetp.lt.s32 p, %d, $2;\n@p st.global.u8 [$0+%d], $1;\n}" % (c, off), "l,r,r", loc, ip)


@dsl_user_op
def ld_v4_f16_cg(ptr, *, loc=None, ip=None):
    """8-byte L2 load of 4 consecutive halves, widened to fp32."""
    res = _asm(llvm.StructType.get_literal([T.f32()] * 4), [_p(ptr, loc, ip)],
               "{\n.reg .b32 h0, h1;\n.reg .f16 x0, x1, x2, x3;\nld.global.cg.v2.b32 {h0, h1}, [$4];\n"
               "mov.b32 {x0, x1}, h0;\nmov.b32 {x2, x3}, h1;\n"
               "cvt.f32.f16 $0, x0;\ncvt.f32.f16 $1, x1;\ncvt.f32.f16 $2, x2;\ncvt.f32.f16 $3, x3;\n}",
               "=f,=f,=f,=f,l", loc, ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def st_f16(ptr, v: Float32, *, loc=None, ip=None) -> None:
    """2-byte store of fp16(v) (RN)."""
    _asm(None, [_p(ptr, loc, ip), Float32(v).ir_value(loc=loc, ip=ip)],
         "{\n.reg .f16 h;\ncvt.rn.f16.f32 h, $1;\nst.global.b16 [$0], h;\n}", "l,f", loc, ip)


@dsl_user_op
def st_relaxed_u32_pred(ptr, v: Uint32, pred: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [_p(ptr, loc, ip), Uint32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
         "{\n.reg .pred p;\nsetp.ne.s32 p, $2, 0;\n@p st.relaxed.gpu.global.u32 [$0], $1;\n}", "l,r,r", loc, ip)


@dsl_user_op
def tma_g1_stage(mbar: Int32, tx: Int32, dA: Int32, descA: Int64, k: Int32, row: Int32, e: Int32,
                 dSA: Int32, srcSA: Int64, dSB: Int32, srcSB: Int64, dB: Int32, descB: Int64, kb: Int32, slot: Int32,
                 pol: Int64, *, loc=None, ip=None) -> None:
    """One elected lane, one G1 stage: arrive + expect_tx(tx); the W13 tile {k, row, e} + its 2 KB of scales
    (evict-first); the unit's activation scales (2 KB, 1-D bulk) and its B tile {kb, 0, slot} (3-D map)."""
    _asm(None, _ir([Int32(mbar), Int32(tx), Int32(dA), Int64(descA), Int32(k), Int32(row), Int32(e), Int32(dSA),
                    Int64(srcSA), Int32(dSB), Int64(srcSB), Int32(dB), Int64(descB), Int32(kb), Int32(slot),
                    Int64(pol)], loc, ip),
         "{\n" + _ELECT + ".reg .b32 z;\nmov.b32 z, 0;\n"
         "@p mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;\n"
         "@p " + _TMA3H + " [$2], [$3, {$4, $5, $6}], [$0], $15;\n"
         "@p " + _BULKH + " [$7], [$8], 2048, [$0], $15;\n"
         "@p " + _BULK + " [$9], [$10], 2048, [$0];\n"
         "@p " + _TMA3 + " [$11], [$12, {$13, z, $14}], [$0];\n}",
         "r,r,r,l,r,r,r,r,l,r,l,r,l,r,r,l", loc, ip)


@dsl_user_op
def cp_async16(dst: Int32, src: Int64, *, loc=None, ip=None) -> None:
    """cp.async.cg 16 B global -> shared (L2 only, generic proxy)."""
    _asm(None, _ir([Int32(dst), Int64(src)], loc, ip), "cp.async.cg.shared.global [$0], [$1], 16;", "r,l", loc, ip)


@dsl_user_op
def cp_async4(dst: Int32, src: Int64, *, loc=None, ip=None) -> None:
    """cp.async.ca 4 B global -> shared."""
    _asm(None, _ir([Int32(dst), Int64(src)], loc, ip), "cp.async.ca.shared.global [$0], [$1], 4;", "r,l", loc, ip)


@dsl_user_op
def cp_async_arrive_noinc(mbar: Int32, *, loc=None, ip=None) -> None:
    """Arrive on mbar once all of this thread's prior cp.asyncs completed (no pending-count increment)."""
    _asm(None, [Int32(mbar).ir_value(loc=loc, ip=ip)], "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];", "r",
         loc, ip)


@dsl_user_op
def fence_proxy_async_smem(*, loc=None, ip=None) -> None:
    """fence.proxy.async.shared::cta: generic-proxy smem writes (cp.async) -> this thread's later async-proxy reads."""
    _asm(None, [], "fence.proxy.async.shared::cta;", "", loc, ip)


@dsl_user_op
def tma_w_stage(mbar: Int32, tx: Int32, dA: Int32, descA: Int64, k: Int32, row: Int32, e: Int32, dSA: Int32,
                srcSA: Int64, pol: Int64, *, loc=None, ip=None) -> None:
    """One elected lane: arrive + expect_tx(tx), the weight tile {k, row, e} + its 2 KB of scales (evict-first)."""
    _asm(None, _ir([Int32(mbar), Int32(tx), Int32(dA), Int64(descA), Int32(k), Int32(row), Int32(e), Int32(dSA),
                    Int64(srcSA), Int64(pol)], loc, ip),
         "{\n" + _ELECT +
         "@p mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;\n"
         "@p " + _TMA3H + " [$2], [$3, {$4, $5, $6}], [$0], $9;\n"
         "@p " + _BULKH + " [$7], [$8], 2048, [$0], $9;\n}",
         "r,r,r,l,r,r,r,r,l,l", loc, ip)


@dsl_user_op
def atom_add_keep(ptr, v: Int32, pred: Int32, old: Int32, *, loc=None, ip=None) -> Int32:
    """Predicated (pred != 0) relaxed gpu-scope fetch-add returning the previous value (pred == 0: `old`). The address
    is lane-dependent for the predicated-off lanes (base + 4 laneid), so ptxas does not turn the atomic into a
    warp-aggregated one (vote / leader atomic / shuffle of the result right behind it: a scoreboard wait for the whole
    round trip at the claim, ~0.6 us per item). bsmoe_big's atom_add_keep."""
    return Int32(_asm(T.i32(), [_p(ptr, loc, ip)] + _ir([Int32(v), Int32(pred), Int32(old)], loc, ip),
                      "{\n.reg .pred p;\n.reg .b32 l, o;\n.reg .b64 ad;\nsetp.ne.s32 p, $3, 0;\nmov.u32 $0, $4;\n"
                      "mov.u32 l, %laneid;\nselp.b32 o, 0, l, p;\nmad.wide.u32 ad, o, 4, $1;\n"
                      "@p atom.relaxed.gpu.global.add.s32 $0, [ad], $2;\n}",
                      "=r,l,r,r,r", loc, ip))


@dsl_user_op
def tma_prefetch_box2(desc: Int64, c0: Int32, c1: Int32, pred: Int32, *, loc=None, ip=None) -> None:
    """(pred != 0) L2 prefetch of the box {c0, c1} of a 2-D TMA map (the BF16 weights' maps; no smem, no barrier)."""
    _asm(None, _ir([Int64(desc), Int32(c0), Int32(c1), Int32(pred)], loc, ip),
         "{\n.reg .pred p;\nsetp.ne.s32 p, $3, 0;\n"
         "@p cp.async.bulk.prefetch.tensor.2d.L2.global.tile [$0, {$1, $2}];\n}",
         "l,r,r,r", loc, ip)


@dsl_user_op
def tma_prefetch_w(descA: Int64, k: Int32, row: Int32, e: Int32, srcSA: Int64, pred: Int32, *, loc=None,
                   ip=None) -> None:
    """(pred != 0) L2 prefetch of a weight box {k, row, e} (TMA tensor prefetch) and its 2 KB of scales."""
    _asm(None, _ir([Int64(descA), Int32(k), Int32(row), Int32(e), Int64(srcSA), Int32(pred)], loc, ip),
         "{\n.reg .pred p;\nsetp.ne.s32 p, $5, 0;\n"
         "@p cp.async.bulk.prefetch.tensor.3d.L2.global.tile [$0, {$1, $2, $3}];\n"
         "@p cp.async.bulk.prefetch.L2.global [$4], 2048;\n}",
         "l,r,r,r,l,r", loc, ip)


@dsl_user_op
def atom_add_acqrel_pred(ptr, v: Int32, pred: Int32, *, loc=None, ip=None) -> Int32:
    """Predicated (pred != 0) acq_rel gpu-scope fetch-add; -1 when pred == 0."""
    return Int32(_asm(T.i32(), [_p(ptr, loc, ip), Int32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
                      "{\n.reg .pred p;\nsetp.ne.s32 p, $3, 0;\nmov.u32 $0, -1;\n@p atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;\n}",
                      "=r,l,r,r", loc, ip))


@dsl_user_op
def atom_add_shared(addr: Int32, v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [Int32(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
                      "atom.shared.add.u32 $0, [$1], $2;", "=r,r,r", loc, ip))


@dsl_user_op
def st_u16(ptr, v: Uint32, *, loc=None, ip=None) -> None:
    _asm(None, [_p(ptr, loc, ip), Uint32(v).ir_value(loc=loc, ip=ip)], "st.global.u16 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def tma_a_expect(mbar: Int32, tx: Int32, dst: Int32, desc: Int64, k: Int32, row: Int32, pol: Int64, *, loc=None,
                 ip=None) -> None:
    """One elected lane: arrive + expect_tx(tx) on mbar and the weight box {k, row} (evict-first) into dst; the
    stage's other bytes (the token tile, tma_b2d) follow."""
    _asm(None, _ir([Int32(mbar), Int32(tx), Int32(dst), Int64(desc), Int32(k), Int32(row), Int64(pol)], loc, ip),
         "{\n" + _ELECT +
         "@p mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;\n"
         "@p " + _TMA2H + " [$2], [$3, {$4, $5}], [$0], $6;\n}",
         "r,r,r,l,r,r,l", loc, ip)


@dsl_user_op
def tma_b2d(dst: Int32, desc: Int64, k: Int32, row: Int32, mbar: Int32, *, loc=None, ip=None) -> None:
    """One elected lane: the token box {k, row} into dst on mbar (its expect_tx was armed by tma_a_expect)."""
    _asm(None, _ir([Int32(dst), Int64(desc), Int32(k), Int32(row), Int32(mbar)], loc, ip),
         "{\n" + _ELECT + "@p " + _TMA2 + " [$0], [$1, {$2, $3}], [$4];\n}", "r,l,r,r,r", loc, ip)


@dsl_user_op
def tma_w2d(dst: Int32, desc: Int64, k: Int32, row: Int32, mbar: Int32, pol: Int64, *, loc=None, ip=None) -> None:
    """One elected lane: a 2-D TMA box {k, row} into dst on mbar (evict-first); the stage's expect_tx is the caller's."""
    _asm(None, _ir([Int32(dst), Int64(desc), Int32(k), Int32(row), Int32(mbar), Int64(pol)], loc, ip),
         "{\n" + _ELECT + "@p " + _TMA2H + " [$0], [$1, {$2, $3}], [$4], $5;\n}", "r,l,r,r,r,l", loc, ip)


@dsl_user_op
def ld_v4_f32_cg_pred(ptr, pred: Int32, *, loc=None, ip=None):
    """Predicated (pred != 0) 16-byte L2 load; zeros when pred == 0."""
    res = _asm(llvm.StructType.get_literal([T.f32()] * 4), [_p(ptr, loc, ip), Int32(pred).ir_value(loc=loc, ip=ip)],
               "{\n.reg .pred p;\nsetp.ne.s32 p, $5, 0;\nmov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0;\n"
               "@p ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];\n}", "=f,=f,=f,=f,l,r", loc, ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_v4_b32_cg_addr(addr: Int64, *, loc=None, ip=None):
    """16-byte L2 load (ld.global.cg) at a raw global address."""
    res = _asm(llvm.StructType.get_literal([T.i32()] * 4), [Int64(addr).ir_value(loc=loc, ip=ip)],
               "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc, ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def st_v4_b32_addr(addr: Int64, a: Uint32, b: Uint32, c: Uint32, d: Uint32, *, loc=None, ip=None) -> None:
    """16-byte store at a raw global address (a peer's symmetric buffer included)."""
    _asm(None, [Int64(addr).ir_value(loc=loc, ip=ip)] + [Uint32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
         "st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", loc, ip)


@dsl_user_op
def f16x2_to_bf16x2_nz(w: Uint32, *, loc=None, ip=None) -> Uint32:
    """Two FP16 halves -> two BF16 (RN through FP32: the finalize's rounding, ld_v4_f16_cg + pack_bf16x2) with every
    -0.0 sent as +0.0 (the receiver's Lamport sentinel)."""
    return Uint32(_asm(T.i32(), [Uint32(w).ir_value(loc=loc, ip=ip)],
                       "{\n.reg .f16 l, h;\n.reg .f32 fl, fh;\n.reg .b32 r, lo, hi;\n.reg .pred pl, ph;\n"
                       "mov.b32 {l, h}, $1;\ncvt.f32.f16 fl, l;\ncvt.f32.f16 fh, h;\ncvt.rn.bf16x2.f32 r, fh, fl;\n"
                       "and.b32 lo, r, 0xFFFF;\nand.b32 hi, r, 0xFFFF0000;\nsetp.eq.b32 pl, lo, 0x8000;\n"
                       "setp.eq.b32 ph, hi, 0x80000000;\nselp.b32 lo, 0, lo, pl;\nselp.b32 hi, 0, hi, ph;\n"
                       "or.b32 $0, lo, hi;\n}", "=r,r", loc, ip))
