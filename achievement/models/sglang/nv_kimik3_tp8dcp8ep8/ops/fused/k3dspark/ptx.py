"""Inline-PTX helpers for the CuTe-DSL kernels of this solution (raw 64-bit global addresses as Int64, 32-bit shared
addresses as Int32, all register values as Int32 / Float32 bit patterns).

Naming: ``ld_*`` / ``st_*`` global memory, ``lds_*`` / ``sts_*`` shared memory; a ``_v2`` / ``_v4`` suffix is the
vector width in 32-bit words; ``*_relaxed_sys`` / ``*_acquire_sys`` / ``*_release_sys`` are the memory orders of
the flag words other ranks write or read. Multimem (NVLS) ops take the multicast address of a symmetric buffer.
"""
from __future__ import annotations

import cutlass
from cutlass import Float32, Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

_ATT = llvm.AsmDialect.AD_ATT


def _i32(x, loc, ip):
    return Int32(x).ir_value(loc=loc, ip=ip)


def _i64(x, loc, ip):
    return Int64(x).ir_value(loc=loc, ip=ip)


def _f32(x, loc, ip):
    return Float32(x).ir_value(loc=loc, ip=ip)


def _asm(res_types, args, code, cons, loc, ip, side=True):
    if res_types is None:
        llvm.inline_asm(None, args, code, cons, has_side_effects=side, is_align_stack=False, asm_dialect=_ATT,
                        loc=loc, ip=ip)
        return None
    if len(res_types) == 1:
        return llvm.inline_asm(res_types[0], args, code, cons, has_side_effects=side, is_align_stack=False,
                               asm_dialect=_ATT, loc=loc, ip=ip)
    return llvm.inline_asm(llvm.StructType.get_literal(res_types), args, code, cons, has_side_effects=side,
                           is_align_stack=False, asm_dialect=_ATT, loc=loc, ip=ip)


def _unpack(res, types, loc, ip):
    out = []
    for i, t in enumerate(types):
        v = llvm.extractvalue(t, res, [i], loc=loc, ip=ip)
        out.append(Float32(v) if t == T.f32() else Int32(v))
    return tuple(out)


# ----------------------------------------------------------------------------------------------- global loads
def _ld(code_tpl, n, ftype=False):
    """A global load of n 32-bit words (ftype: as f32)."""
    cons = ",".join(["=f" if ftype else "=r"] * n) + ",l"
    regs = ", ".join(f"${i}" for i in range(n))
    code = code_tpl.format(regs=("{" + regs + "}") if n > 1 else regs, addr=f"${n}")

    @dsl_user_op
    def op(addr, *, loc=None, ip=None):
        t = T.f32() if ftype else T.i32()
        res = _asm([t] * n, [_i64(addr, loc, ip)], code, cons, loc, ip)
        if n == 1:
            return Float32(res) if ftype else Int32(res)
        return _unpack(res, [t] * n, loc, ip)

    return op


ld_b32 = _ld("ld.global.b32 {regs}, [{addr}];", 1)
ld_b32_cg = _ld("ld.global.cg.b32 {regs}, [{addr}];", 1)
ld_b32_nc = _ld("ld.global.nc.b32 {regs}, [{addr}];", 1)
ld_f32 = _ld("ld.global.f32 {regs}, [{addr}];", 1, True)
ld_f32_nc = _ld("ld.global.nc.f32 {regs}, [{addr}];", 1, True)
ld_v2_b32 = _ld("ld.global.v2.b32 {regs}, [{addr}];", 2)
ld_v2_b32_cg = _ld("ld.global.cg.v2.b32 {regs}, [{addr}];", 2)
ld_v4_b32 = _ld("ld.global.v4.b32 {regs}, [{addr}];", 4)
ld_v4_b32_cg = _ld("ld.global.cg.v4.b32 {regs}, [{addr}];", 4)
ld_v4_b32_nc = _ld("ld.global.nc.v4.b32 {regs}, [{addr}];", 4)
ld_v4_f32 = _ld("ld.global.v4.f32 {regs}, [{addr}];", 4, True)
ld_v2_f32 = _ld("ld.global.v2.f32 {regs}, [{addr}];", 2, True)
ld_v4_f32_cg = _ld("ld.global.cg.v4.f32 {regs}, [{addr}];", 4, True)
ld_v4_b32_relaxed_sys = _ld("ld.relaxed.sys.global.v4.b32 {regs}, [{addr}];", 4)
ld_v2_b32_relaxed_sys = _ld("ld.relaxed.sys.global.v2.b32 {regs}, [{addr}];", 2)
ld_b32_relaxed_sys = _ld("ld.relaxed.sys.global.b32 {regs}, [{addr}];", 1)
ld_b32_acquire_sys = _ld("ld.acquire.sys.global.b32 {regs}, [{addr}];", 1)
ld_b32_relaxed_gpu = _ld("ld.relaxed.gpu.global.b32 {regs}, [{addr}];", 1)
ld_b32_acquire_gpu = _ld("ld.acquire.gpu.global.b32 {regs}, [{addr}];", 1)


@dsl_user_op
def ld_b64(addr, *, loc=None, ip=None):
    return Int64(_asm([T.i64()], [_i64(addr, loc, ip)], "ld.global.b64 $0, [$1];", "=l,l", loc, ip))


@dsl_user_op
def ld_b64_relaxed_sys_2x32(addr, *, loc=None, ip=None):
    """One single-copy-atomic 8-byte ld.relaxed.sys, returned as (lo, hi) words."""
    res = _asm([T.i32()] * 2, [_i64(addr, loc, ip)],
               "{ .reg .b64 t; ld.relaxed.sys.global.b64 t, [$2]; mov.b64 {$0, $1}, t; }", "=r,=r,l", loc, ip)
    return _unpack(res, [T.i32()] * 2, loc, ip)


@dsl_user_op
def ld_u16(addr, *, loc=None, ip=None):
    return Int32(_asm([T.i32()], [_i64(addr, loc, ip)], "ld.global.u16 $0, [$1];", "=r,l", loc, ip))


@dsl_user_op
def ld_u8(addr, *, loc=None, ip=None):
    return Int32(_asm([T.i32()], [_i64(addr, loc, ip)], "ld.global.u8 $0, [$1];", "=r,l", loc, ip))


# ---------------------------------------------------------------------------------------------- global stores
def _st(code_tpl, n, ftype=False):
    cons = "l," + ",".join(["f" if ftype else "r"] * n)
    regs = ", ".join(f"${i + 1}" for i in range(n))
    code = code_tpl.format(regs=("{" + regs + "}") if n > 1 else regs, addr="$0")

    @dsl_user_op
    def op(addr, *vals, loc=None, ip=None):
        conv = _f32 if ftype else _i32
        _asm(None, [_i64(addr, loc, ip)] + [conv(v, loc, ip) for v in vals], code, cons, loc, ip)

    return op


st_b32 = _st("st.global.b32 [{addr}], {regs};", 1)
st_f32 = _st("st.global.f32 [{addr}], {regs};", 1, True)
st_v2_b32 = _st("st.global.v2.b32 [{addr}], {regs};", 2)
st_v2_f32 = _st("st.global.v2.f32 [{addr}], {regs};", 2, True)
st_v4_b32 = _st("st.global.v4.b32 [{addr}], {regs};", 4)
st_v4_f32 = _st("st.global.v4.f32 [{addr}], {regs};", 4, True)
st_v2_b32_relaxed_sys = _st("st.relaxed.sys.global.v2.b32 [{addr}], {regs};", 2)
st_v4_b32_relaxed_sys = _st("st.relaxed.sys.global.v4.b32 [{addr}], {regs};", 4)
st_b32_relaxed_sys = _st("st.relaxed.sys.global.b32 [{addr}], {regs};", 1)
st_b32_release_sys = _st("st.release.sys.global.b32 [{addr}], {regs};", 1)
st_b32_release_gpu = _st("st.release.gpu.global.b32 [{addr}], {regs};", 1)
st_b32_relaxed_gpu = _st("st.relaxed.gpu.global.b32 [{addr}], {regs};", 1)


@dsl_user_op
def st_b64(addr, lo, hi, *, loc=None, ip=None):
    """One 8-byte store of the words (lo, hi)."""
    _asm(None, [_i64(addr, loc, ip), _i32(lo, loc, ip), _i32(hi, loc, ip)],
         "{ .reg .b64 t; mov.b64 t, {$1, $2}; st.global.b64 [$0], t; }", "l,r,r", loc, ip)


@dsl_user_op
def st_b64_relaxed_sys(addr, lo, hi, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i32(lo, loc, ip), _i32(hi, loc, ip)],
         "{ .reg .b64 t; mov.b64 t, {$1, $2}; st.relaxed.sys.global.b64 [$0], t; }", "l,r,r", loc, ip)


@dsl_user_op
def st_u16(addr, v, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i32(v, loc, ip)],
         "{ .reg .b16 t; cvt.u16.u32 t, $1; st.global.b16 [$0], t; }", "l,r", loc, ip)


@dsl_user_op
def st_u8(addr, v, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i32(v, loc, ip)],
         "{ .reg .b16 t; cvt.u16.u32 t, $1; st.global.b8 [$0], t; }", "l,r", loc, ip)


# ------------------------------------------------------------------------------------------------ shared memory
def _lds(code_tpl, n, ftype=False):
    cons = ",".join(["=f" if ftype else "=r"] * n) + ",r"
    regs = ", ".join(f"${i}" for i in range(n))
    code = code_tpl.format(regs=("{" + regs + "}") if n > 1 else regs, addr=f"${n}")

    @dsl_user_op
    def op(addr, *, loc=None, ip=None):
        t = T.f32() if ftype else T.i32()
        res = _asm([t] * n, [_i32(addr, loc, ip)], code, cons, loc, ip)
        if n == 1:
            return Float32(res) if ftype else Int32(res)
        return _unpack(res, [t] * n, loc, ip)

    return op


lds_b32 = _lds("ld.shared.b32 {regs}, [{addr}];", 1)
lds_f32 = _lds("ld.shared.f32 {regs}, [{addr}];", 1, True)
lds_u16 = _lds("ld.shared.u16 {regs}, [{addr}];", 1)
lds_v2_b32 = _lds("ld.shared.v2.b32 {regs}, [{addr}];", 2)
lds_v4_b32 = _lds("ld.shared.v4.b32 {regs}, [{addr}];", 4)
lds_v4_f32 = _lds("ld.shared.v4.f32 {regs}, [{addr}];", 4, True)
lds_v2_f32 = _lds("ld.shared.v2.f32 {regs}, [{addr}];", 2, True)


def _sts(code_tpl, n, ftype=False):
    cons = "r," + ",".join(["f" if ftype else "r"] * n)
    regs = ", ".join(f"${i + 1}" for i in range(n))
    code = code_tpl.format(regs=("{" + regs + "}") if n > 1 else regs, addr="$0")

    @dsl_user_op
    def op(addr, *vals, loc=None, ip=None):
        conv = _f32 if ftype else _i32
        _asm(None, [_i32(addr, loc, ip)] + [conv(v, loc, ip) for v in vals], code, cons, loc, ip)

    return op


sts_b32 = _sts("st.shared.b32 [{addr}], {regs};", 1)
sts_f32 = _sts("st.shared.f32 [{addr}], {regs};", 1, True)
sts_v2_b32 = _sts("st.shared.v2.b32 [{addr}], {regs};", 2)
sts_v4_b32 = _sts("st.shared.v4.b32 [{addr}], {regs};", 4)
sts_v4_f32 = _sts("st.shared.v4.f32 [{addr}], {regs};", 4, True)
sts_v2_f32 = _sts("st.shared.v2.f32 [{addr}], {regs};", 2, True)


@dsl_user_op
def sts_u16(addr, v, *, loc=None, ip=None):
    _asm(None, [_i32(addr, loc, ip), _i32(v, loc, ip)],
         "{ .reg .b16 t; cvt.u16.u32 t, $1; st.shared.b16 [$0], t; }", "r,r", loc, ip)


@dsl_user_op
def cp_async_16(smem, gmem, *, loc=None, ip=None):
    """cp.async.cg.shared.global of 16 bytes (L2 only)."""
    _asm(None, [_i32(smem, loc, ip), _i64(gmem, loc, ip)], "cp.async.cg.shared.global [$0], [$1], 16;", "r,l",
         loc, ip)


@dsl_user_op
def cp_async_16_pred(smem, gmem, pred, *, loc=None, ip=None):
    """cp.async of 16 bytes when pred != 0, else zero-fill (src-size 0)."""
    _asm(None, [_i32(smem, loc, ip), _i64(gmem, loc, ip), _i32(pred, loc, ip)],
         "{ .reg .pred p; .reg .b32 sz; setp.ne.s32 p, $2, 0; selp.b32 sz, 16, 0, p; "
         "cp.async.cg.shared.global [$0], [$1], 16, sz; }", "r,l,r", loc, ip)


@dsl_user_op
def cp_async_mbar_arrive_noinc(mbar, *, loc=None, ip=None):
    """Arrive on the shared mbarrier once all of this thread's prior cp.async copies have completed (no pending
    count increment: the barrier's expected count includes this arrival)."""
    _asm(None, [_i32(mbar, loc, ip)], "cp.async.mbarrier.arrive.noinc.shared.b64 [$0];", "r", loc, ip)


@dsl_user_op
def cp_async_commit(*, loc=None, ip=None):
    _asm(None, [], "cp.async.commit_group;", "", loc, ip)


@dsl_user_op
def cp_async_wait(n: int, *, loc=None, ip=None):
    _asm(None, [], f"cp.async.wait_group {int(n)};", "", loc, ip)


@dsl_user_op
def ldmatrix_x4(addr, *, loc=None, ip=None):
    res = _asm([T.i32()] * 4, [_i32(addr, loc, ip)], "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
               "=r,=r,=r,=r,r", loc, ip)
    return _unpack(res, [T.i32()] * 4, loc, ip)


@dsl_user_op
def ldmatrix_x4_trans(addr, *, loc=None, ip=None):
    res = _asm([T.i32()] * 4, [_i32(addr, loc, ip)],
               "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", loc, ip)
    return _unpack(res, [T.i32()] * 4, loc, ip)


@dsl_user_op
def ldmatrix_x2(addr, *, loc=None, ip=None):
    res = _asm([T.i32()] * 2, [_i32(addr, loc, ip)], "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0, $1}, [$2];",
               "=r,=r,r", loc, ip)
    return _unpack(res, [T.i32()] * 2, loc, ip)


@dsl_user_op
def ldmatrix_x2_trans(addr, *, loc=None, ip=None):
    res = _asm([T.i32()] * 2, [_i32(addr, loc, ip)],
               "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {$0, $1}, [$2];", "=r,=r,r", loc, ip)
    return _unpack(res, [T.i32()] * 2, loc, ip)


# -------------------------------------------------------------------------------------------------- mbarriers
@dsl_user_op
def mbar_init(addr, count, *, loc=None, ip=None):
    _asm(None, [_i32(addr, loc, ip), _i32(count, loc, ip)], "mbarrier.init.shared.b64 [$0], $1;", "r,r", loc, ip)


@dsl_user_op
def mbar_init_fence(*, loc=None, ip=None):
    _asm(None, [], "fence.mbarrier_init.release.cluster;", "", loc, ip)


@dsl_user_op
def mbar_arrive_expect_tx(addr, tx, *, loc=None, ip=None):
    _asm(None, [_i32(addr, loc, ip), _i32(tx, loc, ip)],
         "{ .reg .b64 st; mbarrier.arrive.expect_tx.shared.b64 st, [$0], $1; }", "r,r", loc, ip)


@dsl_user_op
def mbar_arrive(addr, *, loc=None, ip=None):
    _asm(None, [_i32(addr, loc, ip)], "{ .reg .b64 st; mbarrier.arrive.shared.b64 st, [$0]; }", "r", loc, ip)


@dsl_user_op
def mbar_wait(addr, parity, *, loc=None, ip=None):
    _asm(None, [_i32(addr, loc, ip), _i32(parity, loc, ip)],
         "{ .reg .pred p; WAIT: mbarrier.try_wait.parity.shared.b64 p, [$0], $1; @!p bra WAIT; }", "r,r", loc, ip)


@dsl_user_op
def bulk_g2s(smem, gmem, nbytes, mbar, *, loc=None, ip=None):
    """1-D TMA bulk copy global -> shared (nbytes multiple of 16), completing on the mbarrier."""
    _asm(None, [_i32(smem, loc, ip), _i64(gmem, loc, ip), _i32(nbytes, loc, ip), _i32(mbar, loc, ip)],
         "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];", "r,l,r,r",
         loc, ip)


# ------------------------------------------------------------------------------------------------- conversions
@dsl_user_op
def e4m3x4_to_f16x2x2(v, *, loc=None, ip=None):
    """Four E4M3 bytes (an Int32) -> two f16x2 words: (elements 0, 1), (elements 2, 3)."""
    res = _asm([T.i32()] * 2, [_i32(v, loc, ip)],
               "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $2; cvt.rn.f16x2.e4m3x2 $0, lo; cvt.rn.f16x2.e4m3x2 $1, hi; }",
               "=r,=r,r", loc, ip, side=False)
    return _unpack(res, [T.i32()] * 2, loc, ip)


@dsl_user_op
def e4m3x2_to_f16x2(v, *, loc=None, ip=None):
    """Two E4M3 bytes (the low 16 bits of v) -> one f16x2 word."""
    return Int32(_asm([T.i32()], [_i32(v, loc, ip)],
                      "{ .reg .b16 t; cvt.u16.u32 t, $1; cvt.rn.f16x2.e4m3x2 $0, t; }", "=r,r", loc, ip, side=False))


@dsl_user_op
def f32x2_to_e4m3x2(lo, hi, *, loc=None, ip=None):
    """Two f32 -> two E4M3 bytes (lo in bits 0-7, hi in bits 8-15), round to nearest, saturating."""
    return Int32(_asm([T.i32()], [_f32(lo, loc, ip), _f32(hi, loc, ip)],
                      "{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, $2, $1; cvt.u32.u16 $0, t; }", "=r,f,f", loc, ip,
                      side=False))


@dsl_user_op
def pack_bf16x2(lo, hi, *, loc=None, ip=None):
    """Two f32 -> bf16x2 (lo in the low half), round to nearest even."""
    return Int32(_asm([T.i32()], [_f32(lo, loc, ip), _f32(hi, loc, ip)], "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f",
                      loc, ip, side=False))


@dsl_user_op
def pack_f16x2(lo, hi, *, loc=None, ip=None):
    return Int32(_asm([T.i32()], [_f32(lo, loc, ip), _f32(hi, loc, ip)], "cvt.rn.f16x2.f32 $0, $2, $1;", "=r,f,f",
                      loc, ip, side=False))


@dsl_user_op
def bf16_lo(v, *, loc=None, ip=None):
    """The low bf16 of a word as f32."""
    return Float32(_asm([T.f32()], [_i32(v, loc, ip)], "shl.b32 $0, $1, 16;", "=f,r", loc, ip, side=False))


@dsl_user_op
def bf16_hi(v, *, loc=None, ip=None):
    return Float32(_asm([T.f32()], [_i32(v, loc, ip)], "and.b32 $0, $1, 0xffff0000;", "=f,r", loc, ip, side=False))


@dsl_user_op
def f16_lo(v, *, loc=None, ip=None):
    return Float32(_asm([T.f32()], [_i32(v, loc, ip)],
                        "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $1; cvt.f32.f16 $0, lo; }", "=f,r", loc, ip, side=False))


@dsl_user_op
def f16_hi(v, *, loc=None, ip=None):
    return Float32(_asm([T.f32()], [_i32(v, loc, ip)],
                        "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $1; cvt.f32.f16 $0, hi; }", "=f,r", loc, ip, side=False))


@dsl_user_op
def round_bf16(x, *, loc=None, ip=None):
    """f32 -> bf16 (RNE) -> f32."""
    return Float32(_asm([T.f32()], [_f32(x, loc, ip)],
                        "{ .reg .b16 t; cvt.rn.bf16.f32 t, $1; mov.b32 $0, {0, t}; }", "=f,f", loc, ip, side=False))


@dsl_user_op
def bf16_bits(x, *, loc=None, ip=None):
    """f32 -> bf16 bits (RNE) in the low 16 bits of an Int32."""
    return Int32(_asm([T.i32()], [_f32(x, loc, ip)],
                      "{ .reg .b16 t; cvt.rn.bf16.f32 t, $1; cvt.u32.u16 $0, t; }", "=r,f", loc, ip, side=False))


@dsl_user_op
def f32_bits(x, *, loc=None, ip=None):
    return Int32(_asm([T.i32()], [_f32(x, loc, ip)], "mov.b32 $0, $1;", "=r,f", loc, ip, side=False))


@dsl_user_op
def bits_f32(v, *, loc=None, ip=None):
    return Float32(_asm([T.f32()], [_i32(v, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc, ip, side=False))


@dsl_user_op
def prmt(a, b, sel, *, loc=None, ip=None):
    return Int32(_asm([T.i32()], [_i32(a, loc, ip), _i32(b, loc, ip), _i32(sel, loc, ip)], "prmt.b32 $0, $1, $2, $3;",
                      "=r,r,r,r", loc, ip, side=False))


# ---------------------------------------------------------------------------------------------------- math
@dsl_user_op
def ex2(x, *, loc=None, ip=None):
    return Float32(_asm([T.f32()], [_f32(x, loc, ip)], "ex2.approx.ftz.f32 $0, $1;", "=f,f", loc, ip, side=False))


@dsl_user_op
def lg2(x, *, loc=None, ip=None):
    return Float32(_asm([T.f32()], [_f32(x, loc, ip)], "lg2.approx.ftz.f32 $0, $1;", "=f,f", loc, ip, side=False))


@dsl_user_op
def rsqrt(x, *, loc=None, ip=None):
    return Float32(_asm([T.f32()], [_f32(x, loc, ip)], "rsqrt.approx.f32 $0, $1;", "=f,f", loc, ip, side=False))


@dsl_user_op
def rcp(x, *, loc=None, ip=None):
    """IEEE-rounded reciprocal (rcp.rn.f32)."""
    return Float32(_asm([T.f32()], [_f32(x, loc, ip)], "rcp.rn.f32 $0, $1;", "=f,f", loc, ip, side=False))


@dsl_user_op
def fdiv(a, b, *, loc=None, ip=None):
    """IEEE-rounded division (div.rn.f32)."""
    return Float32(_asm([T.f32()], [_f32(a, loc, ip), _f32(b, loc, ip)], "div.rn.f32 $0, $1, $2;", "=f,f,f", loc, ip,
                        side=False))


@dsl_user_op
def ffma(a, b, c, *, loc=None, ip=None):
    """fma.rn.f32 a * b + c."""
    return Float32(_asm([T.f32()], [_f32(a, loc, ip), _f32(b, loc, ip), _f32(c, loc, ip)], "fma.rn.f32 $0, $1, $2, $3;",
                        "=f,f,f,f", loc, ip, side=False))


@dsl_user_op
def ffma2(a0, a1, b0, b1, c0, c1, *, loc=None, ip=None):
    """Packed fma.rn.f32x2: (a0 * b0 + c0, a1 * b1 + c1)."""
    res = _asm([T.f32()] * 2, [_f32(x, loc, ip) for x in (a0, a1, b0, b1, c0, c1)],
               "{ .reg .b64 a, b, c, d; mov.b64 a, {$2, $3}; mov.b64 b, {$4, $5}; mov.b64 c, {$6, $7}; "
               "fma.rn.f32x2 d, a, b, c; mov.b64 {$0, $1}, d; }", "=f,=f,f,f,f,f,f,f", loc, ip, side=False)
    return _unpack(res, [T.f32()] * 2, loc, ip)


@dsl_user_op
def ex2x2_e4m3_f16x2(x0, x1, *, loc=None, ip=None):
    """p0 = ex2(x0), p1 = ex2(x1) (f32, approx, ftz) -> (the f16x2 word of (p0, p1) rounded to E4M3 (RNE,
    saturating at 448), p0, p1 unrounded)."""
    res = _asm([T.i32(), T.f32(), T.f32()], [_f32(x0, loc, ip), _f32(x1, loc, ip)],
               "{ .reg .b16 t; ex2.approx.ftz.f32 $1, $3; ex2.approx.ftz.f32 $2, $4; "
               "cvt.rn.satfinite.e4m3x2.f32 t, $2, $1; cvt.rn.f16x2.e4m3x2 $0, t; }", "=r,=f,=f,f,f", loc, ip,
               side=False)
    return _unpack(res, [T.i32(), T.f32(), T.f32()], loc, ip)


@dsl_user_op
def fadd2(a0, a1, b0, b1, *, loc=None, ip=None):
    """Packed add.rn.f32x2: (a0 + b0, a1 + b1)."""
    res = _asm([T.f32()] * 2, [_f32(x, loc, ip) for x in (a0, a1, b0, b1)],
               "{ .reg .b64 a, b, d; mov.b64 a, {$2, $3}; mov.b64 b, {$4, $5}; add.rn.f32x2 d, a, b; "
               "mov.b64 {$0, $1}, d; }", "=f,=f,f,f,f,f", loc, ip, side=False)
    return _unpack(res, [T.f32()] * 2, loc, ip)


@dsl_user_op
def ex2_f16x2(v, *, loc=None, ip=None):
    """ex2.approx.f16x2 on a packed f16x2 word."""
    return Int32(_asm([T.i32()], [_i32(v, loc, ip)], "ex2.approx.f16x2 $0, $1;", "=r,r", loc, ip, side=False))


@dsl_user_op
def add_f16x2(a, b, *, loc=None, ip=None):
    return Int32(_asm([T.i32()], [_i32(a, loc, ip), _i32(b, loc, ip)], "add.rn.f16x2 $0, $1, $2;", "=r,r,r", loc, ip,
                      side=False))


@dsl_user_op
def fmax(a, b, *, loc=None, ip=None):
    return Float32(_asm([T.f32()], [_f32(a, loc, ip), _f32(b, loc, ip)], "max.f32 $0, $1, $2;", "=f,f,f", loc, ip,
                        side=False))


@dsl_user_op
def fmin(a, b, *, loc=None, ip=None):
    return Float32(_asm([T.f32()], [_f32(a, loc, ip), _f32(b, loc, ip)], "min.f32 $0, $1, $2;", "=f,f,f", loc, ip,
                        side=False))


@dsl_user_op
def shfl_xor_f32(v, mask, *, loc=None, ip=None):
    return Float32(_asm([T.f32()], [_f32(v, loc, ip), _i32(mask, loc, ip)],
                        "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=f,f,r", loc, ip))


@dsl_user_op
def shfl_xor_b32(v, mask, *, loc=None, ip=None):
    return Int32(_asm([T.i32()], [_i32(v, loc, ip), _i32(mask, loc, ip)],
                      "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=r,r,r", loc, ip))


@dsl_user_op
def shfl_idx_b32(v, src, *, loc=None, ip=None):
    return Int32(_asm([T.i32()], [_i32(v, loc, ip), _i32(src, loc, ip)],
                      "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=r,r,r", loc, ip))


@dsl_user_op
def shfl_up_b32(v, delta, *, loc=None, ip=None):
    """shfl.sync.up: lane l receives lane l - delta's value (its own when l < delta)."""
    return Int32(_asm([T.i32()], [_i32(v, loc, ip), _i32(delta, loc, ip)],
                      "shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;", "=r,r,r", loc, ip))


@dsl_user_op
def shfl_idx_f32(v, src, *, loc=None, ip=None):
    return Float32(_asm([T.f32()], [_f32(v, loc, ip), _i32(src, loc, ip)],
                        "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=f,f,r", loc, ip))


def warp_sum(v):
    for o in (16, 8, 4, 2, 1):
        v = v + shfl_xor_f32(v, Int32(o))
    return v


def warp_max(v):
    for o in (16, 8, 4, 2, 1):
        v = fmax(v, shfl_xor_f32(v, Int32(o)))
    return v


# ------------------------------------------------------------------------------------------------------ MMA
@dsl_user_op
def mma_f16(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    """mma.sync m16n8k16 row.col, f16 inputs, f32 accumulate: returns (d0, d1, d2, d3)."""
    args = [_i32(x, loc, ip) for x in (a0, a1, a2, a3, b0, b1)] + [_f32(x, loc, ip) for x in (c0, c1, c2, c3)]
    res = _asm([T.f32()] * 4, args,
               "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
               "{$10, $11, $12, $13};", "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f", loc, ip, side=False)
    return _unpack(res, [T.f32()] * 4, loc, ip)


@dsl_user_op
def mma_f16_z(a0, a1, a2, a3, b0, b1, *, loc=None, ip=None):
    """mma_f16 with a zero accumulator."""
    args = [_i32(x, loc, ip) for x in (a0, a1, a2, a3, b0, b1)]
    res = _asm([T.f32()] * 4, args,
               "{ .reg .f32 z; mov.f32 z, 0f00000000; mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {z, z, z, z}; }", "=f,=f,=f,=f,r,r,r,r,r,r", loc, ip,
               side=False)
    return _unpack(res, [T.f32()] * 4, loc, ip)


@dsl_user_op
def mma_bf16(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    """mma.sync m16n8k16 row.col, bf16 inputs, f32 accumulate."""
    args = [_i32(x, loc, ip) for x in (a0, a1, a2, a3, b0, b1)] + [_f32(x, loc, ip) for x in (c0, c1, c2, c3)]
    res = _asm([T.f32()] * 4, args,
               "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
               "{$10, $11, $12, $13};", "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f", loc, ip, side=False)
    return _unpack(res, [T.f32()] * 4, loc, ip)


@dsl_user_op
def mma_bf16_z(a0, a1, a2, a3, b0, b1, *, loc=None, ip=None):
    args = [_i32(x, loc, ip) for x in (a0, a1, a2, a3, b0, b1)]
    res = _asm([T.f32()] * 4, args,
               "{ .reg .f32 z; mov.f32 z, 0f00000000; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {z, z, z, z}; }", "=f,=f,=f,=f,r,r,r,r,r,r", loc, ip,
               side=False)
    return _unpack(res, [T.f32()] * 4, loc, ip)


# -------------------------------------------------------------------------------- atomics, fences, multimem
@dsl_user_op
def atom_add_u32(addr, v, *, loc=None, ip=None):
    """atom.add.u32 (gpu scope, relaxed); returns the old value."""
    return Int32(_asm([T.i32()], [_i64(addr, loc, ip), _i32(v, loc, ip)], "atom.global.add.u32 $0, [$1], $2;",
                      "=r,l,r", loc, ip))


@dsl_user_op
def atom_add_acq_rel_gpu_u32(addr, v, *, loc=None, ip=None):
    return Int32(_asm([T.i32()], [_i64(addr, loc, ip), _i32(v, loc, ip)],
                      "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;", "=r,l,r", loc, ip))


@dsl_user_op
def atom_max_u64(addr, lo, hi, *, loc=None, ip=None):
    """atom.max.u64 of the 64-bit value (lo, hi) (gpu scope, relaxed), no return."""
    _asm(None, [_i64(addr, loc, ip), _i32(lo, loc, ip), _i32(hi, loc, ip)],
         "{ .reg .b64 v, o; mov.b64 v, {$1, $2}; atom.global.max.u64 o, [$0], v; }", "l,r,r", loc, ip)


@dsl_user_op
def red_add_release_sys_u32(addr, v, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i32(v, loc, ip)], "red.release.sys.global.add.u32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def red_add_release_gpu_u32(addr, v, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i32(v, loc, ip)], "red.release.gpu.global.add.u32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def multimem_red_add_release_sys_u32(mc_addr, v, *, loc=None, ip=None):
    """multimem.red.release.sys.add on a multicast address: lands on every rank's copy."""
    _asm(None, [_i64(mc_addr, loc, ip), _i32(v, loc, ip)], "multimem.red.release.sys.global.add.u32 [$0], $1;", "l,r",
         loc, ip)


@dsl_user_op
def multimem_st_v4(mc_addr, a, b, c, d, *, loc=None, ip=None):
    _asm(None, [_i64(mc_addr, loc, ip)] + [_i32(x, loc, ip) for x in (a, b, c, d)],
         "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", loc, ip)


@dsl_user_op
def multimem_st_v2(mc_addr, a, b, *, loc=None, ip=None):
    _asm(None, [_i64(mc_addr, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip)],
         "multimem.st.relaxed.sys.global.v2.f32 [$0], {$1, $2};", "l,r,r", loc, ip)


@dsl_user_op
def multimem_st_b64(mc_addr, lo, hi, *, loc=None, ip=None):
    """One 8-byte multicast store of (lo, hi)."""
    _asm(None, [_i64(mc_addr, loc, ip), _i32(lo, loc, ip), _i32(hi, loc, ip)],
         "{ .reg .b64 t; mov.b64 t, {$1, $2}; multimem.st.relaxed.sys.global.b64 [$0], t; }", "l,r,r", loc, ip)


@dsl_user_op
def multimem_st_b32(mc_addr, a, *, loc=None, ip=None):
    _asm(None, [_i64(mc_addr, loc, ip), _i32(a, loc, ip)], "multimem.st.relaxed.sys.global.b32 [$0], $1;", "l,r",
         loc, ip)


@dsl_user_op
def multimem_ld_reduce_bf16x8(mc_addr, *, loc=None, ip=None):
    """Sum over the ranks of 8 bf16 (16 bytes) at a multicast address (f32 accumulation, bf16 results)."""
    res = _asm([T.i32()] * 4, [_i64(mc_addr, loc, ip)],
               "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0, $1, $2, $3}, [$4];",
               "=r,=r,=r,=r,l", loc, ip)
    return _unpack(res, [T.i32()] * 4, loc, ip)


@dsl_user_op
def multimem_ld_reduce_f32x4(mc_addr, *, loc=None, ip=None):
    res = _asm([T.f32()] * 4, [_i64(mc_addr, loc, ip)],
               "multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", loc, ip)
    return _unpack(res, [T.f32()] * 4, loc, ip)


@dsl_user_op
def fence_acq_rel_sys(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.sys;", "", loc, ip)


@dsl_user_op
def fence_acq_rel_gpu(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.gpu;", "", loc, ip)


@dsl_user_op
def fence_proxy_async(*, loc=None, ip=None):
    _asm(None, [], "fence.proxy.async.global;", "", loc, ip)


@dsl_user_op
def nanosleep(ns: int, *, loc=None, ip=None):
    _asm(None, [], f"nanosleep.u32 {int(ns)};", "", loc, ip)


@dsl_user_op
def globaltimer(*, loc=None, ip=None):
    return Int64(_asm([T.i64()], [], "mov.u64 $0, %globaltimer;", "=l", loc, ip))


@dsl_user_op
def smid(*, loc=None, ip=None):
    return Int32(_asm([T.i32()], [], "mov.u32 $0, %smid;", "=r", loc, ip))
