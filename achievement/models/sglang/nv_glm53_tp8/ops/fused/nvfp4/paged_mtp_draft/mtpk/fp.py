"""  rope (sglang q / k indexer)                    even = fma(xe, c, -(xo * s)), odd = fma(xe, s, xo * c)
  rope (FlashInfer mla_rope_quantize, .ftz)      even = fma(xe, c, -(xo * s)), odd = fma(xo, c, xe * s)
  fp8 act quant (sglang)                                       scale = div.rn(max(1e-4, amax), 448), inv = rcp.rn(scale)
  CuTe RMSNorm (FlashInfer)                                    sequential per-lane chains, butterfly 1..16,
                                                               fma(sum, 1 / H, eps), rsqrt.approx.ftz

Compile-time constants are PTX immediates in the instruction text (an FP constant passed as an inline-asm operand
fails NVVM).
"""
from __future__ import annotations

import struct

import cutlass.cute as cute
from cutlass import Float32


def imm(x: float) -> str:
    """The PTX hex immediate of FP32(x)."""
    return "0f%08X" % struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _op(text, *args):
    return cute.arch.inline_ptx(text, write_only_types=[Float32], read_only_args=list(args))


def zero():
    """+0.0 as an opaque register value (a chain's start that may feed inline-PTX operands)."""
    return cute.arch.inline_ptx("mov.b32 {$w0}, 0;", write_only_types=[Float32], read_only_args=[])


def const(k: float):
    """FP32(k) as an opaque register value (usable as an inline-PTX operand)."""
    return cute.arch.inline_ptx("mov.b32 {$w0}, " + imm(k).replace("0f", "0x") + ";", write_only_types=[Float32],
                                read_only_args=[])


def add(a, b):
    return _op("add.rn.f32 {$w0}, {$r0}, {$r1};", a, b)


def mul(a, b):
    return _op("mul.rn.f32 {$w0}, {$r0}, {$r1};", a, b)


def mul_ftz(a, b):
    return _op("mul.rn.ftz.f32 {$w0}, {$r0}, {$r1};", a, b)


def fma(a, b, c):
    return _op("fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};", a, b, c)


def fma_ftz(a, b, c):
    return _op("fma.rn.ftz.f32 {$w0}, {$r0}, {$r1}, {$r2};", a, b, c)


def fms(a, b, c):
    """fma(a, b, -c)."""
    return _op("{ .reg .f32 t; neg.f32 t, {$r2}; fma.rn.f32 {$w0}, {$r0}, {$r1}, t; }", a, b, c)


def fms_ftz(a, b, c):
    return _op("{ .reg .f32 t; neg.f32 t, {$r2}; fma.rn.ftz.f32 {$w0}, {$r0}, {$r1}, t; }", a, b, c)


def add_imm(a, k: float):
    return _op("add.rn.f32 {$w0}, {$r0}, " + imm(k) + ";", a)


def mul_imm(a, k: float):
    return _op("mul.rn.f32 {$w0}, {$r0}, " + imm(k) + ";", a)


def fma_imm(a, k: float, c):
    """fma(a, k, c), k a compile-time constant."""
    return _op("fma.rn.f32 {$w0}, {$r0}, " + imm(k) + ", {$r1};", a, c)


def fma_imm2(a, k: float, e: float):
    """fma(a, k, e), both compile-time constants."""
    return _op("fma.rn.f32 {$w0}, {$r0}, " + imm(k) + ", " + imm(e) + ";", a)


def max_imm(a, k: float):
    return _op("max.f32 {$w0}, {$r0}, " + imm(k) + ";", a)


def div_rn_imm(a, k: float):
    """IEEE a / k (div.rn: the CUDA C '/' without fast math)."""
    return _op("div.rn.f32 {$w0}, {$r0}, " + imm(k) + ";", a)


def rcp_rn(a):
    """IEEE 1 / a (rcp.rn: the CUDA C 1.0f / a without fast math)."""
    return _op("rcp.rn.f32 {$w0}, {$r0};", a)


def ex2_ftz(a):
    """MUFU.EX2: ex2.approx.ftz.f32."""
    return _op("ex2.approx.ftz.f32 {$w0}, {$r0};", a)


def rcp_approx_ftz(a):
    """MUFU.RCP: rcp.approx.ftz.f32."""
    return _op("rcp.approx.ftz.f32 {$w0}, {$r0};", a)


def rcp_approx_ftz_imm(k: float):
    """MUFU.RCP of a compile-time constant (the hardware approximation, evaluated in the kernel)."""
    return cute.arch.inline_ptx("{ .reg .f32 t; mov.b32 t, " + imm(k).replace("0f", "0x") + "; "
                                "rcp.approx.ftz.f32 {$w0}, t; }", write_only_types=[Float32], read_only_args=[])


def sub_ftz(a, b):
    return _op("sub.rn.ftz.f32 {$w0}, {$r0}, {$r1};", a, b)


def max_ftz(a, b):
    return _op("max.ftz.f32 {$w0}, {$r0}, {$r1};", a, b)


def mul_imm_ftz(a, k: float):
    return _op("mul.rn.ftz.f32 {$w0}, {$r0}, " + imm(k) + ";", a)


def rsqrt_approx(a):
    return _op("rsqrt.approx.f32 {$w0}, {$r0};", a)


def rsqrt_approx_ftz(a):
    return _op("rsqrt.approx.ftz.f32 {$w0}, {$r0};", a)


def shfl_xor(v, mask: int):
    return cute.arch.inline_ptx("shfl.sync.bfly.b32 {$w0}, {$r0}, " + str(int(mask)) + ", 31, -1;",
                                write_only_types=[Float32], read_only_args=[v])


def bfly_sum(v, masks=(1, 2, 4, 8, 16)):
    """Butterfly all-reduce sum over the warp, masks in the given order (every lane ends with the same bits)."""
    for m in masks:
        v = add(v, shfl_xor(v, m))
    return v


def chain_sum(vals):
    """((v0 + v1) + v2) + ... in the given order (a list of FP32 values)."""
    s = vals[0]
    for v in vals[1:]:
        s = add(s, v)
    return s


def rope_pair(xe, xo, c, s):
    """The interleaved rotation of one pair as the reference kernels compile it (sglang indexer q / k)."""
    return fms(xe, c, mul(xo, s)), fma(xe, s, mul(xo, c))


def rope_pair_ftz(xe, xo, c, s):
    """FlashInfer's mla_rope_quantize (RopeQuantizeKernel SASS, fast-math build: .ftz): even = fma(xe, c, -(xo * s)),
    odd = fma(xo, c, xe * s) (the odd output's rounded product differs from sglang's)."""
    return fms_ftz(xe, c, mul_ftz(xo, s)), fma_ftz(xo, c, mul_ftz(xe, s))


def fp8_scale(amax):
    """sglang's per-row FP8 act quant: (scale, 1 / scale) = (max(1e-4, amax) / 448, rcp.rn(scale))."""
    scale = div_rn_imm(max_imm(amax, 1e-4), 448.0)
    return scale, rcp_rn(scale)
