"""FP32 operations with a pinned rounding / contraction behaviour (inline PTX: an explicitly rounded add / mul is never
contracted into an FMA, so the replicas below reproduce the reference kernels' instruction sequences exactly)."""
from __future__ import annotations

import cutlass.cute as cute
from cutlass import Float32, Int32


def _bin(op):
    @cute.jit
    def f(a: Float32, b: Float32) -> Float32:
        return cute.arch.inline_ptx(op + " {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b])
    return f


def _un(op):
    @cute.jit
    def f(a: Float32) -> Float32:
        return cute.arch.inline_ptx(op + " {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[a])
    return f


add = _bin("add.rn.f32")
sub = _bin("sub.rn.f32")
mul = _bin("mul.rn.f32")
div = _bin("div.rn.f32")
div_approx_ftz = _bin("div.approx.ftz.f32")
add_ftz = _bin("add.rn.ftz.f32")
sub_ftz = _bin("sub.rn.ftz.f32")
mul_ftz = _bin("mul.rn.ftz.f32")
max_ftz = _bin("max.ftz.f32")
rsqrt = _un("rsqrt.approx.f32")
rsqrt_ftz = _un("rsqrt.approx.ftz.f32")
ex2_ftz = _un("ex2.approx.ftz.f32")
rcp_ftz = _un("rcp.approx.ftz.f32")


@cute.jit
def fma(a: Float32, b: Float32, c: Float32) -> Float32:
    return cute.arch.inline_ptx("fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};", write_only_types=[Float32],
                                read_only_args=[a, b, c])


@cute.jit
def fma_ftz(a: Float32, b: Float32, c: Float32) -> Float32:
    return cute.arch.inline_ptx("fma.rn.ftz.f32 {$w0}, {$r0}, {$r1}, {$r2};", write_only_types=[Float32],
                                read_only_args=[a, b, c])


@cute.jit
def bf16_round(x: Float32) -> Float32:
    """x rounded to BF16 (RNE), as FP32."""
    w = cute.arch.inline_ptx("cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r0};", write_only_types=[Int32], read_only_args=[x])
    return (w << 16).bitcast(Float32)


@cute.jit
def zero() -> Float32:
    """+0.0 as an opaque value (NVVM rejects FP constants as inline-PTX operands)."""
    return cute.arch.inline_ptx("mov.b32 {$w0}, 0;", write_only_types=[Float32])


def const(bits: int):
    """An FP32 constant (given by its bit pattern) as an opaque value, usable as an inline-PTX operand."""
    @cute.jit
    def f() -> Float32:
        return cute.arch.inline_ptx("mov.b32 {$w0}, %s;" % hex(bits & 0xFFFFFFFF), write_only_types=[Float32])
    return f
