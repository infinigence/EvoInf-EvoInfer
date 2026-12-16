"""FlashInfer's RMSNorm arithmetic (flashinfer/norm.cuh RMSNormKernel / FusedAddRMSNormKernel, what sgl_kernel's
rmsnorm / fused_add_rmsnorm run on SM100: precise division, FMA contraction, math::rsqrt = rsqrt.approx.ftz), for the
kernels of this package that hold a row's elements in other thread layouts:

    per thread v of the reference (VEC 8: elements 8 v .. 8 v + 7): s_v = fma chain over its 8 squares (from 0)
    per warp: xor butterfly 16, 8, 4, 2, 1; across warps: the first warp's butterfly over the warp sums (zeros past
    the warp count); r = rsqrt.approx.ftz(sum / d + eps); out = bf16((x * r) * w)
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32


@cute.jit
def fma(a: Float32, b: Float32, c: Float32) -> Float32:
    return cute.arch.inline_ptx("fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};", write_only_types=[Float32],
                                read_only_args=[a, b, c])


@cute.jit
def mul(a: Float32, b: Float32) -> Float32:
    return cute.arch.inline_ptx("mul.rn.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b])


@cute.jit
def rsqrt_ftz(x: Float32) -> Float32:
    return cute.arch.inline_ptx("rsqrt.approx.ftz.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x])


@cute.jit
def div_rn(a: Float32, b: Float32) -> Float32:
    return cute.arch.inline_ptx("div.rn.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b])


@cute.jit
def sumsq8(vals) -> Float32:
    """One reference thread's sum of squares: fma chain over 8 values in order, from 0 (the first term a plain
    product: fma(x, x, 0) rounds once, as mul does)."""
    s = mul(vals[0], vals[0])
    for j in cutlass.range_constexpr(1, 8):
        s = fma(vals[j], vals[j], s)
    return s


@cute.jit
def bfly(v: Float32) -> Float32:
    for d in cutlass.range_constexpr(5):
        v = v + cute.arch.shuffle_sync_bfly(v, offset=16 >> d)
    return v


@cute.jit
def cross_warps(red, nwarps: cutlass.Constexpr[int], lane: Int32) -> Float32:
    """The reference's second stage: lane w < nwarps holds warp sum w (zeros above), xor butterfly -> every lane."""
    t = Float32(0.0)
    if lane < Int32(nwarps):
        t = red[lane]
    return bfly(t)


@cute.jit
def rstd(tot: Float32, d: cutlass.Constexpr[int], eps: Float32) -> Float32:
    # the DSL lowers `/` to div.rn.f32 (an FP constant must not reach an inline-PTX operand)
    return rsqrt_ftz(tot / Float32(float(d)) + eps)
