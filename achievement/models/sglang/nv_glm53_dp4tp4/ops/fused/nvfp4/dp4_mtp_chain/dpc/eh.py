"""The NextN glue around eh_proj."""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64

from . import fi_norm, fp, norm, ptx

H = 6144
NT = H // 8


@cute.jit
def _fma(a: Float32, b: Float32, c: Float32) -> Float32:
    return cute.arch.inline_ptx("fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};", write_only_types=[Float32],
                                read_only_args=[a, b, c])


@cute.jit
def _rsqrt_approx(x: Float32) -> Float32:
    return cute.arch.inline_ptx("rsqrt.approx.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x])


class EhNorm:
    """grid (M, 2): CTA (m, 0) normalizes embed[ids[m]] with enorm into combined[m, :6144], CTA (m, 1) prev_hidden[m]
    with hnorm into combined[m, 6144:]."""

    def __init__(self, eps: float):
        self.eps = float(eps)

    @cute.jit
    def __call__(self, dummy: cute.Tensor, ids: Int64, hid: Int64, embed: Int64, enorm: Int64, hnorm: Int64, out: Int64,
                 M: Int32, stream):
        self.kernel(ids, hid, embed, enorm, hnorm, out).launch(grid=[M, 2, 1], block=[NT, 1, 1], stream=stream,
                                                               use_pdl=True)

    @cute.kernel
    def kernel(self, ids: Int64, hid: Int64, embed: Int64, enorm: Int64, hnorm: Int64, out: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        m, half, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_array(Float32, 32, byte_alignment=16).toint()
        gamma = enorm if half == 0 else hnorm
        g0, g1, g2, g3 = ptx.ld_v4(gamma + Int64(tidx * 16))
        gs = [g0, g1, g2, g3]
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        src = hid + Int64(m) * (H * 2)
        if half == 0:
            src = embed + ptx.ld_b64(ids + Int64(m) * 8) * (H * 2)
        w0, w1, w2, w3 = ptx.ld_v4_cg(src + Int64(tidx * 16))
        xs = [w0, w1, w2, w3]
        x0 = ptx.bf16x2_lo(w0)
        s = x0 * x0
        s = _fma(ptx.bf16x2_hi(w0), ptx.bf16x2_hi(w0), s)
        for e in cutlass.range_constexpr(1, 4):
            lo = ptx.bf16x2_lo(xs[e])
            hi = ptx.bf16x2_hi(xs[e])
            s = _fma(lo, lo, s)
            s = _fma(hi, hi, s)
        for d in cutlass.range_constexpr(5):
            s = s + ptx.shfl_xor_f32(s, Int32(16 >> d))
        if lane == 0:
            ptx.sts_f32(red + warp * 4, s)
        cute.arch.barrier()
        t = Float32(0.0)
        if lane < NT // 32:
            t = ptx.lds_f32(red + lane * 4)
        for d in cutlass.range_constexpr(5):
            t = t + ptx.shfl_xor_f32(t, Int32(16 >> d))
        r = _rsqrt_approx(t / Float32(float(H)) + Float32(self.eps))
        o = []
        for e in cutlass.range_constexpr(4):
            o.append(ptx.pack_bf16x2((ptx.bf16x2_lo(xs[e]) * r) * ptx.bf16x2_lo(gs[e]),
                                     (ptx.bf16x2_hi(xs[e]) * r) * ptx.bf16x2_hi(gs[e])))
        ptx.st_v4(out + Int64(m * (2 * H) + half * H + tidx * 8) * 2, o[0], o[1], o[2], o[3])


class InNorm:
    """grid (M,) x 768: row m of the FP32 eh_proj sum -> residual (BF16), pre = bf16((x * rstd) * norm_in) with the
    reference rmsnorm's rstd (fi_norm: FlashInfer's CuTe kernel, the row staged in shared memory); the row of acc back
    to zeros."""

    def __init__(self, eps: float, bf16_in: bool = False):
        # bf16_in: acc is the BF16 residual already (the eh GEMM's ordered split-K sum): pre only
        self.eps = float(eps)
        self.bf16_in = bool(bf16_in)
        self.cfg = fi_norm.FiCfg(H)

    @cute.jit
    def __call__(self, dummy: cute.Tensor, acc: Int64, w: Int64, residual: Int64, pre: Int64, M: Int32, stream):
        self.kernel(acc, w, residual, pre).launch(grid=[M, 1, 1], block=[NT, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, acc: Int64, w: Int64, residual: Int64, pre: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        sx = smem.allocate_tensor(BFloat16, self.cfg.stage_layout(), byte_alignment=16)
        red = smem.allocate_tensor(Float32, self.cfg.red_layout(), byte_alignment=16)
        rs = smem.allocate_array(Float32, 4, byte_alignment=16).toint()
        g0, g1, g2, g3 = ptx.ld_v4(w + Int64(tidx * 16))
        gs = [g0, g1, g2, g3]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        xs = []
        if cutlass.const_expr(self.bf16_in):
            x0, x1, x2, x3 = ptx.ld_v4_cg(acc + Int64(m * H + tidx * 8) * 2)
            xs = [x0, x1, x2, x3]
        else:
            ab = acc + Int64(m * H + tidx * 8) * 4
            a0, a1, a2, a3 = ptx.ld_v4_f32_cg(ab)
            a4, a5, a6, a7 = ptx.ld_v4_f32_cg(ab + 16)
            z = fp.zero()
            ptx.st_v4_f32(ab, z, z, z, z)
            ptx.st_v4_f32(ab + 16, z, z, z, z)
            av = [a0, a1, a2, a3, a4, a5, a6, a7]
            for e in cutlass.range_constexpr(4):
                xs.append(ptx.pack_bf16x2(av[2 * e], av[2 * e + 1]))
            ptx.st_v4(residual + Int64(m * H + tidx * 8) * 2, xs[0], xs[1], xs[2], xs[3])
        ptx.sts_v4(sx.iterator.toint() + tidx * 16, xs[0], xs[1], xs[2], xs[3])   # tile row 0 (row 1 unused)
        cute.arch.barrier()
        if tidx < Int32(self.cfg.num_threads):
            ssum = self.cfg.row_sumsq(sx, None, red, tidx, 1)
            if tidx == 0:
                ptx.sts_f32(rs, fi_norm.rstd_of(ssum, H, Float32(self.eps)))
        cute.arch.barrier()
        r = ptx.lds_f32(rs)
        o = []
        for e in cutlass.range_constexpr(4):
            o.append(ptx.pack_bf16x2((ptx.bf16x2_lo(xs[e]) * r) * ptx.bf16x2_lo(gs[e]),
                                     (ptx.bf16x2_hi(xs[e]) * r) * ptx.bf16x2_hi(gs[e])))
        ptx.st_v4(pre + Int64(m * H + tidx * 8) * 2, o[0], o[1], o[2], o[3])
