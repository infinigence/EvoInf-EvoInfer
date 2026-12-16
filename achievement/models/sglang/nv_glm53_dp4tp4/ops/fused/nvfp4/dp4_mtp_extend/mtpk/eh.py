"""The NextN glue before the layer: embedding lookup + enorm | hnorm (SGLang fused_eh_norm, bit for bit).

    combined[m] = [bf16((x * r) * enorm) for x = embed[ids[m]] | bf16((x * r) * hnorm) for x = prev_hidden[m]]
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import ptx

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


MC_RED_REL = "multimem.red.release.sys.global.add.u32 [{$r0}], {$r1};"


class EhNormMC(EhNorm):
    """EhNorm for the tensor-parallel eh_proj (small batches, kernel.py TP path): the same arithmetic, the combined
    half-row multimem.st'ed into row rank M + m of every rank's gathered combined buffer (gc_mc: this rank's block of
    the multicast address); after its stores (CTA barrier) every CTA adds 1 to this rank's cumulative arrival counter
    on every rank (f_cnt: multicast address, one multimem.red.release.sys), and CTA (0, 0) advances the local target by
    2 M (the CTAs per rank and call): the GEMM's producers wait for every rank's counter to reach it (idx_gemm
    tp_wait_cum). No flag round trip, no grid boundary in the hand-off."""

    @cute.jit
    def __call__(self, dummy: cute.Tensor, ids: Int64, hid: Int64, embed: Int64, enorm: Int64, hnorm: Int64,
                 gc_mc: Int64, f_cnt: Int64, tgt: Int64, M: Int32, stream):
        self.kmc(ids, hid, embed, enorm, hnorm, gc_mc, f_cnt, tgt, M).launch(grid=[M, 2, 1], block=[NT, 1, 1],
                                                                             stream=stream, use_pdl=True)

    @cute.kernel
    def kmc(self, ids: Int64, hid: Int64, embed: Int64, enorm: Int64, hnorm: Int64, gc_mc: Int64, f_cnt: Int64,
            tgt: Int64, M: Int32):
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
        if (m == 0) & (half == 0) & (tidx == 0):
            ptx.st_b32(tgt, ptx.ld_b32(tgt) + M * 2)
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
        ptx.mc_st_v4(gc_mc + Int64(m * (2 * H) + half * H + tidx * 8) * 2, o[0], o[1], o[2], o[3])
        cute.arch.barrier()                                    # the CTA's stores before its release
        if tidx == 0:
            cute.arch.inline_ptx(MC_RED_REL, read_only_args=[f_cnt, Int32(1)])
