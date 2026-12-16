"""The MTP glue in front of eh_proj: combined = [RMSNorm(embed[ids]) * enorm | RMSNorm(prev_hidden) * hnorm].

    EhNorm   grid (M, 2): block (m, 0) the embedding half of row m, block (m, 1) the hidden half; 768 threads x 8
             values. SGLang fused_eh_norm's arithmetic (mtp_chain/eh.py's reproduction): FMA sum of squares in element
             order, warp butterflies 16..1, the 24 warp sums by butterflies, div.rn + rsqrt.approx (non-ftz),
             bf16((x * r) * w).

The projection itself is the column-split eh_proj_full (each rank computes 768 output columns over the whole
K = 12288 in FP32, one BF16 rounding at the gather seam): the native replicated projection's arithmetic, without
partial-sum rounding (gemm.Gemm + comm.GatherSeam).
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import fp, ptx

H = 6144
EPS = 1e-5


@cute.jit
def fma_f32(a: Float32, b: Float32, c: Float32) -> Float32:
    return cute.arch.inline_ptx("fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};", write_only_types=[Float32],
                                read_only_args=[a, b, c])


@cute.jit
def rsqrt_approx(x: Float32) -> Float32:
    return cute.arch.inline_ptx("rsqrt.approx.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x])


class EhNorm:
    def __init__(self, eps: float = EPS):
        self.eps = eps

    @cute.jit
    def __call__(self, dummy: cute.Tensor, ids: Int64, hid: Int64, embed: Int64, enorm: Int64, hnorm: Int64,
                 out: Int64, cvals: Int64, M: Int32, stream):
        """cvals: FP32 [eps, 6144] (xnorm.constants)."""
        self.kernel(ids, hid, embed, enorm, hnorm, out, cvals).launch(grid=[M, 2, 1], block=[768, 1, 1], stream=stream,
                                                              use_pdl=True)

    @cute.kernel
    def kernel(self, ids: Int64, hid: Int64, embed: Int64, enorm: Int64, hnorm: Int64, out: Int64, cvals: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        m, half, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_array(Float32, 32, byte_alignment=16).toint()
        gam = enorm if half == 0 else hnorm
        g0, g1, g2, g3 = ptx.ld_v4(gam + Int64(tidx * 16))
        gs = [g0, g1, g2, g3]
        # ids / prev_hidden may come from the previous kernel in the stream (eager chains): read after the wait
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        src = hid + Int64(m) * (H * 2)
        if half == 0:
            src = embed + ptx.ld_b64(ids + Int64(m) * 8) * (H * 2)
        w0, w1, w2, w3 = ptx.ld_v4(src + Int64(tidx * 16))
        ws = [w0, w1, w2, w3]
        x0 = ptx.bf16x2_lo(w0)
        s = x0 * x0
        s = fma_f32(ptx.bf16x2_hi(w0), ptx.bf16x2_hi(w0), s)
        for wv in (w1, w2, w3):
            lo = ptx.bf16x2_lo(wv)
            hi = ptx.bf16x2_hi(wv)
            s = fma_f32(lo, lo, s)
            s = fma_f32(hi, hi, s)
        for d in cutlass.range_constexpr(5):
            s = s + ptx.shfl_xor_f32(s, Int32(16 >> d))
        if lane == 0:
            ptx.sts_f32(red + warp * 4, s)
        cute.arch.barrier()
        t = Float32(0.0)
        if lane < 24:
            t = ptx.lds_f32(red + lane * 4)
        for d in cutlass.range_constexpr(5):
            t = t + ptx.shfl_xor_f32(t, Int32(16 >> d))
        r = rsqrt_approx(fp.add(fp.div(t, ptx.ld_f32(cvals + 4)), ptx.ld_f32(cvals)))
        o = []
        for e in cutlass.range_constexpr(4):
            o.append(ptx.pack_bf16x2((ptx.bf16x2_lo(ws[e]) * r) * ptx.bf16x2_lo(gs[e]),
                                     (ptx.bf16x2_hi(ws[e]) * r) * ptx.bf16x2_hi(gs[e])))
        ptx.st_v4(out + Int64(m * (2 * H) + half * H + tidx * 8) * 2, o[0], o[1], o[2], o[3])
