"""The MTP glue's eh_proj GEMV, bit-compatible with the baseline's (SGLang fused_eh_norm + cuBLAS).

    partial[m, n] = sum_k combined[m, col0 + k] * eh[n, k]      (this rank's K-slice, k < 1536)
    combined = [RMSNorm(embed[ids]) * enorm | RMSNorm(prev_hidden) * hnorm]   (rank < 4: the embedding half)

Exactness: cuBLAS runs this GEMM as ONE accumulation chain per output over K in 16-wide tensor-core steps
(k = 0, 16, 32, ...), so a warp that chains mma.sync.m16n8k16 over the 96 k-tiles in order reproduces it bit for
bit; the normalized activation reproduces SGLang's fused_eh_norm (768 virtual threads of 8 elements, FMA sum of
squares, warp butterflies 16..1, div.rn + rsqrt.approx, (x * r) * w). The seam then sums the eight ranks' BF16
partials in rank order exactly as FlashInfer's fused all-reduce does, so the layer's residual x0 is the
baseline's, bit for bit.

Work split: 128 CTAs x 3 row tiles (16 outputs each); one warp per row tile runs its 96-step chain while a
producer warp streams the CTA's weights (packed per CTA, chunk-major) into a shared-memory ring.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

from . import ptx

H = 6144
K = 1536
KT = K // 16            # 96 k-tiles
TPC = 3                 # row tiles per CTA
G = H // 16 // TPC      # 128 CTAs
CH = 16                 # k-tiles per chunk
NCH = KT // CH          # 6 chunks
STAGE = TPC * CH * 512  # 24 KB
ST = 4
KP = H + 8              # activation row stride (elements)
CW = 8                  # consumer warps (staging / norm); warps 0..TPC-1 also run the chains
EPS = 1e-5


def pack_eh(w):
    """eh [6144, 1536] BF16 -> [G][NCH][TPC][CH][32 lanes][8] in mma A-fragment order (see gemv.pack_tiles)."""
    from .gemv import pack_tiles
    t = pack_tiles(w)                                     # [384, 96, 32, 8]
    t = t.view(G, TPC, NCH, CH, 32, 8).permute(0, 2, 1, 3, 4, 5)
    return t.contiguous()


@cute.jit
def fma_f32(a: Float32, b: Float32, c: Float32) -> Float32:
    return cute.arch.inline_ptx("fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};", write_only_types=[Float32],
                                read_only_args=[a, b, c])


@cute.jit
def rsqrt_approx(x: Float32) -> Float32:
    return cute.arch.inline_ptx("rsqrt.approx.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x])


class EhExact:
    NT = 32 * (CW + 1)
    PROBE = None
    PF_RANGES = ()      # ((addr, bytes), ...) of later kernels' weights to prefetch into L2 (prepare)

    @cute.jit
    def __call__(self, dummy: cute.Tensor, w: Int64, ids: Int64, hid: Int64, embed: Int64, gamma: Int64,
                 mc_slot: Int64, M: Int32, sel: Int32, col0: Int32, stream):
        self.kernel(w, ids, hid, embed, gamma, mc_slot, M, sel, col0).launch(
            grid=[G, 1, 1], block=[self.NT, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, w: Int64, ids: Int64, hid: Int64, embed: Int64, gamma: Int64, mc_slot: Int64, M: Int32,
               sel: Int32, col0: Int32):
        ptx.probe(self.PROBE, 0)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        smem = cutlass.utils.SmemAllocator()
        ring = smem.allocate_array(cutlass.Int8, ST * STAGE, byte_alignment=128).toint()
        act = smem.allocate_array(cutlass.BFloat16, 8 * KP, byte_alignment=128).toint()
        bars = smem.allocate_array(cutlass.Int64, 2 * ST + 1, byte_alignment=8).toint()
        vsum = smem.allocate_array(Float32, 8 * 32, byte_alignment=16).toint()     # [row][virtual warp]
        rst = smem.allocate_array(Float32, 8, byte_alignment=16).toint()
        otile = smem.allocate_array(Int32, TPC * 8 * 8, byte_alignment=16).toint()  # [tile][token][16 rows bf16]
        bar_act = bars + 8 * (2 * ST)
        cute.arch.griddepcontrol_launch_dependents()
        if tidx == 0:
            for s in cutlass.range_constexpr(ST):
                ptx.mbar_init(bars + 8 * s, Int32(1))
                ptx.mbar_init(bars + 8 * (ST + s), Int32(TPC))
            ptx.mbar_init(bar_act, Int32(1))
            ptx.mbar_init_fence()
        cute.arch.barrier()
        wbase = w + Int64(bidx) * Int64(NCH * STAGE)
        if warp == CW:
            if lane == 0:
                # the weights first (constant), then the activation rows (graph inputs)
                for c in cutlass.range_constexpr(ST):
                    ptx.mbar_arrive_expect_tx(bars + 8 * c, Int32(STAGE))
                    ptx.bulk_g2s(ring + c * STAGE, wbase + Int64(c * STAGE), Int32(STAGE), bars + 8 * c)
                if cutlass.const_expr(NCH > ST):
                    ptx.prefetch_share(wbase + Int64(ST * STAGE), Int64((NCH - ST) * STAGE), Int32(0), Int32(1))
                cute.arch.griddepcontrol_wait()
                ptx.mbar_arrive_expect_tx(bar_act, M * (H * 2))
                for m in cutlass.range(M, unroll=1):
                    src = hid + Int64(m) * (H * 2)
                    if sel == 0:
                        src = embed + ptx.ld_b64(ids + Int64(m) * 8) * (H * 2)
                    ptx.bulk_g2s(act + m * (KP * 2), src, Int32(H * 2), bar_act)
                for c in cutlass.range(ST, NCH, unroll=1):
                    s = c % ST
                    ptx.mbar_wait(bars + 8 * (ST + s), ((c // ST) - 1) & 1)
                    ptx.mbar_arrive_expect_tx(bars + 8 * s, Int32(STAGE))
                    ptx.bulk_g2s(ring + s * STAGE, wbase + Int64(c * STAGE), Int32(STAGE), bars + 8 * s)
                # the next GEMV's weights, once this CTA's own requests are out
                for rg in self.PF_RANGES:
                    ptx.prefetch_share(Int64(rg[0]), Int64(rg[1]), bidx, Int32(G))
        else:
            # this thread's 8 gamma values of the slice (a constant: before the activation lands)
            gi = tidx if tidx < K // 8 else Int32(0)
            g0, g1, g2, g3 = ptx.ld_v4(gamma + Int64(col0 + gi * 8) * 2)
            gs = [g0, g1, g2, g3]
            ptx.mbar_wait(bar_act, Int32(0))
            ptx.probe(self.PROBE, 1)
            ptx.probe(self.PROBE, 2)
            # ---- RMS of each source row, SGLang's order: virtual thread v (0..767) owns elements 8v .. 8v + 7
            for m in cutlass.range_constexpr(8):
                if m < M:
                    for q in cutlass.range_constexpr(3):
                        v = tidx + 256 * q
                        w0, w1, w2, w3 = ptx.lds_v4(act + (m * KP + v * 8) * 2)
                        x0 = ptx.bf16x2_lo(w0)
                        s = x0 * x0                              # fma(x, x, 0) = the rounded square
                        s = fma_f32(ptx.bf16x2_hi(w0), ptx.bf16x2_hi(w0), s)
                        for wv in (w1, w2, w3):
                            lo = ptx.bf16x2_lo(wv)
                            hi = ptx.bf16x2_hi(wv)
                            s = fma_f32(lo, lo, s)
                            s = fma_f32(hi, hi, s)
                        for d in cutlass.range_constexpr(5):
                            s = s + ptx.shfl_xor_f32(s, Int32(16 >> d))
                        if lane == 0:
                            ptx.sts_f32(vsum + (m * 32 + warp + 8 * q) * 4, s)
            cute.arch.barrier(barrier_id=1, number_of_threads=CW * 32)
            if warp < 8:
                m = warp
                if m < M:
                    t = Float32(0.0)
                    if lane < 24:
                        t = ptx.lds_f32(vsum + (m * 32 + lane) * 4)
                    for d in cutlass.range_constexpr(5):
                        t = t + ptx.shfl_xor_f32(t, Int32(16 >> d))
                    if lane == 0:
                        ptx.sts_f32(rst + m * 4, rsqrt_approx(t / Float32(float(H)) + Float32(EPS)))
            cute.arch.barrier(barrier_id=1, number_of_threads=CW * 32)
            # ---- normalize this rank's 1536-column slice in place: bf16((x * r) * w)
            for m in cutlass.range_constexpr(8):
                if m < M:
                    r = ptx.lds_f32(rst + m * 4)
                    if tidx < K // 8:
                        a = act + (m * KP + col0 + tidx * 8) * 2
                        w0, w1, w2, w3 = ptx.lds_v4(a)
                        xs = [w0, w1, w2, w3]
                        o = []
                        for e in cutlass.range_constexpr(4):
                            o.append(ptx.pack_bf16x2((ptx.bf16x2_lo(xs[e]) * r) * ptx.bf16x2_lo(gs[e]),
                                                     (ptx.bf16x2_hi(xs[e]) * r) * ptx.bf16x2_hi(gs[e])))
                        ptx.sts_v4(a, o[0], o[1], o[2], o[3])
            cute.arch.barrier(barrier_id=1, number_of_threads=CW * 32)
            if warp < TPC:
                # ---- the chain of row tile 3 * bidx + warp: 96 mma.sync in k order
                g = lane // 4
                cq = lane % 4
                arow = act + (g * KP + col0 + 2 * cq) * 2
                bval = g < M
                d0 = Float32(0.0)
                d1 = Float32(0.0)
                d2 = Float32(0.0)
                d3 = Float32(0.0)
                for c in cutlass.range(NCH, unroll=1):
                    s = c % ST
                    ptx.mbar_wait(bars + 8 * s, (c // ST) & 1)
                    base = ring + s * STAGE + warp * (CH * 512) + lane * 16
                    for kt in cutlass.range_constexpr(CH):
                        a0, a1, a2, a3 = ptx.lds_v4(base + kt * 512)
                        b0 = Int32(0)
                        b1 = Int32(0)
                        if bval:
                            kk = (c * CH + kt) * 16
                            b0 = ptx.lds_b32(arow + kk * 2)
                            b1 = ptx.lds_b32(arow + (kk + 8) * 2)
                        d0, d1, d2, d3 = ptx.mma_bf16(a0, a1, a2, a3, b0, b1, d0, d1, d2, d3)
                    cute.arch.sync_warp()
                    if lane == 0:
                        ptx.mbar_arrive(bars + 8 * (ST + s))
                # d0 = (row g, token 2cq), d1 = (g, 2cq + 1), d2 = (g + 8, 2cq), d3 = (g + 8, 2cq + 1): bf16 to smem
                tb = otile + warp * (8 * 8 * 4)
                ptx.sts_u16(tb + ((2 * cq) * 16 + g) * 2, ptx.bf16_bits(d0))
                ptx.sts_u16(tb + ((2 * cq + 1) * 16 + g) * 2, ptx.bf16_bits(d1))
                ptx.sts_u16(tb + ((2 * cq) * 16 + g + 8) * 2, ptx.bf16_bits(d2))
                ptx.sts_u16(tb + ((2 * cq + 1) * 16 + g + 8) * 2, ptx.bf16_bits(d3))
                cute.arch.sync_warp()
                if lane < 2 * M:
                    tok = lane // 2
                    half = lane % 2
                    v0, v1, v2, v3 = ptx.lds_v4(tb + (tok * 16 + half * 8) * 2)
                    rt = bidx * TPC + warp
                    ptx.mc_st_v4(mc_slot + Int64(tok * H + rt * 16 + half * 8) * 2, ptx.no_neg_zero_bf16x2(v0),
                                 ptx.no_neg_zero_bf16x2(v1), ptx.no_neg_zero_bf16x2(v2), ptx.no_neg_zero_bf16x2(v3))
                ptx.probe(self.PROBE, 3)
