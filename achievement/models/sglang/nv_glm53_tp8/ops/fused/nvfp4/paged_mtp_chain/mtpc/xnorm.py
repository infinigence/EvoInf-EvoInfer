"""Bit-exact replicas of FlashInfer's CuTe-DSL RMSNormKernel / FusedAddRMSNormKernel as sgl_kernel calls them
(decoded from their PTX):

  * tpr threads per row (64 for H = 6144, 32 for H <= 3072), 128-thread CTAs; thread l of a row owns
    x[8 l + e + 8 tpr j] (e = 0..7 fastest, chunks j = 0 .. H / (8 tpr) - 1)
  * s = ((0 + x0^2) + x1^2) + ... in (j, e) order, separately rounded mul and add (no FMA)
  * warp butterflies 1, 2, 4, 8, 16 (s + shfl); a 64-thread row adds its two warp sums w0 + w1
  * mean = div.rn(s, H); rstd = rsqrt.approx.ftz(mean + eps); y = bf16((x * rstd) * (w + 0))
  * fused add: h = f32(x) + f32(r) (the squares are of the FP32 h), y = bf16((h * rstd) * (w + 0))
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import fp, ptx


class RmsNorm:
    """y[m] = RMSNorm(x[m] (+ r[m])) * w for m < M. x / r / y: row strides in elements (16-byte aligned rows)."""

    def __init__(self, H: int, eps: float, fused_add: bool = False):
        self.H, self.eps, self.add = H, eps, fused_add
        self.tpr = 64 if H > 3072 else 32
        assert H % (8 * self.tpr) == 0
        self.nch = H // (8 * self.tpr)
        self.rpc = 128 // self.tpr

    @cute.jit
    def __call__(self, dummy: cute.Tensor, x: Int64, ldx: Int32, r: Int64, ldr: Int32, w: Int64, y: Int64,
                 ldy: Int32, cvals: Int64, M: Int32, stream):
        self.kernel(x, ldx, r, ldr, w, y, ldy, cvals, M).launch(
            grid=[(M + self.rpc - 1) // self.rpc, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, x: Int64, ldx: Int32, r: Int64, ldr: Int32, w: Int64, y: Int64, ldy: Int32, cvals: Int64,
               M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_array(Float32, 8, byte_alignment=16).toint()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        self.row(x, ldx, r, ldr, w, y, ldy, cvals, M, bidx * self.rpc + tidx // self.tpr, tidx % self.tpr, red,
                 tidx // 32)

    @cute.jit
    def row(self, x: Int64, ldx: Int32, r: Int64, ldr: Int32, w: Int64, y: Int64, ldy: Int32, cvals: Int64,
            M: Int32, m: Int32, l: Int32, red: Int32, warp: Int32):
        """One row's share of thread l (all 128 threads of the CTA call it; rows >= M are computed on row 0's data
        and not stored, so the barriers stay uniform)."""
        mm = m if m < M else Int32(0)
        lane = l % 32
        xs = []
        for j in cutlass.range_constexpr(self.nch):
            col = 8 * l + 8 * self.tpr * j
            w0, w1, w2, w3 = ptx.ld_v4(x + (Int64(mm) * Int64(ldx) + Int64(col)) * 2)
            vs = [ptx.bf16x2_lo(w0), ptx.bf16x2_hi(w0), ptx.bf16x2_lo(w1), ptx.bf16x2_hi(w1),
                  ptx.bf16x2_lo(w2), ptx.bf16x2_hi(w2), ptx.bf16x2_lo(w3), ptx.bf16x2_hi(w3)]
            if cutlass.const_expr(self.add):
                q0, q1, q2, q3 = ptx.ld_v4(r + (Int64(mm) * Int64(ldr) + Int64(col)) * 2)
                rs = [ptx.bf16x2_lo(q0), ptx.bf16x2_hi(q0), ptx.bf16x2_lo(q1), ptx.bf16x2_hi(q1),
                      ptx.bf16x2_lo(q2), ptx.bf16x2_hi(q2), ptx.bf16x2_lo(q3), ptx.bf16x2_hi(q3)]
                for e in cutlass.range_constexpr(8):
                    vs[e] = fp.add(vs[e], rs[e])
            xs.append(vs)
        s = fp.zero()
        for j in cutlass.range_constexpr(self.nch):
            for e in cutlass.range_constexpr(8):
                s = fp.add(s, fp.mul(xs[j][e], xs[j][e]))
        for d in cutlass.range_constexpr(5):
            s = fp.add(ptx.shfl_xor_f32(s, Int32(1 << d)), s)
        if cutlass.const_expr(self.tpr == 64):
            if lane == 0:
                ptx.sts_f32(red + warp * 4, s)
            cute.arch.barrier()
            rw = (warp // 2) * 2
            s = fp.add(ptx.lds_f32(red + rw * 4), ptx.lds_f32(red + (rw + 1) * 4))
        eps = ptx.ld_f32(cvals)
        rstd = fp.rsqrt_ftz(fp.add(eps, fp.div(s, ptx.ld_f32(cvals + 4))))
        z = fp.zero()
        if m < M:
            for j in cutlass.range_constexpr(self.nch):
                col = 8 * l + 8 * self.tpr * j
                g0, g1, g2, g3 = ptx.ld_v4(w + Int64(col) * 2)
                gs = [ptx.bf16x2_lo(g0), ptx.bf16x2_hi(g0), ptx.bf16x2_lo(g1), ptx.bf16x2_hi(g1),
                      ptx.bf16x2_lo(g2), ptx.bf16x2_hi(g2), ptx.bf16x2_lo(g3), ptx.bf16x2_hi(g3)]
                o = []
                for e in cutlass.range_constexpr(4):
                    o.append(ptx.pack_bf16x2(fp.mul(fp.mul(rstd, xs[j][2 * e]), fp.add(gs[2 * e], z)),
                                             fp.mul(fp.mul(rstd, xs[j][2 * e + 1]), fp.add(gs[2 * e + 1], z))))
                ptx.st_v4(y + (Int64(m) * Int64(ldy) + Int64(col)) * 2, o[0], o[1], o[2], o[3])


def constants(eps: float, H: int):
    """The norm's FP32 constants buffer: [eps, H]."""
    import torch
    return torch.tensor([eps, float(H)], dtype=torch.float32)


class LatentNorms:
    """The attention front's two latent RMSNorms in one launch, plus the MLA KV row:
        CTAs [0, nq):       q latent  ql[m] = RMSNorm_2048(qkv[m, 0:2048]) q_norm            (4 rows per CTA)
        CTAs [nq, nq + nk): kv latent kl[m] = RMSNorm_512(qkv[m, 2048:2560]) k_norm, and the FP8 KV row
                            kv[slot[m]] = e4m3(kl[m]) | e4m3(rope(qkv[m, 2560:2624], pos[m]))   (xrope arithmetic)
    nq = nk = ceil(M / 4)."""

    def __init__(self, eps: float):
        self.q = RmsNorm(2048, eps)
        self.k = RmsNorm(512, eps)

    @cute.jit
    def __call__(self, dummy: cute.Tensor, qkv: Int64, qn: Int64, kn: Int64, ql: Int64, kl: Int64, cq: Int64,
                 ck: Int64, pos: Int64, slots: Int64, cos_sin: Int64, kv: Int64, M: Int32, stream):
        nq = (M + 3) // 4
        self.kernel(qkv, qn, kn, ql, kl, cq, ck, pos, slots, cos_sin, kv, M).launch(
            grid=[2 * nq, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, qkv: Int64, qn: Int64, kn: Int64, ql: Int64, kl: Int64, cq: Int64, ck: Int64, pos: Int64,
               slots: Int64, cos_sin: Int64, kv: Int64, M: Int32):
        from . import xrope
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_array(Float32, 8, byte_alignment=16).toint()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        nq = (M + 3) // 4
        if bidx < nq:
            self.q.row(qkv, Int32(2624), qkv, Int32(2624), qn, ql, Int32(2048), cq, M, bidx * 4 + tidx // 32,
                       tidx % 32, red, tidx // 32)
        else:
            m = (bidx - nq) * 4 + tidx // 32
            self.k.row(qkv + 2048 * 2, Int32(2624), qkv, Int32(2624), kn, kl, Int32(512), ck, M, m, tidx % 32, red,
                       tidx // 32)
            cute.arch.barrier()                       # kl rows complete (CTA-scope ordering of the global stores)
            # the KV row: thread l of row m converts kl[m, 16 l .. 16 l + 15]
            if m < M:
                l = tidx % 32
                slot = ptx.ld_b64(slots + Int64(m) * 8)
                krow = kv + slot * 576
                src = kl + (Int64(m) * 512 + Int64(16 * l)) * 2
                a0, a1, a2, a3 = ptx.ld_v4(src)
                b0, b1, b2, b3 = ptx.ld_v4(src + 16)
                ws = [a0, a1, a2, a3, b0, b1, b2, b3]
                o = []
                for i in cutlass.range_constexpr(4):
                    lo = xrope.e4m3x2(ptx.bf16x2_lo(ws[2 * i]), ptx.bf16x2_hi(ws[2 * i]))
                    hi = xrope.e4m3x2(ptx.bf16x2_lo(ws[2 * i + 1]), ptx.bf16x2_hi(ws[2 * i + 1]))
                    o.append(lo | (hi << 16))
                ptx.st_v4(krow + Int64(16 * l), o[0], o[1], o[2], o[3])
                p = ptx.ld_b64(pos + Int64(m) * 8)
                c = ptx.ld_f32(cos_sin + (p * 64 + Int64(l)) * 4)
                s = ptx.ld_f32(cos_sin + (p * 64 + Int64(32 + l)) * 4)
                wr = ptx.ld_b32(qkv + (Int64(m) * 2624 + Int64(2560 + 2 * l)) * 2)
                ke, ko = xrope.rope_pair(ptx.bf16x2_lo(wr), ptx.bf16x2_hi(wr), c, s)
                ptx.st_b16(krow + Int64(512 + 2 * l), xrope.e4m3x2(ke, ko))
