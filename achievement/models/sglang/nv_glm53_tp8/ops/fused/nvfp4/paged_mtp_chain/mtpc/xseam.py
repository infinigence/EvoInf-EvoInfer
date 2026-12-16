"""Bit-exact TP8 seams over the NVLS buffers of comm.Symm (BF16 -0.0 = not-yet-written sentinel, writers turn -0.0
into +0.0, readers put the sentinel back):

  GatherNorm  EH all-gather + norm_in: every rank's XGemm(eh, mc) epilogue multicasts its 768 residual columns; the
              row is polled from the local gather buffer, kept as x0 and normalized with FlashInfer's RMSNormKernel
              arithmetic (xnorm: 64 threads per row, thread l owns columns 8 l + 512 j + e).
  Seam1       FlashInfer trtllm_mnnvl allreduce_fusion (attention seam): rank-order FP32 sum -> BF16, x = bf16(sum +
              residual) and the RMSNorm of the strategy the reference picks for M rows:
                oneshot (M <= 10): squares bf16(x x) summed per thread, 96-thread CTAs (w0 + w2) + w1, cluster of 8
                                   summed in order; div.approx.ftz, rsqrt.approx.ftz; y = bf16((x r) (0 + g))
                twoshot (M >= 11): the sum sanitized (-0 -> +0); FMA squares; 8 x 96-thread CTAs (M <= 18) or
                                   4 x 192 ((w0 + w4) + w2) + ((w1 + w5) + w3); y = bf16(((0 + g) x) r)
  FinalSeam   the MoE finalize (bf16 of the top-8 FMA chain over the GEMM2 rows) + shared expert add, then SGLang's
              1shot push all-reduce (acc = v0 + v1 + ... + v7) and FlashInfer's FusedAddRMSNormKernel (head norm).
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import fp, ptx
from .comm import H, SLOT_BYTES

SENT = -2147450880          # 0x80008000


@cute.jit
def poll16(a: Int64):
    """The 16 bytes at `a` once no half is the sentinel; the sentinel is put back."""
    w0, w1, w2, w3 = ptx.ld_v4_sys(a)
    bad = ptx.has_neg_zero_bf16x2(w0) | ptx.has_neg_zero_bf16x2(w1) | ptx.has_neg_zero_bf16x2(w2) | \
        ptx.has_neg_zero_bf16x2(w3)
    while bad != 0:
        w0, w1, w2, w3 = ptx.ld_v4_sys(a)
        bad = ptx.has_neg_zero_bf16x2(w0) | ptx.has_neg_zero_bf16x2(w1) | ptx.has_neg_zero_bf16x2(w2) | \
            ptx.has_neg_zero_bf16x2(w3)
    S = Int32(SENT)
    ptx.st_v4(a, S, S, S, S)
    return w0, w1, w2, w3


@cute.jit
def poll8(slots: Int64, off: Int64):
    """The 16 bytes at `off` of all eight rank slots (loads issued together; re-polled until no half is the
    sentinel); the sentinel is put back in all eight. Returns [8][4] words."""
    vals = []
    for r in cutlass.range_constexpr(8):
        w0, w1, w2, w3 = ptx.ld_v4_sys(slots + Int64(r * SLOT_BYTES) + off)
        vals.append([w0, w1, w2, w3])
    bad = Int32(0)
    for r in cutlass.range_constexpr(8):
        for e in cutlass.range_constexpr(4):
            bad = bad | ptx.has_neg_zero_bf16x2(vals[r][e])
    while bad != 0:
        bad = Int32(0)
        for r in cutlass.range_constexpr(8):
            w0, w1, w2, w3 = ptx.ld_v4_sys(slots + Int64(r * SLOT_BYTES) + off)
            vals[r] = [w0, w1, w2, w3]
        for r in cutlass.range_constexpr(8):
            for e in cutlass.range_constexpr(4):
                bad = bad | ptx.has_neg_zero_bf16x2(vals[r][e])
    S = Int32(SENT)
    for r in cutlass.range_constexpr(8):
        ptx.st_v4(slots + Int64(r * SLOT_BYTES) + off, S, S, S, S)
    return vals


@cute.jit
def negz(v: Float32) -> Float32:
    """+0.0 -> -0.0 (other values unchanged)."""
    b = v.bitcast(Int32)
    return (Int32(-2147483648) if b == 0 else b).bitcast(Float32)


@cute.jit
def unpack8(ws):
    out = []
    for e in cutlass.range_constexpr(4):
        out.append(ptx.bf16x2_lo(ws[e]))
        out.append(ptx.bf16x2_hi(ws[e]))
    return out


@cute.jit
def push16(mc: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32):
    ptx.mc_st_v4(mc, ptx.no_neg_zero_bf16x2(w0), ptx.no_neg_zero_bf16x2(w1), ptx.no_neg_zero_bf16x2(w2),
                 ptx.no_neg_zero_bf16x2(w3))


@cute.jit
def row_rstd64(xs, nch: cutlass.Constexpr[int], red: Int32, warp: Int32, lane: Int32, cvals: Int64) -> Float32:
    """FlashInfer RMSNorm / FusedAddRMSNorm rstd of a 64-thread row (xs[j][e] FP32): ((0 + x^2) + ...) in (j, e)
    order, butterflies 1..16, the two warp sums added, div.rn by H, rsqrt.approx.ftz(eps + mean)."""
    s = fp.zero()
    for j in cutlass.range_constexpr(nch):
        for e in cutlass.range_constexpr(8):
            s = fp.add(s, fp.mul(xs[j][e], xs[j][e]))
    for d in cutlass.range_constexpr(5):
        s = fp.add(ptx.shfl_xor_f32(s, Int32(1 << d)), s)
    if lane == 0:
        ptx.sts_f32(red + warp * 4, s)
    cute.arch.barrier()
    rw = (warp // 2) * 2
    s = fp.add(ptx.lds_f32(red + rw * 4), ptx.lds_f32(red + (rw + 1) * 4))
    return fp.rsqrt_ftz(fp.add(ptx.ld_f32(cvals), fp.div(s, ptx.ld_f32(cvals + 4))))


@cute.jit
def row_rstd_smem(xrow: Int32, red: Int32, tidx: Int32, cvals: Int64) -> Float32:
    """FlashInfer RMSNorm / FusedAddRMSNorm rstd of a 6144-row staged as FP32 in shared memory (xrow): threads
    0..63 run thread l's chain ((0 + x0^2) + x1^2) ... over x[8 l + e + 512 j] in (j, e) order, butterflies
    1..16, w0 + w1, div.rn, rsqrt.approx.ftz(eps + mean). All threads of the CTA call it; returns rstd to all."""
    lane = tidx % 32
    warp = tidx // 32
    if tidx < 64:
        s = fp.zero()
        for j in cutlass.range_constexpr(H // 512):
            v0, v1, v2, v3 = ptx.lds_v4_f32(xrow + (8 * tidx + 512 * j) * 4)
            v4, v5, v6, v7 = ptx.lds_v4_f32(xrow + (8 * tidx + 512 * j + 4) * 4)
            for v in (v0, v1, v2, v3, v4, v5, v6, v7):
                s = fp.add(s, fp.mul(v, v))
        for d in cutlass.range_constexpr(5):
            s = fp.add(ptx.shfl_xor_f32(s, Int32(1 << d)), s)
        if lane == 0:
            ptx.sts_f32(red + warp * 4, s)
    cute.arch.barrier()
    s2 = fp.add(ptx.lds_f32(red), ptx.lds_f32(red + 4))
    return fp.rsqrt_ftz(fp.add(ptx.ld_f32(cvals), fp.div(s2, ptx.ld_f32(cvals + 4))))


class GatherNorm:
    """grid M x 768 threads: thread t polls columns 8t .. 8t + 7 of the gathered row (x0), the row is staged in
    shared memory for the exact rstd chain, then pre[m] = bf16((rstd x) (w + 0))."""

    @cute.jit
    def __call__(self, dummy: cute.Tensor, glocal: Int64, w: Int64, x0: Int64, pre: Int64, cvals: Int64, M: Int32,
                 stream):
        self.kernel(glocal, w, x0, pre, cvals).launch(grid=[M, 1, 1], block=[768, 1, 1], stream=stream,
                                                      use_pdl=True)

    @cute.kernel
    def kernel(self, glocal: Int64, w: Int64, x0: Int64, pre: Int64, cvals: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        xrow = smem.allocate_array(Float32, H, byte_alignment=16).toint()
        red = smem.allocate_array(Float32, 8, byte_alignment=16).toint()
        g0, g1, g2, g3 = ptx.ld_v4(w + Int64(tidx * 16))
        gs = unpack8([g0, g1, g2, g3])
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        off = Int64(m * H + tidx * 8) * 2
        w0, w1, w2, w3 = poll16(glocal + off)
        ptx.st_v4(x0 + off, w0, w1, w2, w3)
        xs = unpack8([w0, w1, w2, w3])
        ptx.sts_v4_f32(xrow + tidx * 32, xs[0], xs[1], xs[2], xs[3])
        ptx.sts_v4_f32(xrow + tidx * 32 + 16, xs[4], xs[5], xs[6], xs[7])
        cute.arch.barrier()
        rstd = row_rstd_smem(xrow, red, tidx, cvals)
        zf = fp.zero()
        o = []
        for e in cutlass.range_constexpr(4):
            o.append(ptx.pack_bf16x2(fp.mul(fp.mul(rstd, xs[2 * e]), fp.add(gs[2 * e], zf)),
                                     fp.mul(fp.mul(rstd, xs[2 * e + 1]), fp.add(gs[2 * e + 1], zf))))
        ptx.st_v4(pre + off, o[0], o[1], o[2], o[3])


class Seam1:
    """grid M x 768 threads (thread t = columns 8t .. 8t + 7 = FlashInfer's packed index t)."""

    def __init__(self, M: int, pushed: bool = False):
        self.M = M
        self.pushed = pushed                        # the producer GEMM already multicast the partial rows
        self.oneshot = M <= 10
        self.cta = 96 if M <= 18 else 192          # adjustGridConfig: 8 x 96 (M <= 18) / 4 x 192

    @cute.jit
    def __call__(self, dummy: cute.Tensor, src: Int64, mc_slot: Int64, slots: Int64, res: Int64, w: Int64, x1: Int64,
                 pre: Int64, cvals: Int64, pf: Int64, M: Int32, stream):
        """pf: an L2 prefetch table [n, (addr, bytes) x n] of later kernels' weights (issued while polling)."""
        self.kernel(src, mc_slot, slots, res, w, x1, pre, cvals, pf).launch(grid=[M, 1, 1], block=[768, 1, 1],
                                                                              stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, src: Int64, mc_slot: Int64, slots: Int64, res: Int64, w: Int64, x1: Int64, pre: Int64,
               cvals: Int64, pf: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_array(Float32, 32, byte_alignment=16).toint()
        warp = tidx // 32
        lane = tidx % 32
        if tidx == 32:                                    # constants: before the wait
            nrg = Int32(ptx.ld_b64(pf))
            nparts = cute.arch.grid_dim()[0]
            for rg in cutlass.range(nrg, unroll=1):
                ptx.prefetch_share(ptx.ld_b64(pf + Int64(8 + 16 * rg)), ptx.ld_b64(pf + Int64(16 + 16 * rg)), m,
                                   nparts)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        off = Int64(m * H + tidx * 8) * 2
        if cutlass.const_expr(not self.pushed):
            p0, p1, p2, p3 = ptx.ld_v4_cg(src + off)
            push16(mc_slot + off, p0, p1, p2, p3)
        r0, r1, r2, r3 = ptx.ld_v4_cg(res + off)
        rs = unpack8([r0, r1, r2, r3])
        raw = poll8(slots, off)
        vals = []
        for r in cutlass.range_constexpr(8):
            vals.append(unpack8(raw[r]))
        xs = []
        for e in cutlass.range_constexpr(8):
            a = fp.zero()
            for r in cutlass.range_constexpr(8):
                a = fp.add(a, vals[r][e])
            sb = fp.bf16_round(a)
            if cutlass.const_expr(not self.oneshot):
                sb = fp.add(sb, fp.zero())        # sanitize -0 -> +0 (0 + x)
            xs.append(fp.bf16_round(fp.add(sb, rs[e])))
        o = []
        for e in cutlass.range_constexpr(4):
            o.append(ptx.pack_bf16x2(xs[2 * e], xs[2 * e + 1]))
        ptx.st_v4(x1 + off, o[0], o[1], o[2], o[3])
        s = fp.zero()
        for e in cutlass.range_constexpr(8):
            if cutlass.const_expr(self.oneshot):
                s = fp.add_ftz(s, fp.bf16_round(fp.mul(xs[e], xs[e])))
            else:
                s = fp.fma_ftz(xs[e], xs[e], s)
        for d in cutlass.range_constexpr(5):
            s = fp.add_ftz(s, ptx.shfl_xor_f32(s, Int32(16 >> d)))
        if lane == 0:
            ptx.sts_f32(red + warp * 4, s)
        cute.arch.barrier()
        ws = []
        for q in cutlass.range_constexpr(6):
            v0, v1, v2, v3 = ptx.lds_v4_f32(red + q * 16)
            ws += [v0, v1, v2, v3]
        full = fp.zero()
        if cutlass.const_expr(self.cta == 96):
            for j in cutlass.range_constexpr(8):
                full = fp.add_ftz(full, fp.add_ftz(fp.add_ftz(ws[3 * j], ws[3 * j + 2]), ws[3 * j + 1]))
        else:
            for j in cutlass.range_constexpr(4):
                b = 6 * j
                full = fp.add_ftz(full, fp.add_ftz(fp.add_ftz(fp.add_ftz(ws[b], ws[b + 4]), ws[b + 2]),
                                                   fp.add_ftz(fp.add_ftz(ws[b + 1], ws[b + 5]), ws[b + 3])))
        # fullSum / tokenDim + eps under -use_fast_math: FFMA(rcp.approx(H), fullSum, eps) (SASS)
        rstd = fp.rsqrt_ftz(fp.fma_ftz(fp.rcp_ftz(ptx.ld_f32(cvals + 4)), full, ptx.ld_f32(cvals)))
        g0, g1, g2, g3 = ptx.ld_v4(w + Int64(tidx * 16))
        gs = unpack8([g0, g1, g2, g3])
        zf = fp.zero()
        y = []
        for e in cutlass.range_constexpr(8):
            if cutlass.const_expr(self.oneshot):
                y.append(fp.mul_ftz(fp.mul_ftz(xs[e], rstd), fp.add_ftz(gs[e], zf)))
            else:
                y.append(fp.mul_ftz(fp.mul_ftz(fp.add_ftz(gs[e], zf), xs[e]), rstd))
        o2 = []
        for e in cutlass.range_constexpr(4):
            o2.append(ptx.pack_bf16x2(y[2 * e], y[2 * e + 1]))
        ptx.st_v4(pre + off, o2[0], o2[1], o2[2], o2[3])


class FinalSeam:
    """grid M x 768 threads, thread t = columns 8t .. 8t + 7: the rank partial bf16(bf16(sum_k fma(w_k, g2[8 m + k],
    .)) + shared) is pushed to slot[me] of every rank; hidden = bf16(v0 + v1 + ... + v7) (SGLang 1shot push, +0 sent
    as -0); h = hidden + residual (FP32, staged in shared memory for the exact FusedAddRMSNorm chain);
    out = bf16((rstd h) (w + 0))."""

    @cute.jit
    def __call__(self, dummy: cute.Tensor, g2: Int64, wts: Int64, shared: Int64, mc_slot: Int64,
                 slots: Int64, res: Int64, w: Int64, out: Int64, cvals: Int64, M: Int32, stream):
        self.kernel(g2, wts, shared, mc_slot, slots, res, w, out, cvals).launch(
            grid=[M, 1, 1], block=[768, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, g2: Int64, wts: Int64, shared: Int64, mc_slot: Int64, slots: Int64, res: Int64,
               w: Int64, out: Int64, cvals: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        xrow = smem.allocate_array(Float32, H, byte_alignment=16).toint()
        red = smem.allocate_array(Float32, 8, byte_alignment=16).toint()
        g0_, g1_, g2_, g3_ = ptx.ld_v4(w + Int64(tidx * 16))
        gs = unpack8([g0_, g1_, g2_, g3_])
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        col = tidx * 8
        off = Int64(m * H + col) * 2
        wk = []
        for k in cutlass.range_constexpr(8):
            wk.append(ptx.bf16x2_lo(ptx.ld_b16(wts + Int64(m * 8 + k) * 2)))
        rows = []
        for k in cutlass.range_constexpr(8):
            q0, q1, q2, q3 = ptx.ld_v4_cg(g2 + (Int64(m * 8 + k) * H + Int64(col)) * 2)
            rows.append(unpack8([q0, q1, q2, q3]))
        acc = []
        for e in cutlass.range_constexpr(8):
            a = fp.zero()
            for k in cutlass.range_constexpr(8):
                a = fp.fma_ftz(wk[k], rows[k][e], a)
            acc.append(a)
        s0, s1, s2, s3 = ptx.ld_v4_cg(shared + off)
        sv = unpack8([s0, s1, s2, s3])
        pw = []
        for e in cutlass.range_constexpr(4):
            lo = fp.add(fp.bf16_round(acc[2 * e]), sv[2 * e])
            hi = fp.add(fp.bf16_round(acc[2 * e + 1]), sv[2 * e + 1])
            pw.append(ptx.pack_bf16x2(lo, hi))
        push16(mc_slot + off, pw[0], pw[1], pw[2], pw[3])
        r0, r1, r2, r3 = ptx.ld_v4_cg(res + off)
        rv = unpack8([r0, r1, r2, r3])
        raw = poll8(slots, off)
        vals = []
        for r in cutlass.range_constexpr(8):
            vals.append(unpack8(raw[r]))
        hv = []
        for e in cutlass.range_constexpr(8):
            # SGLang's 1shot push sends +0 as -0 (its empty marker): a zero term is -0 in its sum
            a = negz(vals[0][e])
            for r in cutlass.range_constexpr(1, 8):
                a = fp.add(a, negz(vals[r][e]))
            hv.append(fp.add(fp.bf16_round(a), rv[e]))
        ptx.sts_v4_f32(xrow + tidx * 32, hv[0], hv[1], hv[2], hv[3])
        ptx.sts_v4_f32(xrow + tidx * 32 + 16, hv[4], hv[5], hv[6], hv[7])
        cute.arch.barrier()
        rstd = row_rstd_smem(xrow, red, tidx, cvals)
        zf = fp.zero()
        o = []
        for e in cutlass.range_constexpr(4):
            o.append(ptx.pack_bf16x2(fp.mul(fp.mul(rstd, hv[2 * e]), fp.add(gs[2 * e], zf)),
                                     fp.mul(fp.mul(rstd, hv[2 * e + 1]), fp.add(gs[2 * e + 1], zf))))
        ptx.st_v4(out + off, o[0], o[1], o[2], o[3])


def constants(eps: float):
    """[eps, H] FP32 (the seams' constant buffer)."""
    import torch
    return torch.tensor([eps, float(H)], dtype=torch.float32)
