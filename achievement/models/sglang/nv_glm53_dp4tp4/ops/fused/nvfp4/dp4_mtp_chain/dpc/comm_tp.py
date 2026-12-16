"""    EhGather   grid (4 M, 2) x 768, CTA (t, half), gathered row t = (r', m): rank r' == this rank multicasts its
               prev_hidden row m (half 1) / its id (half 0, one 16-byte chunk) into row t of every rank's GH; every
               CTA polls its chunk of local GH row t, re-arms it, and writes half `half` of combined row t =
               RMSNorm(embed[id]) enorm | RMSNorm(prev_hidden) hnorm (eh.EhNorm's arithmetic) -> comb4 [4 M, 12288]
    eh TP      gemm2.Gemm2 lsum: this rank's 1536 eh_proj rows over K = 12288 for the 4 M rows, cuBLAS's 3 K splits
               summed in order, one BF16 rounding (the reference's F.linear bit for bit) -> EY [4 M, 1536]
    EhReturn   grid (4 M,) x 256, CTA t: EY row t multimem.st'ed into columns [1536 r, +1536) of row t of every rank's
               GR (the gathered residual); the CTAs of this rank's own rows then poll their GR row and write residual /
               pre = RMSNorm(residual) norm_in (the reference rmsnorm's arithmetic, fi_norm)
    OinBcast   grid (4 M,) x 256, CTA (q, m): quarter q of this rank's o_in row m multimem.st'ed into row r M + m of
               every rank's GO; then the CTA polls local GO row q M + m (rank q's row m)
    o TP       gemm2.Gemm2 lsum: this rank's 1536 o_proj rows over K = 16384 for the 4 M rows, cuBLAS's 3 K splits
               (boundaries 5504 / 11008) summed in order, one BF16 rounding -> OY [4 M, 1536]
    TPSeam     grid (4 M,) x 256, CTA t: OY row t -> columns [1536 r, +1536) of row t of every rank's ATT, GO's row
               re-armed (the GEMM that read it has completed); then polls ATT row t
               and GR row t and runs the post-attention seam of row t on every rank (the same bits everywhere):
               h = att + res (FP32), res_mid = bf16(h) for this rank's own rows, x = bf16((h rsqrt(mean h^2 + eps))
               w_post) into row t of the local MoE input XT; ATT / GR row t back to -0.0.

Re-arm order (no fences): every buffer row a call reads is re-armed by its last reader in that call (GH: EhGather,
GO / ATT / GR: TPSeam); a peer writes it in the next call only after its next call observed this rank's EhGather
push of that call, sent after this rank's whole previous call (kernel order) -- the re-arms -- completed.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64

from . import norm, ptx
from .comm import (HID, SENT2, THREADS, VPT, WARPS, _NormSmem2, _fi_rstd2, has_sentinel4, ld_v4, ld_v4_sys, mc_st_v4,
                   pack_bf16x2, poll_load, st_v4, unpack_bf16x2, unzero2)
from .eh import _fma, _rsqrt_approx

OIN = 16384                     # o_proj's input width (64 heads x 256)
TPC = HID // 4                  # 1536 output columns per rank
GHW = HID + 8                   # GH row: prev_hidden (6144 BF16) + the id chunk (8 BF16 words: 16 bytes)
ENT = HID // 8                  # 768 threads: one 16-byte chunk of a 6144-wide BF16 row each
OQ = OIN // 4 // 8 // THREADS   # 16-byte chunks per thread of an o_in quarter row (2)
OV = OIN // 8 // THREADS        # ... of a whole o_in row (8)


@cute.jit
def _poll1(a: Int64):
    """One 16-byte chunk polled until no BF16 -0.0 is left (system-scope relaxed loads); the last load is the data."""
    q0, q1, q2, q3 = ld_v4_sys(a)
    while has_sentinel4(q0, q1, q2, q3) != Int32(0):
        q0, q1, q2, q3 = ld_v4_sys(a)
    return q0, q1, q2, q3


@cute.jit
def _slice_push16(src: Int64, dst_mc: Int64):
    """16 bytes (8 BF16) of src multimem.st'ed at dst_mc (-0.0 sent as +0.0)."""
    w0, w1, w2, w3 = ptx.ld_v4_cg(src)
    mc_st_v4(dst_mc, unzero2(w0), unzero2(w1), unzero2(w2), unzero2(w3))


@cute.jit
def _bf16_slice_push(src32: Int64, dst_mc: Int64, t: Int32):
    """8 FP32 of src32 (thread chunk t) -> one BF16 rounding -> 16 bytes multimem.st'ed at dst_mc; src re-zeroed."""
    a0, a1, a2, a3 = ptx.ld_v4_f32_cg(src32)
    a4, a5, a6, a7 = ptx.ld_v4_f32_cg(src32 + Int64(16))
    zf = cute.arch.inline_ptx("mov.b32 {$w0}, 0;", write_only_types=[Float32], read_only_args=[])
    ptx.st_v4_f32(src32, zf, zf, zf, zf)
    ptx.st_v4_f32(src32 + Int64(16), zf, zf, zf, zf)
    mc_st_v4(dst_mc, unzero2(pack_bf16x2(a0, a1)), unzero2(pack_bf16x2(a2, a3)), unzero2(pack_bf16x2(a4, a5)),
             unzero2(pack_bf16x2(a6, a7)))


class EhGather:
    def __init__(self, eps: float):
        self.eps = float(eps)

    @cute.jit
    def __call__(self, dummy: cute.Tensor, ids: Int64, hid: Int64, embed: Int64, enorm: Int64, hnorm: Int64,
                 gh_mc: Int64, gh_loc: Int64, ghh_loc: Int64, out: Int64, rank: Int32, M: Int32, push: Int32, stream):
        self.kernel(ids, hid, embed, enorm, hnorm, gh_mc, gh_loc, ghh_loc, out, rank, M, push).launch(
            grid=[4 * M, 2, 1], block=[ENT, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, ids: Int64, hid: Int64, embed: Int64, enorm: Int64, hnorm: Int64, gh_mc: Int64, gh_loc: Int64,
               ghh_loc: Int64, out: Int64, rank: Int32, M: Int32, push: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        t, half, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_array(Float32, 32, byte_alignment=16).toint()
        sid = smem.allocate_array(Int32, 4, byte_alignment=16).toint()
        gamma = enorm if half == 0 else hnorm
        g0, g1, g2, g3 = ptx.ld_v4(gamma + Int64(tidx * 16))
        gs = [g0, g1, g2, g3]
        rr = t // M
        m = t - rr * M
        mine = rr == rank
        if push != Int32(0):
            cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        row = gh_loc + Int64(t) * Int64(GHW * 2)
        hrow = ghh_loc + Int64(t) * Int64(HID * 2) + Int64(tidx * 16)
        w0 = Int32(0)
        w1 = Int32(0)
        w2 = Int32(0)
        w3 = Int32(0)
        sw = Int32(SENT2)
        if half == 1:
            if push != Int32(0):
                if mine:
                    x0, x1, x2, x3 = ptx.ld_v4_cg(hid + (Int64(m) * Int64(HID) + Int64(tidx * 8)) * 2)
                    mc_st_v4(gh_mc + Int64(t) * Int64(GHW * 2) + Int64(tidx * 16), unzero2(x0), unzero2(x1),
                             unzero2(x2), unzero2(x3))
                w0, w1, w2, w3 = _poll1(row + Int64(tidx * 16))
                st_v4(row + Int64(tidx * 16), sw, sw, sw, sw)               # re-armed: its only reader
                # the previous call's GHH push (or prepare's +0.0) consumed and re-armed: never a sentinel here
                _poll1(hrow)
                st_v4(hrow, sw, sw, sw, sw)
            else:
                w0, w1, w2, w3 = _poll1(hrow)
                st_v4(hrow, sw, sw, sw, sw)
        else:
            if tidx == 0:
                if mine:
                    idv = ptx.ld_b64(ids + Int64(m) * 8)
                    lo = Int32(idv & Int64(0x7FFF))
                    hi = Int32((idv >> Int64(15)) & Int64(0x7FFF))
                    top = Int32((idv >> Int64(30)) & Int64(0x7FFF))
                    zi = Int32(0)
                    mc_st_v4(gh_mc + Int64(t) * Int64(GHW * 2) + Int64(HID * 2), lo | (hi << 16), top, zi, zi)
                p0, p1, p2, p3 = _poll1(row + Int64(HID * 2))
                st_v4(row + Int64(HID * 2), sw, sw, sw, sw)
                ptx.sts_b32(sid, (p0 & Int32(0x7FFF)) | (((p0 >> 16) & Int32(0x7FFF)) << 15) | (p1 << 30))
            cute.arch.barrier()
            idx = Int64(ptx.lds_b32(sid))
            w0, w1, w2, w3 = ptx.ld_v4(embed + idx * Int64(HID * 2) + Int64(tidx * 16))
        xs = [w0, w1, w2, w3]
        x0f = ptx.bf16x2_lo(w0)
        s = x0f * x0f
        s = _fma(ptx.bf16x2_hi(w0), ptx.bf16x2_hi(w0), s)
        for e in cutlass.range_constexpr(1, 4):
            lo_ = ptx.bf16x2_lo(xs[e])
            hi_ = ptx.bf16x2_hi(xs[e])
            s = _fma(lo_, lo_, s)
            s = _fma(hi_, hi_, s)
        for d in cutlass.range_constexpr(5):
            s = s + ptx.shfl_xor_f32(s, Int32(16 >> d))
        if lane == 0:
            ptx.sts_f32(red + warp * 4, s)
        cute.arch.barrier()
        tt = Float32(0.0)
        if lane < ENT // 32:
            tt = ptx.lds_f32(red + lane * 4)
        for d in cutlass.range_constexpr(5):
            tt = tt + ptx.shfl_xor_f32(tt, Int32(16 >> d))
        r = _rsqrt_approx(tt / Float32(float(HID)) + Float32(self.eps))
        o = []
        for e in cutlass.range_constexpr(4):
            o.append(ptx.pack_bf16x2((ptx.bf16x2_lo(xs[e]) * r) * ptx.bf16x2_lo(gs[e]),
                                     (ptx.bf16x2_hi(xs[e]) * r) * ptx.bf16x2_hi(gs[e])))
        ptx.st_v4(out + Int64(t * (2 * HID) + half * HID + tidx * 8) * 2, o[0], o[1], o[2], o[3])
        if push == Int32(0):
            cute.arch.griddepcontrol_wait()


class EhReturn:
    def __init__(self, eps: float, push: bool = True):
        self.eps = float(eps)
        self.push = bool(push)

    @cute.jit
    def __call__(self, dummy: cute.Tensor, ey: Int64, gr_mc: Int64, gr_loc: Int64, w: Int64, residual: Int64,
                 pre: Int64, rank: Int32, M: Int32, stream):
        self.kernel(ey, gr_mc, gr_loc, w, residual, pre, rank, M).launch(
            grid=[(4 if self.push else 1) * M, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, ey: Int64, gr_mc: Int64, gr_loc: Int64, w: Int64, residual: Int64, pre: Int64, rank: Int32,
               M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        t, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        ssq, red, rs = _NormSmem2.alloc(smem)
        wv = [ld_v4(w + ((tidx + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        if cutlass.const_expr(self.push):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            if tidx < TPC // 8:
                _slice_push16(ey + (Int64(t) * Int64(TPC) + Int64(tidx * 8)) * 2,
                              gr_mc + (Int64(t) * Int64(HID) + Int64(rank * TPC + tidx * 8)) * 2)
        else:
            t = t + rank * M                                      # the grid is this rank's rows
            cute.arch.griddepcontrol_launch_dependents()
        m = t - rank * M
        if (m >= Int32(0)) & (m < M):
            rowb = Int64(t) * Int64(HID * 2)
            qs = poll_load([gr_loc + rowb + ((tidx + Int32(THREADS * i)) * Int32(16)).to(Int64) for i in range(VPT)])
            xs = []
            for i in cutlass.range_constexpr(VPT):
                c = ((tidx + Int32(THREADS * i)) * Int32(16)).to(Int64)
                q0, q1, q2, q3 = qs[i]
                st_v4(residual + Int64(m) * Int64(HID * 2) + c, q0, q1, q2, q3)
                xs.append((q0, q1, q2, q3))
            h = []
            for i in cutlass.range_constexpr(VPT):
                for e in cutlass.range_constexpr(4):
                    a0, a1 = unpack_bf16x2(xs[i][e])
                    h.append(a0)
                    h.append(a1)
            rstd = _fi_rstd2(ssq, red, rs, h, tidx, Float32(self.eps))            # rmsnorm(residual, norm_in)
            for i in cutlass.range_constexpr(VPT):
                y = []
                for e in cutlass.range_constexpr(4):
                    w0, w1 = unpack_bf16x2(wv[i][e])
                    y.append(pack_bf16x2((h[8 * i + 2 * e] * rstd) * w0, (h[8 * i + 2 * e + 1] * rstd) * w1))
                st_v4(pre + Int64(m) * Int64(HID * 2) + ((tidx + Int32(THREADS * i)) * Int32(16)).to(Int64), y[0],
                      y[1], y[2], y[3])
        if cutlass.const_expr(not self.push):
            cute.arch.griddepcontrol_wait()


class OinBcast:
    def __init__(self, push: bool = True):
        self.push = bool(push)

    @cute.jit
    def __call__(self, dummy: cute.Tensor, o_in: Int64, go_mc: Int64, go_loc: Int64, rank: Int32, M: Int32, stream):
        self.kernel(o_in, go_mc, go_loc, rank, M).launch(grid=[4 * M, 1, 1], block=[THREADS, 1, 1], stream=stream,
                                                         use_pdl=True)

    @cute.kernel
    def kernel(self, o_in: Int64, go_mc: Int64, go_loc: Int64, rank: Int32, M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        q = b // M
        m = b - q * M
        if cutlass.const_expr(self.push):
            cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.push):
            src = o_in + (Int64(m) * Int64(OIN) + Int64(q * (OIN // 4))) * 2
            dst = go_mc + (Int64(rank * M + m) * Int64(OIN) + Int64(q * (OIN // 4))) * 2
            vals = []
            for i in cutlass.range_constexpr(OQ):
                c = ((tidx + Int32(THREADS * i)) * Int32(16)).to(Int64)
                vals.append(ptx.ld_v4_cg(src + c))
            for i in cutlass.range_constexpr(OQ):
                c = ((tidx + Int32(THREADS * i)) * Int32(16)).to(Int64)
                v = vals[i]
                mc_st_v4(dst + c, unzero2(v[0]), unzero2(v[1]), unzero2(v[2]), unzero2(v[3]))
        # rank q's row m landed in the local GO (the TP GEMM after this grid reads every row)
        base = go_loc + Int64(q * M + m) * Int64(OIN * 2)
        addrs = [base + ((tidx + Int32(THREADS * i)) * Int32(16)).to(Int64) for i in range(OV)]
        pend = Int32(1)
        while pend != Int32(0):
            qs = [ld_v4_sys(a) for a in addrs]
            pend = Int32(0)
            for qq in qs:
                pend = pend | has_sentinel4(qq[0], qq[1], qq[2], qq[3])
        if cutlass.const_expr(not self.push):
            cute.arch.griddepcontrol_wait()                         # the chain's transitive completion


class TPSeam:
    def __init__(self, eps: float, push: bool = True):
        self.eps = float(eps)
        self.push = bool(push)

    @cute.jit
    def __call__(self, dummy: cute.Tensor, oy: Int64, att_mc: Int64, att_loc: Int64, go_loc: Int64, gr_loc: Int64,
                 w: Int64, res_mid: Int64, xt: Int64, rank: Int32, M: Int32, stream):
        self.kernel(oy, att_mc, att_loc, go_loc, gr_loc, w, res_mid, xt, rank, M).launch(
            grid=[4 * M, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, oy: Int64, att_mc: Int64, att_loc: Int64, go_loc: Int64, gr_loc: Int64, w: Int64,
               res_mid: Int64, xt: Int64, rank: Int32, M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        t, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        ssq, red, rs = _NormSmem2.alloc(smem)
        wv = [ld_v4(w + ((tidx + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        rowb = Int64(t) * Int64(HID * 2)
        gaddrs = [gr_loc + rowb + ((tidx + Int32(THREADS * i)) * Int32(16)).to(Int64) for i in range(VPT)]
        qg = poll_load(gaddrs)
        sw = Int32(SENT2)
        gob = go_loc + Int64(t) * Int64(OIN * 2)
        aaddrs = [att_loc + rowb + ((tidx + Int32(THREADS * i)) * Int32(16)).to(Int64) for i in range(VPT)]
        if cutlass.const_expr(self.push):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            if tidx < TPC // 8:
                _slice_push16(oy + (Int64(t) * Int64(TPC) + Int64(tidx * 8)) * 2,
                              att_mc + rowb + Int64((rank * TPC + tidx * 8) * 2))
            for i in cutlass.range_constexpr(OV):                 # GO row t: the TP GEMM that read it completed
                st_v4(gob + ((tidx + Int32(THREADS * i)) * Int32(16)).to(Int64), sw, sw, sw, sw)
        else:
            cute.arch.griddepcontrol_launch_dependents()
        qa = poll_load(aaddrs)
        addrs = aaddrs + gaddrs
        qs = [qa[i] for i in range(VPT)] + [qg[i] for i in range(VPT)]
        h = []
        for i in cutlass.range_constexpr(VPT):
            for e in cutlass.range_constexpr(4):
                a0, a1 = unpack_bf16x2(qs[i][e])
                r0, r1 = unpack_bf16x2(qs[VPT + i][e])
                h.append(a0 + r0)
                h.append(a1 + r1)
        for a in addrs:
            st_v4(a, sw, sw, sw, sw)
        m = t - rank * M
        if (m >= Int32(0)) & (m < M):
            mb = res_mid + Int64(m) * Int64(HID * 2)
            for i in cutlass.range_constexpr(VPT):
                st_v4(mb + ((tidx + Int32(THREADS * i)) * Int32(16)).to(Int64),
                      pack_bf16x2(h[8 * i], h[8 * i + 1]), pack_bf16x2(h[8 * i + 2], h[8 * i + 3]),
                      pack_bf16x2(h[8 * i + 4], h[8 * i + 5]), pack_bf16x2(h[8 * i + 6], h[8 * i + 7]))
        rstd = _fi_rstd2(ssq, red, rs, h, tidx, Float32(self.eps))                # fused_add_rmsnorm(attn, residual)
        xb = xt + rowb
        for i in cutlass.range_constexpr(VPT):
            y = []
            for e in cutlass.range_constexpr(4):
                w0, w1 = unpack_bf16x2(wv[i][e])
                y.append(pack_bf16x2((h[8 * i + 2 * e] * rstd) * w0, (h[8 * i + 2 * e + 1] * rstd) * w1))
            st_v4(xb + ((tidx + Int32(THREADS * i)) * Int32(16)).to(Int64), y[0], y[1], y[2], y[3])
        if cutlass.const_expr(not self.push):
            cute.arch.griddepcontrol_wait()
            for i in cutlass.range_constexpr(OV):                 # GO row t: the TP GEMM that read it completed
                st_v4(gob + ((tidx + Int32(THREADS * i)) * Int32(16)).to(Int64), sw, sw, sw, sw)
