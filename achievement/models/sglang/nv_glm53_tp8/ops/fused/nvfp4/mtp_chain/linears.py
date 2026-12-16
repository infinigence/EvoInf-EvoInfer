"""The draft step's dense BF16 GEMVs, each a StreamGemv specialization (see gemv.py).

  EhGemv      combined[:, r*1536:(r+1)*1536] @ eh_proj^T; stages RMSNorm(embed[ids] or prev_hidden) itself;
              epilogue: multicast push into seam 0
  NormGemv    act = a seam's normalized output pre [M, 6144] (the seam applies the RMSNorm); the qkv | indexer-wk
              GEMV (bf16 out) and the router GEMV (fp32 out)
  Q2Gemv      act = the normalized q latent (KSide applies q_norm); q_b | indexer wq_b (bf16 out)
  HeadGemv    a per-head batched GEMV (w_kc absorption -> FP8 MLA query, w_vc -> bf16)
  PlainGemv   act = a bf16 row-major tensor; o_proj (epilogue: multicast push into seam 1)
"""
from __future__ import annotations

import types

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import ptx
from .attn import KV_ROW, U_W, rope_pair
from .gemv import StreamGemv

H = 6144
EPS = 1e-5


def _launch(k, args, stream):
    k.kernel(*args).launch(grid=[k.G, 1, 1], block=[k.NT, 1, 1], stream=stream, use_pdl=True)


@cute.jit
def rows_sumsq(act: Int32, KP: cutlass.Constexpr[int], M: Int32, c0: Int32, ncols: cutlass.Constexpr[int],
               red: Int32, nthr: cutlass.Constexpr[int]):
    """Per-row FP32 sum of squares of shared BF16 rows act[m, c0 : c0 + ncols] for m < M (consumer threads;
    ncols % (8 * nthr) == 0). Returns a list of 8 Float32 (rows >= M are 0); every thread gets the same values.
    `red` is shared scratch of nthr / 32 * 8 floats, used by no other reduction in flight."""
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = tidx // 32
    per = ncols // nthr                      # elements per thread, multiple of 8
    sums = []
    for m in cutlass.range_constexpr(8):
        s = Float32(0.0)
        if m < M:
            for q in cutlass.range_constexpr(per // 8):
                w0, w1, w2, w3 = ptx.lds_v4(act + (m * KP + c0 + tidx * per + q * 8) * 2)
                for w in (w0, w1, w2, w3):
                    lo = ptx.bf16x2_lo(w)
                    hi = ptx.bf16x2_hi(w)
                    s = s + lo * lo
                    s = s + hi * hi
        s = ptx.warp_sum(s)
        sums.append(s)
    if lane == 0:
        for m in cutlass.range_constexpr(8):
            ptx.sts_f32(red + (warp * 8 + m) * 4, sums[m])
    cute.arch.barrier(barrier_id=1, number_of_threads=nthr)
    out = []
    for m in cutlass.range_constexpr(8):
        t = Float32(0.0)
        for w in cutlass.range_constexpr(nthr // 32):
            t = t + ptx.lds_f32(red + (w * 8 + m) * 4)
        out.append(t)
    return out


@cute.jit
def load_gamma(gamma: Int64, ncols: cutlass.Constexpr[int], nthr: cutlass.Constexpr[int]):
    """This thread's groups of 8 gamma values (group tidx + q * nthr), as lists of 4 packed BF16x2 words: load them
    before griddepcontrol.wait (a constant weight) and pass them to norm_rows_inplace."""
    tidx, _, _ = cute.arch.thread_idx()
    n8 = ncols // 8
    per = (n8 + nthr - 1) // nthr
    gws = []
    for q in cutlass.range_constexpr(per):
        i = tidx + q * nthr
        ic = i if i < n8 else Int32(0)          # (threads beyond nthr may call this too: stay in bounds)
        g0, g1, g2, g3 = ptx.ld_v4(gamma + Int64(ic * 16))
        gws.append([g0, g1, g2, g3])
    return gws


@cute.jit
def load_rstd(rstd: Int64, M: Int32):
    """The M seam rstd values (FP32 [M]) as a list of 8 Float32 (rows >= M are 0)."""
    rs = []
    for m in cutlass.range_constexpr(8):
        r = Float32(0.0)
        if m < M:
            r = ptx.ld_f32_cg(rstd + Int64(m * 4))
        rs.append(r)
    return rs


@cute.jit
def block_sum_n(v: Float32, red: Int32, nwarps: cutlass.Constexpr[int]) -> Float32:
    """Reduce a value over a block with ``nwarps`` contributing warp lanes.

    The caller may have more resident warps than contributors; the remaining
    warp leaders are explicitly zero, so the reduction stays well-defined.
    """
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = tidx // 32
    v = ptx.warp_sum(v)
    if lane == 0:
        ptx.sts_f32(red + warp * 4, v)
    cute.arch.barrier(barrier_id=1, number_of_threads=nwarps * 32)
    t = Float32(0.0)
    if lane < nwarps:
        t = ptx.lds_f32(red + lane * 4)
    return ptx.warp_sum(t)


@cute.jit
def norm_rows_inplace(act: Int32, KP: cutlass.Constexpr[int], M: Int32, c0: Int32, ncols: cutlass.Constexpr[int],
                      rstd, gws, nthr: cutlass.Constexpr[int]):
    """act[m, c0 + k] = bf16((act * rstd[m]) * gamma[k]) for m < M, k < ncols (consumer threads); gws = this
    thread's gamma groups (load_gamma)."""
    tidx, _, _ = cute.arch.thread_idx()
    n8 = ncols // 8
    per = (n8 + nthr - 1) // nthr
    for m in cutlass.range_constexpr(8):
        if m < M:
            r = rstd[m]
            for q in cutlass.range_constexpr(per):
                i = tidx + q * nthr
                if i < n8:
                    a = act + (m * KP + c0 + i * 8) * 2
                    w0, w1, w2, w3 = ptx.lds_v4(a)
                    xs = [w0, w1, w2, w3]
                    o = []
                    for e in cutlass.range_constexpr(4):
                        lo = (ptx.bf16x2_lo(xs[e]) * r) * ptx.bf16x2_lo(gws[q][e])
                        hi = (ptx.bf16x2_hi(xs[e]) * r) * ptx.bf16x2_hi(gws[q][e])
                        o.append(ptx.pack_bf16x2(lo, hi))
                    ptx.sts_v4(a, o[0], o[1], o[2], o[3])


class EhGemv(StreamGemv):
    """partial[m, n] = sum_k combined[m, col0 + k] * eh[n, k] (K = 1536 of this rank's slice), where combined is
    [RMSNorm(embed[ids[m]]) * enorm | RMSNorm(prev_hidden[m]) * hnorm]; rank < 4 slices the embedding half
    (sel = 0), rank >= 4 the hidden half (sel = 1). Each CTA stages the WHOLE source row (the RMS needs it) and
    normalizes only the slice. Epilogue: BF16 -> multicast push into seam 0."""

    def __init__(self, MR: int, G: int = 148, CH: int = 32, ST: int = 6, PREFETCH: int = 6):
        super().__init__(1536, CH, ST, MR, G, KP=H + 8)
        self.NRT = H // 16
        self.NCH = self.NRT * self.CPR
        self.set_nch_max(self.NCH)
        self.PREFETCH = PREFETCH

    @cute.jit
    def __call__(self, dummy: cute.Tensor, w: Int64, ids: Int64, hid: Int64, embed: Int64, gamma: Int64,
                 mc_slot: Int64, part: Int64, cnt: Int64, M: Int32, sel: Int32, col0: Int32, stream):
        _launch(self, (w, ids, hid, embed, gamma, mc_slot, part, cnt, M, sel, col0), stream)

    @cute.kernel
    def kernel(self, w: Int64, ids: Int64, hid: Int64, embed: Int64, gamma: Int64, mc_slot: Int64, part: Int64,
               cnt: Int64, M: Int32, sel: Int32, col0: Int32):
        prm = types.SimpleNamespace(w=w, ids=ids, hid=hid, embed=embed, gamma=gamma, mc=mc_slot, sel=sel, col0=col0)
        self.stream(Int32(self.NCH), M, part, cnt, prm, self.PREFETCH, Int32(self.CPR))

    @cute.jit
    def chunk_addr(self, j: Int32, prm):
        return prm.w + Int64(j) * self.CHB

    @cute.jit
    def act_issue(self, act: Int32, bar: Int32, M: Int32, prm):
        ptx.mbar_arrive_expect_tx(bar, M * (H * 2))
        for m in cutlass.range(M, unroll=1):
            src = prm.hid + Int64(m) * (H * 2)
            if prm.sel == 0:
                src = prm.embed + ptx.ld_b64(prm.ids + Int64(m) * 8) * (H * 2)
            ptx.bulk_g2s(act + m * (self.KP * 2), src, Int32(H * 2), bar)

    @cute.jit
    def act_col0(self, prm) -> Int32:
        return prm.col0

    @cute.jit
    def stage_fix(self, act: Int32, M: Int32, prm, red: Int32):
        nthr = self.W * 32
        ss = rows_sumsq(act, self.KP, M, Int32(0), H, red, nthr)
        rstd = []
        for m in cutlass.range_constexpr(8):
            rstd.append(cute.math.rsqrt(ss[m] / Float32(float(H)) + Float32(EPS)))
        norm_rows_inplace(act, self.KP, M, prm.col0, 1536, rstd, load_gamma(prm.gamma + Int64(prm.col0) * 2, 1536,
                                                                               nthr), nthr)

    @cute.jit
    def epilogue(self, rt: Int32, M: Int32, tile: Int32, prm):
        self.push_bf16_tile(rt, M, tile, prm.mc, H)


class NormGemv(StreamGemv):
    """out[m, n] = sum_k pre[m, k] * W[n, k], K = 6144, pre = bf16((x * rstd) * gamma) a seam's normalized output.
    out_f32 selects an FP32 epilogue (router logits) instead of BF16."""

    def __init__(self, N: int, MR: int, G: int = 148, CH: int = 32, ST: int = 6, PREFETCH: int = 6,
                 out_f32: bool = False):
        super().__init__(H, CH, ST, MR, G)
        self.N, self.NRT = N, N // 16
        self.NCH = self.NRT * self.CPR
        self.set_nch_max(self.NCH)
        self.PREFETCH, self.out_f32 = PREFETCH, out_f32

    @cute.jit
    def __call__(self, dummy: cute.Tensor, w: Int64, x: Int64, out: Int64, part: Int64, cnt: Int64, M: Int32, stream):
        _launch(self, (w, x, out, part, cnt, M), stream)

    @cute.kernel
    def kernel(self, w: Int64, x: Int64, out: Int64, part: Int64, cnt: Int64, M: Int32):
        prm = types.SimpleNamespace(w=w, x=x, out=out)
        self.stream(Int32(self.NCH), M, part, cnt, prm, self.PREFETCH, Int32(self.CPR))

    @cute.jit
    def chunk_addr(self, j: Int32, prm):
        return prm.w + Int64(j) * self.CHB

    @cute.jit
    def act_issue(self, act: Int32, bar: Int32, M: Int32, prm):
        self.issue_rows(act, bar, M, prm.x, Int32(H * 2), H * 2, Int32(0))

    @cute.jit
    def epilogue(self, rt: Int32, M: Int32, tile: Int32, prm):
        if cutlass.const_expr(self.out_f32):
            tidx, _, _ = cute.arch.thread_idx()
            if tidx < 4 * M:
                tok = tidx // 4
                q = tidx % 4
                base = tile + (tok * 17 + q * 4) * 4
                v = []
                for e in cutlass.range_constexpr(4):
                    v.append(ptx.lds_f32(base + 4 * e))
                ptx.st_v4_f32(prm.out + Int64(tok * self.N + rt * 16 + q * 4) * 4, v[0], v[1], v[2], v[3])
        else:
            self.store_bf16_tile(rt, M, tile, prm.out, Int32(self.N), Int32(0))


class Q2Gemv(StreamGemv):
    """q2 GEMV, optionally owning the chain step's q-latent norm and KV write.

    In selection-reuse mode the staged activation starts as qkv's raw latent;
    the fused fixup keeps the q2 GEMV's normal BF16 path while eliminating the
    standalone KSide launch.
    """

    def __init__(self, N: int, MR: int, G: int = 148, CH: int = 32, ST: int = 8, PREFETCH: int = 8,
                 fuse_kside: bool = False, eps: float = EPS):
        super().__init__(2048, CH, ST, MR, G)
        self.N, self.NRT = N, N // 16
        self.NCH = self.NRT * self.CPR
        self.set_nch_max(self.NCH)
        self.PREFETCH = PREFETCH
        self.fuse_kside, self.eps = fuse_kside, eps

    @cute.jit
    def __call__(self, dummy: cute.Tensor, w: Int64, qn_or_u: Int64, out: Int64, part: Int64, cnt: Int64, M: Int32,
                 pos: Int64, cs: Int64, qnorm: Int64, knorm: Int64, kv: Int64, stream):
        _launch(self, (w, qn_or_u, out, part, cnt, M, pos, cs, qnorm, knorm, kv), stream)

    @cute.kernel
    def kernel(self, w: Int64, qn_or_u: Int64, out: Int64, part: Int64, cnt: Int64, M: Int32,
               pos: Int64, cs: Int64, qnorm: Int64, knorm: Int64, kv: Int64):
        prm = types.SimpleNamespace(w=w, qn=qn_or_u, out=out, u=qn_or_u, pos=pos, cs=cs,
                                    qnorm=qnorm, knorm=knorm, kv=kv)
        self.stream(Int32(self.NCH), M, part, cnt, prm, self.PREFETCH, Int32(self.CPR))

    @cute.jit
    def chunk_addr(self, j: Int32, prm):
        return prm.w + Int64(j) * self.CHB

    @cute.jit
    def act_issue(self, act: Int32, bar: Int32, M: Int32, prm):
        if cutlass.const_expr(self.fuse_kside):
            # Stage the raw q-latent directly from qkv.  stage_fix applies
            # q_norm in-place before the GEMV, avoiding KSide's second block.
            self.issue_rows(act, bar, M, prm.u, Int32(U_W * 2), 2048 * 2, Int32(0))
        else:
            self.issue_rows(act, bar, M, prm.qn, Int32(2048 * 2), 2048 * 2, Int32(0))

    @cute.jit
    def stage_fix(self, act: Int32, M: Int32, prm, red: Int32):
        if cutlass.const_expr(not self.fuse_kside):
            return
        nthr = self.W * 32
        ss = rows_sumsq(act, self.KP, M, Int32(0), 2048, red, nthr)
        rstd = []
        for m in cutlass.range_constexpr(8):
            rstd.append(cute.math.rsqrt(ss[m] / Float32(2048.0) + Float32(self.eps)))
        norm_rows_inplace(act, self.KP, M, Int32(0), 2048,
                          rstd, load_gamma(prm.qnorm, 2048, nthr), nthr)

        # One CTA owns the cache write for every token row.  It uses the same
        # 128-thread reduction/order as KSideChain; the extra four warps in
        # this 256-thread q2 block contribute zeros to the reduction.
        bidx, _, _ = cute.arch.block_idx()
        if bidx == 0:
            tidx, _, _ = cute.arch.thread_idx()
            # ``red`` is free after the q-latent normalization and is large
            # enough for the eight warp leaders used by this reduction.
            kvred = red
            for m in cutlass.range(M, unroll=1):
                p = ptx.ld_b32_nc(prm.pos + Int64(m) * 8)
                row = prm.u + Int64(m * U_W) * 2
                sq = Float32(0.0)
                xs = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                if tidx < 128:
                    w0, w1 = ptx.ld_v2_cg(row + Int64(2048 + tidx * 4) * 2)
                    xs[0] = ptx.bf16x2_lo(w0)
                    xs[1] = ptx.bf16x2_hi(w0)
                    xs[2] = ptx.bf16x2_lo(w1)
                    xs[3] = ptx.bf16x2_hi(w1)
                    sq = xs[0] * xs[0] + xs[1] * xs[1] + xs[2] * xs[2] + xs[3] * xs[3]
                tot = block_sum_n(sq, kvred, 8)
                r = cute.math.rsqrt(tot / Float32(512.0) + Float32(self.eps))
                if tidx < 128:
                    g0, g1 = ptx.ld_v2(prm.knorm + Int64(tidx * 8))
                    gs = [ptx.bf16x2_lo(g0), ptx.bf16x2_hi(g0),
                          ptx.bf16x2_lo(g1), ptx.bf16x2_hi(g1)]
                    ys = []
                    for e in cutlass.range_constexpr(4):
                        ys.append(ptx.round_bf16((xs[e] * r) * gs[e]))
                    ptx.st_b32(prm.kv + Int64(p) * KV_ROW + Int64(tidx * 4),
                               ptx.pack_e4m3x4(ys[0], ys[1], ys[2], ys[3]))
                    if tidx < 32:
                        wr = ptx.ld_b32_cg(row + Int64(2560 + tidx * 2) * 2)
                        o0, o1 = rope_pair(ptx.bf16x2_lo(wr), ptx.bf16x2_hi(wr), prm.cs, p, tidx)
                        ptx.st_b16(prm.kv + Int64(p) * KV_ROW + Int64(512 + tidx * 2),
                                   ptx.pack_e4m3x2(o0, o1))

    @cute.jit
    def epilogue(self, rt: Int32, M: Int32, tile: Int32, prm):
        self.store_bf16_tile(rt, M, tile, prm.out, Int32(self.N), Int32(0))


class HeadGemv(StreamGemv):
    """Batched per-head GEMV: for head h = rt // RT_PER_HEAD, out[m, h, n] = sum_k act[m, h * HS + k] * W_h[n, k].
    The staged activation row holds all heads (row stride `ld` elements, AW columns); the B k-tile of a row tile
    is offset by h * HS / 16. fp8_out: the epilogue writes BF16-rounded FP8 into the MLA query [m, h, 576]."""

    def __init__(self, K: int, n_per_head: int, heads: int, HS: int, AW: int, ld: int, MR: int, fp8_out: bool,
                 out_ld: int, G: int = 128, W: int = 4, ST: int = 2):
        CH = K // 16
        super().__init__(K, CH, ST, MR, G, KP=AW + 8, W=W)
        self.RPH = n_per_head // 16
        self.NRT = heads * self.RPH
        self.NCH = self.NRT * self.CPR
        self.set_nch_max(self.NCH)
        self.HS, self.AW, self.ld, self.fp8_out, self.out_ld = HS, AW, ld, fp8_out, out_ld
        self.PREFETCH = ST

    @cute.jit
    def __call__(self, dummy: cute.Tensor, w: Int64, x: Int64, out: Int64, part: Int64, cnt: Int64, M: Int32, stream):
        _launch(self, (w, x, out, part, cnt, M), stream)

    @cute.kernel
    def kernel(self, w: Int64, x: Int64, out: Int64, part: Int64, cnt: Int64, M: Int32):
        prm = types.SimpleNamespace(w=w, x=x, out=out)
        self.stream(Int32(self.NCH), M, part, cnt, prm, self.PREFETCH, Int32(self.CPR))

    @cute.jit
    def chunk_addr(self, j: Int32, prm):
        return prm.w + Int64(j) * self.CHB

    @cute.jit
    def act_issue(self, act: Int32, bar: Int32, M: Int32, prm):
        self.issue_rows(act, bar, M, prm.x, Int32(self.ld * 2), self.AW * 2, Int32(0))

    @cute.jit
    def b_kt(self, rt: Int32, kc: Int32, prm) -> Int32:
        return (rt // self.RPH) * (self.HS // 16) + kc * self.CH

    @cute.jit
    def epilogue(self, rt: Int32, M: Int32, tile: Int32, prm):
        tidx, _, _ = cute.arch.thread_idx()
        h = rt // self.RPH
        n0 = (rt - h * self.RPH) * 16
        if cutlass.const_expr(self.fp8_out):
            if tidx < 2 * M:
                tok = tidx // 2
                half = tidx % 2
                vs = self.tile_vals8(tile, tok, half)
                w = []
                for e in cutlass.range_constexpr(2):
                    w.append(ptx.pack_e4m3x4(ptx.round_bf16(vs[4 * e]), ptx.round_bf16(vs[4 * e + 1]),
                                             ptx.round_bf16(vs[4 * e + 2]), ptx.round_bf16(vs[4 * e + 3])))
                ptx.st_v2(prm.out + Int64((tok * 8 + h) * 576 + n0 + half * 8), w[0], w[1])
        else:
            self.store_bf16_tile(rt, M, tile, prm.out, Int32(self.out_ld), Int32(0))


class HeadGemvRope(HeadGemv):
    """Head absorption GEMV with the MLA query RoPE write folded into its epilogue.

    The q_b output has eight heads of ``192 nope | 64 rope``.  The ordinary
    refresh path launches a small QPrep grid after q_b to rotate/quantize the
    final 64 columns.  A chain step has no index-query work, so the first
    output tile of each head uses its otherwise idle warp to perform that
    write while the GEMV's row tile is finalized.
    """

    @cute.jit
    def __call__(self, dummy: cute.Tensor, w: Int64, x: Int64, out: Int64, part: Int64, cnt: Int64,
                 pos: Int64, cs: Int64, M: Int32, stream):
        _launch(self, (w, x, out, part, cnt, pos, cs, M), stream)

    @cute.kernel
    def kernel(self, w: Int64, x: Int64, out: Int64, part: Int64, cnt: Int64,
               pos: Int64, cs: Int64, M: Int32):
        prm = types.SimpleNamespace(w=w, x=x, out=out, pos=pos, cs=cs)
        self.stream(Int32(self.NCH), M, part, cnt, prm, self.PREFETCH, Int32(self.CPR))

    @cute.jit
    def epilogue(self, rt: Int32, M: Int32, tile: Int32, prm):
        tidx, _, _ = cute.arch.thread_idx()
        h = rt // self.RPH
        n0 = (rt - h * self.RPH) * 16
        if cutlass.const_expr(self.fp8_out):
            if tidx < 2 * M:
                tok = tidx // 2
                half = tidx % 2
                vs = self.tile_vals8(tile, tok, half)
                w = []
                for e in cutlass.range_constexpr(2):
                    w.append(ptx.pack_e4m3x4(ptx.round_bf16(vs[4 * e]), ptx.round_bf16(vs[4 * e + 1]),
                                             ptx.round_bf16(vs[4 * e + 2]), ptx.round_bf16(vs[4 * e + 3])))
                ptx.st_v2(prm.out + Int64((tok * 8 + h) * 576 + n0 + half * 8), w[0], w[1])
            # Exactly one output tile per head performs the independent rope
            # write.  This is the same arithmetic and E4M3 conversion as
            # QPrepChain, but it shares the GEMV launch and its dependency.
            if (rt - h * self.RPH == 0) & (tidx < 32):
                for tok in cutlass.range(M, unroll=1):
                    p = ptx.ld_b32_nc(prm.pos + Int64(tok) * 8)
                    wr = ptx.ld_b32_cg(prm.x + Int64(tok * self.ld + h * 256 + 192 + tidx * 2) * 2)
                    c = ptx.ld_f32_nc(prm.cs + Int64(p * 64 + tidx) * 4)
                    s = ptx.ld_f32_nc(prm.cs + Int64(p * 64 + 32 + tidx) * 4)
                    x0 = ptx.bf16x2_lo(wr)
                    x1 = ptx.bf16x2_hi(wr)
                    y0 = x0 * c - x1 * s
                    y1 = x1 * c + x0 * s
                    ptx.st_b16(prm.out + Int64((tok * 8 + h) * 576 + 512 + tidx * 2),
                               ptx.pack_e4m3x2(y0, y1))
        else:
            self.store_bf16_tile(rt, M, tile, prm.out, Int32(self.out_ld), Int32(0))


class PlainGemv(StreamGemv):
    """out = act @ W^T with act a BF16 [M, K] row-major tensor (row stride ldx). push: multicast push into a
    seam slot (row stride H) instead of a BF16 store."""

    def __init__(self, N: int, K: int, ldx: int, MR: int, push: bool, G: int = 148, CH: int = 32, ST: int = 8,
                 PREFETCH: int = 8):
        super().__init__(K, CH, ST, MR, G)
        self.N, self.NRT, self.ldx, self.push = N, N // 16, ldx, push
        self.NCH = self.NRT * self.CPR
        self.set_nch_max(self.NCH)
        self.PREFETCH = PREFETCH

    @cute.jit
    def __call__(self, dummy: cute.Tensor, w: Int64, x: Int64, out: Int64, part: Int64, cnt: Int64, M: Int32, stream):
        _launch(self, (w, x, out, part, cnt, M), stream)

    @cute.kernel
    def kernel(self, w: Int64, x: Int64, out: Int64, part: Int64, cnt: Int64, M: Int32):
        prm = types.SimpleNamespace(w=w, x=x, out=out)
        self.stream(Int32(self.NCH), M, part, cnt, prm, self.PREFETCH, Int32(self.CPR))

    @cute.jit
    def chunk_addr(self, j: Int32, prm):
        return prm.w + Int64(j) * self.CHB

    @cute.jit
    def act_issue(self, act: Int32, bar: Int32, M: Int32, prm):
        self.issue_rows(act, bar, M, prm.x, Int32(self.ldx * 2), self.K * 2, Int32(0))

    @cute.jit
    def epilogue(self, rt: Int32, M: Int32, tile: Int32, prm):
        if cutlass.const_expr(self.push):
            self.push_bf16_tile(rt, M, tile, prm.out, H)
        else:
            self.store_bf16_tile(rt, M, tile, prm.out, Int32(self.N), Int32(0))
