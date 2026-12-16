"""The attention core of the draft step (this rank's 8 heads): cache writes, indexer, top-k, sparse MLA.

  KSide       kv latent RMSNorm + k rope -> packed FP8 MLA row; q latent RMSNorm (q_norm) -> qn
  QPrep       MLA query rope part -> FP8 query columns 512..575
  IndexScore  score[m, t] = sum_h gate[m, h] * relu(<iq8[m, h], ik8[t]>) * s_k[t] over the live prefix (FP8 MMA)
  TopK        per row, the min(len, 2048) best-scoring tokens (radix select on the score bits)
  Mla         split-KV sparse MLA over the selected tokens (FP8 MMA logits, FP16 MMA values), partial outputs
  MlaCombine  merges the splits -> compressed [M, 8, 512] BF16

The u row (qkv | index-k | gates GEMV output) layout: [0, 2048) q latent, [2048, 2560) kv latent, [2560, 2624) k
rope, [2624, 2752) index key, [2752, 2784) index head gates. The v row (q_b | wq_b output): [0, 2048) the 8 heads'
queries (192 nope | 64 rope each), [2048, 6144) the 32 index-query heads (128 each).
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import ptx

U_W = 2624
V_W = 2048
KV_ROW = 576
PAGE = 64
PAGE_BYTES = PAGE * 132
TOPK = 2048
NEG_INF = float('-inf')


@cute.jit
def block_reduce(v: Float32, red: Int32, nwarps: cutlass.Constexpr[int], is_max: cutlass.Constexpr[bool]) -> Float32:
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = tidx // 32
    if cutlass.const_expr(is_max):
        v = ptx.warp_max(v)
    else:
        v = ptx.warp_sum(v)
    if lane == 0:
        ptx.sts_f32(red + warp * 4, v)
    cute.arch.barrier()
    t = Float32(0.0)
    if lane < nwarps:
        t = ptx.lds_f32(red + lane * 4)
    if cutlass.const_expr(is_max):
        t = ptx.warp_max(t)
    else:
        t = ptx.warp_sum(t)
    return t


@cute.jit
def rope_pair(x0: Float32, x1: Float32, cs: Int64, p: Int32, j: Int32):
    """Interleaved rotary of the pair (x0, x1) = dims (2j, 2j + 1) at position p (cos | sin table, 64 wide)."""
    c = ptx.ld_f32_nc(cs + Int64(p * 64 + j) * 4)
    s = ptx.ld_f32_nc(cs + Int64(p * 64 + 32 + j) * 4)
    return x0 * c - x1 * s, x1 * c + x0 * s


class KSide:
    """Three 128-thread blocks per row m: block (m, 0) the MLA KV row, block (m, 1) the index key, block (m, 2) the
    normalized q latent qn[m] = bf16((q * rstd) * q_norm) (thread t: columns 16t .. 16t + 15)."""

    PROBE = None

    def __init__(self, eps: float, ln_eps: float):
        self.eps, self.ln_eps = eps, ln_eps

    @cute.jit
    def __call__(self, dummy: cute.Tensor, u: Int64, pos: Int64, cs: Int64, knorm: Int64, lnw: Int64, lnb: Int64,
                 kv: Int64, ixc: Int64, qnorm: Int64, qn: Int64, M: Int32, stream):
        self.kernel(u, pos, cs, knorm, lnw, lnb, kv, ixc, qnorm, qn).launch(grid=[M * 3, 1, 1], block=[128, 1, 1],
                                                                            stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, u: Int64, pos: Int64, cs: Int64, knorm: Int64, lnw: Int64, lnb: Int64, kv: Int64, ixc: Int64,
               qnorm: Int64, qn: Int64):
        ptx.probe(self.PROBE, 0)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_array(Float32, 16, byte_alignment=16).toint()
        red2 = smem.allocate_array(Float32, 16, byte_alignment=16).toint()
        cute.arch.griddepcontrol_launch_dependents()
        m = bidx // 3
        part = bidx - m * 3
        p = ptx.ld_b32_nc(pos + Int64(m) * 8)
        qg = []
        for e in cutlass.range_constexpr(2):                # q_norm (constant; every block loads it, part 2 uses it)
            g0, g1, g2, g3 = ptx.ld_v4(qnorm + Int64(tidx * 32 + e * 16))
            qg.append([g0, g1, g2, g3])
        cute.arch.griddepcontrol_wait()
        ptx.probe(self.PROBE, 1)
        ptx.probe(self.PROBE, 2)
        row = u + Int64(m * U_W) * 2
        if part == 0:
            w0, w1 = ptx.ld_v2_cg(row + Int64(2048 + tidx * 4) * 2)
            xs = [ptx.bf16x2_lo(w0), ptx.bf16x2_hi(w0), ptx.bf16x2_lo(w1), ptx.bf16x2_hi(w1)]
            sq = xs[0] * xs[0] + xs[1] * xs[1] + xs[2] * xs[2] + xs[3] * xs[3]
            tot = block_reduce(sq, red, 4, False)
            r = cute.math.rsqrt(tot / Float32(512.0) + Float32(self.eps))
            g0, g1 = ptx.ld_v2(knorm + Int64(tidx * 8))
            gs = [ptx.bf16x2_lo(g0), ptx.bf16x2_hi(g0), ptx.bf16x2_lo(g1), ptx.bf16x2_hi(g1)]
            ys = []
            for e in cutlass.range_constexpr(4):
                ys.append(ptx.round_bf16((xs[e] * r) * gs[e]))
            ptx.st_b32(kv + Int64(p) * KV_ROW + Int64(tidx * 4), ptx.pack_e4m3x4(ys[0], ys[1], ys[2], ys[3]))
            if tidx < 32:
                wr = ptx.ld_b32_cg(row + Int64(2560 + tidx * 2) * 2)
                o0, o1 = rope_pair(ptx.bf16x2_lo(wr), ptx.bf16x2_hi(wr), cs, p, tidx)
                ptx.st_b16(kv + Int64(p) * KV_ROW + Int64(512 + tidx * 2), ptx.pack_e4m3x2(o0, o1))
        elif part == 2:
            qw = []
            for e in cutlass.range_constexpr(2):
                w0, w1, w2, w3 = ptx.ld_v4_cg(row + Int64(tidx * 16 + e * 8) * 2)
                qw.append([w0, w1, w2, w3])
            sq = Float32(0.0)
            for e in cutlass.range_constexpr(2):
                for wd in cutlass.range_constexpr(4):
                    lo = ptx.bf16x2_lo(qw[e][wd])
                    hi = ptx.bf16x2_hi(qw[e][wd])
                    sq = sq + lo * lo
                    sq = sq + hi * hi
            tot = block_reduce(sq, red, 4, False)
            r = cute.math.rsqrt(tot / Float32(2048.0) + Float32(self.eps))
            for e in cutlass.range_constexpr(2):
                o = []
                for wd in cutlass.range_constexpr(4):
                    o.append(ptx.pack_bf16x2((ptx.bf16x2_lo(qw[e][wd]) * r) * ptx.bf16x2_lo(qg[e][wd]),
                                             (ptx.bf16x2_hi(qw[e][wd]) * r) * ptx.bf16x2_hi(qg[e][wd])))
                ptx.st_v4(qn + Int64(m * 2048 + tidx * 16 + e * 8) * 2, o[0], o[1], o[2], o[3])
        else:
            wv = ptx.ld_b32_cg(row + Int64(2624 + (tidx & -2)) * 2)
            x = ptx.bf16x2_lo(wv) if (tidx & 1) == 0 else ptx.bf16x2_hi(wv)
            mean = block_reduce(x, red, 4, False) / Float32(128.0)
            c = x - mean
            var = block_reduce(c * c, red2, 4, False) / Float32(128.0)
            y = (c * cute.math.rsqrt(var + Float32(self.ln_eps))) * ptx.ld_f32_nc(lnw + Int64(tidx) * 4) \
                + ptx.ld_f32_nc(lnb + Int64(tidx) * 4)
            other = ptx.shfl_xor_f32(y, Int32(1))
            if tidx < 64:
                j = tidx >> 1
                cv = ptx.ld_f32_nc(cs + Int64(p * 64 + j) * 4)
                sv = ptx.ld_f32_nc(cs + Int64(p * 64 + 32 + j) * 4)
                if (tidx & 1) == 0:
                    y = y * cv - other * sv
                else:
                    y = other * sv + y * cv
            y = ptx.round_bf16(y)
            amax = block_reduce(cute.math.absf(y), red2 + 32, 4, True)       # its own slots (red2[8..11])
            amax = amax if amax > Float32(1e-4) else Float32(1e-4)
            scale = amax / Float32(448.0)
            inv = Float32(1.0) / scale
            page = p // PAGE
            slot = p - page * PAGE
            base = ixc + Int64(page) * PAGE_BYTES
            q = ptx.f32_to_e4m3(y * inv)
            ptx.st_b8(base + Int64(slot * 128 + tidx), q)
            if tidx == 0:
                ptx.st_f32(base + Int64(PAGE * 128 + slot * 4), scale)
        ptx.probe(self.PROBE, 3)


class KSideChain:
    """The chain-step half of :class:`KSide`.

    A handed MTP seed disables the DSA indexer completely.  The two blocks
    below retain the exact latent normalization/cache write and q-latent
    normalization used by the refresh path, while omitting the index-key
    LayerNorm, RoPE and store.  Keeping this as a separate specialization
    also removes the index-cache pointer from the graph's dependency chain.
    """

    PROBE = None

    def __init__(self, eps: float):
        self.eps = eps

    @cute.jit
    def __call__(self, dummy: cute.Tensor, u: Int64, pos: Int64, cs: Int64, knorm: Int64,
                 kv: Int64, qnorm: Int64, qn: Int64, M: Int32, stream):
        self.kernel(u, pos, cs, knorm, kv, qnorm, qn).launch(
            grid=[M * 2, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, u: Int64, pos: Int64, cs: Int64, knorm: Int64, kv: Int64,
               qnorm: Int64, qn: Int64):
        ptx.probe(self.PROBE, 0)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_array(Float32, 16, byte_alignment=16).toint()
        cute.arch.griddepcontrol_launch_dependents()
        m = bidx // 2
        part = bidx - m * 2
        p = ptx.ld_b32_nc(pos + Int64(m) * 8)
        qg = []
        for e in cutlass.range_constexpr(2):
            g0, g1, g2, g3 = ptx.ld_v4(qnorm + Int64(tidx * 32 + e * 16))
            qg.append([g0, g1, g2, g3])
        cute.arch.griddepcontrol_wait()
        ptx.probe(self.PROBE, 1)
        ptx.probe(self.PROBE, 2)
        row = u + Int64(m * U_W) * 2
        if part == 0:
            # KV-A latent RMSNorm and the shared 64-dimension rotary key.
            w0, w1 = ptx.ld_v2_cg(row + Int64(2048 + tidx * 4) * 2)
            xs = [ptx.bf16x2_lo(w0), ptx.bf16x2_hi(w0), ptx.bf16x2_lo(w1), ptx.bf16x2_hi(w1)]
            sq = xs[0] * xs[0] + xs[1] * xs[1] + xs[2] * xs[2] + xs[3] * xs[3]
            tot = block_reduce(sq, red, 4, False)
            r = cute.math.rsqrt(tot / Float32(512.0) + Float32(self.eps))
            g0, g1 = ptx.ld_v2(knorm + Int64(tidx * 8))
            gs = [ptx.bf16x2_lo(g0), ptx.bf16x2_hi(g0), ptx.bf16x2_lo(g1), ptx.bf16x2_hi(g1)]
            ys = []
            for e in cutlass.range_constexpr(4):
                ys.append(ptx.round_bf16((xs[e] * r) * gs[e]))
            ptx.st_b32(kv + Int64(p) * KV_ROW + Int64(tidx * 4), ptx.pack_e4m3x4(ys[0], ys[1], ys[2], ys[3]))
            if tidx < 32:
                wr = ptx.ld_b32_cg(row + Int64(2560 + tidx * 2) * 2)
                o0, o1 = rope_pair(ptx.bf16x2_lo(wr), ptx.bf16x2_hi(wr), cs, p, tidx)
                ptx.st_b16(kv + Int64(p) * KV_ROW + Int64(512 + tidx * 2), ptx.pack_e4m3x2(o0, o1))
        else:
            # Q-A latent RMSNorm feeds the q_b GEMV.
            qw = []
            for e in cutlass.range_constexpr(2):
                w0, w1, w2, w3 = ptx.ld_v4_cg(row + Int64(tidx * 16 + e * 8) * 2)
                qw.append([w0, w1, w2, w3])
            sq = Float32(0.0)
            for e in cutlass.range_constexpr(2):
                for wd in cutlass.range_constexpr(4):
                    lo = ptx.bf16x2_lo(qw[e][wd])
                    hi = ptx.bf16x2_hi(qw[e][wd])
                    sq = sq + lo * lo
                    sq = sq + hi * hi
            tot = block_reduce(sq, red, 4, False)
            r = cute.math.rsqrt(tot / Float32(2048.0) + Float32(self.eps))
            for e in cutlass.range_constexpr(2):
                o = []
                for wd in cutlass.range_constexpr(4):
                    o.append(ptx.pack_bf16x2((ptx.bf16x2_lo(qw[e][wd]) * r) * ptx.bf16x2_lo(qg[e][wd]),
                                             (ptx.bf16x2_hi(qw[e][wd]) * r) * ptx.bf16x2_hi(qg[e][wd])))
                ptx.st_v4(qn + Int64(m * 2048 + tidx * 16 + e * 8) * 2, o[0], o[1], o[2], o[3])
        ptx.probe(self.PROBE, 3)


class QPrep:
    """Warp per (row, task): tasks 0..31 = index-query heads (rope dims 0..63, FP8 with a per-head scale, gate;
    written as the exact f16 of the FP8 values in IndexScore's fragment order), tasks 32..39 = the MLA query heads'
    rope columns (FP8, scale 1)."""

    PROBE = None

    def __init__(self, gate_scale: float):
        self.gate_scale = gate_scale

    @cute.jit
    def __call__(self, dummy: cute.Tensor, u: Int64, v: Int64, pos: Int64, cs: Int64, iq8: Int64, gates: Int64,
                 mq8: Int64, M: Int32, stream):
        self.kernel(u, v, pos, cs, iq8, gates, mq8).launch(grid=[M * 10, 1, 1], block=[128, 1, 1], stream=stream,
                                                           use_pdl=True)

    @cute.kernel
    def kernel(self, u: Int64, v: Int64, pos: Int64, cs: Int64, iq8: Int64, gates: Int64, mq8: Int64):
        ptx.probe(self.PROBE, 0)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_launch_dependents()
        lane = tidx % 32
        wg = bidx * 4 + tidx // 32
        m = wg // 40
        task = wg - m * 40
        p = ptx.ld_b32_nc(pos + Int64(m) * 8)
        cute.arch.griddepcontrol_wait()
        ptx.probe(self.PROBE, 1)
        ptx.probe(self.PROBE, 2)
        if task < 32:
            h = task
            w0, w1 = ptx.ld_v2_cg(v + Int64(m * V_W + 2048 + h * 128 + lane * 4) * 2)
            x0 = ptx.bf16x2_lo(w0)
            x1 = ptx.bf16x2_hi(w0)
            x2 = ptx.bf16x2_lo(w1)
            x3 = ptx.bf16x2_hi(w1)
            if lane < 16:
                x0, x1 = rope_pair(x0, x1, cs, p, lane * 2)
                x2, x3 = rope_pair(x2, x3, cs, p, lane * 2 + 1)
            a = cute.arch.fmax(cute.arch.fmax(cute.math.absf(x0), cute.math.absf(x1)),
                               cute.arch.fmax(cute.math.absf(x2), cute.math.absf(x3)))
            amax = ptx.warp_max(a)
            amax = amax if amax > Float32(1e-4) else Float32(1e-4)
            scale = amax / Float32(448.0)
            inv = Float32(1.0) / scale
            q = ptx.pack_e4m3x4(x0 * inv, x1 * inv, x2 * inv, x3 * inv)
            # exact f16 of the FP8 values, in IndexScore's B-fragment order: lane L's dims 4L .. 4L + 3 are
            # (k-step s = L % 8, chunk c = L // 8) of head g = h % 8 in head group h // 8
            f0, f1 = ptx.e4m3x4_to_f16x2x2(q)
            frag = (((m * 4 + h // 8) * 8 + lane % 8) * 32 + (h % 8) * 4 + lane // 8) * 8
            ptx.st_v2(iq8 + Int64(frag), f0, f1)
            if lane == 0:
                gw = ptx.bf16x2_lo(ptx.ld_b16(u + Int64(m * U_W + 2752 + h) * 2))
                ptx.st_f32(gates + Int64(m * 32 + h) * 4, (gw * Float32(self.gate_scale)) * scale)
        else:
            hq = task - 32
            wr = ptx.ld_b32_cg(v + Int64(m * V_W + hq * 256 + 192 + lane * 2) * 2)
            o0, o1 = rope_pair(ptx.bf16x2_lo(wr), ptx.bf16x2_hi(wr), cs, p, lane)
            ptx.st_b16(mq8 + Int64((m * 8 + hq) * KV_ROW + 512 + lane * 2), ptx.pack_e4m3x2(o0, o1))
        ptx.probe(self.PROBE, 3)


class QPrepChain:
    """Write only the eight MLA query RoPE columns for a selection-reuse step."""

    PROBE = None

    @cute.jit
    def __call__(self, dummy: cute.Tensor, v: Int64, pos: Int64, cs: Int64,
                 mq8: Int64, M: Int32, stream):
        # Four warps per block, eight tasks per row: two 128-thread blocks per row.
        self.kernel(v, pos, cs, mq8).launch(grid=[M * 2, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, v: Int64, pos: Int64, cs: Int64, mq8: Int64):
        ptx.probe(self.PROBE, 0)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        wg = bidx * 4 + tidx // 32
        m = wg // 8
        hq = wg - m * 8
        p = ptx.ld_b32_nc(pos + Int64(m) * 8)
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        ptx.probe(self.PROBE, 1)
        ptx.probe(self.PROBE, 2)
        wr = ptx.ld_b32_cg(v + Int64(m * V_W + hq * 256 + 192 + lane * 2) * 2)
        o0, o1 = rope_pair(ptx.bf16x2_lo(wr), ptx.bf16x2_hi(wr), cs, p, lane)
        ptx.st_b16(mq8 + Int64((m * 8 + hq) * KV_ROW + 512 + lane * 2), ptx.pack_e4m3x2(o0, o1))
        ptx.probe(self.PROBE, 3)


class IndexScore:
    """score[m, t] = sum_h gate[m, h] * relu(<q[m, h], k[t]>) * s_k[t] over 16-token tiles: warp w of CTA b takes
    tiles b * W + w, + G * W, ... (balanced to one tile per warp). FP16 MMA m16n8k16 (sm_103 has no native FP8
    mma.sync): A = 16 tokens x 16 dims, converted once per tile from the FP8 cache, lane (g, c) taking key bytes
    [32c, 32c + 32) of its two token rows (k-step s = bytes 32c + 4s .. + 3); B = 8 heads, the exact f16 of the FP8
    query, written by QPrep in the matching fragment order (one 8-byte load per lane per step) and staged with one
    bulk copy. The first tile's keys are loaded before the PDL wait when it holds no row of this step (KSide writes
    those rows). Every row with n <= 2048 selects all its tokens: when that holds for every row, nothing is scored."""

    PROBE = None
    MARK = None
    W = 8

    def __init__(self, G: int):
        self.G = G

    @cute.jit
    def load_keys(self, ixc: Int64, t: Int32, g: Int32, c: Int32, A, sk):
        """This lane's FP8 key words (two token rows x 32 bytes) and the two tokens' scales of 16-token tile t."""
        pg = t // 4
        r0 = (t - pg * 4) * 16 + g
        base = ixc + Int64(pg) * PAGE_BYTES
        ra = base + Int64(r0 * 128 + c * 32)
        rb = ra + Int64(8 * 128)
        a0, a1, a2, a3 = ptx.ld_v4_cg(ra)
        a4, a5, a6, a7 = ptx.ld_v4_cg(ra + 16)
        b0, b1, b2, b3 = ptx.ld_v4_cg(rb)
        b4, b5, b6, b7 = ptx.ld_v4_cg(rb + 16)
        vs = (a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7)
        for i in cutlass.range_constexpr(16):
            A[i] = vs[i]
        sk[0] = ptx.ld_f32_cg(base + Int64(PAGE * 128 + r0 * 4))
        sk[1] = ptx.ld_f32_cg(base + Int64(PAGE * 128 + (r0 + 8) * 4))

    @cute.jit
    def __call__(self, dummy: cute.Tensor, iq16: Int64, gates: Int64, ixc: Int64, pos: Int64, score: Int64,
                 ldscore: Int32, M: Int32, stream):
        self.kernel(iq16, gates, ixc, pos, score, ldscore, M).launch(grid=[self.G, 1, 1], block=[32 * self.W, 1, 1],
                                                                      stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, iq16: Int64, gates: Int64, ixc: Int64, pos: Int64, score: Int64, ldscore: Int32, M: Int32):
        ptx.probe(self.PROBE, 0)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        g = lane // 4
        c = lane % 4
        smem = cutlass.utils.SmemAllocator()
        qs = smem.allocate_array(cutlass.Int8, 6 * 8192, byte_alignment=128).toint()
        gs = smem.allocate_array(Float32, 8 * 32, byte_alignment=128).toint()
        bar = smem.allocate_array(cutlass.Int64, 1, byte_alignment=8).toint()
        cute.arch.griddepcontrol_launch_dependents()
        plast = ptx.ld_b32_nc(pos + Int64(M - 1) * 8)
        pfirst = ptx.ld_b32_nc(pos)
        ntile = (plast + 16) // 16
        if tidx == 0:
            ptx.mbar_init(bar, Int32(1))
            ptx.mbar_init_fence()
        cute.arch.barrier()
        gw = bidx * self.W + warp
        A = cute.make_rmem_tensor((16,), Int32)
        sk = cute.make_rmem_tensor((2,), Float32)
        pre = (gw < ntile) & (gw * 16 + 16 <= pfirst)
        if pre:
            self.load_keys(ixc, gw, g, c, A, sk)
        ptx.mark(self.MARK, 0)
        cute.arch.griddepcontrol_wait()
        ptx.probe(self.PROBE, 1)
        ptx.probe(self.PROBE, 2)
        ptx.mark(self.MARK, 1)
        if plast + 1 > TOPK:
            if tidx == 0:
                ptx.mbar_arrive_expect_tx(bar, M * (8192 + 32 * 4))
                ptx.bulk_g2s(qs, iq16, M * 8192, bar)
                ptx.bulk_g2s(gs, gates, M * (32 * 4), bar)
            ptx.mbar_wait(bar, Int32(0))
            ptx.mark(self.MARK, 2)
            for t in cutlass.range(gw, ntile, self.G * self.W, unroll=1):
                if (t != gw) | (not pre):
                    self.load_keys(ixc, t, g, c, A, sk)
                # the tile's A fragments as f16: step s = (a0, a1, a2, a3) = (row g lo, row g + 8 lo, g hi, g + 8 hi)
                af = []
                for st in cutlass.range_constexpr(8):
                    lo_g, hi_g = ptx.e4m3x4_to_f16x2x2(A[st])
                    lo_h, hi_h = ptx.e4m3x4_to_f16x2x2(A[8 + st])
                    af.append((lo_g, lo_h, hi_g, hi_h))
                tok0 = t * 16 + g
                for m in cutlass.range(M, unroll=1):
                    # the four head groups' MMA chains interleaved (inline asm is not reordered by the compiler)
                    qb = qs + (m * 4 * 8) * 256 + lane * 8
                    acc = []
                    for hg in cutlass.range_constexpr(4):
                        b0, b1 = ptx.lds_v2(qb + hg * 2048)
                        acc.append(ptx.mma_f16_z(af[0][0], af[0][1], af[0][2], af[0][3], b0, b1))
                    for st in cutlass.range_constexpr(1, 8):
                        bs = []
                        for hg in cutlass.range_constexpr(4):
                            bs.append(ptx.lds_v2(qb + hg * 2048 + st * 256))
                        for hg in cutlass.range_constexpr(4):
                            d0, d1, d2, d3 = acc[hg]
                            acc[hg] = ptx.mma_f16(af[st][0], af[st][1], af[st][2], af[st][3], bs[hg][0], bs[hg][1],
                                                  d0, d1, d2, d3)
                    s0 = Float32(0.0)
                    s1 = Float32(0.0)
                    for hg in cutlass.range_constexpr(4):
                        d0, d1, d2, d3 = acc[hg]
                        gt0, gt1 = ptx.lds_v2_f32(gs + (m * 32 + hg * 8 + 2 * c) * 4)
                        s0 = s0 + gt0 * ptx.relu(d0) + gt1 * ptx.relu(d1)
                        s1 = s1 + gt0 * ptx.relu(d2) + gt1 * ptx.relu(d3)
                    s0 = s0 + ptx.shfl_xor_f32(s0, Int32(1))
                    s0 = s0 + ptx.shfl_xor_f32(s0, Int32(2))
                    s1 = s1 + ptx.shfl_xor_f32(s1, Int32(1))
                    s1 = s1 + ptx.shfl_xor_f32(s1, Int32(2))
                    if c == 0:
                        so = score + Int64(m) * Int64(ldscore) * 4
                        ptx.st_f32(so + Int64(tok0) * 4, s0 * sk[0])
                        ptx.st_f32(so + Int64(tok0 + 8) * 4, s1 * sk[1])
                ptx.mark(self.MARK, 3)
        ptx.probe(self.PROBE, 3)


@cute.jit
def f2key(x: Float32) -> Int32:
    """Order-preserving map of FP32 to unsigned 32-bit (as Int32 bits): larger float -> larger unsigned key."""
    b = x.bitcast(Int32)
    return b ^ (Int32(-1) if b < 0 else Int32(-2147483648))


@cute.jit
def ugt(a: Int32, b: Int32):
    """Unsigned a > b on Int32 bit patterns."""
    return (a ^ Int32(-2147483648)) > (b ^ Int32(-2147483648))


class TopK:
    """One NT-thread CTA per row: the min(n, 2048) largest index scores of the row's n = positions[m] + 1 tokens.
    n <= 2048: every token, in order. 2048 < n <= NT * KPT: the row's keys (order-preserving u32 of the FP32 scores)
    stay in registers (KPT per thread; padding keys are 0, below every real key: their top bits never reach the
    threshold bin). Level 0 histograms the top 11 key bits; a block scan of per-thread counts then writes, in thread
    order, the keys above the threshold bin straight to their output slots and the threshold bin's keys (the
    candidates, typically a few hundred) to a shared list; levels 1 (11 bits) and 2 (10 bits) run over the candidates
    only and give the exact 2048th key T; the candidates > T and the first ones == T (list order) fill the remaining
    slots. Deterministic. More candidates than CMAX: levels 1 and 2 over all keys. n > NT * KPT: the same select
    re-reading the keys from global memory each level. -1 pads the selection to 2048."""

    PROBE = None
    MARK = None                  # debug: mark buffer address (ptx.mark)

    NT = 512
    KPT = 32                     # keys per thread held in registers (n <= NT * KPT = 16384)
    CMAX = 4096                  # level-0 candidates listed in shared memory

    @cute.jit
    def __call__(self, dummy: cute.Tensor, score: Int64, ldscore: Int32, pos: Int64, sel: Int64, M: Int32, stream):
        self.kernel(score, ldscore, pos, sel).launch(grid=[M, 1, 1], block=[self.NT, 1, 1], stream=stream,
                                                     use_pdl=True)

    @cute.jit
    def scan_desc(self, hist: Int32, bins: cutlass.Constexpr[int], need: Int32, wsum: Int32, info: Int32):
        """Descending scan of the shared histogram hist[bins]: the bin b such that (keys in bins > b) < need <=
        (keys in bins >= b). Returns (b, need - keys in bins > b, hist[b]) to every thread (uses info[0..3))."""
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        warp = tidx // 32
        bpt = bins // self.NT
        cnts = []
        tsum = Int32(0)
        for q in cutlass.range_constexpr(bpt):
            v = ptx.lds_b32(hist + (bins - 1 - (tidx * bpt + q)) * 4)
            cnts.append(v)
            tsum = tsum + v
        incl = ptx.warp_incl_scan(tsum, lane)
        if lane == 31:
            ptx.sts_b32(wsum + warp * 4, incl)
        cute.arch.barrier()
        wpre = Int32(0)
        for w in cutlass.range_constexpr(self.NT // 32):
            if w < warp:
                wpre = wpre + ptx.lds_b32(wsum + w * 4)
        run = wpre + incl - tsum
        for q in cutlass.range_constexpr(bpt):
            if run < need:
                if run + cnts[q] >= need:
                    ptx.sts_v4(info, bins - 1 - (tidx * bpt + q), need - run, cnts[q], Int32(0))
            run = run + cnts[q]
        cute.arch.barrier()
        b, nb, cb, _ = ptx.lds_v4(info)
        return b, nb, cb

    @cute.jit
    def select_level(self, keys, n: Int32, srow: Int64, prefix: Int32, need: Int32, hist: Int32, wsum: Int32,
                     info: Int32, lvl: cutlass.Constexpr[int], in_regs: cutlass.Constexpr[bool]):
        """One radix level over ALL keys (fallback paths): returns (prefix | bin << shift, need within the bin)."""
        tidx, _, _ = cute.arch.thread_idx()
        shift = (21, 10, 0)[lvl]
        bins = (2048, 2048, 1024)[lvl]
        for b in cutlass.range_constexpr(bins // self.NT):
            ptx.sts_b32(hist + (tidx + b * self.NT) * 4, Int32(0))
        cute.arch.barrier()
        if cutlass.const_expr(in_regs):
            for i in cutlass.range_constexpr(self.KPT):
                k = keys[i]
                match = k != 0
                if cutlass.const_expr(lvl == 1):
                    match = match & ((((k ^ prefix) >> 21) & 0x7FF) == 0)
                if cutlass.const_expr(lvl == 2):
                    match = match & ((((k ^ prefix) >> 10) & 0x3FFFFF) == 0)
                if match:
                    ptx.red_shared_add(hist + ((k >> shift) & (bins - 1)) * 4, Int32(1))
        else:
            for i in cutlass.range(tidx, n, self.NT, unroll=1):
                k = f2key(ptx.ld_f32_cg(srow + Int64(i) * 4))
                match = True
                if cutlass.const_expr(lvl == 1):
                    match = (((k ^ prefix) >> 21) & 0x7FF) == 0
                if cutlass.const_expr(lvl == 2):
                    match = (((k ^ prefix) >> 10) & 0x3FFFFF) == 0
                if match:
                    ptx.red_shared_add(hist + ((k >> shift) & (bins - 1)) * 4, Int32(1))
        cute.arch.barrier()
        b, nb, cb = self.scan_desc(hist, bins, need, wsum, info)
        return prefix | (b << shift), nb

    @cute.jit
    def block_excl_scan(self, v: Int32, wsum: Int32) -> Int32:
        """Exclusive prefix sum of v over the block's threads in thread order (deterministic)."""
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        warp = tidx // 32
        incl = ptx.warp_incl_scan(v, lane)
        cute.arch.barrier()
        if lane == 31:
            ptx.sts_b32(wsum + warp * 4, incl)
        cute.arch.barrier()
        wpre = Int32(0)
        for w in cutlass.range_constexpr(self.NT // 32):
            if w < warp:
                wpre = wpre + ptx.lds_b32(wsum + w * 4)
        return wpre + incl - v

    @cute.jit
    def emit_regs(self, keys, T: Int32, need_t: Int32, obuf: Int32, wsum: Int32):
        """Fallback emission from the register keys: keys > T, then the first need_t keys == T (thread order)."""
        tidx, _, _ = cute.arch.thread_idx()
        n_gt = Int32(TOPK) - need_t
        cg = Int32(0)
        ce = Int32(0)
        for i in cutlass.range_constexpr(self.KPT):
            k = keys[i]
            cg = cg + (1 if (k != 0) & ugt(k, T) else 0)
            ce = ce + (1 if (k != 0) & (k == T) else 0)
        excl = self.block_excl_scan(cg | (ce << 16), wsum)
        sg = excl & 0xFFFF
        se = excl >> 16
        for j in cutlass.range_constexpr(self.KPT // 4):
            for e in cutlass.range_constexpr(4):
                k = keys[4 * j + e]
                idx = 4 * tidx + 4 * self.NT * j + e
                if (k != 0) & ugt(k, T):
                    ptx.sts_b32(obuf + sg * 4, idx)
                    sg = sg + 1
                if (k != 0) & (k == T):
                    if se < need_t:
                        ptx.sts_b32(obuf + (n_gt + se) * 4, idx)
                    se = se + 1

    @cute.kernel
    def kernel(self, score: Int64, ldscore: Int32, pos: Int64, sel: Int64):
        ptx.probe(self.PROBE, 0)
        tidx, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        hist0 = smem.allocate_array(Int32, 2048, byte_alignment=16).toint()
        hist1 = smem.allocate_array(Int32, 2048, byte_alignment=16).toint()
        hist2 = smem.allocate_array(Int32, 1024, byte_alignment=16).toint()
        wsum = smem.allocate_array(Int32, 64, byte_alignment=16).toint()
        info = smem.allocate_array(Int32, 16, byte_alignment=16).toint()
        ckey = smem.allocate_array(Int32, self.CMAX, byte_alignment=16).toint()
        cidx = smem.allocate_array(Int32, self.CMAX, byte_alignment=16).toint()
        cute.arch.griddepcontrol_launch_dependents()
        n = ptx.ld_b32_nc(pos + Int64(m) * 8) + 1
        # the three histograms (contiguous), zeroed before the wait
        for q in cutlass.range_constexpr((5120 // 4 + self.NT - 1) // self.NT):
            i = tidx + q * self.NT
            if i < 5120 // 4:
                ptx.sts_v4(hist0 + i * 16, Int32(0), Int32(0), Int32(0), Int32(0))
        if tidx < 16:
            ptx.sts_b32(info + tidx * 4, Int32(0))
        cute.arch.griddepcontrol_wait()
        ptx.probe(self.PROBE, 1)
        ptx.probe(self.PROBE, 2)
        ptx.mark(self.MARK, 0)
        srow = score + Int64(m) * Int64(ldscore) * 4
        orow = sel + Int64(m * TOPK) * 4
        obuf = hist0                       # the output slots are assembled here once level 0 is done
        if n <= TOPK:
            for j in cutlass.range(tidx, TOPK, self.NT, unroll=1):
                ptx.st_b32(orow + Int64(j) * 4, j if j < n else Int32(-1))
        else:
            keys = cute.make_rmem_tensor((self.KPT,), Int32)
            in_regs = n <= self.NT * self.KPT
            if in_regs:
                for j in cutlass.range_constexpr(self.KPT // 4):
                    i0 = 4 * tidx + 4 * self.NT * j
                    w0, w1, w2, w3 = ptx.ld_v4_cg(srow + Int64(i0) * 4)
                    ws = [w0, w1, w2, w3]
                    for e in cutlass.range_constexpr(4):
                        keys[4 * j + e] = f2key(ws[e].bitcast(Float32)) if i0 + e < n else Int32(0)
                # ---- level 0: the top 11 bits of every key (padding keys land in bin 0, real keys in bins >= 3)
                for i in cutlass.range_constexpr(self.KPT):
                    ptx.red_shared_add(hist0 + ((keys[i] >> 21) & 0x7FF) * 4, Int32(1))
                cute.arch.barrier()
                ptx.mark(self.MARK, 1)
                b0, need1, c0 = self.scan_desc(hist0, 2048, Int32(TOPK), wsum, info)
                ptx.mark(self.MARK, 2)
                if c0 <= self.CMAX:
                    # ---- keys above bin b0: their output slots; bin b0: the candidate list (thread order)
                    na = Int32(0)
                    nc = Int32(0)
                    for i in cutlass.range_constexpr(self.KPT):
                        d0 = (keys[i] >> 21) & 0x7FF
                        na = na + (1 if d0 > b0 else 0)
                        nc = nc + (1 if d0 == b0 else 0)
                    excl = self.block_excl_scan(na | (nc << 16), wsum)
                    oa = excl & 0xFFFF
                    oc = excl >> 16
                    for j in cutlass.range_constexpr(self.KPT // 4):
                        for e in cutlass.range_constexpr(4):
                            k = keys[4 * j + e]
                            d0 = (k >> 21) & 0x7FF
                            idx = 4 * tidx + 4 * self.NT * j + e
                            if d0 > b0:
                                ptx.sts_b32(obuf + oa * 4, idx)
                                oa = oa + 1
                            if d0 == b0:
                                ptx.sts_b32(ckey + oc * 4, k)
                                ptx.sts_b32(cidx + oc * 4, idx)
                                oc = oc + 1
                    cute.arch.barrier()
                    ptx.mark(self.MARK, 3)
                    # ---- levels 1 and 2 over the candidates
                    for ci in cutlass.range(tidx, c0, self.NT, unroll=1):
                        ptx.red_shared_add(hist1 + ((ptx.lds_b32(ckey + ci * 4) >> 10) & 0x7FF) * 4, Int32(1))
                    cute.arch.barrier()
                    b1, need2, c1 = self.scan_desc(hist1, 2048, need1, wsum, info)
                    ptx.mark(self.MARK, 4)
                    for ci in cutlass.range(tidx, c0, self.NT, unroll=1):
                        k = ptx.lds_b32(ckey + ci * 4)
                        if ((k >> 10) & 0x7FF) == b1:
                            ptx.red_shared_add(hist2 + (k & 0x3FF) * 4, Int32(1))
                    cute.arch.barrier()
                    b2, need_t, c2 = self.scan_desc(hist2, 1024, need2, wsum, info)
                    T = (b0 << 21) | (b1 << 10) | b2
                    ptx.mark(self.MARK, 5)
                    # ---- the candidates' slots: > T after the keys above bin b0, then the first need_t == T
                    cpt = (c0 + self.NT - 1) // self.NT
                    c_lo = tidx * cpt
                    c_hi = c_lo + cpt
                    c_hi = c_hi if c_hi < c0 else c0
                    cg = Int32(0)
                    ce = Int32(0)
                    for ci in cutlass.range(c_lo, c_hi, unroll=1):
                        k = ptx.lds_b32(ckey + ci * 4)
                        cg = cg + (1 if ugt(k, T) else 0)
                        ce = ce + (1 if k == T else 0)
                    excl = self.block_excl_scan(cg | (ce << 16), wsum)
                    sg = (Int32(TOPK) - need1) + (excl & 0xFFFF)
                    se = excl >> 16
                    n_gt = Int32(TOPK) - need_t
                    for ci in cutlass.range(c_lo, c_hi, unroll=1):
                        k = ptx.lds_b32(ckey + ci * 4)
                        if ugt(k, T):
                            ptx.sts_b32(obuf + sg * 4, ptx.lds_b32(cidx + ci * 4))
                            sg = sg + 1
                        if k == T:
                            if se < need_t:
                                ptx.sts_b32(obuf + (n_gt + se) * 4, ptx.lds_b32(cidx + ci * 4))
                            se = se + 1
                else:
                    T, need_t = self.select_level(keys, n, srow, b0 << 21, need1, hist1, wsum, info, 1, True)
                    T, need_t = self.select_level(keys, n, srow, T, need_t, hist2, wsum, info, 2, True)
                    self.emit_regs(keys, T, need_t, obuf, wsum)
                cute.arch.barrier()
                for q in cutlass.range_constexpr((TOPK // 4 + self.NT - 1) // self.NT):
                    i = tidx + q * self.NT
                    if i < TOPK // 4:
                        w0, w1, w2, w3 = ptx.lds_v4(obuf + i * 16)
                        ptx.st_v4(orow + Int64(i) * 16, w0, w1, w2, w3)
                ptx.mark(self.MARK, 6)
            else:
                prefix, need = self.select_level(keys, n, srow, Int32(0), Int32(TOPK), hist0, wsum, info, 0, False)
                prefix, need = self.select_level(keys, n, srow, prefix, need, hist1, wsum, info, 1, False)
                prefix, need = self.select_level(keys, n, srow, prefix, need, hist2, wsum, info, 2, False)
                n_gt = Int32(TOPK) - need
                for i0 in cutlass.range(0, n, self.NT * 32, unroll=1):
                    cg = Int32(0)
                    ce = Int32(0)
                    for q in cutlass.range_constexpr(32):
                        i = i0 + q * self.NT + tidx
                        if i < n:
                            k = f2key(ptx.ld_f32_cg(srow + Int64(i) * 4))
                            cg = cg + (1 if ugt(k, prefix) else 0)
                            ce = ce + (1 if k == prefix else 0)
                    packed = cg | (ce << 16)
                    excl = ptx.lds_b32(info + 32) + self.block_excl_scan(packed, wsum)
                    cute.arch.barrier()
                    if tidx == self.NT - 1:
                        ptx.sts_b32(info + 32, excl + packed)
                    cute.arch.barrier()
                    sg = excl & 0xFFFF
                    se = excl >> 16
                    for q in cutlass.range_constexpr(32):
                        i = i0 + q * self.NT + tidx
                        if i < n:
                            k = f2key(ptx.ld_f32_cg(srow + Int64(i) * 4))
                            if ugt(k, prefix):
                                ptx.st_b32(orow + Int64(sg) * 4, i)
                                sg = sg + 1
                            if k == prefix:
                                if se < need:
                                    ptx.st_b32(orow + Int64(n_gt + se) * 4, i)
                                se = se + 1
        ptx.probe(self.PROBE, 3)


@cute.jit
def ptx_atomic_inc(a: Int32) -> Int32:
    return cute.arch.inline_ptx("atom.shared.add.u32 {$w0}, [{$r0}], 1;", write_only_types=[Int32], read_only_args=[a])


LOG2E = 1.4426950408889634


class Mla:
    """Split-KV sparse MLA. CTA (m, s) attends this rank's 8 heads of row m over selection slots
    [64 s, 64 s + 64) (of the row's min(len, 2048) valid slots; -1 slots are skipped). sm_103 has no native FP8
    mma.sync, so everything runs on FP16 MMA m16n8k16 with exact FP8 -> FP16 conversions:
      * the selected KV rows are gathered (16-byte loads) and converted once into a shared FP16 tile [64][576];
        the row's FP8 query into B fragments (shared, fragment order: one 8-byte load per lane and k-step);
      * logits: warp w = tokens 16w .. 16w + 15, A fragments by ldmatrix, 36 k-steps, x softmax_scale;
      * the split's softmax statistics (max, sum) per head; probabilities P = exp(l - max) as FP16 [head][token];
      * values: warp w = latent dims [128 w, 128 w + 128), A = V^T by ldmatrix.trans, B = P^T.
    Writes part[m, s, h, :512] (unnormalized, FP32) and stats[m, s, h] = (max, sum)."""

    PROBE = None

    T = 64
    S = TOPK // 64
    KS = KV_ROW + 8              # FP16 tile row stride (elements): 1168 bytes = 4 banks mod 32 -> ldmatrix conflict-free
    PS = 72                      # P row stride (elements)

    def __init__(self, scale: float):
        self.scale = scale

    @cute.jit
    def __call__(self, dummy: cute.Tensor, mq8: Int64, kv: Int64, sel: Int64, pos: Int64, part: Int64, stats: Int64,
                 M: Int32, stream):
        self.kernel(mq8, kv, sel, pos, part, stats).launch(grid=[M * self.S, 1, 1], block=[128, 1, 1], stream=stream,
                                                           use_pdl=True)

    @cute.kernel
    def kernel(self, mq8: Int64, kv: Int64, sel: Int64, pos: Int64, part: Int64, stats: Int64):
        ptx.probe(self.PROBE, 0)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        g = lane // 4
        c = lane % 4
        smem = cutlass.utils.SmemAllocator()
        kvh = smem.allocate_array(cutlass.Int16, self.T * self.KS, byte_alignment=128).toint()
        qf = smem.allocate_array(cutlass.Int8, 36 * 256, byte_alignment=128).toint()
        ps = smem.allocate_array(cutlass.Int16, 8 * self.PS, byte_alignment=16).toint()
        wred = smem.allocate_array(Float32, 4 * 8, byte_alignment=16).toint()
        wred2 = smem.allocate_array(Float32, 4 * 8, byte_alignment=16).toint()
        sidx = smem.allocate_array(Int32, self.T, byte_alignment=16).toint()
        cute.arch.griddepcontrol_launch_dependents()
        m = bidx // self.S
        s = bidx - m * self.S
        n = ptx.ld_b32_nc(pos + Int64(m) * 8) + 1
        nv = n if n < TOPK else Int32(TOPK)
        j0 = s * self.T
        cnt = nv - j0
        cnt = Int32(0) if cnt < 0 else (Int32(self.T) if cnt > self.T else cnt)
        st = stats + Int64((m * self.S + s) * 8 * 2) * 4
        cute.arch.griddepcontrol_wait()
        ptx.probe(self.PROBE, 1)
        ptx.probe(self.PROBE, 2)
        if cnt == 0:
            if tidx < 8:
                ptx.st_v2(st + Int64(tidx * 8), Int32(-8388608), Int32(0))      # (-inf, 0.0)
        else:
            if tidx < self.T:
                ix = Int32(-1)
                if tidx < cnt:
                    ix = ptx.ld_b32_cg(sel + Int64(m * TOPK + j0 + tidx) * 4)
                ptx.sts_b32(sidx + tidx * 4, ix)
            # the query's B fragments: (k-step st, lane (h, c)) = q[h][16 st + 2c .. + 1], q[h][16 st + 2c + 8 .. + 9]
            qrow = mq8 + Int64(m * 8 * KV_ROW)
            for i in cutlass.range_constexpr(9):
                pr = tidx + 128 * i                    # (step, lane) pair
                stp = pr // 32
                ln = pr - stp * 32
                h = ln // 4
                cq = ln - h * 4
                qa = qrow + Int64(h * KV_ROW + stp * 16 + 2 * cq)
                f0 = ptx.e4m3x2_to_f16x2(ptx.ld_u16_cg(qa))
                f1 = ptx.e4m3x2_to_f16x2(ptx.ld_u16_cg(qa + 8))
                ptx.sts_v2(qf + pr * 8, f0, f1)
            cute.arch.barrier()
            # ---- gather + convert the KV rows: 36 chunks of 16 bytes per row, 18 per thread (two batches)
            for bt in cutlass.range_constexpr(2):
                vals = []
                for i in cutlass.range_constexpr(9):
                    q = tidx + 128 * (9 * bt + i)
                    r = q // 36
                    col = q - r * 36
                    ix = ptx.lds_b32(sidx + r * 4)
                    w0 = Int32(0)
                    w1 = Int32(0)
                    w2 = Int32(0)
                    w3 = Int32(0)
                    if ix >= 0:
                        w0, w1, w2, w3 = ptx.ld_v4_cg(kv + Int64(ix) * KV_ROW + Int64(col * 16))
                    vals.append((r, col, w0, w1, w2, w3))
                for i in cutlass.range_constexpr(9):
                    r, col, w0, w1, w2, w3 = vals[i]
                    h0, h1 = ptx.e4m3x4_to_f16x2x2(w0)
                    h2, h3 = ptx.e4m3x4_to_f16x2x2(w1)
                    h4, h5 = ptx.e4m3x4_to_f16x2x2(w2)
                    h6, h7 = ptx.e4m3x4_to_f16x2x2(w3)
                    da = kvh + (r * self.KS + col * 16) * 2
                    ptx.sts_v4(da, h0, h1, h2, h3)
                    ptx.sts_v4(da + 16, h4, h5, h6, h7)
            cute.arch.barrier()
            # ---- logits: tokens 16 warp .. + 15 x the 8 heads, 36 k-steps
            lr = 16 * warp + (lane % 8) + 8 * ((lane // 8) % 2)
            la = kvh + (lr * self.KS + 8 * (lane // 16)) * 2
            # three interleaved MMA chains over the 36 k-steps (k-step i -> chain i % 3), summed at the end
            accs = []
            for ch in cutlass.range_constexpr(3):
                a0, a1, a2, a3 = ptx.ldmatrix_x4(la + ch * 32)
                b0, b1 = ptx.lds_v2(qf + ch * 256 + lane * 8)
                accs.append(ptx.mma_f16_z(a0, a1, a2, a3, b0, b1))
            for stp in cutlass.range_constexpr(3, 36):
                a0, a1, a2, a3 = ptx.ldmatrix_x4(la + stp * 32)
                b0, b1 = ptx.lds_v2(qf + stp * 256 + lane * 8)
                x0, x1, x2, x3 = accs[stp % 3]
                accs[stp % 3] = ptx.mma_f16(a0, a1, a2, a3, b0, b1, x0, x1, x2, x3)
            d0 = (accs[0][0] + accs[1][0]) + accs[2][0]
            d1 = (accs[0][1] + accs[1][1]) + accs[2][1]
            d2 = (accs[0][2] + accs[1][2]) + accs[2][2]
            d3 = (accs[0][3] + accs[1][3]) + accs[2][3]
            rg = 16 * warp + g
            v0 = ptx.lds_b32(sidx + rg * 4) >= 0
            v1 = ptx.lds_b32(sidx + (rg + 8) * 4) >= 0
            sc = Float32(self.scale)
            l0 = d0 * sc if v0 else Float32(NEG_INF)
            l1 = d1 * sc if v0 else Float32(NEG_INF)
            l2 = d2 * sc if v1 else Float32(NEG_INF)
            l3 = d3 * sc if v1 else Float32(NEG_INF)
            # ---- per-head max over the 64 tokens (heads 2c, 2c + 1 in this lane)
            mh0 = cute.arch.fmax(l0, l2)
            mh1 = cute.arch.fmax(l1, l3)
            for o in cutlass.range_constexpr(3):
                mh0 = cute.arch.fmax(mh0, ptx.shfl_xor_f32(mh0, Int32(4 << o)))
                mh1 = cute.arch.fmax(mh1, ptx.shfl_xor_f32(mh1, Int32(4 << o)))
            if g == 0:
                ptx.sts_f32(wred + (warp * 8 + 2 * c) * 4, mh0)
                ptx.sts_f32(wred + (warp * 8 + 2 * c + 1) * 4, mh1)
            cute.arch.barrier()
            mx0 = Float32(NEG_INF)
            mx1 = Float32(NEG_INF)
            for w in cutlass.range_constexpr(4):
                mx0 = cute.arch.fmax(mx0, ptx.lds_f32(wred + (w * 8 + 2 * c) * 4))
                mx1 = cute.arch.fmax(mx1, ptx.lds_f32(wred + (w * 8 + 2 * c + 1) * 4))
            # every split has at least one valid slot (cnt > 0 and the first nv slots are the selected tokens)
            p0 = ptx.ex2((l0 - mx0) * Float32(LOG2E))
            p1 = ptx.ex2((l1 - mx1) * Float32(LOG2E))
            p2 = ptx.ex2((l2 - mx0) * Float32(LOG2E))
            p3 = ptx.ex2((l3 - mx1) * Float32(LOG2E))
            sh0 = p0 + p2
            sh1 = p1 + p3
            for o in cutlass.range_constexpr(3):
                sh0 = sh0 + ptx.shfl_xor_f32(sh0, Int32(4 << o))
                sh1 = sh1 + ptx.shfl_xor_f32(sh1, Int32(4 << o))
            if g == 0:
                ptx.sts_f32(wred2 + (warp * 8 + 2 * c) * 4, sh0)
                ptx.sts_f32(wred2 + (warp * 8 + 2 * c + 1) * 4, sh1)
            # P as FP16, [head][token]
            hp0 = ptx.pack_f16x2(p0, p1)
            hp1 = ptx.pack_f16x2(p2, p3)
            ptx.sts_u16(ps + ((2 * c) * self.PS + rg) * 2, hp0 & 0xFFFF)
            ptx.sts_u16(ps + ((2 * c + 1) * self.PS + rg) * 2, (hp0 >> 16) & 0xFFFF)
            ptx.sts_u16(ps + ((2 * c) * self.PS + rg + 8) * 2, hp1 & 0xFFFF)
            ptx.sts_u16(ps + ((2 * c + 1) * self.PS + rg + 8) * 2, (hp1 >> 16) & 0xFFFF)
            cute.arch.barrier()
            if tidx < 8:
                tot = Float32(0.0)
                mxh = Float32(NEG_INF)
                for w in cutlass.range_constexpr(4):
                    tot = tot + ptx.lds_f32(wred2 + (w * 8 + tidx) * 4)
                    mxh = cute.arch.fmax(mxh, ptx.lds_f32(wred + (w * 8 + tidx) * 4))
                ptx.st_v2_f32(st + Int64(tidx * 8), mxh, tot)
            # ---- values: warp w owns latent dims [128 w, 128 w + 128): 8 tiles of 16 x 4 token steps
            pb = part + Int64((m * self.S + s) * 8 * 512) * 4
            jm = lane // 8
            tr = (lane % 8) + 8 * (jm // 2)                 # ldmatrix.trans row (token) of this lane
            # the 8 dim tiles' chains interleaved (token step outer)
            eacc = []
            for tt in cutlass.range_constexpr(4):
                b0 = ptx.lds_b32(ps + (g * self.PS + tt * 16 + 2 * c) * 2)
                b1 = ptx.lds_b32(ps + (g * self.PS + tt * 16 + 2 * c + 8) * 2)
                for dt in cutlass.range_constexpr(8):
                    dd = warp * 128 + dt * 16
                    a0, a1, a2, a3 = ptx.ldmatrix_x4_trans(kvh + ((tt * 16 + tr) * self.KS + dd + 8 * (jm % 2)) * 2)
                    if cutlass.const_expr(tt == 0):
                        eacc.append(ptx.mma_f16_z(a0, a1, a2, a3, b0, b1))
                    else:
                        e0, e1, e2, e3 = eacc[dt]
                        eacc[dt] = ptx.mma_f16(a0, a1, a2, a3, b0, b1, e0, e1, e2, e3)
            for dt in cutlass.range_constexpr(8):
                dd = warp * 128 + dt * 16
                e0, e1, e2, e3 = eacc[dt]
                # e0 = (dim dd + g, head 2c), e1 = (dd + g, 2c + 1), e2 = (dd + g + 8, 2c), e3 = (dd + g + 8, 2c + 1)
                ptx.st_f32(pb + Int64((2 * c) * 512 + dd + g) * 4, e0)
                ptx.st_f32(pb + Int64((2 * c + 1) * 512 + dd + g) * 4, e1)
                ptx.st_f32(pb + Int64((2 * c) * 512 + dd + g + 8) * 4, e2)
                ptx.st_f32(pb + Int64((2 * c + 1) * 512 + dd + g + 8) * 4, e3)
        ptx.probe(self.PROBE, 3)


class MlaCombine:
    """compressed[m, h, :] = sum_s exp(max_s - M) part_s / sum_s exp(max_s - M) sum_s, as BF16. One 512-thread CTA
    per (row, head): thread (q, t) sums splits 8q .. 8q + 7 of latent dims 4t .. 4t + 3 (eight independent loads in
    flight), the four split groups meet in shared memory in a fixed order."""

    PROBE = None

    S = Mla.S

    @cute.jit
    def __call__(self, dummy: cute.Tensor, part: Int64, stats: Int64, comp: Int64, M: Int32, stream):
        self.kernel(part, stats, comp).launch(grid=[M * 8, 1, 1], block=[512, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, part: Int64, stats: Int64, comp: Int64):
        ptx.probe(self.PROBE, 0)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        sw = smem.allocate_array(Float32, 2 * self.S, byte_alignment=16).toint()          # (weight, sum) per split
        acc = smem.allocate_array(Float32, 4 * 512, byte_alignment=16).toint()
        cute.arch.griddepcontrol_launch_dependents()
        m = bidx // 8
        h = bidx - m * 8
        q = tidx // 128
        t = tidx - q * 128
        cute.arch.griddepcontrol_wait()
        ptx.probe(self.PROBE, 1)
        ptx.probe(self.PROBE, 2)
        if tidx < self.S:
            sa = stats + Int64(((m * self.S + tidx) * 8 + h) * 2) * 4
            ptx.sts_f32(sw + tidx * 8, ptx.ld_f32_cg(sa))
            ptx.sts_f32(sw + tidx * 8 + 4, ptx.ld_f32_cg(sa + 4))
        cute.arch.barrier()
        gm = Float32(NEG_INF)
        for s_ in cutlass.range_constexpr(self.S):
            gm = cute.arch.fmax(gm, ptx.lds_f32(sw + s_ * 8))
        o = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
        vals = []
        for j in cutlass.range_constexpr(8):
            sidx = q * 8 + j
            p0, p1, p2, p3 = ptx.ld_v4_f32_cg(part + Int64(((m * self.S + sidx) * 8 + h) * 512 + t * 4) * 4)
            vals.append((p0, p1, p2, p3))
        for j in cutlass.range_constexpr(8):
            sidx = q * 8 + j
            mx = ptx.lds_f32(sw + sidx * 8)
            sm = ptx.lds_f32(sw + sidx * 8 + 4)
            w = ptx.ex2((mx - gm) * Float32(LOG2E)) if sm > Float32(0.0) else Float32(0.0)
            for e in cutlass.range_constexpr(4):
                o[e] = o[e] + (w * vals[j][e] if sm > Float32(0.0) else Float32(0.0))
        ptx.sts_v4_f32(acc + (q * 512 + t * 4) * 4, o[0], o[1], o[2], o[3])
        cute.arch.barrier()
        if q == 0:
            den = Float32(0.0)
            for s_ in cutlass.range_constexpr(self.S):
                mx = ptx.lds_f32(sw + s_ * 8)
                sm = ptx.lds_f32(sw + s_ * 8 + 4)
                if sm > Float32(0.0):
                    den = den + ptx.ex2((mx - gm) * Float32(LOG2E)) * sm
            r = []
            for e in cutlass.range_constexpr(4):
                r.append(Float32(0.0))
            for qq in cutlass.range_constexpr(4):
                a0, a1, a2, a3 = ptx.lds_v4_f32(acc + (qq * 512 + t * 4) * 4)
                r[0] = r[0] + a0
                r[1] = r[1] + a1
                r[2] = r[2] + a2
                r[3] = r[3] + a3
            inv = Float32(1.0) / den
            ptx.st_v2(comp + Int64((m * 8 + h) * 512 + t * 4) * 2, ptx.pack_bf16x2(r[0] * inv, r[1] * inv),
                      ptx.pack_bf16x2(r[2] * inv, r[3] * inv))
        ptx.probe(self.PROBE, 3)
