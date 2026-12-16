"""Bit-exact skinny GEMMs: the reference's cuBLAS / SGLang GEMM accumulation structures, reproduced with mma.sync.

    out[m, n] = bf16( combine over the splits s ( combine over the chains p ( chain(s, p)[n, m] ) ) )

A CHAIN is ONE mma.sync.m16n8k16 (BF16 x BF16 -> FP32) accumulator over its k-tiles in increasing order (16 k per
instruction, C = 0 at the first step): what cuBLAS's nvjet kernels and SGLang's fused_a_gemm compute per output
(dev/gemm_probe.py found every GEMM of the step bitwise equal to such a structure):
    split s of K (S equal, cross-CTA; partials summed in split order in FP32: ((p0 + p1) + p2) + ...)
    chain p of a split (NC interleaved chains in one CTA: chain p takes the split's k-tiles p, p + NC, ...;
                        summed in chain order)

Work: CTA b = (split s = b // GT, tile group b % GT of R row tiles of 16 outputs); warp r * NC + p runs the chain
(s, p) of row tile r. A producer warp streams the CTA's weights (packed once in mma A-fragment order, CTA-chunk
major: one 1-D TMA copy per chunk) and the chunk's activation slice (one copy per token row) into an ST-deep ring.
Split partials meet in a FP32 workspace; the last CTA of a tile group (atomic counter, re-armed by itself) sums
them in split order, so the result never depends on arrival order.

Batched GEMMs (the per-head w_kc / w_vc absorptions): `tph` row tiles per head; head h reads the activation at
element offset h * xb and writes the output at element offset h * ob.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import fp, ptx

TILE = 512


def pack_tiles(w):
    """W BF16 [N, K] -> [N/16, K/16, 32 lanes, 8] in mma A-fragment order: lane (g, c) holds W[g, 2c:2c+2],
    W[g+8, 2c:2c+2], W[g, 8+2c:10+2c], W[g+8, 8+2c:10+2c] of each 16 x 16 tile (16 bytes per lane)."""
    n, k = w.shape
    assert n % 16 == 0 and k % 16 == 0, (n, k)
    t = w.reshape(n // 16, 2, 8, k // 16, 2, 4, 2)          # [rt, rh, g, kt, ch, c, e]
    return t.permute(0, 3, 2, 5, 4, 1, 6).contiguous()       # [rt, kt, g, c, ch, rh, e]


class XGemm:
    """ntiles: output row tiles (all heads); S / NC / KT: splits, chains per split, k-tiles per chain; kt0s[s]: the
    first activation k-tile of split s; kstride = NC (interleaved chains). R row tiles per CTA, CH chain steps per
    chunk, ST ring stages, MMAX token rows at most. out_f32: FP32 output instead of BF16."""

    def __init__(self, ntiles: int, S: int, NC: int, KT: int, kt0s, R: int = 1, CH: int = 8, ST: int = 6,
                 MMAX: int = 24, tph: int = 0, out_f32: bool = False, mc: bool = False):
        assert ntiles % R == 0 and KT % CH == 0 and len(kt0s) == S
        self.ntiles, self.S, self.NC, self.KT, self.R, self.CH, self.ST = ntiles, S, NC, KT, R, CH, ST
        self.kt0s = tuple(int(v) for v in kt0s)
        self.kstride = NC
        self.MMAX, self.MG = MMAX, (MMAX + 7) // 8
        self.tph = tph
        assert tph == 0 or tph % R == 0
        self.out_f32 = out_f32
        self.mc = mc                                # BF16 output multicast (NVLS) with -0 -> +0, 16-byte stores
        assert not (mc and (out_f32 or tph))
        self.W = R * NC
        self.NT = 32 * (self.W + 1)
        self.GT = ntiles // R
        self.G = S * self.GT
        self.NCHK = KT // CH
        self.ASPAN = CH * NC                        # activation k-tiles per chunk
        self.AROW = self.ASPAN * 16 + 8             # shared activation row (elements): + 8 -> conflict-free B loads
        self.STW = self.W * CH * TILE
        self.STA = MMAX * self.AROW * 2
        self.STAGE = -(-(self.STW + self.STA) // 128) * 128
        self.smem = ST * self.STAGE + 8 * (2 * ST) + self.W * self.MG * 512 + 64 + self.W * self.MMAX * 32
        assert self.smem <= 220 * 1024, self.smem

    # ------------------------------------------------------------------ prepare-time helpers (torch)
    def pack(self, w):
        """Logical weight [ntiles * 16, K] BF16 (heads stacked) -> the packed stream [G, NCHK, W, CH, 32, 8]."""
        import torch
        t = pack_tiles(w)
        dev = t.device
        b = torch.arange(self.G, device=dev).view(-1, 1, 1, 1)
        c = torch.arange(self.NCHK, device=dev).view(1, -1, 1, 1)
        wv = torch.arange(self.W, device=dev).view(1, 1, -1, 1)
        ii = torch.arange(self.CH, device=dev).view(1, 1, 1, -1)
        s = b // self.GT
        tg = b % self.GT
        rt = tg * self.R + wv // self.NC
        p = wv % self.NC
        kt0 = torch.tensor(self.kt0s, device=dev)[s]
        kt = kt0 + c * self.ASPAN + p + ii * self.kstride
        rt, kt = torch.broadcast_tensors(rt, kt)
        return t[rt, kt].contiguous()

    def workspace(self, device):
        """(FP32 split partials, Int32 counters) for S > 1 (zero-initialized; the kernel re-arms the counters)."""
        import torch
        n = max(1, self.S * self.ntiles * self.MG * 128) if self.S > 1 else 1
        return (torch.zeros(n, dtype=torch.float32, device=device),
                torch.zeros(max(1, self.GT), dtype=torch.int32, device=device))

    # ------------------------------------------------------------------ kernel
    @cute.jit
    def __call__(self, dummy: cute.Tensor, w: Int64, x: Int64, ldx: Int32, xb: Int64, out: Int64, ldo: Int32,
                 ob: Int64, part: Int64, cnt: Int64, M: Int32, stream):
        self.kernel(w, x, ldx, xb, out, ldo, ob, part, cnt, M).launch(
            grid=[self.G, 1, 1], block=[self.NT, 1, 1], smem=self.smem, stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, w: Int64, x: Int64, ldx: Int32, xb: Int64, out: Int64, ldo: Int32, ob: Int64, part: Int64,
               cnt: Int64, M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        smem = cutlass.utils.SmemAllocator()
        ring = smem.allocate_array(cutlass.Int8, self.ST * self.STAGE, byte_alignment=128).toint()
        bars = smem.allocate_array(cutlass.Int64, 2 * self.ST, byte_alignment=8).toint()
        red = smem.allocate_array(Float32, self.W * self.MG * 128, byte_alignment=16).toint()
        flag = smem.allocate_array(Int32, 4, byte_alignment=16).toint()
        otile = smem.allocate_array(cutlass.Int8, self.W * self.MMAX * 32 + 16, byte_alignment=16).toint()
        s = bidx // self.GT
        tg = bidx - s * self.GT
        kt0 = Int32(self.kt0s[0])
        for q in cutlass.range_constexpr(1, self.S):
            if s == q:
                kt0 = Int32(self.kt0s[q])
        head = Int32(0)
        if cutlass.const_expr(self.tph > 0):
            head = (tg * self.R) // self.tph
        xh = x + Int64(head) * xb * 2
        if tidx == 0:
            for q in cutlass.range_constexpr(self.ST):
                ptx.mbar_init(bars + 8 * q, Int32(1))
                ptx.mbar_init(bars + 8 * (self.ST + q), Int32(self.W))
            ptx.mbar_init_fence()
        cute.arch.barrier()
        cute.arch.griddepcontrol_launch_dependents()
        wbase = w + Int64(bidx) * Int64(self.NCHK * self.STW)
        if warp == self.W:
            # lane 0 issues the weight copies, lane m < M the copies of activation row m (parallel issue)
            npre = self.NCHK if self.NCHK < self.ST else self.ST
            if lane == 0:
                # the weights of the first stages are constants: in flight before the previous grid finishes
                for c in cutlass.range_constexpr(npre):
                    ptx.mbar_arrive_expect_tx(bars + 8 * c, Int32(self.STW) + M * Int32(self.ASPAN * 32))
                    ptx.bulk_g2s(ring + c * self.STAGE, wbase + Int64(c * self.STW), Int32(self.STW), bars + 8 * c)
                if cutlass.const_expr(self.NCHK > npre):
                    # and the rest of this CTA's (contiguous) weights into L2
                    ptx.prefetch_share(wbase + Int64(npre * self.STW), Int64((self.NCHK - npre) * self.STW),
                                       Int32(0), Int32(1))
            cute.arch.griddepcontrol_wait()
            cute.arch.sync_warp()
            for c in cutlass.range_constexpr(npre):
                kc0 = kt0 + c * self.ASPAN
                for mq in cutlass.range_constexpr((self.MMAX + 31) // 32):
                    m = lane + 32 * mq
                    if m < M:
                        ptx.bulk_g2s(ring + c * self.STAGE + self.STW + m * (self.AROW * 2),
                                     xh + (Int64(m) * Int64(ldx) + Int64(kc0 * 16)) * 2, Int32(self.ASPAN * 32),
                                     bars + 8 * c)
            for c in cutlass.range(npre, self.NCHK, unroll=1):
                st = c % self.ST
                ptx.mbar_wait(bars + 8 * (self.ST + st), ((c // self.ST) - 1) & 1)
                if lane == 0:
                    ptx.mbar_arrive_expect_tx(bars + 8 * st, Int32(self.STW) + M * Int32(self.ASPAN * 32))
                    ptx.bulk_g2s(ring + st * self.STAGE, wbase + Int64(c) * Int64(self.STW), Int32(self.STW),
                                 bars + 8 * st)
                cute.arch.sync_warp()
                kc0 = kt0 + c * self.ASPAN
                for mq in cutlass.range_constexpr((self.MMAX + 31) // 32):
                    m = lane + 32 * mq
                    if m < M:
                        ptx.bulk_g2s(ring + st * self.STAGE + self.STW + m * (self.AROW * 2),
                                     xh + (Int64(m) * Int64(ldx) + Int64(kc0 * 16)) * 2, Int32(self.ASPAN * 32),
                                     bars + 8 * st)
        else:
            g = lane // 4
            cq = lane % 4
            r = warp // self.NC
            p = warp - r * self.NC
            acc = cute.make_rmem_tensor((4 * self.MG,), Float32)
            for e in cutlass.range_constexpr(4 * self.MG):
                acc[e] = Float32(0.0)
            for c in cutlass.range(self.NCHK, unroll=1):
                st = c % self.ST
                ptx.mbar_wait(bars + 8 * st, (c // self.ST) & 1)
                wb = ring + st * self.STAGE + (warp * self.CH) * TILE + lane * 16
                ab = ring + st * self.STAGE + self.STW + (g * self.AROW + 2 * cq) * 2 + p * 32
                # all fragment loads of the stage first (inline-PTX loads are not reordered across the MMAs),
                # then the chained MMAs
                avs = []
                bvs = []
                for ii in cutlass.range_constexpr(self.CH):
                    a0, a1, a2, a3 = ptx.lds_v4(wb + ii * TILE)
                    avs.append((a0, a1, a2, a3))
                    for mg in cutlass.range_constexpr(self.MG):
                        ba = ab + (mg * 8 * self.AROW + ii * self.kstride * 16) * 2
                        b0, b1 = ptx.lds_b32x2_pred(ba, mg * 8 + g < M)
                        bvs.append((b0, b1))
                for ii in cutlass.range_constexpr(self.CH):
                    for mg in cutlass.range_constexpr(self.MG):
                        bb = bvs[ii * self.MG + mg]
                        d0, d1, d2, d3 = ptx.mma_bf16(avs[ii][0], avs[ii][1], avs[ii][2], avs[ii][3], bb[0], bb[1],
                                                      acc[4 * mg], acc[4 * mg + 1], acc[4 * mg + 2], acc[4 * mg + 3])
                        acc[4 * mg] = d0
                        acc[4 * mg + 1] = d1
                        acc[4 * mg + 2] = d2
                        acc[4 * mg + 3] = d3
                cute.arch.sync_warp()
                if lane == 0:
                    ptx.mbar_arrive(bars + 8 * (self.ST + st))
            # ---- chains of a row tile, in chain order (warp p == 0 of the tile adds the others)
            if cutlass.const_expr(self.NC > 1):
                for mg in cutlass.range_constexpr(self.MG):
                    ptx.sts_v4_f32(red + ((warp * self.MG + mg) * 128 + lane * 4) * 4, acc[4 * mg], acc[4 * mg + 1],
                                   acc[4 * mg + 2], acc[4 * mg + 3])
                cute.arch.barrier(barrier_id=1, number_of_threads=self.W * 32)
                if p == 0:
                    for q in cutlass.range_constexpr(1, self.NC):
                        for mg in cutlass.range_constexpr(self.MG):
                            v0, v1, v2, v3 = ptx.lds_v4_f32(red + (((warp + q) * self.MG + mg) * 128 + lane * 4) * 4)
                            acc[4 * mg] = acc[4 * mg] + v0
                            acc[4 * mg + 1] = acc[4 * mg + 1] + v1
                            acc[4 * mg + 2] = acc[4 * mg + 2] + v2
                            acc[4 * mg + 3] = acc[4 * mg + 3] + v3
            rt = tg * self.R + r
            if cutlass.const_expr(self.S == 1):
                if p == 0:
                    self.epilogue(acc, rt, out, ldo, ob, M, g, cq, otile + warp * (self.MMAX * 32), lane)
            else:
                # ---- split partials: publish, the last CTA of the tile group sums them in split order
                if p == 0:
                    for mg in cutlass.range_constexpr(self.MG):
                        pa = part + Int64((((s * self.ntiles + rt) * self.MG + mg) * 128 + lane * 4) * 4)
                        ptx.st_v4_f32(pa, acc[4 * mg], acc[4 * mg + 1], acc[4 * mg + 2], acc[4 * mg + 3])
                ptx.fence_acq_rel_gpu()
                cute.arch.barrier(barrier_id=1, number_of_threads=self.W * 32)
                if tidx == 0:
                    old = ptx.atom_add_gpu(cnt + Int64(tg) * 4, Int32(1))
                    last = Int32(1) if old == Int32(self.S - 1) else Int32(0)
                    if last == 1:
                        ptx.st_b32(cnt + Int64(tg) * 4, Int32(0))
                    ptx.sts_b32(flag, last)
                cute.arch.barrier(barrier_id=1, number_of_threads=self.W * 32)
                if ptx.lds_b32(flag) == 1:
                    ptx.fence_acq_rel_gpu()
                    if p == 0:
                        for mg in cutlass.range_constexpr(self.MG):
                            pa = part + Int64(((rt * self.MG + mg) * 128 + lane * 4) * 4)
                            t0, t1, t2, t3 = ptx.ld_v4_f32_cg(pa)
                            z = fp.zero()                    # the combines start from +0 (never -0)
                            t0 = fp.add(z, t0)
                            t1 = fp.add(z, t1)
                            t2 = fp.add(z, t2)
                            t3 = fp.add(z, t3)
                            for q in cutlass.range_constexpr(1, self.S):
                                v0, v1, v2, v3 = ptx.ld_v4_f32_cg(pa + Int64(q * self.ntiles * self.MG * 128 * 4))
                                t0 = fp.add(t0, v0)
                                t1 = fp.add(t1, v1)
                                t2 = fp.add(t2, v2)
                                t3 = fp.add(t3, v3)
                            acc[4 * mg] = t0
                            acc[4 * mg + 1] = t1
                            acc[4 * mg + 2] = t2
                            acc[4 * mg + 3] = t3
                        self.epilogue(acc, rt, out, ldo, ob, M, g, cq, otile + warp * (self.MMAX * 32), lane)

    @cute.jit
    def epilogue(self, acc, rt: Int32, out: Int64, ldo: Int32, ob: Int64, M: Int32, g: Int32, cq: Int32, ot: Int32,
                 lane: Int32):
        """d0 = (row g, token 2cq), d1 = (g, 2cq + 1), d2 = (g + 8, 2cq), d3 = (g + 8, 2cq + 1) of each 8-token
        group -> out[token, n0 + row] (BF16 RNE or FP32; mc: the warp's [token][16 rows] BF16 tile is staged and
        multicast with 16-byte stores, two per token)."""
        if cutlass.const_expr(self.mc):
            for mg in cutlass.range_constexpr(self.MG):
                for e in cutlass.range_constexpr(4):
                    tok = mg * 8 + 2 * cq + (e % 2)
                    row = g + 8 * (e // 2)
                    ptx.sts_u16(ot + (tok * 16 + row) * 2, ptx.bf16_bits(acc[4 * mg + e]))
            cute.arch.sync_warp()
            for q in cutlass.range_constexpr((2 * self.MMAX + 31) // 32):
                i = lane + 32 * q
                if i < 2 * M:
                    tok = i // 2
                    half = i % 2
                    v0, v1, v2, v3 = ptx.lds_v4(ot + (tok * 16 + half * 8) * 2)
                    ptx.mc_st_v4(out + (Int64(tok) * Int64(ldo) + Int64(rt * 16 + half * 8)) * 2,
                                 ptx.no_neg_zero_bf16x2(v0), ptx.no_neg_zero_bf16x2(v1), ptx.no_neg_zero_bf16x2(v2),
                                 ptx.no_neg_zero_bf16x2(v3))
        else:
            n0 = rt * 16
            ob_h = Int64(n0)
            if cutlass.const_expr(self.tph > 0):
                h = rt // self.tph
                ob_h = Int64(h) * ob + Int64((rt - h * self.tph) * 16)
            for mg in cutlass.range_constexpr(self.MG):
                for e in cutlass.range_constexpr(4):
                    tok = mg * 8 + 2 * cq + (e % 2)
                    row = g + 8 * (e // 2)
                    if tok < M:
                        a = out + (Int64(tok) * Int64(ldo) + ob_h + Int64(row)) * (4 if self.out_f32 else 2)
                        if cutlass.const_expr(self.out_f32):
                            ptx.st_f32(a, acc[4 * mg + e])
                        else:
                            ptx.st_b16(a, ptx.bf16_bits(acc[4 * mg + e]))


# ----------------------------------------------------------------------------- the step's GEMMs
ROUTER_LARGE = (3, 1)                    # torch.mm(x, w.t(), out_dtype=float32) at M = 20 / 24 (FP32-exact probe)

# (S splits, NC chains per split) of the reference's GEMM at M rows (dev/gemm_probe.py, bitwise on random data);
# K and N_total of each op (eh: this rank's 768 columns of eh_proj_full)
OPS = {
    #       K      N_total  heads
    "eh": (12288, 768, 1),
    "qkv": (6144, 2624, 1),
    "qb": (2048, 2048, 1),
    "kc": (192, 4096, 8),
    "vc": (512, 2048, 8),
    "o": (2048, 6144, 1),
    "gu": (6144, 512, 1),
    "sd": (256, 6144, 1),
    "router": (6144, 256, 1),
}


def structure(op: str, M: int):
    if op == "eh":
        return 3, 1                      # cuBLAS nvjet splitK, 3 splits
    if op == "qkv":
        return (4, 1) if M <= 16 else (1, 1)   # fused_a_gemm (4 K quarters) / TGV
    if op == "qb":
        return (4, 1) if M <= 16 else (1, 1)   # fused_a_gemm (4 K quarters, any M <= 16) / cuBLAS
    if op == "gu":
        return 3, 1                          # cuBLAS nvjet splitK: 3 splits (grid 48 = 16 tiles x 3 at B1)
    if op == "router":
        return ROUTER_LARGE                  # cuBLAS nvjet tss split-K + splitKreduce<float> (M > 16)
    return 1, 1


def build(op: str, M: int, mc: bool = False) -> XGemm:
    K, N, heads = OPS[op]
    S, NC = structure(op, M)
    kt = K // 16
    KT = kt // (S * NC)
    assert KT * S * NC == kt
    ntiles = N // 16
    tph = ntiles // heads if heads > 1 else 0
    mmax = -(-M // 8) * 8
    cfg = CONFIGS.get((op, M > 8), CONFIGS.get((op, None)))
    if cfg is not None:
        R, CH, ST = cfg
    else:
        # CTA shape: aim at ~128..164 CTAs
        R = 1
        while (ntiles % (2 * R) == 0) and S * ntiles // (2 * R) >= 120 and (tph == 0 or tph % (2 * R) == 0) \
                and 2 * R * NC <= 8:
            R *= 2
        CH, ST = 8, 6
    while KT % CH:
        CH //= 2
    return XGemm(ntiles, S, NC, KT, [s * KT * NC for s in range(S)], R=R, CH=CH, ST=ST, MMAX=mmax, tph=tph, mc=mc,
                 out_f32=op == "router")


CONFIGS = {
    ("eh", False): (1, 32, 4), ("eh", True): (1, 32, 3),
    ("qkv", True): (2, 32, 2),                   # M > 16 (TGV structure); M <= 16: generic (R 4, CH 8)
    ("qb", True): (2, 32, 2),
    ("o", False): (1, 16, 6), ("o", True): (2, 32, 2),
    ("router", None): (1, 32, 3),
}


_COMPILED = {}


def compiled(g: XGemm):
    key = (g.ntiles, g.S, g.NC, g.KT, g.kt0s, g.R, g.CH, g.ST, g.MMAX, g.tph, g.out_f32, g.mc)
    if key not in _COMPILED:
        fake = cute.runtime.make_fake_compact_tensor(Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=16)
        st = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        _COMPILED[key] = cute.compile(g, fake, Int64(0), Int64(0), Int32(1), Int64(0), Int64(0), Int32(1), Int64(0),
                                      Int64(0), Int64(0), Int32(1), st, options='--enable-tvm-ffi')
    return _COMPILED[key]
