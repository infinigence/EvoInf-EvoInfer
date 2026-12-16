"""  schedule   FlashMLA's get_mla_metadata split of every row's 32 blocks of 64 seed entries (split_table(): its
             scheduler loop, num_sm_parts = #SMs, 5 blocks of fixed overhead); one CTA per (split, row)
  S          the dual GEMM's two FP32 chains, added once: S = S0 + S1, S0 over the rope dims 0..31 then the latent
             dims [128 t, 128 t + 64) (t = 0..3), S1 over rope 32..63 then [128 t + 64, 128 t + 128), K = 16 per step
  softmax    per 64-entry block: invalid (-1) entries -inf; cur = max(S) * c (c = scale * log2 e); if any row of the
             row's 32-row group has cur - m > 6: m' = max(cur, m), r = exp2(m - m') (else m' = m, r = 1); P =
             exp2(fma(S, c, -m')), BF16 into the PV MMA; l_k = fma(l_k, r, x_k + y_k) per 32-entry half k (x / y
             the even / odd entries' sums in order); O *= r (but in a split's first block); O += P V (16-entry steps)
  epilogue   l = l_0 + l_1 (0 and m = -inf without a valid entry); lse = log2(l) + m; o = O / l (approx reciprocal)
             -> the FP32 partial of the split; AttnCombine merges a row's splits as flash_fwd_mla_combine_kernel:
             w_s = exp2(lse_s - log2(sum_s' exp2(lse_s' - max)) - max), out = bf16(sum_s w_s o_s) in split order
exp2 / log2 / the reciprocal are the fast-math instructions FlashMLA is compiled to (ex2 / lg2 / div .approx.ftz).

    AttnFM   grid (splits, M) x 544: 0..3 softmax (warp qd: queries 16 qd + lane // 4 + 8 (lane % 2), the stage's 16
             entries of parity kp = (lane // 2) % 2), 4..7 correction (O rescale; warp 4 issues PV), 8..15 producers
             (warp q: latent block q and rope chunk q of a 32-entry stage, lane = entry: pool row loads one stage ahead,
             dequantized bf16(e4m3 x bf16(scale)) into the swizzled stage), 16 the S MMA issuer
"""
from __future__ import annotations

import struct

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass._mlir.dialects import cute as _cir
from cutlass._mlir.dialects import cute_nvgpu as _nv

import os as _os

from cutlass.cute.experimental import iket as _iket

from .attn import (BLK, BLOCKS, DESC_HI, DQ4_BF16, FENCE_AFTER, FENCE_BEFORE, KBUF, KEYS, KV_ROW, LBO_K, LBO_V,
                   LDG_NC_B32, LDG_NC_V4, LDG_V4_B32, PACK_BF16X2, QBLOCK, QW, ROPE_OFF, STS_V4, bfind, idesc, sw128,
                   umma)

NST = 4                                         # K ring stages (32 entries each): two whole 64-entry blocks
NSB = 4                                         # S stage buffers (x 2 halves x 32 columns = 256 TMEM columns)
NPS = 2                                         # P slots (one block's two stages)
TOPK, HEADS, LAT = 2048, 64, 512
NBLK = TOPK // 64                               # 32 blocks of 64 entries per row
SMW, CRW, PRW = 0, 4, 8
NPROD = 8
MMAW = PRW + NPROD                              # 16
TMAW = MMAW + 1
RAWP = 656                                      # raw row pitch (bytes): the whole pool row (latent, scales, rope)
GRPB = 2688                                     # one gather4 group's 4 rows (2624 B) at a 128-byte-aligned slot
MATCH_ANY = "match.any.sync.b32 {$w0}, {$r0}, -1;"
FNS = "fns.b32 {$w0}, {$r0}, 0, {$r1};"

G4 = ("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
      "[{$r0}], [{$r1}, {{$r2}, {$r3}, {$r4}, {$r5}, {$r6}}], [{$r7}];")


@cute.jit
def popc32(x: Int32) -> Int32:
    return cute.arch.inline_ptx("popc.b32 {$w0}, {$r0};", write_only_types=[Int32], read_only_args=[x])


@cute.jit
def _tma_desc_addr(atom: cute.CopyAtom) -> Int64:
    """Generic address of a TMA atom's descriptor (a kernel parameter; moe.tma_desc_addr)."""
    ty = _cir.PtrType.get(_nv.TmaDescriptorTiledType.get(), _cir.AddressSpace.generic, 64)
    return _nv.get_tma_desc_addr(ty, _nv.atom_make_exec_tma(atom._trait.value)).toint()
MAX_INIT = -1e30                                # FlashMLA's MAX_INIT_VAL
NEG_INF = float('-inf')
FIXED_OVERHEAD = 5                              # Decode_Sm100_Head64_Impl::get_meta
RAW = 4 * 4 + 1 + 4 + 1
IKET = _os.environ.get('DPC_IKET', '') == 'attn'
DQ_FAST = _os.environ.get('DPC_ATTN_DQFAST', '1') == '1'
DQ4_INT = ("{\n.reg .b32 z, c, p0, p1, m0, m1, v0, v1;\nmov.b32 z, 0;\nmov.b32 c, 0x5D805D80;\n"
           "prmt.b32 p0, {$r0}, z, 0x1404;\nprmt.b32 p1, {$r0}, z, 0x3424;\n"
           "shr.b32 m0, p0, 4;\nshr.b32 m1, p1, 4;\n"
           "and.b32 m0, m0, 0x07F007F0;\nand.b32 m1, m1, 0x07F007F0;\n"
           "lop3.b32 v0, p0, 0x80008000, m0, 0xEA;\nlop3.b32 v1, p1, 0x80008000, m1, 0xEA;\n"
           "mul.rn.bf16x2 v0, v0, c;\nmul.rn.bf16x2 v1, v1, c;\n"
           "mul.rn.bf16x2 {$w0}, v0, {$r1};\nmul.rn.bf16x2 {$w1}, v1, {$r1};\n}")
# bf16(bf16(s) x 2^60) as bf16x2 (bf16(s) exact in f32; x 2^60 exact)
SCALE2 = ("{\n.reg .b16 z, sb, hb;\n.reg .f32 f;\nmov.b16 z, 0;\n"
          "cvt.rn.bf16.f32 sb, {$r0};\nmov.b32 f, {z, sb};\n"
          "mul.rn.f32 f, f, 0f5D800000;\ncvt.rn.bf16.f32 hb, f;\nmov.b32 {$w0}, {hb, hb};\n}")


def _push(name):
    if IKET:
        _iket.range_push(name)


def _pop():
    if IKET:
        _iket.range_pop()
# FlashMLA's dual-GEMM chains of S (K steps of 16 elements: (stage column block, step)): half h -- the rope steps
# 2 h, 2 h + 1 (block 8), then the latent blocks 2 t + h (t = 0 .. 3), 4 steps each
S_CHAIN = [[(BLOCKS - 1, 2 * h), (BLOCKS - 1, 2 * h + 1)] + [(2 * tb + h, ks) for tb in range(4) for ks in range(4)]
           for h in range(2)]


def split_table(M: int, nsm: int):
    """FlashMLA's get_mla_metadata_kernel for M rows of topk 2048 (32 blocks each), num_sm_parts = nsm: every row's
    split block ranges [(b0, b1), ...] in split order."""
    nb = [NBLK] * M
    total = sum(n + FIXED_OVERHEAD for n in nb)
    payload = -(-total // nsm) + FIXED_OVERHEAD
    splits = [[] for _ in range(M)]
    req, blk, nsplit = 0, 0, 0
    for _ in range(nsm):
        begin_req, begin_blk = req, blk
        remain = payload
        while req < M:
            rem_blocks = nb[req] - blk
            if remain >= rem_blocks + FIXED_OVERHEAD:
                remain -= rem_blocks + FIXED_OVERHEAD
                req += 1
                blk = 0
                nsplit = 0
            else:
                if remain - FIXED_OVERHEAD > 0:
                    blk += remain - FIXED_OVERHEAD
                    nsplit += 1
                break
        # the part covers rows begin_req .. req (blocks [begin_blk, ..) of the first, [0, blk) of the last)
        end_req = req if blk > 0 else req - 1
        for r in range(begin_req, min(end_req, M - 1) + 1):
            b0 = begin_blk if r == begin_req else 0
            b1 = blk if (r == req and blk > 0) else nb[r]
            if b1 > b0:
                splits[r].append((b0, b1))
    assert req == M and blk == 0
    for r in range(M):
        assert splits[r] and splits[r][0][0] == 0 and splits[r][-1][1] == NBLK, splits[r]
        for (a0, a1), (c0, _) in zip(splits[r], splits[r][1:]):
            assert a1 == c0
    return splits


# --------------------------------------------------------------------------------------- PTX helpers (FP32, exact)
def _f(text, *args):
    return cute.arch.inline_ptx(text, write_only_types=[Float32], read_only_args=list(args))


@cute.jit
def ex2(x: Float32) -> Float32:
    return _f("ex2.approx.ftz.f32 {$w0}, {$r0};", x)


@cute.jit
def lg2(x: Float32) -> Float32:
    return _f("lg2.approx.ftz.f32 {$w0}, {$r0};", x)


@cute.jit
def rcp(x: Float32) -> Float32:
    """__fdividef(1.0f, x) under --use_fast_math."""
    return _f("div.approx.ftz.f32 {$w0}, 0f3F800000, {$r0};", x)


@cute.jit
def fadd(a: Float32, b: Float32) -> Float32:
    return _f("add.rn.f32 {$w0}, {$r0}, {$r1};", a, b)


@cute.jit
def fsub(a: Float32, b: Float32) -> Float32:
    return _f("sub.rn.f32 {$w0}, {$r0}, {$r1};", a, b)


@cute.jit
def fmul(a: Float32, b: Float32) -> Float32:
    return _f("mul.rn.f32 {$w0}, {$r0}, {$r1};", a, b)


@cute.jit
def ffma(a: Float32, b: Float32, c: Float32) -> Float32:
    return _f("fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};", a, b, c)


@cute.jit
def fmax(a: Float32, b: Float32) -> Float32:
    return _f("max.f32 {$w0}, {$r0}, {$r1};", a, b)


@cute.jit
def fneg(a: Float32) -> Float32:
    return _f("neg.f32 {$w0}, {$r0};", a)


def _bits(x: float) -> int:
    return struct.unpack('<I', struct.pack('<f', x))[0]


def fconst(x: float):
    """FP32(x) as a register (FP immediates must not reach inline-PTX operands)."""
    return cute.arch.inline_ptx("mov.b32 {$w0}, 0x%08X;" % _bits(x), write_only_types=[Float32], read_only_args=[])


BAR_OR = ("{ .reg .pred p, q; setp.ne.s32 p, {$r0}, 0; barrier.cta.red.or.pred q, {$r1}, {$r2}, p; "
          "selp.s32 {$w0}, 1, 0, q; }")


@cute.jit
def bar_or(v: Int32, bid: Int32, nthr: Int32) -> Int32:
    """Named barrier bid over nthr threads that ORs v != 0 over them (every thread gets the result)."""
    return cute.arch.inline_ptx(BAR_OR, write_only_types=[Int32], read_only_args=[v, bid, nthr])


class AttnFM:
    def __init__(self, nsplit: int, bmax: int, scale: float):
        # nsplit: splits per row (the grid's x extent); bmax: the most 64-entry blocks of a split
        self.nsplit, self.bmax = nsplit, bmax
        self.ent = bmax * 64                               # entries per CTA (max)
        self.nwords = self.ent // 32                       # one bitmap word per stage
        self.scale = float(scale)
        self.c2 = float(struct.unpack('<f', struct.pack('<f', self.scale * 1.4426950408889634))[0])
        self.threads = (TMAW + 1) * 32
        self.NQ = HEADS
        self.o_base = 2 * NSB * KEYS                       # S stage buffers [0, 256), O^T [256, 512)
        self.tmem_cols = 512
        self.id_qk = idesc(64, KEYS)
        self.id_pv = idesc(128, self.NQ, a_mn=True)
        need = (NST * KBUF + BLOCKS * QBLOCK + max(1, NPS // 2) * self.NQ * 128 + self.nwords * 4 + NPS * 64 * 4
                + 64 * 4 * 2 + NPS * 4 * 4 + 4 * 4 + 32 * 8 + 4 * 4 + 4 * 4)
        self.smem_bytes = 232448                           # the opt-in maximum (1024-B alignment padding included)
        assert need + 1024 <= self.smem_bytes, need

    @cute.jit
    def __call__(self, qy: cute.Tensor, kv: cute.Tensor, sel: cute.Tensor, tab: cute.Tensor, part: cute.Tensor,
                 stats: cute.Tensor, kv64: cute.Tensor, kv16: cute.Tensor, rows: Int32, stream):
        # kv64 / kv16: the same pool as Int64 / BF16 (656-byte rows = 82 / 328 elements)
        nslot = cute.size(kv64.shape[0]) // 82
        gN = cute.make_tensor(kv64.iterator, cute.make_layout((82, nslot), stride=(1, 82)))
        atom_n, _ = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), gN,
                                                cute.make_layout((82, 1), stride=(1, 82)), (82, 1))
        self.kernel(atom_n, qy, kv, sel, tab, part, stats).launch(
            grid=[self.nsplit, rows, 1], block=[self.threads, 1, 1], smem=self.smem_bytes, stream=stream,
            use_pdl=True, min_blocks_per_mp=1)

    @cute.jit
    def issue_s(self, j, tmem_base, full, s_free, s_full):
        """S(j) = Q . K(j)^T as FlashMLA's two chains (S buffer j % NSB, halves 0 / 1) once stage j's rows landed and
        S(j - NSB) was read out."""
        st = j % NST
        sb = j % NSB
        _push("s_wait_full")
        cute.arch.mbarrier_wait(full + st, (j // NST) % 2)
        _pop()
        # consumer-side proxy fence: the producers' generic-proxy shared stores -> the MMA (async proxy)
        cute.arch.fence_proxy("async.shared", space="cta")
        _push("s_wait_free")
        if j >= NSB:
            cute.arch.mbarrier_wait(s_free + sb, ((j - NSB) // NSB) % 2)
        _pop()
        cute.arch.inline_ptx(FENCE_AFTER)
        tmem = tmem_base[0]
        kdesc = tmem_base[1] + st * (KBUF // 16)
        qdesc = tmem_base[2]
        with cute.arch.elect_one():
            for h in cutlass.range_constexpr(2):
                for n in cutlass.range_constexpr(len(S_CHAIN[h])):
                    bb = S_CHAIN[h][n][0]
                    ks = S_CHAIN[h][n][1]
                    umma(tmem + (2 * sb + h) * KEYS, qdesc + (bb * QBLOCK + ks * 32) // 16,
                         kdesc + (bb * BLK + ks * 32) // 16, Int32(0 if n == 0 else 1), self.id_qk)
            tcgen05.commit(s_full + sb)

    @cute.jit
    def rescale(self, j, fl, tm_ptr, o_done, alpha_s, ld_tiled, ld_thr, st_tiled, st_thr, rOs, s_l):
        """This warp's TMEM lane quadrant of O^T: every 16-query chunk ch with fl[ch] == j scaled by its rows' factors
        (slot j % NPS), after PV(j - 1) completed."""
        jm = j - 1
        cute.arch.mbarrier_wait(o_done + (jm % NPS), (jm // NPS) % 2)
        cute.arch.inline_ptx(FENCE_AFTER)
        ps = j % NPS
        for ch in cutlass.range_constexpr(4):
            if fl[ch] == j:
                for tt in cutlass.range_constexpr(4):
                    tOc = cute.make_tensor(tm_ptr + (self.o_base + tt * self.NQ + ch * 16), s_l)
                    cute.copy(ld_tiled, ld_thr.partition_S(tOc), rOs[tt])
                av = cute.make_rmem_tensor((16,), Float32)
                cute.autovec_copy(cute.make_tensor((alpha_s.iterator + (ps * 64 + ch * 16)).align(16),
                                                   cute.make_layout((16,))), av)
                cute.arch.fence_view_async_tmem_load()
                for tt in cutlass.range_constexpr(4):
                    for i in cutlass.range_constexpr(16):
                        rOs[tt][i] = fmul(rOs[tt][i], av[i])
                    tOc = cute.make_tensor(tm_ptr + (self.o_base + tt * self.NQ + ch * 16), s_l)
                    cute.copy(st_tiled, rOs[tt], st_thr.partition_D(tOc))
        cute.arch.fence_view_async_tmem_store()
        cute.arch.inline_ptx(FENCE_BEFORE)

    @cute.jit
    def prod_slot(self, sel, sbase, nrange, j, kr) -> Int32:
        """Stage j's entry kr of the seed (-1 past the CTA's range)."""
        e = j * Int32(KEYS) + kr
        v = Int32(-1)
        if e < nrange:
            v = sel[sbase + e]
        return v

    @cute.jit
    def prod_load(self, buf, sv: Int32, vbits, j, kr, q, kvb):
        """Issue the loads of stage j's entry kr (seed value sv) for producer warp q into buf (the loads stay in
        flight); an invalid entry loads slot 0's row (its values are replaced by zeros when stored)."""
        ok = ((vbits[j] >> kr) & Int32(1)) != Int32(0)
        slot = (sv if ok else Int32(0)).to(Int64)
        base = kvb + slot * Int64(KV_ROW)
        for c in cutlass.range_constexpr(4):
            w0, w1, w2, w3 = cute.arch.inline_ptx(LDG_NC_V4, write_only_types=[Int32] * 4, read_only_args=[
                base + (q * Int32(64) + Int32(16 * c)).to(Int64)])
            buf[4 * c] = w0
            buf[4 * c + 1] = w1
            buf[4 * c + 2] = w2
            buf[4 * c + 3] = w3
        buf[16] = cute.arch.inline_ptx(LDG_NC_B32, write_only_types=[Int32], read_only_args=[
            base + (Int32(512) + (q // Int32(2)) * Int32(4)).to(Int64)])
        r0, r1, r2, r3 = cute.arch.inline_ptx(LDG_NC_V4, write_only_types=[Int32] * 4, read_only_args=[
            base + (Int32(ROPE_OFF) + q * Int32(16)).to(Int64)])
        buf[17] = r0
        buf[18] = r1
        buf[19] = r2
        buf[20] = r3
        buf[21] = Int32(1) if ok else Int32(0)

    @cute.jit
    def prod_store(self, buf, j, kr, q, kb, empty, full):
        """Stage j: once its ring slot is free, entry kr's latent block q dequantized (bf16(e4m3 x bf16(scale))) and its
        rope chunk q into the swizzled stage (zeros for an invalid entry), a proxy fence, this thread's arrive."""
        st = j % NST
        _push("p_wait_empty")
        if j >= NST:
            cute.arch.mbarrier_wait(empty + st, ((j - NST) // NST) % 2)
        _pop()
        _push("p_store")
        dst0 = kb + st * Int32(KBUF)
        ok = buf[21] != Int32(0)
        zero = Int32(0)
        if cutlass.const_expr(DQ_FAST):
            # an invalid entry: raw words and scale zeroed once (dequant(0) = 0)
            scw = buf[16] if ok else zero
            s2 = cute.arch.inline_ptx(SCALE2, write_only_types=[Int32], read_only_args=[scw.bitcast(Float32)])
            ws = []
            for e in cutlass.range_constexpr(16):
                ws.append(buf[e] if ok else zero)
            ds = []
            for e in cutlass.range_constexpr(16):
                d0, d1 = cute.arch.inline_ptx(DQ4_INT, write_only_types=[Int32, Int32], read_only_args=[ws[e], s2])
                ds.append(d0)
                ds.append(d1)
            for c in cutlass.range_constexpr(4):
                for hh in cutlass.range_constexpr(2):
                    dsw = sw128(kr * Int32(128) + Int32((2 * c + hh) * 16))
                    o = 8 * c + 4 * hh
                    cute.arch.inline_ptx(STS_V4, read_only_args=[dst0 + q * Int32(BLK) + dsw, ds[o], ds[o + 1],
                                                                 ds[o + 2], ds[o + 3]])
        else:
            sc = buf[16].bitcast(Float32)
            for c in cutlass.range_constexpr(4):
                ws = []
                for e in cutlass.range_constexpr(4):
                    ws.append(buf[4 * c + e] if ok else zero)
                ds = []
                for e in cutlass.range_constexpr(4):
                    d0, d1 = cute.arch.inline_ptx(DQ4_BF16, write_only_types=[Int32, Int32], read_only_args=[ws[e], sc])
                    ds.append(d0 if ok else zero)
                    ds.append(d1 if ok else zero)
                for hh in cutlass.range_constexpr(2):
                    dsw = sw128(kr * Int32(128) + Int32((2 * c + hh) * 16))
                    cute.arch.inline_ptx(STS_V4, read_only_args=[dst0 + q * Int32(BLK) + dsw, ds[4 * hh],
                                                                 ds[4 * hh + 1], ds[4 * hh + 2], ds[4 * hh + 3]])
        rs = []
        for e in cutlass.range_constexpr(4):
            rs.append(buf[17 + e] if ok else zero)
        cute.arch.inline_ptx(STS_V4, read_only_args=[
            dst0 + Int32((BLOCKS - 1) * BLK) + sw128(kr * Int32(128) + q * Int32(16)), rs[0], rs[1], rs[2], rs[3]])
        cute.arch.mbarrier_arrive(full + st)
        _pop()

    @cute.jit
    def load_s(self, j, s_all, ldS_tiled, ldS_thr, rS0, rS1, s_full, s_free, lane):
        """S(j) of this thread's 16 entries: wait the stage's S, load both halves, release the buffer, S0 + S1."""
        sb = j % NSB
        _push("sm_wait_s")
        cute.arch.mbarrier_wait(s_full + sb, (j // NSB) % 2)
        _pop()
        cute.copy(ldS_tiled, ldS_thr.partition_S(s_all[(None, (None, 2 * sb))]), rS0)
        cute.copy(ldS_tiled, ldS_thr.partition_S(s_all[(None, (None, 2 * sb + 1))]), rS1)
        cute.arch.fence_view_async_tmem_load()
        cute.arch.inline_ptx(FENCE_BEFORE)
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(s_free + sb)
        vals = []
        for i in cutlass.range_constexpr(16):
            vals.append(fadd(rS0[i], rS1[i]))
        return vals

    @cute.jit
    def store_p(self, j, d, kp, qq, rP, o_done):
        """P(j) = bf16(d) into P slot j % NPS (after PV(j - NPS) released it)."""
        par = j % 2
        ps = j % NPS
        ow = cute.make_rmem_tensor((8,), Int32)
        for k in cutlass.range_constexpr(8):
            snd = d[8 + k] if kp == 0 else d[k]
            rcv = cute.arch.shuffle_sync_bfly(snd, offset=2)
            lo = d[k] if kp == 0 else rcv
            hi = rcv if kp == 0 else d[8 + k]
            ow[k] = cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32], read_only_args=[lo, hi])
        _push("sm_wait_pslot")
        if j >= NPS:
            cute.arch.mbarrier_wait(o_done + ps, ((j - NPS) // NPS) % 2)       # PV(j - NPS): P slot free
        _pop()
        pb0 = rP.iterator.toint() + (ps // 2) * Int32(self.NQ * 128) + qq * Int32(128)      # NPS 2: one buffer
        c0 = par * Int32(4) + kp * Int32(2)                # 16-byte chunk of the row (before the swizzle)
        x7 = qq % Int32(8)
        cute.arch.inline_ptx(STS_V4, read_only_args=[pb0 + ((c0 ^ x7) * Int32(16)), ow[0], ow[1], ow[2], ow[3]])
        cute.arch.inline_ptx(STS_V4, read_only_args=[pb0 + (((c0 + Int32(1)) ^ x7) * Int32(16)), ow[4], ow[5], ow[6],
                                                     ow[7]])

    @cute.kernel
    def kernel(self, atom_n: cute.CopyAtom, qy: cute.Tensor, kv: cute.Tensor, sel: cute.Tensor,
               tab: cute.Tensor, part: cute.Tensor, stats: cute.Tensor):
        t, _, _ = cute.arch.thread_idx()
        s, m, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        smem = cutlass.utils.SmemAllocator()
        rK = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((NST * KBUF,)), byte_alignment=1024)
        rQ = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((BLOCKS * QBLOCK,)), byte_alignment=1024)
        kpos = smem.allocate_tensor(Int32, cute.make_layout((NST * KEYS,)), byte_alignment=16)
        rP = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((max(1, NPS // 2) * self.NQ * 128,)),
                                  byte_alignment=1024)
        vbits = smem.allocate_tensor(Int32, cute.make_layout((self.nwords,)), byte_alignment=16)
        alpha_s = smem.allocate_tensor(Float32, cute.make_layout((NPS * 64,)), byte_alignment=16)
        mst = smem.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)      # lse per query
        fsc = smem.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)      # 1 / l per query
        flags = smem.allocate_tensor(Int32, cute.make_layout((NPS * 4,)), byte_alignment=16)
        rq_stage = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        bars = smem.allocate_tensor(cutlass.Int64, cute.make_layout((32,)), byte_alignment=8)
        tmem_base = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        rng = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        full = bars.iterator                 # [NST]: the stage's rows landed (256 producer threads)
        empty = bars.iterator + NST          # [NST]: PV of the stage done
        s_full = bars.iterator + 2 * NST     # [NSB]
        s_free = s_full + NSB                # [NSB]: S buffer read out by the 4 softmax warps
        o_done = s_free + NSB                # [NPS]: PV(j) done (j % NPS)
        p_full = o_done + NPS                # [NPS]: P(j), its factors and flags stored (the 4 softmax warps)
        rq = p_full + NPS                    # rescale request (warp 4 -> correction warps 5 .. 7), one outstanding
        cr_done = rq + 1                     # the request's rescale done (correction warps 5 .. 7)
        raw_full = cr_done + 1               # [NST]: stage j's raw rows gathered (TMA tx)

        # this CTA's block range of row m (the schedule table, a constant of the plan: no producer)
        b0 = tab[(m * Int32(self.nsplit) + s) * Int32(2)]
        b1 = tab[(m * Int32(self.nsplit) + s) * Int32(2) + Int32(1)]
        e0 = b0 * Int32(64)
        nrange = (b1 - b0) * Int32(64)
        if t == 0:
            for i in cutlass.range_constexpr(NST):
                cute.arch.mbarrier_init(full + i, NPROD * 32)
                cute.arch.mbarrier_init(raw_full + i, 1)
                cute.arch.mbarrier_init(empty + i, 1)
            for i in cutlass.range_constexpr(NSB):
                cute.arch.mbarrier_init(s_full + i, 1)
                cute.arch.mbarrier_init(s_free + i, 4)
            for i in cutlass.range_constexpr(NPS):
                cute.arch.mbarrier_init(o_done + i, 1)
                cute.arch.mbarrier_init(p_full + i, 4)
            cute.arch.mbarrier_init(rq, 1)
            cute.arch.mbarrier_init(cr_done, 3)
            tmem_base[1] = ((rK.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
            tmem_base[2] = ((rQ.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
            tmem_base[3] = ((rP.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
        if t < NPS * 4:
            flags[t] = Int32(-1)
        cute.arch.mbarrier_init_fence()
        if warp == MMAW:
            cute.arch.alloc_tmem(self.tmem_cols, tmem_base.iterator)
            cute.arch.relinquish_tmem_alloc_permit()

        # ---- the CTA's valid-entry bitmap (the seed is a graph input: no producer, read before the PDL wait):
        # FlashMLA attends every entry != -1
        sbase = m * Int32(TOPK) + e0
        for i in cutlass.range_constexpr((self.ent + self.threads - 1) // self.threads):
            e = t + i * self.threads                       # whole warps per 32-entry word (threads % 32 == 0)
            if e < self.ent:
                v = Int32(-1)
                if e < nrange:
                    v = sel[sbase + e]
                ok = v != Int32(-1)
                bits = cute.arch.vote_ballot_sync(ok)
                if lane == 0:
                    vbits[e // 32] = bits
        cute.arch.barrier()
        # the last valid entry (ballots over the <= 16 words): blocks after it are FlashMLA no-ops (every entry -inf)
        w_lo = Int32(0)
        if lane < Int32(self.nwords):
            w_lo = vbits[lane]
        nz_lo = cute.arch.vote_ballot_sync(w_lo != Int32(0))
        lw = bfind(nz_lo)                                  # -1: no valid entry
        lsrc = cute.arch.shuffle_sync(w_lo, lw & Int32(31))
        lastv = lw * Int32(32) + bfind(lsrc) if lw >= Int32(0) else Int32(-1)
        nblk = (lastv + Int32(64)) // Int32(64)            # 64-entry blocks up to the last valid entry (0 if none)
        nsub = nblk * Int32(2)

        if warp == TMAW:
            # ================================================================ TMA: the stages' distinct pool rows
            kb = rK.iterator.toint()
            desc_n = _tma_desc_addr(atom_n)
            kp = kpos.iterator.toint()
            sv = self.prod_slot(sel, sbase, nrange, Int32(0), lane)
            for j in cutlass.range(nsub, unroll=1):
                st = j % NST
                sv_nx = self.prod_slot(sel, sbase, nrange, j + Int32(1), lane)
                ok = ((vbits[j] >> lane) & Int32(1)) != Int32(0)
                crd = sv if ok else Int32(-1)
                peers = cute.arch.inline_ptx(MATCH_ANY, write_only_types=[Int32], read_only_args=[crd])
                lead = bfind(peers & (Int32(0) - peers))   # the lowest lane with the same slot
                lmask = cute.arch.vote_ballot_sync(ok & (lead == lane))
                nd = popc32(lmask)
                pos = popc32(lmask & ((Int32(1) << lead) - Int32(1))) if ok else Int32(-1)
                # lane i: the i-th distinct slot (-1 past nd: an out-of-bounds row, zero-filled and counted)
                src = cute.arch.inline_ptx(FNS, write_only_types=[Int32], read_only_args=[lmask, lane + Int32(1)])
                cc = cute.arch.shuffle_sync(crd, src & Int32(31))
                if lane >= nd:
                    cc = Int32(-1)
                lq = (lane & Int32(7)) * Int32(4)
                c0 = cute.arch.shuffle_sync(cc, lq)
                c1 = cute.arch.shuffle_sync(cc, lq + Int32(1))
                c2 = cute.arch.shuffle_sync(cc, lq + Int32(2))
                c3 = cute.arch.shuffle_sync(cc, lq + Int32(3))
                ng = (nd + Int32(3)) >> 2
                _push("t_wait_empty")
                if j >= NST:
                    cute.arch.mbarrier_wait(empty + st, ((j - NST) // NST) % 2)
                _pop()
                cute.arch.inline_ptx("st.shared.b32 [{$r0}], {$r1};",
                                     read_only_args=[kp + (st * Int32(KEYS) + lane) * Int32(4), pos])
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(raw_full + st, ng * Int32(4 * RAWP))
                cute.arch.sync_warp()
                if lane < ng:
                    sb_ = kb + st * Int32(KBUF)
                    cute.arch.inline_ptx(G4, read_only_args=[sb_ + lane * Int32(GRPB), desc_n, Int32(0), c0, c1,
                                                             c2, c3, (raw_full + st).toint()])
                sv = sv_nx
        elif warp >= PRW and warp < MMAW:
            # ================================================================ producers: dequantize in place
            kb = rK.iterator.toint()
            tq = (warp - Int32(PRW)) * Int32(32) + lane
            tok = tq >> 3                                  # 8 threads per key
            i8 = tq & Int32(7)
            for j in cutlass.range(nsub, unroll=1):
                st = j % NST
                sb_ = kb + st * Int32(KBUF)
                _push("p_wait_raw")
                cute.arch.mbarrier_wait(raw_full + st, (j // NST) % 2)
                _pop()
                _push("p_store")
                p = kpos[st * Int32(KEYS) + tok]
                okk = p >= Int32(0)
                pp = p if okk else Int32(0)
                rb = sb_ + (pp >> 2) * Int32(GRPB) + (pp & Int32(3)) * Int32(RAWP)
                raws = []
                for c in cutlass.range_constexpr(8):
                    w0, w1 = cute.arch.inline_ptx("ld.shared.v2.b32 {{$w0}, {$w1}}, [{$r0}];",
                                                  write_only_types=[Int32, Int32],
                                                  read_only_args=[rb + Int32(c * 64) + i8 * Int32(8)])
                    raws.append((w0, w1))
                sc0, sc1, sc2, sc3 = cute.arch.inline_ptx("ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                                          write_only_types=[Int32] * 4,
                                                          read_only_args=[rb + Int32(512)])
                r0, r1, r2, r3 = cute.arch.inline_ptx("ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                                      write_only_types=[Int32] * 4,
                                                      read_only_args=[rb + Int32(ROPE_OFF) + i8 * Int32(16)])
                # every producer thread holds its raw bytes: the stage's lower half may be overwritten
                cute.arch.barrier(barrier_id=5, number_of_threads=NPROD * 32)
                zero = Int32(0)
                scs = [sc0 if okk else zero, sc1 if okk else zero, sc2 if okk else zero, sc3 if okk else zero]
                s2s = [cute.arch.inline_ptx(SCALE2, write_only_types=[Int32], read_only_args=[x.bitcast(Float32)])
                       for x in scs]
                for c in cutlass.range_constexpr(8):
                    d0, d1 = cute.arch.inline_ptx(DQ4_INT, write_only_types=[Int32, Int32],
                                                  read_only_args=[raws[c][0] if okk else zero, s2s[c // 2]])
                    d2, d3 = cute.arch.inline_ptx(DQ4_INT, write_only_types=[Int32, Int32],
                                                  read_only_args=[raws[c][1] if okk else zero, s2s[c // 2]])
                    cute.arch.inline_ptx(STS_V4, read_only_args=[sb_ + Int32(c * BLK) + sw128(tok * Int32(128)
                                                                                                + i8 * Int32(16)),
                                                                 d0, d1, d2, d3])
                cute.arch.inline_ptx(STS_V4, read_only_args=[sb_ + Int32((BLOCKS - 1) * BLK)
                                                             + sw128(tok * Int32(128) + i8 * Int32(16)),
                                                             r0 if okk else zero, r1 if okk else zero,
                                                             r2 if okk else zero, r3 if okk else zero])
                cute.arch.mbarrier_arrive(full + st)
                _pop()
        elif warp == MMAW:
            # ================================================================ S issuer, NSB stages ahead (PV: warp 4)
            cute.arch.barrier(barrier_id=2, number_of_threads=32 * 9)       # Q staged by warps 0 .. 7
            for j in cutlass.range(nsub, unroll=1):
                self.issue_s(j, tmem_base, full, s_free, s_full)
        else:
            # ================================================================ softmax (0 .. 3) / correction (4 .. 7)
            qd = warp % 4
            # ---- the query tile (the kc GEMM's output: after the PDL wait), every load first (one round trip)
            _push("q_wait")
            cute.arch.griddepcontrol_wait()
            _pop()
            _push("q_load")
            cute.arch.griddepcontrol_launch_dependents()
            qb = qy.iterator.toint() + (m * Int32(HEADS * QW)).to(Int64) * Int64(2)
            NCHQ = HEADS * (QW // 8)                               # 4608 chunks
            vals = []
            for u in cutlass.range_constexpr(NCHQ // 256):
                f = t + Int32(256 * u)
                vals.append(cute.arch.inline_ptx(LDG_V4_B32, write_only_types=[Int32] * 4,
                                                 read_only_args=[qb + (f * Int32(16)).to(Int64)]))
            rqb = rQ.iterator.toint()
            for u in cutlass.range_constexpr(NCHQ // 256):
                f = t + Int32(256 * u)
                h = f // Int32(QW // 8)
                c = f - h * Int32(QW // 8)
                off = sw128((c // Int32(8)) * Int32(QBLOCK) + h * Int32(128) + (c % Int32(8)) * Int32(16))
                w0, w1, w2, w3 = vals[u]
                cute.arch.inline_ptx(STS_V4, read_only_args=[rqb + off, w0, w1, w2, w3])
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(barrier_id=2, number_of_threads=32 * 9)      # releases the MMA warp; c2s visible
            _pop()
            tm_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_base.iterator)
            # O^T as 32x32b, 16 columns (one 16-query chunk of one latent tile)
            ld16 = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)), Float32)
            s_l = cute.make_layout((128, 16), stride=(65536, 1))
            tO0 = cute.make_tensor(tm_ptr + self.o_base, s_l)
            ld_tiled = tcgen05.make_tmem_copy(ld16, tO0)
            ld_thr = ld_tiled.get_slice(t % 128)
            rO = cute.make_fragment_like(ld_thr.partition_D(cute.make_identity_tensor((128, 16))), Float32)
            st16 = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), Float32)
            st_tiled = tcgen05.make_tmem_copy(st16, tO0)
            st_thr = st_tiled.get_slice(t % 128)
            qq = qd * 16 + lane // 4 + 8 * (lane % 2)
            kp = (lane // 2) % 2
            if warp < CRW:
                # ============================================================ softmax warp qd (FlashMLA's arithmetic)
                c2 = fconst(self.c2)                               # FlashMLA's sm_scale * LOG_2_E in FP32
                ldS = cute.make_copy_atom(tcgen05.copy.Ld16x64bOp(tcgen05.copy.Repetition(16)), Float32)
                sS_l = cute.make_layout((128, KEYS), stride=(65536, 1))
                ldS_tiled = tcgen05.make_tmem_copy(ldS, cute.make_tensor(tm_ptr, sS_l))
                ldS_thr = ldS_tiled.get_slice(t % 128)
                rS0 = cute.make_fragment_like(ldS_thr.partition_D(cute.make_identity_tensor((128, KEYS))), Float32)
                rS1 = cute.make_fragment_like(rS0)
                s_all = cute.make_tensor(tm_ptr, cute.make_layout((128, (KEYS, 2 * NSB)), stride=(65536, (1, KEYS))))
                ninf = fconst(NEG_INF)
                one = fconst(1.0)
                zero = fconst(0.0)
                mi = fconst(MAX_INIT)
                real_mi = ninf
                li0 = zero
                li1 = zero
                gbar = Int32(3) + qd // Int32(2)                  # the 32-row group's barrier (warps 0-1 / 2-3)
                for b in cutlass.range(nblk, unroll=1):
                    j0 = b * Int32(2)
                    j1 = j0 + Int32(1)
                    sa = self.load_s(j0, s_all, ldS_tiled, ldS_thr, rS0, rS1, s_full, s_free, lane)
                    sb_ = self.load_s(j1, s_all, ldS_tiled, ldS_thr, rS0, rS1, s_full, s_free, lane)
                    # entries 64 b + 32 h + 2 i + kp: bit 2 i + kp of word j0 / j1; invalid -> -inf
                    wa = vbits[j0] >> kp
                    wb = vbits[j1] >> kp
                    for i in cutlass.range_constexpr(16):
                        sa[i] = sa[i] if ((wa >> (2 * i)) & 1) != 0 else ninf
                        sb_[i] = sb_[i] if ((wb >> (2 * i)) & 1) != 0 else ninf
                    tr = []
                    for i in cutlass.range_constexpr(16):
                        tr.append(fmax(sa[i], sb_[i]))
                    for lv in cutlass.range_constexpr(4):
                        tr = [fmax(tr[2 * i], tr[2 * i + 1]) for i in range(len(tr) // 2)]
                    mx = fmax(tr[0], cute.arch.shuffle_sync_bfly(tr[0], offset=2))
                    cur = fmul(mx, c2)
                    pred = Int32(1) if fsub(cur, mi) > Float32(6.0) else Int32(0)
                    should = bar_or(pred, gbar, Int32(64))
                    new_max = mi
                    sfo = one
                    if should != Int32(0):
                        new_max = fmax(cur, mi)
                        sfo = ex2(fsub(mi, new_max))
                    mi = new_max
                    real_mi = fmax(real_mi, cur)
                    nm = fneg(new_max)
                    da = []
                    db = []
                    for i in cutlass.range_constexpr(16):
                        da.append(ex2(ffma(sa[i], c2, nm)))
                        db.append(ex2(ffma(sb_[i], c2, nm)))
                    xa = fadd(zero, da[0])
                    xb = fadd(zero, db[0])
                    for i in cutlass.range_constexpr(1, 16):
                        xa = fadd(xa, da[i])
                        xb = fadd(xb, db[i])
                    xya = fadd(xa, cute.arch.shuffle_sync_bfly(xa, offset=2))
                    xyb = fadd(xb, cute.arch.shuffle_sync_bfly(xb, offset=2))
                    li0 = ffma(li0, sfo, xya)
                    li1 = ffma(li1, sfo, xyb)
                    self.store_p(j0, da, kp, qq, rP, o_done)
                    ps0 = j0 % NPS
                    if kp == 0:
                        alpha_s[ps0 * 64 + qq] = sfo
                    if lane == 0:
                        if (should != Int32(0)) & (b > Int32(0)):
                            flags[ps0 * 4 + qd] = j0               # chunk qd rescales before PV(j0)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(p_full + ps0)
                    self.store_p(j1, db, kp, qq, rP, o_done)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(p_full + (j1 % NPS))
                li = fadd(li0, li1)
                if real_mi == ninf:
                    li = zero
                    mi = ninf
                lse = fadd(lg2(li), mi)
                osc = zero
                if li != zero:
                    osc = rcp(li)
                if kp == 0:
                    mst[qq] = lse
                    fsc[qq] = osc
            else:
                # ============================================================ correction warps 4 + qd
                rOs = [cute.make_fragment_like(rO) for _ in range(4)]
                if warp == CRW:
                    nreq = Int32(0)
                    for j in cutlass.range(nsub, unroll=1):
                        st = j % NST
                        ps = j % NPS
                        _push("c_wait_p")
                        cute.arch.mbarrier_wait(p_full + ps, (j // NPS) % 2)
                        _pop()
                        if j >= 1:
                            fl = cute.make_rmem_tensor((4,), Int32)
                            cute.autovec_copy(cute.make_tensor((flags.iterator + ps * 4).align(16),
                                                               cute.make_layout((4,))), fl)
                            if (fl[0] == j) | (fl[1] == j) | (fl[2] == j) | (fl[3] == j):
                                if lane == 0:
                                    rq_stage[nreq % 2] = j
                                    cute.arch.mbarrier_arrive(rq)
                                self.rescale(j, fl, tm_ptr, o_done, alpha_s, ld_tiled, ld_thr, st_tiled, st_thr, rOs, s_l)
                                cute.arch.mbarrier_wait(cr_done, nreq % 2)
                                nreq = nreq + 1
                        cute.arch.inline_ptx(FENCE_AFTER)
                        vdesc = (tmem_base[1] - Int32(LBO_K) + Int32(LBO_V)) + st * (KBUF // 16)
                        pdesc = tmem_base[3] + (ps // 2) * Int32(self.NQ * 128 // 16) + (ps % 2) * Int32(64 // 16)
                        tmem = tmem_base[0]
                        acc0 = Int32(1) if j > 0 else Int32(0)
                        with cute.arch.elect_one():
                            for tt in cutlass.range_constexpr(4):
                                for ks in cutlass.range_constexpr(KEYS // 16):
                                    # V^T tile tt: blocks 2 tt, 2 tt + 1 (LBO), entries 16 ks .. + 15
                                    umma(tmem + (self.o_base + tt * self.NQ),
                                         vdesc + (2 * tt * BLK + ks * 16 * 128) // 16,
                                         pdesc + (ks * 32) // 16, acc0 if ks == 0 else Int32(1), self.id_pv)
                            tcgen05.commit(empty + st)
                            tcgen05.commit(o_done + ps)
                    if lane == 0:                              # warps 5 .. 7: stop
                        rq_stage[nreq % 2] = Int32(-1)
                        cute.arch.mbarrier_arrive(rq)
                else:
                    k = Int32(0)
                    jr = Int32(0)
                    while jr >= Int32(0):
                        cute.arch.mbarrier_wait(rq, k % 2)
                        jr = rq_stage[k % 2]
                        if jr >= Int32(0):
                            fl = cute.make_rmem_tensor((4,), Int32)
                            cute.autovec_copy(cute.make_tensor((flags.iterator + (jr % NPS) * 4).align(16),
                                                               cute.make_layout((4,))), fl)
                            self.rescale(jr, fl, tm_ptr, o_done, alpha_s, ld_tiled, ld_thr, st_tiled, st_thr, rOs, s_l)
                            cute.arch.sync_warp()
                            if lane == 0:
                                cute.arch.mbarrier_arrive(cr_done)
                        k = k + 1

            # ---- epilogue (warps 0 .. 7): o = O^T / l -> the FP32 partial of the split; lse -> stats
            _push("epilogue")
            cute.arch.barrier(barrier_id=1, number_of_threads=256)        # mst / fsc visible
            if nsub > 0:
                cute.arch.mbarrier_wait(o_done + ((nsub - 1) % NPS), ((nsub - 1) // NPS) % 2)
                cute.arch.inline_ptx(FENCE_AFTER)
            prow = (m * Int32(self.nsplit) + s) * Int32(HEADS)
            pbase = part.iterator.toint()
            zf = fconst(0.0)
            for tq in cutlass.range_constexpr(2):
                tt = (warp // 4) * 2 + tq
                d = tt * 128 + qd * 32 + lane
                for ch in cutlass.range_constexpr(4):
                    if nsub > 0:
                        tOc = cute.make_tensor(tm_ptr + (self.o_base + tt * self.NQ + ch * 16), s_l)
                        cute.copy(ld_tiled, ld_thr.partition_S(tOc), rO)
                    fv = cute.make_rmem_tensor((16,), Float32)
                    cute.autovec_copy(cute.make_tensor((fsc.iterator + ch * 16).align(16), cute.make_layout((16,))),
                                      fv)
                    if nsub > 0:
                        cute.arch.fence_view_async_tmem_load()
                    for i in cutlass.range_constexpr(16):
                        qv = ch * 16 + i
                        ov = zf
                        if nsub > 0:
                            ov = fmul(rO[i], fv[i])
                        cute.arch.inline_ptx("st.global.f32 [{$r0}], {$r1};", read_only_args=[
                            pbase + ((prow + Int32(qv)) * Int32(LAT) + d).to(Int64) * Int64(4), ov])
            if t < 64:
                stats[prow + t] = mst[t]
            _pop()
        cute.arch.barrier()                                    # every partial / stats store of this CTA issued
        if warp == MMAW:
            tm_ptr2 = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_base.iterator)
            cute.arch.dealloc_tmem(tm_ptr2, self.tmem_cols)


class AttnCombine:
    """flash_fwd_mla_combine_kernel's arithmetic (MAX_SPLITS 160: num_sm_parts > 128): per head, the splits' lse max /
    sum of exp2(lse - max) by xor butterflies (lane = split; empty lanes -inf), w_s = exp2(lse_s - (log2(sum) + max));
    out[m, h, e] = bf16(sum_s fma(w_s, o_s[e], acc)) in split order. grid (M, 64 heads) x 128: every warp computes the
    head's weights (lane s holds w_s, shuffled to every thread), thread t combines elements 4 t .. 4 t + 3 -- all of
    its splits' loads issued before the first FMA."""

    def __init__(self, nsplit: int, cap: int = 0):
        assert nsplit <= 32
        self.nsplit = nsplit
        self.smem = (233472 // cap - 2048) // 1024 * 1024 if cap > 0 else 0
        self.smem = min(self.smem, 232448 - 2048)

    @cute.jit
    def __call__(self, part: cute.Tensor, stats: cute.Tensor, tab: cute.Tensor, out: cute.Tensor, rows: Int32, stream):
        self.kernel(part, stats, tab, out).launch(grid=[rows, HEADS, 1], block=[128, 1, 1], stream=stream,
                                                  use_pdl=True, smem=self.smem)

    @cute.kernel
    def kernel(self, part: cute.Tensor, stats: cute.Tensor, tab: cute.Tensor, out: cute.Tensor):
        t, _, _ = cute.arch.thread_idx()
        m, h, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        NS = self.nsplit
        # every split of the table is non-empty (split_table: uniform per M)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        ninf = fconst(NEG_INF)
        pinf = fconst(float('inf'))
        zero = fconst(0.0)
        prow = m * Int32(NS) * Int32(HEADS)
        pbase = part.iterator.toint()
        e4 = t * Int32(4)
        # the partials first (independent loads), then the weights
        ds = []
        for sp in cutlass.range_constexpr(NS):
            ds.append(cute.arch.inline_ptx(
                "ld.global.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];", write_only_types=[Float32] * 4,
                read_only_args=[pbase + ((prow + Int32(sp * HEADS) + h) * Int32(LAT) + e4).to(Int64) * Int64(4)]))
        lse = ninf
        if lane < Int32(NS):
            lse = stats[prow + lane * Int32(HEADS) + h]
        mx = lse
        for d in cutlass.range_constexpr(5):
            mx = fmax(mx, cute.arch.shuffle_sync_bfly(mx, offset=16 >> d))
        if mx == ninf:
            mx = zero
        ssum = ex2(fsub(lse, mx))
        for d in cutlass.range_constexpr(5):
            ssum = fadd(ssum, cute.arch.shuffle_sync_bfly(ssum, offset=16 >> d))
        glob = pinf
        if ssum != zero:
            glob = fadd(lg2(ssum), mx)
        wl = ex2(fsub(lse, glob))
        a0 = zero
        a1 = zero
        a2 = zero
        a3 = zero
        for sp in cutlass.range_constexpr(NS):
            wv = cute.arch.shuffle_sync(wl, sp)
            a0 = ffma(wv, ds[sp][0], a0)
            a1 = ffma(wv, ds[sp][1], a1)
            a2 = ffma(wv, ds[sp][2], a2)
            a3 = ffma(wv, ds[sp][3], a3)
        w0 = cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32], read_only_args=[a0, a1])
        w1 = cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32], read_only_args=[a2, a3])
        cute.arch.inline_ptx("st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[
            out.iterator.toint() + ((m * Int32(HEADS) + h) * Int32(LAT) + e4).to(Int64) * Int64(2), w0, w1])
