"""SIMT kernels around the projections: the latent norms + the pool row write, and the KV preparation for the FP8
attention.
"""
from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Float8E4M3FN, Int32, Int64

KV_ROW = 656                                    # the pool row: 512 e4m3 + 4 fp32 scales + 64 bf16
SH_ROW = 512                                    # the shadow row: 512 e4m3 (the latent at the layer scale)
# SHADOW16 (set by kernel.py before compiling, the BF16 attention dp4_attn16): the shadow row is the latent dequantized
# to BF16 the way FlashMLA does it, bf16(e4m3 * bf16(tile scale)), SH_ROW16 bytes
SHADOW16 = False
SH_ROW16 = 1024


def sh_row():
    return SH_ROW16 if SHADOW16 else SH_ROW
FP8_MAX = 448.0
# four FP32 -> one word of four E4M3 bytes (byte i = value i), saturating
PACK4_E4M3 = ("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0};\n"
              "cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2};\nmov.b32 {$w0}, {lo, hi};\n}")
# one word of two E4M3 bytes (the low 16 bits) -> two FP32 (exact)
UNPACK2_E4M3 = ("{\n.reg .b16 lo, hi;\n.reg .b32 h2;\nmov.b32 {lo, hi}, {$r0};\n"
                "cvt.rn.f16x2.e4m3x2 h2, lo;\nmov.b32 {lo, hi}, h2;\ncvt.f32.f16 {$w0}, lo;\ncvt.f32.f16 {$w1}, hi;\n}")
PACK_BF16X2 = "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};"        # lo half = $r0
# one word of four E4M3 bytes x an FP32 tile scale -> two words of BF16 pairs: FlashMLA's (sm100 V3.2 sparse decode)
# dequantization bf16(e4m3 * bf16(scale)): the scale rounded to BF16 first, then the product (exact in FP32: 4 x 8
# significant bits) rounded to BF16 -- the same bits as its BF16 multiply
DQ4_BF16 = ("{\n.reg .b16 b0, b1, h0, h1, h2, h3, sb, z;\n.reg .b32 p0, p1;\n.reg .f32 f0, f1, f2, f3, sc;\n"
            "mov.b16 z, 0;\ncvt.rn.bf16.f32 sb, {$r1};\nmov.b32 sc, {z, sb};\n"
            "mov.b32 {b0, b1}, {$r0};\ncvt.rn.f16x2.e4m3x2 p0, b0;\ncvt.rn.f16x2.e4m3x2 p1, b1;\n"
            "mov.b32 {h0, h1}, p0;\nmov.b32 {h2, h3}, p1;\n"
            "cvt.f32.f16 f0, h0;\ncvt.f32.f16 f1, h1;\ncvt.f32.f16 f2, h2;\ncvt.f32.f16 f3, h3;\n"
            "mul.rn.f32 f0, f0, sc;\nmul.rn.f32 f1, f1, sc;\nmul.rn.f32 f2, f2, sc;\nmul.rn.f32 f3, f3, sc;\n"
            "cvt.rn.bf16x2.f32 {$w0}, f1, f0;\ncvt.rn.bf16x2.f32 {$w1}, f3, f2;\n}")
ATOM_EXCH = "atom.relaxed.gpu.global.exch.b32 {$w0}, [{$r0}], {$r1};"
POLICY_EVICT_LAST = "createpolicy.fractional.L2::evict_last.b64 {$w0}, 1.0;"
POLICY_EVICT_NORMAL = "createpolicy.fractional.L2::evict_normal.b64 {$w0}, 1.0;"
SHADOW_EVICT_LAST = True                        # the attention re-reads the shadow rows (development knob: DP4_SHADOW_EL=0)
POLICY_EVICT_FIRST = "createpolicy.fractional.L2::evict_first.b64 {$w0}, 1.0;"
LD_V4_HINT = "ld.global.L2::cache_hint.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}], {$r1};"
ST_V4_HINT = "st.global.L2::cache_hint.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}}, {$r5};"


def fake_flat(dtype, n=None, align=16):
    n = cute.sym_int() if n is None else n
    return cute.runtime.make_fake_compact_tensor(dtype, (n,), stride_order=(0,), assumed_align=align)


def compile_obj(obj, *fakes):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(obj, *fakes, stream, options='--enable-tvm-ffi')


@cute.jit
def _f32_bits(x: Float32) -> Int32:
    return cute.arch.inline_ptx("mov.b32 {$w0}, {$r0};", write_only_types=[Int32], read_only_args=[x])


# ---------------------------------------------------------------------------------------------------- LatentNorms
class LatentNorms:
    def __init__(self, eps: float, q_lora: int = 2048, kv_lora: int = 512, rope: int = 64):
        assert q_lora == 256 * 8 and kv_lora == 64 * 8 and rope == 64
        self.eps, self.q_lora, self.kv_lora, self.rope = float(eps), q_lora, kv_lora, rope
        self.width = q_lora + kv_lora + rope

    @cute.jit
    def __call__(self, u: cute.Tensor, qn: cute.Tensor, kn: cute.Tensor, cs: cute.Tensor, pos: cute.Tensor,
                 loc: cute.Tensor, ql: cute.Tensor, kv: cute.Tensor, shadow: cute.Tensor, inv_sigma: Float32,
                 rows: Int32, epoch: cute.Tensor, stream):
        self.kernel(u, qn, kn, cs, pos, loc, ql, kv, shadow, inv_sigma, epoch).launch(
            grid=[rows, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, u: cute.Tensor, qn: cute.Tensor, kn: cute.Tensor, cs: cute.Tensor, pos: cute.Tensor,
               loc: cute.Tensor, ql: cute.Tensor, kv: cute.Tensor, shadow: cute.Tensor, inv_sigma: Float32,
               epoch: cute.Tensor):
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        buf_q = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        buf_k = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        is_k = t < 64
        tk = t if is_k else (t & 63)
        jr = (t - 64) & 31                                   # rope pair of threads 64 .. 95
        # norm weights, the row's slot / position and its cos / sin have no producer in this chain: before the wait
        wqv = cute.make_rmem_tensor((8,), BFloat16)
        cute.autovec_copy(cute.make_tensor((qn.iterator + t * 8).align(16), cute.make_layout((8,))), wqv)
        wkv = cute.make_rmem_tensor((8,), BFloat16)
        cute.autovec_copy(cute.make_tensor((kn.iterator + tk * 8).align(16), cute.make_layout((8,))), wkv)
        slot = loc[m].to(Int64)
        p = pos[m].to(Int32)
        cosv = cs[p * self.rope + jr]
        sinv = cs[p * self.rope + self.rope // 2 + jr]
        cute.arch.griddepcontrol_wait()
        # Replay-time layer phase, independent of the KV dedup epoch in word 0.
        # QKV's dependency wait orders the previous call's reduce-scatter; every
        # phase consumer is downstream of this complete grid. No extra launch.
        if (m == 0) & (t == 0):
            epoch[1] = epoch[1] ^ Int32(1)
        cute.arch.griddepcontrol_launch_dependents()
        ubase = m * self.width
        zero8 = cute.make_rmem_tensor((8,), Float32)
        zero8.fill(0.0)
        xq32 = cute.make_rmem_tensor((8,), Float32)
        uq = cute.make_tensor((u.iterator + (ubase + t * 8)).align(32), cute.make_layout((8,)))
        cute.autovec_copy(uq, xq32)
        xk32 = cute.make_rmem_tensor((8,), Float32)
        uk = cute.make_tensor((u.iterator + (ubase + self.q_lora + tk * 8)).align(32), cute.make_layout((8,)))
        cute.autovec_copy(uk, xk32)
        ur = cute.make_tensor((u.iterator + (ubase + self.q_lora + self.kv_lora + 2 * jr)).align(8),
                              cute.make_layout((2,)))
        xr32 = cute.make_rmem_tensor((2,), Float32)
        cute.autovec_copy(ur, xr32)
        xq = cute.make_rmem_tensor((8,), BFloat16)
        sq = Float32(0.0)
        for c in cutlass.range_constexpr(8):
            xq[c] = xq32[c].to(BFloat16)
            v = xq[c].to(Float32)
            sq = sq + v * v
        xk = cute.make_rmem_tensor((8,), BFloat16)
        for c in cutlass.range_constexpr(8):
            xk[c] = xk32[c].to(BFloat16)
        cute.autovec_copy(zero8, uq)                         # re-arm u for the next call's split-K reds
        if is_k:
            cute.autovec_copy(zero8, uk)
        sk = Float32(0.0)
        for c in cutlass.range_constexpr(8):
            v = xk[c].to(Float32)
            sk = sk + v * v
        sk = sk if is_k else Float32(0.0)
        wq = cute.arch.warp_reduction(sq, operator.add)
        wk = cute.arch.warp_reduction(sk, operator.add)
        if lane == 0:
            buf_q[warp] = wq
            buf_k[warp] = wk
        cute.arch.barrier()
        totq = Float32(0.0)
        for w in cutlass.range_constexpr(8):
            totq = totq + buf_q[w]
        totk = buf_k[0] + buf_k[1]
        rq = cute.math.rsqrt(totq / Float32(float(self.q_lora)) + Float32(self.eps))
        rk = cute.math.rsqrt(totk / Float32(float(self.kv_lora)) + Float32(self.eps))
        yq = cute.make_rmem_tensor((8,), BFloat16)
        for c in cutlass.range_constexpr(8):
            yq[c] = ((xq[c].to(Float32) * rq) * wqv[c].to(Float32)).to(BFloat16)
        cute.autovec_copy(yq, cute.make_tensor((ql.iterator + (m * self.q_lora + t * 8)).align(16),
                                               cute.make_layout((8,))))
        rowb = slot * Int64(KV_ROW)                          # byte offset of the pool row (64-bit: pools > 2 GB)
        kvb = kv.iterator
        write = slot != Int64(0)                             # slot 0: SGLang's reserved padding slot, never written
        # ---- k latent: bf16 rmsnorm output, then the 128-tile quantization (threads 16 t' .. 16 t' + 15: tile t')
        yk = cute.make_rmem_tensor((8,), Float32)
        amax = Float32(0.0)
        for c in cutlass.range_constexpr(8):
            yk[c] = ((xk[c].to(Float32) * rk) * wkv[c].to(Float32)).to(BFloat16).to(Float32)
            amax = cute.arch.fmax(amax, cute.math.absf(yk[c]))
        for o in cutlass.range_constexpr(4):                 # max over the 16 threads of the tile (half-warp)
            amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << o))
        s_t = amax / Float32(FP8_MAX)                       # IEEE division (fastmath off), as SGLang's
        inv = Float32(1.0) / s_t
        if is_k:
            w0 = Int32(0)
            w1 = Int32(0)
            if amax > Float32(0.0):
                w0 = cute.arch.inline_ptx(PACK4_E4M3, write_only_types=[Int32], read_only_args=[
                    yk[0] * inv, yk[1] * inv, yk[2] * inv, yk[3] * inv])
                w1 = cute.arch.inline_ptx(PACK4_E4M3, write_only_types=[Int32], read_only_args=[
                    yk[4] * inv, yk[5] * inv, yk[6] * inv, yk[7] * inv])
            if write:
                cute.arch.inline_ptx("st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};",
                                     read_only_args=[(kvb + (rowb + Int64(tk * 8))).toint(), w0, w1])
                if (t & 15) == 0:
                    cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};", read_only_args=[
                        (kvb + (rowb + Int64(512 + 4 * (t // 16)))).toint(), _f32_bits(s_t)])
            if cutlass.const_expr(SHADOW16):
                # the BF16 shadow row of this own slot: bf16(e4m3 x bf16(s_t)), exactly what KVPrep computes
                d0, d1 = cute.arch.inline_ptx(DQ4_BF16, write_only_types=[Int32, Int32], read_only_args=[w0, s_t])
                d2, d3 = cute.arch.inline_ptx(DQ4_BF16, write_only_types=[Int32, Int32], read_only_args=[w1, s_t])
                cute.arch.inline_ptx("st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", read_only_args=[
                    (shadow.iterator + (slot * Int64(SH_ROW16) + Int64(tk * 16))).toint(), d0, d1, d2, d3])
            else:
                # the shadow row of this own slot (KVPrep skips the verify slots): e4m3(k8 * s_t / sigma_g), exactly what
                # KVPrep computes from the pool row (slot 0 too: a padding row's attention reads it, finite)
                ratio = s_t * inv_sigma
                sw = cute.make_rmem_tensor((2,), Int32)
                for h2 in cutlass.range_constexpr(2):
                    wsrc = w0 if h2 == 0 else w1
                    a0, a1 = cute.arch.inline_ptx(UNPACK2_E4M3, write_only_types=[Float32, Float32], read_only_args=[wsrc])
                    a2, a3 = cute.arch.inline_ptx(UNPACK2_E4M3, write_only_types=[Float32, Float32],
                                                  read_only_args=[wsrc >> 16])
                    sw[h2] = cute.arch.inline_ptx(PACK4_E4M3, write_only_types=[Int32], read_only_args=[
                        a0 * ratio, a1 * ratio, a2 * ratio, a3 * ratio])
                cute.arch.inline_ptx("st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[
                    (shadow.iterator + (slot * Int64(SH_ROW) + Int64(tk * 8))).toint(), sw[0], sw[1]])
        # ---- k rope: interleaved pairs (non-NeoX), bf16 out
        if (t >= 64) & (t < 96):
            x0 = xr32[0].to(BFloat16).to(Float32)
            x1 = xr32[1].to(BFloat16).to(Float32)
            zero2 = cute.make_rmem_tensor((2,), Float32)
            zero2.fill(0.0)
            cute.autovec_copy(zero2, ur)
            if write:
                pr = cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32], read_only_args=[
                    x0 * cosv - x1 * sinv, x1 * cosv + x0 * sinv])
                cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};", read_only_args=[
                    (kvb + (rowb + Int64(528 + 4 * jr))).toint(), pr])


# ---------------------------------------------------------------------------------------------------------- KVPrep
class KVPrep:
    """grid (ceil(entries / per_cta), 1, 1) x 256 threads; per_cta = 256 * ent selection entries per CTA.

    Claim: entry e (slot s >= 0, not one of its request's verify slots -- LatentNorms writes those shadow rows) swaps
    the call's epoch (EPOCH + 1; the attention advances EPOCH once KVPrep is complete) into TAG[s]; the entry that saw
    another value owns the slot (one owner per distinct slot of the call). No producer in the call: KVPrep is forked
    at the call's start and overlaps qkv / LatentNorms / Q-B / W_kc. Convert: one warp per
    owned slot, lane l: latent bytes [16 l, 16 l + 16) of tile l // 8 -> shadow[s] = e4m3(k8 * (s_t / sigma_g)),
    sigma_g = the layer's static scale bound (>= every tile scale: rmsnorm bound, see kernel.py). Claims are
    warp-aggregated (one shared atomic per warp); the conversion keeps 4 slots per warp in flight (8 lanes x 64 B per
    slot): its cost is DRAM latency, not bandwidth."""

    def __init__(self, ent: int = 2, threads: int = 256, claim: bool = True, convert: bool = True, max_ctas: int = 1 << 20):
        self.claim, self.convert = claim, convert
        # at most max_ctas CTAs (2 per SM), each looping over chunks: KVPrep runs beside the projection GEMMs (one
        # 192-thread CTA per SM); one CTA per chunk (960 x 256 threads at M 240) filled every SM's thread slots and
        # the call's qkv waited for them (nsys_run_007_g2: qkv started 15 us after o_proj ended at bs12)
        self.max_ctas = max_ctas
        self.ent, self.threads = ent, threads
        assert 2048 % (ent * threads) == 0
        self.per_cta = ent * threads
        self.warps = threads // 32

    @cute.jit
    def __call__(self, sel: cute.Tensor, loc: cute.Tensor, kv: cute.Tensor, tag: cute.Tensor, epoch: cute.Tensor,
                 shadow: cute.Tensor, inv_sigma: Float32, n_ent: Int32, stream):
        chunks = (n_ent + self.per_cta - 1) // self.per_cta
        grid = chunks if chunks < self.max_ctas else self.max_ctas
        self.kernel(sel, loc, kv, tag, epoch, shadow, inv_sigma).launch(grid=[grid, 1, 1], block=[self.threads, 1, 1],
                                                                        stream=stream)

    @cute.kernel
    def kernel(self, sel: cute.Tensor, loc: cute.Tensor, kv: cute.Tensor, tag: cute.Tensor, epoch: cute.Tensor,
               shadow: cute.Tensor, inv_sigma: Float32):
        t, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        claims = smem.allocate_tensor(Int32, cute.make_layout((self.per_cta,)), byte_alignment=16)
        ncl = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        ep = epoch[0] + Int32(1)                             # this call's epoch (the attention advances EPOCH)
        n_ent = sel.shape[0]
        chunks = (n_ent + Int32(self.per_cta - 1)) // Int32(self.per_cta)
        # the pool rows are read once here (evict first); the shadow rows stay in L2 for the attention (evict last)
        pol_rd = cute.arch.inline_ptx(POLICY_EVICT_FIRST, write_only_types=[Int64])
        pol_wr = cute.arch.inline_ptx(POLICY_EVICT_LAST if SHADOW_EVICT_LAST else POLICY_EVICT_NORMAL,
                                      write_only_types=[Int64])
        below = (Int32(1) << lane) - Int32(1)
        kvb = kv.iterator.toint()
        shb = shadow.iterator.toint()
        sub = lane // 8
        l8 = lane % 8
        tl = l8 // 2
        for ch in cutlass.range(bid, chunks, nblk, unroll=1):
            # the chunk's entries lie in one row (per_cta divides 2048): its request's 6 verify slots are LatentNorms'
            r0 = (ch * Int32(self.per_cta)) // Int32(2048)
            req0 = (r0 // Int32(6)) * Int32(6)
            own = [loc[req0 + Int32(j)] for j in range(6)]
            if t == 0:
                ncl[0] = Int32(0)
            cute.arch.barrier()
            for i in cutlass.range_constexpr(self.ent):
                e = ch * Int32(self.per_cta) + Int32(i * self.threads) + t
                mine = Int32(0)
                s = Int32(-1)
                if e < n_ent:
                    s = sel[e]
                    s64 = s.to(Int64)
                    isown = (s64 == own[0]) | (s64 == own[1]) | (s64 == own[2]) | (s64 == own[3]) | (s64 == own[4]) \
                        | (s64 == own[5])
                    if (s >= Int32(0)) & (isown.to(Int32) == Int32(0)):
                        if cutlass.const_expr(self.claim):
                            old = cute.arch.inline_ptx(ATOM_EXCH, write_only_types=[Int32], read_only_args=[
                                (tag.iterator + s).toint(), ep])
                            mine = Int32(1) if old != ep else Int32(0)
                        else:
                            mine = Int32(1)
                # warp-aggregated claim: one shared atomic per warp
                bal = cute.arch.vote_ballot_sync(mine != Int32(0))
                base = Int32(0)
                if lane == 0:
                    if bal != Int32(0):
                        base = cute.arch.atomic_add(ncl.iterator, cute.arch.popc(bal))
                base = cute.arch.shuffle_sync(base, 0)
                if mine != Int32(0):
                    claims[base + cute.arch.popc(bal & below)] = s
            cute.arch.barrier()
            n = ncl[0]
            if cutlass.const_expr(not self.convert):
                n = Int32(0)
            # ---- convert: 4 slots per warp in flight; 8 lanes per slot, lane l8 bytes [64 l8, 64 l8 + 64) (tile l8 // 2)
            for i0 in cutlass.range(warp * 4, n, self.warps * 4, unroll=1):
                i = i0 + sub
                ok = i < n
                s = claims[i] if ok else claims[i0]
                rowa = kvb + s.to(Int64) * Int64(KV_ROW)
                lat = cute.make_rmem_tensor((16,), Int32)
                for q in cutlass.range_constexpr(4):
                    w = cute.arch.inline_ptx(LD_V4_HINT, write_only_types=[Int32, Int32, Int32, Int32],
                                             read_only_args=[rowa + Int64(64) * l8.to(Int64) + Int64(16 * q), pol_rd])
                    for e in cutlass.range_constexpr(4):
                        lat[4 * q + e] = w[e]
                st = cute.make_tensor(cute.recast_ptr(kv.iterator + (s.to(Int64) * Int64(KV_ROW) + Int64(512)
                                                                     + Int64(4) * tl.to(Int64)), dtype=Float32)
                                      .align(4), cute.make_layout((1,)))[0]
                ratio = st * inv_sigma
                outw = cute.make_rmem_tensor((16,), Int32)
                for wv in cutlass.range_constexpr(16):
                    a0, a1 = cute.arch.inline_ptx(UNPACK2_E4M3, write_only_types=[Float32, Float32],
                                                  read_only_args=[lat[wv]])
                    hi = lat[wv] >> 16
                    a2, a3 = cute.arch.inline_ptx(UNPACK2_E4M3, write_only_types=[Float32, Float32],
                                                  read_only_args=[hi])
                    outw[wv] = cute.arch.inline_ptx(PACK4_E4M3, write_only_types=[Int32], read_only_args=[
                        a0 * ratio, a1 * ratio, a2 * ratio, a3 * ratio])
                if ok:
                    srow = shb + s.to(Int64) * Int64(SH_ROW) + Int64(64) * l8.to(Int64)
                    for q in cutlass.range_constexpr(4):
                        cute.arch.inline_ptx(ST_V4_HINT, read_only_args=[
                            srow + Int64(16 * q), outw[4 * q], outw[4 * q + 1], outw[4 * q + 2], outw[4 * q + 3],
                            pol_wr])
            cute.arch.barrier()                              # claims[] / ncl reused by the next chunk


# ------------------------------------------------------------------------------------------------------- KVPrepReq
HASH_MUL = "mul.lo.u32 {$w0}, {$r0}, 0x9E3779B1;"
# one word of four E4M3 bytes x an f16x2 ratio -> four E4M3 bytes (e4m3 -> f16 exact, one f16 rounding, satfinite)
SCALE4_E4M3 = ("{\n.reg .b16 b0, b1, c0, c1;\n.reg .b32 h0, h1;\n.reg .f16x2 f0, f1, r;\n"
               "mov.b32 {b0, b1}, {$r0};\nmov.b32 r, {$r1};\n"
               "cvt.rn.f16x2.e4m3x2 h0, b0;\ncvt.rn.f16x2.e4m3x2 h1, b1;\n"
               "mov.b32 f0, h0;\nmov.b32 f1, h1;\nmul.rn.f16x2 f0, f0, r;\nmul.rn.f16x2 f1, f1, r;\n"
               "cvt.rn.satfinite.e4m3x2.f16x2 c0, f0;\ncvt.rn.satfinite.e4m3x2.f16x2 c1, f1;\n"
               "mov.b32 {$w0}, {c0, c1};\n}")
PACK_F16X2_SAME = "{\n.reg .b16 h;\ncvt.rn.f16.f32 h, {$r0};\nmov.b32 {$w0}, {h, h};\n}"


class KVPrepReq:
    """grid (J, R) x threads: CTA (j, r) converts the distinct slots s of request r's 6 x 2048 selection entries with
    s % J == j (J a power of two), but its own 6 verify slots (LatentNorms writes those shadow rows):
        shadow[s] = e4m3(k8 * (s_t / sigma_g))         (the product rounded once to f16, then to e4m3)
    Requests only share slots in copies of one request (read-only prefix pages): those slots are converted once per
    request, every copy writing the same bytes. Dedup in shared memory (open addressing, H slots, bounded probing; a
    slot whose probing fails is converted by its thread alone); no global atomics, nothing to reset between calls.
    Convert: 8 slots per warp in flight (lane: 16 bytes of the latent, its tile's scale)."""

    def __init__(self, threads: int = 256, hbits: int = 12, probes: int = 32, f16: bool = True, unroll: int = 1,
                 phases: int = 3, b4: int = 0):
        self.threads, self.warps = threads, threads // 32
        self.hbits, self.H, self.probes = hbits, 1 << hbits, probes
        self.f16, self.unroll = f16, unroll
        self.phases = phases                                 # diagnostics: 1 dedup only, 2 convert only (no dedup)
        assert 3072 % threads == 0
        nv = 3072 // threads
        self.b4 = b4 or next(b for b in (4, 3, 2, 1) if nv % b == 0)   # int4 loads per thread per batch
        assert nv % self.b4 == 0
        self.stage_w = 128 * self.b4                         # a warp's staging: every entry of one batch

    @cute.jit
    def __call__(self, sel: cute.Tensor, loc: cute.Tensor, kv: cute.Tensor, shadow: cute.Tensor, inv_sigma: Float32,
                 rows: Int32, nj: Int32, lgj: Int32, stream):
        self.kernel(sel, loc, kv, shadow, inv_sigma, nj, lgj).launch(
            grid=[nj, rows // 6, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.jit
    def scale16(self, w: cute.Tensor, ratio: Float32) -> cute.Tensor:
        o = cute.make_rmem_tensor((4,), Int32)
        if cutlass.const_expr(self.f16):
            r2 = cute.arch.inline_ptx(PACK_F16X2_SAME, write_only_types=[Int32], read_only_args=[ratio])
            for q in cutlass.range_constexpr(4):
                o[q] = cute.arch.inline_ptx(SCALE4_E4M3, write_only_types=[Int32], read_only_args=[w[q], r2])
        else:
            for q in cutlass.range_constexpr(4):
                a0, a1 = cute.arch.inline_ptx(UNPACK2_E4M3, write_only_types=[Float32, Float32],
                                              read_only_args=[w[q]])
                a2, a3 = cute.arch.inline_ptx(UNPACK2_E4M3, write_only_types=[Float32, Float32],
                                              read_only_args=[w[q] >> 16])
                o[q] = cute.arch.inline_ptx(PACK4_E4M3, write_only_types=[Int32], read_only_args=[
                    a0 * ratio, a1 * ratio, a2 * ratio, a3 * ratio])
        return o

    @cute.jit
    def convert_one(self, s: Int32, kvb: Int64, shb: Int64, inv_sigma: Float32, pol_rd: Int64, pol_wr: Int64):
        for c in cutlass.range(32, unroll=1):              # the rare slow path: one thread, 16 bytes at a time
            rowa = kvb + s.to(Int64) * Int64(KV_ROW)
            w = cute.make_rmem_tensor((4,), Int32)
            w0, w1, w2, w3 = cute.arch.inline_ptx(LD_V4_HINT, write_only_types=[Int32, Int32, Int32, Int32],
                                                  read_only_args=[rowa + Int64(16) * c.to(Int64), pol_rd])
            w[0], w[1], w[2], w[3] = w0, w1, w2, w3
            sc = cute.arch.inline_ptx("ld.global.f32 {$w0}, [{$r0}];", write_only_types=[Float32],
                                      read_only_args=[rowa + Int64(512) + Int64(4) * (c // 8).to(Int64)])
            o = self.scale16(w, sc * inv_sigma)
            cute.arch.inline_ptx(ST_V4_HINT, read_only_args=[
                shb + s.to(Int64) * Int64(SH_ROW) + Int64(16) * c.to(Int64), o[0], o[1], o[2], o[3], pol_wr])

    @cute.kernel
    def kernel(self, sel: cute.Tensor, loc: cute.Tensor, kv: cute.Tensor, shadow: cute.Tensor, inv_sigma: Float32,
               nj: Int32, lgj: Int32):
        t, _, _ = cute.arch.thread_idx()
        j, r, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        H = self.H
        smem = cutlass.utils.SmemAllocator()
        table = smem.allocate_tensor(Int32, cute.make_layout((H,)), byte_alignment=16)
        lst = smem.allocate_tensor(Int32, cute.make_layout((H,)), byte_alignment=16)
        stage = smem.allocate_tensor(Int32, cute.make_layout((self.warps * self.stage_w,)), byte_alignment=16)
        cnt = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        for i in cutlass.range(t, H, self.threads, unroll=4):
            table[i] = Int32(-1)
        if t == 0:
            cnt[0] = Int32(0)
        pol_rd = cute.arch.inline_ptx(POLICY_EVICT_FIRST, write_only_types=[Int64])
        pol_wr = cute.arch.inline_ptx(POLICY_EVICT_LAST if SHADOW_EVICT_LAST else POLICY_EVICT_NORMAL,
                                      write_only_types=[Int64])
        kvb = kv.iterator.toint()
        shb = shadow.iterator.toint()
        msk = nj - Int32(1)
        cute.arch.barrier()
        # ---- dedup: the request's 12288 entries in 3 batches of 4 int4 per thread (the next batch loading while the
        # current one is inserted); each warp compacts its batch's entries of this partition (ballots) into its staging
        # buffer, then inserts them 32 at a time (own slots are skipped at the conversion)
        base = r * Int32(6 * 2048)
        below = (Int32(1) << lane) - Int32(1)
        nv = 3072 // self.threads                           # int4 per thread
        b4 = self.b4
        nb = nv // b4
        stg = stage.iterator + warp * Int32(self.stage_w)
        if cutlass.const_expr(self.phases & 1):
            cur = [cute.make_rmem_tensor((4,), Int32) for _ in range(b4)]
            nxt = [cute.make_rmem_tensor((4,), Int32) for _ in range(b4)]
            for q in cutlass.range_constexpr(b4):
                cute.autovec_copy(cute.make_tensor((sel.iterator + (base + (t + Int32(q * self.threads)) * Int32(4)))
                                                   .align(16), cute.make_layout((4,))), cur[q])
            for bt in cutlass.range_constexpr(nb):
                if cutlass.const_expr(bt + 1 < nb):
                    for q in cutlass.range_constexpr(b4):
                        vv = t + Int32(((bt + 1) * b4 + q) * self.threads)
                        cute.autovec_copy(cute.make_tensor((sel.iterator + (base + vv * Int32(4))).align(16),
                                                           cute.make_layout((4,))), nxt[q])
                np_ = Int32(0)
                for c in cutlass.range_constexpr(4 * b4):
                    s = cur[c // 4][c % 4]
                    ok = (s >= Int32(0)) & ((s & msk) == j)
                    bal = cute.arch.vote_ballot_sync(ok)
                    if ok:
                        stg[np_ + cute.arch.popc(bal & below)] = s
                    np_ = np_ + cute.arch.popc(bal)
                cute.arch.sync_warp()
                for i in cutlass.range(lane, np_, 32, unroll=1):
                    s = stg[i]
                    hk = cute.arch.inline_ptx(HASH_MUL, write_only_types=[Int32], read_only_args=[s >> lgj])
                    h = (hk >> Int32(32 - self.hbits)) & Int32(H - 1)
                    done = Int32(0)
                    probe = Int32(0)
                    while (done == Int32(0)) & (probe < Int32(self.probes)):
                        old = cute.arch.atomic_cas((table.iterator + h).llvm_ptr, cmp=Int32(-1), val=s)
                        if old == Int32(-1):
                            lst[cute.arch.atomic_add(cnt.iterator.llvm_ptr, Int32(1))] = s
                            done = Int32(1)
                        elif old == s:
                            done = Int32(1)
                        else:
                            h = (h + Int32(1)) & Int32(H - 1)
                            probe = probe + Int32(1)
                    if done == Int32(0):
                        own = (s == loc[r * Int32(6)].to(Int32)) | (s == loc[r * Int32(6) + Int32(1)].to(Int32)) | \
                            (s == loc[r * Int32(6) + Int32(2)].to(Int32)) | (s == loc[r * Int32(6) + Int32(3)].to(Int32)) | \
                            (s == loc[r * Int32(6) + Int32(4)].to(Int32)) | (s == loc[r * Int32(6) + Int32(5)].to(Int32))
                        if own.to(Int32) == Int32(0):
                            self.convert_one(s, kvb, shb, inv_sigma, pol_rd, pol_wr)
                cute.arch.sync_warp()
                cur, nxt = nxt, cur
        else:
            # diagnostics: convert the partition's entries of row 0 of the request, no dedup
            for v in cutlass.range(t, 2048, self.threads, unroll=1):
                s0 = sel[base + v]
                if (s0 >= Int32(0)) & ((s0 & msk) == j):
                    lst[cute.arch.atomic_add(cnt.iterator.llvm_ptr, Int32(1))] = s0
        own = [loc[r * Int32(6) + Int32(k)].to(Int32) for k in range(6)]
        cute.arch.barrier()
        n = cnt[0]
        if cutlass.const_expr(not (self.phases & 2)):
            n = Int32(0)
        # ---- convert: 8 slots per warp in flight, lane = bytes [16 lane, 16 lane + 16) (tile lane // 8)
        tl = lane // 8
        for i0 in cutlass.range(warp * 8, n, self.warps * 8, unroll=1):
            sk = [lst[i0 + Int32(k)] if i0 + Int32(k) < n else lst[i0] for k in range(8)]
            dat = cute.make_rmem_tensor((32,), Int32)
            scs = cute.make_rmem_tensor((8,), Float32)
            for k in cutlass.range_constexpr(8):
                rowa = kvb + sk[k].to(Int64) * Int64(KV_ROW)
                w0, w1, w2, w3 = cute.arch.inline_ptx(LD_V4_HINT, write_only_types=[Int32, Int32, Int32, Int32],
                                                      read_only_args=[rowa + Int64(16) * lane.to(Int64), pol_rd])
                dat[4 * k], dat[4 * k + 1], dat[4 * k + 2], dat[4 * k + 3] = w0, w1, w2, w3
                scs[k] = cute.arch.inline_ptx("ld.global.f32 {$w0}, [{$r0}];", write_only_types=[Float32],
                                              read_only_args=[rowa + Int64(512) + Int64(4) * tl.to(Int64)])
            for k in cutlass.range_constexpr(8):
                w = cute.make_rmem_tensor((4,), Int32)
                for q in cutlass.range_constexpr(4):
                    w[q] = dat[4 * k + q]
                o = self.scale16(w, scs[k] * inv_sigma)
                s = sk[k]
                isown = (s == own[0]) | (s == own[1]) | (s == own[2]) | (s == own[3]) | (s == own[4]) | (s == own[5])
                if (i0 + Int32(k) < n) & (isown.to(Int32) == Int32(0)):
                    cute.arch.inline_ptx(ST_V4_HINT, read_only_args=[
                        shb + s.to(Int64) * Int64(SH_ROW) + Int64(16) * lane.to(Int64), o[0], o[1], o[2], o[3],
                        pol_wr])


# ------------------------------------------------------------------------------------------------------ KVPrepReq2
MULHI_U32 = "mul.hi.u32 {$w0}, {$r0}, {$r1};"
MULLO_U32 = "mul.lo.u32 {$w0}, {$r0}, {$r1};"


class KVPrepReq2:
    """grid (J, R) x threads, J any value <= 148 // R: one CTA per SM beside the projection GEMMs (24.6 KB of shared
    memory: a GEMM CTA's 195 KB leaves 32 KB), so KVPrep never keeps a GEMM CTA off an SM.
    CTA (j, r) owns the distinct slots s of request r's 6 x 2048 selection entries with owner(s) == j, owner(s) =
    mul.hi(hash(s), J) (a multiplicative hash: robust to strided slot sets), but its request's verify slots
    (LatentNorms writes those shadow rows):  shadow[s] = e4m3(k8 * (s_t / sigma_g)).
    Dedup: open addressing in a 4096-slot shared table (index = the hash's fractional bits after the owner's), <= 32
    probes, a failed insert converts its slot in that thread alone (never more entries than the table holds). Scan:
    batches of one int4 per thread, the next batch loaded while the current one is compacted per warp (ballots) and
    inserted 32 at a time. Convert: each warp scans its 1 / W of the table, compacts the owned slots into its staging
    buffer and converts them 8 at a time (lane = 16 bytes of the latent + its tile scale, f16x2 rescale)."""

    def __init__(self, threads: int = 512, hbits: int = 12, probes: int = 32, phases: int = 3):
        self.threads, self.warps = threads, threads // 32
        self.hbits, self.H, self.probes = hbits, 1 << hbits, probes
        self.phases = phases                                 # diagnostics: 1 dedup only, 3 both
        assert 3072 % threads == 0 and self.H % (self.warps * 128) == 0
        self.nb = 3072 // threads                            # int4 batches per thread
        self.stage_w = 128                                   # a warp's staging: one batch (32 lanes x 4 entries)

    @cute.jit
    def __call__(self, sel: cute.Tensor, loc: cute.Tensor, kv: cute.Tensor, shadow: cute.Tensor, inv_sigma: Float32,
                 rows: Int32, nj: Int32, max_ctas: Int32, stream):
        n_items = nj * (rows // 6)
        grid = n_items if n_items < max_ctas else max_ctas
        self.kernel(sel, loc, kv, shadow, inv_sigma, nj, n_items).launch(
            grid=[grid, 1, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.jit
    def convert_one(self, s: Int32, kvb: Int64, shb: Int64, inv_sigma: Float32, pol_rd: Int64, pol_wr: Int64):
        if cutlass.const_expr(SHADOW16):
            self.convert_one16(s, kvb, shb, pol_rd, pol_wr)
        else:
            self.convert_one8(s, kvb, shb, inv_sigma, pol_rd, pol_wr)

    @cute.jit
    def convert_one16(self, s: Int32, kvb: Int64, shb: Int64, pol_rd: Int64, pol_wr: Int64):
        for c in cutlass.range(32, unroll=1):              # the rare slow path: one thread, 16 bytes at a time
            rowa = kvb + s.to(Int64) * Int64(KV_ROW)
            w0, w1, w2, w3 = cute.arch.inline_ptx(LD_V4_HINT, write_only_types=[Int32, Int32, Int32, Int32],
                                                  read_only_args=[rowa + Int64(16) * c.to(Int64), pol_rd])
            sc = cute.arch.inline_ptx("ld.global.f32 {$w0}, [{$r0}];", write_only_types=[Float32],
                                      read_only_args=[rowa + Int64(512) + Int64(4) * (c // 8).to(Int64)])
            o0, o1 = cute.arch.inline_ptx(DQ4_BF16, write_only_types=[Int32, Int32], read_only_args=[w0, sc])
            o2, o3 = cute.arch.inline_ptx(DQ4_BF16, write_only_types=[Int32, Int32], read_only_args=[w1, sc])
            o4, o5 = cute.arch.inline_ptx(DQ4_BF16, write_only_types=[Int32, Int32], read_only_args=[w2, sc])
            o6, o7 = cute.arch.inline_ptx(DQ4_BF16, write_only_types=[Int32, Int32], read_only_args=[w3, sc])
            sa = shb + s.to(Int64) * Int64(SH_ROW16) + Int64(32) * c.to(Int64)
            cute.arch.inline_ptx(ST_V4_HINT, read_only_args=[sa, o0, o1, o2, o3, pol_wr])
            cute.arch.inline_ptx(ST_V4_HINT, read_only_args=[sa + Int64(16), o4, o5, o6, o7, pol_wr])

    @cute.jit
    def convert_one8(self, s: Int32, kvb: Int64, shb: Int64, inv_sigma: Float32, pol_rd: Int64, pol_wr: Int64):
        r2 = Int32(0)
        for c in cutlass.range(32, unroll=1):              # the rare slow path: one thread, 16 bytes at a time
            rowa = kvb + s.to(Int64) * Int64(KV_ROW)
            w0, w1, w2, w3 = cute.arch.inline_ptx(LD_V4_HINT, write_only_types=[Int32, Int32, Int32, Int32],
                                                  read_only_args=[rowa + Int64(16) * c.to(Int64), pol_rd])
            sc = cute.arch.inline_ptx("ld.global.f32 {$w0}, [{$r0}];", write_only_types=[Float32],
                                      read_only_args=[rowa + Int64(512) + Int64(4) * (c // 8).to(Int64)])
            r2 = cute.arch.inline_ptx(PACK_F16X2_SAME, write_only_types=[Int32], read_only_args=[sc * inv_sigma])
            o0 = cute.arch.inline_ptx(SCALE4_E4M3, write_only_types=[Int32], read_only_args=[w0, r2])
            o1 = cute.arch.inline_ptx(SCALE4_E4M3, write_only_types=[Int32], read_only_args=[w1, r2])
            o2 = cute.arch.inline_ptx(SCALE4_E4M3, write_only_types=[Int32], read_only_args=[w2, r2])
            o3 = cute.arch.inline_ptx(SCALE4_E4M3, write_only_types=[Int32], read_only_args=[w3, r2])
            cute.arch.inline_ptx(ST_V4_HINT, read_only_args=[
                shb + s.to(Int64) * Int64(SH_ROW) + Int64(16) * c.to(Int64), o0, o1, o2, o3, pol_wr])

    @cute.kernel
    def kernel(self, sel: cute.Tensor, loc: cute.Tensor, kv: cute.Tensor, shadow: cute.Tensor, inv_sigma: Float32,
               nj: Int32, n_items: Int32):
        t, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        nbk, _, _ = cute.arch.grid_dim()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        H = self.H
        smem = cutlass.utils.SmemAllocator()
        table = smem.allocate_tensor(Int32, cute.make_layout((H,)), byte_alignment=16)
        stage = smem.allocate_tensor(Int32, cute.make_layout((self.warps * self.stage_w,)), byte_alignment=16)
        pol_rd = cute.arch.inline_ptx(POLICY_EVICT_FIRST, write_only_types=[Int64])
        pol_wr = cute.arch.inline_ptx(POLICY_EVICT_LAST if SHADOW_EVICT_LAST else POLICY_EVICT_NORMAL,
                                      write_only_types=[Int64])
        kvb = kv.iterator.toint()
        shb = shadow.iterator.toint()
        below = (Int32(1) << lane) - Int32(1)
        stg = stage.iterator + warp * Int32(self.stage_w)
        hmul = Int32(-1640531535)                            # 0x9E3779B1
        for item in cutlass.range(bid, n_items, nbk, unroll=1):
            r = item // nj
            j = item - r * nj
            self.item(sel, loc, kvb, shb, inv_sigma, nj, j, r, t, lane, warp, table, stg, below, hmul, pol_rd, pol_wr)
            cute.arch.barrier()                              # the table / staging are reused by the next item

    @cute.jit
    def item(self, sel, loc, kvb, shb, inv_sigma, nj, j, r, t, lane, warp, table, stg, below, hmul, pol_rd, pol_wr):
        H = self.H
        for i in cutlass.range(t, H, self.threads, unroll=4):
            table[i] = Int32(-1)
        cute.arch.barrier()
        base = r * Int32(6 * 2048)
        bats = []
        for bt in cutlass.range_constexpr(self.nb):
            v4 = cute.make_rmem_tensor((4,), Int32)
            cute.autovec_copy(cute.make_tensor((sel.iterator + (base + (t + Int32(bt * self.threads)) * Int32(4)))
                                               .align(16), cute.make_layout((4,))), v4)
            bats.append(v4)
        for bt in cutlass.range_constexpr(self.nb):
            cur = bats[bt]
            np_ = Int32(0)
            for c in cutlass.range_constexpr(4):
                s = cur[c]
                hk = cute.arch.inline_ptx(MULLO_U32, write_only_types=[Int32], read_only_args=[s, hmul])
                own_j = cute.arch.inline_ptx(MULHI_U32, write_only_types=[Int32], read_only_args=[hk, nj])
                ok = (s >= Int32(0)) & (own_j == j)
                bal = cute.arch.vote_ballot_sync(ok)
                if ok:
                    stg[np_ + cute.arch.popc(bal & below)] = s
                np_ = np_ + cute.arch.popc(bal)
            cute.arch.sync_warp()
            for i in cutlass.range(lane, np_, 32, unroll=1):
                s = stg[i]
                hk = cute.arch.inline_ptx(MULLO_U32, write_only_types=[Int32], read_only_args=[s, hmul])
                fr = cute.arch.inline_ptx(MULLO_U32, write_only_types=[Int32], read_only_args=[hk, nj])
                h = (fr >> Int32(32 - self.hbits)) & Int32(H - 1)
                done = Int32(0)
                probe = Int32(0)
                while (done == Int32(0)) & (probe < Int32(self.probes)):
                    old = cute.arch.atomic_cas((table.iterator + h).llvm_ptr, cmp=Int32(-1), val=s)
                    if (old == Int32(-1)) | (old == s):
                        done = Int32(1)
                    else:
                        h = (h + Int32(1)) & Int32(H - 1)
                        probe = probe + Int32(1)
                if done == Int32(0):
                    own = (s == loc[r * Int32(6)].to(Int32)) | (s == loc[r * Int32(6) + Int32(1)].to(Int32)) | \
                        (s == loc[r * Int32(6) + Int32(2)].to(Int32)) | (s == loc[r * Int32(6) + Int32(3)].to(Int32)) | \
                        (s == loc[r * Int32(6) + Int32(4)].to(Int32)) | (s == loc[r * Int32(6) + Int32(5)].to(Int32))
                    if own.to(Int32) == Int32(0):
                        self.convert_one(s, kvb, shb, inv_sigma, pol_rd, pol_wr)
            cute.arch.sync_warp()
        own = [loc[r * Int32(6) + Int32(k)].to(Int32) for k in range(6)]
        cute.arch.barrier()
        # ---- convert: warp w scans table entries [w H / W, (w + 1) H / W) 128 at a time, compacts the owned slots into
        # its staging buffer, converts them 8 at a time (8 slots per warp in flight)
        tl = lane // 8
        span = H // self.warps
        if cutlass.const_expr(not (self.phases & 2)):
            span = 0
        for c0 in cutlass.range(0, span, 128, unroll=1):
            np_ = Int32(0)
            for g in cutlass.range_constexpr(4):
                s = table[warp * Int32(span) + c0 + Int32(32 * g) + lane]
                isown = (s == own[0]) | (s == own[1]) | (s == own[2]) | (s == own[3]) | (s == own[4]) | (s == own[5])
                ok = (s >= Int32(0)) & (isown.to(Int32) == Int32(0))
                bal = cute.arch.vote_ballot_sync(ok)
                if ok:
                    stg[np_ + cute.arch.popc(bal & below)] = s
                np_ = np_ + cute.arch.popc(bal)
            cute.arch.sync_warp()
            for i0 in cutlass.range(0, np_, 8, unroll=1):
                sk = [stg[i0 + Int32(k)] if i0 + Int32(k) < np_ else stg[i0] for k in range(8)]
                dat = cute.make_rmem_tensor((32,), Int32)
                scs = cute.make_rmem_tensor((8,), Float32)
                for k in cutlass.range_constexpr(8):
                    rowa = kvb + sk[k].to(Int64) * Int64(KV_ROW)
                    w0, w1, w2, w3 = cute.arch.inline_ptx(LD_V4_HINT, write_only_types=[Int32, Int32, Int32, Int32],
                                                          read_only_args=[rowa + Int64(16) * lane.to(Int64), pol_rd])
                    dat[4 * k], dat[4 * k + 1], dat[4 * k + 2], dat[4 * k + 3] = w0, w1, w2, w3
                    scs[k] = cute.arch.inline_ptx("ld.global.f32 {$w0}, [{$r0}];", write_only_types=[Float32],
                                                  read_only_args=[rowa + Int64(512) + Int64(4) * tl.to(Int64)])
                for k in cutlass.range_constexpr(8):
                    if cutlass.const_expr(SHADOW16):
                        o = []
                        for q in cutlass.range_constexpr(4):
                            a, b = cute.arch.inline_ptx(DQ4_BF16, write_only_types=[Int32, Int32],
                                                        read_only_args=[dat[4 * k + q], scs[k]])
                            o += [a, b]
                        if i0 + Int32(k) < np_:
                            sa = shb + sk[k].to(Int64) * Int64(SH_ROW16) + Int64(32) * lane.to(Int64)
                            cute.arch.inline_ptx(ST_V4_HINT, read_only_args=[sa, o[0], o[1], o[2], o[3], pol_wr])
                            cute.arch.inline_ptx(ST_V4_HINT, read_only_args=[sa + Int64(16), o[4], o[5], o[6], o[7],
                                                                             pol_wr])
                    else:
                        r2 = cute.arch.inline_ptx(PACK_F16X2_SAME, write_only_types=[Int32],
                                                  read_only_args=[scs[k] * inv_sigma])
                        o0 = cute.arch.inline_ptx(SCALE4_E4M3, write_only_types=[Int32], read_only_args=[dat[4 * k], r2])
                        o1 = cute.arch.inline_ptx(SCALE4_E4M3, write_only_types=[Int32],
                                                  read_only_args=[dat[4 * k + 1], r2])
                        o2 = cute.arch.inline_ptx(SCALE4_E4M3, write_only_types=[Int32],
                                                  read_only_args=[dat[4 * k + 2], r2])
                        o3 = cute.arch.inline_ptx(SCALE4_E4M3, write_only_types=[Int32],
                                                  read_only_args=[dat[4 * k + 3], r2])
                        if i0 + Int32(k) < np_:
                            cute.arch.inline_ptx(ST_V4_HINT, read_only_args=[
                                shb + sk[k].to(Int64) * Int64(SH_ROW) + Int64(16) * lane.to(Int64), o0, o1, o2, o3,
                                pol_wr])
            cute.arch.sync_warp()


# ------------------------------------------------------------------------------------------------------- Bf16Out
class Bf16Out:
    """out = bf16(acc), acc = 0 (zero at rest: the next call's split-K reductions start from zeros). Eight elements
    per thread per step (two 16-byte FP32 loads, one 16-byte BF16 store, two 16-byte zero stores); PDL: waits for the
    reducing GEMM's completion."""

    def __init__(self, threads: int = 256, max_ctas: int = 592):
        self.threads, self.max_ctas = threads, max_ctas

    @cute.jit
    def __call__(self, acc: cute.Tensor, out: cute.Tensor, n8: Int32, stream):
        blocks = (n8 + Int32(self.threads - 1)) // Int32(self.threads)
        grid = blocks if blocks < Int32(self.max_ctas) else Int32(self.max_ctas)
        self.kernel(acc, out, n8).launch(grid=[grid, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, acc: cute.Tensor, out: cute.Tensor, n8: Int32):
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        nb, _, _ = cute.arch.grid_dim()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        zero = cute.make_rmem_tensor((8,), Float32)
        zero.fill(0.0)
        for i in cutlass.range(b * Int32(self.threads) + t, n8, nb * Int32(self.threads), unroll=1):
            src = cute.make_tensor((acc.iterator + i * Int32(8)).align(32), cute.make_layout((8,)))
            v = cute.make_rmem_tensor((8,), Float32)
            cute.autovec_copy(src, v)
            cute.autovec_copy(zero, src)
            w = cute.make_rmem_tensor((4,), Int32)
            for k in cutlass.range_constexpr(4):
                w[k] = cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32], read_only_args=[v[2 * k],
                                                                                                    v[2 * k + 1]])
            cute.autovec_copy(w, cute.make_tensor(cute.recast_ptr(out.iterator + i * Int32(8), dtype=Int32).align(16),
                                                  cute.make_layout((4,))))
