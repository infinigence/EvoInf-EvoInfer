"""Bit-exact BF16 MoE of the draft layer (this rank's 256-wide intermediate slice of the 256 routed experts and of the
shared expert), reproducing the reference's kernels:

  Router16  SGLang dsv3_router_gemm (M <= 16): CTA = expert, 128 threads; thread t accumulates
            fma(x[m, k], w[k], acc[m]) over k = 8 t + 1024 i + j (i = 0..5, j = 0..7 in order); warp butterflies
            16..1; out = (((0 + w0) + w1) + w2) + w3 over the 4 warps (FP32 logits).
  Routing   TRT-LLM DeepSeekV3 routing (ScaledSumNormalize): s = fma.ftz(tanh.approx(0.5 x), 0.5, 0.5), key = s + bias,
            top-8 by key (larger key, then smaller expert), lane k = k-th pick, sum = butterfly 16..1 of the picks'
            s, w_k = bf16((2.5 s_k) rcp.approx(sum + 1e-20)). Also builds the expert slots (ascending expert id).
  SiluMul   SGLang act_and_mul (precise expf, IEEE division): bf16(g / (1 + expf(-g)) * u) of the shared expert.
  MoeUp     TRT-LLM GEMM1 + SwiGLU: per routed pair, ONE accumulation chain per row over K = 6144 (mma.sync
            m16n8k16, k order); act = bf16sat(u * (g * rcp.approx(ex2.approx(-(g log2e)) + 1))).
  MoeDown   TRT-LLM GEMM2: per pair, one chain per output over K = 256; bf16 rows g2[token * 8 + k].
The finalize (FMA chain over the top-8 in pick order) + shared add happen in xseam.FinalSeam.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import fp, ptx

FLT_MAX = fp.const(0x7F7FFFFF)
LOG2E_F = fp.const(0x3FB8AA3B)
ONE = fp.const(0x3F800000)
EPS20 = fp.const(0x1E3CE508)          # 1e-20
SCALE25 = fp.const(0x40200000)        # 2.5 (routed_scaling_factor)

H = 6144
E = 256
TOPK = 8
INTER = 256
TILE = 512
# routing table (Int32): [0] n_slots, [16 + s] expert, [16 + 256 + s] count, [16 + 512 + 32 s + j] token,
# [16 + 512 + 8192 + 32 s + j] expanded index token * 8 + k
RT_EXP = 16
RT_CNT = 16 + 256
RT_TOK = 16 + 512
RT_EIX = 16 + 512 + 8192
RT_INTS = 16 + 512 + 2 * 8192


# ----------------------------------------------------------------------------- router (M <= 16)
class Router16:
    """route: the last CTA to finish (atomic counter cnt, re-armed by it) runs the routing (route_all) itself."""

    def __init__(self, M: int, route: bool = False):
        assert 1 <= M <= 16
        self.M = M
        self.route = route

    @cute.jit
    def __call__(self, dummy: cute.Tensor, x: Int64, w: Int64, out: Int64, bias: Int64, wts: Int64, rt: Int64,
                 cnt: Int64, stream):
        self.kernel(x, w, out, bias, wts, rt, cnt).launch(grid=[E, 1, 1], block=[128, 1, 1], stream=stream,
                                                          use_pdl=True)

    @cute.kernel
    def kernel(self, x: Int64, w: Int64, out: Int64, bias: Int64, wts: Int64, rt: Int64, cnt: Int64):
        t, _, _ = cute.arch.thread_idx()
        n, _, _ = cute.arch.block_idx()
        warp = t // 32
        lane = t % 32
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_array(Float32, 16 * 4, byte_alignment=16).toint()
        bw = []
        for i in cutlass.range_constexpr(6):
            b0, b1, b2, b3 = ptx.ld_v4(w + (Int64(n) * H + Int64(t * 8 + 1024 * i)) * 2)
            bw.append([b0, b1, b2, b3])
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        for m in cutlass.range_constexpr(self.M):
            acc = fp.zero()
            for i in cutlass.range_constexpr(6):
                a0, a1, a2, a3 = ptx.ld_v4(x + (Int64(m) * H + Int64(t * 8 + 1024 * i)) * 2)
                aw = [a0, a1, a2, a3]
                for q in cutlass.range_constexpr(4):
                    acc = fp.fma(ptx.bf16x2_lo(aw[q]), ptx.bf16x2_lo(bw[i][q]), acc)
                    acc = fp.fma(ptx.bf16x2_hi(aw[q]), ptx.bf16x2_hi(bw[i][q]), acc)
            for d in cutlass.range_constexpr(5):
                acc = fp.add(acc, ptx.shfl_xor_f32(acc, Int32(16 >> d)))
            if lane == 0:
                ptx.sts_f32(red + (m * 4 + warp) * 4, acc)
        cute.arch.barrier()
        if t < self.M:
            s = fp.zero()
            for q in cutlass.range_constexpr(4):
                s = fp.add(s, ptx.lds_f32(red + (t * 4 + q) * 4))
            ptx.st_f32(out + Int64(t * E + n) * 4, s)
        if cutlass.const_expr(self.route):
            tsel = smem.allocate_array(Int32, 32 * TOPK, byte_alignment=16).toint()
            ecnt = smem.allocate_array(Int32, E, byte_alignment=16).toint()
            wmask = smem.allocate_array(Int32, 8, byte_alignment=16).toint()
            fill = smem.allocate_array(Int32, E, byte_alignment=16).toint()
            flag = smem.allocate_array(Int32, 4, byte_alignment=16).toint()
            ptx.fence_acq_rel_gpu()
            cute.arch.barrier()
            if t == 0:
                old = ptx.atom_add_gpu(cnt, Int32(1))
                last = Int32(1) if old == Int32(E - 1) else Int32(0)
                if last == 1:
                    ptx.st_b32(cnt, Int32(0))
                ptx.sts_b32(flag, last)
            cute.arch.barrier()
            if ptx.lds_b32(flag) == 1:
                ptx.fence_acq_rel_gpu()
                route_all(out, bias, wts, rt, Int32(self.M), tsel, ecnt, wmask, fill, 128)


# ----------------------------------------------------------------------------- routing
@cute.jit
def tanh_approx(x: Float32) -> Float32:
    return cute.arch.inline_ptx("tanh.approx.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x])


@cute.jit
def sigmoid_trt(x: Float32) -> Float32:
    """TRT-LLM sigmoid_accurate under -use_fast_math: fma.ftz(tanh.approx(0.5 x), 0.5, 0.5)."""
    h = cute.arch.inline_ptx("mul.rn.ftz.f32 {$w0}, {$r0}, 0f3F000000;", write_only_types=[Float32],
                             read_only_args=[x])
    return cute.arch.inline_ptx("fma.rn.ftz.f32 {$w0}, {$r0}, 0f3F000000, 0f3F000000;", write_only_types=[Float32],
                                read_only_args=[tanh_approx(h)])


@cute.jit
def route_all(logits: Int64, bias: Int64, wts: Int64, rt: Int64, M: Int32, tsel: Int32, cnt: Int32, wmask: Int32,
              fill: Int32, nthr: cutlass.Constexpr[int]):
    """TRT-LLM DeepSeekV3 routing of all M tokens by one CTA of nthr threads (warp w takes tokens w, w + nw, ...):
    wts BF16 [M, 8] (pick order), the expert slot table rt (module header). Shared scratch: tsel Int32 [32 * 8],
    cnt Int32 [256], wmask Int32 [8]."""
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = tidx // 32
    nw = nthr // 32
    for q in cutlass.range_constexpr((E + nthr - 1) // nthr):
        if tidx + q * nthr < E:
            ptx.sts_b32(cnt + (tidx + q * nthr) * 4, Int32(0))
            ptx.sts_b32(fill + (tidx + q * nthr) * 4, Int32(0))
    bv = []
    for i in cutlass.range_constexpr(8):
        bv.append(ptx.ld_f32_nc(bias + Int64(lane + 32 * i) * 4))
    cute.arch.barrier()
    for tok in cutlass.range(warp, M, nw, unroll=1):
        sg = cute.make_rmem_tensor((8,), Float32)
        key = cute.make_rmem_tensor((8,), Int32)
        for i in cutlass.range_constexpr(8):
            sv = sigmoid_trt(ptx.ld_f32_cg(logits + Int64(tok * E + lane + 32 * i) * 4))
            sg[i] = sv
            b = fp.add_ftz(sv, bv[i]).bitcast(Int32)
            key[i] = b ^ (Int32(-1) if b < 0 else Int32(-2147483648))      # order-preserving unsigned key
        mys = fp.zero()
        mye = Int32(0)
        for k in cutlass.range_constexpr(TOPK):
            bk = key[0]
            bi = Int32(0)
            for i in cutlass.range_constexpr(1, 8):
                if (key[i] ^ Int32(-2147483648)) > (bk ^ Int32(-2147483648)):
                    bk = key[i]
                    bi = Int32(i)
            be = lane + 32 * bi
            hi = cute.arch.inline_ptx("redux.sync.max.u32 {$w0}, {$r0}, -1;", write_only_types=[Int32],
                                      read_only_args=[bk])
            lo = Int32(65535) - be if bk == hi else Int32(0)
            lo = cute.arch.inline_ptx("redux.sync.max.u32 {$w0}, {$r0}, -1;", write_only_types=[Int32],
                                      read_only_args=[lo])
            we = Int32(65535) - lo
            wsig = fp.zero()
            if (we & 31) == lane:
                wi = we >> 5
                for i in cutlass.range_constexpr(8):
                    if wi == i:
                        wsig = sg[i]
                        key[i] = Int32(0)                    # below every real key: never picked again
            wsig = ptx.shfl_idx_f32(wsig, we & 31)
            if lane == k:
                mys = wsig
                mye = we
        ssum = mys
        for d in cutlass.range_constexpr(5):
            ssum = fp.add_ftz(ssum, ptx.shfl_xor_f32(ssum, Int32(16 >> d)))
        if lane < TOPK:
            r = fp.rcp_ftz(fp.add_ftz(ssum, EPS20()))
            wk = fp.mul_ftz(fp.mul_ftz(mys, SCALE25()), r)
            ptx.st_b16(wts + Int64(tok * TOPK + lane) * 2, ptx.bf16_bits(wk))
            ptx.sts_b32(tsel + (tok * TOPK + lane) * 4, mye)
            cute.arch.inline_ptx("red.shared.add.u32 [{$r0}], 1;", read_only_args=[cnt + mye * 4])
    cute.arch.barrier()
    # ---- slots: the selected experts in ascending id; expert e = tidx + q * nthr
    NQ = (E + nthr - 1) // nthr
    cs = []
    bals = []
    for q in cutlass.range_constexpr(NQ):
        e = tidx + q * nthr
        c = Int32(0)
        if e < E:
            c = ptx.lds_b32(cnt + e * 4)
        bal = cute.arch.inline_ptx("{ .reg .pred p; setp.ne.s32 p, {$r0}, 0; vote.sync.ballot.b32 {$w0}, p, -1; }",
                                   write_only_types=[Int32], read_only_args=[c])
        if (e < E) & (lane == 0):
            ptx.sts_b32(wmask + (e // 32) * 4, bal)
        cs.append(c)
        bals.append(bal)
    cute.arch.barrier()
    for q in cutlass.range_constexpr(NQ):
        e = tidx + q * nthr
        if e < E:
            base = Int32(0)
            ns = Int32(0)
            for wq in cutlass.range_constexpr(8):
                pc = ptx.popc(ptx.lds_b32(wmask + wq * 4))
                if wq < e // 32:
                    base = base + pc
                ns = ns + pc
            if e == 0:
                ptx.st_b32(rt, ns)
            if cs[q] != 0:
                slot = base + ptx.popc(bals[q] & ptx.lanemask_lt())
                ptx.st_b32(rt + Int64(RT_EXP + slot) * 4, e)
                ptx.st_b32(rt + Int64(RT_CNT + slot) * 4, cs[q])
                ptx.sts_b32(cnt + e * 4, slot)               # cnt[e] := the expert's slot (counts are in rt now)
    cute.arch.barrier()
    # ---- token lists: one thread per (token, k) pick; the order inside a slot is irrelevant to the arithmetic
    # (every token's chains are independent), so a shared-memory atomic gives each pick its position
    for q in cutlass.range_constexpr((32 * TOPK + nthr - 1) // nthr):
        i = tidx + q * nthr
        if i < M * TOPK:
            e = ptx.lds_b32(tsel + i * 4)
            slot = ptx.lds_b32(cnt + e * 4)
            pos = cute.arch.inline_ptx("atom.shared.add.u32 {$w0}, [{$r0}], 1;", write_only_types=[Int32],
                                       read_only_args=[fill + slot * 4])
            ptx.st_b32(rt + Int64(RT_TOK + slot * 32 + pos) * 4, i // TOPK)
            ptx.st_b32(rt + Int64(RT_EIX + slot * 32 + pos) * 4, i)


class Routing:
    """grid 1 x 1024 threads (warp m = token m, M <= 32). logits FP32 [M, 256], bias FP32 [256];
    wts BF16 [M, 8] (pick order), rt Int32 [RT_INTS] (see the module header)."""

    def __init__(self, scale: float = 2.5):
        assert scale == 2.5

    @cute.jit
    def __call__(self, dummy: cute.Tensor, logits: Int64, bias: Int64, wts: Int64, rt: Int64, M: Int32, stream):
        self.kernel(logits, bias, wts, rt, M).launch(grid=[1, 1, 1], block=[1024, 1, 1], stream=stream,
                                                     use_pdl=True)

    @cute.kernel
    def kernel(self, logits: Int64, bias: Int64, wts: Int64, rt: Int64, M: Int32):
        smem = cutlass.utils.SmemAllocator()
        tsel = smem.allocate_array(Int32, 32 * TOPK, byte_alignment=16).toint()
        cnt = smem.allocate_array(Int32, E, byte_alignment=16).toint()
        wmask = smem.allocate_array(Int32, 8, byte_alignment=16).toint()
        fill = smem.allocate_array(Int32, E, byte_alignment=16).toint()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        route_all(logits, bias, wts, rt, M, tsel, cnt, wmask, fill, 1024)


# ----------------------------------------------------------------------------- shared expert activation
@cute.jit
def silu_precise(g: Float32) -> Float32:
    """g / (1 + expf(-g)) exactly as nvcc compiles SGLang's act_and_mul (no fast-math): CUDA's expf range
    reduction with the + 1 fused into its final FMA, then IEEE division."""
    return cute.arch.inline_ptx(
        "{ .reg .f32 t, t2, r, r2, r3, e, d, sc; .reg .b32 tb;\n"
        "fma.rn.sat.f32 t, {$r0}, 0fBBBB989D, 0f3F000000;\n"
        "fma.rm.f32 t2, t, 0f437C0000, 0f4B400001;\n"
        "add.rn.f32 r, t2, 0fCB40007F;\n"
        "mov.b32 tb, t2;\n"
        "shl.b32 tb, tb, 23;\n"
        "mov.b32 sc, tb;\n"
        "neg.f32 r, r;\n"
        "fma.rn.f32 r2, {$r0}, 0fBFB8AA3B, r;\n"
        "fma.rn.f32 r3, {$r0}, 0fB2A57060, r2;\n"
        "ex2.approx.ftz.f32 e, r3;\n"
        "fma.rn.f32 d, sc, e, 0f3F800000;\n"
        "div.rn.f32 {$w0}, {$r0}, d; }",
        write_only_types=[Float32], read_only_args=[g])


class SiluMul:
    """out[m, i] = bf16(silu(gu[m, i]) * gu[m, 256 + i]) for m < M, i < 256 (gate | up halves). grid M x 32."""

    @cute.jit
    def __call__(self, dummy: cute.Tensor, gu: Int64, out: Int64, M: Int32, stream):
        self.kernel(gu, out).launch(grid=[M, 1, 1], block=[32, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, gu: Int64, out: Int64):
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        g0, g1, g2, g3 = ptx.ld_v4(gu + Int64(m * 512 + t * 8) * 2)
        u0, u1, u2, u3 = ptx.ld_v4(gu + Int64(m * 512 + 256 + t * 8) * 2)
        gw = [g0, g1, g2, g3]
        uw = [u0, u1, u2, u3]
        o = []
        for q in cutlass.range_constexpr(4):
            lo = fp.mul(silu_precise(ptx.bf16x2_lo(gw[q])), ptx.bf16x2_lo(uw[q]))
            hi = fp.mul(silu_precise(ptx.bf16x2_hi(gw[q])), ptx.bf16x2_hi(uw[q]))
            o.append(ptx.pack_bf16x2(lo, hi))
        ptx.st_v4(out + Int64(m * 256 + t * 8) * 2, o[0], o[1], o[2], o[3])


# ----------------------------------------------------------------------------- routed experts
def pack_up(w13):
    """[E, 512, 6144] (up 0..255 | gate 256..511 rows, unshuffled) -> [E, 32 tiles, 384 k-tiles, 32 lanes, 8]: row tile
    r = gate rows 8r .. 8r + 7 (A rows 0..7) | up rows 8r .. 8r + 7 (A rows 8..15), mma A-fragment order."""
    from .xgemm import pack_tiles
    import torch
    Ex = w13.shape[0]
    out = torch.empty(Ex, 32, 384, 32, 8, dtype=w13.dtype, device=w13.device)
    for e in range(Ex):
        up, gate = w13[e, :256], w13[e, 256:]
        w = torch.stack((gate.reshape(32, 8, H), up.reshape(32, 8, H)), dim=1).reshape(512, H)
        out[e] = pack_tiles(w).reshape(32, 384, 32, 8)
    return out


def pack_down(w2):
    """[E, 6144, 256] -> [E, 384 tiles, 16 k-tiles, 32 lanes, 8]."""
    from .xgemm import pack_tiles
    import torch
    Ex = w2.shape[0]
    out = torch.empty(Ex, 384, 16, 32, 8, dtype=w2.dtype, device=w2.device)
    for e in range(Ex):
        out[e] = pack_tiles(w2[e]).reshape(384, 16, 32, 8)
    return out


@cute.jit
def swiglu(g: Float32, u: Float32, kv: Int64) -> Float32:
    """TRT-LLM GEMM1 epilogue: clamps at +-FLT_MAX, act = (u + 0) * (g * rcp(ex2(-(g log2e)) + 1)) (unrounded)."""
    lim = FLT_MAX()
    gc = fp.max_ftz(cute.arch.inline_ptx("min.ftz.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32],
                                         read_only_args=[g, lim]), -lim)
    uc = fp.max_ftz(cute.arch.inline_ptx("min.ftz.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32],
                                         read_only_args=[u, lim]), -lim)
    e = fp.ex2_ftz(-fp.mul(gc, LOG2E_F()))
    sg = fp.mul(gc, fp.rcp_ftz(fp.add(e, ONE())))
    return fp.mul(fp.add(uc, fp.zero()), sg)


@cute.jit
def bf16sat_bits(x: Float32) -> Int32:
    w = cute.arch.inline_ptx("cvt.rn.satfinite.bf16x2.f32 {$w0}, {$r0}, {$r0};", write_only_types=[Int32],
                             read_only_args=[x])
    return w & 0xFFFF


class MoeUp:
    """CTA = (expert slot, group of R row tiles); warps 0..R-1 run the 384-step chains of their tile for up to MG
    groups of 8 tokens, warp R streams the weights + the tokens' activation slices through an ST-deep ring.
    act [M * 8, 256] BF16 at the pair's expanded index."""

    def __init__(self, M: int, R: int = 1, CH: int = 16, ST: int = 4, shared: bool = True):
        assert 384 % (3 * CH) == 0
        self.M, self.R, self.CH, self.ST = M, R, CH, ST
        self.shared = shared        # extra slot max_slots: the shared expert's gate|up (cuBLAS: 3 K splits)
        self.MG = (M + 7) // 8
        self.MMAX = self.MG * 8
        self.NT = 32 * (R + 1)
        self.TG = 32 // R
        self.NCHK = 384 // CH
        self.STW = R * CH * TILE
        self.AROW = CH * 16 + 8
        self.STA = self.MMAX * self.AROW * 2
        self.STAGE = -(-(self.STW + self.STA) // 128) * 128
        self.smem = ST * self.STAGE + 8 * 2 * ST + 64
        self.max_slots = min(E, 8 * M)
        self.G = (self.max_slots + (1 if shared else 0)) * self.TG

    @cute.jit
    def __call__(self, dummy: cute.Tensor, w: Int64, x: Int64, rt: Int64, act: Int64, gu: Int64, M: Int32, stream):
        """shared: w holds 257 experts (256 = the shared gate|up); gu [M, 512] BF16 = its gate | up output."""
        self.kernel(w, x, rt, act, gu, M).launch(grid=[self.G, 1, 1], block=[self.NT, 1, 1], smem=self.smem,
                                                 stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, w: Int64, x: Int64, rt: Int64, act: Int64, gu: Int64, M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        smem = cutlass.utils.SmemAllocator()
        ring = smem.allocate_array(cutlass.Int8, self.ST * self.STAGE, byte_alignment=128).toint()
        bars = smem.allocate_array(cutlass.Int64, 2 * self.ST, byte_alignment=8).toint()
        slot = bidx // self.TG
        tg = bidx - slot * self.TG
        if tidx == 0:
            for q in cutlass.range_constexpr(self.ST):
                ptx.mbar_init(bars + 8 * q, Int32(1))
                ptx.mbar_init(bars + 8 * (self.ST + q), Int32(self.R))
            ptx.mbar_init_fence()
        cute.arch.barrier()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        ns = ptx.ld_b32(rt)
        is_sh = slot == self.max_slots
        if (slot < ns) | is_sh:
            e = Int32(E)
            c = M
            if not is_sh:
                e = ptx.ld_b32(rt + Int64(RT_EXP + slot) * 4)
                c = ptx.ld_b32(rt + Int64(RT_CNT + slot) * 4)
            wbase = w + (Int64(e) * 32 + Int64(tg * self.R)) * Int64(384 * TILE)
            if warp == self.R:
                tok = lane
                if not is_sh:
                    tok = Int32(0)
                    if lane < c:
                        tok = ptx.ld_b32(rt + Int64(RT_TOK + slot * 32 + lane) * 4)
                for ch in cutlass.range(self.NCHK, unroll=1):
                    st = ch % self.ST
                    if ch >= self.ST:
                        ptx.mbar_wait(bars + 8 * (self.ST + st), ((ch // self.ST) - 1) & 1)
                    if lane == 0:
                        ptx.mbar_arrive_expect_tx(bars + 8 * st, Int32(self.STW) + c * Int32(self.CH * 32))
                    cute.arch.sync_warp()
                    if lane < self.R:
                        ptx.bulk_g2s(ring + st * self.STAGE + lane * (self.CH * TILE),
                                     wbase + (Int64(lane) * 384 + Int64(ch * self.CH)) * TILE, Int32(self.CH * TILE),
                                     bars + 8 * st)
                    if lane < c:
                        ptx.bulk_g2s(ring + st * self.STAGE + self.STW + lane * (self.AROW * 2),
                                     x + (Int64(tok) * H + Int64(ch * self.CH * 16)) * 2, Int32(self.CH * 32),
                                     bars + 8 * st)
            else:
                g = lane // 4
                cq = lane % 4
                acc = cute.make_rmem_tensor((4 * self.MG,), Float32)
                sv0 = cute.make_rmem_tensor((4 * self.MG,), Float32)
                sv1 = cute.make_rmem_tensor((4 * self.MG,), Float32)
                for q in cutlass.range_constexpr(4 * self.MG):
                    acc[q] = fp.zero()
                    sv0[q] = fp.zero()
                    sv1[q] = fp.zero()
                b1c = Int32(self.NCHK // 3)
                b2c = Int32(2 * (self.NCHK // 3))
                for ch in cutlass.range(self.NCHK, unroll=1):
                    if cutlass.const_expr(self.shared):
                        if is_sh:                       # the shared expert's 3 split chains (128 k-tiles each)
                            if ch == b1c:
                                for q in cutlass.range_constexpr(4 * self.MG):
                                    sv0[q] = acc[q]
                                    acc[q] = fp.zero()
                            if ch == b2c:
                                for q in cutlass.range_constexpr(4 * self.MG):
                                    sv1[q] = acc[q]
                                    acc[q] = fp.zero()
                    st = ch % self.ST
                    ptx.mbar_wait(bars + 8 * st, (ch // self.ST) & 1)
                    wb = ring + st * self.STAGE + warp * (self.CH * TILE) + lane * 16
                    ab = ring + st * self.STAGE + self.STW + (g * self.AROW + 2 * cq) * 2
                    for ii in cutlass.range_constexpr(self.CH):
                        a0, a1, a2, a3 = ptx.lds_v4(wb + ii * TILE)
                        for mg in cutlass.range_constexpr(self.MG):
                            if mg * 8 < c:
                                b0 = Int32(0)
                                b1 = Int32(0)
                                if mg * 8 + g < c:
                                    ba = ab + (mg * 8 * self.AROW + ii * 16) * 2
                                    b0 = ptx.lds_b32(ba)
                                    b1 = ptx.lds_b32(ba + 16)
                                d0, d1, d2, d3 = ptx.mma_bf16(a0, a1, a2, a3, b0, b1, acc[4 * mg], acc[4 * mg + 1],
                                                              acc[4 * mg + 2], acc[4 * mg + 3])
                                acc[4 * mg] = d0
                                acc[4 * mg + 1] = d1
                                acc[4 * mg + 2] = d2
                                acc[4 * mg + 3] = d3
                    cute.arch.sync_warp()
                    if lane == 0:
                        ptx.mbar_arrive(bars + 8 * (self.ST + st))
                # d0/d1 = gate row g (tokens 2cq, 2cq + 1), d2/d3 = up row g: intermediate i = 8 (tile) + g
                i = (tg * self.R + warp) * 8 + g
                if is_sh:
                    # cuBLAS split-K combine ((0 + p0) + p1) + p2 -> bf16, gate | up halves of gu
                    for mg in cutlass.range_constexpr(self.MG):
                        for h in cutlass.range_constexpr(2):
                            j = mg * 8 + 2 * cq + h
                            if j < c:
                                gt = fp.add(fp.add(fp.add(fp.zero(), sv0[4 * mg + h]), sv1[4 * mg + h]),
                                            acc[4 * mg + h])
                                up = fp.add(fp.add(fp.add(fp.zero(), sv0[4 * mg + 2 + h]), sv1[4 * mg + 2 + h]),
                                            acc[4 * mg + 2 + h])
                                ptx.st_b16(gu + (Int64(j) * 512 + Int64(i)) * 2, ptx.bf16_bits(gt))
                                ptx.st_b16(gu + (Int64(j) * 512 + Int64(256 + i)) * 2, ptx.bf16_bits(up))
                else:
                    for mg in cutlass.range_constexpr(self.MG):
                        for h in cutlass.range_constexpr(2):
                            j = mg * 8 + 2 * cq + h
                            if j < c:
                                eix = ptx.ld_b32(rt + Int64(RT_EIX + slot * 32 + j) * 4)
                                v = swiglu(acc[4 * mg + h], acc[4 * mg + 2 + h], rt)
                                ptx.st_b16(act + (Int64(eix) * INTER + Int64(i)) * 2, bf16sat_bits(v))


class MoeDown:
    """CTA = (expert slot, group of T row tiles of 16 outputs); W consumer warps take the group's tiles round-robin,
    each a 16-step chain over K = 256 against the expert's tokens' act rows (staged once). Warp W streams the
    weights, one stage = W tiles. g2 [M * 8, 6144] BF16 at the pair's expanded index.
    shared: one extra slot (index max_slots) is the shared expert: act = bf16(silu(g) u) of the shared gate | up
    output gu [M, 512] (SGLang act_and_mul's arithmetic, computed in the staging), weights = expert 256 of `w`,
    output rows -> sh [M, 6144] (cuBLAS's single chain over K = 256, the same structure as GEMM2)."""

    def __init__(self, M: int, W: int = 4, T: int = 16, ST: int = 4, shared: bool = True):
        assert T % W == 0 and 384 % T == 0
        self.M, self.W, self.T, self.ST = M, W, T, ST
        self.shared = shared
        self.MG = (M + 7) // 8
        self.MMAX = self.MG * 8
        self.NT = 32 * (W + 1)
        self.TG = 384 // T
        self.NSTEP = T // W
        self.STW = W * 16 * TILE
        self.AROW = 256 + 8
        self.smem = ST * self.STW + self.MMAX * self.AROW * 2 + 8 * (2 * ST + 1) + 64
        self.max_slots = min(E, 8 * M)
        self.G = (self.max_slots + (1 if shared else 0)) * self.TG

    @cute.jit
    def __call__(self, dummy: cute.Tensor, w: Int64, act: Int64, rt: Int64, g2: Int64, gu: Int64, sh: Int64, M: Int32,
                 stream):
        self.kernel(w, act, rt, g2, gu, sh, M).launch(grid=[self.G, 1, 1], block=[self.NT, 1, 1], smem=self.smem,
                                                      stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, w: Int64, act: Int64, rt: Int64, g2: Int64, gu: Int64, sh: Int64, M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        smem = cutlass.utils.SmemAllocator()
        ring = smem.allocate_array(cutlass.Int8, self.ST * self.STW, byte_alignment=128).toint()
        abuf = smem.allocate_array(cutlass.Int8, self.MMAX * self.AROW * 2, byte_alignment=128).toint()
        bars = smem.allocate_array(cutlass.Int64, 2 * self.ST + 1, byte_alignment=8).toint()
        bar_a = bars + 8 * (2 * self.ST)
        slot = bidx // self.TG
        tg = bidx - slot * self.TG
        is_sh = slot == self.max_slots
        if tidx == 0:
            for q in cutlass.range_constexpr(self.ST):
                ptx.mbar_init(bars + 8 * q, Int32(1))
                ptx.mbar_init(bars + 8 * (self.ST + q), Int32(self.W))
            ptx.mbar_init(bar_a, Int32(1))
            ptx.mbar_init_fence()
        cute.arch.barrier()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        ns = ptx.ld_b32(rt)
        if (slot < ns) | is_sh:
            e = Int32(E)
            c = M
            eix = lane
            if not is_sh:
                e = ptx.ld_b32(rt + Int64(RT_EXP + slot) * 4)
                c = ptx.ld_b32(rt + Int64(RT_CNT + slot) * 4)
                if lane < c:
                    eix = ptx.ld_b32(rt + Int64(RT_EIX + slot * 32 + lane) * 4)
            wbase = w + (Int64(e) * 384 + Int64(tg * self.T)) * Int64(16 * TILE)
            if warp == self.W:
                if not is_sh:
                    if lane == 0:
                        ptx.mbar_arrive_expect_tx(bar_a, c * Int32(512))
                    cute.arch.sync_warp()
                    if lane < c:
                        ptx.bulk_g2s(abuf + lane * (self.AROW * 2), act + Int64(eix) * (INTER * 2), Int32(512), bar_a)
                for sp in cutlass.range(self.NSTEP, unroll=1):
                    st = sp % self.ST
                    if sp >= self.ST:
                        ptx.mbar_wait(bars + 8 * (self.ST + st), ((sp // self.ST) - 1) & 1)
                    if lane == 0:
                        ptx.mbar_arrive_expect_tx(bars + 8 * st, Int32(self.STW))
                        ptx.bulk_g2s(ring + st * self.STW, wbase + Int64(sp * self.W) * (16 * TILE),
                                     Int32(self.STW), bars + 8 * st)
            else:
                g = lane // 4
                cq = lane % 4
                if is_sh:
                    # the shared expert's activation rows: bf16(silu(g) * u) (SGLang act_and_mul)
                    for i in cutlass.range((c * 32 + self.W * 32 - 1) // (self.W * 32), unroll=1):
                        q = tidx + i * (self.W * 32)
                        if q < c * 32:
                            m = q // 32
                            c8 = (q - m * 32) * 8
                            g0, g1, g2_, g3 = ptx.ld_v4(gu + Int64(m * 512 + c8) * 2)
                            u0, u1, u2, u3 = ptx.ld_v4(gu + Int64(m * 512 + 256 + c8) * 2)
                            gw = [g0, g1, g2_, g3]
                            uw = [u0, u1, u2, u3]
                            o = []
                            for k in cutlass.range_constexpr(4):
                                lo = fp.mul(silu_precise(ptx.bf16x2_lo(gw[k])), ptx.bf16x2_lo(uw[k]))
                                hi = fp.mul(silu_precise(ptx.bf16x2_hi(gw[k])), ptx.bf16x2_hi(uw[k]))
                                o.append(ptx.pack_bf16x2(lo, hi))
                            ptx.sts_v4(abuf + (m * self.AROW + c8) * 2, o[0], o[1], o[2], o[3])
                    cute.arch.barrier(barrier_id=1, number_of_threads=self.W * 32)
                else:
                    ptx.mbar_wait(bar_a, Int32(0))
                for sp in cutlass.range(self.NSTEP, unroll=1):
                    st = sp % self.ST
                    ptx.mbar_wait(bars + 8 * st, (sp // self.ST) & 1)
                    acc = cute.make_rmem_tensor((4 * self.MG,), Float32)
                    for q in cutlass.range_constexpr(4 * self.MG):
                        acc[q] = fp.zero()
                    wb = ring + st * self.STW + warp * (16 * TILE) + lane * 16
                    ab = abuf + (g * self.AROW + 2 * cq) * 2
                    for kt in cutlass.range_constexpr(16):
                        a0, a1, a2, a3 = ptx.lds_v4(wb + kt * TILE)
                        for mg in cutlass.range_constexpr(self.MG):
                            if mg * 8 < c:
                                b0 = Int32(0)
                                b1 = Int32(0)
                                if mg * 8 + g < c:
                                    ba = ab + (mg * 8 * self.AROW + kt * 16) * 2
                                    b0 = ptx.lds_b32(ba)
                                    b1 = ptx.lds_b32(ba + 16)
                                d0, d1, d2, d3 = ptx.mma_bf16(a0, a1, a2, a3, b0, b1, acc[4 * mg], acc[4 * mg + 1],
                                                              acc[4 * mg + 2], acc[4 * mg + 3])
                                acc[4 * mg] = d0
                                acc[4 * mg + 1] = d1
                                acc[4 * mg + 2] = d2
                                acc[4 * mg + 3] = d3
                    cute.arch.sync_warp()
                    if lane == 0:
                        ptx.mbar_arrive(bars + 8 * (self.ST + st))
                    n0 = (tg * self.T + sp * self.W + warp) * 16
                    for mg in cutlass.range_constexpr(self.MG):
                        for q in cutlass.range_constexpr(4):
                            j = mg * 8 + 2 * cq + (q % 2)
                            ej = ptx.shfl_idx_i32(eix, j)            # all lanes (j < 32)
                            if j < c:
                                row = n0 + g + 8 * (q // 2)
                                if is_sh:
                                    ptx.st_b16(sh + (Int64(j) * H + Int64(row)) * 2, ptx.bf16_bits(acc[4 * mg + q]))
                                else:
                                    ptx.st_b16(g2 + (Int64(ej) * H + Int64(row)) * 2, bf16sat_bits(acc[4 * mg + q]))


# ----------------------------------------------------------------------------- persistent routed experts
class MoeUpP:
    """Persistent GEMM1 (+ SwiGLU) and the shared expert's gate|up. Work item q < (ns + 1) TG: slot s = q // TG
    (s == ns: the shared expert, expert 256 of w, tokens 0 .. M-1, cuBLAS's 3 K splits), tile group tg = q % TG of
    R row tiles. CTA b runs items b, b + G, ... as ONE continuous stream of NCHK chunks per item through its
    ST-deep ring: the producer warp prefetches across item boundaries, every stage carries its item id and token
    count in shared memory. Same chains / epilogue arithmetic as MoeUp."""

    def __init__(self, M: int, R: int = 2, CH: int = 16, ST: int = 3, G: int = 296):
        assert 384 % (3 * CH) == 0 and 32 % R == 0
        self.M, self.R, self.CH, self.ST, self.G = M, R, CH, ST, G
        self.MG = (M + 7) // 8
        self.MMAX = self.MG * 8
        self.NT = 32 * (R + 1)
        self.TG = 32 // R
        self.NCHK = 384 // CH
        self.STW = R * CH * TILE
        self.AROW = CH * 16 + 8
        self.STA = self.MMAX * self.AROW * 2
        self.STAGE = -(-(self.STW + self.STA) // 128) * 128
        self.smem = ST * self.STAGE + 8 * 2 * ST + 16 * ST + 64

    @cute.jit
    def __call__(self, dummy: cute.Tensor, w: Int64, x: Int64, rt: Int64, act: Int64, gu: Int64, M: Int32, stream):
        self.kernel(w, x, rt, act, gu, M).launch(grid=[self.G, 1, 1], block=[self.NT, 1, 1], smem=self.smem,
                                                 stream=stream, use_pdl=True)

    @cute.jit
    def item_info(self, q: Int32, ns: Int32, rt: Int64, M: Int32, lane: Int32):
        """(expert, token count, this lane's token) of work item q (independent loads)."""
        s = q // self.TG
        e = Int32(E)
        c = M
        tok = lane
        if s < ns:
            e = ptx.ld_b32(rt + Int64(RT_EXP + s) * 4)
            c = ptx.ld_b32(rt + Int64(RT_CNT + s) * 4)
            tok = ptx.ld_b32(rt + Int64(RT_TOK + s * 32 + lane) * 4)
        return e, c, tok

    @cute.kernel
    def kernel(self, w: Int64, x: Int64, rt: Int64, act: Int64, gu: Int64, M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        smem = cutlass.utils.SmemAllocator()
        ring = smem.allocate_array(cutlass.Int8, self.ST * self.STAGE, byte_alignment=128).toint()
        bars = smem.allocate_array(cutlass.Int64, 2 * self.ST, byte_alignment=8).toint()
        meta = smem.allocate_array(Int32, 4 * self.ST, byte_alignment=16).toint()     # [stage] (q, c)
        if tidx == 0:
            for q in cutlass.range_constexpr(self.ST):
                ptx.mbar_init(bars + 8 * q, Int32(1))
                ptx.mbar_init(bars + 8 * (self.ST + q), Int32(self.R))
            ptx.mbar_init_fence()
        cute.arch.barrier()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        ns = ptx.ld_b32(rt)
        nq = (ns + 1) * self.TG
        nmy = Int32(0)
        if bidx < nq:
            nmy = (nq - bidx + self.G - 1) // self.G
        total = nmy * self.NCHK
        if warp == self.R:
            # item metadata is software-pipelined: item k + 1's (expert, count, tokens) are loaded while item k
            # streams (independent loads; the token list is read for all 32 lanes, entries past c are unused),
            # and its weights are L2-prefetched one chunk into item k
            e_n, c_n, tok_n = self.item_info(bidx, ns, rt, M, lane)
            e = e_n
            c = c_n
            tok = tok_n
            wbase = w
            for i in cutlass.range(total, unroll=1):
                ch = i % self.NCHK
                k = i // self.NCHK
                if ch == 0:
                    q = bidx + k * self.G
                    s = q // self.TG
                    tg = q - s * self.TG
                    e = e_n
                    c = c_n
                    tok = tok_n
                    wbase = w + (Int64(e) * 32 + Int64(tg * self.R)) * Int64(384 * TILE)
                    if k + 1 < nmy:
                        e_n, c_n, tok_n = self.item_info(q + self.G, ns, rt, M, lane)
                st = i % self.ST
                if i >= self.ST:
                    ptx.mbar_wait(bars + 8 * (self.ST + st), ((i // self.ST) - 1) & 1)
                if lane == 0:
                    ptx.sts_b32(meta + st * 16, bidx + k * self.G)
                    ptx.sts_b32(meta + st * 16 + 4, c)
                    ptx.mbar_arrive_expect_tx(bars + 8 * st, Int32(self.STW) + c * Int32(self.CH * 32))
                cute.arch.sync_warp()
                if lane < self.R:
                    ptx.bulk_g2s(ring + st * self.STAGE + lane * (self.CH * TILE),
                                 wbase + (Int64(lane) * 384 + Int64(ch * self.CH)) * TILE, Int32(self.CH * TILE),
                                 bars + 8 * st)
                if lane < c:
                    ptx.bulk_g2s(ring + st * self.STAGE + self.STW + lane * (self.AROW * 2),
                                 x + (Int64(tok) * H + Int64(ch * self.CH * 16)) * 2, Int32(self.CH * 32),
                                 bars + 8 * st)
        else:
            g = lane // 4
            cq = lane % 4
            acc = cute.make_rmem_tensor((4 * self.MG,), Float32)
            sv0 = cute.make_rmem_tensor((4 * self.MG,), Float32)
            sv1 = cute.make_rmem_tensor((4 * self.MG,), Float32)
            eixs = cute.make_rmem_tensor((2 * self.MG,), Int32)
            for q_ in cutlass.range_constexpr(4 * self.MG):
                acc[q_] = fp.zero()
                sv0[q_] = fp.zero()
                sv1[q_] = fp.zero()
            b1c = Int32(self.NCHK // 3)
            b2c = Int32(2 * (self.NCHK // 3))
            for i in cutlass.range(total, unroll=1):
                st = i % self.ST
                ptx.mbar_wait(bars + 8 * st, (i // self.ST) & 1)
                q = ptx.lds_b32(meta + st * 16)
                c = ptx.lds_b32(meta + st * 16 + 4)
                ch = i % self.NCHK
                s = q // self.TG
                tg = q - s * self.TG
                is_sh = s == ns
                if ch == 0:
                    for q_ in cutlass.range_constexpr(4 * self.MG):
                        acc[q_] = fp.zero()
                    if not is_sh:                                     # the epilogue's expanded indices, early
                        for mg in cutlass.range_constexpr(self.MG):
                            for h in cutlass.range_constexpr(2):
                                j = mg * 8 + 2 * cq + h
                                eixs[2 * mg + h] = Int32(0)
                                if j < c:
                                    eixs[2 * mg + h] = ptx.ld_b32(rt + Int64(RT_EIX + s * 32 + j) * 4)
                if is_sh:                                             # the shared expert's 3 split chains
                    if ch == b1c:
                        for q_ in cutlass.range_constexpr(4 * self.MG):
                            sv0[q_] = acc[q_]
                            acc[q_] = fp.zero()
                    if ch == b2c:
                        for q_ in cutlass.range_constexpr(4 * self.MG):
                            sv1[q_] = acc[q_]
                            acc[q_] = fp.zero()
                wb = ring + st * self.STAGE + warp * (self.CH * TILE) + lane * 16
                ab = ring + st * self.STAGE + self.STW + (g * self.AROW + 2 * cq) * 2
                for mg in cutlass.range_constexpr(self.MG):
                    if mg * 8 < c:
                        # the stage's fragments first, then the chained MMAs (see xgemm)
                        avs = []
                        bvs = []
                        for ii in cutlass.range_constexpr(self.CH):
                            a0, a1, a2, a3 = ptx.lds_v4(wb + ii * TILE)
                            avs.append((a0, a1, a2, a3))
                            b0, b1 = ptx.lds_b32x2_pred(ab + (mg * 8 * self.AROW + ii * 16) * 2, mg * 8 + g < c)
                            bvs.append((b0, b1))
                        for ii in cutlass.range_constexpr(self.CH):
                            d0, d1, d2, d3 = ptx.mma_bf16(avs[ii][0], avs[ii][1], avs[ii][2], avs[ii][3], bvs[ii][0],
                                                          bvs[ii][1], acc[4 * mg], acc[4 * mg + 1], acc[4 * mg + 2],
                                                          acc[4 * mg + 3])
                            acc[4 * mg] = d0
                            acc[4 * mg + 1] = d1
                            acc[4 * mg + 2] = d2
                            acc[4 * mg + 3] = d3
                cute.arch.sync_warp()
                if lane == 0:
                    ptx.mbar_arrive(bars + 8 * (self.ST + st))
                if ch == self.NCHK - 1:
                    i_ = (tg * self.R + warp) * 8 + g
                    if is_sh:
                        for mg in cutlass.range_constexpr(self.MG):
                            for h in cutlass.range_constexpr(2):
                                j = mg * 8 + 2 * cq + h
                                if j < c:
                                    gt = fp.add(fp.add(fp.add(fp.zero(), sv0[4 * mg + h]), sv1[4 * mg + h]),
                                                acc[4 * mg + h])
                                    up = fp.add(fp.add(fp.add(fp.zero(), sv0[4 * mg + 2 + h]), sv1[4 * mg + 2 + h]),
                                                acc[4 * mg + 2 + h])
                                    ptx.st_b16(gu + (Int64(j) * 512 + Int64(i_)) * 2, ptx.bf16_bits(gt))
                                    ptx.st_b16(gu + (Int64(j) * 512 + Int64(256 + i_)) * 2, ptx.bf16_bits(up))
                    else:
                        for mg in cutlass.range_constexpr(self.MG):
                            for h in cutlass.range_constexpr(2):
                                j = mg * 8 + 2 * cq + h
                                if j < c:
                                    v = swiglu(acc[4 * mg + h], acc[4 * mg + 2 + h], rt)
                                    ptx.st_b16(act + (Int64(eixs[2 * mg + h]) * INTER + Int64(i_)) * 2,
                                               bf16sat_bits(v))


class MoeDownP:
    """Persistent GEMM2 and the shared expert's down projection. Work item q < (ns + 1) TG: slot s = q // TG
    (s == ns: the shared expert: its act rows = bf16(silu(g) u) of gu, computed by the consumers; output -> sh),
    tile group tg = q % TG of T row tiles. The item's act rows are staged once (double-buffered by item parity, the
    producer copies routed rows, the consumers compute the shared ones); the weights stream through the ring, one
    stage = W tiles (one per consumer warp, a 16-step chain over K = 256 each)."""

    def __init__(self, M: int, W: int = 4, T: int = 16, ST: int = 4, G: int = 296):
        assert T % W == 0 and 384 % T == 0
        self.M, self.W, self.T, self.ST, self.G = M, W, T, ST, G
        self.MG = (M + 7) // 8
        self.MMAX = self.MG * 8
        self.NT = 32 * (W + 1)
        self.TG = 384 // T
        self.NSTEP = T // W
        self.STW = W * 16 * TILE
        self.AROW = 256 + 8
        self.ABUF = -(-(self.MMAX * self.AROW * 2) // 128) * 128
        self.smem = ST * self.STW + 2 * self.ABUF + 8 * (2 * ST + 4) + 64

    @cute.jit
    def __call__(self, dummy: cute.Tensor, w: Int64, act: Int64, rt: Int64, g2: Int64, gu: Int64, sh: Int64, M: Int32,
                 stream):
        self.kernel(w, act, rt, g2, gu, sh, M).launch(grid=[self.G, 1, 1], block=[self.NT, 1, 1], smem=self.smem,
                                                      stream=stream, use_pdl=True)

    @cute.jit
    def item_info(self, q: Int32, ns: Int32, rt: Int64, M: Int32, lane: Int32):
        """(expert, token count, this lane's expanded index) of work item q (independent loads)."""
        s = q // self.TG
        e = Int32(E)
        c = M
        eix = lane
        if s < ns:
            e = ptx.ld_b32(rt + Int64(RT_EXP + s) * 4)
            c = ptx.ld_b32(rt + Int64(RT_CNT + s) * 4)
            eix = ptx.ld_b32(rt + Int64(RT_EIX + s * 32 + lane) * 4)
        return e, c, eix

    @cute.kernel
    def kernel(self, w: Int64, act: Int64, rt: Int64, g2: Int64, gu: Int64, sh: Int64, M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        smem = cutlass.utils.SmemAllocator()
        ring = smem.allocate_array(cutlass.Int8, self.ST * self.STW, byte_alignment=128).toint()
        abuf = smem.allocate_array(cutlass.Int8, 2 * self.ABUF, byte_alignment=128).toint()
        bars = smem.allocate_array(cutlass.Int64, 2 * self.ST + 4, byte_alignment=8).toint()
        afull = bars + 8 * (2 * self.ST)          # [2] act staged (producer: tx / plain arrive)
        aempty = afull + 16                       # [2] act consumed (W arrivals)
        if tidx == 0:
            for q in cutlass.range_constexpr(self.ST):
                ptx.mbar_init(bars + 8 * q, Int32(1))
                ptx.mbar_init(bars + 8 * (self.ST + q), Int32(self.W))
            for q in cutlass.range_constexpr(2):
                ptx.mbar_init(afull + 8 * q, Int32(1))
                ptx.mbar_init(aempty + 8 * q, Int32(self.W))
            ptx.mbar_init_fence()
        cute.arch.barrier()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        ns = ptx.ld_b32(rt)
        nq = (ns + 1) * self.TG
        nmy = Int32(0)
        if bidx < nq:
            nmy = (nq - bidx + self.G - 1) // self.G
        if warp == self.W:
            i = Int32(0)                                       # running ring stage
            e_n, c_n, x_n = self.item_info(bidx, ns, rt, M, lane)
            for k in cutlass.range(nmy, unroll=1):
                q = bidx + k * self.G
                s = q // self.TG
                tg = q - s * self.TG
                buf = k % 2
                e = e_n
                c = c_n
                eix = x_n
                if k + 1 < nmy:
                    e_n, c_n, x_n = self.item_info(q + self.G, ns, rt, M, lane)
                wbase = w + (Int64(e) * 384 + Int64(tg * self.T)) * Int64(16 * TILE)
                if k >= 2:
                    ptx.mbar_wait(aempty + 8 * buf, ((k // 2) - 1) & 1)
                if s < ns:
                    if lane == 0:
                        ptx.mbar_arrive_expect_tx(afull + 8 * buf, c * Int32(512))
                    cute.arch.sync_warp()
                    if lane < c:
                        ptx.bulk_g2s(abuf + buf * self.ABUF + lane * (self.AROW * 2), act + Int64(eix) * (INTER * 2),
                                     Int32(512), afull + 8 * buf)
                else:
                    if lane == 0:
                        ptx.mbar_arrive(afull + 8 * buf)
                for sp in cutlass.range(self.NSTEP, unroll=1):
                    st = i % self.ST
                    if i >= self.ST:
                        ptx.mbar_wait(bars + 8 * (self.ST + st), ((i // self.ST) - 1) & 1)
                    if lane == 0:
                        ptx.mbar_arrive_expect_tx(bars + 8 * st, Int32(self.STW))
                        ptx.bulk_g2s(ring + st * self.STW, wbase + Int64(sp * self.W) * (16 * TILE),
                                     Int32(self.STW), bars + 8 * st)
                    i = i + 1
        else:
            g = lane // 4
            cq = lane % 4
            i = Int32(0)
            for k in cutlass.range(nmy, unroll=1):
                q = bidx + k * self.G
                s = q // self.TG
                tg = q - s * self.TG
                buf = k % 2
                is_sh = s == ns
                c = M
                eix = lane
                if not is_sh:                                     # independent loads, overlapped by the wait
                    c = ptx.ld_b32(rt + Int64(RT_CNT + s) * 4)
                    eix = ptx.ld_b32(rt + Int64(RT_EIX + s * 32 + lane) * 4)
                ptx.mbar_wait(afull + 8 * buf, (k // 2) & 1)
                ab0 = abuf + buf * self.ABUF
                if is_sh:
                    # the shared expert's act rows: bf16(silu(g) * u) (SGLang act_and_mul), all consumer warps
                    for it in cutlass.range((self.MMAX * 32 + self.W * 32 - 1) // (self.W * 32), unroll=1):
                        qq = tidx + it * (self.W * 32)
                        if qq < c * 32:
                            m = qq // 32
                            c8 = (qq - m * 32) * 8
                            g0, g1, g2_, g3 = ptx.ld_v4_cg(gu + Int64(m * 512 + c8) * 2)
                            u0, u1, u2, u3 = ptx.ld_v4_cg(gu + Int64(m * 512 + 256 + c8) * 2)
                            gw = [g0, g1, g2_, g3]
                            uw = [u0, u1, u2, u3]
                            o = []
                            for kk in cutlass.range_constexpr(4):
                                lo = fp.mul(silu_precise(ptx.bf16x2_lo(gw[kk])), ptx.bf16x2_lo(uw[kk]))
                                hi = fp.mul(silu_precise(ptx.bf16x2_hi(gw[kk])), ptx.bf16x2_hi(uw[kk]))
                                o.append(ptx.pack_bf16x2(lo, hi))
                            ptx.sts_v4(ab0 + (m * self.AROW + c8) * 2, o[0], o[1], o[2], o[3])
                    cute.arch.barrier(barrier_id=1, number_of_threads=self.W * 32)
                for sp in cutlass.range(self.NSTEP, unroll=1):
                    st = i % self.ST
                    ptx.mbar_wait(bars + 8 * st, (i // self.ST) & 1)
                    acc = cute.make_rmem_tensor((4 * self.MG,), Float32)
                    for q_ in cutlass.range_constexpr(4 * self.MG):
                        acc[q_] = fp.zero()
                    wb = ring + st * self.STW + warp * (16 * TILE) + lane * 16
                    ab = ab0 + (g * self.AROW + 2 * cq) * 2
                    for mg in cutlass.range_constexpr(self.MG):
                        if mg * 8 < c:
                            for half in cutlass.range_constexpr(2):          # 8 k-tiles of fragments at a time
                                avs = []
                                bvs = []
                                for kk in cutlass.range_constexpr(8):
                                    kt = half * 8 + kk
                                    a0, a1, a2, a3 = ptx.lds_v4(wb + kt * TILE)
                                    avs.append((a0, a1, a2, a3))
                                    b0, b1 = ptx.lds_b32x2_pred(ab + (mg * 8 * self.AROW + kt * 16) * 2,
                                                                mg * 8 + g < c)
                                    bvs.append((b0, b1))
                                for kk in cutlass.range_constexpr(8):
                                    d0, d1, d2, d3 = ptx.mma_bf16(avs[kk][0], avs[kk][1], avs[kk][2], avs[kk][3],
                                                                  bvs[kk][0], bvs[kk][1], acc[4 * mg], acc[4 * mg + 1],
                                                                  acc[4 * mg + 2], acc[4 * mg + 3])
                                    acc[4 * mg] = d0
                                    acc[4 * mg + 1] = d1
                                    acc[4 * mg + 2] = d2
                                    acc[4 * mg + 3] = d3
                    cute.arch.sync_warp()
                    if lane == 0:
                        ptx.mbar_arrive(bars + 8 * (self.ST + st))
                    n0 = (tg * self.T + sp * self.W + warp) * 16
                    for mg in cutlass.range_constexpr(self.MG):
                        for q_ in cutlass.range_constexpr(4):
                            j = mg * 8 + 2 * cq + (q_ % 2)
                            ej = ptx.shfl_idx_i32(eix, j)            # all lanes (j < 32)
                            if j < c:
                                row = n0 + g + 8 * (q_ // 2)
                                if is_sh:
                                    ptx.st_b16(sh + (Int64(j) * H + Int64(row)) * 2, ptx.bf16_bits(acc[4 * mg + q_]))
                                else:
                                    ptx.st_b16(g2 + (Int64(ej) * H + Int64(row)) * 2, bf16sat_bits(acc[4 * mg + q_]))
                    i = i + 1
                cute.arch.sync_warp()
                if lane == 0:
                    ptx.mbar_arrive(aempty + 8 * buf)

