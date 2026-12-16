"""The NextN layer's BF16 MoE (routed experts + shared expert) at TP8: this rank's 256-wide slice of every expert's
2048 intermediate, for M <= 128 rows, as CuTe-DSL kernels (Blackwell tcgen05, TMA, PDL).

    rs     GemmSwapAB (gemm.py): [router (256 rows) | shared gate | shared up (2 x 256 rows)] x normed -> fp32 [M, 768]
    route  one CTA: sigmoid + bias top-8 (TRT-LLM's tie rule: larger key, then smaller expert id), weights
           sig / sum(sig) * routed_scale; per-expert token sets -> 16-aligned slot segments (ascending expert id,
           ascending token); slot -> (token, weight); the shared expert = expert 256 with every token at weight 1, its
           activation rows h[seg_sh + m] = bf16(silu(bf16 g) * bf16 u) from rs
    g1     grouped GEMM1 (persistent, warp-specialized, swap-AB): items (routed expert, W13 tile of 128 gate | up rows);
           A = the tile (TMA, pre-tiled 16 KB boxes), B = the expert's token rows of normed gathered by TMA
           tile::gather4 (16-token chunks = MMA N); the whole K = 6144 in one fp32 accumulation chain per output
           (as the reference's TRT-LLM GEMM1), stored into gu[slot, 512]
    act    h[slot, i] = bf16(silu(gu[slot, i]) * gu[slot, 256 + i]) for the routed slots
    g2     grouped GEMM2 (persistent): items (expert incl. shared, W2 tile of 128 output rows), K = 256; B = the
           expert's h rows (plain TMA); y[slot, :] = bf16(acc) (the routed pairs' and the shared expert's rows; the
           final seam applies TRT-LLM's finalize: the k-ordered bf16-weight FMA chain, then the shared bf16 add)

Expert weights are re-laid out once in prepare (see pack_experts): the routed w13 / w2 come in FlashInfer's TRT-LLM
shuffled BlockMajorK layout (glm52/weights.py bf16_experts_for_trtllm); they are unshuffled (the inverse permutation
is checked against the forward one) and tiled as [tile][k-block][128 rows][64] so every TMA box is 16 contiguous KB.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05

from . import fp, ptx
from .mla_union import gather4, tma_desc_addr

H = 6144
E = 256                 # routed experts
NEX = E + 1             # + the shared expert (index 256)
TOPK_E = 8
INTER = 256             # this rank's intermediate slice
MMAX = 128
SLOTS = 5120 + 128      # >= sum over experts of ceil16(cnt) (<= 8 M + 16 E = 5120), then the shared expert's rows
SH0 = SLOTS - MMAX      # the shared expert's slots / rows: SH0 + m (fixed: meta[1] = SH0)
LOG2E = 1.4426950408889634
BK = 64
# the expert weights (1.6 GB at M = 120) stream through L2 once per call: evict-first (CUTLASS CacheHintSm90
# EVICT_FIRST), so they do not push the per-call dense weights / activations out of L2
L2_EVICT_FIRST = 0x12F0000000000000

# meta words (int32): [0] nexp (active routed experts), [1] routed slots (16-aligned), [2] total slots
META = 4
# the final seam's routing table (int32 words): [m * 8 + k] = slot of token m's k-th expert, then at TAB_W the bf16-
# rounded weights (fp32 bits)
TAB_W = 8 * MMAX
TAB = 2 * TAB_W


# ----------------------------------------------------------------------------- weight re-layout (prepare)
_BLK32 = [0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27,
          4, 12, 20, 28, 5, 13, 21, 29, 6, 14, 22, 30, 7, 15, 23, 31]


def _shuffle_rows(n):
    """FlashInfer's get_shuffle_matrix_a_row_indices(epilogue_tile_m=128): new row -> old row (mtp_draft/kernel.py)."""
    old = torch.arange(n, dtype=torch.long)
    new = (old // 32) * 32 + torch.tensor(_BLK32, dtype=torch.long)[old % 32]
    idx = torch.empty(n, dtype=torch.long)
    idx[new] = old
    return idx


def _gated_rows(n):
    """FlashInfer's get_reorder_rows_for_gated_act_gemm_row_indices: [r0, rN/2, r1, rN/2+1, ...]."""
    rows = torch.arange(n, dtype=torch.long)
    out = torch.empty(n, dtype=torch.long)
    out[0::2] = rows[: n // 2]
    out[1::2] = rows[n // 2:]
    return out


def unshuffle_w13_one(w13e):
    """[96, 512, 64] block-major shuffled (up | gate) -> [512, 6144] in (up | gate) row order (one expert)."""
    nb, n, bk = w13e.shape
    rows = _gated_rows(n)[_shuffle_rows(n)].to(w13e.device)
    out = torch.empty(n, nb * bk, dtype=w13e.dtype, device=w13e.device)
    out[rows] = w13e.permute(1, 0, 2).reshape(n, nb * bk)
    return out


def unshuffle_w2_one(w2e):
    """[4, 6144, 64] block-major shuffled -> [6144, 256] (one expert)."""
    nb, n, bk = w2e.shape
    rows = _shuffle_rows(n).to(w2e.device)
    out = torch.empty(n, nb * bk, dtype=w2e.dtype, device=w2e.device)
    out[rows] = w2e.permute(1, 0, 2).reshape(n, nb * bk)
    return out


def _check_inverse(w13e, w2e, up_gate, down):
    """The forward TRT-LLM layout transform (glm52/weights.py bf16_experts_for_trtllm) applied to our unshuffled
    matrices must reproduce the stored ones bit for bit."""
    from flashinfer.fused_moe.core import (_maybe_get_cached_w3_w1_permute_indices, get_w2_permute_indices_with_cache,
                                           convert_to_block_layout)
    cache = {}
    r13 = _maybe_get_cached_w3_w1_permute_indices(cache, up_gate.view(torch.uint8), 128, is_gated_act_gemm=True)
    r2 = get_w2_permute_indices_with_cache(cache, down.view(torch.uint8), 128)
    t13 = convert_to_block_layout(up_gate.view(torch.uint8)[r13.to(up_gate.device)].contiguous(), 128)
    t2 = convert_to_block_layout(down.view(torch.uint8)[r2.to(down.device)].contiguous(), 128)
    assert torch.equal(t13.view(torch.bfloat16).view(w13e.shape), w13e), "w13 unshuffle is not the inverse"
    assert torch.equal(t2.view(torch.bfloat16).view(w2e.shape), w2e), "w2 unshuffle is not the inverse"


def tile_rows(w):
    """[N, K] (N % 128 == 0, K % 64 == 0) -> [N / 128, K / 64, 128, 64] contiguous."""
    N, K = w.shape
    return w.view(N // 128, 128, K // BK, BK).permute(0, 2, 1, 3).contiguous()


def pack_experts(mlp, dev):
    """W1t [E * 4 tiles, 96, 128, 64]: per routed expert the gated tiles t = 0..3: rows (gate 64 t .. 64 t + 63, up
    64 t .. 64 t + 63) -- one tile's accumulator holds both halves of 64 SwiGLU outputs (Grouped mode 1);
    W2t [(E + 1) * 48 tiles, 4, 128, 64]: per expert (the shared one last) its down rows in 48 tiles."""
    w13, w2 = mlp.w13, mlp.w2
    assert w13.shape == (E, 96, 512, 64) and w2.shape == (E, 4, H, 64), (w13.shape, w2.shape)
    W1t = torch.empty(E * 4, 96, 128, BK, dtype=torch.bfloat16, device=dev)
    W2t = torch.empty(NEX * 48, 4, 128, BK, dtype=torch.bfloat16, device=dev)
    for e in range(E):
        ug = unshuffle_w13_one(w13[e])                       # rows 0..255 up, 256..511 gate
        dn = unshuffle_w2_one(w2[e])
        if e in (0, E - 1):
            _check_inverse(w13[e], w2[e], ug, dn)
        gate, up = ug[INTER:], ug[:INTER]
        gated = torch.stack((gate.view(4, 64, H), up.view(4, 64, H)), dim=1).reshape(2 * INTER, H)
        W1t[4 * e: 4 * e + 4] = tile_rows(gated)
        W2t[48 * e: 48 * e + 48] = tile_rows(dn)
    sd = mlp.shared_down.weight
    assert sd.shape == (H, INTER)
    W2t[48 * E:] = tile_rows(sd.contiguous())
    return W1t, W2t


# ----------------------------------------------------------------------------- the routing kernel
@cute.jit
def _sigmoid(x: Float32) -> Float32:
    """TRT-LLM routing's sigmoid_accurate: 0.5 * tanhf(0.5 x) + 0.5 (libdevice tanhf; the mul-add contracted)."""
    t = cute.math.tanh(x * Float32(0.5))
    return cute.arch.inline_ptx("fma.rn.ftz.f32 {$w0}, {$r0}, 0f3F000000, 0f3F000000;", write_only_types=[Float32],
                                read_only_args=[t])


@cute.jit
def _div_full(a: Float32, b: Float32) -> Float32:
    """a / b as nvcc -use_fast_math compiles it (div.full.ftz.f32)."""
    return cute.arch.inline_ptx("div.full.ftz.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32],
                                read_only_args=[a, b])


def silu_mul_trt(g, u):
    """TRT-LLM gen GEMM1's swiGlu epilogue (the reference's Bmm_..._swiGlu cubin, SASS; alpha 1, beta 0, no limit):
    (u + 0) * (g * rcp.approx(ex2.approx(-(g * log2e)) + 1)), FP32 (the caller rounds: satfinite bf16)."""
    return cute.arch.inline_ptx(
        "{ .reg .f32 t, e, r, s, v; mul.rn.f32 t, {$r0}, 0f3FB8AA3B; neg.f32 t, t; ex2.approx.ftz.f32 e, t; "
        "add.rn.f32 e, e, 0f3F800000; rcp.approx.ftz.f32 r, e; mul.rn.f32 s, {$r0}, r; add.rn.f32 v, {$r1}, 0f00000000; "
        "mul.rn.f32 {$w0}, v, s; }", write_only_types=[Float32], read_only_args=[g, u])


def silu_sgl(g):
    """sglang act_and_mul's silu (SASS): g / (1 + expf(-g)) with CUDA's accurate expf, its final 2^j scaling FMA
    absorbing the + 1, and an IEEE division."""
    return cute.arch.inline_ptx(
        "{ .reg .f32 t, j, nj, r, p, d; .reg .b32 sc; "
        "fma.rn.sat.f32 t, {$r0}, 0fBBBB989D, 0f3F000000; fma.rm.f32 t, t, 0f437C0000, 0f4B400001; "
        "add.rn.f32 j, t, 0fCB40007F; mov.b32 sc, t; shl.b32 sc, sc, 23; neg.f32 nj, j; "
        "fma.rn.f32 r, {$r0}, 0fBFB8AA3B, nj; fma.rn.f32 r, {$r0}, 0fB2A57060, r; ex2.approx.ftz.f32 p, r; "
        "mov.b32 d, sc; fma.rn.f32 d, d, p, 0f3F800000; div.rn.f32 {$w0}, {$r0}, d; }",
        write_only_types=[Float32], read_only_args=[g])


class RouterSimt:
    """The router logits for M <= 16 as the reference's dsv3_router_gemm computes them (SASS): one CTA of 128 threads
    per expert n; thread t accumulates, per token m, the FMA chain over k = 1024 ki + 8 t + j (ki = 0..5, j = 0..7)
    from 0; butterfly 16, 8, 4, 2, 1 per warp; the 4 warp sums added in order from 0 -> fp32 rs[m * 768 + n]."""
    NT = 128
    MT = 16

    @cute.jit
    def __call__(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, M: Int32, stream):
        self.kernel(W, X, Y, M).launch(grid=[E, 1, 1], block=[self.NT, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, M: Int32):
        tid, _, _ = cute.arch.thread_idx()
        n, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((self.MT * 4,)), byte_alignment=16)
        # the expert's weight slices (constant) before the PDL wait
        bw = []
        for ki in cutlass.range_constexpr(H // 1024):
            bv = cute.make_rmem_tensor((8,), BFloat16)
            cute.autovec_copy(cute.make_tensor((W.iterator + (n * H + ki * 1024 + tid * 8)).align(16),
                                               cute.make_layout((8,))), bv)
            bw.append(bv)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        z = fp.zero()
        acc = [z for _ in range(self.MT)]
        for ki in cutlass.range_constexpr(H // 1024):
            for m in cutlass.range_constexpr(self.MT):
                if m < M:
                    av = cute.make_rmem_tensor((8,), BFloat16)
                    cute.autovec_copy(cute.make_tensor((X.iterator + (m * H + ki * 1024 + tid * 8)).align(16),
                                                       cute.make_layout((8,))), av)
                    a = acc[m]
                    for j in cutlass.range_constexpr(8):
                        a = fp.fma(av[j].to(Float32), bw[ki][j].to(Float32), a)
                    acc[m] = a
        for m in cutlass.range_constexpr(self.MT):
            if m < M:
                sm = fp.bfly_sum(acc[m], masks=(16, 8, 4, 2, 1))
                if lane == 0:
                    red[m * 4 + warp] = sm
        cute.arch.barrier()
        if (warp == 0) & (lane < M):
            f = fp.add_imm(red[lane * 4], 0.0)
            for w in cutlass.range_constexpr(1, 4):
                f = fp.add(f, red[lane * 4 + w])
            Y[lane * 768 + n] = f


@cute.jit
def _ld_cluster_b32(addr: Int32, rank: Int32) -> Int32:
    """ld.shared::cluster of the 32-bit word at shared address `addr` of cluster CTA `rank`."""
    return cute.arch.inline_ptx("{ .reg .u32 a; mapa.shared::cluster.u32 a, {$r0}, {$r1}; "
                                "ld.shared::cluster.b32 {$w0}, [a]; }", write_only_types=[Int32],
                                read_only_args=[addr, rank])


class Route:
    """A cluster of C CTAs x NT threads (32 warps): warp w of CTA r routes token r * 32 + w (one token per warp up to
    M = 128). Inputs: rs fp32 [M, 768] (router logits | shared gate | shared up), the router bias fp32 [256].
    Outputs: meta, explist [257] (active routed experts ascending, then 256), seg / cnt [257], slot_tok [SLOTS], the
    routing table tab (TAB words), the shared expert's activation rows h[SH0 + m] (ranks 1..3). Each CTA keeps its
    tokens' selections and its word of every expert's token mask in its own shared memory; after one cluster barrier
    CTA 0 gathers them (DSMEM) and builds the segments / slots."""
    NT = 1024
    NW = NT // 32
    C = MMAX // 32

    def __init__(self, scale: float):
        self.scale = float(scale)

    @cute.jit
    def __call__(self, dummy: cute.Tensor, rs: Int64, bias: Int64, meta: Int64, explist: Int64, seg: Int64, cnt: Int64,
                 slot_tok: Int64, tab: Int64, h: Int64, M: Int32, stream):
        self.kernel(rs, bias, meta, explist, seg, cnt, slot_tok, tab, h, M).launch(
            grid=[self.C, 1, 1], block=[self.NT, 1, 1], cluster=[self.C, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, rs: Int64, bias: Int64, meta: Int64, explist: Int64, seg: Int64, cnt: Int64, slot_tok: Int64,
               tab: Int64, h: Int64, M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        warp = tidx // 32
        rank = cute.arch.block_idx_in_cluster()
        smem = cutlass.utils.SmemAllocator()
        tsel = smem.allocate_array(Int32, 32 * TOPK_E, byte_alignment=16).toint()   # this CTA's tokens
        tw = smem.allocate_array(Float32, 32 * TOPK_E, byte_alignment=16).toint()
        tmask = smem.allocate_array(Int32, E * 4, byte_alignment=16).toint()      # [expert][4 words of token bits]
        segs = smem.allocate_array(Int32, E + 4, byte_alignment=16).toint()
        wsum = smem.allocate_array(Int32, 2 * self.NW + 4, byte_alignment=16).toint()
        cute.arch.griddepcontrol_launch_dependents()
        bv = []
        for i in cutlass.range_constexpr(8):                       # this lane's 8 biases (constant)
            bv.append(ptx.ld_f32_nc(bias + Int64(lane + 32 * i) * 4))
        if tidx < E:
            ptx.sts_b32(tmask + (tidx * 4 + rank) * 4, Int32(0))    # this CTA's word of every expert's mask
        cute.arch.griddepcontrol_wait()
        cute.arch.barrier()
        # ---- phase 1: warp w routes token m = 32 rank + w (the mtp_draft route_cta recipe per token)
        m = rank * 32 + warp
        if m < M:
            sg = cute.make_rmem_tensor((8,), Float32)
            key = cute.make_rmem_tensor((8,), Int32)
            lv = []
            for i in cutlass.range_constexpr(8):
                lv.append(ptx.ld_f32_cg(rs + Int64(m * 768 + lane + 32 * i) * 4))
            for i in cutlass.range_constexpr(8):
                sv = _sigmoid(lv[i])
                sg[i] = sv
                b = (sv + bv[i]).bitcast(Int32)
                key[i] = b ^ (Int32(-1) if b < 0 else Int32(-2147483648))
            wk = Float32(0.0)
            ek = Int32(0)
            for k in cutlass.range_constexpr(TOPK_E):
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
                wsig = Float32(0.0)
                if (we & 31) == lane:
                    wi = we >> 5
                    for i in cutlass.range_constexpr(8):
                        if wi == i:
                            wsig = sg[i]
                            key[i] = Int32(0)              # below every real key: never selected again
                wsig = ptx.shfl_idx_f32(wsig, we & 31)
                if lane == k:
                    wk = wsig
                    ek = we
            # TRT-LLM's ScaledSumNormalize: lane k < 8 holds sigmoid(raw) of its expert, the sum is cg::reduce's
            # xor butterfly over the warp (zeros beyond lane 7), w = sig * scale / sum, stored as the bf16 weight
            ssum = wk
            for d in cutlass.range_constexpr(5):
                ssum = ssum + ptx.shfl_xor_f32(ssum, Int32(16 >> d))
            if lane < TOPK_E:
                ptx.sts_b32(tsel + (warp * TOPK_E + lane) * 4, ek)
                ptx.sts_f32(tw + (warp * TOPK_E + lane) * 4, ptx.round_bf16(_div_full(wk * Float32(self.scale), ssum)))
                cute.arch.inline_ptx("red.shared.or.b32 [{$r0}], {$r1};",
                                     read_only_args=[tmask + (ek * 4 + rank) * 4, Int32(1) << warp])
        # every CTA's selections / mask words visible to CTA 0 (release / acquire); ranks 1..3 compute the shared
        # expert's activation rows h[SH0 + m] (sglang silu_and_mul of the bf16 gate | up) before their wait
        cute.arch.cluster_arrive()
        if rank != 0:
            nt3 = (self.C - 1) * self.NT
            for q in cutlass.range((rank - 1) * self.NT + tidx, M * (INTER // 4), nt3, unroll=1):
                m = q // (INTER // 4)
                i4 = (q - m * (INTER // 4)) * 4
                g0, g1, g2, g3 = ptx.ld_v4_f32_cg(rs + Int64(m * 768 + E + i4) * 4)
                u0, u1, u2, u3 = ptx.ld_v4_f32_cg(rs + Int64(m * 768 + E + INTER + i4) * 4)
                gs = [g0, g1, g2, g3]
                us = [u0, u1, u2, u3]
                o = []
                for j in cutlass.range_constexpr(4):
                    o.append(fp.mul(ptx.round_bf16(us[j]), silu_sgl(ptx.round_bf16(gs[j]))))
                ptx.st_v2(h + Int64((SH0 + m) * INTER + i4) * 2, ptx.pack_bf16x2(o[0], o[1]),
                          ptx.pack_bf16x2(o[2], o[3]))
        cute.arch.cluster_wait()
        if rank == 0:
            # ---- phase 2: thread e < 256: gather the expert's 4 mask words, count, 16-aligned segment offset
            # (ascending e), active index
            c = Int32(0)
            if tidx < E:
                w0 = ptx.lds_b32(tmask + (tidx * 4) * 4)
                w1 = _ld_cluster_b32(tmask + (tidx * 4 + 1) * 4, Int32(1))
                w2 = _ld_cluster_b32(tmask + (tidx * 4 + 2) * 4, Int32(2))
                w3 = _ld_cluster_b32(tmask + (tidx * 4 + 3) * 4, Int32(3))
                ptx.sts_b32(tmask + (tidx * 4 + 1) * 4, w1)
                ptx.sts_b32(tmask + (tidx * 4 + 2) * 4, w2)
                ptx.sts_b32(tmask + (tidx * 4 + 3) * 4, w3)
                c = ptx.popc(w0) + ptx.popc(w1) + ptx.popc(w2) + ptx.popc(w3)
            padded = ((c + 15) >> 4) << 4
            act = Int32(1) if c > 0 else Int32(0)
            packed = padded | (act << 20)                            # padded < 2^13 per expert, sums < 2^20
            incl = ptx.warp_incl_scan(packed, lane)
            if lane == 31:
                ptx.sts_b32(wsum + warp * 4, incl)
            cute.arch.barrier()
            wpre = Int32(0)
            tot = Int32(0)
            for w in cutlass.range_constexpr(E // 32):
                v = ptx.lds_b32(wsum + w * 4)
                if w < warp:
                    wpre = wpre + v
                tot = tot + v
            excl = wpre + incl - packed
            s_routed = tot & 0xFFFFF
            nexp = tot >> 20
            if tidx < E:
                sg0 = excl & 0xFFFFF
                ix = excl >> 20
                ptx.sts_b32(segs + tidx * 4, sg0)
                ptx.st_b32(seg + Int64(tidx) * 4, sg0)
                ptx.st_b32(cnt + Int64(tidx) * 4, c)
                if c > 0:
                    ptx.st_b32(explist + Int64(ix) * 4, tidx)
                # this expert's pad slots
                for j in cutlass.range(c, padded, unroll=1):
                    ptx.st_b32(slot_tok + Int64(sg0 + j) * 4, Int32(0))
            if tidx == 0:
                ptx.st_b32(meta, nexp)
                ptx.st_b32(meta + 4, Int32(SH0))                       # the shared expert's rows
                ptx.st_b32(meta + 8, s_routed)                         # (the routed slots)
                ptx.st_b32(explist + Int64(nexp) * 4, Int32(E))
                ptx.st_b32(seg + Int64(E) * 4, Int32(SH0))
                ptx.st_b32(cnt + Int64(E) * 4, M)
            cute.arch.barrier()
            # ---- phase 3: the slots of the routed pairs (rank of the token among its expert's tokens); pair q of
            # token m lives in CTA m >> 5
            for q in cutlass.range(tidx, M * TOPK_E, self.NT, unroll=1):
                mq = q >> 3
                src = mq >> 5
                lq = (q - src * (32 * TOPK_E)) * 4
                e = _ld_cluster_b32(tsel + lq, src)
                wv_ = _ld_cluster_b32(tw + lq, src)
                rk = Int32(0)
                mw = mq >> 5
                for wq in cutlass.range_constexpr(4):
                    wv = ptx.lds_b32(tmask + (e * 4 + wq) * 4)
                    if wq < mw:
                        rk = rk + ptx.popc(wv)
                    if wq == mw:
                        rk = rk + ptx.popc(wv & ((Int32(1) << (mq & 31)) - 1))
                sl = ptx.lds_b32(segs + e * 4) + rk
                ptx.st_b32(slot_tok + Int64(sl) * 4, mq)
                ptx.st_b32(tab + Int64(q) * 4, sl)
                ptx.st_b32(tab + Int64(TAB_W + q) * 4, wv_)
            # ---- the shared expert's slots (its activation rows: ranks 1..3 above)
            m16 = ((M + 15) >> 4) << 4
            for q in cutlass.range(tidx, m16, self.NT, unroll=1):
                ptx.st_b32(slot_tok + Int64(SH0 + q) * 4, q if q < M else Int32(0))
        # the peers' shared memory stays alive until CTA 0's gathers are done
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()


# ----------------------------------------------------------------------------- the activation kernel
class Act:
    """The SwiGLU rows of g2's B operand. G CTAs x 256.
      * shared expert (before the PDL wait: rs is 3 grids back, meta 2; overlaps g1's tail): h[meta[1] + m, i] =
        bf16(bf16 u * silu(bf16 g)) from rs[m, 256 + i] / rs[m, 512 + i] (sglang silu_and_mul)
      * routed slots < meta[1] (after the wait: gu is g1's): h[slot, i] = satfinite bf16 of TRT-LLM's swiGlu."""
    NT = 256

    def __init__(self, G: int):
        self.G = G

    @cute.jit
    def __call__(self, dummy: cute.Tensor, gu: Int64, h: Int64, meta: Int64, rs: Int64, M: Int32, stream):
        self.kernel(gu, h, meta, rs, M).launch(grid=[self.G, 1, 1], block=[self.NT, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, gu: Int64, h: Int64, meta: Int64, rs: Int64, M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_launch_dependents()
        s_routed = ptx.ld_b32_cg(meta + 4)
        for q in cutlass.range(bidx * self.NT + tidx, M * (INTER // 4), self.G * self.NT, unroll=1):
            m = q // (INTER // 4)
            i4 = (q - m * (INTER // 4)) * 4
            g0, g1, g2, g3 = ptx.ld_v4_f32_cg(rs + Int64(m * 768 + E + i4) * 4)
            u0, u1, u2, u3 = ptx.ld_v4_f32_cg(rs + Int64(m * 768 + E + INTER + i4) * 4)
            gs = [g0, g1, g2, g3]
            us = [u0, u1, u2, u3]
            o = []
            for j in cutlass.range_constexpr(4):
                o.append(fp.mul(ptx.round_bf16(us[j]), silu_sgl(ptx.round_bf16(gs[j]))))
            ptx.st_v2(h + Int64((s_routed + m) * INTER + i4) * 2, ptx.pack_bf16x2(o[0], o[1]), ptx.pack_bf16x2(o[2], o[3]))
        cute.arch.griddepcontrol_wait()
        S = s_routed
        n4 = S * (INTER // 4)
        for q in cutlass.range(bidx * self.NT + tidx, n4, self.G * self.NT, unroll=1):
            s = q // (INTER // 4)
            i4 = (q - s * (INTER // 4)) * 4
            ga = gu + Int64(s * 512 + i4) * 4
            ua = gu + Int64(s * 512 + INTER + i4) * 4
            g0, g1, g2, g3 = ptx.ld_v4_f32_cg(ga)
            u0, u1, u2, u3 = ptx.ld_v4_f32_cg(ua)
            ptx.st_v2(h + Int64(s * INTER + i4) * 2, ptx.pack_bf16x2_sat(silu_mul_trt(g0, u0), silu_mul_trt(g1, u1)),
                      ptx.pack_bf16x2_sat(silu_mul_trt(g2, u2), silu_mul_trt(g3, u3)))


# ----------------------------------------------------------------------------- the grouped GEMMs
class Grouped:
    """Persistent warp-specialized swap-AB grouped GEMM: warps 0-3 epilogue (TMEM lanes 0..127), warp 4 MMA, warp 5
    TMA. Item i of the CTA's static round-robin share (i = bid, bid + G, ...):
      mode 1: (routed expert explist[i // 4], gated tile i % 4), A = W1t tile (64 gate | 64 up rows), K = 6144 in
              one chain; B = gather4 of normed rows slot_tok[seg + j]; epilogue: the SwiGLU of the tile's two halves
              (TRT-LLM's swiGlu arithmetic, satfinite bf16) -> h[(seg + j) * 256 + tile * 64 + i]
      mode 2: (expert explist[i // 48] incl. the shared one, tile i % 48), A = W2t tile, K = 256;
              B = h rows seg + j; epilogue: y[(seg + j) * 6144 + tile * 128 + t] = bf16(acc)
    The token chunks (16 rows = MMA N each, nch = ceil(cnt / 16) <= 8) share one 128-column TMEM accumulator buffer;
    two buffers alternate between items so the epilogue of item j overlaps the MMAs of item j + 1."""
    THREADS = 192
    SMEM = 232448 - 1024                     # dynamic shared memory per CTA (sm103), less the barriers

    def __init__(self, mode: int, G: int, stg: int = 0, kq: int = 1, nch: int = 8):
        # nch: 16-token chunks an expert's tokens may need (ceil(M / 16): the per-M build); the B stages reserve
        # nch chunks, the rest of shared memory goes to A stages (stg = 0: as many as fit, <= 12)
        assert 1 <= nch <= 8 and kq == 1
        self.NCH = nch
        self.XB = 2 * 64 * 8 if mode == 1 else 4          # the SwiGLU half exchange (fp32 words)
        if stg == 0:
            stg = min(12, (self.SMEM - 4 * self.XB) // (128 * BK * 2 + nch * 16 * BK * 2))
        self.mode, self.G, self.STG = mode, G, stg
        self.K = H if mode == 1 else INTER
        self.KB = self.K // BK
        self.KQ = kq if mode == 1 else 1
        self.KBI = self.KB // self.KQ
        self.TPE = 4 if mode == 1 else 48
        self.NT = (E if mode == 1 else NEX) * self.TPE
        self.mma_tiler = (128, 16, BK)
        self.a_bytes = 128 * BK * 2
        self.b_bytes = 16 * BK * 2

    @cute.jit
    def __call__(self, W: cute.Tensor, X: cute.Tensor, meta: cute.Tensor, explist: cute.Tensor, seg: cute.Tensor,
                 cnt: cute.Tensor, slot_tok: cute.Tensor, tab: cute.Tensor, dst: cute.Tensor, M: Int32, stream):
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BFloat16, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K, Float32,
            tcgen05.CtaGroup.ONE, self.mma_tiler[:2])
        sA_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, BFloat16, self.STG)
        sB_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, BFloat16, self.STG * self.NCH)
        mA = cute.make_tensor(W.iterator, cute.make_layout(((128, self.NT), (BK, self.KB)),
                                                           stride=((BK, self.KB * 128 * BK), (1, 128 * BK))))
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            op, mA, cute.select(sA_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        if cutlass.const_expr(self.mode == 1):
            gX = cute.make_tensor(X.iterator, cute.make_layout((H, M), stride=(1, H)))
            lay = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((BK, 1), stride=(1, BK)))
            tma_atom_b, tma_tensor_b = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), gX, lay, (BK, 1))
        else:
            mB = cute.make_tensor(X.iterator, cute.make_layout((SLOTS, INTER), stride=(INTER, 1)))
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                op, mB, cute.select(sB_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        self.kernel(tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b,
                    meta, explist, seg, cnt, slot_tok, tab, dst).launch(
            grid=[self.G, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.jit
    def decode(self, i: Int32, explist: cute.Tensor, seg: cute.Tensor, cnt: cute.Tensor):
        """(expert, tile within the expert, first k-block, segment start, token count) of item i."""
        if cutlass.const_expr(self.mode == 1):
            ei = i // (4 * self.KQ)
            r = i - ei * (4 * self.KQ)
            tile = r // self.KQ
            kq = r - tile * self.KQ
        else:
            ei = i // self.TPE
            tile = i - ei * self.TPE
            kq = Int32(0)
        e = explist[ei]
        return e, tile, kq * self.KBI, seg[e], cnt[e]

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
               tma_atom_a: cute.CopyAtom, mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor,
               meta: cute.Tensor, explist: cute.Tensor, seg: cute.Tensor, cnt: cute.Tensor, slot_tok: cute.Tensor,
               tab: cute.Tensor, dst: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        S = self.STG
        NCH = self.NCH

        @cute.struct
        class SharedStorage:
            full: cute.struct.MemRange[cutlass.Int64, S]
            empty: cute.struct.MemRange[cutlass.Int64, S]
            accf: cute.struct.MemRange[cutlass.Int64, 2]
            acce: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_hold: Int32
            xb: cute.struct.Align[cute.struct.MemRange[Float32, self.XB], 16]
            sA: cute.struct.Align[cute.struct.MemRange[BFloat16, S * 128 * BK], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[BFloat16, S * NCH * 16 * BK], 1024]

        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        full = st.full.data_ptr()
        empty = st.empty.data_ptr()
        accf = st.accf.data_ptr()
        acce = st.acce.data_ptr()
        sA = st.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = st.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sXB = st.xb.get_tensor(cute.make_layout((self.XB,)))
        if tid == 0:
            for s in cutlass.range_constexpr(S):
                cute.arch.mbarrier_init(full + s, 1)
                cute.arch.mbarrier_init(empty + s, 1)
            for b in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(accf + b, 1)
                cute.arch.mbarrier_init(acce + b, 4)
            cute.arch.mbarrier_init_fence()
        if warp == 0:
            cute.arch.alloc_tmem(Int32(256), st.tmem_hold)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.barrier()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_hold)
        thr_mma = tiled_mma.get_slice(0)
        acc_layout = thr_mma.make_fragment_C(tiled_mma.partition_shape_C(self.mma_tiler[:2])).layout
        # mode 1: every input (routing tables, normed) is a predecessor's output. Mode 2: the routing tables are >= 3
        # grids back (Route -> g1 -> Act -> g2), only h is Act's: the TMA warp streams the first stages' weight tiles
        # before its PDL wait (the only wait of the grid: its completion still follows Act's)
        if cutlass.const_expr(self.mode == 1):
            cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        nexp = meta[0]
        nitems = nexp * (4 * self.KQ) if cutlass.const_expr(self.mode == 1) else (nexp + 1) * self.TPE
        if warp == 5:
            # ---------------- TMA producer
            gA = cute.local_tile(mA_tma, cute.select(self.mma_tiler, mode=[0, 2]), (None, None))
            tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                                               cute.group_modes(thr_mma.partition_A(gA), 0, 3))
            if cutlass.const_expr(self.mode == 2):
                gB = cute.local_tile(mB_tma, cute.select(self.mma_tiler, mode=[1, 2]), (None, None))
                tBsB, tBgB = cpasync.tma_partition(tma_atom_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3),
                                                   cute.group_modes(thr_mma.partition_B(gB), 0, 3))
            desc = Int64(0)
            if cutlass.const_expr(self.mode == 1):
                desc = tma_desc_addr(tma_atom_b)
            sB_addr = st.sB.data_ptr().toint()
            NPRE = 0
            if cutlass.const_expr(self.mode == 2):
                # the first S k-steps (items bid, bid + G, ..): A before the wait, their B after it
                NPRE = min(S, ((S + self.KBI - 1) // self.KBI) * self.KBI)
                for q in cutlass.range_constexpr((S + self.KBI - 1) // self.KBI):
                    ip = bid + q * self.G
                    if ip < nitems:
                        ep, tp, kbp, sp0, np_ = self.decode(ip, explist, seg, cnt)
                        nchp = (np_ + 15) >> 4
                        for kk in cutlass.range_constexpr(self.KBI):
                            if cutlass.const_expr(q * self.KBI + kk < S):
                                sp = q * self.KBI + kk
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(full + sp, self.a_bytes + nchp * self.b_bytes)
                                cute.copy(tma_atom_a, tAgA[None, ep * self.TPE + tp, kbp + kk], tAsA[None, sp],
                                          tma_bar_ptr=full + sp, cache_policy=Int64(L2_EVICT_FIRST))
                cute.arch.griddepcontrol_wait()
                for q in cutlass.range_constexpr((S + self.KBI - 1) // self.KBI):
                    ip = bid + q * self.G
                    if ip < nitems:
                        ep, tp, kbp, sp0, np_ = self.decode(ip, explist, seg, cnt)
                        nchp = (np_ + 15) >> 4
                        for kk in cutlass.range_constexpr(self.KBI):
                            if cutlass.const_expr(q * self.KBI + kk < S):
                                sp = q * self.KBI + kk
                                for cp_ in cutlass.range(nchp, unroll=1):
                                    cute.copy(tma_atom_b, tBgB[None, (sp0 >> 4) + cp_, kk], tBsB[None, sp * NCH + cp_],
                                              tma_bar_ptr=full + sp)
            it = Int32(0)
            for i in cutlass.range(bid, nitems, self.G, unroll=1):
                e, tile, kb0, s0, n = self.decode(i, explist, seg, cnt)
                nch = (n + 15) >> 4
                gtile = e * self.TPE + tile
                # this lane's gather rows (mode 1): chunk c = lane // 4, rows 4 (lane % 4) .. + 3 of the chunk
                c_l = lane >> 2
                g_l = lane & 3
                r0 = Int32(0)
                r1 = Int32(0)
                r2 = Int32(0)
                r3 = Int32(0)
                if cutlass.const_expr(self.mode == 1):
                    if c_l < nch:
                        base = s0 + c_l * 16 + g_l * 4
                        r0 = slot_tok[base]
                        r1 = slot_tok[base + 1]
                        r2 = slot_tok[base + 2]
                        r3 = slot_tok[base + 3]
                for kk in cutlass.range(self.KBI, unroll=1):
                    if it >= NPRE:
                        s = it % S
                        ph = (it // S) & 1
                        cute.arch.mbarrier_wait(empty + s, ph ^ 1)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(full + s, self.a_bytes + nch * self.b_bytes)
                        cute.copy(tma_atom_a, tAgA[None, gtile, kb0 + kk], tAsA[None, s], tma_bar_ptr=full + s,
                                  cache_policy=Int64(L2_EVICT_FIRST))
                        if cutlass.const_expr(self.mode == 2):
                            for c in cutlass.range(nch, unroll=1):
                                cute.copy(tma_atom_b, tBgB[None, (s0 >> 4) + c, kk], tBsB[None, s * NCH + c],
                                          tma_bar_ptr=full + s)
                        else:
                            if c_l < nch:
                                gather4(sB_addr + ((s * NCH + c_l) * self.b_bytes + g_l * (4 * BK * 2)), desc,
                                        (kb0 + kk) * BK, r0, r1, r2, r3, (full + s).toint())
                    it = it + 1
        elif warp == 4:
            # ---------------- MMA issuer
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            it = Int32(0)
            j = Int32(0)
            for i in cutlass.range(bid, nitems, self.G, unroll=1):
                e, tile, kb0, s0, n = self.decode(i, explist, seg, cnt)
                nch = (n + 15) >> 4
                buf = j % 2
                cute.arch.mbarrier_wait(acce + buf, ((j // 2) & 1) ^ 1)
                for kk in cutlass.range(self.KBI, unroll=1):
                    s = it % S
                    ph = (it // S) & 1
                    cute.arch.mbarrier_wait(full + s, ph)
                    for c in cutlass.range(nch, unroll=1):
                        acc = cute.make_tensor(tmem_ptr + (buf * 128 + c * 16), acc_layout)
                        for k4 in cutlass.range_constexpr(BK // 16):
                            if cutlass.const_expr(k4 == 0):
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, kk > 0)
                            else:
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(tiled_mma, acc, tCrA[None, None, k4, s], tCrB[None, None, k4, s * NCH + c], acc)
                    with cute.arch.elect_one():
                        tcgen05.commit(empty + s)
                    it = it + 1
                with cute.arch.elect_one():
                    tcgen05.commit(accf + buf)
                j = j + 1
        elif warp < 4:
            # ---------------- epilogue: thread t = TMEM lane t = row t of the item's W tile
            atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)), Float32)
            dbase = dst.iterator.toint()
            j = Int32(0)
            for i in cutlass.range(bid, nitems, self.G, unroll=1):
                e, tile, kb0, s0, n = self.decode(i, explist, seg, cnt)
                nch = (n + 15) >> 4
                buf = j % 2
                cute.arch.mbarrier_wait(accf + buf, (j // 2) & 1)
                for c in cutlass.range(nch, unroll=1):
                    acc = cute.make_tensor(tmem_ptr + (buf * 128 + c * 16), acc_layout)
                    thr = tcgen05.make_tmem_copy(atom, acc).get_slice(tid)
                    tR = cute.make_rmem_tensor(thr.partition_D(cute.make_identity_tensor(acc.shape)).shape, Float32)
                    cute.copy(thr, thr.partition_S(acc), tR)
                    cute.arch.fence_view_async_tmem_load()
                    sb = s0 + c * 16
                    if cutlass.const_expr(self.mode == 1):
                        # lanes 0..63 hold gate rows i = tid, 64..127 up rows i = tid - 64: the gate threads take
                        # tokens 0..7 of the chunk, the up threads 8..15; each hands the other half its values
                        ii = tid & 63
                        up_half = tid >= 64
                        off8 = Int32(8) if up_half else Int32(0)
                        for q in cutlass.range_constexpr(8):
                            if up_half:
                                sXB[ii * 8 + q] = tR[q]                 # u[i][0..7] for the gate thread
                            else:
                                sXB[512 + ii * 8 + q] = tR[8 + q]       # g[i][8..15] for the up thread
                        cute.arch.barrier(barrier_id=1, number_of_threads=128)
                        for q in cutlass.range_constexpr(8):
                            tok = off8 + q
                            hv = Float32(0.0)
                            if up_half:
                                hv = silu_mul_trt(sXB[512 + ii * 8 + q], tR[8 + q])
                            else:
                                hv = silu_mul_trt(tR[q], sXB[ii * 8 + q])
                            if c * 16 + tok < n:
                                ptx.st_b16(dbase + Int64((sb + tok) * INTER + tile * 64 + ii) * 2, ptx.bf16_bits_sat(hv))
                        cute.arch.barrier(barrier_id=1, number_of_threads=128)
                    else:
                        for jj in cutlass.range_constexpr(16):
                            if c * 16 + jj < n:
                                ptx.st_b16(dbase + Int64((sb + jj) * H + tile * 128 + tid) * 2, ptx.bf16_bits(tR[jj]))
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(acce + buf)
                j = j + 1
        cute.arch.barrier()
        if warp == 0:
            cute.arch.dealloc_tmem(tmem_ptr, Int32(256))
