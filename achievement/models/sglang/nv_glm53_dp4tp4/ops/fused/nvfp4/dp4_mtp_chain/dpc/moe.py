"""    rs     gemm2.Gemm2 red: [router (256 rows) | shared gate (512) | shared up (512)] x X -> fp32 [M, 1280]
    route  one 4-CTA cluster: sigmoid + bias top-8 (TRT-LLM's tie rule: larger key, then smaller expert id), weights
           sig / sum(sig) * routed_scale; per-expert token sets -> 16-aligned slot segments (ascending expert id,
           ascending token); slot -> (token, weight); the shared expert = expert 256 with every token at weight 1, its
           activation rows h[SH0 + m] = bf16(silu(bf16 g) * bf16 u) from rs
    g1     grouped GEMM1 (persistent, warp-specialized, swap-AB): items (routed expert, W13 tile of 64 gate | 64 up
           rows); A = the tile (TMA, pre-tiled 16 KB boxes), B = the expert's token rows of X gathered by TMA
           tile::gather4 (16-token chunks = MMA N); the whole K = 6144 in one fp32 accumulation chain per output,
           SwiGLU in the epilogue (TRT-LLM's swiGlu, satfinite bf16) -> h[slot, 512]
    g2     grouped GEMM2 (persistent): items (expert incl. shared, W2 tile of 128 output rows), K = 512; B = the
           expert's h rows (plain TMA); y[slot, :] = bf16(acc) (the routed pairs' and the shared expert's rows; the
           reduce-scatter applies TRT-LLM's finalize: the k-ordered bf16-weight FMA chain, then the shared bf16 add)
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass._mlir.dialects import cute as _cir
from cutlass._mlir.dialects import cute_nvgpu as _nv

from . import fp, ptx

H = 6144
E = 256                 # routed experts
NEX = E + 1             # + the shared expert (index 256)
TOPK_E = 8
INTER = 512             # this rank's intermediate slice
G1T = INTER // 64       # gated GEMM1 tiles per expert (64 gate | 64 up rows each)
RSW = E + 2 * INTER     # rs row: router logits | shared gate | shared up (fp32)
MMAX = 128              # gathered rows (4 ranks x 32)
SLOTS = 8 * MMAX + 16 * E + MMAX   # >= sum over experts of ceil16(cnt) (<= 8 M + 16 E), then the shared expert's rows
SH0 = SLOTS - MMAX      # the shared expert's slots / rows: SH0 + m (fixed: meta[1] = SH0)
LOG2E = 1.4426950408889634
BK = 64
L2_EVICT_FIRST = 0x12F0000000000000

# meta words (int32): [0] nexp (active routed experts), [1] the shared expert's first slot, [2] routed slots
META = 4
# the routing table (int32 words): [m * 8 + k] = slot of token m's k-th expert, then at TAB_W the bf16-rounded weights
# (fp32 bits)
TAB_W = 8 * MMAX
TAB = 2 * TAB_W

G4 = ("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
      "[{$r0}], [{$r1}, {{$r2}, {$r3}, {$r4}, {$r5}, {$r6}}], [{$r7}];")


@cute.jit
def tma_desc_addr(atom: cute.CopyAtom) -> Int64:
    """Generic address of a TMA atom's descriptor (a kernel parameter), for hand-written TMA instructions
    (mtp_extend/mtpk/mla_union.py)."""
    ty = _cir.PtrType.get(_nv.TmaDescriptorTiledType.get(), _cir.AddressSpace.generic, 64)
    return _nv.get_tma_desc_addr(ty, _nv.atom_make_exec_tma(atom._trait.value)).toint()


@cute.jit
def gather4(dst: Int32, desc: Int64, col: Int32, r0: Int32, r1: Int32, r2: Int32, r3: Int32, mbar: Int32):
    """Rows r0..r3 x one box of the descriptor's 2-D tensor (starting at column col) into dst (4 box rows)."""
    cute.arch.inline_ptx(G4, read_only_args=[dst, desc, col, r0, r1, r2, r3, mbar])


# ----------------------------------------------------------------------------- weight re-layout (prepare)
def tile_rows(w):
    """[N, K] (N % 128 == 0, K % 64 == 0) -> [N / 128, K / 64, 128, 64] contiguous."""
    N, K = w.shape
    return w.reshape(N // 128, 128, K // BK, BK).permute(0, 2, 1, 3).contiguous()


def pack_experts(mlp, dev):
    """W1t [E * 8 tiles, 96, 128, 64]: per routed expert the gated tiles t = 0..7: rows (gate 64 t .. 64 t + 63, up
    64 t .. 64 t + 63) -- one tile's accumulator holds both halves of 64 SwiGLU outputs (Grouped mode 1);
    W2t [(E + 1) * 48 tiles, 8, 128, 64]: per expert (the shared one last) its down rows in 48 tiles. A lossless
    re-layout of the checkpoint's w13 [E, 1024, 6144] (up rows 0..511, gate rows 512..1023) and w2 [E, 6144, 512]."""
    w13, w2 = mlp.w13, mlp.w2
    assert w13.shape == (E, 2 * INTER, H) and w2.shape == (E, H, INTER), (w13.shape, w2.shape)
    W1t = torch.empty(E * G1T, H // BK, 128, BK, dtype=torch.bfloat16, device=dev)
    W2t = torch.empty(NEX * (H // 128), INTER // BK, 128, BK, dtype=torch.bfloat16, device=dev)
    for e in range(E):
        up, gate = w13[e, :INTER], w13[e, INTER:]
        gated = torch.stack((gate.reshape(G1T, 64, H), up.reshape(G1T, 64, H)), dim=1).reshape(2 * INTER, H)
        W1t[G1T * e: G1T * (e + 1)] = tile_rows(gated)
        W2t[48 * e: 48 * (e + 1)] = tile_rows(w2[e])
    sd = mlp.shared_down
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


@cute.jit
def _ld_cluster_b32(addr: Int32, rank: Int32) -> Int32:
    """ld.shared::cluster of the 32-bit word at shared address `addr` of cluster CTA `rank`."""
    return cute.arch.inline_ptx("{ .reg .u32 a; mapa.shared::cluster.u32 a, {$r0}, {$r1}; "
                                "ld.shared::cluster.b32 {$w0}, [a]; }", write_only_types=[Int32],
                                read_only_args=[addr, rank])


class Route:
    """A cluster of C CTAs x NT threads (TPR warps): warp w of CTA r routes token r * TPR + w (one token per warp up
    to M = 128). Inputs: rs fp32 [M, 1280] (router logits | shared gate | shared up; the logits re-zeroed here, the
    shared gate | up by GEMM1's SwiGLU), the router bias fp32 [256]. Outputs: meta, explist [257] (active routed
    experts ascending, then 256), seg / cnt [257], slot_tok [SLOTS], the routing table tab (TAB words). Each CTA keeps
    its tokens' selections and its word of every expert's token mask in its own shared memory; after one cluster
    barrier CTA 0 gathers them (DSMEM) and builds the segments / slots."""

    def __init__(self, scale: float, tpr: int = 16, ctas: int = 0):
        self.scale = float(scale)
        assert tpr in (8, 16, 32)
        self.TPR = tpr                       # tokens (warps) per CTA
        self.NT = 32 * tpr
        self.NW = self.NT // 32
        self.C = ctas or MMAX // tpr
        assert self.NT >= E and self.C <= 8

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
        TPR = self.TPR
        C = self.C
        tsel = smem.allocate_array(Int32, TPR * TOPK_E, byte_alignment=16).toint()  # this CTA's tokens
        tw = smem.allocate_array(Float32, TPR * TOPK_E, byte_alignment=16).toint()
        tmask = smem.allocate_array(Int32, E * C, byte_alignment=16).toint()      # [expert][C words of token bits]
        segs = smem.allocate_array(Int32, E + 4, byte_alignment=16).toint()
        wsum = smem.allocate_array(Int32, 2 * self.NW + 4, byte_alignment=16).toint()
        cute.arch.griddepcontrol_launch_dependents()
        bv = []
        for i in cutlass.range_constexpr(8):                       # this lane's 8 biases (constant)
            bv.append(ptx.ld_f32_nc(bias + Int64(lane + 32 * i) * 4))
        if tidx < E:
            ptx.sts_b32(tmask + (tidx * C + rank) * 4, Int32(0))    # this CTA's word of every expert's mask
        cute.arch.griddepcontrol_wait()
        cute.arch.barrier()
        # ---- phase 1: warp w routes token m = TPR rank + w (the mtp_draft route_cta recipe per token)
        m = rank * TPR + warp
        if m < M:
            sg = cute.make_rmem_tensor((8,), Float32)
            key = cute.make_rmem_tensor((8,), Int32)
            lv = []
            for i in cutlass.range_constexpr(8):
                lv.append(ptx.ld_f32_cg(rs + Int64(m * RSW + lane + 32 * i) * 4))
            for i in cutlass.range_constexpr(8):                    # re-armed: the next call's reds start from 0
                ptx.st_f32(rs + Int64(m * RSW + lane + 32 * i) * 4, fp.zero())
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
                                     read_only_args=[tmask + (ek * C + rank) * 4, Int32(1) << warp])
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if rank == 0:
            # ---- phase 2: thread e < 256: gather the expert's 4 mask words, count, 16-aligned segment offset
            # (ascending e), active index
            c = Int32(0)
            if tidx < E:
                ws = [ptx.lds_b32(tmask + (tidx * C) * 4)]
                for r in cutlass.range_constexpr(1, C):
                    ws.append(_ld_cluster_b32(tmask + (tidx * C + r) * 4, Int32(r)))
                for r in cutlass.range_constexpr(1, C):
                    ptx.sts_b32(tmask + (tidx * C + r) * 4, ws[r])
                for r in cutlass.range_constexpr(C):
                    c = c + ptx.popc(ws[r])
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
            # two pairs per thread per round, both pairs' remote loads first
            for q0 in cutlass.range(tidx, M * TOPK_E, 2 * self.NT, unroll=1):
                prs = []
                for u in cutlass.range_constexpr(2):
                    q = q0 + Int32(u * self.NT)
                    ok = q < M * TOPK_E
                    qs = q if ok else Int32(0)
                    mq = qs >> 3
                    src = mq // Int32(TPR)
                    lq = (qs - src * (TPR * TOPK_E)) * 4
                    prs.append((ok, q, mq, src, _ld_cluster_b32(tsel + lq, src), _ld_cluster_b32(tw + lq, src)))
                for u in cutlass.range_constexpr(2):
                    ok, q, mq, src, e, wv_ = prs[u]
                    if ok:
                        rk = Int32(0)
                        for wq in cutlass.range_constexpr(C):
                            wv = ptx.lds_b32(tmask + (e * C + wq) * 4)
                            if wq < src:
                                rk = rk + ptx.popc(wv)
                            if wq == src:
                                rk = rk + ptx.popc(wv & ((Int32(1) << (mq - src * Int32(TPR))) - 1))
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


# ----------------------------------------------------------------------------- the grouped GEMMs
class Grouped:
    """Persistent warp-specialized swap-AB grouped GEMM: warps 0-3 epilogue (TMEM lanes 0..127), warp 4 MMA, warp 5
    TMA. Item i of the CTA's static round-robin share (i = bid, bid + G, ...):
      mode 1: (routed expert explist[i // 8], gated tile i % 8), A = W1t tile (64 gate | 64 up rows), K = 6144 in
              one chain; B = gather4 of normed rows slot_tok[seg + j]; epilogue: the SwiGLU of the tile's two halves
              (TRT-LLM's swiGlu arithmetic, satfinite bf16) -> h[(seg + j) * 512 + tile * 64 + i]
      mode 2: (expert explist[i // 48] incl. the shared one, tile i % 48), A = W2t tile, K = 512;
              B = h rows seg + j; epilogue: y[(seg + j) * 6144 + tile * 128 + t] = bf16(acc)
    The token chunks (16 rows = MMA N each, nch = ceil(cnt / 16) <= 8) share one 128-column TMEM accumulator buffer;
    two buffers alternate between items so the epilogue of item j overlaps the MMAs of item j + 1.
    """
    THREADS = 192
    SMEM = 232448 - 1024                     # dynamic shared memory per CTA (sm103), less the barriers

    @classmethod
    def max_stages(cls, mode: int, nch: int) -> int:
        """The deepest ring that fits beside nch B chunks per stage (<= 12): the stg = 0 default."""
        xb = 2 * 64 * 8 if mode == 1 else 4
        return min(12, (cls.SMEM - 4 * xb) // (128 * BK * 2 + nch * 16 * BK * 2))

    def __init__(self, mode: int, G: int, stg: int = 0, kq: int = 1, nch: int = 8, sk: bool = False):
        assert 1 <= nch <= 8 and kq == 1
        assert not sk or mode == 1
        self.SK = bool(sk)
        self.NCH = nch
        self.XB = 2 * 64 * 8 if mode == 1 else 4          # the SwiGLU half exchange (fp32 words)
        if stg == 0:
            stg = self.max_stages(mode, nch)
        assert 1 <= stg <= self.max_stages(mode, nch), (mode, nch, stg)
        self.mode, self.G, self.STG = mode, G, stg
        self.K = H if mode == 1 else INTER
        self.KB = self.K // BK
        self.KQ = kq if mode == 1 else 1
        self.KBI = self.KB // self.KQ
        self.TPE = G1T if mode == 1 else 48
        self.NT = (E if mode == 1 else NEX) * self.TPE
        self.mma_tiler = (128, 16, BK)
        self.a_bytes = 128 * BK * 2
        self.b_bytes = 16 * BK * 2

    @cute.jit
    def __call__(self, W: cute.Tensor, X: cute.Tensor, meta: cute.Tensor, explist: cute.Tensor, seg: cute.Tensor,
                 cnt: cute.Tensor, slot_tok: cute.Tensor, tab: cute.Tensor, dst: cute.Tensor, rs: cute.Tensor,
                 tpart: cute.Tensor, tflag: cute.Tensor, M: Int32, stream):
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
                    meta, explist, seg, cnt, slot_tok, tab, dst, rs, tpart, tflag, M).launch(
            grid=[self.G, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.jit
    def decode(self, i: Int32, explist: cute.Tensor, seg: cute.Tensor, cnt: cute.Tensor):
        """(expert, tile within the expert, first k-block, segment start, token count) of item i."""
        if cutlass.const_expr(self.mode == 1):
            ei = i // (G1T * self.KQ)
            r = i - ei * (G1T * self.KQ)
            tile = r // self.KQ
            kq = r - tile * self.KQ
        else:
            ei = i // self.TPE
            tile = i - ei * self.TPE
            kq = Int32(0)
        e = explist[ei]
        return e, tile, kq * self.KBI, seg[e], cnt[e]

    @cute.jit
    def unit(self, cur: Int32, g_hi: Int32, explist: cute.Tensor, seg: cute.Tensor, cnt: cute.Tensor):
        """The stream-K unit at k-block cursor cur: (item cur // KB, kb0, nkb up to the item's end or g_hi); the cursor
        advances by nkb. Returns (expert, tile, kb0, nkb, segment start, token count, item, next cursor)."""
        i = cur // Int32(self.KB)
        kb0 = cur - i * Int32(self.KB)
        nkb = Int32(self.KB) - kb0
        if g_hi - cur < nkb:
            nkb = g_hi - cur
        nxt = cur + nkb
        e, tile, _, s0, n = self.decode(i, explist, seg, cnt)
        return e, tile, kb0, nkb, s0, n, i, nxt

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
               tma_atom_a: cute.CopyAtom, mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor,
               meta: cute.Tensor, explist: cute.Tensor, seg: cute.Tensor, cnt: cute.Tensor, slot_tok: cute.Tensor,
               tab: cute.Tensor, dst: cute.Tensor, rs: cute.Tensor, tpart: cute.Tensor, tflag: cute.Tensor,
               M: Int32):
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
        # mode 1: every input (routing tables, normed) is a predecessor's output. Mode 2: the routing tables are Route's,
        # 2 grids back (Route -> g1 -> g2), only h is g1's: g2's CTAs start only after every g1 CTA passed its own wait
        # on Route (g1 triggers its dependents after that wait), so the tables are visible before g2's PDL wait; the
        # TMA warp streams the first stages' weight tiles before it (the only wait of the grid)
        if cutlass.const_expr(self.mode == 1):
            cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        nexp = meta[0]
        nitems = nexp * (G1T * self.KQ) if cutlass.const_expr(self.mode == 1) else (nexp + 1) * self.TPE
        # sk: this CTA's stream-K range [g_lo, g_hi) of k-blocks, nu = the items it touches
        g_lo = Int32(0)
        g_hi = Int32(0)
        nu = Int32(0)
        if cutlass.const_expr(self.SK):
            wtot = nitems * Int32(self.KB)
            g_lo = (bid * wtot) // Int32(self.G)
            g_hi = ((bid + Int32(1)) * wtot) // Int32(self.G)
            if g_hi > g_lo:
                nu = (g_hi - Int32(1)) // Int32(self.KB) - g_lo // Int32(self.KB) + Int32(1)
        tpart_b = tpart.iterator.toint()
        tflag_b = tflag.iterator.toint()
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
            if cutlass.const_expr(self.SK):
                it = Int32(0)
                cur = g_lo
                for r in cutlass.range(nu, unroll=1):
                    e, tile, kb0, nkb, s0, n, i, cur = self.unit(cur, g_hi, explist, seg, cnt)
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
                    for kk in cutlass.range(nkb, unroll=1):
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
            else:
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
            if cutlass.const_expr(self.SK):
                it = Int32(0)
                j = Int32(0)
                cur = g_lo
                for r in cutlass.range(nu, unroll=1):
                    e, tile, kb0, nkb, s0, n, i, cur = self.unit(cur, g_hi, explist, seg, cnt)
                    nch = (n + 15) >> 4
                    buf = j % 2
                    cute.arch.mbarrier_wait(acce + buf, ((j // 2) & 1) ^ 1)
                    for kk in cutlass.range(nkb, unroll=1):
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
            else:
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
            if cutlass.const_expr(self.mode == 1):
                # while the first accumulator fills: the shared expert's activation rows h[SH0 + m] = sglang
                # silu_and_mul of its bf16 gate | up (the rs GEMM's FP32 sums, re-armed to zero for the next call's
                # reductions); GEMM2 reads them after its wait on this grid
                rsb = rs.iterator.toint()
                nq = M * (INTER // 4)
                for q in cutlass.range(bid * 128 + tid, nq, self.G * 128, unroll=1):
                    m = q // (INTER // 4)
                    i4 = (q - m * (INTER // 4)) * 4
                    g0, g1, g2, g3 = ptx.ld_v4_f32_cg(rsb + Int64(m * RSW + E + i4) * 4)
                    u0, u1, u2, u3 = ptx.ld_v4_f32_cg(rsb + Int64(m * RSW + E + INTER + i4) * 4)
                    zf = fp.zero()
                    ptx.st_v4_f32(rsb + Int64(m * RSW + E + i4) * 4, zf, zf, zf, zf)
                    ptx.st_v4_f32(rsb + Int64(m * RSW + E + INTER + i4) * 4, zf, zf, zf, zf)
                    gs = [g0, g1, g2, g3]
                    us = [u0, u1, u2, u3]
                    o = []
                    for j in cutlass.range_constexpr(4):
                        o.append(fp.mul(ptx.round_bf16(us[j]), silu_sgl(ptx.round_bf16(gs[j]))))
                    ptx.st_v2(dbase + Int64((SH0 + m) * INTER + i4) * 2, ptx.pack_bf16x2(o[0], o[1]),
                              ptx.pack_bf16x2(o[2], o[3]))
            if cutlass.const_expr(self.SK):
                j = Int32(0)
                cur = g_lo
                for r in cutlass.range(nu, unroll=1):
                    e, tile, kb0, nkb, s0, n, i, cur = self.unit(cur, g_hi, explist, seg, cnt)
                    nch = (n + 15) >> 4
                    buf = j % 2
                    cute.arch.mbarrier_wait(accf + buf, (j // 2) & 1)
                    # a later part of an item publishes its partial; the owner of a split item gathers them
                    ncontrib = Int32(0)
                    nch_e = nch
                    if kb0 > Int32(0):
                        # contributor: tpart[bid][c][q][tid] = this part's partial (chunk c, token q, W row tid); every
                        # thread's stores, the CTA barrier, one release-add on the item's flag; no epilogue
                        for c in cutlass.range(nch, unroll=1):
                            acc = cute.make_tensor(tmem_ptr + (buf * 128 + c * 16), acc_layout)
                            thr = tcgen05.make_tmem_copy(atom, acc).get_slice(tid)
                            tR = cute.make_rmem_tensor(thr.partition_D(cute.make_identity_tensor(acc.shape)).shape, Float32)
                            cute.copy(thr, thr.partition_S(acc), tR)
                            cute.arch.fence_view_async_tmem_load()
                            pb = tpart_b + Int64((bid * 8 + c) * 2048 + tid) * 4
                            for q in cutlass.range_constexpr(16):
                                ptx.st_f32(pb + Int64(q * 512), tR[q])
                        cute.arch.barrier(barrier_id=1, number_of_threads=128)
                        if tid == 0:
                            ptx.red_add_release_gpu(tflag_b + Int64(i) * 4, Int32(1))
                        nch_e = Int32(0)
                    elif nkb < Int32(self.KB):
                        # owner of a split item: its contributors are the CTAs b > bid whose range starts before the
                        # item's end: floor(b wtot / G) < iend <=> b < iend G / wtot, so b <= ceil(iend G / wtot) - 1
                        # (every range holds >= 41 k-blocks: nitems >= 64, so none is empty)
                        wtot = nitems * Int32(self.KB)
                        iend = (i + Int32(1)) * Int32(self.KB)
                        bmax = (iend * Int32(self.G) + wtot - Int32(1)) // wtot - Int32(1)
                        if bmax > Int32(self.G - 1):
                            bmax = Int32(self.G - 1)
                        ncontrib = bmax - bid
                        if tid == 0:
                            fv = ptx.ld_acquire_gpu(tflag_b + Int64(i) * 4)
                            while fv < ncontrib:
                                ptx.nanosleep(Int32(64))
                                fv = ptx.ld_acquire_gpu(tflag_b + Int64(i) * 4)
                            ptx.st_b32(tflag_b + Int64(i) * 4, Int32(0))        # re-armed: zero at rest
                        cute.arch.barrier(barrier_id=1, number_of_threads=128)
                    for c in cutlass.range(nch_e, unroll=1):
                        acc = cute.make_tensor(tmem_ptr + (buf * 128 + c * 16), acc_layout)
                        thr = tcgen05.make_tmem_copy(atom, acc).get_slice(tid)
                        tR = cute.make_rmem_tensor(thr.partition_D(cute.make_identity_tensor(acc.shape)).shape, Float32)
                        cute.copy(thr, thr.partition_S(acc), tR)
                        cute.arch.fence_view_async_tmem_load()
                        sb = s0 + c * 16
                        if cutlass.const_expr(self.mode == 1):
                            # the contributors' partials of this chunk, in CTA order (FP32 adds)
                            for pp in cutlass.range(ncontrib, unroll=1):
                                pb = tpart_b + Int64(((bid + Int32(1) + pp) * 8 + c) * 2048 + tid) * 4
                                for q in cutlass.range_constexpr(16):
                                    tR[q] = fp.add(tR[q], ptx.ld_f32_cg(pb + Int64(q * 512)))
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
            else:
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

