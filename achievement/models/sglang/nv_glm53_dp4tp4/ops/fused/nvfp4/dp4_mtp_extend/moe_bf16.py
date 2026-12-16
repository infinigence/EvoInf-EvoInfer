"""    router  mtpk GemmSwapAB: X [R, 6144] @ router_w^T -> fp32 logits [R, 256]
    route   one 8-CTA cluster: sigmoid + bias top-8 (TRT-LLM's tie rule), weights sig / sum(sig) * 2.5 (bf16); per
            expert 16-aligned slot segments (ascending expert), the slots' (token, weight); the unit table: the shared
            expert's units first (all R rows, weight 1), then every routed expert's ceil(c_e / 128) units
    g1      grouped GEMM1 (persistent, warp-specialized, swap-AB): items (unit, gated W13 tile of 64 gate | 64 up rows):
            A = the tile (TMA, pre-tiled 16 KB boxes), B = the unit's token rows of X gathered by TMA tile::gather4,
            K = 6144 in one fp32 chain; epilogue SwiGLU (routed: TRT-LLM's swiGlu, satfinite bf16; shared: SGLang's
            silu_and_mul of the bf16 gate | up) -> h[slot, 512]
    g2      grouped GEMM2 (persistent): items (unit, W2 tile of 128 output rows), K = 512, B = the unit's h rows (TMA);
            epilogue acc[token, :] += w * bf16(y) (fp32 red.add; the shared expert's rows at w = 1): this rank's
            partial, read (and re-zeroed) by the reduce-scatter

Expert weights are re-laid out once in prepare (pack_experts): from the checkpoint layout (w13 [E, up 512 | gate 512,
6144], w2 [E, 6144, 512]) into [tile][k-block][128 rows][64] so every TMA box is 16 contiguous KB.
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

from .mtpk import fp, ptx

H = 6144
E = 256                 # routed experts
SH = E                  # the shared expert's index in the grouped GEMMs
NEX = E + 1
TOPK_E = 8
INTER = 512             # this rank's intermediate slice
RMAX = 768              # gathered rows at most (4 ranks x 192)
import os as _os0  # noqa: E402
NB = int(_os0.environ.get("MOE_NB", "128"))     # tokens per unit (128 or 256: the TMEM buffers hold NB columns each)
NCHM = NB // 16                                 # 16-token chunks per unit at most
NCL = 8                 # route cluster CTAs
TPC = RMAX // NCL       # tokens per route CTA (96)
# slots: the routed experts' 16-aligned segments (ascending expert), then the shared expert's R rows
SLOTS = 8 * RMAX + 16 * E + RMAX + 16
UMAX = E + (8 * RMAX) // NB + RMAX // NB + 16      # units: sum_e ceil(c_e / 128) + ceil(R / 128)
UW = 4                                             # int32 words per unit: expert, first slot, tokens, -
META = 8                                           # [0] units, [1] / [2] g1's / g2's queue counter
BK = 64
G1_TILES = 2 * INTER // 128                        # 8 gated W13 tiles per expert
G2_TILES = H // 128                                # 48 W2 tiles per expert
# the expert weights stream through L2 once per call: evict-first (CUTLASS CacheHintSm90 EVICT_FIRST)
L2_EVICT_FIRST = 0x12F0000000000000
L2_EVICT_NORMAL = 0x1000000000000000
# MOE_RR: RouteTable flags the units of a multi-unit expert that another unit of it follows (units[4 u + 3] = 1);
# the grouped GEMMs stream those units' weight tiles evict-normal (re-read by the expert's next unit from L2), all
# other weight tiles evict-first (read once). No retention hint (evict_last / unchanged) on any weight.
MOE_RR = int(_os0.environ.get("MOE_RR", "1"))
QD = 4                                             # the grouped GEMMs' item queue depth (TMA warp -> MMA / epilogue)
# the G1 -> G2 seam by units (Grouped(early)): every G1 item's 4 epilogue warps release +1 on done1[unit] after their
# h stores, so a unit's h rows are complete at 8 tiles x 4 warps (done1 is zeroed by RouteTable each call)
EARLY_TARGET = G1_TILES * 4
MOE_IKET = int(_os0.environ.get("MOE_IKET", "0"))
G2_PF = int(_os0.environ.get("MOE_G2_PF", "0"))
G2_WARP = int(_os0.environ.get("MOE_G2_WARP", "1"))
G2_EW = int(_os0.environ.get("MOE_G2_EW", "8"))


@cute.jit
def _ipush(name: cutlass.Constexpr[str], on: cutlass.Constexpr[bool]):
    if cutlass.const_expr(MOE_IKET and on):
        cute.experimental.iket.range_push(name)


@cute.jit
def _ipushp(name: cutlass.Constexpr[str], on: cutlass.Constexpr[bool], payload: Int32):
    if cutlass.const_expr(MOE_IKET and on):
        cute.experimental.iket.range_push(name, payload)


@cute.jit
def _ipop(on: cutlass.Constexpr[bool]):
    if cutlass.const_expr(MOE_IKET and on):
        cute.experimental.iket.range_pop()
G1DONE = UMAX + 8
# DIAGNOSTIC knobs of the early seam (bench only): MOE_EARLY_FENCE=0 drops G2's async-proxy fence after the acquire
# (unsafe ordering), MOE_EARLY_REL=0 drops G1's releases (then G2 must keep the grid wait)
EARLY_FENCE = int(_os0.environ.get("MOE_EARLY_FENCE", "1"))
EARLY_REL = int(_os0.environ.get("MOE_EARLY_REL", "1"))
EARLY_WAIT = int(_os0.environ.get("MOE_EARLY_WAIT", "1"))
EARLY_DIAG = int(_os0.environ.get("MOE_EARLY_DIAG", "0"))   # count G2's slow-path checks / polls (done1[G1DONE + 1..4])
EARLY_RLX = int(_os0.environ.get("MOE_EARLY_RLX", "0"))     # DIAGNOSTIC: relaxed polls (no acquire: unsafe ordering)
EARLY_ONCE = int(_os0.environ.get("MOE_EARLY_ONCE", "0"))   # DIAGNOSTIC: the slow path only for a CTA's first item
EARLY_SKIP = int(_os0.environ.get("MOE_EARLY_SKIP", "0"))   # DIAGNOSTIC: no poll at all (known from the start: unsafe)
EARLY_OTHER = int(_os0.environ.get("MOE_EARLY_OTHER", "0"))  # DIAGNOSTIC: the G1-exit check reads an unwritten word
LD_ACQ_GPU = ("ld.relaxed.gpu.global.b32 {$w0}, [{$r0}];" if int(_os0.environ.get("MOE_EARLY_RLX", "0"))
              else "ld.acquire.gpu.global.b32 {$w0}, [{$r0}];")
RED_REL_GPU = "red.release.gpu.global.add.s32 [{$r0}], 1;"
# DIAGNOSTIC ONLY (wrong math): G2's combine as plain stores instead of red.add -- measures the reds' cost (bench_moe)
G2_NORED = int(_os0.environ.get("G2_NORED", "0"))
import os as _os  # noqa: E402
G2_V4 = int(_os.environ.get("G2_V4", "0"))


# ----------------------------------------------------------------------------- weight re-layout (prepare)
def tile_rows(w):
    """[N, K] (N % 128 == 0, K % 64 == 0) -> [N / 128, K / 64, 128, 64] contiguous."""
    N, K = w.shape
    return w.view(N // 128, 128, K // BK, BK).permute(0, 2, 1, 3).contiguous()


def gated(gate, up):
    """gate, up [512, K] -> [1024, K]: tile t = rows (gate 64 t .. 64 t + 63, up 64 t .. 64 t + 63)."""
    K = gate.shape[1]
    return torch.stack((gate.view(G1_TILES, 64, K), up.view(G1_TILES, 64, K)), dim=1).reshape(2 * INTER, K)


def pack_experts(mlp, dev):
    """W1t [(E + 1) * 8 tiles, 96, 128, 64] (the shared expert last), W2t [(E + 1) * 48 tiles, 8, 128, 64]."""
    w13, w2 = mlp.w13, mlp.w2
    assert w13.shape == (E, 2 * INTER, H) and w2.shape == (E, H, INTER), (w13.shape, w2.shape)
    W1t = torch.empty(NEX * G1_TILES, H // BK, 128, BK, dtype=torch.bfloat16, device=dev)
    W2t = torch.empty(NEX * G2_TILES, INTER // BK, 128, BK, dtype=torch.bfloat16, device=dev)
    for e in range(E):
        up, gate = w13[e, :INTER], w13[e, INTER:]                 # bf16_experts: up rows then gate rows
        W1t[G1_TILES * e: G1_TILES * (e + 1)] = tile_rows(gated(gate, up))
        W2t[G2_TILES * e: G2_TILES * (e + 1)] = tile_rows(w2[e])
    sgu = mlp.shared_gate_up                                       # gate 512 | up 512
    assert sgu.shape == (2 * INTER, H), sgu.shape
    W1t[G1_TILES * E:] = tile_rows(gated(sgu[:INTER], sgu[INTER:]))
    sd = mlp.shared_down
    assert sd.shape == (H, INTER), sd.shape
    W2t[G2_TILES * E:] = tile_rows(sd.contiguous())
    return W1t, W2t


# ----------------------------------------------------------------------------- arithmetic recipes
@cute.jit
def _sigmoid(x: Float32) -> Float32:
    """TRT-LLM routing's sigmoid_accurate: 0.5 * tanhf(0.5 x) + 0.5 (the mul-add contracted)."""
    t = cute.math.tanh(x * Float32(0.5))
    return cute.arch.inline_ptx("fma.rn.ftz.f32 {$w0}, {$r0}, 0f3F000000, 0f3F000000;", write_only_types=[Float32],
                                read_only_args=[t])


@cute.jit
def _div_full(a: Float32, b: Float32) -> Float32:
    """a / b as nvcc -use_fast_math compiles it (div.full.ftz.f32)."""
    return cute.arch.inline_ptx("div.full.ftz.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32],
                                read_only_args=[a, b])


def silu_mul_trt(g, u):
    """TRT-LLM gen GEMM1's swiGlu epilogue (alpha 1, beta 0, no limit): (u + 0) * (g * rcp.approx(ex2.approx(-(g *
    log2e)) + 1)), FP32 (the caller rounds: satfinite bf16)."""
    return cute.arch.inline_ptx(
        "{ .reg .f32 t, e, r, s, v; mul.rn.f32 t, {$r0}, 0f3FB8AA3B; neg.f32 t, t; ex2.approx.ftz.f32 e, t; "
        "add.rn.f32 e, e, 0f3F800000; rcp.approx.ftz.f32 r, e; mul.rn.f32 s, {$r0}, r; add.rn.f32 v, {$r1}, 0f00000000; "
        "mul.rn.f32 {$w0}, v, s; }", write_only_types=[Float32], read_only_args=[g, u])


def silu_sgl(g):
    """sglang act_and_mul's silu: g / (1 + expf(-g)) with CUDA's accurate expf, its final 2^j scaling FMA absorbing
    the + 1, and an IEEE division."""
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


def tma_desc_addr(atom: cute.CopyAtom) -> Int64:
    """Generic address of a TMA atom's descriptor (a kernel parameter), for hand-written TMA instructions."""
    ty = _cir.PtrType.get(_nv.TmaDescriptorTiledType.get(), _cir.AddressSpace.generic, 64)
    return _nv.get_tma_desc_addr(ty, _nv.atom_make_exec_tma(atom._trait.value)).toint()


G4 = ("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
      "[{$r0}], [{$r1}, {{$r2}, {$r3}, {$r4}, {$r5}, {$r6}}], [{$r7}];")


@cute.jit
def gather4(dst: Int32, desc: Int64, col: Int32, r0: Int32, r1: Int32, r2: Int32, r3: Int32, mbar: Int32):
    """Rows r0..r3 x one box of the descriptor's 2-D tensor (starting at column col) into dst (4 box rows)."""
    cute.arch.inline_ptx(G4, read_only_args=[dst, desc, col, r0, r1, r2, r3, mbar])


# ----------------------------------------------------------------------------- the routing kernel
class Route:
    """One cluster of NCL CTAs x 1024 threads. CTA r routes tokens [r TPC, (r + 1) TPC) (warp w: its local tokens w,
    w + 32, w + 64). Inputs: logits fp32 [R, 256], the router bias fp32 [256]. Outputs: meta, units [UMAX, UW],
    slot_tok / slot_w [SLOTS]. Every CTA counts its tokens' experts in shared memory (atomics: a token's rank among
    the CTA's tokens of the expert); after a cluster barrier every CTA reads the NCL counts of each expert (DSMEM),
    scans the experts' 16-aligned segments and unit counts (the same on every CTA) and writes its own tokens' slots;
    CTA 0 writes the unit table and the pad slots."""
    NT = 1024
    NW = NT // 32

    def __init__(self, scale: float):
        self.scale = float(scale)

    @cute.jit
    def __call__(self, logits: cute.Tensor, bias: cute.Tensor, meta: cute.Tensor, units: cute.Tensor,
                 slot_tok: cute.Tensor, slot_w: cute.Tensor, R: Int32, stream):
        self.kernel(logits, bias, meta, units, slot_tok, slot_w, R).launch(
            grid=[NCL, 1, 1], block=[self.NT, 1, 1], cluster=[NCL, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, logits: cute.Tensor, bias: cute.Tensor, meta: cute.Tensor, units: cute.Tensor,
               slot_tok: cute.Tensor, slot_w: cute.Tensor, R: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        warp = tidx // 32
        rank = cute.arch.block_idx_in_cluster()
        smem = cutlass.utils.SmemAllocator()
        tsel = smem.allocate_array(Int32, TPC * TOPK_E, byte_alignment=16).toint()   # expert of (token, k)
        tlr = smem.allocate_array(Int32, TPC * TOPK_E, byte_alignment=16).toint()    # its rank in the CTA's tokens
        tw = smem.allocate_array(Float32, TPC * TOPK_E, byte_alignment=16).toint()
        cnt = smem.allocate_array(Int32, E + 16, byte_alignment=16).toint()          # this CTA's count per expert
        bkt = smem.allocate_array(Int32, NCHM + 4, byte_alignment=16).toint()              # units per chunk count (CTA 0)
        segs = smem.allocate_array(Int32, E + 16, byte_alignment=16).toint()         # expert -> first slot
        offs = smem.allocate_array(Int32, E + 16, byte_alignment=16).toint()         # expert -> this CTA's offset
        wsum = smem.allocate_array(Int32, 2 * self.NW + 4, byte_alignment=16).toint()
        cute.arch.griddepcontrol_launch_dependents()
        bv = []
        for i in cutlass.range_constexpr(8):                       # this lane's 8 biases (constant)
            bv.append(bias[lane + 32 * i])
        if tidx < E:
            ptx.sts_b32(cnt + tidx * 4, Int32(0))
        if tidx < NCHM + 4:
            ptx.sts_b32(bkt + tidx * 4, Int32(0))
        cute.arch.griddepcontrol_wait()
        cute.arch.barrier()
        t0 = rank * TPC
        # ---- phase 1: warp w routes local tokens l = w + 32 j
        for j in cutlass.range_constexpr(TPC // 32):
            l = warp + 32 * j
            t = t0 + l
            if t < R:
                sg = cute.make_rmem_tensor((8,), Float32)
                key = cute.make_rmem_tensor((8,), Int32)
                lv = []
                for i in cutlass.range_constexpr(8):
                    lv.append(logits[t * E + lane + 32 * i])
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
                # TRT-LLM's ScaledSumNormalize: the sum is an xor butterfly over the warp (zeros beyond lane 7),
                # w = sig * scale / sum, kept as the bf16 weight
                ssum = wk
                for d in cutlass.range_constexpr(5):
                    ssum = ssum + ptx.shfl_xor_f32(ssum, Int32(16 >> d))
                if lane < TOPK_E:
                    q = l * TOPK_E + lane
                    ptx.sts_b32(tsel + q * 4, ek)
                    ptx.sts_f32(tw + q * 4, ptx.round_bf16(_div_full(wk * Float32(self.scale), ssum)))
                    r_ = cute.arch.inline_ptx("atom.shared.add.u32 {$w0}, [{$r0}], 1;", write_only_types=[Int32],
                                              read_only_args=[cnt + ek * 4])
                    ptx.sts_b32(tlr + q * 4, r_)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        # ---- phase 2 (every CTA): thread e < 256 the expert's total and this CTA's offset (DSMEM), thread 256 the
        # shared expert (R rows); 16-aligned segments and unit counts scanned over e = 0 .. 256 (warps 0 .. 8)
        c = Int32(0)
        off = Int32(0)
        if tidx < E:
            for q in cutlass.range_constexpr(NCL):
                v = _ld_cluster_b32(cnt + tidx * 4, Int32(q))
                if q < rank:
                    off = off + v
                c = c + v
        if tidx == E:
            c = R
            off = t0
        padded = ((c + 15) >> 4) << 4
        nu = (c + (NB - 1)) // NB
        packed = padded | (nu << 16)
        incl = ptx.warp_incl_scan(packed, lane)
        if lane == 31:
            ptx.sts_b32(wsum + warp * 4, incl)
        cute.arch.barrier()
        wpre = Int32(0)
        for w in cutlass.range_constexpr(E // 32 + 1):
            v = ptx.lds_b32(wsum + w * 4)
            if w < warp:
                wpre = wpre + v
        excl = wpre + incl - packed
        sg0 = excl & 0xFFFF
        if tidx <= E:
            ptx.sts_b32(segs + tidx * 4, sg0)
            ptx.sts_b32(offs + tidx * 4, off)
        # CTA 0: the unit table sorted by chunk count, heavy units first (the grouped GEMMs take their items from a
        # dynamic queue in table order: a heavy item taken last would be the kernel's tail). Expert e's units: nu - 1
        # full ones (8 chunks) and the last (ceil(rest / 16) chunks); their ranks within a chunk-count bucket from
        # shared atomics (any order: the order only schedules disjoint work)
        nl = c - (nu - 1) * NB
        nch_l = (nl + 15) >> 4
        r_full = Int32(0)
        r_last = Int32(0)
        if rank == 0:
            if (tidx <= E) & (nu > 0):
                if nu > 1:
                    r_full = cute.arch.inline_ptx("atom.shared.add.u32 {$w0}, [{$r0}], {$r1};", write_only_types=[Int32],
                                                  read_only_args=[bkt + NCHM * 4, nu - 1])
                r_last = cute.arch.inline_ptx("atom.shared.add.u32 {$w0}, [{$r0}], 1;", write_only_types=[Int32],
                                              read_only_args=[bkt + nch_l * 4])
        cute.arch.barrier()
        if rank == 0:
            if (tidx <= E) & (nu > 0):
                # bucket b's first position: the units of more chunks before it
                o_full = Int32(0)
                o_last = Int32(0)
                for b in cutlass.range_constexpr(NCHM, 0, -1):
                    v = ptx.lds_b32(bkt + b * 4)
                    if b > nch_l:
                        o_last = o_last + v
                for j in cutlass.range(nu - 1, unroll=1):
                    pos = o_full + r_full + j
                    units[pos * UW] = tidx
                    units[pos * UW + 1] = sg0 + j * NB
                    units[pos * UW + 2] = Int32(NB)
                pos = o_last + r_last
                units[pos * UW] = tidx
                units[pos * UW + 1] = sg0 + (nu - 1) * NB
                units[pos * UW + 2] = nl
            if tidx <= E:
                # pad slots: token 0, weight 0 (their outputs are never stored)
                for j in cutlass.range(c, padded, unroll=1):
                    slot_tok[sg0 + j] = Int32(0)
                    slot_w[sg0 + j] = Float32(0.0)
            if tidx == E:
                meta[0] = (excl >> 16) + nu                       # every routed unit + the shared ones
                meta[1] = Int32(0)                                # the grouped GEMMs' queue counters (g1, g2)
                meta[2] = Int32(0)
        cute.arch.barrier()
        # ---- phase 3: this CTA's tokens' slots
        for q in cutlass.range(tidx, TPC * TOPK_E, self.NT, unroll=1):
            l = q // TOPK_E
            t = t0 + l
            if t < R:
                e = ptx.lds_b32(tsel + q * 4)
                sl = ptx.lds_b32(segs + e * 4) + ptx.lds_b32(offs + e * 4) + ptx.lds_b32(tlr + q * 4)
                slot_tok[sl] = t
                slot_w[sl] = ptx.lds_f32(tw + q * 4)
        sh0 = ptx.lds_b32(segs + E * 4)
        for l in cutlass.range(tidx, TPC, self.NT, unroll=1):
            t = t0 + l
            if t < R:
                slot_tok[sh0 + t] = t
                slot_w[sh0 + t] = Float32(1.0)
        # the peers' shared memory stays alive until every CTA's DSMEM reads are done
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()


# the wide MMA (Grouped(wide)): one tcgen05.mma of N = 16 nch per K = 16 step over an item's nch token chunks (their B
# tiles are consecutive rows of the stage, their accumulators consecutive TMEM columns), the instruction descriptor a
# runtime register (N varies per item): kind::f16, D F32, A / B BF16 K-major, M = 128
W_DESC_HI = 0x40004040                 # smem descriptor bits 32..63: SBO 1024 B, version 1, SWIZZLE_128B
W_LBO = 0x10000                        # K-major SW128 descriptors: LBO field 1
W_IDESC0 = (1 << 4) | (1 << 7) | (1 << 10) | ((128 >> 4) << 24)
W_UMMA = ("{\n.reg .pred p;\n.reg .b64 da, db;\n"
          "mov.b64 da, {{$r1}, %s};\nmov.b64 db, {{$r2}, %s};\n"
          "setp.ne.b32 p, {$r3}, 0;\n"
          "tcgen05.mma.cta_group::1.kind::f16 [{$r0}], da, db, {$r4}, p;\n}") % (hex(W_DESC_HI), hex(W_DESC_HI))


@cute.jit
def w_umma(tmem: Int32, a_lo: Int32, b_lo: Int32, acc: Int32, idsc: Int32):
    cute.arch.inline_ptx(W_UMMA, read_only_args=[tmem, a_lo, b_lo, acc, idsc])


# ----------------------------------------------------------------------------- the routing kernels (two-pass form)
# per-expert token counters (int32 [E + 16], zero at rest: RouteTable re-zeroes them) and per (token, k) records
# rec [RMAX * 8 * 2] (expert | rank << 9, bf16 weight bits as fp32)
class RouteTop8:
    """Pass 1, token-parallel: warp w of CTA c routes token t = 8 c + w (Route's per-token recipe: sigmoid + bias,
    TRT-LLM's top-8 tie rule, weights sig / sum * 2.5 as bf16) and claims its rank in each of its 8 experts' token lists
    by a global atomic add on the expert's counter; record (expert, rank, weight) per (token, k)."""
    NT = 256
    TPB = NT // 32

    def __init__(self, scale: float):
        self.scale = float(scale)

    @cute.jit
    def __call__(self, logits: cute.Tensor, bias: cute.Tensor, ecnt: cute.Tensor, rec: cute.Tensor, R: Int32, stream):
        self.kernel(logits, bias, ecnt, rec, R).launch(grid=[(R + self.TPB - 1) // self.TPB, 1, 1],
                                                       block=[self.NT, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, logits: cute.Tensor, bias: cute.Tensor, ecnt: cute.Tensor, rec: cute.Tensor, R: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        cb, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        bv = []
        for i in cutlass.range_constexpr(8):                       # this lane's 8 biases (constant)
            bv.append(bias[lane + 32 * i])
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        t = cb * self.TPB + warp
        if t < R:
            sg = cute.make_rmem_tensor((8,), Float32)
            key = cute.make_rmem_tensor((8,), Int32)
            lv = []
            for i in cutlass.range_constexpr(8):
                lv.append(logits[t * E + lane + 32 * i])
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
            ssum = wk
            for d in cutlass.range_constexpr(5):
                ssum = ssum + ptx.shfl_xor_f32(ssum, Int32(16 >> d))
            if lane < TOPK_E:
                r_ = cute.arch.atomic_add(ecnt.iterator + ek, Int32(1), sem="relaxed", scope="gpu")
                q = (t * TOPK_E + lane) * 2
                rec[q] = ek | (r_ << 9)
                rec[q + 1] = ptx.round_bf16(_div_full(wk * Float32(self.scale), ssum)).bitcast(Int32)


MOE_GLAST = int(_os0.environ.get("MOE_GLAST", "1"))


class RouteTable:
    NT = 1024
    NW = NT // 32

    def __init__(self, ilv: int = 0, hmin: int = 5, glast=None, rr=None):
        self.ilv = ilv
        self.hmin = hmin
        self.glast = bool(MOE_GLAST if glast is None else glast)
        self.rr = bool(MOE_RR if rr is None else rr)

    @cute.jit
    def perm(self, pos: Int32, h: Int32, k: Int32):
        """The interleaved position of sorted unit pos (h heavy units, k light units after each)."""
        r = pos
        if pos < h:
            r = pos * (k + 1)
        else:
            q = pos - h
            if q < k * h:
                r = (q // k) * (k + 1) + 1 + (q - (q // k) * k)
            else:
                r = (k + 1) * h + (q - k * h)
        return r

    @cute.jit
    def build(self, c: Int32, tidx: Int32, lane: Int32, warp: Int32, segs: Int32, wsum: Int32, bkt: Int32,
              meta: cute.Tensor, units: cute.Tensor, slot_tok: cute.Tensor, slot_w: cute.Tensor):
        """Thread e <= E holding expert e's count c (the shared expert's at e = E): the 16-aligned segments (segs), the
        unit table sorted by chunk count (heavy first, ilv / glast / rr), the pad slots and meta."""
        padded = ((c + 15) >> 4) << 4
        nu = (c + (NB - 1)) // NB
        packed = padded | (nu << 16)
        incl = ptx.warp_incl_scan(packed, lane)
        if lane == 31:
            ptx.sts_b32(wsum + warp * 4, incl)
        cute.arch.barrier()
        wpre = Int32(0)
        for w in cutlass.range_constexpr(E // 32 + 1):
            v = ptx.lds_b32(wsum + w * 4)
            if w < warp:
                wpre = wpre + v
        excl = wpre + incl - packed
        sg0 = excl & 0xFFFF
        if tidx <= E:
            ptx.sts_b32(segs + tidx * 4, sg0)
        nl = c - (nu - 1) * NB
        nch_l = (nl + 15) >> 4
        r_full = Int32(0)
        r_last = Int32(0)
        if (tidx <= E) & (nu > 0):
            if cutlass.const_expr(self.glast):
                if nu > 1:
                    # the expert's nu units as one block of the full bucket, its partial unit last
                    r_full = cute.arch.inline_ptx("atom.shared.add.u32 {$w0}, [{$r0}], {$r1};",
                                                  write_only_types=[Int32], read_only_args=[bkt + NCHM * 4, nu])
                else:
                    r_last = cute.arch.inline_ptx("atom.shared.add.u32 {$w0}, [{$r0}], 1;", write_only_types=[Int32],
                                                  read_only_args=[bkt + nch_l * 4])
            else:
                if nu > 1:
                    r_full = cute.arch.inline_ptx("atom.shared.add.u32 {$w0}, [{$r0}], {$r1};",
                                                  write_only_types=[Int32], read_only_args=[bkt + NCHM * 4, nu - 1])
                r_last = cute.arch.inline_ptx("atom.shared.add.u32 {$w0}, [{$r0}], 1;", write_only_types=[Int32],
                                              read_only_args=[bkt + nch_l * 4])
        cute.arch.barrier()
        if (tidx <= E) & (nu > 0):
            o_full = Int32(0)
            o_last = Int32(0)
            nh = Int32(0)
            nall = Int32(0)
            for b in cutlass.range_constexpr(NCHM, 0, -1):
                v = ptx.lds_b32(bkt + b * 4)
                if b > nch_l:
                    o_last = o_last + v
                if cutlass.const_expr(b >= self.hmin):
                    nh = nh + v
                nall = nall + v
            kl = Int32(0)
            if cutlass.const_expr(self.ilv > 0):
                if nh > 0:
                    kl = (nall - nh) // nh
                    kl = Int32(self.ilv) if kl > self.ilv else kl
            for j in cutlass.range(nu - 1, unroll=1):
                pos = o_full + r_full + j
                if cutlass.const_expr(self.ilv > 0):
                    pos = self.perm(pos, nh, kl)
                units[pos * UW] = tidx
                units[pos * UW + 1] = sg0 + j * NB
                units[pos * UW + 2] = Int32(NB)
                if cutlass.const_expr(self.rr):
                    units[pos * UW + 3] = Int32(1)
            pos = o_last + r_last
            if cutlass.const_expr(self.glast):
                if nu > 1:
                    pos = o_full + r_full + (nu - 1)
            if cutlass.const_expr(self.ilv > 0):
                pos = self.perm(pos, nh, kl)
            units[pos * UW] = tidx
            units[pos * UW + 1] = sg0 + (nu - 1) * NB
            units[pos * UW + 2] = nl
            if cutlass.const_expr(self.rr):
                units[pos * UW + 3] = Int32(0)
        if tidx <= E:
            for j in cutlass.range(c, padded, unroll=1):
                slot_tok[sg0 + j] = Int32(0)
                slot_w[sg0 + j] = Float32(0.0)
        if tidx == E:
            meta[0] = (excl >> 16) + nu
            meta[1] = Int32(0)
            meta[2] = Int32(0)

    @cute.jit
    def __call__(self, ecnt: cute.Tensor, rec: cute.Tensor, meta: cute.Tensor, units: cute.Tensor,
                 slot_tok: cute.Tensor, slot_w: cute.Tensor, done1: cute.Tensor, R: Int32, stream):
        self.kernel(ecnt, rec, meta, units, slot_tok, slot_w, done1, R).launch(
            grid=[1, 1, 1], block=[self.NT, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, ecnt: cute.Tensor, rec: cute.Tensor, meta: cute.Tensor, units: cute.Tensor,
               slot_tok: cute.Tensor, slot_w: cute.Tensor, done1: cute.Tensor, R: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        warp = tidx // 32
        smem = cutlass.utils.SmemAllocator()
        segs = smem.allocate_array(Int32, E + 16, byte_alignment=16).toint()
        wsum = smem.allocate_array(Int32, 2 * self.NW + 4, byte_alignment=16).toint()
        bkt = smem.allocate_array(Int32, NCHM + 4, byte_alignment=16).toint()
        if tidx < NCHM + 4:
            ptx.sts_b32(bkt + tidx * 4, Int32(0))
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if tidx < UMAX + 16:
            done1[tidx] = Int32(0)              # the per-unit G1 completion counts (GroupedFused, Grouped(early)) + G1DONE
        c = Int32(0)
        if tidx < E:
            c = ecnt[tidx]
            ecnt[tidx] = Int32(0)                                  # zero at rest for the next call
        if tidx == E:
            c = R
        self.build(c, tidx, lane, warp, segs, wsum, bkt, meta, units, slot_tok, slot_w)
        # the (token, k) records -> slots; the shared expert's R slots
        for q in cutlass.range(tidx, R * TOPK_E, self.NT, unroll=1):
            r0 = rec[2 * q]
            e = r0 & 511
            sl = ptx.lds_b32(segs + e * 4) + (r0 >> 9)
            slot_tok[sl] = q // TOPK_E
            slot_w[sl] = rec[2 * q + 1].bitcast(Float32)
        sh0 = ptx.lds_b32(segs + E * 4)
        for t in cutlass.range(tidx, R, self.NT, unroll=1):
            slot_tok[sh0 + t] = t
            slot_w[sh0 + t] = Float32(1.0)


# the own-row routing (OWNR): each rank routes its own M rows while the gather's peer rows are in flight, then the
# records and per-expert counts are exchanged (multicast) and every rank builds the same table from all four ranks'
XR_RECW = 192 * 8 * 2          # (dp4l_comm.XR_*: the exchange buffer's layout, int32 words)
XR_REC = 0
XR_CNTW = 264
XR_CNT = 4 * XR_RECW
XR_FLAG = XR_CNT + 4 * XR_CNTW
MC_ST_V4_B32 = "multimem.st.global.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};"
MC_RED_REL_SYS = "multimem.red.release.sys.global.add.u32 [{$r0}], {$r1};"
FENCE_SYS = "fence.acq_rel.sys;"
LD_ACQ_SYS = "ld.acquire.sys.global.b32 {$w0}, [{$r0}];"


class RouteTop8X(RouteTop8):
    """RouteTop8 over this rank's own M rows (logits [M, E] of its normed rows): ranks within an expert by this rank's
    counters ecnt (zero at rest); each token's 8 records multicast into slot `rank` of every rank's exchange buffer;
    the grid's last CTA (arrival counter arr[0], re-zeroed) multicasts the M rows' per-expert counts, re-zeroes ecnt
    and releases this rank's cumulative flag on every rank (+1, sys scope: the records and counts before it)."""

    @cute.jit
    def __call__(self, logits: cute.Tensor, bias: cute.Tensor, ecnt: cute.Tensor, arr: cute.Tensor, xr_mc: Int64,
                 rank: Int32, M: Int32, stream):
        self.kx(logits, bias, ecnt, arr, xr_mc, rank, M).launch(grid=[(M + self.TPB - 1) // self.TPB, 1, 1],
                                                               block=[self.NT, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kx(self, logits: cute.Tensor, bias: cute.Tensor, ecnt: cute.Tensor, arr: cute.Tensor, xr_mc: Int64,
           rank: Int32, M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        cb, _, _ = cute.arch.block_idx()
        nb, _, _ = cute.arch.grid_dim()
        lane = tidx % 32
        warp = tidx // 32
        smem = cutlass.utils.SmemAllocator()
        last = smem.allocate_array(Int32, 4, byte_alignment=16)
        bv = []
        for i in cutlass.range_constexpr(8):                       # this lane's 8 biases (constant)
            bv.append(bias[lane + 32 * i])
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        t = cb * self.TPB + warp
        if t < M:
            sg = cute.make_rmem_tensor((8,), Float32)
            key = cute.make_rmem_tensor((8,), Int32)
            lv = []
            for i in cutlass.range_constexpr(8):
                lv.append(logits[t * E + lane + 32 * i])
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
            ssum = wk
            for d in cutlass.range_constexpr(5):
                ssum = ssum + ptx.shfl_xor_f32(ssum, Int32(16 >> d))
            r0 = Int32(0)
            r1 = Int32(0)
            if lane < TOPK_E:
                r_ = cute.arch.atomic_add(ecnt.iterator + ek, Int32(1), sem="relaxed", scope="gpu")
                r0 = ek | (r_ << 9)
                r1 = ptx.round_bf16(_div_full(wk * Float32(self.scale), ssum)).bitcast(Int32)
            n0 = cute.arch.shuffle_sync(r0, lane + 1)
            n1 = cute.arch.shuffle_sync(r1, lane + 1)
            if (lane < TOPK_E) & ((lane & 1) == 0):
                dst = xr_mc + Int64((XR_REC + rank * XR_RECW + (t * TOPK_E + lane) * 2) * 4)
                cute.arch.inline_ptx(MC_ST_V4_B32, read_only_args=[dst, r0, r1, n0, n1])
        cute.arch.barrier()
        if tidx == 0:
            cute.arch.inline_ptx(FENCE_SYS)
            old = cute.arch.atomic_add(arr.iterator, Int32(1), sem="acq_rel", scope="gpu")
            last[0] = Int32(1) if old == nb - Int32(1) else Int32(0)
        cute.arch.barrier()
        if last[0] != Int32(0):
            # every CTA's counter increments precede its arrival (acq_rel): this rank's counts are final
            for e4 in cutlass.range(tidx, E // 4, self.NT, unroll=1):
                c0 = ecnt[4 * e4]
                c1 = ecnt[4 * e4 + 1]
                c2 = ecnt[4 * e4 + 2]
                c3 = ecnt[4 * e4 + 3]
                dst = xr_mc + Int64((XR_CNT + rank * XR_CNTW + 4 * e4) * 4)
                cute.arch.inline_ptx(MC_ST_V4_B32, read_only_args=[dst, c0, c1, c2, c3])
                ecnt[4 * e4] = Int32(0)
                ecnt[4 * e4 + 1] = Int32(0)
                ecnt[4 * e4 + 2] = Int32(0)
                ecnt[4 * e4 + 3] = Int32(0)
            cute.arch.barrier()
            if tidx == 0:
                arr[0] = Int32(0)
                cute.arch.inline_ptx(FENCE_SYS)
                cute.arch.inline_ptx(MC_RED_REL_SYS, read_only_args=[xr_mc + Int64((XR_FLAG + 32 * rank) * 4),
                                                                      Int32(1)])


class RouteTable4(RouteTable):
    """RouteTable over the four ranks' exchanged own-row routings (OWNR): thread 0 waits for every source rank's
    flag to reach this call's target (ctr[OWN_T] + 1, then stored); expert e's count is the sum of the ranks'
    counts, rank q's records of e take the slots after the lower ranks' (rank-major: the same table on every rank);
    token = q M + the record's row. The shared expert's R slots as RouteTable's."""

    @cute.jit
    def __call__(self, xr: cute.Tensor, ctr: cute.Tensor, own_t: Int32, meta: cute.Tensor, units: cute.Tensor,
                 slot_tok: cute.Tensor, slot_w: cute.Tensor, done1: cute.Tensor, M: Int32, stream):
        self.k4(xr, ctr, own_t, meta, units, slot_tok, slot_w, done1, M).launch(
            grid=[1, 1, 1], block=[self.NT, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def k4(self, xr: cute.Tensor, ctr: cute.Tensor, own_t: Int32, meta: cute.Tensor, units: cute.Tensor,
           slot_tok: cute.Tensor, slot_w: cute.Tensor, done1: cute.Tensor, M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        warp = tidx // 32
        smem = cutlass.utils.SmemAllocator()
        segs = smem.allocate_array(Int32, E + 16, byte_alignment=16).toint()
        wsum = smem.allocate_array(Int32, 2 * self.NW + 4, byte_alignment=16).toint()
        bkt = smem.allocate_array(Int32, NCHM + 4, byte_alignment=16).toint()
        offs = smem.allocate_array(Int32, 4 * (E + 16), byte_alignment=16).toint()
        if tidx < NCHM + 4:
            ptx.sts_b32(bkt + tidx * 4, Int32(0))
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if tidx < UMAX + 16:
            done1[tidx] = Int32(0)              # the per-unit G1 completion counts (Grouped(early)) + G1DONE
        xb = xr.iterator.toint()
        if tidx < 4:
            tgt = ctr[own_t] + Int32(1)
            v = cute.arch.inline_ptx(LD_ACQ_SYS, write_only_types=[Int32],
                                     read_only_args=[xb + Int64((XR_FLAG + 32 * tidx) * 4)])
            while (v - tgt) < Int32(0):
                v = cute.arch.inline_ptx(LD_ACQ_SYS, write_only_types=[Int32],
                                         read_only_args=[xb + Int64((XR_FLAG + 32 * tidx) * 4)])
        cute.arch.barrier()
        if tidx == 0:
            ctr[own_t] = ctr[own_t] + Int32(1)
        R = M * Int32(4)
        c = Int32(0)
        if tidx < E:
            run = Int32(0)
            for q in cutlass.range_constexpr(4):
                ptx.sts_b32(offs + (q * (E + 16) + tidx) * 4, run)
                run = run + xr[XR_CNT + q * XR_CNTW + tidx]
            c = run
        if tidx == E:
            c = R
        self.build(c, tidx, lane, warp, segs, wsum, bkt, meta, units, slot_tok, slot_w)
        # the four ranks' (token, k) records -> slots (rank-major within an expert); the shared expert's R slots
        nrec = M * TOPK_E
        for q2 in cutlass.range(tidx, 4 * nrec, self.NT, unroll=1):
            q = q2 // nrec
            j = q2 - q * nrec
            r0 = xr[XR_REC + q * XR_RECW + 2 * j]
            e = r0 & 511
            sl = ptx.lds_b32(segs + e * 4) + ptx.lds_b32(offs + (q * (E + 16) + e) * 4) + (r0 >> 9)
            slot_tok[sl] = q * M + j // TOPK_E
            slot_w[sl] = xr[XR_REC + q * XR_RECW + 2 * j + 1].bitcast(Float32)
        sh0 = ptx.lds_b32(segs + E * 4)
        for t in cutlass.range(tidx, R, self.NT, unroll=1):
            slot_tok[sh0 + t] = t
            slot_w[sh0 + t] = Float32(1.0)


# ----------------------------------------------------------------------------- the grouped GEMMs
class Grouped:
    THREADS = 192
    SMEM = 232448 - 1024                     # dynamic shared memory per CTA (sm103), less the barriers

    def __init__(self, mode: int, G: int, nch: int = NB // 16, wide: bool = False, early: bool = False,
                 stage2: bool = False, prefetch2=None, meta_warp=None, epilogue_warps=None):
        # nch: 16-token chunks a unit may need (min(8, ceil(R / 16)): the per-width build); the B stages reserve nch
        # chunks, the rest of shared memory goes to the weight stages (<= 12)
        assert 1 <= nch <= NB // 16
        self.NCH = nch
        self.EW = (G2_EW if epilogue_warps is None else int(epilogue_warps)) if mode == 2 else 4
        assert self.EW in (4, 8)
        self.wide = bool(wide)
        # early (the G1 -> G2 seam by units instead of the grid): mode 1's epilogue warps each release +1 on
        # done1[unit] after an item's h stores (EARLY_TARGET per unit); mode 2 waits for its item's unit count instead
        # of GEMM1's grid completion, so its CTAs work on the SMs GEMM1's tail frees
        self.early = bool(early)
        self.stage2 = bool(stage2) and mode == 2 and not G2_V4
        assert self.EW == 4 or (not self.stage2 and not G2_V4), "EW8 uses register metadata only"
        self.prefetch2 = bool(G2_PF if prefetch2 is None else prefetch2)
        self.meta_warp = bool(G2_WARP if meta_warp is None else meta_warp) and mode == 2
        # mode 1: the SwiGLU half exchange; mode 2 (G2_V4): a chunk's [16 tokens][132] fp32 transpose (v4 reds)
        self.XB = 2 * 64 * 8 if mode == 1 else (16 * 132 if G2_V4 else (2 * 2 * NB if self.stage2 else 4))
        stg = min(12, (self.SMEM - 4 * self.XB) // (128 * BK * 2 + nch * 16 * BK * 2))
        self.mode, self.G, self.STG = mode, G, stg
        self.K = H if mode == 1 else INTER
        self.KB = self.K // BK
        self.TPE = G1_TILES if mode == 1 else G2_TILES
        self.NT = NEX * self.TPE
        self.mma_tiler = (128, 16, BK)
        self.a_bytes = 128 * BK * 2
        self.b_bytes = 16 * BK * 2

    @cute.jit
    def __call__(self, W: cute.Tensor, X: cute.Tensor, meta: cute.Tensor, units: cute.Tensor, slot_tok: cute.Tensor,
                 slot_w: cute.Tensor, dst: cute.Tensor, done1: cute.Tensor, R: Int32, stream):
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
            gX = cute.make_tensor(X.iterator, cute.make_layout((H, R), stride=(1, H)))
            lay = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((BK, 1), stride=(1, BK)))
            tma_atom_b, tma_tensor_b = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), gX, lay, (BK, 1))
        else:
            mB = cute.make_tensor(X.iterator, cute.make_layout((SLOTS, INTER), stride=(INTER, 1)))
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                op, mB, cute.select(sB_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        self.kernel(tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b,
                    meta, units, slot_tok, slot_w, dst, done1).launch(
            grid=[self.G, 1, 1], block=[(self.EW + 2) * 32, 1, 1], stream=stream, use_pdl=True)

    @cute.jit
    def wait_unit(self, done1: cute.Tensor, u: Int32, lane: Int32, known: Int32) -> Int32:
        kn = known
        if cutlass.const_expr(EARLY_WAIT):
            if known == Int32(0):
                g = cute.arch.make_warp_uniform(cute.arch.inline_ptx(
                    LD_ACQ_GPU, write_only_types=[Int32], read_only_args=[(done1.iterator + G1DONE).toint()]))
                if g >= Int32(self.G):
                    kn = Int32(1)
                else:
                    a = (done1.iterator + u).toint()
                    d1 = cute.arch.make_warp_uniform(cute.arch.inline_ptx(LD_ACQ_GPU, write_only_types=[Int32],
                                                                          read_only_args=[a]))
                    while d1 < Int32(EARLY_TARGET):
                        d1 = cute.arch.make_warp_uniform(cute.arch.inline_ptx(LD_ACQ_GPU, write_only_types=[Int32],
                                                                              read_only_args=[a]))
                if cutlass.const_expr(EARLY_ONCE):
                    kn = Int32(1)
                if cutlass.const_expr(EARLY_FENCE):
                    cute.arch.fence_proxy("async.global")
        return kn

    @cute.jit
    def epilogue(self, tmem_ptr, acc_layout, accf, acce, qfull, qempty, qid: Int32, nitems: Int32, units: cute.Tensor,
                 slot_tok: cute.Tensor, slot_w: cute.Tensor, dst: cute.Tensor, sXB: cute.Tensor, tid: Int32,
                 lane: Int32, done1: cute.Tensor):
        """Epilogue warps drain alternate chunks; each group maps 128 threads to the tile's TMEM lanes."""
        # ---------------- epilogue: thread t = TMEM lane t = row t of the item's W tile
        atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)), Float32)
        dbase = dst.iterator.toint()
        # Two epilogue warpgroups may drain alternate token chunks from the
        # same allocated TMEM tile. Both must retire before its reuse.
        chunk0 = Int32(0)
        ep_tid = tid
        if cutlass.const_expr(self.EW == 8):
            chunk0 = cute.arch.make_warp_uniform(tid // 128)
            ep_tid = tid % 128
        tkq = cute.make_rmem_tensor((16,), Int32)          # (G2_PF) the next chunk's (token, weight) pairs
        wkq = cute.make_rmem_tensor((16,), Float32)
        # Each warp holds the unit's metadata in striped registers. At most four
        # coalesced loads per lane replace eight dependent broadcast round trips.
        npair: cutlass.Constexpr = (self.NCH + 1) // 2
        tkw = cute.make_rmem_tensor((npair,), Int32)
        wkw = cute.make_rmem_tensor((npair,), Float32)
        j = Int32(0)
        q = Int32(0)
        go = Int32(1)
        while go != 0:
            slot = q % QD
            cute.arch.mbarrier_wait(qfull + slot, (q // QD) & 1)
            i = ptx.lds_b32(qid + slot * 4)
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(qempty + slot)
            q = q + 1
            if i >= nitems:
                go = Int32(0)
            else:
                e, tile, s0, n = self.decode(i, units)
                nch = (n + 15) >> 4
                buf = j % 2
                if cutlass.const_expr(self.stage2):
                    # this item's pairs: thread t loads token t's (one coalesced load each), into buffer buf
                    if tid < n:
                        sXB[buf * (2 * NB) + tid] = slot_tok[s0 + tid].bitcast(Float32)
                        sXB[buf * (2 * NB) + NB + tid] = slot_w[s0 + tid]
                    cute.arch.barrier(barrier_id=1, number_of_threads=128)
                if cutlass.const_expr(self.meta_warp and not self.stage2 and not G2_V4):
                    for p in cutlass.range_constexpr(npair):
                        ix = lane + Int32(32 * p)
                        tkp = Int32(0)
                        wkp = Float32(0.0)
                        if ix < n:
                            tkp = slot_tok[s0 + ix]
                            wkp = slot_w[s0 + ix]
                        tkw[p] = tkp
                        wkw[p] = wkp
                elif cutlass.const_expr(self.mode == 2 and self.prefetch2 and not self.stage2 and not G2_V4):
                    cfirst = chunk0 if chunk0 < nch else Int32(0)
                    cute.autovec_copy(cute.make_tensor((slot_tok.iterator + s0 + cfirst * 16).align(64),
                                                       cute.make_layout((16,))),
                                      tkq)
                    cute.autovec_copy(cute.make_tensor((slot_w.iterator + s0 + cfirst * 16).align(64),
                                                       cute.make_layout((16,))),
                                      wkq)
                _ipush("e_accf", self.mode == 2)
                cute.arch.mbarrier_wait(accf + buf, (j // 2) & 1)
                _ipop(self.mode == 2)
                _ipushp("e_item", self.mode == 2, nch)
                for c in cutlass.range(chunk0, nch, self.EW // 4, unroll=1):
                    acc = cute.make_tensor(tmem_ptr + (buf * NB + c * 16), acc_layout)
                    thr = tcgen05.make_tmem_copy(atom, acc).get_slice(ep_tid)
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
                        for qq in cutlass.range_constexpr(8):
                            if up_half:
                                sXB[ii * 8 + qq] = tR[qq]                 # u[i][0..7] for the gate thread
                            else:
                                sXB[512 + ii * 8 + qq] = tR[8 + qq]       # g[i][8..15] for the up thread
                        cute.arch.barrier(barrier_id=1, number_of_threads=128)
                        for qq in cutlass.range_constexpr(8):
                            tok = off8 + qq
                            gv = tR[qq]
                            uv = sXB[ii * 8 + qq]
                            if up_half:
                                gv = sXB[512 + ii * 8 + qq]
                                uv = tR[8 + qq]
                            hv = Float32(0.0)
                            if e == SH:
                                # the shared expert: sglang silu_and_mul of the bf16 gate | up
                                hv = fp.mul(ptx.round_bf16(uv), silu_sgl(ptx.round_bf16(gv)))
                            else:
                                hv = silu_mul_trt(gv, uv)
                            if c * 16 + tok < n:
                                ptx.st_b16(dbase + Int64((sb + tok) * INTER + tile * 64 + ii) * 2,
                                           ptx.bf16_bits_sat(hv))
                        cute.arch.barrier(barrier_id=1, number_of_threads=128)
                    elif cutlass.const_expr(G2_V4):
                        # w * bf16(y) of the chunk's 16 tokens x this row through shared memory ([token][132]
                        # fp32), then thread t: token t // 8, rows 16 (t % 8) .. + 15 as four red.add.v4.f32
                        wk = cute.make_rmem_tensor((16,), Float32)
                        cute.autovec_copy(cute.make_tensor((slot_w.iterator + sb).align(64),
                                                           cute.make_layout((16,))), wk)
                        for jj in cutlass.range_constexpr(16):
                            sXB[jj * 132 + tid] = wk[jj] * ptx.round_bf16(tR[jj])
                        cute.arch.barrier(barrier_id=1, number_of_threads=128)
                        tj = tid >> 3
                        r16 = (tid & 7) * 16
                        if c * 16 + tj < n:
                            tok = slot_tok[sb + tj]
                            ra = dbase + Int64(tok * H + tile * 128 + r16) * 4
                            for i4 in cutlass.range_constexpr(4):
                                v = cute.make_rmem_tensor((4,), Float32)
                                cute.autovec_copy(cute.make_tensor((sXB.iterator + (tj * 132 + r16 + 4 * i4))
                                                                   .align(16), cute.make_layout((4,))), v)
                                ptx.red_add_v4_f32(ra + Int64(16 * i4), v[0], v[1], v[2], v[3])
                        cute.arch.barrier(barrier_id=1, number_of_threads=128)
                    elif cutlass.const_expr(self.stage2):
                        # the chunk's 16 pairs from the item's staged buffer (shared-memory broadcasts)
                        tkf = cute.make_rmem_tensor((16,), Float32)
                        wk = cute.make_rmem_tensor((16,), Float32)
                        # (16-byte alignment only: the xb buffer is 16-byte aligned in the shared storage)
                        cute.autovec_copy(cute.make_tensor((sXB.iterator + (buf * (2 * NB) + c * 16)).align(16),
                                                           cute.make_layout((16,))), tkf)
                        cute.autovec_copy(cute.make_tensor((sXB.iterator + (buf * (2 * NB) + NB + c * 16)).align(16),
                                                           cute.make_layout((16,))), wk)
                        for jj in cutlass.range_constexpr(16):
                            if c * 16 + jj < n:
                                ptx.red_add_f32(dbase + Int64(tkf[jj].bitcast(Int32) * H + tile * 128 + tid) * 4,
                                                wk[jj] * ptx.round_bf16(tR[jj]))
                    elif cutlass.const_expr(self.meta_warp):
                        # The chunk's 16 tokens occupy a half warp in one of
                        # the striped register pairs. No shared-memory barrier.
                        tk_lane = tkw[0]
                        wk_lane = wkw[0]
                        for p in cutlass.range_constexpr(1, npair):
                            if (c >> 1) == Int32(p):
                                tk_lane = tkw[p]
                                wk_lane = wkw[p]
                        for jj in cutlass.range_constexpr(16):
                            src_lane = (c & 1) * 16 + Int32(jj)
                            tk = cute.arch.shuffle_sync(tk_lane, src_lane)
                            wk = cute.arch.shuffle_sync(wk_lane, src_lane)
                            if c * 16 + jj < n:
                                ptx.red_add_f32(dbase + Int64(tk * H + tile * 128 + ep_tid) * 4,
                                               wk * ptx.round_bf16(tR[jj]))
                    elif cutlass.const_expr(self.prefetch2):
                        # this chunk's pairs (loaded before the accumulator wait / during the previous chunk); the
                        # next chunk's issued now, consumed after this chunk's reds
                        tk = cute.make_rmem_tensor((16,), Int32)
                        wk = cute.make_rmem_tensor((16,), Float32)
                        for jj in cutlass.range_constexpr(16):
                            tk[jj] = tkq[jj]
                            wk[jj] = wkq[jj]
                        if c + self.EW // 4 < nch:
                            cute.autovec_copy(cute.make_tensor((slot_tok.iterator + (sb + 4 * self.EW)).align(64),
                                                               cute.make_layout((16,))), tkq)
                            cute.autovec_copy(cute.make_tensor((slot_w.iterator + (sb + 4 * self.EW)).align(64),
                                                               cute.make_layout((16,))), wkq)
                        for jj in cutlass.range_constexpr(16):
                            if c * 16 + jj < n:
                                ptx.red_add_f32(dbase + Int64(tk[jj] * H + tile * 128 + ep_tid) * 4,
                                                wk[jj] * ptx.round_bf16(tR[jj]))
                    else:
                        # the chunk's 16 (token, weight) pairs first (16 consecutive slots, 64-byte aligned)
                        tk = cute.make_rmem_tensor((16,), Int32)
                        wk = cute.make_rmem_tensor((16,), Float32)
                        cute.autovec_copy(cute.make_tensor((slot_tok.iterator + sb).align(64),
                                                           cute.make_layout((16,))), tk)
                        cute.autovec_copy(cute.make_tensor((slot_w.iterator + sb).align(64),
                                                           cute.make_layout((16,))), wk)
                        for jj in cutlass.range_constexpr(16):
                            if c * 16 + jj < n:
                                if cutlass.const_expr(G2_NORED):
                                    cute.arch.inline_ptx("st.global.f32 [{$r0}], {$r1};", read_only_args=[
                                        dbase + Int64(tk[jj] * H + tile * 128 + ep_tid) * 4,
                                        wk[jj] * ptx.round_bf16(tR[jj])])
                                else:
                                    ptx.red_add_f32(dbase + Int64(tk[jj] * H + tile * 128 + ep_tid) * 4,
                                                    wk[jj] * ptx.round_bf16(tR[jj]))
                _ipop(self.mode == 2)
                cute.arch.sync_warp()
                if cutlass.const_expr(self.early and self.mode == 1 and EARLY_REL):
                    # this warp's h stores of the item (ordered by the warp barrier) before its +1 on the unit's count
                    if lane == 0:
                        cute.arch.inline_ptx(RED_REL_GPU, read_only_args=[(done1.iterator + i // self.TPE).toint()])
                if lane == 0:
                    cute.arch.mbarrier_arrive(acce + buf)
                j = j + 1

    @cute.jit
    def wpolicy(self, i: Int32, units: cute.Tensor) -> Int64:
        """The L2 policy of item i's weight tiles: evict-normal when another unit of its expert follows (MOE_RR: the
        tiles are re-read from L2), else evict-first."""
        pol = Int64(L2_EVICT_FIRST)
        if cutlass.const_expr(MOE_RR):
            if units[(i // self.TPE) * UW + 3] != Int32(0):
                pol = Int64(L2_EVICT_NORMAL)
        return pol

    @cute.jit
    def decode(self, i: Int32, units: cute.Tensor):
        """(expert, tile within the expert, first slot, token count) of item i."""
        u = i // self.TPE
        tile = i - u * self.TPE
        return units[u * UW], tile, units[u * UW + 1], units[u * UW + 2]

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
               tma_atom_a: cute.CopyAtom, mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor,
               meta: cute.Tensor, units: cute.Tensor, slot_tok: cute.Tensor, slot_w: cute.Tensor, dst: cute.Tensor,
               done1: cute.Tensor):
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
            qfull: cute.struct.MemRange[cutlass.Int64, QD]
            qempty: cute.struct.MemRange[cutlass.Int64, QD]
            qid: cute.struct.Align[cute.struct.MemRange[Int32, QD], 16]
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
        qfull = st.qfull.data_ptr()
        qempty = st.qempty.data_ptr()
        qid = st.qid.data_ptr().toint()
        sA = st.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = st.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sXB = st.xb.get_tensor(cute.make_layout((self.XB,)))
        if tid == 0:
            for s in cutlass.range_constexpr(S):
                cute.arch.mbarrier_init(full + s, 1)
                cute.arch.mbarrier_init(empty + s, 1)
            for b in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(accf + b, 1)
                cute.arch.mbarrier_init(acce + b, self.EW)
            for b in cutlass.range_constexpr(QD):
                cute.arch.mbarrier_init(qfull + b, 1)
                cute.arch.mbarrier_init(qempty + b, self.EW + 1)  # MMA plus every epilogue warp
            cute.arch.mbarrier_init_fence()
        if warp == 0:
            cute.arch.alloc_tmem(Int32(2 * NB), st.tmem_hold)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.barrier()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_hold)
        thr_mma = tiled_mma.get_slice(0)
        acc_layout = thr_mma.make_fragment_C(tiled_mma.partition_shape_C(self.mma_tiler[:2])).layout
        # mode 1: the routing tables and X are the predecessors' outputs. Mode 2: the routing tables are 2 grids back
        # (route -> g1 -> g2: g1 launches its dependents after its own wait), only h is g1's: the TMA warp streams the
        # first item's weight tiles before its PDL wait
        if cutlass.const_expr(self.mode == 1):
            cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        nitems = meta[0] * self.TPE
        # the item sequence of this CTA: item bid first, then items G + q (q from the queue counter, reserved while
        # the current item's last S k-steps are issued: a CTA holds about one pipeline of work ahead), published to
        # the MMA / epilogue warps through the QD-deep item queue; a value >= nitems ends the sequence
        if warp == self.EW + 1:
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
            ctr = meta.iterator + (1 if self.mode == 1 else 2)
            NPRE = 0
            known = Int32(1) if cutlass.const_expr(EARLY_SKIP) else Int32(0)    # (early) G1's grid seen complete
            if cutlass.const_expr(self.mode == 2):
                # item bid's first NPRE k-steps: A before the wait, their B after it
                NPRE = min(S, self.KB)
                if bid < nitems:
                    ep, tp, sp0, np_ = self.decode(bid, units)
                    nchp = (np_ + 15) >> 4
                    polp = self.wpolicy(bid, units)
                    for kk in cutlass.range_constexpr(NPRE):
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(full + kk, self.a_bytes + nchp * self.b_bytes)
                        cute.copy(tma_atom_a, tAgA[None, ep * self.TPE + tp, kk], tAsA[None, kk],
                                  tma_bar_ptr=full + kk, cache_policy=polp)
                if cutlass.const_expr(self.early):
                    if bid < nitems:
                        known = self.wait_unit(done1, bid // self.TPE, lane, known)
                else:
                    cute.arch.griddepcontrol_wait()
                if bid < nitems:
                    ep, tp, sp0, np_ = self.decode(bid, units)
                    nchp = (np_ + 15) >> 4
                    for kk in cutlass.range_constexpr(NPRE):
                        for cp_ in cutlass.range(nchp, unroll=1):
                            cute.copy(tma_atom_b, tBgB[None, (sp0 >> 4) + cp_, kk], tBsB[None, kk * NCH + cp_],
                                      tma_bar_ptr=full + kk)
            pre_at = max(0, self.KB - S)
            it = Int32(0)
            q = Int32(0)
            i = bid
            go = Int32(1)
            while go != 0:
                slot = q % QD
                cute.arch.mbarrier_wait(qempty + slot, ((q // QD) & 1) ^ 1)
                if lane == 0:
                    ptx.sts_b32(qid + slot * 4, i)
                    cute.arch.mbarrier_arrive(qfull + slot)
                q = q + 1
                if i >= nitems:
                    go = Int32(0)
                else:
                    e, tile, s0, n = self.decode(i, units)
                    nch = (n + 15) >> 4
                    gtile = e * self.TPE + tile
                    pol = self.wpolicy(i, units)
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
                    nxt = Int32(0)
                    for kk in cutlass.range(self.KB, unroll=1):
                        if kk == pre_at:
                            if lane == 0:
                                nxt = cute.arch.atomic_add(ctr, Int32(1), sem="relaxed", scope="gpu")
                        if it >= NPRE:
                            s = it % S
                            ph = (it // S) & 1
                            _ipushp("t_empty", self.mode == 2, nch)
                            cute.arch.mbarrier_wait(empty + s, ph ^ 1)
                            _ipop(self.mode == 2)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(full + s, self.a_bytes + nch * self.b_bytes)
                            cute.copy(tma_atom_a, tAgA[None, gtile, kk], tAsA[None, s], tma_bar_ptr=full + s,
                                      cache_policy=pol)
                            if cutlass.const_expr(self.mode == 2):
                                if cutlass.const_expr(self.early):
                                    if kk == 0:
                                        known = self.wait_unit(done1, i // self.TPE, lane, known)
                                for c in cutlass.range(nch, unroll=1):
                                    cute.copy(tma_atom_b, tBgB[None, (s0 >> 4) + c, kk], tBsB[None, s * NCH + c],
                                              tma_bar_ptr=full + s)
                            else:
                                if c_l < nch:
                                    gather4(sB_addr + ((s * NCH + c_l) * self.b_bytes + g_l * (4 * BK * 2)), desc,
                                            kk * BK, r0, r1, r2, r3, (full + s).toint())
                        it = it + 1
                    i = cute.arch.shuffle_sync(nxt, 0) + Int32(self.G)
        elif warp == self.EW:
            # ---------------- MMA issuer
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            a_base = st.sA.data_ptr().toint()
            b_base = st.sB.data_ptr().toint()
            tm0 = tmem_ptr.toint()
            it = Int32(0)
            j = Int32(0)
            q = Int32(0)
            go = Int32(1)
            while go != 0:
                slot = q % QD
                cute.arch.mbarrier_wait(qfull + slot, (q // QD) & 1)
                i = ptx.lds_b32(qid + slot * 4)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(qempty + slot)
                q = q + 1
                if i >= nitems:
                    go = Int32(0)
                else:
                    e, tile, s0, n = self.decode(i, units)
                    nch = (n + 15) >> 4
                    buf = j % 2
                    _ipushp("m_acce", self.mode == 2, nch)
                    cute.arch.mbarrier_wait(acce + buf, ((j // 2) & 1) ^ 1)
                    _ipop(self.mode == 2)
                    if cutlass.const_expr(self.wide):
                        idsc = Int32(W_IDESC0) | ((nch * Int32(2)) << 17)          # N = 16 nch: (N >> 3) << 17
                        for kk in cutlass.range(self.KB, unroll=1):
                            s = it % S
                            ph = (it // S) & 1
                            _ipushp("m_full", self.mode == 2, nch)
                            cute.arch.mbarrier_wait(full + s, ph)
                            _ipop(self.mode == 2)
                            alo = (((a_base + s * Int32(self.a_bytes)) & Int32(0x3FFFF)) >> 4) | Int32(W_LBO)
                            blo = (((b_base + s * Int32(NCH * self.b_bytes)) & Int32(0x3FFFF)) >> 4) | Int32(W_LBO)
                            with cute.arch.elect_one():
                                for k4 in cutlass.range_constexpr(BK // 16):
                                    if cutlass.const_expr(k4 == 0):
                                        w_umma(tm0 + buf * Int32(NB), alo, blo,
                                               Int32(1) if kk > 0 else Int32(0), idsc)
                                    else:
                                        w_umma(tm0 + buf * Int32(NB), alo + Int32(2 * k4), blo + Int32(2 * k4),
                                               Int32(1), idsc)
                                tcgen05.commit(empty + s)
                            it = it + 1
                    else:
                        for kk in cutlass.range(self.KB, unroll=1):
                            s = it % S
                            ph = (it // S) & 1
                            cute.arch.mbarrier_wait(full + s, ph)
                            for c in cutlass.range(nch, unroll=1):
                                acc = cute.make_tensor(tmem_ptr + (buf * NB + c * 16), acc_layout)
                                for k4 in cutlass.range_constexpr(BK // 16):
                                    if cutlass.const_expr(k4 == 0):
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, kk > 0)
                                    else:
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(tiled_mma, acc, tCrA[None, None, k4, s], tCrB[None, None, k4, s * NCH + c],
                                              acc)
                            with cute.arch.elect_one():
                                tcgen05.commit(empty + s)
                            it = it + 1
                    with cute.arch.elect_one():
                        tcgen05.commit(accf + buf)
                    j = j + 1
        elif warp < self.EW:
            self.epilogue(tmem_ptr, acc_layout, accf, acce, qfull, qempty, qid, nitems, units, slot_tok, slot_w,
                          dst, sXB, tid, lane, done1)
        if cutlass.const_expr(self.early and self.mode == 2):
            # (no PDL wait above: the per-unit polls replace it) the grid still completes after its predecessor (G1),
            # so the dependents' waits keep covering every earlier grid of the chain
            cute.arch.griddepcontrol_wait()
        cute.arch.barrier()
        if cutlass.const_expr(self.early and self.mode == 1 and EARLY_REL):
            # every item's h stores of this CTA (ordered by the CTA barrier) before its exit count
            if tid == 0:
                cute.arch.inline_ptx(RED_REL_GPU, read_only_args=[(done1.iterator + G1DONE).toint()])
        if warp == 0:
            cute.arch.dealloc_tmem(tmem_ptr, Int32(2 * NB))


class GroupedR2(Grouped):
    THREADS = 224

    def __init__(self, mode: int, G: int, nch: int = NB // 16, sb: int = 0, wide: bool = False, early: bool = False):
        super().__init__(mode, G, nch, wide, early, epilogue_warps=4)
        assert not (early and mode == 2), "early mode-2 (per-unit h waits): Grouped only"
        bst = nch * self.b_bytes
        self.SB = sb or (3 if nch >= 6 else 4)
        self.SA = min(16, (self.SMEM - 4 * self.XB - self.SB * bst) // self.a_bytes)
        assert self.SA >= 4, self.SA

    @cute.jit
    def __call__(self, W: cute.Tensor, X: cute.Tensor, meta: cute.Tensor, units: cute.Tensor, slot_tok: cute.Tensor,
                 slot_w: cute.Tensor, dst: cute.Tensor, done1: cute.Tensor, R: Int32, stream):
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BFloat16, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K, Float32,
            tcgen05.CtaGroup.ONE, self.mma_tiler[:2])
        sA_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, BFloat16, self.SA)
        sB_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, BFloat16, self.SB * self.NCH)
        mA = cute.make_tensor(W.iterator, cute.make_layout(((128, self.NT), (BK, self.KB)),
                                                           stride=((BK, self.KB * 128 * BK), (1, 128 * BK))))
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            op, mA, cute.select(sA_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        if cutlass.const_expr(self.mode == 1):
            gX = cute.make_tensor(X.iterator, cute.make_layout((H, R), stride=(1, H)))
            lay = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((BK, 1), stride=(1, BK)))
            tma_atom_b, tma_tensor_b = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), gX, lay, (BK, 1))
        else:
            mB = cute.make_tensor(X.iterator, cute.make_layout((SLOTS, INTER), stride=(INTER, 1)))
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                op, mB, cute.select(sB_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        self.kernel(tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b,
                    meta, units, slot_tok, slot_w, dst, done1).launch(
            grid=[self.G, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
               tma_atom_a: cute.CopyAtom, mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor,
               meta: cute.Tensor, units: cute.Tensor, slot_tok: cute.Tensor, slot_w: cute.Tensor, dst: cute.Tensor,
               done1: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        SA = self.SA
        SB = self.SB
        NCH = self.NCH

        @cute.struct
        class SharedStorage:
            fullA: cute.struct.MemRange[cutlass.Int64, SA]
            emptyA: cute.struct.MemRange[cutlass.Int64, SA]
            fullB: cute.struct.MemRange[cutlass.Int64, SB]
            emptyB: cute.struct.MemRange[cutlass.Int64, SB]
            accf: cute.struct.MemRange[cutlass.Int64, 2]
            acce: cute.struct.MemRange[cutlass.Int64, 2]
            qfull: cute.struct.MemRange[cutlass.Int64, QD]
            qempty: cute.struct.MemRange[cutlass.Int64, QD]
            qid: cute.struct.Align[cute.struct.MemRange[Int32, QD], 16]
            tmem_hold: Int32
            xb: cute.struct.Align[cute.struct.MemRange[Float32, self.XB], 16]
            sA: cute.struct.Align[cute.struct.MemRange[BFloat16, SA * 128 * BK], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[BFloat16, SB * NCH * 16 * BK], 1024]

        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        fullA = st.fullA.data_ptr()
        emptyA = st.emptyA.data_ptr()
        fullB = st.fullB.data_ptr()
        emptyB = st.emptyB.data_ptr()
        accf = st.accf.data_ptr()
        acce = st.acce.data_ptr()
        qfull = st.qfull.data_ptr()
        qempty = st.qempty.data_ptr()
        qid = st.qid.data_ptr().toint()
        sA = st.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = st.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sXB = st.xb.get_tensor(cute.make_layout((self.XB,)))
        if tid == 0:
            for s in cutlass.range_constexpr(SA):
                cute.arch.mbarrier_init(fullA + s, 1)
                cute.arch.mbarrier_init(emptyA + s, 1)
            for s in cutlass.range_constexpr(SB):
                cute.arch.mbarrier_init(fullB + s, 1)
                cute.arch.mbarrier_init(emptyB + s, 1)
            for b in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(accf + b, 1)
                cute.arch.mbarrier_init(acce + b, 4)
            for b in cutlass.range_constexpr(QD):
                cute.arch.mbarrier_init(qfull + b, 1)
                cute.arch.mbarrier_init(qempty + b, 6)        # the MMA warp, the 4 epilogue warps, the token producer
            cute.arch.mbarrier_init_fence()
        if warp == 0:
            cute.arch.alloc_tmem(Int32(2 * NB), st.tmem_hold)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.barrier()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_hold)
        thr_mma = tiled_mma.get_slice(0)
        acc_layout = thr_mma.make_fragment_C(tiled_mma.partition_shape_C(self.mma_tiler[:2])).layout
        # mode 1: the routing tables and X are the predecessors' outputs; mode 2: only h is (the weight producer
        # streams the first item's weight tiles before its PDL wait, the token producer waits first)
        if cutlass.const_expr(self.mode == 1):
            cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        nitems = meta[0] * self.TPE
        if warp == 5:
            # ---------------- the weight producer + the item queue
            gA = cute.local_tile(mA_tma, cute.select(self.mma_tiler, mode=[0, 2]), (None, None))
            tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                                               cute.group_modes(thr_mma.partition_A(gA), 0, 3))
            ctr = meta.iterator + (1 if self.mode == 1 else 2)
            pre_at = max(0, self.KB - SA)
            it = Int32(0)
            q = Int32(0)
            i = bid
            go = Int32(1)
            while go != 0:
                slot = q % QD
                cute.arch.mbarrier_wait(qempty + slot, ((q // QD) & 1) ^ 1)
                if lane == 0:
                    ptx.sts_b32(qid + slot * 4, i)
                    cute.arch.mbarrier_arrive(qfull + slot)
                q = q + 1
                if i >= nitems:
                    go = Int32(0)
                else:
                    e, tile, s0, n = self.decode(i, units)
                    gtile = e * self.TPE + tile
                    pol = self.wpolicy(i, units)
                    nxt = Int32(0)
                    for kk in cutlass.range(self.KB, unroll=1):
                        if kk == pre_at:
                            if lane == 0:
                                nxt = cute.arch.atomic_add(ctr, Int32(1), sem="relaxed", scope="gpu")
                        s = it % SA
                        ph = (it // SA) & 1
                        cute.arch.mbarrier_wait(emptyA + s, ph ^ 1)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(fullA + s, self.a_bytes)
                        cute.copy(tma_atom_a, tAgA[None, gtile, kk], tAsA[None, s], tma_bar_ptr=fullA + s,
                                  cache_policy=pol)
                        it = it + 1
                    i = cute.arch.shuffle_sync(nxt, 0) + Int32(self.G)
        elif warp == 6:
            # ---------------- the token producer
            if cutlass.const_expr(self.mode == 2):
                cute.arch.griddepcontrol_wait()
                gB = cute.local_tile(mB_tma, cute.select(self.mma_tiler, mode=[1, 2]), (None, None))
                tBsB, tBgB = cpasync.tma_partition(tma_atom_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3),
                                                   cute.group_modes(thr_mma.partition_B(gB), 0, 3))
            desc = Int64(0)
            if cutlass.const_expr(self.mode == 1):
                desc = tma_desc_addr(tma_atom_b)
            sB_addr = st.sB.data_ptr().toint()
            it = Int32(0)
            q = Int32(0)
            go = Int32(1)
            while go != 0:
                slot = q % QD
                cute.arch.mbarrier_wait(qfull + slot, (q // QD) & 1)
                i = ptx.lds_b32(qid + slot * 4)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(qempty + slot)
                q = q + 1
                if i >= nitems:
                    go = Int32(0)
                else:
                    e, tile, s0, n = self.decode(i, units)
                    nch = (n + 15) >> 4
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
                    for kk in cutlass.range(self.KB, unroll=1):
                        s = it % SB
                        ph = (it // SB) & 1
                        cute.arch.mbarrier_wait(emptyB + s, ph ^ 1)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(fullB + s, nch * self.b_bytes)
                        if cutlass.const_expr(self.mode == 2):
                            for c in cutlass.range(nch, unroll=1):
                                cute.copy(tma_atom_b, tBgB[None, (s0 >> 4) + c, kk], tBsB[None, s * NCH + c],
                                          tma_bar_ptr=fullB + s)
                        else:
                            if c_l < nch:
                                gather4(sB_addr + ((s * NCH + c_l) * self.b_bytes + g_l * (4 * BK * 2)), desc,
                                        kk * BK, r0, r1, r2, r3, (fullB + s).toint())
                        it = it + 1
        elif warp == 4:
            # ---------------- MMA issuer
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            it = Int32(0)
            j = Int32(0)
            q = Int32(0)
            go = Int32(1)
            while go != 0:
                slot = q % QD
                cute.arch.mbarrier_wait(qfull + slot, (q // QD) & 1)
                i = ptx.lds_b32(qid + slot * 4)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(qempty + slot)
                q = q + 1
                if i >= nitems:
                    go = Int32(0)
                else:
                    e, tile, s0, n = self.decode(i, units)
                    nch = (n + 15) >> 4
                    buf = j % 2
                    cute.arch.mbarrier_wait(acce + buf, ((j // 2) & 1) ^ 1)
                    for kk in cutlass.range(self.KB, unroll=1):
                        sa_ = it % SA
                        sb_ = it % SB
                        cute.arch.mbarrier_wait(fullA + sa_, (it // SA) & 1)
                        cute.arch.mbarrier_wait(fullB + sb_, (it // SB) & 1)
                        for c in cutlass.range(nch, unroll=1):
                            acc = cute.make_tensor(tmem_ptr + (buf * NB + c * 16), acc_layout)
                            for k4 in cutlass.range_constexpr(BK // 16):
                                if cutlass.const_expr(k4 == 0):
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, kk > 0)
                                else:
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma, acc, tCrA[None, None, k4, sa_],
                                          tCrB[None, None, k4, sb_ * NCH + c], acc)
                        with cute.arch.elect_one():
                            tcgen05.commit(emptyA + sa_)
                            tcgen05.commit(emptyB + sb_)
                        it = it + 1
                    with cute.arch.elect_one():
                        tcgen05.commit(accf + buf)
                    j = j + 1
        elif warp < 4:
            self.epilogue(tmem_ptr, acc_layout, accf, acce, qfull, qempty, qid, nitems, units, slot_tok, slot_w,
                          dst, sXB, tid, lane, done1)
        cute.arch.barrier()
        if cutlass.const_expr(self.early and self.mode == 1 and EARLY_REL):
            # every item's h stores of this CTA (ordered by the CTA barrier) before its exit count
            if tid == 0:
                cute.arch.inline_ptx(RED_REL_GPU, read_only_args=[(done1.iterator + G1DONE).toint()])
        if warp == 0:
            cute.arch.dealloc_tmem(tmem_ptr, Int32(2 * NB))


CP_ASYNC16 = "cp.async.cg.shared.global [{$r0}], [{$r1}], 16;"
CP_ASYNC_ARRIVE = "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [{$r0}];"


class GroupedR3(GroupedR2):
    THREADS = 320
    NPB = 4                                          # the cp.async producer warps (mode 1)

    @cute.jit
    def __call__(self, W: cute.Tensor, X: cute.Tensor, meta: cute.Tensor, units: cute.Tensor, slot_tok: cute.Tensor,
                 slot_w: cute.Tensor, dst: cute.Tensor, done1: cute.Tensor, R: Int32, stream):
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BFloat16, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K, Float32,
            tcgen05.CtaGroup.ONE, self.mma_tiler[:2])
        sA_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, BFloat16, self.SA)
        sB_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, BFloat16, self.SB * self.NCH)
        mA = cute.make_tensor(W.iterator, cute.make_layout(((128, self.NT), (BK, self.KB)),
                                                           stride=((BK, self.KB * 128 * BK), (1, 128 * BK))))
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            op, mA, cute.select(sA_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        if cutlass.const_expr(self.mode == 1):
            # (no B atom: the cp.async producers read X directly; the A atom stands in)
            tma_atom_b, tma_tensor_b = tma_atom_a, tma_tensor_a
        else:
            mB = cute.make_tensor(X.iterator, cute.make_layout((SLOTS, INTER), stride=(INTER, 1)))
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                op, mB, cute.select(sB_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        self.kernel(tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b,
                    meta, units, slot_tok, slot_w, dst, done1, X).launch(
            grid=[self.G, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
               tma_atom_a: cute.CopyAtom, mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor,
               meta: cute.Tensor, units: cute.Tensor, slot_tok: cute.Tensor, slot_w: cute.Tensor, dst: cute.Tensor,
               done1: cute.Tensor, X: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        SA = self.SA
        SB = self.SB
        NCH = self.NCH
        NBP = self.NPB if self.mode == 1 else 1          # token-producer warps

        @cute.struct
        class SharedStorage:
            fullA: cute.struct.MemRange[cutlass.Int64, SA]
            emptyA: cute.struct.MemRange[cutlass.Int64, SA]
            fullB: cute.struct.MemRange[cutlass.Int64, SB]
            emptyB: cute.struct.MemRange[cutlass.Int64, SB]
            accf: cute.struct.MemRange[cutlass.Int64, 2]
            acce: cute.struct.MemRange[cutlass.Int64, 2]
            qfull: cute.struct.MemRange[cutlass.Int64, QD]
            qempty: cute.struct.MemRange[cutlass.Int64, QD]
            qid: cute.struct.Align[cute.struct.MemRange[Int32, QD], 16]
            tmem_hold: Int32
            xb: cute.struct.Align[cute.struct.MemRange[Float32, self.XB], 16]
            sA: cute.struct.Align[cute.struct.MemRange[BFloat16, SA * 128 * BK], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[BFloat16, SB * NCH * 16 * BK], 1024]

        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        fullA = st.fullA.data_ptr()
        emptyA = st.emptyA.data_ptr()
        fullB = st.fullB.data_ptr()
        emptyB = st.emptyB.data_ptr()
        accf = st.accf.data_ptr()
        acce = st.acce.data_ptr()
        qfull = st.qfull.data_ptr()
        qempty = st.qempty.data_ptr()
        qid = st.qid.data_ptr().toint()
        sA = st.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = st.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sXB = st.xb.get_tensor(cute.make_layout((self.XB,)))
        if tid == 0:
            for s in cutlass.range_constexpr(SA):
                cute.arch.mbarrier_init(fullA + s, 1)
                cute.arch.mbarrier_init(emptyA + s, 1)
            for s in cutlass.range_constexpr(SB):
                cute.arch.mbarrier_init(fullB + s, 128 if self.mode == 1 else 1)
                cute.arch.mbarrier_init(emptyB + s, 1)
            for b in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(accf + b, 1)
                cute.arch.mbarrier_init(acce + b, 4)
            for b in cutlass.range_constexpr(QD):
                cute.arch.mbarrier_init(qfull + b, 1)
                cute.arch.mbarrier_init(qempty + b, 5 + NBP)  # the MMA warp, the 4 epilogue warps, the token producers
            cute.arch.mbarrier_init_fence()
        if warp == 0:
            cute.arch.alloc_tmem(Int32(2 * NB), st.tmem_hold)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.barrier()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_hold)
        thr_mma = tiled_mma.get_slice(0)
        acc_layout = thr_mma.make_fragment_C(tiled_mma.partition_shape_C(self.mma_tiler[:2])).layout
        if cutlass.const_expr(self.mode == 1):
            cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        nitems = meta[0] * self.TPE
        if warp == 5:
            # ---------------- the weight producer + the item queue
            gA = cute.local_tile(mA_tma, cute.select(self.mma_tiler, mode=[0, 2]), (None, None))
            tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                                               cute.group_modes(thr_mma.partition_A(gA), 0, 3))
            ctr = meta.iterator + (1 if self.mode == 1 else 2)
            pre_at = max(0, self.KB - SA)
            it = Int32(0)
            q = Int32(0)
            i = bid
            go = Int32(1)
            while go != 0:
                slot = q % QD
                cute.arch.mbarrier_wait(qempty + slot, ((q // QD) & 1) ^ 1)
                if lane == 0:
                    ptx.sts_b32(qid + slot * 4, i)
                    cute.arch.mbarrier_arrive(qfull + slot)
                q = q + 1
                if i >= nitems:
                    go = Int32(0)
                else:
                    e, tile, s0, n = self.decode(i, units)
                    gtile = e * self.TPE + tile
                    pol = self.wpolicy(i, units)
                    nxt = Int32(0)
                    for kk in cutlass.range(self.KB, unroll=1):
                        if kk == pre_at:
                            if lane == 0:
                                nxt = cute.arch.atomic_add(ctr, Int32(1), sem="relaxed", scope="gpu")
                        s = it % SA
                        ph = (it // SA) & 1
                        cute.arch.mbarrier_wait(emptyA + s, ph ^ 1)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(fullA + s, self.a_bytes)
                        cute.copy(tma_atom_a, tAgA[None, gtile, kk], tAsA[None, s], tma_bar_ptr=fullA + s,
                                  cache_policy=pol)
                        it = it + 1
                    i = cute.arch.shuffle_sync(nxt, 0) + Int32(self.G)
        elif (warp >= 6) & (warp < 6 + NBP):
            # ---------------- the token producers
            if cutlass.const_expr(self.mode == 2):
                cute.arch.griddepcontrol_wait()
                gB = cute.local_tile(mB_tma, cute.select(self.mma_tiler, mode=[1, 2]), (None, None))
                tBsB, tBgB = cpasync.tma_partition(tma_atom_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3),
                                                   cute.group_modes(thr_mma.partition_B(gB), 0, 3))
            sB_addr = st.sB.data_ptr().toint()
            xbase = X.iterator.toint()
            pt = tid - Int32(6 * 32)                                 # 0 .. 127 (mode 1)
            pc = pt % Int32(8)                                       # the 16-byte piece of the row
            pr = pt // Int32(8)                                      # the row within a 16-row chunk
            it = Int32(0)
            q = Int32(0)
            go = Int32(1)
            while go != 0:
                slot = q % QD
                cute.arch.mbarrier_wait(qfull + slot, (q // QD) & 1)
                i = ptx.lds_b32(qid + slot * 4)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(qempty + slot)
                q = q + 1
                if i >= nitems:
                    go = Int32(0)
                else:
                    e, tile, s0, n = self.decode(i, units)
                    nch = (n + 15) >> 4
                    if cutlass.const_expr(self.mode == 1):
                        # this thread's rows' source addresses (token rows of X, the 16-byte piece pc)
                        srcs = []
                        for c in cutlass.range_constexpr(NCH):
                            tk = Int32(0)
                            if c < nch:
                                tk = slot_tok[s0 + c * 16 + pr]
                            srcs.append(xbase + (tk * Int32(H) + pc * Int32(8)).to(Int64) * Int64(2))
                        dsw = (pr * Int32(128) + ((pc ^ (pr & Int32(7))) << 4))
                        for kk in cutlass.range(self.KB, unroll=1):
                            s = it % SB
                            ph = (it // SB) & 1
                            cute.arch.mbarrier_wait(emptyB + s, ph ^ 1)
                            dst0 = sB_addr + s * (NCH * self.b_bytes) + dsw
                            for c in cutlass.range_constexpr(NCH):
                                if c < nch:
                                    cute.arch.inline_ptx(CP_ASYNC16, read_only_args=[
                                        dst0 + Int32(c * self.b_bytes), srcs[c] + (kk * Int32(BK * 2)).to(Int64)])
                            cute.arch.inline_ptx(CP_ASYNC_ARRIVE, read_only_args=[(fullB + s).toint()])
                            it = it + 1
                    else:
                        for kk in cutlass.range(self.KB, unroll=1):
                            s = it % SB
                            ph = (it // SB) & 1
                            cute.arch.mbarrier_wait(emptyB + s, ph ^ 1)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(fullB + s, nch * self.b_bytes)
                            for c in cutlass.range(nch, unroll=1):
                                cute.copy(tma_atom_b, tBgB[None, (s0 >> 4) + c, kk], tBsB[None, s * NCH + c],
                                          tma_bar_ptr=fullB + s)
                            it = it + 1
        elif warp == 4:
            # ---------------- MMA issuer (mode 1: the cp.async'ed B stages are generic-proxy writes: proxy fence)
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            a_base = st.sA.data_ptr().toint()
            b_base = st.sB.data_ptr().toint()
            tm0 = tmem_ptr.toint()
            it = Int32(0)
            j = Int32(0)
            q = Int32(0)
            go = Int32(1)
            while go != 0:
                slot = q % QD
                cute.arch.mbarrier_wait(qfull + slot, (q // QD) & 1)
                i = ptx.lds_b32(qid + slot * 4)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(qempty + slot)
                q = q + 1
                if i >= nitems:
                    go = Int32(0)
                else:
                    e, tile, s0, n = self.decode(i, units)
                    nch = (n + 15) >> 4
                    buf = j % 2
                    cute.arch.mbarrier_wait(acce + buf, ((j // 2) & 1) ^ 1)
                    if cutlass.const_expr(self.wide):
                        idsc = Int32(W_IDESC0) | ((nch * Int32(2)) << 17)
                        for kk in cutlass.range(self.KB, unroll=1):
                            sa_ = it % SA
                            sb_ = it % SB
                            cute.arch.mbarrier_wait(fullA + sa_, (it // SA) & 1)
                            cute.arch.mbarrier_wait(fullB + sb_, (it // SB) & 1)
                            if cutlass.const_expr(self.mode == 1):
                                cute.arch.fence_proxy("async.shared", space="cta")
                            alo = (((a_base + sa_ * Int32(self.a_bytes)) & Int32(0x3FFFF)) >> 4) | Int32(W_LBO)
                            blo = (((b_base + sb_ * Int32(NCH * self.b_bytes)) & Int32(0x3FFFF)) >> 4) | Int32(W_LBO)
                            with cute.arch.elect_one():
                                for k4 in cutlass.range_constexpr(BK // 16):
                                    if cutlass.const_expr(k4 == 0):
                                        w_umma(tm0 + buf * Int32(NB), alo, blo, Int32(1) if kk > 0 else Int32(0), idsc)
                                    else:
                                        w_umma(tm0 + buf * Int32(NB), alo + Int32(2 * k4), blo + Int32(2 * k4),
                                               Int32(1), idsc)
                                tcgen05.commit(emptyA + sa_)
                                tcgen05.commit(emptyB + sb_)
                            it = it + 1
                    for kk in cutlass.range(0 if self.wide else self.KB, unroll=1):
                        sa_ = it % SA
                        sb_ = it % SB
                        cute.arch.mbarrier_wait(fullA + sa_, (it // SA) & 1)
                        cute.arch.mbarrier_wait(fullB + sb_, (it // SB) & 1)
                        if cutlass.const_expr(self.mode == 1):
                            cute.arch.fence_proxy("async.shared", space="cta")
                        for c in cutlass.range(nch, unroll=1):
                            acc = cute.make_tensor(tmem_ptr + (buf * NB + c * 16), acc_layout)
                            for k4 in cutlass.range_constexpr(BK // 16):
                                if cutlass.const_expr(k4 == 0):
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, kk > 0)
                                else:
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma, acc, tCrA[None, None, k4, sa_],
                                          tCrB[None, None, k4, sb_ * NCH + c], acc)
                        with cute.arch.elect_one():
                            tcgen05.commit(emptyA + sa_)
                            tcgen05.commit(emptyB + sb_)
                        it = it + 1
                    with cute.arch.elect_one():
                        tcgen05.commit(accf + buf)
                    j = j + 1
        elif warp < 4:
            self.epilogue(tmem_ptr, acc_layout, accf, acce, qfull, qempty, qid, nitems, units, slot_tok, slot_w,
                          dst, sXB, tid, lane, done1)
        cute.arch.barrier()
        if cutlass.const_expr(self.early and self.mode == 1 and EARLY_REL):
            # every item's h stores of this CTA (ordered by the CTA barrier) before its exit count
            if tid == 0:
                cute.arch.inline_ptx(RED_REL_GPU, read_only_args=[(done1.iterator + G1DONE).toint()])
        if warp == 0:
            cute.arch.dealloc_tmem(tmem_ptr, Int32(2 * NB))


class GroupedFused(Grouped):

    def __init__(self, G: int, nch: int = NB // 16, wide: bool = False):
        super().__init__(1, G, nch, wide)              # mode 1's exchange buffer / stage budget
        self.KB1 = H // BK
        self.KB2 = INTER // BK
        self.NT1 = NEX * G1_TILES
        self.NT2 = NEX * G2_TILES

    @cute.jit
    def __call__(self, W1: cute.Tensor, W2: cute.Tensor, X: cute.Tensor, hbuf: cute.Tensor, meta: cute.Tensor,
                 units: cute.Tensor, slot_tok: cute.Tensor, slot_w: cute.Tensor, acc: cute.Tensor,
                 done1: cute.Tensor, R: Int32, stream):
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BFloat16, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K, Float32,
            tcgen05.CtaGroup.ONE, self.mma_tiler[:2])
        sA_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, BFloat16, self.STG)
        sB_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, BFloat16, self.STG * self.NCH)
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        mA1 = cute.make_tensor(W1.iterator, cute.make_layout(((128, self.NT1), (BK, self.KB1)),
                                                             stride=((BK, self.KB1 * 128 * BK), (1, 128 * BK))))
        tma_atom_a1, tma_tensor_a1 = cute.nvgpu.make_tiled_tma_atom_A(
            op, mA1, cute.select(sA_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        mA2 = cute.make_tensor(W2.iterator, cute.make_layout(((128, self.NT2), (BK, self.KB2)),
                                                             stride=((BK, self.KB2 * 128 * BK), (1, 128 * BK))))
        tma_atom_a2, tma_tensor_a2 = cute.nvgpu.make_tiled_tma_atom_A(
            op, mA2, cute.select(sA_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        gX = cute.make_tensor(X.iterator, cute.make_layout((H, R), stride=(1, H)))
        lay = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((BK, 1), stride=(1, BK)))
        tma_atom_b1, tma_tensor_b1 = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), gX, lay, (BK, 1))
        mB2 = cute.make_tensor(hbuf.iterator, cute.make_layout((SLOTS, INTER), stride=(INTER, 1)))
        tma_atom_b2, tma_tensor_b2 = cute.nvgpu.make_tiled_tma_atom_B(
            op, mB2, cute.select(sB_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        self.fkernel(tiled_mma, sA_layout, sB_layout, tma_atom_a1, tma_tensor_a1, tma_atom_a2, tma_tensor_a2,
                     tma_atom_b1, tma_atom_b2, tma_tensor_b2, meta, units, slot_tok, slot_w, hbuf, acc, done1).launch(
            grid=[self.G, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.jit
    def fdecode(self, i: Int32, n1: Int32, units: cute.Tensor):
        """(kind 1 | 2, unit, expert, tile within the expert, first slot, token count) of item i."""
        kind = Int32(1)
        u = i // G1_TILES
        tile = i - u * G1_TILES
        if i >= n1:
            kind = Int32(2)
            jj = i - n1
            u = jj // G2_TILES
            tile = jj - u * G2_TILES
        return kind, u, units[u * UW], tile, units[u * UW + 1], units[u * UW + 2]

    @cute.kernel
    def fkernel(self, tiled_mma: cute.TiledMma, sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
                tma_atom_a1: cute.CopyAtom, mA1_tma: cute.Tensor, tma_atom_a2: cute.CopyAtom, mA2_tma: cute.Tensor,
                tma_atom_b1: cute.CopyAtom, tma_atom_b2: cute.CopyAtom, mB2_tma: cute.Tensor, meta: cute.Tensor,
                units: cute.Tensor, slot_tok: cute.Tensor, slot_w: cute.Tensor, hbuf: cute.Tensor, acc: cute.Tensor,
                done1: cute.Tensor):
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
            qfull: cute.struct.MemRange[cutlass.Int64, QD]
            qempty: cute.struct.MemRange[cutlass.Int64, QD]
            qid: cute.struct.Align[cute.struct.MemRange[Int32, QD], 16]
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
        qfull = st.qfull.data_ptr()
        qempty = st.qempty.data_ptr()
        qid = st.qid.data_ptr().toint()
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
            for b in cutlass.range_constexpr(QD):
                cute.arch.mbarrier_init(qfull + b, 1)
                cute.arch.mbarrier_init(qempty + b, 5)
            cute.arch.mbarrier_init_fence()
        if warp == 0:
            cute.arch.alloc_tmem(Int32(2 * NB), st.tmem_hold)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.barrier()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_hold)
        thr_mma = tiled_mma.get_slice(0)
        acc_layout = thr_mma.make_fragment_C(tiled_mma.partition_shape_C(self.mma_tiler[:2])).layout
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        nu = meta[0]
        n1 = nu * G1_TILES
        nitems = n1 + nu * G2_TILES
        if warp == 5:
            # ---------------- TMA producer + the item queue
            gA1 = cute.local_tile(mA1_tma, cute.select(self.mma_tiler, mode=[0, 2]), (None, None))
            tAsA1, tAgA1 = cpasync.tma_partition(tma_atom_a1, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                                                 cute.group_modes(thr_mma.partition_A(gA1), 0, 3))
            gA2 = cute.local_tile(mA2_tma, cute.select(self.mma_tiler, mode=[0, 2]), (None, None))
            tAsA2, tAgA2 = cpasync.tma_partition(tma_atom_a2, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                                                 cute.group_modes(thr_mma.partition_A(gA2), 0, 3))
            gB2 = cute.local_tile(mB2_tma, cute.select(self.mma_tiler, mode=[1, 2]), (None, None))
            tBsB2, tBgB2 = cpasync.tma_partition(tma_atom_b2, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3),
                                                 cute.group_modes(thr_mma.partition_B(gB2), 0, 3))
            desc = tma_desc_addr(tma_atom_b1)
            sB_addr = st.sB.data_ptr().toint()
            ctr = meta.iterator + 1
            it = Int32(0)
            q = Int32(0)
            i = bid
            go = Int32(1)
            while go != 0:
                slot = q % QD
                cute.arch.mbarrier_wait(qempty + slot, ((q // QD) & 1) ^ 1)
                if lane == 0:
                    ptx.sts_b32(qid + slot * 4, i)
                    cute.arch.mbarrier_arrive(qfull + slot)
                q = q + 1
                if i >= nitems:
                    go = Int32(0)
                else:
                    kind, u, e, tile, s0, n = self.fdecode(i, n1, units)
                    nch = (n + 15) >> 4
                    nxt = Int32(0)
                    if kind == 1:
                        gtile = e * G1_TILES + tile
                        c_l = lane >> 2
                        g_l = lane & 3
                        r0 = Int32(0)
                        r1 = Int32(0)
                        r2 = Int32(0)
                        r3 = Int32(0)
                        if c_l < nch:
                            base = s0 + c_l * 16 + g_l * 4
                            r0 = slot_tok[base]
                            r1 = slot_tok[base + 1]
                            r2 = slot_tok[base + 2]
                            r3 = slot_tok[base + 3]
                        for kk in cutlass.range(self.KB1, unroll=1):
                            if kk == self.KB1 - S:
                                if lane == 0:
                                    nxt = cute.arch.atomic_add(ctr, Int32(1), sem="relaxed", scope="gpu")
                            s = it % S
                            ph = (it // S) & 1
                            cute.arch.mbarrier_wait(empty + s, ph ^ 1)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(full + s, self.a_bytes + nch * self.b_bytes)
                            cute.copy(tma_atom_a1, tAgA1[None, gtile, kk], tAsA1[None, s], tma_bar_ptr=full + s,
                                      cache_policy=Int64(L2_EVICT_FIRST))
                            if c_l < nch:
                                gather4(sB_addr + ((s * NCH + c_l) * self.b_bytes + g_l * (4 * BK * 2)), desc,
                                        kk * BK, r0, r1, r2, r3, (full + s).toint())
                            it = it + 1
                    else:
                        gtile = e * G2_TILES + tile
                        if lane == 0:
                            nxt = cute.arch.atomic_add(ctr, Int32(1), sem="relaxed", scope="gpu")
                        for kk in cutlass.range(self.KB2, unroll=1):
                            s = it % S
                            ph = (it // S) & 1
                            cute.arch.mbarrier_wait(empty + s, ph ^ 1)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(full + s, self.a_bytes + nch * self.b_bytes)
                            cute.copy(tma_atom_a2, tAgA2[None, gtile, kk], tAsA2[None, s], tma_bar_ptr=full + s,
                                      cache_policy=Int64(L2_EVICT_FIRST))
                            if kk == 0:
                                # the unit's h rows: every one of its 8 G1 tiles stored them (acquire), then visible
                                # to the async proxy
                                if lane == 0:
                                    d1 = cute.arch.inline_ptx("ld.relaxed.gpu.global.b32 {$w0}, [{$r0}];",
                                                              write_only_types=[Int32],
                                                              read_only_args=[(done1.iterator + u).toint()])
                                    while d1 < Int32(G1_TILES):
                                        d1 = cute.arch.inline_ptx("ld.relaxed.gpu.global.b32 {$w0}, [{$r0}];",
                                                                  write_only_types=[Int32],
                                                                  read_only_args=[(done1.iterator + u).toint()])
                                    cute.arch.inline_ptx("fence.acq_rel.gpu;")
                                cute.arch.sync_warp()
                                cute.arch.fence_proxy("async.global")
                            for c in cutlass.range(nch, unroll=1):
                                cute.copy(tma_atom_b2, tBgB2[None, (s0 >> 4) + c, kk], tBsB2[None, s * NCH + c],
                                          tma_bar_ptr=full + s)
                            it = it + 1
                    i = cute.arch.shuffle_sync(nxt, 0) + Int32(self.G)
        elif warp == 4:
            # ---------------- MMA issuer
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            a_base = st.sA.data_ptr().toint()
            b_base = st.sB.data_ptr().toint()
            tm0 = tmem_ptr.toint()
            it = Int32(0)
            j = Int32(0)
            q = Int32(0)
            go = Int32(1)
            while go != 0:
                slot = q % QD
                cute.arch.mbarrier_wait(qfull + slot, (q // QD) & 1)
                i = ptx.lds_b32(qid + slot * 4)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(qempty + slot)
                q = q + 1
                if i >= nitems:
                    go = Int32(0)
                else:
                    kind, u, e, tile, s0, n = self.fdecode(i, n1, units)
                    nch = (n + 15) >> 4
                    kb = Int32(self.KB1) if kind == 1 else Int32(self.KB2)
                    buf = j % 2
                    cute.arch.mbarrier_wait(acce + buf, ((j // 2) & 1) ^ 1)
                    if cutlass.const_expr(self.wide):
                        idsc = Int32(W_IDESC0) | ((nch * Int32(2)) << 17)
                        for kk in cutlass.range(kb, unroll=1):
                            s = it % S
                            ph = (it // S) & 1
                            cute.arch.mbarrier_wait(full + s, ph)
                            alo = (((a_base + s * Int32(self.a_bytes)) & Int32(0x3FFFF)) >> 4) | Int32(W_LBO)
                            blo = (((b_base + s * Int32(NCH * self.b_bytes)) & Int32(0x3FFFF)) >> 4) | Int32(W_LBO)
                            with cute.arch.elect_one():
                                for k4 in cutlass.range_constexpr(BK // 16):
                                    if cutlass.const_expr(k4 == 0):
                                        w_umma(tm0 + buf * Int32(NB), alo, blo, Int32(1) if kk > 0 else Int32(0),
                                               idsc)
                                    else:
                                        w_umma(tm0 + buf * Int32(NB), alo + Int32(2 * k4), blo + Int32(2 * k4),
                                               Int32(1), idsc)
                                tcgen05.commit(empty + s)
                            it = it + 1
                    else:
                        for kk in cutlass.range(kb, unroll=1):
                            s = it % S
                            ph = (it // S) & 1
                            cute.arch.mbarrier_wait(full + s, ph)
                            for c in cutlass.range(nch, unroll=1):
                                acct = cute.make_tensor(tmem_ptr + (buf * NB + c * 16), acc_layout)
                                for k4 in cutlass.range_constexpr(BK // 16):
                                    if cutlass.const_expr(k4 == 0):
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, kk > 0)
                                    else:
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(tiled_mma, acct, tCrA[None, None, k4, s],
                                              tCrB[None, None, k4, s * NCH + c], acct)
                            with cute.arch.elect_one():
                                tcgen05.commit(empty + s)
                            it = it + 1
                    with cute.arch.elect_one():
                        tcgen05.commit(accf + buf)
                    j = j + 1
        elif warp < 4:
            # ---------------- epilogue: G1 items -> h (+ the unit's done1 release), G2 items -> acc
            atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)), Float32)
            hb = hbuf.iterator.toint()
            ab = acc.iterator.toint()
            j = Int32(0)
            q = Int32(0)
            go = Int32(1)
            while go != 0:
                slot = q % QD
                cute.arch.mbarrier_wait(qfull + slot, (q // QD) & 1)
                i = ptx.lds_b32(qid + slot * 4)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(qempty + slot)
                q = q + 1
                if i >= nitems:
                    go = Int32(0)
                else:
                    kind, u, e, tile, s0, n = self.fdecode(i, n1, units)
                    nch = (n + 15) >> 4
                    buf = j % 2
                    cute.arch.mbarrier_wait(accf + buf, (j // 2) & 1)
                    for c in cutlass.range(nch, unroll=1):
                        acct = cute.make_tensor(tmem_ptr + (buf * NB + c * 16), acc_layout)
                        thr = tcgen05.make_tmem_copy(atom, acct).get_slice(tid)
                        tR = cute.make_rmem_tensor(thr.partition_D(cute.make_identity_tensor(acct.shape)).shape, Float32)
                        cute.copy(thr, thr.partition_S(acct), tR)
                        cute.arch.fence_view_async_tmem_load()
                        sb = s0 + c * 16
                        if kind == 1:
                            ii = tid & 63
                            up_half = tid >= 64
                            off8 = Int32(8) if up_half else Int32(0)
                            for qq in cutlass.range_constexpr(8):
                                if up_half:
                                    sXB[ii * 8 + qq] = tR[qq]
                                else:
                                    sXB[512 + ii * 8 + qq] = tR[8 + qq]
                            cute.arch.barrier(barrier_id=1, number_of_threads=128)
                            for qq in cutlass.range_constexpr(8):
                                tok = off8 + qq
                                gv = tR[qq]
                                uv = sXB[ii * 8 + qq]
                                if up_half:
                                    gv = sXB[512 + ii * 8 + qq]
                                    uv = tR[8 + qq]
                                hv = Float32(0.0)
                                if e == SH:
                                    hv = fp.mul(ptx.round_bf16(uv), silu_sgl(ptx.round_bf16(gv)))
                                else:
                                    hv = silu_mul_trt(gv, uv)
                                if c * 16 + tok < n:
                                    ptx.st_b16(hb + Int64((sb + tok) * INTER + tile * 64 + ii) * 2,
                                               ptx.bf16_bits_sat(hv))
                            cute.arch.barrier(barrier_id=1, number_of_threads=128)
                        else:
                            tk = cute.make_rmem_tensor((16,), Int32)
                            wk = cute.make_rmem_tensor((16,), Float32)
                            cute.autovec_copy(cute.make_tensor((slot_tok.iterator + sb).align(64),
                                                               cute.make_layout((16,))), tk)
                            cute.autovec_copy(cute.make_tensor((slot_w.iterator + sb).align(64),
                                                               cute.make_layout((16,))), wk)
                            for jj in cutlass.range_constexpr(16):
                                if c * 16 + jj < n:
                                    ptx.red_add_f32(ab + Int64(tk[jj] * H + tile * 128 + tid) * 4,
                                                    wk[jj] * ptx.round_bf16(tR[jj]))
                    if kind == 1:
                        # the item's h stores (all 4 warps) before its release of the unit's done1 count
                        cute.arch.barrier(barrier_id=1, number_of_threads=128)
                        if tid == 0:
                            cute.arch.inline_ptx("red.release.gpu.global.add.s32 [{$r0}], 1;",
                                                 read_only_args=[(done1.iterator + u).toint()])
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(acce + buf)
                    j = j + 1
        cute.arch.barrier()
        if cutlass.const_expr(self.early and self.mode == 1 and EARLY_REL):
            # every item's h stores of this CTA (ordered by the CTA barrier) before its exit count
            if tid == 0:
                cute.arch.inline_ptx(RED_REL_GPU, read_only_args=[(done1.iterator + G1DONE).toint()])
        if warp == 0:
            cute.arch.dealloc_tmem(tmem_ptr, Int32(2 * NB))


NKEY = 128                     # RouteTable2's expert buckets: key = units * 16 + chunks of the last unit


class RouteTable2:
    NT = 1024
    NW = NT // 32

    @cute.jit
    def __call__(self, ecnt: cute.Tensor, rec: cute.Tensor, meta: cute.Tensor, units: cute.Tensor,
                 slot_tok: cute.Tensor, slot_w: cute.Tensor, done1: cute.Tensor, it1: cute.Tensor, it2: cute.Tensor,
                 R: Int32, stream):
        self.kernel(ecnt, rec, meta, units, slot_tok, slot_w, done1, it1, it2, R).launch(
            grid=[1, 1, 1], block=[self.NT, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, ecnt: cute.Tensor, rec: cute.Tensor, meta: cute.Tensor, units: cute.Tensor,
               slot_tok: cute.Tensor, slot_w: cute.Tensor, done1: cute.Tensor, it1: cute.Tensor, it2: cute.Tensor,
               R: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        warp = tidx // 32
        smem = cutlass.utils.SmemAllocator()
        segs = smem.allocate_array(Int32, E + 16, byte_alignment=16).toint()
        wsum = smem.allocate_array(Int32, 2 * self.NW + 4, byte_alignment=16).toint()
        bkt = smem.allocate_array(Int32, NKEY, byte_alignment=16).toint()        # experts per key
        bst = smem.allocate_array(Int32, NKEY, byte_alignment=16).toint()        # the key's first unit position
        if tidx < NKEY:
            ptx.sts_b32(bkt + tidx * 4, Int32(0))
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if tidx < UMAX + 16:
            done1[tidx] = Int32(0)
        c = Int32(0)
        if tidx < E:
            c = ecnt[tidx]
            ecnt[tidx] = Int32(0)
        if tidx == E:
            c = R
        padded = ((c + 15) >> 4) << 4
        nu = (c + (NB - 1)) // NB
        packed = padded | (nu << 16)
        incl = ptx.warp_incl_scan(packed, lane)
        if lane == 31:
            ptx.sts_b32(wsum + warp * 4, incl)
        cute.arch.barrier()
        wpre = Int32(0)
        for w in cutlass.range_constexpr(E // 32 + 1):
            v = ptx.lds_b32(wsum + w * 4)
            if w < warp:
                wpre = wpre + v
        excl = wpre + incl - packed
        sg0 = excl & 0xFFFF
        if tidx <= E:
            ptx.sts_b32(segs + tidx * 4, sg0)
        nl = c - (nu - 1) * NB
        nch_l = (nl + 15) >> 4
        key = nu * 16 + nch_l
        rk = Int32(0)
        if (tidx <= E) & (nu > 0):
            rk = cute.arch.inline_ptx("atom.shared.add.u32 {$w0}, [{$r0}], 1;", write_only_types=[Int32],
                                      read_only_args=[bkt + key * 4])
        cute.arch.barrier()
        if tidx == 0:
            # the keys' first unit positions, heavy (high key) first
            run = Int32(0)
            for kq in cutlass.range_constexpr(NKEY - 1, -1, -1):
                ptx.sts_b32(bst + kq * 4, run)
                run = run + ptx.lds_b32(bkt + kq * 4) * (kq // 16)
            meta[0] = run
            meta[1] = Int32(0)
            meta[2] = Int32(0)
        cute.arch.barrier()
        if (tidx <= E) & (nu > 0):
            pos = ptx.lds_b32(bst + key * 4) + rk * nu
            for j in cutlass.range(nu, unroll=1):
                n = c - j * NB
                n = Int32(NB) if n > NB else n
                units[(pos + j) * UW] = tidx
                units[(pos + j) * UW + 1] = sg0 + j * NB
                units[(pos + j) * UW + 2] = n
            # the item tables: this expert's items tile-major over its units
            for t in cutlass.range(G1_TILES, unroll=1):
                for j in cutlass.range(nu, unroll=1):
                    it1[pos * G1_TILES + t * nu + j] = (pos + j) | (t << 16)
            for t in cutlass.range(G2_TILES, unroll=1):
                for j in cutlass.range(nu, unroll=1):
                    it2[pos * G2_TILES + t * nu + j] = (pos + j) | (t << 16)
        if tidx <= E:
            for j in cutlass.range(c, padded, unroll=1):
                slot_tok[sg0 + j] = Int32(0)
                slot_w[sg0 + j] = Float32(0.0)
        for q in cutlass.range(tidx, R * TOPK_E, self.NT, unroll=1):
            r0 = rec[2 * q]
            e = r0 & 511
            sl = ptx.lds_b32(segs + e * 4) + (r0 >> 9)
            slot_tok[sl] = q // TOPK_E
            slot_w[sl] = rec[2 * q + 1].bitcast(Float32)
        sh0 = ptx.lds_b32(segs + E * 4)
        for t in cutlass.range(tidx, R, self.NT, unroll=1):
            slot_tok[sh0 + t] = t
            slot_w[sh0 + t] = Float32(1.0)


LD_RELAXED_B32 = "ld.relaxed.gpu.global.b32 {$w0}, [{$r0}];"
LD_ACQUIRE_B32 = "ld.acquire.gpu.global.b32 {$w0}, [{$r0}];"
ATOM_ADD_ACQREL = "atom.acq_rel.gpu.global.add.u32 {$w0}, [{$r0}], 1;"


class RouteFused(RouteTable):
    """RouteTop8 + RouteTable in one kernel: CTAs of 288 threads, warp w of CTA c routes token t = 9 c + w (RouteTop8's
    recipe) and keeps its 8 (expert, rank, weight) in lanes 0 .. 7; a sense-reversing grid barrier (bar[0] arrivals,
    bar[1] generation; <= 86 CTAs, all co-resident); then every CTA scans the 257 counts into shared segments, each
    warp writes its token's 8 slots and its shared-expert slot itself (no record round trip, no serial scatter), CTA 0
    writes the unit table / pads / meta / done1 (RouteTable's), and the last CTA to have read the counters re-zeroes
    them (bar[2]). bar: int32 [4], zero at rest."""
    NT = 288
    TPB = NT // 32
    NW = NT // 32

    def __init__(self, scale: float, ilv: int = 0, hmin: int = 5):
        super().__init__(ilv, hmin)
        self.scale = float(scale)

    @cute.jit
    def __call__(self, logits: cute.Tensor, bias: cute.Tensor, ecnt: cute.Tensor, bar: cute.Tensor, meta: cute.Tensor,
                 units: cute.Tensor, slot_tok: cute.Tensor, slot_w: cute.Tensor, done1: cute.Tensor, R: Int32, stream):
        self.kernel(logits, bias, ecnt, bar, meta, units, slot_tok, slot_w, done1, R).launch(
            grid=[(R + self.TPB - 1) // self.TPB, 1, 1], block=[self.NT, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, logits: cute.Tensor, bias: cute.Tensor, ecnt: cute.Tensor, bar: cute.Tensor, meta: cute.Tensor,
               units: cute.Tensor, slot_tok: cute.Tensor, slot_w: cute.Tensor, done1: cute.Tensor, R: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        cb, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        nct = (R + Int32(self.TPB - 1)) // Int32(self.TPB)
        smem = cutlass.utils.SmemAllocator()
        segs = smem.allocate_array(Int32, E + 16, byte_alignment=16).toint()
        wsum = smem.allocate_array(Int32, 2 * self.NW + 4, byte_alignment=16).toint()
        bkt = smem.allocate_array(Int32, NCHM + 4, byte_alignment=16).toint()
        flag = smem.allocate_array(Int32, 4, byte_alignment=16).toint()
        if tidx < NCHM + 4:
            ptx.sts_b32(bkt + tidx * 4, Int32(0))
        bv = []
        for i in cutlass.range_constexpr(8):
            bv.append(bias[lane + 32 * i])
        barb = bar.iterator.toint()
        gen = Int32(0)
        if tidx == 0:
            gen = cute.arch.inline_ptx(LD_RELAXED_B32, write_only_types=[Int32], read_only_args=[barb + Int64(4)])
        cute.arch.griddepcontrol_wait()
        # ---------------- phase 1: RouteTop8's per-token routing, the token's 8 picks kept in lanes 0 .. 7
        t = cb * self.TPB + warp
        ek = Int32(0)
        rk = Int32(0)
        wbf = Float32(0.0)
        if t < R:
            sg = cute.make_rmem_tensor((8,), Float32)
            key = cute.make_rmem_tensor((8,), Int32)
            lv = []
            for i in cutlass.range_constexpr(8):
                lv.append(logits[t * E + lane + 32 * i])
            for i in cutlass.range_constexpr(8):
                sv = _sigmoid(lv[i])
                sg[i] = sv
                b = (sv + bv[i]).bitcast(Int32)
                key[i] = b ^ (Int32(-1) if b < 0 else Int32(-2147483648))
            wk = Float32(0.0)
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
                            key[i] = Int32(0)
                wsig = ptx.shfl_idx_f32(wsig, we & 31)
                if lane == k:
                    wk = wsig
                    ek = we
            ssum = wk
            for d in cutlass.range_constexpr(5):
                ssum = ssum + ptx.shfl_xor_f32(ssum, Int32(16 >> d))
            if lane < TOPK_E:
                rk = cute.arch.atomic_add(ecnt.iterator + ek, Int32(1), sem="relaxed", scope="gpu")
                wbf = ptx.round_bf16(_div_full(wk * Float32(self.scale), ssum))
        # ---------------- the grid barrier (every CTA's counter atomics done)
        cute.arch.barrier()
        if tidx == 0:
            old = cute.arch.inline_ptx(ATOM_ADD_ACQREL, write_only_types=[Int32], read_only_args=[barb])
            if old == nct - 1:
                cute.arch.inline_ptx("st.relaxed.gpu.global.b32 [{$r0}], 0;", read_only_args=[barb])
                cute.arch.inline_ptx("red.release.gpu.global.add.u32 [{$r0}], 1;", read_only_args=[barb + Int64(4)])
            else:
                g2 = gen
                while g2 == gen:
                    g2 = cute.arch.inline_ptx(LD_ACQUIRE_B32, write_only_types=[Int32],
                                              read_only_args=[barb + Int64(4)])
        cute.arch.barrier()
        cute.arch.griddepcontrol_launch_dependents()
        # ---------------- phase 2: the counts -> segments (every CTA)
        c = Int32(0)
        if tidx < E:
            c = cute.arch.inline_ptx(LD_RELAXED_B32, write_only_types=[Int32], read_only_args=[
                ecnt.iterator.toint() + Int64(tidx * 4)])
        if tidx == E:
            c = R
        padded = ((c + 15) >> 4) << 4
        nu = (c + (NB - 1)) // NB
        packed = padded | (nu << 16)
        incl = ptx.warp_incl_scan(packed, lane)
        if lane == 31:
            ptx.sts_b32(wsum + warp * 4, incl)
        # the last CTA to have read the counters re-zeroes them
        cute.arch.barrier()
        if tidx == 0:
            old2 = cute.arch.inline_ptx(ATOM_ADD_ACQREL, write_only_types=[Int32], read_only_args=[barb + Int64(8)])
            last = Int32(0)
            if old2 == nct - 1:
                cute.arch.inline_ptx("st.relaxed.gpu.global.b32 [{$r0}], 0;", read_only_args=[barb + Int64(8)])
                last = Int32(1)
            ptx.sts_b32(flag, last)
        wpre = Int32(0)
        for w in cutlass.range_constexpr(E // 32 + 1):
            v = ptx.lds_b32(wsum + w * 4)
            if w < warp:
                wpre = wpre + v
        excl = wpre + incl - packed
        sg0 = excl & 0xFFFF
        if tidx <= E:
            ptx.sts_b32(segs + tidx * 4, sg0)
        cute.arch.barrier()
        if ptx.lds_b32(flag) != 0:
            if tidx < E:
                ecnt[tidx] = Int32(0)
        # ---------------- this CTA's tokens: their 8 slots and the shared-expert slot
        if t < R:
            if lane < TOPK_E:
                sl = ptx.lds_b32(segs + ek * 4) + rk
                slot_tok[sl] = t
                slot_w[sl] = wbf
            if lane == TOPK_E:
                sl = ptx.lds_b32(segs + E * 4) + t
                slot_tok[sl] = t
                slot_w[sl] = Float32(1.0)
        # ---------------- CTA 0: RouteTable's unit table, pads, meta, done1
        if cb == 0:
            for u in cutlass.range(tidx, UMAX + 16, self.NT, unroll=1):
                done1[u] = Int32(0)
            nl = c - (nu - 1) * NB
            nch_l = (nl + 15) >> 4
            r_full = Int32(0)
            r_last = Int32(0)
            if (tidx <= E) & (nu > 0):
                if nu > 1:
                    r_full = cute.arch.inline_ptx("atom.shared.add.u32 {$w0}, [{$r0}], {$r1};",
                                                  write_only_types=[Int32], read_only_args=[bkt + NCHM * 4, nu - 1])
                r_last = cute.arch.inline_ptx("atom.shared.add.u32 {$w0}, [{$r0}], 1;", write_only_types=[Int32],
                                              read_only_args=[bkt + nch_l * 4])
            cute.arch.barrier()
            if (tidx <= E) & (nu > 0):
                o_full = Int32(0)
                o_last = Int32(0)
                nh = Int32(0)
                nall = Int32(0)
                for b in cutlass.range_constexpr(NCHM, 0, -1):
                    v = ptx.lds_b32(bkt + b * 4)
                    if b > nch_l:
                        o_last = o_last + v
                    if cutlass.const_expr(b >= self.hmin):
                        nh = nh + v
                    nall = nall + v
                kl = Int32(0)
                if cutlass.const_expr(self.ilv > 0):
                    if nh > 0:
                        kl = (nall - nh) // nh
                        kl = Int32(self.ilv) if kl > self.ilv else kl
                for j in cutlass.range(nu - 1, unroll=1):
                    pos = o_full + r_full + j
                    if cutlass.const_expr(self.ilv > 0):
                        pos = self.perm(pos, nh, kl)
                    units[pos * UW] = tidx
                    units[pos * UW + 1] = sg0 + j * NB
                    units[pos * UW + 2] = Int32(NB)
                pos = o_last + r_last
                if cutlass.const_expr(self.ilv > 0):
                    pos = self.perm(pos, nh, kl)
                units[pos * UW] = tidx
                units[pos * UW + 1] = sg0 + (nu - 1) * NB
                units[pos * UW + 2] = nl
            if tidx <= E:
                for j in cutlass.range(c, padded, unroll=1):
                    slot_tok[sg0 + j] = Int32(0)
                    slot_w[sg0 + j] = Float32(0.0)
            if tidx == E:
                meta[0] = (excl >> 16) + nu
                meta[1] = Int32(0)
                meta[2] = Int32(0)
