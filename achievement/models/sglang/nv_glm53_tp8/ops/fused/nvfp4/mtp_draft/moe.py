"""The MoE block of the draft step (this rank's 256-wide slice of every expert's 2048 intermediate).

  RouterShared  one GEMV over [router (256 rows) | shared gate_up (512 rows)] on the post-attention norm output:
                FP32 router logits and the BF16 shared-expert gate | up
  MoeUp         every CTA routes first (sigmoid scores, bias-corrected top-8 of 256 with TRT-LLM's tie rule:
                larger value, then smaller id; weights sig * 2.5 / sum(sig)) into shared memory: the selected
                experts compacted into slots (ascending id). Then a GEMV over the selected experts' up | gate rows
                (all token rows) with a SwiGLU epilogue that writes each routed (token, expert) PAIR's activation,
                pre-scaled by its routing weight, as row pid = 8 m + k of the pair buffer (k = the expert's rank in
                token m's top-8); rows 8 M + m are the shared expert's (CTA 0 computes them from RouterShared's
                gate | up). CTA 0 publishes the slot list and the [slot, token] -> pair map for MoeDown.
  MoeDown       GEMV over the down rows, chunks ordered row-tile-major: the chunks of an output row tile are its
                (nsel + 1) slots (the shared expert is the last), so the sum over experts IS the GEMV's k reduction
                (deterministic, no atomics); the B operand of chunk (row tile, slot), token g, is pair row
                prow[slot, g] (or zero); the pair buffer is staged with ONE bulk copy; the epilogue pushes the BF16
                tile into seam 2

Expert weights are re-laid out in prepare: up/gate rows interleaved per 16-row tile (8 gate rows | 8 up rows of
the same intermediate indices) so the SwiGLU happens inside one tile; all packed with gemv.pack_tiles.
"""
from __future__ import annotations

import types

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import ptx
from .gemv import StreamGemv
from .linears import NormGemv, _launch

H = 6144
E = 256
TOPK_E = 8
INTER = 256                 # this rank's intermediate slice
UP_RT = 2 * INTER // 16     # 32 row tiles per expert (up | gate)
DN_RT = H // 16             # 384 row tiles per expert (down)
LOG2E = 1.4426950408889634


class RouterShared(NormGemv):
    """N = 256 router rows + 512 shared gate | up rows. Row tiles 0..15 -> FP32 logits [M, 256]; 16..47 -> BF16
    shared [M, 512] (gate 0..255 | up 256..511)."""

    def __init__(self, MR: int, G: int = 148, **kw):
        super().__init__(E + 2 * INTER, MR, G=G, **kw)

    @cute.jit
    def __call__(self, dummy: cute.Tensor, w: Int64, x: Int64, logits: Int64, sh: Int64, part: Int64, cnt: Int64,
                 M: Int32, stream):
        _launch(self, (w, x, logits, sh, part, cnt, M), stream)

    @cute.kernel
    def kernel(self, w: Int64, x: Int64, logits: Int64, sh: Int64, part: Int64, cnt: Int64, M: Int32):
        prm = types.SimpleNamespace(w=w, x=x, logits=logits, sh=sh)
        self.stream(Int32(self.NCH), M, part, cnt, prm, self.PREFETCH, Int32(self.CPR))

    @cute.jit
    def epilogue(self, rt: Int32, M: Int32, tile: Int32, prm):
        tidx, _, _ = cute.arch.thread_idx()
        if rt < E // 16:
            if tidx < 4 * M:
                tok = tidx // 4
                q = tidx % 4
                base = tile + (tok * 17 + q * 4) * 4
                v = []
                for e in cutlass.range_constexpr(4):
                    v.append(ptx.lds_f32(base + 4 * e))
                ptx.st_v4_f32(prm.logits + Int64(tok * E + rt * 16 + q * 4) * 4, v[0], v[1], v[2], v[3])
        else:
            self.store_bf16_tile(rt - E // 16, M, tile, prm.sh, Int32(2 * INTER), Int32(0))


@cute.jit
def sigmoid(x: Float32) -> Float32:
    return Float32(1.0) / (Float32(1.0) + ptx.ex2(-x * Float32(LOG2E)))


@cute.jit
def silu(x: Float32) -> Float32:
    return x / (Float32(1.0) + ptx.ex2(-x * Float32(LOG2E)))


PROW = 264                  # pair buffer row stride (elements): 256 + 8 pad -> conflict-free B loads
PAIRS = 9 * 8               # pair rows for M <= 8
SLOTS = 8 * 8 + 1           # slots for M <= 8 (routed + shared)


@cute.jit
def route_cta(logits: Int64, bias, M: Int32, tsel: Int32, tw: Int32, elist_s: Int32, prow_s: Int32, mask: Int32,
              slot_of: Int32, scale: cutlass.Constexpr[float]) -> Int32:
    """All threads of a CTA (>= 256 threads): route the M token rows; fills shared tsel/tw [8][8] (expert, weight
    of rank k), elist_s [ns] (slot -> expert, ascending), prow_s [ns + 1][8] (pair id 8 m + k or -1; slot ns = the
    shared expert, pair 8 M + m). Returns ns. Warp m < M routes token m; `bias` holds this lane's 8 biases (loaded
    before the PDL wait). Every thread does a constant amount of work after the top-8."""
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = tidx // 32
    if tidx < 8:
        ptx.sts_b32(mask + tidx * 4, Int32(0))
    if warp < M:
        sg = cute.make_rmem_tensor((8,), Float32)
        key = cute.make_rmem_tensor((8,), Int32)
        lv = []
        for i in cutlass.range_constexpr(8):
            lv.append(ptx.ld_f32_cg(logits + Int64(warp * E + lane + 32 * i) * 4))
        for i in cutlass.range_constexpr(8):
            sv = sigmoid(lv[i])
            sg[i] = sv
            b = (sv + bias[i]).bitcast(Int32)
            key[i] = b ^ (Int32(-1) if b < 0 else Int32(-2147483648))
        ssum = Float32(0.0)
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
            ssum = ssum + wsig
            if lane == k:
                wk = wsig
                ek = we
        cute.arch.barrier(barrier_id=3, number_of_threads=M * 32)     # the mask is zeroed (tidx < 8 is in warp 0)
        if lane < TOPK_E:
            ptx.sts_b32(tsel + (warp * TOPK_E + lane) * 4, ek)
            ptx.sts_f32(tw + (warp * TOPK_E + lane) * 4, wk * Float32(scale) / ssum)
            cute.arch.inline_ptx("red.shared.or.b32 [{$r0}], {$r1};",
                                 read_only_args=[mask + (ek >> 5) * 4, Int32(1) << (ek & 31)])
    cute.arch.barrier()
    # slots: experts in ascending id; thread e < 256 owns expert e
    ns = Int32(0)
    base = Int32(0)
    wme = Int32(0)
    for wq in cutlass.range_constexpr(8):
        wv = ptx.lds_b32(mask + wq * 4)
        c = ptx.popc(wv)
        if wq < warp:
            base = base + c
        if wq == warp:
            wme = wv
        ns = ns + c
    if tidx < E:
        if ((wme >> lane) & 1) != 0:
            slot = base + ptx.popc(wme & ptx.lanemask_lt())
            ptx.sts_b32(elist_s + slot * 4, tidx)
            ptx.sts_b32(slot_of + tidx * 4, slot)
    for i in cutlass.range_constexpr((8 * SLOTS + 255) // 256):
        q = tidx + 256 * i
        if q < (ns + 1) * 8:
            m = q % 8
            pid = Int32(-1)
            if (q >= ns * 8) & (m < M):
                pid = M * TOPK_E + m                       # the shared expert's slot
            ptx.sts_b32(prow_s + q * 4, pid)
    cute.arch.barrier()
    if tidx < M * TOPK_E:
        e = ptx.lds_b32(tsel + tidx * 4)
        ptx.sts_b32(prow_s + (ptx.lds_b32(slot_of + e * 4) * 8 + tidx // TOPK_E) * 4, tidx)
    cute.arch.barrier()
    return ns


class MoeUp(StreamGemv):
    """Routing in the prologue (route_cta), then hp[pid] = bf16(w_pid * silu(x @ gate^T) * (x @ up^T)) for every
    routed pair, x = seam 1's normalized output (norm_post). Expert e's packed tiles: row tile r = gate rows 8r..8r+7 | up
    rows 8r..8r+7. prm.xs (Int32 words): [0, 64) tsel | [64, 128) tw | [128, 192) elist | prow [8 * SLOTS] |
    expert bitmask [8] | expert -> slot [256]."""

    O_TSEL, O_TW, O_EL, O_PROW = 0, 64, 128, 192
    O_MASK = O_PROW + 8 * SLOTS
    O_SLOT = O_MASK + 8
    XS = (O_SLOT + E) * 4

    def __init__(self, MR: int, scale: float, G: int = 148, CH: int = 32, ST: int = 8):
        super().__init__(H, CH, ST, MR, G)
        self.EB = 2 * INTER * H * 2                 # bytes per expert
        self.PER = UP_RT * self.CPR                 # chunks per expert
        self.scale = scale
        self.set_nch_max(48 * self.PER)             # M <= 6: at most 48 routed slots

    @cute.jit
    def __call__(self, dummy: cute.Tensor, w: Int64, x: Int64, logits: Int64, bias: Int64, sh: Int64, hp: Int64,
                 meta: Int64, part: Int64, cnt: Int64, M: Int32, stream):
        _launch(self, (w, x, logits, bias, sh, hp, meta, part, cnt, M), stream)

    @cute.kernel
    def kernel(self, w: Int64, x: Int64, logits: Int64, bias: Int64, sh: Int64, hp: Int64, meta: Int64, part: Int64,
               cnt: Int64, M: Int32):
        prm = types.SimpleNamespace(w=w, x=x, logits=logits, bias=bias, sh=sh, hp=hp, meta=meta, M=M)
        lane = cute.arch.lane_idx()
        bv = []
        for i in cutlass.range_constexpr(8):                       # constant: before the PDL wait
            bv.append(ptx.ld_f32_nc(bias + Int64(lane + 32 * i) * 4))
        prm.bv = bv
        self.stream(Int32(0), M, part, cnt, prm, 0, Int32(self.CPR), True)

    @cute.jit
    def nch(self, prm) -> Int32:
        return Int32(0)                             # set by stage_meta (the routing)

    @cute.jit
    def stage_meta(self, prm):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        xs = prm.xs
        M = prm.M
        ns = route_cta(prm.logits, prm.bv, M, xs + self.O_TSEL * 4, xs + self.O_TW * 4, xs + self.O_EL * 4,
                       xs + self.O_PROW * 4, xs + self.O_MASK * 4, xs + self.O_SLOT * 4,
                       self.scale)
        prm.ns = ns
        if bidx == 0:
            # publish for MoeDown: [1, 65) elist, [65, 65 + 8 * SLOTS) prow, then meta[0] = ns (release; MoeDown
            # polls it before its PDL wait and seam 2 re-arms it with -1)
            if tidx < ns:
                ptx.st_b32(prm.meta + Int64(1 + tidx) * 4, ptx.lds_b32(xs + (self.O_EL + tidx) * 4))
            for i in cutlass.range_constexpr((8 * SLOTS + 287) // 288):
                k = tidx + 288 * i
                if k < (ns + 1) * 8:
                    ptx.st_b32(prm.meta + Int64(65 + k) * 4, ptx.lds_b32(xs + (self.O_PROW + k) * 4))
            # the shared expert's activation rows (pairs 8 M + m): bf16(silu(gate) * up) of RouterShared's output
            if tidx < M * 32:
                m = tidx // 32
                i0 = (tidx % 32) * 8
                g0, g1, g2, g3 = ptx.ld_v4_cg(prm.sh + Int64(m * 2 * INTER + i0) * 2)
                u0, u1, u2, u3 = ptx.ld_v4_cg(prm.sh + Int64(m * 2 * INTER + INTER + i0) * 2)
                gs = [g0, g1, g2, g3]
                us = [u0, u1, u2, u3]
                o = []
                for e in cutlass.range_constexpr(4):
                    o.append(ptx.pack_bf16x2(silu(ptx.bf16x2_lo(gs[e])) * ptx.bf16x2_lo(us[e]),
                                             silu(ptx.bf16x2_hi(gs[e])) * ptx.bf16x2_hi(us[e])))
                ptx.st_v4(prm.hp + Int64((M * TOPK_E + m) * PROW + i0) * 2, o[0], o[1], o[2], o[3])
            cute.arch.barrier()
            if tidx == 0:
                ptx.fence_acq_rel_gpu()
                ptx.st_release_gpu(prm.meta, ns)
        prm.nch_dyn = ns * self.PER

    @cute.jit
    def chunk_addr(self, j: Int32, prm):
        slot = j // self.PER
        e = ptx.lds_b32(prm.xs + (self.O_EL + slot) * 4)
        return prm.w + Int64(e) * self.EB + Int64(j - slot * self.PER) * self.CHB

    @cute.jit
    def act_issue(self, act: Int32, bar: Int32, M: Int32, prm):
        self.issue_rows(act, bar, M, prm.x, Int32(H * 2), H * 2, Int32(0))


    @cute.jit
    def epilogue(self, rt: Int32, M: Int32, tile: Int32, prm):
        tidx, _, _ = cute.arch.thread_idx()
        if tidx < M:
            slot = rt // UP_RT
            r = rt - slot * UP_RT
            pid = ptx.lds_b32(prm.xs + (self.O_PROW + slot * 8 + tidx) * 4)
            if pid >= 0:
                wv = ptx.lds_f32(prm.xs + (self.O_TW + pid) * 4)
                gs = self.tile_vals8(tile, tidx, Int32(0))
                us = self.tile_vals8(tile, tidx, Int32(1))
                o = []
                for e in cutlass.range_constexpr(4):
                    o.append(ptx.pack_bf16x2(wv * (silu(gs[2 * e]) * us[2 * e]),
                                             wv * (silu(gs[2 * e + 1]) * us[2 * e + 1])))
                ptx.st_v4(prm.hp + Int64(pid * PROW + r * 8) * 2, o[0], o[1], o[2], o[3])


class MoeDown(StreamGemv):
    """hidden partial[m, n] = sum_slots hp[prow[slot, m]] . down_slot[n, :] (the shared expert is slot ns).
    Chunk j = (row tile j // (ns + 1), slot j % (ns + 1)): the 16 k-tiles of one slot. Epilogue: BF16 push into
    seam 2. prm.xs: [0, 64) elist | [64, 64 + 8 * SLOTS) prow (Int32 words).
    The routing is known long before MoeUp ends: a CTA polls meta[0] (published by MoeUp's CTA 0 with release
    semantics, -1 until then), builds its chunk table and fills its weight ring BEFORE the PDL wait; only the pair
    buffer (MoeUp's output) is staged after it."""

    O_PROW = 64
    XS = (64 + 8 * SLOTS) * 4
    DYN_WAIT = False

    def __init__(self, G: int = 148, ST: int = 16):
        super().__init__(INTER, 16, ST, PAIRS, G, KP=PROW)
        self.EB = H * INTER * 2
        self.set_nch_max(SLOTS * DN_RT)

    @cute.jit
    def __call__(self, dummy: cute.Tensor, w: Int64, wsh: Int64, meta: Int64, hp: Int64, mc_slot: Int64, part: Int64,
                 cnt: Int64, M: Int32, stream):
        _launch(self, (w, wsh, meta, hp, mc_slot, part, cnt, M), stream)

    @cute.kernel
    def kernel(self, w: Int64, wsh: Int64, meta: Int64, hp: Int64, mc_slot: Int64, part: Int64, cnt: Int64, M: Int32):
        prm = types.SimpleNamespace(w=w, wsh=wsh, meta=meta, hp=hp, mc=mc_slot, M=M)
        tidx, _, _ = cute.arch.thread_idx()
        if tidx == 0:
            v = ptx.ld_acquire_gpu(meta)
            while v < 0:
                v = ptx.ld_acquire_gpu(meta)
        cute.arch.barrier()
        ns = ptx.ld_b32_cg(meta)
        prm.ns = ns
        self.stream(Int32(0), M, part, cnt, prm, self.ST, ns + 1, True)

    @cute.jit
    def nch(self, prm) -> Int32:
        return (prm.ns + 1) * DN_RT

    @cute.jit
    def stage_meta(self, prm):
        tidx, _, _ = cute.arch.thread_idx()
        xs = prm.xs
        if tidx < prm.ns:
            ptx.sts_b32(xs + tidx * 4, ptx.ld_b32_cg(prm.meta + Int64(1 + tidx) * 4))
        for i in cutlass.range_constexpr((8 * SLOTS + 287) // 288):
            k = tidx + 288 * i
            if k < (prm.ns + 1) * 8:
                ptx.sts_b32(xs + (self.O_PROW + k) * 4, ptx.ld_b32_cg(prm.meta + Int64(65 + k) * 4))
        prm.nch_dyn = (prm.ns + 1) * DN_RT

    @cute.jit
    def chunk_addr(self, j: Int32, prm):
        rt = j // (prm.ns + 1)
        slot = j - rt * (prm.ns + 1)
        a = prm.wsh + Int64(rt) * self.CHB
        if slot < prm.ns:
            e = ptx.lds_b32(prm.xs + slot * 4)
            a = prm.w + Int64(e) * self.EB + Int64(rt) * self.CHB
        return a

    @cute.jit
    def act_issue(self, act: Int32, bar: Int32, M: Int32, prm):
        nb = M * (TOPK_E + 1) * (self.KP * 2)
        ptx.mbar_arrive_expect_tx(bar, nb)
        ptx.bulk_g2s(act, prm.hp, nb, bar)

    @cute.jit
    def b_kt(self, rt: Int32, kc: Int32, prm) -> Int32:
        return Int32(0)

    @cute.jit
    def b_row(self, arow: Int32, bvalid, rt: Int32, kc: Int32, prm) -> Int32:
        tidx, _, _ = cute.arch.thread_idx()
        g = (tidx % 32) // 4
        c = tidx % 4
        res = Int32(-1)
        if bvalid:
            pid = ptx.lds_b32(prm.xs + (self.O_PROW + kc * 8 + g) * 4)
            if pid >= 0:
                res = prm.act_base + pid * (self.KP * 2) + c * 4
        return res

    @cute.jit
    def epilogue(self, rt: Int32, M: Int32, tile: Int32, prm):
        self.push_bf16_tile(rt, M, tile, prm.mc, H)
