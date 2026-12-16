"""Weight-streaming GEMV engine: out[m, n] = sum_k act[m, k] * W[n, k] for m < M <= 8.

Every GEMV of the draft step is memory bound (M <= 8 token rows against a BF16 weight), so the engine is built
around streaming the weight at HBM speed:

  * the weight is packed once (prepare) into 16 x 16 BF16 tiles in mma.sync A-fragment lane order -- lane l of a
    warp owns 16 contiguous bytes of a tile, so one 512-byte tile is one ld.shared.v4 per lane;
  * a row tile (16 output rows) stores its k-tiles contiguously; a CHUNK is CH consecutive k-tiles of one row tile;
  * every CTA owns a contiguous range of chunks (stream-K: balanced up to one chunk); a producer warp streams the
    range into an ST-deep shared-memory ring with 1-D TMA bulk copies (cp.async.bulk, mbarrier tx counts); the
    activation rows are bulk-copied first, on their own mbarrier;
  * W consumer warps run mma.sync.m16n8k16 (A = weight tile, B = 8 token rows of the activation staged in shared
    memory, row stride KP so the B-fragment loads are bank-conflict free);
  * a CTA visits the row tiles it shares with its neighbours FIRST, so the stream-K fixup of a split row tile (its
    partial sums meet in global memory and the last contributor finishes it, summing the partials in chunk order)
    overlaps the streaming of the CTA's whole row tiles. Results are bitwise deterministic: every rank computes a
    replicated GEMV identically.

Subclasses provide `act_rows` / `stage_fix` (the activation), `chunk_addr` (the weight stream) and `epilogue`.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import ptx

TILE_BYTES = 512


def pack_tiles(w):
    """W BF16 [N, K] (N % 16 == 0, K % 16 == 0) -> packed [N/16, K/16, 32 lanes, 8] BF16 in mma A-fragment order:
    lane (g, c) holds W[g, 2c:2c+2], W[g+8, 2c:2c+2], W[g, 8+2c:10+2c], W[g+8, 8+2c:10+2c] of each 16 x 16 tile."""
    n, k = w.shape
    assert n % 16 == 0 and k % 16 == 0, (n, k)
    t = w.reshape(n // 16, 2, 8, k // 16, 2, 4, 2)          # [rt, rh, g, kt, ch, c, e]
    return t.permute(0, 3, 2, 5, 4, 1, 6).contiguous()       # [rt, kt, g, c, ch, rh, e]


class StreamGemv:
    """Engine base. Constexpr configuration:
         K   reduction length (multiple of 16 * CH)       CH  k-tiles per chunk
         ST  ring stages                                  MR  activation rows held in shared memory (<= 8)
         G   CTAs (launch grid)                           KP  shared activation row stride (elements, >= K)
    """
    DBG = False         # debug timestamps (constexpr): prm.dbg[cta * 8 + i]
    PFD = 0             # L2 prefetch distance (chunks beyond the ring head; 0 = off): more bytes in flight per SM
    DYN_WAIT = True     # dyn kernels: griddepcontrol.wait before reading the chunk count (False: the subclass has
                        # synchronized on its metadata itself; weights then stream before the wait)
    PF_SELF = False     # prefetch the CTA's own (contiguous) chunk range into L2 at the start (dense weights)
    PF_RANGES = ()      # ((addr, bytes), ...) of LATER kernels' weights this kernel prefetches into L2 (prepare)
    PROBE = None        # timeline probe (ptx.probe): (buffer address, kernel id)
    W = 8               # consumer warps (+ one producer warp)
    XS = 16             # extra shared bytes for a subclass (prm.xs)

    def __init__(self, K: int, CH: int, ST: int, MR: int, G: int, KP: int = 0, W: int = 8, nch_max: int = 0):
        self.W = W
        assert K % (16 * CH) == 0 and CH % self.W == 0 and MR >= 1
        self.K, self.KT, self.CH, self.ST, self.MR, self.G = K, K // 16, CH, ST, MR, G
        self.CPR = self.KT // CH                     # chunks per row tile (a subclass may make it dynamic: cpr())
        self.CHB = CH * TILE_BYTES
        self.KP = KP if KP else K + 8                # activation row stride (elements); K + 8: conflict-free
        assert self.KP % 64 == 8, 'the row stride must be 8 mod 64 elements for conflict-free B loads'
        self.NT = 32 * (self.W + 1)
        self.TPW = CH // self.W                      # k-tiles per warp per chunk
        self.set_nch_max(nch_max)

    def set_nch_max(self, nch_max: int):
        """Upper bound of the chunk count (sizes the per-CTA chunk table); a subclass calls it once it knows."""
        self.NMAX = max(1, -(-max(nch_max, 1) // self.G) + 1)

    # ------------------------------------------------------------------ shared memory
    def alloc_smem(self):
        smem = cutlass.utils.SmemAllocator()
        ring = smem.allocate_array(cutlass.Int8, self.ST * self.CHB, byte_alignment=128)
        act = smem.allocate_array(cutlass.BFloat16, self.MR * self.KP, byte_alignment=128)
        bars = smem.allocate_array(cutlass.Int64, 2 * self.ST + 2, byte_alignment=8)
        red = smem.allocate_array(Float32, self.W * 128, byte_alignment=16)
        tile = smem.allocate_array(Float32, 8 * 17, byte_alignment=16)      # [token][16 rows + 1 pad]
        ctab = smem.allocate_array(Int32, 4 * self.NMAX, byte_alignment=16)  # [i] = (addr lo, addr hi, rt, kc)
        xs = smem.allocate_array(cutlass.Int8, self.XS, byte_alignment=16)
        return ring.toint(), act.toint(), bars.toint(), red.toint(), tile.toint(), ctab.toint(), xs.toint()

    # ------------------------------------------------------------------ chunk order of a CTA
    @cute.jit
    def seq(self, i: Int32, j0: Int32, j1: Int32, cpr: Int32) -> Int32:
        """The i-th chunk this CTA visits: the tail segment (row tile of j1 - 1, shared with the next CTA, which
        finishes it) first, so its partial is published early; then the whole row tiles; the head segment (row tile
        of j0, which this CTA finishes) LAST, so waiting for the previous CTA's partial overlaps its own work."""
        A = j0 // cpr
        B = (j1 - 1) // cpr
        a_hi = (A + 1) * cpr
        b_lo = B * cpr
        nb = j1 - b_lo
        nw = b_lo - a_hi
        j = j0 + i
        if A != B:
            if i < nb:
                j = b_lo + i
            elif i < nb + nw:
                j = a_hi + (i - nb)
            else:
                j = j0 + (i - nb - nw)
        return j

    @cute.jit
    def build_table(self, ctab: Int32, n: Int32, j0: Int32, j1: Int32, cpr: Int32, prm):
        """All threads: entry i of the CTA's chunk table = (chunk address, row tile, k-chunk) of its i-th chunk
        (the divisions happen once, in parallel; the producer and the consumers then only read the table)."""
        tidx, _, _ = cute.arch.thread_idx()
        for q in cutlass.range_constexpr((self.NMAX + self.NT - 1) // self.NT):
            i = tidx + q * self.NT
            if i < n:
                j = self.seq(i, j0, j1, cpr)
                rt = j // cpr
                a = self.chunk_addr(j, prm)
                ptx.sts_v4(ctab + i * 16, Int32(a & Int64(0xFFFFFFFF)), Int32(a >> 32), rt, j - rt * cpr)

    @cute.jit
    def pf_ahead(self, pfn: Int32, i: Int32, n: Int32, ctab: Int32) -> Int32:
        """Producer lane, after issuing chunk i into the ring: L2-prefetch the chunks up to i + PFD (from pfn on);
        returns the next chunk to prefetch."""
        lim = i + 1 + self.PFD
        lim = lim if lim < n else n
        while pfn < lim:
            ptx.bulk_prefetch_l2(self.tab_addr(ctab, pfn), Int32(self.CHB))
            pfn = pfn + 1
        return pfn

    @cute.jit
    def tab_addr(self, ctab: Int32, i: Int32) -> Int64:
        lo, hi = ptx.lds_v2(ctab + i * 16)
        return (Int64(hi) << 32) | (Int64(lo) & Int64(0xFFFFFFFF))

    # ------------------------------------------------------------------ the streaming loop
    @cute.jit
    def stream(self, NCH: Int32, M: Int32, part: Int64, cnt: Int64, prm, prefetch: cutlass.Constexpr[int],
               cpr: Int32, dyn: cutlass.Constexpr[bool] = False):
        """Run this CTA's share of the NCH chunks. `prm` is forwarded to the subclass hooks. The producer issues
        `prefetch` weight chunks BEFORE griddepcontrol.wait (weights never depend on the previous grid).
        dyn: the chunk count is the previous grid's output -- every thread waits first and reads it (self.nch).
        `part` holds the split row tiles' partial sums ([row tile][slot][128] FP32, sentinel-armed); `cnt` is
        unused (kept for the call signature)."""
        ptx.probe(self.PROBE, 0)
        if cutlass.const_expr(self.DBG):
            prm.dbg = Int64(self.DBG)              # DBG = debug buffer address (int), [G][8] u64 stamps
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        ring, act, bars, red, tile, ctab, xs = self.alloc_smem()
        prm.xs = xs
        prm.M_ = M
        prm.act_base = act
        bar_act = bars + 8 * (2 * self.ST)
        if cutlass.const_expr(self.DBG):
            if tidx == 0:
                ptx.stamp(prm.dbg, bidx * 8 + 0)
        if cutlass.const_expr(dyn):
            self.stage_pre(prm)
            if cutlass.const_expr(self.DYN_WAIT):
                cute.arch.griddepcontrol_wait()
            prm.nch_dyn = self.nch(prm)
            self.stage_meta(prm)              # may route / overwrite prm.nch_dyn
            cute.arch.barrier()
            NCH = prm.nch_dyn
        G = Int32(self.G)
        j0 = (bidx * NCH) // G
        j1 = ((bidx + 1) * NCH) // G
        prm.j0 = j0
        prm.j1 = j1
        prm.nch = NCH
        n = j1 - j0
        if tidx == 0:
            for s in cutlass.range_constexpr(self.ST):
                ptx.mbar_init(bars + 8 * s, Int32(1))
                ptx.mbar_init(bars + 8 * (self.ST + s), Int32(self.W))
            ptx.mbar_init(bar_act, Int32(1))
            ptx.mbar_init_fence()
        self.build_table(ctab, n, j0, j1, cpr, prm)
        cute.arch.barrier()
        cute.arch.griddepcontrol_launch_dependents()
        if warp == self.W:
            # ---------------- producer: activation rows, then the chunk range through the ring
            if lane == 0:
                npre = n if n < prefetch else Int32(prefetch)
                pfn = Int32(self.ST)                     # next chunk to prefetch into L2 (PFD > 0)
                if cutlass.const_expr(prefetch > 0):
                    for i in cutlass.range(npre, unroll=1):
                        ptx.mbar_arrive_expect_tx(bars + 8 * i, Int32(self.CHB))
                        ptx.bulk_g2s(ring + i * self.CHB, self.tab_addr(ctab, i), Int32(self.CHB), bars + 8 * i)
                        if cutlass.const_expr(self.PFD > 0):
                            pfn = self.pf_ahead(pfn, i, n, ctab)
                if cutlass.const_expr(self.PF_SELF):
                    # this CTA's whole range: its chunks are contiguous (dense weights)
                    if n > 0:
                        ptx.prefetch_share(self.chunk_addr(j0, prm), Int64(n) * Int64(self.CHB), Int32(0), Int32(1))
                cute.arch.griddepcontrol_wait()
                self.act_issue(act, bar_act, M, prm)
                for i in cutlass.range(npre, n, unroll=1):
                    s = i % self.ST
                    if i >= self.ST:
                        ptx.mbar_wait(bars + 8 * (self.ST + s), ((i // self.ST) - 1) & 1)
                    ptx.mbar_arrive_expect_tx(bars + 8 * s, Int32(self.CHB))
                    ptx.bulk_g2s(ring + s * self.CHB, self.tab_addr(ctab, i), Int32(self.CHB), bars + 8 * s)
                    if cutlass.const_expr(self.PFD > 0):
                        pfn = self.pf_ahead(pfn, i, n, ctab)
                    if i == self.ST - 1:
                        self.prefetch_own(Int32(self.ST), n, ctab, prm)
                # the next phases' weights, once this CTA's own requests are all out
                for rg in self.PF_RANGES:
                    ptx.prefetch_share(Int64(rg[0]), Int64(rg[1]), bidx, G)
        else:
            # ---------------- consumers
            if cutlass.const_expr(not dyn):
                self.stage_pre(prm)
            cute.arch.griddepcontrol_wait()
            ptx.probe(self.PROBE, 1)
            ptx.probe(self.PROBE, 2)
            if cutlass.const_expr(self.DBG):
                if tidx == 0:
                    ptx.stamp(prm.dbg, bidx * 8 + 5)
            self.stage_dep(prm)
            ptx.mbar_wait(bar_act, Int32(0))
            if cutlass.const_expr(self.DBG):
                if tidx == 0:
                    ptx.stamp(prm.dbg, bidx * 8 + 6)
            self.stage_fix(act, M, prm, red)
            if cutlass.const_expr(self.DBG):
                if tidx == 0:
                    ptx.stamp(prm.dbg, bidx * 8 + 7)
            cute.arch.barrier(barrier_id=1, number_of_threads=self.W * 32)
            if cutlass.const_expr(self.DBG):
                if tidx == 0:
                    ptx.stamp(prm.dbg, bidx * 8 + 1)
            g = lane // 4
            c = lane % 4
            # TPW independent accumulators (one per k-tile slot of a chunk): no dependent MMA chain inside a chunk;
            # they are summed in a fixed order at the flush (deterministic)
            acc = cute.make_rmem_tensor((4 * self.TPW,), Float32)
            for r in cutlass.range_constexpr(4 * self.TPW):
                acc[r] = Float32(0.0)
            cur = Int32(-1)
            if n > 0:
                cur = ptx.lds_b32(ctab + 8)
            bvalid = g < M
            arow = act + g * (self.KP * 2) + c * 4 + self.act_col0(prm) * 2
            for i in cutlass.range(n, unroll=1):
                s = i % self.ST
                rt = ptx.lds_b32(ctab + i * 16 + 8)
                kc = ptx.lds_b32(ctab + i * 16 + 12)
                if rt != cur:
                    self.flush(cur, j0, j1, NCH, M, acc, red, tile, part, prm, cpr)
                    for r in cutlass.range_constexpr(4 * self.TPW):
                        acc[r] = Float32(0.0)
                    cur = rt
                bkt = self.b_kt(rt, kc, prm)
                brow = self.b_row(arow, bvalid, rt, kc, prm)
                ptx.mbar_wait(bars + 8 * s, (i // self.ST) & 1)
                if cutlass.const_expr(self.DBG):
                    if tidx == 0:
                        if i == 0:
                            ptx.stamp(prm.dbg, bidx * 8 + 2)
                # all operand loads of the chunk first, then the TPW independent MMAs
                avs = []
                bvs = []
                for q in cutlass.range_constexpr(self.TPW):
                    t = q * self.W + warp
                    kt = bkt + t
                    a0, a1, a2, a3 = ptx.lds_v4(ring + s * self.CHB + t * TILE_BYTES + lane * 16)
                    avs.append((a0, a1, a2, a3))
                    b0 = Int32(0)
                    b1 = Int32(0)
                    if brow >= 0:
                        b0 = ptx.lds_b32(brow + kt * 32)
                        b1 = ptx.lds_b32(brow + kt * 32 + 16)
                    bvs.append((b0, b1))
                for q in cutlass.range_constexpr(self.TPW):
                    d0, d1, d2, d3 = ptx.mma_bf16(avs[q][0], avs[q][1], avs[q][2], avs[q][3], bvs[q][0], bvs[q][1],
                                                  acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3])
                    acc[4 * q] = d0
                    acc[4 * q + 1] = d1
                    acc[4 * q + 2] = d2
                    acc[4 * q + 3] = d3
                cute.arch.sync_warp()
                if lane == 0:
                    ptx.mbar_arrive(bars + 8 * (self.ST + s))
            if cutlass.const_expr(self.DBG):
                if tidx == 0:
                    ptx.stamp(prm.dbg, bidx * 8 + 3)
            if n > 0:
                self.flush(cur, j0, j1, NCH, M, acc, red, tile, part, prm, cpr)
            ptx.probe(self.PROBE, 3)
            if cutlass.const_expr(self.DBG):
                if tidx == 0:
                    ptx.stamp(prm.dbg, bidx * 8 + 4)

    @cute.jit
    def flush(self, rt: Int32, j0: Int32, j1: Int32, NCH: Int32, M: Int32, acc, red: Int32, tile: Int32,
              part: Int64, prm, cpr: Int32):
        """Reduce the consumer warps' accumulators of row tile `rt` and finalize it. A row tile split across CTAs
        is finished by the CTA holding its LAST chunk (it visits that row tile second, after its own tail); every
        other contributor stores its partial into its slot of part[rt] and moves on. The slots are armed with a
        NaN sentinel, so the finisher polls the data itself (no flag, no fence round trip), sums the slots in
        chunk order (deterministic) and re-arms them. Called by all consumer threads."""
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        nthr = self.W * 32
        cute.arch.barrier(barrier_id=1, number_of_threads=nthr)            # previous flush's readers are done
        sums = [acc[0], acc[1], acc[2], acc[3]]
        for q in cutlass.range_constexpr(1, self.TPW):
            for r in cutlass.range_constexpr(4):
                sums[r] = sums[r] + acc[4 * q + r]
        ptx.sts_v4_f32(red + (warp * 128 + lane * 4) * 4, sums[0], sums[1], sums[2], sums[3])
        cute.arch.barrier(barrier_id=1, number_of_threads=nthr)
        v = Float32(0.0)
        if tidx < 128:
            for w in cutlass.range_constexpr(self.W):
                v = v + ptx.lds_f32(red + (w * 128 + tidx) * 4)
        lo = rt * cpr
        hi = lo + cpr
        first = j0 if j0 > lo else lo
        pbase = part + Int64(rt * cpr) * 512
        if (first == lo) & (j1 >= hi):
            self.finish(rt, v, M, tile, prm)                              # the whole row tile is ours
        elif j1 < hi:
            if tidx < 128:                                                # a contributor: publish and move on
                ptx.st_f32_relaxed_gpu(pbase + Int64((first - lo) * 512 + tidx * 4), v)
        else:
            # the finisher (holds chunk hi - 1): contributors in chunk order are the CTAs starting at or before lo
            # ... strictly inside (lo, j0); slot of CTA c = max(start(c), lo) - lo
            G = Int32(self.G)
            tot = Float32(0.0)
            c = ((lo + 1) * G - 1) // NCH                                 # the CTA holding chunk lo
            s_c = lo
            while s_c < first:
                if tidx < 128:
                    a = pbase + Int64((s_c - lo) * 512 + tidx * 4)
                    pv = ptx.ld_relaxed_gpu_f32(a)
                    while pv.bitcast(Int32) == Int32(-1):
                        pv = ptx.ld_relaxed_gpu_f32(a)
                    tot = tot + pv
                    ptx.st_b32(a, Int32(-1))                               # re-arm the slot
                c = c + 1
                s_c = (c * NCH) // G
            self.finish(rt, tot + v, M, tile, prm)

    @cute.jit
    def finish(self, rt: Int32, v: Float32, M: Int32, tile: Int32, prm):
        """Thread t < 128 holds the complete sum of fragment value t of row tile `rt`; scatter it to the
        [token][row] shared tile and hand it to the subclass epilogue."""
        tidx, _, _ = cute.arch.thread_idx()
        nthr = self.W * 32
        if tidx < 128:
            ln = tidx // 4
            r = tidx % 4
            row = ln // 4 + 8 * (r // 2)
            tok = 2 * (ln % 4) + (r % 2)
            ptx.sts_f32(tile + (tok * 17 + row) * 4, v)
        cute.arch.barrier(barrier_id=1, number_of_threads=nthr)
        self.epilogue(rt, M, tile, prm)

    # ------------------------------------------------------------------ default activation hooks
    @cute.jit
    def prefetch_own(self, i0: Int32, n: Int32, ctab: Int32, prm):
        """Producer lane, right after the first ring fill: L2 prefetch of this CTA's chunks i0 .. n - 1 (seq order)
        when they are not one contiguous range (dyn kernels)."""
        pass

    @cute.jit
    def stage_pre(self, prm):
        """Consumer threads (all threads for dyn kernels), BEFORE griddepcontrol.wait: load constants (weights such
        as norm gammas) into registers on prm."""
        pass

    @cute.jit
    def stage_dep(self, prm):
        """Consumer threads, right after griddepcontrol.wait and before the activation lands: issue the loads of small
        values the previous grid produced (e.g. a seam's rstd) so they overlap the activation copy."""
        pass

    @cute.jit
    def stage_meta(self, prm):
        """dyn kernels: copy the routing metadata into prm.xs (all threads; a barrier follows)."""
        pass

    @cute.jit
    def b_kt(self, rt: Int32, kc: Int32, prm) -> Int32:
        """Activation k-tile of the first k-tile of chunk kc of row tile rt."""
        return kc * self.CH

    @cute.jit
    def b_row(self, arow: Int32, bvalid, rt: Int32, kc: Int32, prm) -> Int32:
        """Shared address of this lane's B row (token g, column 2c) for the chunk, or -1 for a zero row."""
        return arow if bvalid else Int32(-1)

    @cute.jit
    def act_col0(self, prm) -> Int32:
        """Column of the shared activation row where k = 0 lives."""
        return Int32(0)

    @cute.jit
    def stage_fix(self, act: Int32, M: Int32, prm, red: Int32):
        """In-place transform of the staged rows (consumer threads, after the activation landed). `red` is shared
        scratch (W * 128 floats) free until the first flush."""
        pass

    @cute.jit
    def issue_rows(self, act: Int32, bar: Int32, M: Int32, src: Int64, ld_bytes: Int32,
                   row_bytes: cutlass.Constexpr[int], col0_bytes: Int32):
        """Producer lane: bulk-copy M rows (row_bytes each, source stride ld_bytes) into the shared activation."""
        ptx.mbar_arrive_expect_tx(bar, M * row_bytes)
        for m in cutlass.range(M, unroll=1):
            ptx.bulk_g2s(act + m * (self.KP * 2) + col0_bytes, src + Int64(m) * Int64(ld_bytes), Int32(row_bytes), bar)

    # ------------------------------------------------------------------ helpers for subclasses
    @cute.jit
    def tile_vals8(self, tile: Int32, tok: Int32, half: Int32):
        """Eight consecutive rows (8 * half .. + 7) of token `tok` from the shared [token][row] tile."""
        base = tile + (tok * 17 + half * 8) * 4
        vs = []
        for e in cutlass.range_constexpr(8):
            vs.append(ptx.lds_f32(base + 4 * e))
        return vs

    @cute.jit
    def push_bf16_tile(self, rt: Int32, M: Int32, tile: Int32, mc_slot: Int64, ld: cutlass.Constexpr[int]):
        """Row tile `rt` of every token row -> slot[me] of every rank's seam buffer (one multimem.st per 16 bytes;
        a -0.0 half becomes +0.0: -0.0 is the seam's not-yet-written sentinel)."""
        tidx, _, _ = cute.arch.thread_idx()
        if tidx < 2 * M:
            tok = tidx // 2
            half = tidx % 2
            vs = self.tile_vals8(tile, tok, half)
            w = []
            for e in cutlass.range_constexpr(4):
                w.append(ptx.no_neg_zero_bf16x2(ptx.pack_bf16x2(vs[2 * e], vs[2 * e + 1])))
            ptx.mc_st_v4(mc_slot + Int64(tok * ld + rt * 16 + half * 8) * 2, w[0], w[1], w[2], w[3])

    @cute.jit
    def store_bf16_tile(self, rt: Int32, M: Int32, tile: Int32, out: Int64, ld: Int32, col0: Int32):
        """out[tok, col0 + rt*16 + 0..15] = bf16(tile[tok]) for tok < M (16-byte stores, row stride `ld` elements)."""
        tidx, _, _ = cute.arch.thread_idx()
        if tidx < 2 * M:
            tok = tidx // 2
            half = tidx % 2
            vs = self.tile_vals8(tile, tok, half)
            w = []
            for e in cutlass.range_constexpr(4):
                w.append(ptx.pack_bf16x2(vs[2 * e], vs[2 * e + 1]))
            ptx.st_v4(out + Int64(tok * ld + col0 + rt * 16 + half * 8) * 2, w[0], w[1], w[2], w[3])
