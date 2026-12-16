"""The top-2048 selection of every row, as physical KV slots (SGLang's format), without co-residency.

Keys are the score pass's order-preserving 32-bit scores (keys[row, pos], valid pos < len = position + 1); the score
pass also left each row's level-0 histogram of key >> 20 and its coarse histogram (key >> 26) in the row's selection
state. Two launches:

CollectKernel  one 16-warp CTA per SM over cost-weighted contiguous ranges of the long rows' (len > 2048) 512-key
               slices: per row the cut bin b0 (from the two histograms), per slice the keys above b0 (emitted, as
               slots = page id * 64 + pos % 64) and in b0 (candidates (key, slot)), staged per warp in shared memory and
               reserved in the row's output / candidate ranges by ONE 64-bit atomic per flush (bulk-copy key ring).
FinishKernel   one CTA per row. A row of <= 2048 keys writes every slot of its prefix in order, then -1. A row of
               <= SHORT keys lists its level-0 cut bin's keys in shared memory (one pass over its keys, emitting those
               above). A long row uses the collect's candidate list. The remaining entries are selected from the list
               by three radix levels over key bits 19..12, 11..4, 3..0 (each emits the candidates above its cut bin),
               then the first `need` exact ties -- runtime loops over the list. More candidates than the global list
               holds take a re-scan of the row's keys (correct for any distribution).
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from .idx_common import WARP, l2_prefetch
from .idx_front import STATE_STRIDE, ST_BASE, ST_OUT, ST_B0, ST_COARSE

TOPK = 2048
LPK = 16                      # keys per lane per warp step
CAPC = 65536                  # candidate list capacity per row ((key, slot) pairs)
MAXM = 256                    # rows per call the prologue supports (8 per lane)
SHORT = 20 * 512              # short-row mode: rows of at most SHORT keys are selected by the finish from their keys
LCAP = 12 * 1024              # long rows' candidate lists of at most LCAP pairs are staged in the finish's shared memory
                              # (96 KB: two finish CTAs per SM -- 240 rows in one wave)
U = cutlass.Uint32
# the radix levels below the level-0 cut (key >> 20) over the full 32-bit score keys: (shift, bins) of bits 19..12,
# 11..4, 3..0 -- exact: only keys with equal 32-bit keys (equal FP32 scores) tie
LEVELS = ((12, 256), (4, 256), (0, 16))
H_OFF = (0, 256, 512)                 # each level's histogram in h
H_TOT = 528
IKET = False


@cute.jit
def _push(name: cutlass.Constexpr[str]):
    if cutlass.const_expr(IKET):
        cute.experimental.iket.range_push(name)


@cute.jit
def _pop():
    if cutlass.const_expr(IKET):
        cute.experimental.iket.range_pop()


@cute.jit
def warp_incl(v: Int32, lane: Int32) -> Int32:
    x = v
    for k in cutlass.range_constexpr(5):
        y = cute.arch.shuffle_sync_up(x, offset=1 << k, mask=-1, mask_and_clamp=0)
        if lane >= (1 << k):
            x = x + y
    return x


class _Rows:
    """Row geometry shared by both kernels: request b = r // n, len = seq_lens[b] + r % n + 1."""

    def __init__(self, n: int, threads: int):
        self.n, self.THREADS, self.WARPS = n, threads, threads // WARP

    @cute.jit
    def row_len(self, r: Int32, seq_lens: cute.Tensor) -> Int32:
        b = r // self.n
        return seq_lens[b] + (r - b * self.n) + 1

    @cute.jit
    def cut64(self, state: cute.Tensor, base: Int32, need: Int32, lane: Int32):
        """(bin, count above it): the bin of state[base : base + 64] where the descending cumulative count reaches
        need (1 <= need <= the total). Lane l holds bins 63 - 2 l and 62 - 2 l."""
        pv = cute.make_rmem_tensor((2,), Int32)
        cute.autovec_copy(cute.make_tensor((state.iterator + (base + 62 - 2 * lane)).align(8), cute.make_layout((2,))), pv)
        hi = pv[1]
        v = pv[0] + hi
        incl = warp_incl(v, lane)
        ex = incl - v
        mask = cute.arch.vote_ballot_sync((ex < need) & (incl >= need))
        src = Int32(31) - cute.arch.clz(mask).to(Int32)
        upper = ex + hi >= need
        bn = (Int32(63) - 2 * lane) if upper else (Int32(62) - 2 * lane)
        ab = ex if upper else ex + hi
        return cute.arch.shuffle_sync(bn, src), cute.arch.shuffle_sync(ab, src)

    @cute.jit
    def cut0(self, state: cute.Tensor, r: Int32, lane: Int32) -> Int32:
        """Row r's level-0 cut bin: where the descending cumulative count of its key >> 20 histogram reaches TOPK."""
        sb = r * STATE_STRIDE
        cb, above = self.cut64(state, sb + ST_COARSE, Int32(TOPK), lane)
        fb, _ = self.cut64(state, sb + cb * 64, Int32(TOPK) - above, lane)
        return cb * 64 + fb

    @cute.jit
    def cut0a(self, state: cute.Tensor, r: Int32, lane: Int32):
        """(row r's level-0 cut bin, the count of keys above it)."""
        sb = r * STATE_STRIDE
        cb, a1 = self.cut64(state, sb + ST_COARSE, Int32(TOPK), lane)
        fb, a2 = self.cut64(state, sb + cb * 64, Int32(TOPK) - a1, lane)
        return cb * 64 + fb, a1 + a2


CP_BULK_G2S = ("{ .reg .u64 g; cvta.to.global.u64 g, {$r1}; "
               "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [g], {$r2}, [{$r3}]; }")

@cute.jit
def bulk_g2s(dst_smem: cute.Pointer, src_gmem: cute.Pointer, nbytes: Int32, mbar: cute.Pointer):
    cute.arch.inline_ptx(CP_BULK_G2S, read_only_args=[dst_smem.toint(), src_gmem.toint(), nbytes, mbar.toint()])


class CollectKernel(_Rows):
    """Level-0 collect over the long rows' (len > 2048) 512-key slices, one 16-warp CTA per SM.

    The slices are weighted by their expected cost (short rows' slices are dense in hits: weight up to 4); CTA c takes
    the weight range [c W / G, (c + 1) W / G), each warp a contiguous sub-range. Prologue: warp 0 builds the weighted row
    table in shared memory (inputs only, before the PDL wait); then every warp starts its 3-deep ring of 2 KB bulk
    copies (keys -> shared memory, one mbarrier per slot) while the warps compute the cut bins b0 of the CTA's rows
    (two 64-bin warp scans: the coarse histogram, then the 64 level-0 bins of the coarse cut bin).
    Per slice, lane l holds keys 128 v + 4 l + j: bitmasks of the keys above b0 (emitted) and in b0 (candidates), then
    the hits go into the warp's shared staging buffers (positions | (key, pos)); a buffer that would overflow, a row
    change and the end flush them: ONE 64-bit atomic reserves both row ranges (the page ids of the emitted positions are
    gathered meanwhile), and the entries are copied out coalesced."""
    THREADS = 512
    SL = WARP * LPK            # 512 keys per slice
    S = 3                      # bulk-copy ring slots per warp
    ECAP = 512                 # staged emitted positions per warp
    CCAP = 512                 # staged candidates per warp

    def __init__(self, n: int, G: int, pf_bytes=(0, 0), short: bool = False, S: int = 3, diag: int = 0):
        super().__init__(n, self.THREADS)
        self.diag = diag                                   # DIAGNOSTIC (wrong output): 1 no classification, 2 no copies
        self.G = G
        self.S = S                                         # bulk-copy ring slots per warp
        self.LMIN = SHORT if short else TOPK              # rows of at most LMIN keys are not collected
        # pf_bytes: fire-and-forget L2 prefetch of the first pf_bytes[k] bytes of P_k (the later O / w_vc GEMMs'
        # weights) by every CTA's last warp before the PDL wait -- for small widths, where HBM idles through the
        # score pass and the select (the 64 KB chunks spread over all G CTAs: chunk j -> CTA j % G)
        self.pf_bytes = tuple(pf_bytes)

    @cute.jit
    def __call__(self, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor, seq_lens: cute.Tensor, bt: cute.Tensor,
                 sel: cute.Tensor, M: Int32, W: Int32, stream):
        self.kernel(keys, state, cand, seq_lens, bt, sel, sel, sel, M, W).launch(
            grid=[self.G, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.jit
    def call_pf(self, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor, seq_lens: cute.Tensor, bt: cute.Tensor,
                sel: cute.Tensor, P0: cute.Tensor, P1: cute.Tensor, M: Int32, W: Int32, stream):
        self.kernel(keys, state, cand, seq_lens, bt, sel, P0, P1, M, W).launch(
            grid=[self.G, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.jit
    def row_items(self, L: Int32) -> Int32:
        """512-key slices of a row the collect processes (short-row mode: rows of <= SHORT keys are the finish's)."""
        return Int32(0) if L <= self.LMIN else (L + self.SL - 1) // self.SL

    @cute.jit
    def row_weight(self, L: Int32) -> Int32:
        x = cute.math.exp2(Float32(-0.59) * cute.math.log2(L.to(Float32))) * Float32(2720.0)
        xi = x.to(Int32)
        return Int32(4) + (xi if xi < 28 else Int32(28))

    @cute.jit
    def row_at(self, w: Int32, wpre: cute.Tensor, M: Int32, lane: Int32) -> Int32:
        """The row whose weight range [wpre[r], wpre[r + 1]) holds w (0 <= w < total weight)."""
        r = Int32(0)
        for k in cutlass.range_constexpr(MAXM // WARP):
            rr = k * WARP + lane
            hit = False
            if rr < M:
                hit = (wpre[rr] <= w) & (wpre[rr + 1] > w)
            mask = cute.arch.vote_ballot_sync(hit)
            if mask != 0:
                r = Int32(k * WARP + 31) - cute.arch.clz(mask).to(Int32)
        return r

    @cute.jit
    def adv(self, r: Int32, q: Int32, wpre: cute.Tensor, lens: cute.Tensor, M: Int32):
        """The slice after (r, q): the next one of row r, else slice 0 of the next row that has slices."""
        q = q + 1
        if q >= self.row_items(lens[r]):
            q = Int32(0)
            r = r + 1
            while (r < M) & (wpre[r + 1] == wpre[r]):
                r = r + 1
        return r, q

    @cute.jit
    def ptr_load(self, r: Int32, wpre: cute.Tensor, lens: cute.Tensor, wrow: cute.Tensor, M: Int32):
        """Row r's (slices, start weight, weight per slice), cached in registers by a slice pointer; a row past the
        last one gets no slices and the start weight INT_MAX."""
        ni = Int32(0)
        ws = Int32(0x7FFFFFFF)
        wr = Int32(0)
        if r < M:
            ni = self.row_items(lens[r])
            ws = wpre[r]
            wr = wrow[r]
        return ni, ws, wr

    @cute.jit
    def ptr_adv(self, r: Int32, q: Int32, ni: Int32, ws: Int32, wr: Int32, wpre: cute.Tensor, lens: cute.Tensor,
                wrow: cute.Tensor, M: Int32):
        """adv() on a register-cached pointer (r, q | ni, ws, wr): shared-memory reads only at a row change."""
        q = q + 1
        if q >= ni:
            q = Int32(0)
            r = r + 1
            while (r < M) & (wpre[r + 1] == wpre[r]):
                r = r + 1
            ni, ws, wr = self.ptr_load(r, wpre, lens, wrow, M)
        return r, q, ni, ws, wr

    @cute.jit
    def sstart(self, r: Int32, q: Int32, wpre: cute.Tensor, wrow: cute.Tensor, M: Int32) -> Int32:
        """Start weight of slice (r, q) (INT_MAX past the last row)."""
        s = Int32(0x7FFFFFFF)
        if r < M:
            s = wpre[r] + q * wrow[r]
        return s

    @cute.jit
    def issue(self, r: Int32, q: Int32, slot: Int32, ring: cute.Tensor, mbar: cute.Pointer, keys: cute.Tensor, KS: Int32,
              warp: Int32, lane: Int32):
        """Bulk copy of slice (r, q)'s keys (the row buffer is KS long) into this warp's ring slot."""
        if (lane == 0) & cutlass.const_expr(not (self.diag & 2)):
            nk = KS - q * self.SL
            nk = nk if nk < self.SL else Int32(self.SL)
            cute.arch.mbarrier_arrive_and_expect_tx(mbar + slot, nk * 4)
            bulk_g2s(ring.iterator + (warp * self.S + slot) * self.SL, keys.iterator + (r * KS + q * self.SL), nk * 4,
                     mbar + slot)

    @cute.jit
    def flush(self, r: Int32, be: Int32, bc: Int32, ebuf: cute.Tensor, cbuf: cute.Tensor, state: cute.Tensor,
              cand: cute.Tensor, bt: cute.Tensor, sel: cute.Tensor, W: Int32, warp: Int32, lane: Int32):
        """Reserve row r's output / candidate ranges for the staged entries (one 64-bit atomic) and copy them out as
        slots (emitted: the slot; candidates: (key, slot)); the page-id gathers of a batch (8 + 8 entries per lane)
        are all issued before the reservation's result is used."""
        _push("c_flush")
        FL = 8
        b = r // self.n
        base = Int64(0)
        if lane == 0:
            add = (Int64(bc) << 32) | Int64(be)
            cptr = cute.recast_ptr(state.iterator + (r * STATE_STRIDE + ST_BASE + ST_OUT), dtype=Int64)
            base = cute.arch.atomic_add(cptr, add, sem="relaxed", scope="gpu")
        eb = warp * self.ECAP
        cb = warp * self.CCAP
        nmax = be if be > bc else bc
        for jb in cutlass.range(0, nmax, FL * WARP):
            pv = cute.make_rmem_tensor((FL,), Int32)
            sv = cute.make_rmem_tensor((FL,), Int32)
            kc = cute.make_rmem_tensor((FL,), Int32)
            pc = cute.make_rmem_tensor((FL,), Int32)
            sc = cute.make_rmem_tensor((FL,), Int32)
            for u in cutlass.range_constexpr(FL):
                j = jb + u * WARP + lane
                x = ebuf[eb + (j if j < be else Int32(0))]
                pv[u] = x if j < be else Int32(0)
                y = cbuf[cb + (j if j < bc else Int32(0))]
                kc[u] = (y & Int64(0xFFFFFFFF)).to(Int32)
                pc[u] = (y >> 32).to(Int32) if j < bc else Int32(0)
            for u in cutlass.range_constexpr(FL):
                sv[u] = bt[b * W + (pv[u] >> 6)]
                sc[u] = bt[b * W + (pc[u] >> 6)]
            lo = cute.arch.shuffle_sync((base & Int64(0xFFFFFFFF)).to(Int32), 0)
            hi = cute.arch.shuffle_sync((base >> 32).to(Int32), 0)
            for u in cutlass.range_constexpr(FL):
                j = jb + u * WARP + lane
                if j < be:
                    sel[r * TOPK + lo + j] = sv[u] * 64 + (pv[u] & 63)
                if (j < bc) & (hi + j < CAPC):
                    cp = cute.recast_ptr((cand.iterator + (r * CAPC + hi + j) * 2).align(8), dtype=Int64)
                    cute.make_tensor(cp, cute.make_layout((1,)))[0] = ((Int64(sc[u] * 64 + (pc[u] & 63)) << 32)
                                                                       | (Int64(kc[u]) & Int64(0xFFFFFFFF)))
        cute.arch.sync_warp()
        _pop()

    @cute.kernel
    def kernel(self, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor, seq_lens: cute.Tensor, bt: cute.Tensor,
               sel: cute.Tensor, P0: cute.Tensor, P1: cute.Tensor, M: Int32, W: Int32):
        c, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        KS = W * 64
        S, SL, NWP = self.S, self.SL, self.WARPS
        if cutlass.const_expr(self.pf_bytes[0] > 0 or self.pf_bytes[1] > 0):
            if warp == NWP - 1:
                if cutlass.const_expr(self.pf_bytes[0] > 0):
                    l2_prefetch(P0, self.pf_bytes[0], lane * self.G + c, self.G * WARP)
                if cutlass.const_expr(self.pf_bytes[1] > 0):
                    l2_prefetch(P1, self.pf_bytes[1], lane * self.G + c, self.G * WARP)

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[Int64, NWP * S]
            wpre: cute.struct.Align[cute.struct.MemRange[Int32, MAXM + 4], 16]
            lens: cute.struct.Align[cute.struct.MemRange[Int32, MAXM], 16]
            wrow: cute.struct.Align[cute.struct.MemRange[Int32, MAXM], 16]
            b0s: cute.struct.Align[cute.struct.MemRange[Int32, MAXM], 16]
            ring: cute.struct.Align[cute.struct.MemRange[Int32, NWP * S * SL], 128]
            ebuf: cute.struct.Align[cute.struct.MemRange[Int32, NWP * self.ECAP], 16]
            cbuf: cute.struct.Align[cute.struct.MemRange[Int64, NWP * self.CCAP], 16]

        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        mbar = st.mbar.data_ptr() + warp * S
        wpre = st.wpre.get_tensor(cute.make_layout((MAXM + 4,)))
        lens = st.lens.get_tensor(cute.make_layout((MAXM,)))
        wrow = st.wrow.get_tensor(cute.make_layout((MAXM,)))
        b0s = st.b0s.get_tensor(cute.make_layout((MAXM,)))
        ring = st.ring.get_tensor(cute.make_layout((NWP * S * SL,)))
        ebuf = st.ebuf.get_tensor(cute.make_layout((NWP * self.ECAP,)))
        cbuf = st.cbuf.get_tensor(cute.make_layout((NWP * self.CCAP,)))
        _push("c_prologue")
        if lane == 0:
            for s in cutlass.range_constexpr(S):
                cute.arch.mbarrier_init(mbar + s, 1)
            cute.arch.mbarrier_init_fence()
        # ---- weighted row table (inputs only: before the PDL wait); every row length loaded first (8 independent
        # loads per lane: one latency, not one per step of the scan)
        if warp == 0:
            Ls = cute.make_rmem_tensor((MAXM // WARP,), Int32)
            for k in cutlass.range_constexpr(MAXM // WARP):
                rr = k * WARP + lane
                Ls[k] = self.row_len(rr if rr < M else Int32(0), seq_lens)
            run = Int32(0)
            for k in cutlass.range_constexpr(MAXM // WARP):
                rr = k * WARP + lane
                L = Int32(0)
                wv = Int32(0)
                wr = Int32(0)
                if rr < M:
                    L = Ls[k]
                    wr = self.row_weight(L)
                    wv = self.row_items(L) * wr
                inc = warp_incl(wv, lane)
                if rr < M:
                    wpre[rr] = run + inc - wv
                    lens[rr] = L
                    wrow[rr] = wr
                run = run + cute.arch.shuffle_sync(inc, WARP - 1)
            if lane == 0:
                wpre[M] = run
        cute.arch.barrier()
        Wt = wpre[M]
        NW = self.G * NWP
        gw = c * NWP + warp
        w0 = ((Int64(gw) * Int64(Wt)) // Int64(NW)).to(Int32)
        w1 = ((Int64(gw + 1) * Int64(Wt)) // Int64(NW)).to(Int32)
        cw0 = ((Int64(c) * Int64(Wt)) // Int64(self.G)).to(Int32)
        cw1 = ((Int64(c + 1) * Int64(Wt)) // Int64(self.G)).to(Int32)
        # this warp's first slice: the first one whose start weight is >= w0
        rp = Int32(0)
        qp = Int32(0)
        if w1 > w0:
            rp = self.row_at(w0, wpre, M, lane)
            wr = wrow[rp]
            qp = (w0 - wpre[rp] + wr - 1) // wr
            if qp >= self.row_items(lens[rp]):
                rp, qp = self.adv(rp, qp - 1, wpre, lens, M)
        valid_p = (w1 > w0) & (self.sstart(rp, qp, wpre, wrow, M) < w1)
        _pop()
        _push("c_wait")
        cute.arch.griddepcontrol_wait()
        _pop()
        cute.arch.griddepcontrol_launch_dependents()
        # ---- the ring's first copies, then the cut bins of the CTA's rows (warp-parallel); both slice pointers keep
        # their row's geometry in registers (shared-memory reads only at row changes)
        ri = rp
        qi = qp
        nii, wsi, wri = self.ptr_load(ri, wpre, lens, wrow, M)
        valid_i = valid_p
        for s in cutlass.range_constexpr(S):
            if valid_i:
                self.issue(ri, qi, Int32(s), ring, mbar, keys, KS, warp, lane)
                ri, qi, nii, wsi, wri = self.ptr_adv(ri, qi, nii, wsi, wri, wpre, lens, wrow, M)
                valid_i = wsi + qi * wri < w1
        _push("c_cut")
        if cw1 > cw0:
            ra = self.row_at(cw0, wpre, M, lane)
            rb = self.row_at(cw1 - 1, wpre, M, lane)
            for j in cutlass.range(ra + warp, rb + 1, NWP):
                if wpre[j + 1] > wpre[j]:
                    bv = self.cut0(state, j, lane)
                    if lane == 0:
                        b0s[j] = bv
        cute.arch.barrier()
        _pop()
        if valid_p:
            nip, wsp, wrp = self.ptr_load(rp, wpre, lens, wrow, M)
            cur = rp
            b0 = b0s[rp]
            L = lens[rp]
            lo_t = (b0.bitcast(U) << U(20))
            hi_t = lo_t | U(0xFFFFF)
            be = Int32(0)
            bc = Int32(0)
            it = Int32(0)
            kv = cute.make_rmem_tensor((LPK,), Int32)
            while valid_p:
                slot = it % S
                if cutlass.const_expr(not (self.diag & 2)):
                    cute.arch.mbarrier_wait(mbar + slot, (it // S) & 1)
                _push("c_step")
                sb = (warp * S + slot) * SL
                for v in cutlass.range_constexpr(4):
                    cute.autovec_copy(cute.make_tensor((ring.iterator + (sb + 128 * v + 4 * lane)).align(16),
                                                       cute.make_layout((4,))),
                                      cute.make_tensor(kv.iterator + 4 * v, cute.make_layout((4,))))
                p0 = qp * SL
                if cutlass.const_expr(self.diag & 1):
                    kv.fill(0)
                me = Int32(0)
                mg = Int32(0)
                for i in cutlass.range_constexpr(LPK):
                    k = kv[i].bitcast(U)
                    if k > hi_t:
                        me = me | Int32(1 << i)
                    if k >= lo_t:
                        mg = mg | Int32(1 << i)
                if p0 + SL > L:
                    # the row's last slice: positions p0 + 128 v + 4 l + j >= L are not keys of this row
                    lim = L - p0 - 4 * lane
                    vm = Int32(0)
                    for v in cutlass.range_constexpr(4):
                        cnt = lim - 128 * v
                        cnt = cnt if cnt < 4 else Int32(4)
                        cnt = cnt if cnt > 0 else Int32(0)
                        vm = vm | (((Int32(1) << cnt) - 1) << (4 * v))
                    me = me & vm
                    mg = mg & vm
                mc = mg & ~me
                pk = cute.arch.popc(me) + (cute.arch.popc(mc) << 16)
                tot = cute.arch.warp_redux_sync(pk, "add")
                if tot != 0:
                    te = tot & 0xFFFF
                    tc = tot >> 16
                    if (be + te > self.ECAP) | (bc + tc > self.CCAP):
                        self.flush(cur, be, bc, ebuf, cbuf, state, cand, bt, sel, W, warp, lane)
                        be = Int32(0)
                        bc = Int32(0)
                    pre = warp_incl(pk, lane) - pk
                    oe = warp * self.ECAP + be + (pre & 0xFFFF)
                    oc = warp * self.CCAP + bc + (pre >> 16)
                    pl = p0 + 4 * lane
                    m = me
                    while m != 0:
                        i = Int32(31) - cute.arch.clz(m).to(Int32)
                        m = m ^ (Int32(1) << i)
                        ebuf[oe] = pl + 128 * (i >> 2) + (i & 3)
                        oe = oe + 1
                    m = mc
                    while m != 0:
                        i = Int32(31) - cute.arch.clz(m).to(Int32)
                        m = m ^ (Int32(1) << i)
                        wo = 128 * (i >> 2) + (i & 3)
                        kk = ring[sb + 4 * lane + wo]
                        cbuf[oc] = (Int64(pl + wo) << 32) | (Int64(kk) & Int64(0xFFFFFFFF))
                        oc = oc + 1
                    be = be + te
                    bc = bc + tc
                if (qp == 0) & (lane == 0):
                    state[rp * STATE_STRIDE + ST_BASE + ST_B0] = b0           # for the finish's re-scan path
                _pop()
                cute.arch.sync_warp()
                # refill this slot, advance
                if valid_i:
                    self.issue(ri, qi, slot, ring, mbar, keys, KS, warp, lane)
                    ri, qi, nii, wsi, wri = self.ptr_adv(ri, qi, nii, wsi, wri, wpre, lens, wrow, M)
                    valid_i = wsi + qi * wri < w1
                rp, qp, nip, wsp, wrp = self.ptr_adv(rp, qp, nip, wsp, wrp, wpre, lens, wrow, M)
                valid_p = wsp + qp * wrp < w1
                if valid_p & (rp != cur):
                    if be + bc > 0:
                        self.flush(cur, be, bc, ebuf, cbuf, state, cand, bt, sel, W, warp, lane)
                    be = Int32(0)
                    bc = Int32(0)
                    cur = rp
                    b0 = b0s[rp]
                    L = lens[rp]
                    lo_t = (b0.bitcast(U) << U(20))
                    hi_t = lo_t | U(0xFFFFF)
                it = it + 1
            if be + bc > 0:
                self.flush(cur, be, bc, ebuf, cbuf, state, cand, bt, sel, W, warp, lane)


class FinishKernel(_Rows):
    THREADS = 512

    def __init__(self, n: int, short: bool = False, alone: bool = False, kc=None):
        super().__init__(n, self.THREADS)
        # kc: a gemm.GemmSwapAB (fp8_mla, b_prewait, epi_chunk) run as extra CTAs of this launch (block index >= M):
        # the w_kc absorption, whose inputs are >= 2 grids back, on the SMs the rows leave free (call_kc)
        self.kc = kc
        # short-row mode (for batches without long rows): rows of TOPK < L <= SHORT are selected here, from their keys,
        # before the PDL wait (everything they need is two grids back); the collect skips them
        self.LMIN = SHORT if short else TOPK
        # alone: no collect launch at all (every row is short: W * 64 <= SHORT); the score pass is then the direct
        # predecessor, so the keys may only be read after the PDL wait
        self.ALONE = bool(alone)

    @cute.jit
    def __call__(self, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor, seq_lens: cute.Tensor, bt: cute.Tensor,
                 sel: cute.Tensor, M: Int32, W: Int32, stream):
        self.kernel(keys, state, cand, seq_lens, bt, sel, M, W).launch(
            grid=[M, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.jit
    def call_kc(self, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor, seq_lens: cute.Tensor, bt: cute.Tensor,
                sel: cute.Tensor, Wk: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, M: Int32, W: Int32, stream):
        g = self.kc
        tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b = g.setup(Wk, X, M)
        self.kernel_kc(keys, state, cand, seq_lens, bt, sel, M, W, Y, tiled_mma, sA_layout, sB_layout, tma_atom_a,
                       tma_tensor_a, tma_atom_b, tma_tensor_b).launch(
            grid=[M + g.ntiles, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel_kc(self, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor, seq_lens: cute.Tensor,
                  bt: cute.Tensor, sel: cute.Tensor, M: Int32, W: Int32, Y: cute.Tensor, tiled_mma: cute.TiledMma,
                  sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout, tma_atom_a: cute.CopyAtom,
                  mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        r, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if r >= M:
            self.kc.body(Y, Y, Y, M, tiled_mma, sA_layout, sB_layout, tma_atom_a, mA_tma, tma_atom_b, mB_tma, tid,
                         r - M, Int32(0), warp, (Y, Y, Y, Y, Y, Y))
        else:
            self.rows(keys, state, cand, seq_lens, bt, sel, M, W)

    @cute.kernel
    def kernel(self, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor, seq_lens: cute.Tensor, bt: cute.Tensor,
               sel: cute.Tensor, M: Int32, W: Int32):
        self.rows(keys, state, cand, seq_lens, bt, sel, M, W)

    @cute.jit
    def rows(self, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor, seq_lens: cute.Tensor, bt: cute.Tensor,
             sel: cute.Tensor, M: Int32, W: Int32):
        tid, _, _ = cute.arch.thread_idx()
        r, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        KS = W * 64
        smem = cutlass.utils.SmemAllocator()
        res = smem.allocate_tensor(Int32, cute.make_layout((32,)), byte_alignment=16)
        h = smem.allocate_tensor(Int32, cute.make_layout((H_TOT,)), byte_alignment=16)
        pg = smem.allocate_tensor(Int32, cute.make_layout((SHORT // 64,)), byte_alignment=16)   # short rows' page ids
        # the cut-bin list ((key, slot) pairs): a short row's (<= SHORT keys: 80 KB) or a long row's staged candidate
        # list (<= LCAP pairs: 96 KB); either way two CTAs per SM (one wave of rows)
        lst = smem.allocate_tensor(Int32, cute.make_layout((2 * SHORT if self.ALONE else 2 * LCAP,)), byte_alignment=16)
        L = self.row_len(r, seq_lens)
        b = r // self.n
        # the next grid (the w_kc GEMM, b_prewait: all of it runs before its own PDL wait) may launch at once, onto
        # the SMs the rows leave idle -- it reads nothing this grid writes, and it completes only after this grid
        cute.arch.griddepcontrol_launch_dependents()
        if L <= self.LMIN:
            # everything a short row needs (its keys and level-0 histograms: the score pass, two grids back; the
            # block table: an input) is visible before the PDL wait: select it while the collect runs, then wait
            # (the grid still completes after the collect)
            if cutlass.const_expr(self.ALONE):
                cute.arch.griddepcontrol_wait()
            if L <= TOPK:
                for jj in cutlass.range_constexpr(TOPK // self.THREADS):
                    j = jj * self.THREADS + tid
                    v = Int32(-1)
                    if j < L:
                        v = bt[b * W + (j >> 6)] * 64 + (j & 63)
                    sel[r * TOPK + j] = v
            else:
                self.finish_short(r, b, L, keys, state, bt, sel, W, KS, res, h, pg, lst, tid, lane, warp)
            _push("f_wait")
            cute.arch.griddepcontrol_wait()
            _pop()
        else:
            _push("f_wait")
            cute.arch.griddepcontrol_wait()
            _pop()
            self.finish(r, b, L, keys, state, cand, bt, sel, W, KS, res, h, lst, tid, lane, warp)

    @cute.jit
    def wcut(self, h: cute.Tensor, base: Int32, nb: cutlass.Constexpr[int], need: Int32, lane: Int32):
        """ONE warp: the bin of h[base : base + nb] (nb <= 32) where the descending cumulative count reaches need
        (1 <= need <= the total): (bin, count above it). Lane l holds bin nb - 1 - l; a warp scan + ballot finds it."""
        c = Int32(0)
        if lane < nb:
            c = h[base + nb - 1 - lane]
        incl = warp_incl(c, lane)
        ex = incl - c
        mask = cute.arch.vote_ballot_sync((ex < need) & (incl >= need))
        src = Int32(31) - cute.arch.clz(mask).to(Int32)
        src = src if src >= 0 else Int32(0)
        return Int32(nb - 1) - src, cute.arch.shuffle_sync(ex, src)

    @cute.jit
    def finish(self, r: Int32, b: Int32, L: Int32, keys: cute.Tensor, state: cute.Tensor, cand: cute.Tensor,
               bt: cute.Tensor, sel: cute.Tensor, W: Int32, KS: Int32, res: cute.Tensor, h: cute.Tensor,
               lst: cute.Tensor, tid: Int32, lane: Int32, warp: Int32):
        """A long row: the collect emitted nout entries and listed the keys of the level-0 cut bin b0 (ncand of them,
        (key, slot) pairs) -- the radix levels over that list (or, past its capacity, over the row's keys filtered to
        bin b0)."""
        _push("f_setup")
        sbase = r * STATE_STRIDE + ST_BASE
        cv2 = cute.make_rmem_tensor((2,), Int32)
        cute.autovec_copy(cute.make_tensor((state.iterator + (sbase + ST_OUT)).align(8), cute.make_layout((2,))), cv2)
        nout = cv2[0]
        ncand = cv2[1]
        b0 = state[sbase + ST_B0]
        need = Int32(TOPK) - nout
        for i in cutlass.range(tid, H_TOT, self.THREADS):
            h[i] = 0
        if tid == 0:
            res[12] = 0
            res[14] = nout
        cute.arch.barrier()
        _pop()
        if ncand <= LCAP:
            # the list into shared memory once (every level pass reads it again: global latency per pass otherwise)
            for e in cutlass.range(tid, ncand, self.THREADS):
                pv = cute.make_rmem_tensor((2,), Int32)
                cute.autovec_copy(cute.make_tensor((cand.iterator + (r * CAPC + e) * 2).align(8),
                                                   cute.make_layout((2,))), pv)
                cute.autovec_copy(pv, cute.make_tensor((lst.iterator + 2 * e).align(8), cute.make_layout((2,))))
            cute.arch.barrier()
            self.levels(0, lst, Int32(0), ncand, r, b, b0, W, KS, keys, bt, h, need, sel, res, h, tid, lane, warp)
        elif ncand <= CAPC:
            self.levels(1, cand, r * CAPC, ncand, r, b, b0, W, KS, keys, bt, h, need, sel, res, h, tid, lane, warp)
        else:
            self.levels(2, keys, r * KS, L, r, b, b0, W, KS, keys, bt, h, need, sel, res, h, tid, lane, warp)

    @cute.jit
    def finish_short(self, r: Int32, b: Int32, L: Int32, keys: cute.Tensor, state: cute.Tensor, bt: cute.Tensor,
                     sel: cute.Tensor, W: Int32, KS: Int32, res: cute.Tensor, h: cute.Tensor, pg: cute.Tensor,
                     lst: cute.Tensor, tid: Int32, lane: Int32, warp: Int32):
        """A row of TOPK < L <= SHORT keys, from its keys: warp 0 finds the level-0 cut bin b0 from the score pass's
        histograms; one pass over the keys emits those above b0 and lists those in b0 ((key, slot) pairs in shared
        memory, lst); the radix levels then run over the list."""
        _push("f_short")
        npg = (L + 63) // 64
        if tid < npg:
            pg[tid] = bt[b * W + tid]
        for i in cutlass.range(tid, H_TOT, self.THREADS):
            h[i] = 0
        if warp == 0:
            b0w, a0w = self.cut0a(state, r, lane)
            if lane == 0:
                res[6] = b0w
                res[7] = a0w
                res[12] = 0
                res[13] = 0
                res[14] = 0
        cute.arch.barrier()
        b0 = res[6]
        need = Int32(TOPK) - res[7]
        lt = cute.arch.lanemask_lt().bitcast(Int32)
        for e0 in cutlass.range(0, L, self.THREADS * 4):
            kv = cute.make_rmem_tensor((4,), Int32)
            for u in cutlass.range_constexpr(4):
                e = e0 + u * self.THREADS + tid
                kv[u] = keys[r * KS + (e if e < L else Int32(0))]
            for u in cutlass.range_constexpr(4):
                e = e0 + u * self.THREADS + tid
                ok = e < L
                hb = (kv[u].bitcast(U) >> U(20)).bitcast(Int32)
                slot = pg[(e if ok else Int32(0)) >> 6] * 64 + (e & 63)
                self.append1(r, ok & (hb > b0), slot, sel, res, lane, lt)
                # the cut bin's keys into the list (warp-aggregated reservation on res[13])
                isc = ok & (hb == b0)
                cb = cute.arch.vote_ballot_sync(isc)
                if cb != 0:
                    lead = Int32(31) - cute.arch.clz(cb).to(Int32)
                    cbase = Int32(0)
                    if lane == lead:
                        cbase = cute.arch.atomic_add(res.iterator + 13, cute.arch.popc(cb).to(Int32), sem="relaxed",
                                                     scope="cta")
                    cbase = cute.arch.shuffle_sync(cbase, lead)
                    if isc:
                        o = cbase + cute.arch.popc(cb & lt).to(Int32)
                        lst[2 * o] = kv[u]
                        lst[2 * o + 1] = slot
        cute.arch.barrier()
        n = res[13]
        _pop()
        self.levels(0, lst, Int32(0), n, r, b, b0, W, KS, keys, bt, pg, need, sel, res, h, tid, lane, warp)

    @cute.jit
    def get(self, mode: cutlass.Constexpr[int], src: cute.Tensor, base: Int32, e: Int32, b: Int32, b0: Int32,
            W: Int32, bt: cute.Tensor, pg: cute.Tensor):
        """List entry e as (key, slot); slot -1: not a candidate. mode 0: the shared list, 1: the global candidate
        list (pairs from base), 2: the row's keys from base, filtered to the level-0 cut bin b0."""
        k = Int32(0)
        sl = Int32(-1)
        if cutlass.const_expr(mode == 0):
            k = src[2 * e]
            sl = src[2 * e + 1]
        elif cutlass.const_expr(mode == 1):
            pv = cute.make_rmem_tensor((2,), Int32)
            cute.autovec_copy(cute.make_tensor((src.iterator + (base + e) * 2).align(8), cute.make_layout((2,))), pv)
            k = pv[0]
            sl = pv[1]
        else:
            k = src[base + e]
            if (k.bitcast(U) >> U(20)).bitcast(Int32) == b0:
                sl = bt[b * W + (e >> 6)] * 64 + (e & 63)
        return k, sl

    @cute.jit
    def levels(self, mode: cutlass.Constexpr[int], src: cute.Tensor, base: Int32, n: Int32, r: Int32, b: Int32,
               b0: Int32, W: Int32, KS: Int32, keys: cute.Tensor, bt: cute.Tensor, pg: cute.Tensor, need: Int32,
               sel: cute.Tensor, res: cute.Tensor, h: cute.Tensor, tid: Int32, lane: Int32, warp: Int32):
        """The candidates (list entries 0 .. n, all in the level-0 cut bin): three radix levels (each: histogram of
        the in-play candidates' level bits, warp 0 finds the cut, the candidates above it are appended), then the
        first `need` exact ties -- every pass a runtime loop over the list (CTA-uniform trip count: the warp votes
        see every lane). h zeroed and res[12] = 0, res[14] = the output count by the caller (before a barrier)."""
        _push("f_level")
        lt = cute.arch.lanemask_lt().bitcast(Int32)
        pfx = U(0)
        for li in cutlass.range_constexpr(len(LEVELS)):
            sh, nb = LEVELS[li]
            for e0 in cutlass.range(0, n, self.THREADS):
                e = e0 + tid
                if e < n:
                    k, sl = self.get(mode, src, base, e, b, b0, W, bt, pg)
                    if (sl >= 0) & self.in_play(k, li, pfx):
                        cute.arch.atomic_add(h.iterator + (H_OFF[li] + self.level_bin(k, li)), Int32(1),
                                             sem="relaxed", scope="cta")
            c, above = self.level_cut(li, need, res, h, lane, warp)
            for e0 in cutlass.range(0, n, self.THREADS):
                e = e0 + tid
                k = Int32(0)
                sl = Int32(-1)
                if e < n:
                    k, sl = self.get(mode, src, base, e, b, b0, W, bt, pg)
                take = (sl >= 0) & self.in_play(k, li, pfx)
                take = take & (self.level_bin(k, li) > c)
                self.append1(r, take, sl, sel, res, lane, lt)
            need = need - above
            pfx = pfx | (c.bitcast(U) << U(sh))
        _pop()
        _push("f_emit")
        for e0 in cutlass.range(0, n, self.THREADS):
            e = e0 + tid
            k = Int32(0)
            sl = Int32(-1)
            if e < n:
                k, sl = self.get(mode, src, base, e, b, b0, W, bt, pg)
            eq = (sl >= 0) & ((k.bitcast(U) & U(0xFFFFF)) == pfx)
            tb = cute.arch.vote_ballot_sync(eq)
            take = False
            if tb != 0:
                lead = Int32(31) - cute.arch.clz(tb).to(Int32)
                tbase = Int32(0)
                if lane == lead:
                    tbase = cute.arch.atomic_add(res.iterator + 12, cute.arch.popc(tb).to(Int32), sem="relaxed",
                                                 scope="cta")
                tbase = cute.arch.shuffle_sync(tbase, lead)
                take = eq & (tbase + cute.arch.popc(tb & lt).to(Int32) < need)
            self.append1(r, take, sl, sel, res, lane, lt)
        _pop()

    @cute.jit
    def in_play(self, k: Int32, li: cutlass.Constexpr[int], pfx):
        """Candidate key k is still undecided at level li: its bits above the level equal the cuts so far."""
        if cutlass.const_expr(li == 0):
            return True
        else:
            shp = LEVELS[li - 1][0]
            return ((k.bitcast(U) & U(0xFFFFF)) >> U(shp)) == (pfx >> U(shp))

    @cute.jit
    def level_bin(self, k: Int32, li: cutlass.Constexpr[int]) -> Int32:
        sh, nb = LEVELS[li]
        return ((k.bitcast(U) >> U(sh)) & U(nb - 1)).bitcast(Int32)

    @cute.jit
    def level_cut(self, li: cutlass.Constexpr[int], need: Int32, res: cute.Tensor, h: cute.Tensor, lane: Int32,
                  warp: Int32):
        """After the level's atomics: warp 0 finds the bin where the descending cumulative count of the histogram
        reaches need (1 <= need <= its total; lane l holds the nb / 32 bins below nb - (nb / 32) l), published at
        res[16 + 2 li] (2 CTA barriers): (cut bin, count above it)."""
        sh, nb = LEVELS[li]
        PER = nb // WARP if nb >= WARP else 1
        cute.arch.barrier()
        if warp == 0:
            hb = H_OFF[li]
            cs = cute.make_rmem_tensor((PER,), Int32)
            c = Int32(0)
            for q in cutlass.range_constexpr(PER):
                bq = nb - 1 - lane * PER - q                     # descending
                v = Int32(0)
                if bq >= 0:
                    v = h[hb + (bq if bq >= 0 else Int32(0))]
                cs[q] = v
                c = c + v
            incl = warp_incl(c, lane)
            ex = incl - c
            mask = cute.arch.vote_ballot_sync((ex < need) & (incl >= need))
            src = Int32(31) - cute.arch.clz(mask).to(Int32)
            src = src if src >= 0 else Int32(0)
            # within the source lane: the first of its bins (descending) where the running count reaches need
            run = ex
            bsel = Int32(0)
            asel = Int32(0)
            found = Int32(0)
            for q in cutlass.range_constexpr(PER):
                if (found == 0) & (run + cs[q] >= need):
                    bsel = Int32(nb - 1) - lane * PER - q
                    asel = run
                    found = Int32(1)
                run = run + cs[q]
            bsel = cute.arch.shuffle_sync(bsel, src)
            asel = cute.arch.shuffle_sync(asel, src)
            if lane == 0:
                res[16 + 2 * li] = bsel
                res[17 + 2 * li] = asel
        cute.arch.barrier()
        return res[16 + 2 * li], res[17 + 2 * li]

    @cute.jit
    def append1(self, r: Int32, take, slot: Int32, sel: cute.Tensor, res: cute.Tensor, lane: Int32, lt: Int32):
        """Append this lane's slot if `take`, at the output counter res[14] (warp-aggregated reservation; every lane
        of the warp calls it)."""
        tb = cute.arch.vote_ballot_sync(take)
        if tb != 0:
            lead = Int32(31) - cute.arch.clz(tb).to(Int32)
            wbase = Int32(0)
            if lane == lead:
                wbase = cute.arch.atomic_add(res.iterator + 14, cute.arch.popc(tb).to(Int32), sem="relaxed", scope="cta")
            wbase = cute.arch.shuffle_sync(wbase, lead)
            if take:
                sel[r * TOPK + wbase + cute.arch.popc(tb & lt).to(Int32)] = slot
