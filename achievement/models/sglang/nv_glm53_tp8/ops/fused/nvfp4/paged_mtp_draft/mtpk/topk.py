"""The top-2048 selection of every row, as physical KV slots (SGLang's format), without co-residency.

Keys are the score pass's order-preserving uint32 scores (keys[row, pos], valid pos < len = position + 1); the score
pass also left each row's level-0 histogram of key >> 20 and its coarse histogram (key >> 26) in the row's selection
state. Two launches:

CollectKernel  one 16-warp CTA per SM over cost-weighted contiguous ranges of the long rows' (len > 2048) 512-key
               slices: per row the cut bin b0 (from the two histograms), per slice the keys above b0 (emitted, as
               slots = page id * 64 + pos % 64) and in b0 (candidates (key, slot)), staged per warp in shared memory and
               reserved in the row's output / candidate ranges by ONE 64-bit atomic per flush (bulk-copy key ring).
FinishKernel   one CTA per row. A short row writes every slot of its prefix in order, then -1. A long row selects the
               remaining 2048 - emitted entries among its candidates (in registers): one 16-bin radix level over key
               bits 19..16 (the stored keys' only bits below the level-0 cut), then emits the candidates above the cut
               and the first `need` exact ties. More candidates than the list holds take a re-scan of the
               row's keys (correct for any distribution).
"""
from __future__ import annotations

import os

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint16

from .common import WARP, expand_score_key, full_score_key, l2_prefetch
from .front import STATE_STRIDE, ST_BASE, ST_OUT, ST_B0, ST_COARSE

TOPK = 2048
LPK = 16                      # keys per lane per warp step
CAPC = 65536                  # candidate list capacity per row ((key, slot) pairs)
MAXM = 128                    # rows per call the prologue supports (4 per lane)
SHORT = 20 * 512              # short-row mode: rows of at most SHORT keys are selected by the finish from their keys
U = cutlass.Uint32
# the radix levels below the level-0 cut (key >> 20) over the full 32-bit keys (the score pass's high and low
# halves): (shift, bits) = key bits 19..12, 11..4, 3..0 -- the cut is the exact 2048th key
LEVELS = ((12, 8), (4, 8), (0, 4))
LV_N = len(LEVELS)
LV_NB = 256                   # histogram bins of the widest level
# SGLang topk_plan's (cluster threshold, max rows above it) candidates
PLAN_T = (65536, 98304, 131072, 196608, 262144, 393216)
PLAN_CAP = (30, 48, 60, 80, 112, 128)
IKET = bool(int(os.environ.get("TOPK_IKET", "0")))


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

LD_SHARED_B64 = "ld.shared.b64 {$r0}, [{$r1}];"


@cute.jit
def ld_shared_u16x4(ptr: cute.Pointer):
    x = cute.arch.inline_ptx(LD_SHARED_B64, write_only_types=[Int64], read_only_args=[ptr.toint()])
    mask = Int64(0xFFFF)
    return ((x & mask).to(Uint16), ((x >> Int64(16)) & mask).to(Uint16),
            ((x >> Int64(32)) & mask).to(Uint16), ((x >> Int64(48)) & mask).to(Uint16))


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
            cute.arch.mbarrier_arrive_and_expect_tx(mbar + slot, nk * 2)
            bulk_g2s(ring.iterator + (warp * self.S + slot) * self.SL, keys.iterator + (r * KS + q * self.SL), nk * 2,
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
            lo = cute.arch.shuffle_sync((base & Int64(0xFFFFFFFF)).to(Int32), 0)
            hi = cute.arch.shuffle_sync((base >> 32).to(Int32), 0)
            for u in cutlass.range_constexpr(FL):
                j = jb + u * WARP + lane
                if j < be:
                    sel[r * TOPK + lo + j] = pv[u]                     # (mtp) the position: the finish sorts
                if (j < bc) & (hi + j < CAPC):
                    cp = cute.recast_ptr((cand.iterator + (r * CAPC + hi + j) * 2).align(8), dtype=Int64)
                    cute.make_tensor(cp, cute.make_layout((1,)))[0] = ((Int64(pc[u]) << 32)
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
            ring: cute.struct.Align[cute.struct.MemRange[Uint16, NWP * S * SL], 128]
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
        # ---- weighted row table (inputs only: before the PDL wait)
        if warp == 0:
            run = Int32(0)
            for k in cutlass.range_constexpr(MAXM // WARP):
                rr = k * WARP + lane
                L = Int32(0)
                wv = Int32(0)
                wr = Int32(0)
                if rr < M:
                    L = self.row_len(rr, seq_lens)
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
            kv = cute.make_rmem_tensor((LPK,), Uint16)
            while valid_p:
                slot = it % S
                if cutlass.const_expr(not (self.diag & 2)):
                    cute.arch.mbarrier_wait(mbar + slot, (it // S) & 1)
                _push("c_step")
                sb = (warp * S + slot) * SL
                for v in cutlass.range_constexpr(4):
                    a0, a1, a2, a3 = ld_shared_u16x4((ring.iterator + (sb + 128 * v + 4 * lane)).align(8))
                    kv[4 * v] = a0
                    kv[4 * v + 1] = a1
                    kv[4 * v + 2] = a2
                    kv[4 * v + 3] = a3
                p0 = qp * SL
                if cutlass.const_expr(self.diag & 1):
                    kv.fill(0)
                me = Int32(0)
                mg = Int32(0)
                for i in cutlass.range_constexpr(LPK):
                    k = expand_score_key(kv[i]).bitcast(U)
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
                        kk = full_score_key(ring[sb + 4 * lane + wo], keys[M * KS + rp * KS + pl + wo])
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
    FK = 20                                                # candidates per thread per batch
    FB = FK * THREADS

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
        sb = smem.allocate_tensor(Int32, cute.make_layout((self.WARPS + 1,)), byte_alignment=16)
        res = smem.allocate_tensor(Int32, cute.make_layout((16,)), byte_alignment=16)
        h = smem.allocate_tensor(Int32, cute.make_layout((2 * LV_NB,)), byte_alignment=16)
        # occupancy pad: > half an SM's shared memory, so the rows' CTAs spread over distinct SMs (at 64 registers two
        # 512-thread CTAs would fit one SM, and the CTAs launched as the collect drains doubled up on the first free SMs)
        pad = smem.allocate_tensor(Int32, cute.make_layout((30 * 1024,)), byte_alignment=16)   # + short rows' page ids
        L = self.row_len(r, seq_lens)
        b = r // self.n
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
                self.finish_short(r, b, L, keys, state, bt, sel, M, W, KS, res, h, pad, tid, lane, warp)
                cute.arch.barrier()
                self.sort_transform(r, b, L, sel, bt, W, pad, tid, lane, warp, keys, KS, M, seq_lens, res)
            cute.arch.griddepcontrol_launch_dependents()
            _push("f_wait")
            cute.arch.griddepcontrol_wait()
            _pop()
        else:
            _push("f_wait")
            cute.arch.griddepcontrol_wait()
            _pop()
            cute.arch.griddepcontrol_launch_dependents()
            self.finish(r, b, L, keys, state, cand, bt, sel, M, W, KS, sb, res, h, tid, lane, warp)
            cute.arch.barrier()
            self.sort_transform(r, b, L, sel, bt, W, pad, tid, lane, warp, keys, KS, M, seq_lens, res)

    @cute.jit
    def ref_path(self, L: Int32, M: Int32, KS: Int32, seq_lens: cute.Tensor, lane: Int32):
        """Which code path SGLang's topk_transform_512_v2 takes for a row of L keys in a call of M rows over a
        logits width KS (glm52's context: max_seq_len = the block table width * 64): (cluster path, histogram bits).
        The cluster kernels run when KS > floor (32768 for M <= 15, else 65536); rows of <= 16384 keys take the
        register path, then streaming up to the floor (M <= 30: the small-batch kernel) or the plan's cluster threshold
        (M > 30: topk_plan over the M row lengths), the cluster path beyond."""
        floor = Int32(32768) if M <= 15 else Int32(65536)
        clus = Int32(0)
        if (KS > floor) & (M <= 512) & (L > 16384):
            thr = floor
            if M > 30:
                # topk_plan: the smallest candidate T_j (scanning down) with #rows(L > T_j) <= cap_j
                cnt = [Int32(0)] * 6
                for k in cutlass.range_constexpr(MAXM // WARP):
                    rr = k * WARP + lane
                    Lr = Int32(0)
                    if rr < M:
                        Lr = self.row_len(rr, seq_lens)
                    for j in cutlass.range_constexpr(6):
                        cnt[j] = cnt[j] + cute.arch.popc(cute.arch.vote_ballot_sync(Lr > PLAN_T[j])).to(Int32)
                chosen = Int32(PLAN_T[5])
                stop = Int32(0)
                for jj in cutlass.range_constexpr(6):
                    j = 5 - jj
                    if (stop == 0) & (cnt[j] <= PLAN_CAP[j]):
                        chosen = Int32(PLAN_T[j])
                    if cnt[j] > PLAN_CAP[j]:
                        stop = Int32(1)
                thr = chosen if chosen > Int32(65536) else Int32(65536)
            clus = Int32(1) if L > thr else Int32(0)
        return clus

    @cute.jit
    def sort_transform(self, r: Int32, b: Int32, L: Int32, sel: cute.Tensor, bt: cute.Tensor, W: Int32,
                       buf: cute.Tensor, tid: Int32, lane: Int32, warp: Int32, keys: cute.Tensor, KS: Int32,
                       M: Int32, seq_lens: cute.Tensor, res: cute.Tensor):
        """(mtp) The row's TOPK selected POSITIONS (written by the collect and this finish, in atomic order) put in the
        order SGLang's topk_transform_512_v2 emits them (its sparse MLA's 128-slot tiles / CTA groups follow it), then
        mapped to physical slots through the row's page table. That kernel emits the elements above the coarse
        threshold bin (fp16 score, top 12 bits; cluster path 10) through a shared atomic counter as its threads
        visit them -- thread tx (warp-lockstep, lanes ascending) visits positions 4 (tx + 1024 i) + j for i, then
        j; the cluster path: 8 contiguous 128-aligned chunks, rank by rank -- then the threshold bin's elements.
        Its warp interleaving is scheduling-dependent; this emulates warps in ascending order (a deterministic,
        structurally faithful order). Sort key (unique, < 2^31): tie << 30 | rank << 27 | i << 12 | j << 10 | tx;
        a row's tail (< 4 keys past the last full 4-vector) gets i = 0x7FFF. Bitonic network: thread t holds
        elements 4 t .. 4 t + 3 (strides 1, 2 in registers, 4 .. 64 warp shuffles, >= 128 shared memory)."""
        NPT = TOPK // self.THREADS
        assert NPT == 4
        _push("s_keys")
        clus = self.ref_path(L, M, KS, seq_lens, lane)
        hb = Int32(10) if clus == 1 else Int32(12)
        chunk = ((L + 1023) // 1024) * 128
        chunk = chunk if clus == 1 else L
        rows_hi = keys.iterator + r * KS
        rows_lo = keys.iterator + (M * KS + r * KS)
        v = cute.make_rmem_tensor((4,), Int32)
        cute.autovec_copy(cute.make_tensor((sel.iterator + (r * TOPK + tid * 4)).align(16), cute.make_layout((4,))), v)
        bins = cute.make_rmem_tensor((4,), Int32)
        bmin = Int32(0x7FFFFFFF)
        for e in range(4):
            q = v[e]
            k32 = full_score_key(rows_hi[q], rows_lo[q]).bitcast(U)
            fbits = (k32 ^ U(0x80000000)) if (k32 & U(0x80000000)) != U(0) else ~k32
            h16 = cute.arch.inline_ptx("{ .reg .b16 h; .reg .f32 f; mov.b32 f, {$r0}; cvt.rn.f16.f32 h, f; "
                                       "cvt.u32.u16 {$w0}, h; }", write_only_types=[Int32],
                                       read_only_args=[fbits.bitcast(Int32)])
            o16 = ((~h16) & 0xFFFF) if (h16 & 0x8000) != 0 else (h16 | 0x8000)
            bins[e] = o16 >> (16 - hb)
            bmin = bins[e] if bins[e] < bmin else bmin
        # the threshold bin: the coarse bin of the TOPK-th largest score = the smallest bin among the selected
        bmin = cute.arch.warp_redux_sync(bmin, "min")
        if lane == 0:
            buf[2 * TOPK + warp] = bmin
        cute.arch.barrier()
        tb = buf[2 * TOPK]
        for w in cutlass.range_constexpr(1, self.WARPS):
            tb = buf[2 * TOPK + w] if buf[2 * TOPK + w] < tb else tb
        for e in range(4):
            q = v[e]
            rk = q // chunk
            loc = q - rk * chunk
            lloc = (L - rk * chunk) if (L - rk * chunk) < chunk else chunk     # this chunk's length
            tail0 = (lloc >> 2) << 2
            tie = Int32(1) if bins[e] == tb else Int32(0)
            key = (tie << 30) | (rk << 27) | ((loc >> 12) << 12) | ((loc & 3) << 10) | ((loc >> 2) & 1023)
            if loc >= tail0:
                # the tail: register path -> the last threads (1024 - tail + k), streaming / cluster -> the first (k)
                ktail = loc - tail0
                ttx = ktail
                if L <= 16384:
                    ttx = Int32(1024) - (lloc - tail0) + ktail
                key = (tie << 30) | (rk << 27) | (Int32(0x7FFF) << 12) | ttx
            v[e] = key
        cute.arch.barrier()                          # (buf's warp minima read: the network reuses buf)
        _pop()
        _push("s_net")
        pp = 0
        kk = 2
        while kk <= TOPK:
            jj = kk // 2
            while jj >= 1:
                if jj <= 2:
                    for e in range(4):
                        if (e & jj) == 0:
                            i = tid * 4 + e
                            up = (i & kk) == 0
                            a = v[e]
                            c = v[e | jj]
                            lo_v = a if a < c else c
                            hi_v = c if a < c else a
                            v[e] = lo_v if up else hi_v
                            v[e | jj] = hi_v if up else lo_v
                else:
                    tj = jj // 4
                    lower = (tid & tj) == 0
                    up = ((tid * 4) & kk) == 0
                    keep_min = lower == up
                    if jj <= 64:
                        for e in range(4):
                            x = v[e]
                            y = cute.arch.shuffle_sync_bfly(x, offset=tj, mask=-1, mask_and_clamp=31)
                            mn = x if x < y else y
                            mx = y if x < y else x
                            v[e] = mn if keep_min else mx
                    else:
                        base = pp * TOPK
                        cute.autovec_copy(v, cute.make_tensor((buf.iterator + (base + tid * 4)).align(16),
                                                              cute.make_layout((4,))))
                        cute.arch.barrier()
                        w = cute.make_rmem_tensor((4,), Int32)
                        cute.autovec_copy(cute.make_tensor((buf.iterator + (base + (tid ^ tj) * 4)).align(16),
                                                           cute.make_layout((4,))), w)
                        for e in range(4):
                            x = v[e]
                            y = w[e]
                            mn = x if x < y else y
                            mx = y if x < y else x
                            v[e] = mn if keep_min else mx
                        pp = 1 - pp
                jj = jj // 2
            kk = kk * 2
        _pop()
        _push("s_out")
        o = cute.make_rmem_tensor((4,), Int32)
        for e in range(4):
            key = v[e]
            rk = (key >> 27) & 7
            ii = (key >> 12) & 0x7FFF
            ttx = key & 1023
            loc = (ii << 12) | (ttx << 2) | ((key >> 10) & 3)
            if ii == 0x7FFF:
                lloc = (L - rk * chunk) if (L - rk * chunk) < chunk else chunk
                tail0 = (lloc >> 2) << 2
                kt = ttx
                if L <= 16384:
                    kt = ttx - (Int32(1024) - (lloc - tail0))
                loc = tail0 + kt
            q = rk * chunk + loc
            o[e] = bt[b * W + (q >> 6)] * 64 + (q & 63)
        cute.autovec_copy(o, cute.make_tensor((sel.iterator + (r * TOPK + tid * 4)).align(16), cute.make_layout((4,))))
        _pop()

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
               bt: cute.Tensor, sel: cute.Tensor, M: Int32, W: Int32, KS: Int32, sb: cute.Tensor, res: cute.Tensor,
               h: cute.Tensor, tid: Int32, lane: Int32, warp: Int32):
        FK, FB = self.FK, self.FB
        _push("f_setup")
        # the first FB entries of the candidate list are loaded with the counters (one round trip), masked after
        ck = cute.make_rmem_tensor((FK,), Int32)
        cp = cute.make_rmem_tensor((FK,), Int32)
        for i in cutlass.range_constexpr(FK):
            pv = cute.make_rmem_tensor((2,), Int32)
            cute.autovec_copy(cute.make_tensor((cand.iterator + (r * CAPC + i * self.THREADS + tid) * 2).align(8),
                                               cute.make_layout((2,))), pv)
            ck[i] = pv[0]
            cp[i] = pv[1]
        sbase = r * STATE_STRIDE + ST_BASE
        cv2 = cute.make_rmem_tensor((2,), Int32)
        cute.autovec_copy(cute.make_tensor((state.iterator + (sbase + ST_OUT)).align(8), cute.make_layout((2,))), cv2)
        nout = cv2[0]
        ncand = cv2[1]
        need = Int32(TOPK) - nout
        fast = ncand <= CAPC                              # the candidate list (else: re-scan the row's keys)
        b0 = state[r * STATE_STRIDE + ST_BASE + ST_B0]
        nsrc = ncand if fast else L
        nbat = (nsrc + FB - 1) // FB                      # 1 batch: the candidates stay in registers
        # the level's histogram, the tie counter and the output counter
        if tid < LV_NB:
            h[tid] = 0
        if tid == 0:
            res[12] = 0
            res[14] = nout
        if fast & (nbat == 1):
            for i in cutlass.range_constexpr(FK):
                cp[i] = cp[i] if i * self.THREADS + tid < ncand else Int32(-1)
        elif nbat == 1:
            self.load_src(fast, Int32(0), nsrc, r, b, b0, cand, keys, bt, M, W, KS, ck, cp, tid)
        cute.arch.barrier()
        _pop()
        if nbat == 1:
            self.levels_emit(r, need, ck, cp, sel, res, h, tid, lane, warp)
        else:
            self.finish_batched(r, b, b0, need, fast, nbat, nsrc, keys, cand, bt, sel, M, W, KS, res, h, ck, cp, tid,
                                lane, warp)

    @cute.jit
    def finish_batched(self, r: Int32, b: Int32, b0: Int32, need: Int32, fast, nbat: Int32, nsrc: Int32,
                       keys: cute.Tensor, cand: cute.Tensor, bt: cute.Tensor, sel: cute.Tensor, M: Int32, W: Int32,
                       KS: Int32, res: cute.Tensor, h: cute.Tensor, ck: cute.Tensor, cp: cute.Tensor, tid: Int32,
                       lane: Int32, warp: Int32):
        """More candidates than one register batch holds: the same levels / emit, re-loading every batch."""
        _push("f_level")
        pfx = U(0)
        for lv in cutlass.range_constexpr(LV_N):
            self.level_zero_next(lv, h, tid)
            for bi in cutlass.range(nbat):
                if nbat > 1:
                    self.load_src(fast, bi, nsrc, r, b, b0, cand, keys, bt, M, W, KS, ck, cp, tid)
                self.level_count(lv, pfx, ck, cp, h)
            pfx, need = self.level_cut(lv, pfx, need, res, h, lane, warp)
        _pop()
        # emit: keys above the cut prefix and the first `need` exact ties; the output ranges are reserved per warp on
        # the shared output counter (no CTA barrier)
        _push("f_emit")
        for bi in cutlass.range(nbat):
            if nbat > 1:
                self.load_src(fast, bi, nsrc, r, b, b0, cand, keys, bt, M, W, KS, ck, cp, tid)
            self.emit(r, need, pfx, ck, cp, sel, res, lane)
        _pop()

    @cute.jit
    def finish_short(self, r: Int32, b: Int32, L: Int32, keys: cute.Tensor, state: cute.Tensor, bt: cute.Tensor,
                     sel: cute.Tensor, M: Int32, W: Int32, KS: Int32, res: cute.Tensor, h: cute.Tensor, pg: cute.Tensor,
                     tid: Int32, lane: Int32, warp: Int32):
        """A row of TOPK < L <= SHORT keys, from its keys (thread t: keys i THREADS + t): warp 0 finds the level-0 cut
        bin b0 from the score pass's histograms; keys above b0 are emitted, keys in b0 go through the radix level
        (the same as the candidate path), in registers."""
        FK = self.FK
        _push("f_short")
        ck = cute.make_rmem_tensor((FK,), Int32)
        cp = cute.make_rmem_tensor((FK,), Int32)
        for i in cutlass.range_constexpr(FK):
            idx = i * self.THREADS + tid
            ii = r * KS + (idx if idx < L else Int32(0))
            ck[i] = full_score_key(keys[ii], keys[M * KS + ii])
        npg = (L + 63) // 64
        if tid < npg:
            pg[tid] = bt[b * W + tid]
        if tid < LV_NB:
            h[tid] = 0
        if warp == 0:
            b0w, a0w = self.cut0a(state, r, lane)
            if lane == 0:
                res[6] = b0w
                res[7] = a0w
                res[12] = 0
                res[14] = 0
        cute.arch.barrier()
        b0 = res[6]
        need = Int32(TOPK) - res[7]
        # classify: above b0 -> emitted now (warp-aggregated reservation), in b0 -> candidate (slot), else dropped
        em = Int32(0)
        ne = Int32(0)
        for i in cutlass.range_constexpr(FK):
            idx = i * self.THREADS + tid
            hb = (ck[i].bitcast(U) >> U(20)).bitcast(Int32)
            ok = idx < L
            cp[i] = idx if ok & (hb == b0) else Int32(-1)            # (mtp) the position
            if ok & (hb > b0):
                em = em | Int32(1 << i)
                ne = ne + 1
        incl = warp_incl(ne, lane)
        wt = cute.arch.shuffle_sync(incl, WARP - 1)
        wbase = Int32(0)
        if (lane == WARP - 1) & (wt > 0):
            wbase = cute.arch.atomic_add(res.iterator + 14, wt, sem="relaxed", scope="cta")
        o = cute.arch.shuffle_sync(wbase, WARP - 1) + incl - ne
        for i in cutlass.range_constexpr(FK):
            if ((em >> i) & 1) != 0:
                idx = i * self.THREADS + tid
                sel[r * TOPK + o] = idx
                o = o + 1
        _pop()
        self.levels_emit(r, need, ck, cp, sel, res, h, tid, lane, warp)

    @cute.jit
    def levels_emit(self, r: Int32, need: Int32, ck: cute.Tensor, cp: cute.Tensor, sel: cute.Tensor, res: cute.Tensor,
                    h: cute.Tensor, tid: Int32, lane: Int32, warp: Int32):
        """One register batch of candidates (ck, cp = key, slot or -1): the radix levels over key bits 19..0 (warp 0
        finds each cut), then the candidates above the exact cut key and the first `need` exact ties are appended at
        the output counter res[14] (warp-aggregated). h[0:16] zeroed and res[12] = 0 by the caller (before a
        barrier)."""
        _push("f_level")
        pfx = U(0)
        for lv in cutlass.range_constexpr(LV_N):
            self.level_zero_next(lv, h, tid)
            self.level_count(lv, pfx, ck, cp, h)
            pfx, need = self.level_cut(lv, pfx, need, res, h, lane, warp)
        _pop()
        _push("f_emit")
        self.emit(r, need, pfx, ck, cp, sel, res, lane)
        _pop()

    @cute.jit
    def level_zero_next(self, lv: cutlass.Constexpr[int], h: cute.Tensor, tid: Int32):
        """Zero the histogram buffer of level lv + 1 (the two buffers alternate: the other one was last read by the
        cut of level lv - 1, before that level's second barrier)."""
        if cutlass.const_expr(lv + 1 < LV_N):
            if tid < (1 << LEVELS[lv + 1][1]):
                h[((lv + 1) % 2) * LV_NB + tid] = 0

    @cute.jit
    def level_count(self, lv: cutlass.Constexpr[int], pfx, ck: cute.Tensor, cp: cute.Tensor, h: cute.Tensor):
        """Level lv's histogram of key bits [sh, sh + bits) (LEVELS) over the candidates whose low-20 key bits above
        sh equal the cut prefix pfx so far."""
        sh, nbits = LEVELS[lv]
        for k in cutlass.range_constexpr(self.FK):
            low = ck[k].bitcast(U) & U(0xFFFFF)
            if (cp[k] >= 0) & ((low >> U(sh + nbits)) == (pfx >> U(sh + nbits))):
                cute.arch.atomic_add(h.iterator + ((lv % 2) * LV_NB + ((low >> U(sh)) & U((1 << nbits) - 1)).bitcast(Int32)),
                                     Int32(1), sem="relaxed", scope="cta")

    @cute.jit
    def wcut_wide(self, h: cute.Tensor, base: Int32, nb: cutlass.Constexpr[int], need: Int32, lane: Int32):
        """ONE warp: wcut for nb = 32 k bins (k > 1): lane l holds the k bins nb - 1 - k l .. nb - k (l + 1)
        (descending); a warp scan of the lane sums, then the crossing lane scans its bins serially."""
        K = nb // 32
        cs = cute.make_rmem_tensor((K,), Int32)
        tot = Int32(0)
        for j in cutlass.range_constexpr(K):
            cs[j] = h[base + nb - 1 - K * lane - j]
            tot = tot + cs[j]
        incl = warp_incl(tot, lane)
        ex = incl - tot
        mask = cute.arch.vote_ballot_sync((ex < need) & (incl >= need))
        src = Int32(31) - cute.arch.clz(mask).to(Int32)
        src = src if src >= 0 else Int32(0)
        bin_ = Int32(0)
        above = Int32(0)
        if lane == src:
            cum = ex
            found = Int32(0)
            for j in cutlass.range_constexpr(K):
                if (found == 0) & (cum + cs[j] >= need):
                    bin_ = Int32(nb - 1) - K * lane - j
                    above = cum
                    found = Int32(1)
                cum = cum + cs[j]
        return cute.arch.shuffle_sync(bin_, src), cute.arch.shuffle_sync(above, src)

    @cute.jit
    def level_cut(self, lv: cutlass.Constexpr[int], pfx, need: Int32, res: cute.Tensor, h: cute.Tensor, lane: Int32,
                  warp: Int32):
        """After the histogram's atomics: warp 0 finds the cut bin (2 CTA barriers); (the cut prefix with this level's
        bits, the ties still needed)."""
        sh, nbits = LEVELS[lv]
        cute.arch.barrier()
        if warp == 0:
            if cutlass.const_expr((1 << nbits) <= 32):
                bc, ab = self.wcut(h, Int32((lv % 2) * LV_NB), 1 << nbits, need, lane)
            else:
                bc, ab = self.wcut_wide(h, Int32((lv % 2) * LV_NB), 1 << nbits, need, lane)
            if lane == 0:
                res[4] = bc
                res[5] = ab
        cute.arch.barrier()
        return pfx | (res[4].bitcast(U) << U(sh)), need - res[5]

    @cute.jit
    def emit(self, r: Int32, need: Int32, pfx, ck: cute.Tensor, cp: cute.Tensor, sel: cute.Tensor, res: cute.Tensor,
             lane: Int32):
        """Append the batch's candidates whose low 20 key bits exceed pfx, and the first `need` of those equal to it,
        at the output counter res[14]. The tie ranks are warp-aggregated (16-bit keys tie often: one shared atomic per
        warp and register slot instead of one per tie) on the tie counter res[12]."""
        FK = self.FK
        takem = Int32(0)
        nt = Int32(0)
        lt = cute.arch.lanemask_lt().bitcast(Int32)
        for k in cutlass.range_constexpr(FK):
            low = ck[k].bitcast(U) & U(0xFFFFF)
            ok = cp[k] >= 0
            tk = ok & (low > pfx)
            eq = ok & (low == pfx)
            tb = cute.arch.vote_ballot_sync(eq)
            if tb != 0:
                lead = Int32(31) - cute.arch.clz(tb).to(Int32)
                tbase = Int32(0)
                if lane == lead:
                    tbase = cute.arch.atomic_add(res.iterator + 12, cute.arch.popc(tb).to(Int32), sem="relaxed",
                                                 scope="cta")
                tbase = cute.arch.shuffle_sync(tbase, lead)
                if eq:
                    tk = tbase + cute.arch.popc(tb & lt).to(Int32) < need
            if tk:
                takem = takem | Int32(1 << k)
                nt = nt + 1
        incl = warp_incl(nt, lane)
        wt = cute.arch.shuffle_sync(incl, WARP - 1)
        wbase = Int32(0)
        if (lane == WARP - 1) & (wt > 0):
            wbase = cute.arch.atomic_add(res.iterator + 14, wt, sem="relaxed", scope="cta")
        o = cute.arch.shuffle_sync(wbase, WARP - 1) + incl - nt
        for k in cutlass.range_constexpr(FK):
            if ((takem >> k) & 1) != 0:
                sel[r * TOPK + o] = cp[k]
                o = o + 1

    @cute.jit
    def load_src(self, fast, bi: Int32, nsrc: Int32, r: Int32, b: Int32, b0: Int32, cand: cute.Tensor,
                 keys: cute.Tensor, bt: cute.Tensor, M: Int32, W: Int32, KS: Int32, ck: cute.Tensor, cp: cute.Tensor,
                 tid: Int32):
        """Batch bi of the candidates into (ck, cp) = (key, slot); slot -1 marks an empty / non-candidate entry. The
        fast path reads the candidate list, the slow path re-scans the row's keys for the level-0 cut bin."""
        for i in cutlass.range_constexpr(self.FK):
            idx = bi * self.FB + i * self.THREADS + tid
            ck[i] = Int32(0)
            cp[i] = Int32(-1)
            if idx < nsrc:
                if fast:
                    pv = cute.make_rmem_tensor((2,), Int32)
                    cute.autovec_copy(cute.make_tensor((cand.iterator + (r * CAPC + idx) * 2).align(8), cute.make_layout((2,))), pv)
                    ck[i] = pv[0]
                    cp[i] = pv[1]
                else:
                    kk = full_score_key(keys[r * KS + idx], keys[M * KS + r * KS + idx])
                    ck[i] = kk
                    if (kk.bitcast(U) >> U(20)).bitcast(Int32) == b0:
                        cp[i] = idx
