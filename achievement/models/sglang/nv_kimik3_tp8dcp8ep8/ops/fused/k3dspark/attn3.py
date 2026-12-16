"""The draft's paged FP8 attention, v3 (CuTe DSL, inline-PTX mma.sync): attn2's cp.async ring and two consumer
groups, but a KEY-SPLIT warp layout: in a group, warp (kh, kp) handles ALL 32 M slots of KV head kh over the
tile's keys [32 kp, 32 kp + 32), so every K / V fragment is converted once per head (attn2 converted each twice,
once per m-tile warp). Partial slot per (CTA, request, group, key half): 4 (c + b) + 2 group + kp.

Per rank and layer: 2 KV heads of 4 query heads, 7 draft rows per request, head 64, page 64, E4M3 K / V in the
pool ([slots, 2, 64]: one 128-byte row per slot, head 0 then head 1), E4M3 Q [rows, 8, 64]; every row attends over
its request's whole [0, S + 7). The batch's 64-key tiles (one page each) form one flat list; CTA c takes tiles
[c T / G, (c + 1) T / G) (G = the SM count: one CTA per SM).

CTA: 12 warps. Warps 8-11 (128 threads) are the producers: for tile t they copy its K page and V page (8 KB each)
with 16-byte cp.async into stage (t - t0) % NST of a shared ring, XOR-swizzling the 16-byte chunk index of each 128-byte
row with (row % 8), and signal the stage's FULL mbarrier through cp.async.mbarrier.arrive.noinc. Warps 0-7 are
two consumer groups (warps 0-3 and 4-7) taking the even / odd tiles of the span (span-local index); in a group, warp (kh, mt) handles
KV head kh and the 16 M slots mt * 16 .. of the 28 (query head j, draft row i) pairs (slot m = 7 j + i). Per tile:
S = Q K^T by mma.sync m16n8k16 (K fragments by ldmatrix straight from the E4M3 rows -- 4 consecutive dims per
32-bit word, so the k index of the MMA is permuted (4c, 4c+1 | 4c+2, 4c+3), Q's fragments built the same way),
exact E4M3 -> FP16 conversion, f32 accumulation; online softmax in the base-2 domain (scale folded); P as FP16
straight from the S fragments; O += P V with V^T fragments by ldmatrix.trans + prmt (the output dims of a 16-dim
chunk come out as even / odd tiles, undone at the store). A group writes one unnormalized partial (O, m, l) per
request of the span -- an empty one (m = -inf, l = 0) when its parity had no tile of that request.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import ptx

PAGE = 64
ROW = 128                     # bytes per pool slot (both heads)
PAGE_BYTES = PAGE * ROW       # 8 KB: one page of K (or V)
STAGE_BYTES = 2 * PAGE_BYTES  # K page then V page
NST = 8                       # ring stages
NEG = float("-inf")
MAX_BS = 44
MAX_SLOTS = 32
NGROUPS = 2
NSLOTS = 4                    # partial slots per (CTA, request): group x key half
CONSUMER_WARPS = 8
PRODUCER_THREADS = 128
THREADS = CONSUMER_WARPS * 32 + PRODUCER_THREADS
SEG_O_BYTES = 2 * MAX_SLOTS * 64 * 4      # per partial slot: [2 heads][32 slots][64] f32
SEG_ML_BYTES = 2 * MAX_SLOTS * 2 * 4      # [2 heads][32 slots][m, l]


@cute.jit
def scan_lengths(seqlens: Int64, bs: Int32, cum: Int32, tidx: Int32):
    """cum[b] (shared, bs + 1 ints) = 64-key tiles of requests 0 .. b - 1; warp 0 (bs <= 44: two values per lane)."""
    if tidx < 32:
        v0 = Int32(0)
        v1 = Int32(0)
        if tidx < bs:
            v0 = (ptx.ld_b32(seqlens + Int64(tidx) * 4) + PAGE - 1) // PAGE
        if tidx + 32 < bs:
            v1 = (ptx.ld_b32(seqlens + Int64(tidx + 32) * 4) + PAGE - 1) // PAGE
        s0 = v0
        s1 = v1
        for o in (1, 2, 4, 8, 16):
            t0 = ptx.shfl_up_b32(s0, Int32(o))
            t1 = ptx.shfl_up_b32(s1, Int32(o))
            if tidx >= o:
                s0 = s0 + t0
                s1 = s1 + t1
        tot0 = ptx.shfl_idx_b32(s0, Int32(31))
        s1 = s1 + tot0
        if tidx == 0:
            ptx.sts_b32(cum, Int32(0))
        ptx.sts_b32(cum + (tidx + 1) * 4, s0)
        if tidx + 33 <= bs:
            ptx.sts_b32(cum + (tidx + 33) * 4, s1)


class Attention3:
    threads = THREADS

    def __init__(self, G: int, abl: int = 0):
        self.G = G
        self.abl = abl

    @cute.jit
    def __call__(self, dummy: cute.Tensor, q8: Int64, kc: Int64, vc: Int64, ptab: Int64, seqlens: Int64,
                 part_o: Int64, part_ml: Int64, bs: Int32, W: Int32, scale_log2: Float32, stream):
        self.kernel(q8, kc, vc, ptab, seqlens, part_o, part_ml, bs, W, scale_log2).launch(
            grid=[self.G, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, q8: Int64, kc: Int64, vc: Int64, ptab: Int64, seqlens: Int64, part_o: Int64, part_ml: Int64,
               bs: Int32, W: Int32, scale_log2: Float32):
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        smem = cutlass.utils.SmemAllocator()
        ring = smem.allocate_array(cutlass.Int8, NST * STAGE_BYTES, byte_alignment=1024).toint()
        bars = smem.allocate_array(cutlass.Int64, 2 * NST, byte_alignment=8).toint()     # FULL[s], EMPTY[s]
        cum = smem.allocate_array(Int32, MAX_BS + 2, byte_alignment=16).toint()
        if tidx == 0:
            for s in cutlass.range_constexpr(NST):
                ptx.mbar_init(bars + s * 8, Int32(PRODUCER_THREADS))          # FULL: one arrive per producer thread
                ptx.mbar_init(bars + (NST + s) * 8, Int32(4))                  # EMPTY: one per consuming warp
            ptx.mbar_init_fence()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        scan_lengths(seqlens, bs, cum, tidx)
        cute.arch.barrier()
        T = ptx.lds_b32(cum + bs * 4)
        t0 = (T * cta) // self.G
        t1 = (T * (cta + 1)) // self.G
        b0 = Int32(0)
        if t1 > t0:
            while ptx.lds_b32(cum + (b0 + 1) * 4) <= t0:
                b0 = b0 + 1
        if warp >= CONSUMER_WARPS:
            self._producer(tidx - CONSUMER_WARPS * 32, t0, t1, b0, cum, kc, vc, ptab, W, ring, bars)
        else:
            self._consumer(tidx, t0, t1, b0, cum, q8, seqlens, part_o, part_ml, ring, bars, scale_log2, cta)

    # ------------------------------------------------------------------------------------------- producer
    @cute.jit
    def _producer(self, ptid: Int32, t0: Int32, t1: Int32, b0: Int32, cum: Int32, kc: Int64, vc: Int64, ptab: Int64,
                  W: Int32, ring: Int32, bars: Int32):
        # thread ptid copies chunks q = ptid + 128 k (k < 8) of the 1024 16-byte chunks of a stage: tensor q // 512
        # (K, V), row (q % 512) // 8, chunk j = q % 8; rows r = ptid // 8 + 16 k' are fixed per thread
        b = b0
        t = t0
        # page id of the first tile, prefetched one tile ahead
        pg_next = Int32(0)
        if t < t1:
            while ptx.lds_b32(cum + (b + 1) * 4) <= t:
                b = b + 1
            pg_next = ptx.ld_b32(ptab + Int64(b * W + (t - ptx.lds_b32(cum + b * 4))) * 4)
        while t < t1:
            pg = pg_next
            tn = t + 1
            if tn < t1:
                while ptx.lds_b32(cum + (b + 1) * 4) <= tn:
                    b = b + 1
                pg_next = ptx.ld_b32(ptab + Int64(b * W + (tn - ptx.lds_b32(cum + b * 4))) * 4)
            u = t - t0                                          # span-local tile index: stage, phase, group
            s = u % NST
            ph = (u // NST) & 1
            if u >= NST:
                ptx.mbar_wait(bars + (NST + s) * 8, ph ^ 1)       # the group released this stage (tile t - NST)
            stage = ring + s * STAGE_BYTES
            slot0 = Int64(pg) * PAGE
            for k in cutlass.range_constexpr(8):
                q = ptid + 128 * k
                tensor = q // 512
                r = (q % 512) // 8
                j = q % 8
                src = (kc if tensor == 0 else vc) + (slot0 + Int64(r)) * ROW + Int64(j * 16)
                dst = stage + tensor * PAGE_BYTES + r * ROW + ((j ^ (r % 8)) * 16)
                ptx.cp_async_16(dst, src)
            ptx.cp_async_mbar_arrive_noinc(bars + s * 8)
            t = t + 1

    # ------------------------------------------------------------------------------------------- consumer
    @cute.jit
    def _load_q(self, qf, q8: Int64, b: Int32, kh: Int32, lane: Int32):
        """A fragments of Q for both m-tiles (32 slots), 4 k-steps of 16 dims, the permuted k order: lane (g, c)
        holds dims 16 ks + 4 c .. + 3 of rows g (a0, a2) and g + 8 (a1, a3); qf[mt * 16 + ks * 4 + i]."""
        g = lane // 4
        c = lane % 4
        for mt in cutlass.range_constexpr(2):
            for half in cutlass.range_constexpr(2):
                m = mt * 16 + g + half * 8
                j = m // 7
                i = m - j * 7
                row = q8 + (Int64(b * 7 + i) * 8 + Int64(kh * 4 + j)) * 64
                for ks in cutlass.range_constexpr(4):
                    lo = Int32(0)
                    hi = Int32(0)
                    if m < 28:
                        w = ptx.ld_b32(row + Int64(ks * 16 + c * 4))
                        lo, hi = ptx.e4m3x4_to_f16x2x2(w)
                    qf[mt * 16 + ks * 4 + half] = lo            # a0 / a1
                    qf[mt * 16 + ks * 4 + 2 + half] = hi        # a2 / a3

    @cute.jit
    def _tile(self, qf, o, st, lane: Int32, kh: Int32, kp: Int32, stage: Int32, valid: Int32, scale_log2: Float32):
        """Keys [32 kp, +32) of the tile for both m-tiles of head kh. o: [mt][dim tile][4], st: m0, m1, l0, l1 per mt
        (st[mt * 4 + ...])."""
        g = lane // 4
        c = lane % 4
        mi = lane // 8
        r8 = lane % 8
        kst = stage                             # K page
        vst = stage + PAGE_BYTES                # V page
        kb = 32 * kp                            # the warp's first key
        # ---- S = Q K^T: 2 n-tile pairs (keys kb + 16 p ..) x 2 chunk pairs; one ldmatrix.x4 feeds both m-tiles
        s = []                                  # s[mt][nt] = 4 accumulators (nt < 4)
        for mt in cutlass.range_constexpr(2):
            s.append([[Float32(0.0)] * 4 for _ in range(4)])
        for p in cutlass.range_constexpr(2):
            for cp in cutlass.range_constexpr(2):
                key = kb + 16 * p + 8 * (mi % 2) + r8
                ch = 4 * kh + 2 * cp + (mi // 2)
                a = kst + key * ROW + ((ch ^ (key % 8)) * 16)
                m0, m1, m2, m3 = ptx.ldmatrix_x4(a)
                if cutlass.const_expr(self.abl == 3):
                    b00, b01, b10, b11, b20, b21, b30, b31 = m0, m1, m1, m2, m2, m3, m3, m0
                else:
                    b00, b01 = ptx.e4m3x4_to_f16x2x2(m0)      # n-tile 2p, k-step 2cp
                    b10, b11 = ptx.e4m3x4_to_f16x2x2(m1)      # n-tile 2p+1, k-step 2cp
                    b20, b21 = ptx.e4m3x4_to_f16x2x2(m2)      # n-tile 2p, k-step 2cp+1
                    b30, b31 = ptx.e4m3x4_to_f16x2x2(m3)      # n-tile 2p+1, k-step 2cp+1
                for mt in cutlass.range_constexpr(2):
                    q0 = mt * 16 + (2 * cp) * 4
                    q1 = mt * 16 + (2 * cp + 1) * 4
                    acc0 = s[mt][2 * p]
                    acc1 = s[mt][2 * p + 1]
                    if cutlass.const_expr(self.abl == 4):
                        acc0 = [acc0[0] + ptx.bits_f32(b00), acc0[1] + ptx.bits_f32(b01), acc0[2] + ptx.bits_f32(b20),
                                acc0[3] + ptx.bits_f32(b21)]
                        acc1 = [acc1[0] + ptx.bits_f32(b10), acc1[1] + ptx.bits_f32(b11), acc1[2] + ptx.bits_f32(b30),
                                acc1[3] + ptx.bits_f32(b31)]
                    else:
                        acc0 = list(ptx.mma_f16(qf[q0], qf[q0 + 1], qf[q0 + 2], qf[q0 + 3], b00, b01,
                                                acc0[0], acc0[1], acc0[2], acc0[3]))
                        acc1 = list(ptx.mma_f16(qf[q0], qf[q0 + 1], qf[q0 + 2], qf[q0 + 3], b10, b11,
                                                acc1[0], acc1[1], acc1[2], acc1[3]))
                        acc0 = list(ptx.mma_f16(qf[q1], qf[q1 + 1], qf[q1 + 2], qf[q1 + 3], b20, b21,
                                                acc0[0], acc0[1], acc0[2], acc0[3]))
                        acc1 = list(ptx.mma_f16(qf[q1], qf[q1 + 1], qf[q1 + 2], qf[q1 + 3], b30, b31,
                                                acc1[0], acc1[1], acc1[2], acc1[3]))
                    s[mt][2 * p] = acc0
                    s[mt][2 * p + 1] = acc1
        neg = Float32(NEG)
        pf = []                                 # pf[mt][nt] = (row g pair, row g+8 pair) f16x2
        if cutlass.const_expr(self.abl == 2):
            for mt in cutlass.range_constexpr(2):
                row = []
                for nt in cutlass.range_constexpr(4):
                    row.append((ptx.pack_f16x2(s[mt][nt][0], s[mt][nt][1]), ptx.pack_f16x2(s[mt][nt][2], s[mt][nt][3])))
                pf.append(row)
            st[2] = st[2] + s[0][0][0]
        else:
            # ---- mask (last tile only), row maxima on the raw scores
            if valid < PAGE:
                for mt in cutlass.range_constexpr(2):
                    for nt in cutlass.range_constexpr(4):
                        k = kb + nt * 8 + c * 2
                        ok0 = k < valid
                        ok1 = k + 1 < valid
                        s[mt][nt][0] = s[mt][nt][0] if ok0 else neg
                        s[mt][nt][1] = s[mt][nt][1] if ok1 else neg
                        s[mt][nt][2] = s[mt][nt][2] if ok0 else neg
                        s[mt][nt][3] = s[mt][nt][3] if ok1 else neg
            for mt in cutlass.range_constexpr(2):
                m0 = neg
                m1 = neg
                for nt in cutlass.range_constexpr(4):
                    m0 = ptx.fmax(m0, ptx.fmax(s[mt][nt][0], s[mt][nt][1]))
                    m1 = ptx.fmax(m1, ptx.fmax(s[mt][nt][2], s[mt][nt][3]))
                for msk in (1, 2):
                    m0 = ptx.fmax(m0, ptx.shfl_xor_f32(m0, Int32(msk)))
                    m1 = ptx.fmax(m1, ptx.shfl_xor_f32(m1, Int32(msk)))
                mn0 = ptx.fmax(st[mt * 4 + 0], m0 * scale_log2)
                mn1 = ptx.fmax(st[mt * 4 + 1], m1 * scale_log2)
                a0 = ptx.ex2(st[mt * 4 + 0] - mn0)
                a1 = ptx.ex2(st[mt * 4 + 1] - mn1)
                st[mt * 4 + 0] = mn0
                st[mt * 4 + 1] = mn1
                l0 = st[mt * 4 + 2] * a0
                l1 = st[mt * 4 + 3] * a1
                if cute.arch.vote_any_sync((a0 < Float32(1.0)) | (a1 < Float32(1.0))):
                    for dt in cutlass.range_constexpr(8):
                        o[mt * 32 + dt * 4 + 0] = o[mt * 32 + dt * 4 + 0] * a0
                        o[mt * 32 + dt * 4 + 1] = o[mt * 32 + dt * 4 + 1] * a0
                        o[mt * 32 + dt * 4 + 2] = o[mt * 32 + dt * 4 + 2] * a1
                        o[mt * 32 + dt * 4 + 3] = o[mt * 32 + dt * 4 + 3] * a1
                nm0 = -mn0
                nm1 = -mn1
                row = []
                acc0 = Int32(0)
                acc1 = Int32(0)
                for nt in cutlass.range_constexpr(4):
                    x0, x1 = ptx.ffma2(s[mt][nt][0], s[mt][nt][1], scale_log2, scale_log2, nm0, nm0)
                    x2, x3 = ptx.ffma2(s[mt][nt][2], s[mt][nt][3], scale_log2, scale_log2, nm1, nm1)
                    q0 = ptx.ex2_f16x2(ptx.pack_f16x2(x0, x1))
                    q1 = ptx.ex2_f16x2(ptx.pack_f16x2(x2, x3))
                    acc0 = ptx.add_f16x2(acc0, q0)
                    acc1 = ptx.add_f16x2(acc1, q1)
                    row.append((q0, q1))
                pf.append(row)
                st[mt * 4 + 2] = l0 + ptx.f16_lo(acc0) + ptx.f16_hi(acc0)
                st[mt * 4 + 3] = l1 + ptx.f16_lo(acc1) + ptx.f16_hi(acc1)
        if cutlass.const_expr(self.abl == 1):
            o[0] = o[0] + ptx.f16_lo(pf[0][0][0])
        # ---- O += P V over the warp's 32 keys: 2 key-steps x 2 chunk pairs; one ldmatrix.x4.trans feeds both m-tiles
        if cutlass.const_expr(self.abl != 1):
            for kk in cutlass.range_constexpr(2):
                for cp in cutlass.range_constexpr(2):
                    key = kb + 16 * kk + 8 * (mi % 2) + r8
                    ch = 4 * kh + 2 * cp + (mi // 2)
                    a = vst + key * ROW + ((ch ^ (key % 8)) * 16)
                    m0, m1, m2, m3 = ptx.ldmatrix_x4_trans(a)
                    for h in cutlass.range_constexpr(2):           # chunk 2cp + h
                        lo = m0 if h == 0 else m2                    # keys 2c, 2c+1
                        hi = m1 if h == 0 else m3                    # keys 2c+8, 2c+9
                        if cutlass.const_expr(self.abl == 3):
                            ev0, od0, ev1, od1 = lo, hi, hi, lo
                        else:
                            ev0 = ptx.e4m3x2_to_f16x2(ptx.prmt(lo, lo, Int32(0x0020)))     # even dim: bytes 0, 2
                            od0 = ptx.e4m3x2_to_f16x2(ptx.prmt(lo, lo, Int32(0x0031)))     # odd dim: bytes 1, 3
                            ev1 = ptx.e4m3x2_to_f16x2(ptx.prmt(hi, hi, Int32(0x0020)))
                            od1 = ptx.e4m3x2_to_f16x2(ptx.prmt(hi, hi, Int32(0x0031)))
                        de = (2 * cp + h) * 2            # dim tile index: chunk * 2 + {0 even, 1 odd}
                        do = de + 1
                        for mt in cutlass.range_constexpr(2):
                            pa0, pa1 = pf[mt][2 * kk]
                            pa2, pa3 = pf[mt][2 * kk + 1]
                            ob = mt * 32
                            if cutlass.const_expr(self.abl == 4):
                                r0 = (o[ob + de * 4] + ptx.bits_f32(ev0 ^ pa0), o[ob + de * 4 + 1] + ptx.bits_f32(ev1 ^ pa1),
                                      o[ob + de * 4 + 2] + ptx.bits_f32(pa2), o[ob + de * 4 + 3] + ptx.bits_f32(pa3))
                                r1 = (o[ob + do * 4] + ptx.bits_f32(od0), o[ob + do * 4 + 1] + ptx.bits_f32(od1),
                                      o[ob + do * 4 + 2], o[ob + do * 4 + 3])
                            else:
                                r0 = ptx.mma_f16(pa0, pa1, pa2, pa3, ev0, ev1, o[ob + de * 4], o[ob + de * 4 + 1],
                                                 o[ob + de * 4 + 2], o[ob + de * 4 + 3])
                                r1 = ptx.mma_f16(pa0, pa1, pa2, pa3, od0, od1, o[ob + do * 4], o[ob + do * 4 + 1],
                                                 o[ob + do * 4 + 2], o[ob + do * 4 + 3])
                            for e in cutlass.range_constexpr(4):
                                o[ob + de * 4 + e] = r0[e]
                                o[ob + do * 4 + e] = r1[e]

    @cute.jit
    def _finish(self, o, st, lane: Int32, kh: Int32, slot: Int32, part_o: Int64, part_ml: Int64):
        """The partial of the current request for both m-tiles: O (dims un-permuted: tile (chunk, even / odd) col n
        <-> dim 16 chunk + 2 n + parity), m and l (quad-reduced)."""
        g = lane // 4
        c = lane % 4
        base = part_o + (Int64(slot) * 2 + Int64(kh)) * (MAX_SLOTS * 64 * 4)
        mlb = part_ml + (Int64(slot) * 2 + Int64(kh)) * (MAX_SLOTS * 8)
        for mt in cutlass.range_constexpr(2):
            l0 = st[mt * 4 + 2]
            l1 = st[mt * 4 + 3]
            for msk in (1, 2):
                l0 = l0 + ptx.shfl_xor_f32(l0, Int32(msk))
                l1 = l1 + ptx.shfl_xor_f32(l1, Int32(msk))
            row0 = Int64(mt * 16 + g)
            ob = mt * 32
            for ch in cutlass.range_constexpr(4):
                de = ch * 2
                do = de + 1
                col = Int64(ch * 16 + c * 4)
                ptx.st_v4_f32(base + (row0 * 64 + col) * 4, o[ob + de * 4], o[ob + do * 4], o[ob + de * 4 + 1],
                              o[ob + do * 4 + 1])
                ptx.st_v4_f32(base + ((row0 + 8) * 64 + col) * 4, o[ob + de * 4 + 2], o[ob + do * 4 + 2],
                              o[ob + de * 4 + 3], o[ob + do * 4 + 3])
            if c == 0:
                ptx.st_v2_f32(mlb + row0 * 8, st[mt * 4 + 0], l0)
                ptx.st_v2_f32(mlb + (row0 + 8) * 8, st[mt * 4 + 1], l1)

    @cute.jit
    def _consumer(self, tidx: Int32, t0: Int32, t1: Int32, b0: Int32, cum: Int32, q8: Int64, seqlens: Int64,
                  part_o: Int64, part_ml: Int64, ring: Int32, bars: Int32, scale_log2: Float32, cta: Int32):
        lane = tidx % 32
        warp = tidx // 32
        grp = warp // 4
        kh = (warp % 4) // 2
        kp = warp % 2                                    # the warp's key half of each tile
        qf = cute.make_rmem_tensor(cute.make_layout(32), Int32)
        o = cute.make_rmem_tensor(cute.make_layout(64), Float32)
        st = cute.make_rmem_tensor(cute.make_layout(8), Float32)     # per m-tile: m0, m1, l0, l1
        b = b0
        more = t1 > t0                                   # the span is non-empty: loop over its requests
        while more:
            cb0 = ptx.lds_b32(cum + b * 4)
            cb1 = ptx.lds_b32(cum + (b + 1) * 4)
            ta = t0 if t0 > cb0 else cb0
            tz = t1 if t1 < cb1 else cb1
            seqlen = ptx.ld_b32(seqlens + Int64(b) * 4)
            self._load_q(qf, q8, b, kh, lane)
            for e in cutlass.range_constexpr(64):
                o[e] = Float32(0.0)
            for mt in cutlass.range_constexpr(2):
                st[mt * 4 + 0] = Float32(NEG)
                st[mt * 4 + 1] = Float32(NEG)
                st[mt * 4 + 2] = Float32(0.0)
                st[mt * 4 + 3] = Float32(0.0)
            t = ta
            if ((t - t0) % 2) != grp:
                t = t + 1
            while t < tz:
                u = t - t0                                   # span-local tile index (as the producer's)
                s = u % NST
                ph = (u // NST) & 1
                ptx.mbar_wait(bars + s * 8, ph)
                valid = seqlen - (t - cb0) * PAGE
                self._tile(qf, o, st, lane, kh, kp, ring + s * STAGE_BYTES, valid, scale_log2)
                cute.arch.sync_warp()                    # every lane's reads of the stage are done
                if lane == 0:
                    ptx.mbar_arrive(bars + (NST + s) * 8)
                t = t + 2
            self._finish(o, st, lane, kh, 4 * (cta + b) + 2 * grp + kp, part_o, part_ml)
            more = cb1 < t1                              # another request follows in the span
            b = b + 1


class Merge3:
    """out[b * 7 + i, (4 kh + j) * 64 + d] from the request's partials: slots 2 (c + b) + g for the CTAs c whose
    spans overlap its tiles and both groups g. Grid (bs, 2): 128 threads, thread (slot m = t // 4, dims 16 (t % 4))."""
    threads = 128

    def __init__(self, G: int):
        self.G = G

    @cute.jit
    def __call__(self, dummy: cute.Tensor, part_o: Int64, part_ml: Int64, seqlens: Int64, out: Int64, bs: Int32,
                 stream):
        self.kernel(part_o, part_ml, seqlens, out, bs).launch(grid=[bs, 2, 1], block=[self.threads, 1, 1],
                                                              stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, part_o: Int64, part_ml: Int64, seqlens: Int64, out: Int64, bs: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        b, kh, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        cum = smem.allocate_array(Int32, MAX_BS + 2, byte_alignment=16).toint()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        scan_lengths(seqlens, bs, cum, tidx)
        cute.arch.barrier()
        T = ptx.lds_b32(cum + bs * 4)
        x0 = ptx.lds_b32(cum + b * 4)
        x1 = ptx.lds_b32(cum + (b + 1) * 4) - 1
        G = Int32(self.G)
        c_lo = (x0 * G) // T
        while (c_lo + 1) * T // G <= x0:
            c_lo = c_lo + 1
        while c_lo * T // G > x0:
            c_lo = c_lo - 1
        c_hi = (x1 * G) // T
        while (c_hi + 1) * T // G <= x1:
            c_hi = c_hi + 1
        while c_hi * T // G > x1:
            c_hi = c_hi - 1
        m = tidx // 4
        dg = tidx % 4
        j = m // 7
        i = m - j * 7
        # partial slots in batches of 4 CTAs (8 slots): every batch's loads issued before any use. A CTA whose span
        # is empty never wrote its slots: its (m, l) are forced to (-inf, 0) and its O is skipped.
        M = Float32(NEG)
        c = c_lo
        while c <= c_hi:
            mls = []
            for k in cutlass.range_constexpr(2):
                for sq in cutlass.range_constexpr(NSLOTS):
                    cc = c + k
                    ccl = cc if cc <= c_hi else c_hi
                    seg = Int64(NSLOTS * (ccl + b) + sq) * 2 + Int64(kh)
                    mls.append(ptx.ld_v2_f32(part_ml + seg * (MAX_SLOTS * 8) + Int64(m) * 8))
            for k in cutlass.range_constexpr(2):
                cc = c + k
                in_range = cc <= c_hi
                non_empty = (cc * T) // G < ((cc + 1) * T) // G
                for sq in cutlass.range_constexpr(NSLOTS):
                    mv = mls[k * NSLOTS + sq][0]
                    mv = mv if in_range else Float32(NEG)
                    mv = mv if non_empty else Float32(NEG)
                    M = ptx.fmax(M, mv)
            c = c + 2
        acc = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        for e in cutlass.range_constexpr(16):
            acc[e] = Float32(0.0)
        L = Float32(0.0)
        c = c_lo
        while c <= c_hi:
            mls = []
            ovs = []
            for k in cutlass.range_constexpr(2):
                for sq in cutlass.range_constexpr(NSLOTS):
                    cc = c + k
                    ccl = cc if cc <= c_hi else c_hi
                    seg = Int64(NSLOTS * (ccl + b) + sq) * 2 + Int64(kh)
                    mls.append(ptx.ld_v2_f32(part_ml + seg * (MAX_SLOTS * 8) + Int64(m) * 8))
                    ob = part_o + seg * (MAX_SLOTS * 64 * 4) + Int64(m * 64 + dg * 16) * 4
                    for q in cutlass.range_constexpr(4):
                        ovs.append(ptx.ld_v4_f32(ob + q * 16))
            for k in cutlass.range_constexpr(2):
                cc = c + k
                in_range = cc <= c_hi
                non_empty = (cc * T) // G < ((cc + 1) * T) // G
                for sq in cutlass.range_constexpr(NSLOTS):
                    ii = k * NSLOTS + sq                   # (not ``i``: the draft-row index of the store)
                    w = ptx.ex2(mls[ii][0] - M)
                    w = w if in_range else Float32(0.0)
                    w = w if non_empty else Float32(0.0)
                    L = L + w * mls[ii][1]
                    for q in cutlass.range_constexpr(4):
                        v = ovs[ii * 4 + q]
                        for e in cutlass.range_constexpr(4):
                            acc[q * 4 + e] = acc[q * 4 + e] + w * v[e]
            c = c + 2
        if m < 28:
            inv = ptx.rcp(L)
            dst = out + (Int64(b * 7 + i) * 512 + Int64((kh * 4 + j) * 64 + dg * 16)) * 2
            words = []
            for q in cutlass.range_constexpr(8):
                words.append(ptx.pack_bf16x2(acc[2 * q] * inv, acc[2 * q + 1] * inv))
            ptx.st_v4_b32(dst, words[0], words[1], words[2], words[3])
            ptx.st_v4_b32(dst + 16, words[4], words[5], words[6], words[7])
