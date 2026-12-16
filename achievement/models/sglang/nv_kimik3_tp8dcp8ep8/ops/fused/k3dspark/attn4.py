"""trtllm-gen's FP8 generation kernel (its SASS) computes, per 128-key STEP: m_step = max of the step's scores per
query row, p = exp2(s c - m_step c + log2 448) rounded to E4M3 (the step's largest p is exactly 448), the running
accumulators O and l rescaled by 2^((m_prev - m_step) c) -- which exceeds 1 when the step max is lower -- and the
row sums from the unrounded f32 p. The quantization of a step therefore depends only on the step's own scores, so
the result is the same whatever the split over CTAs, as long as every step is whole: the flat schedule here is in
steps of 2 pages (128 keys, aligned to the request start), CTA c takes steps [c T / G, (c + 1) T / G).

Everything else is attn2: 12 warps (4 producers filling an 8-stage ring of raw E4M3 pages -- 2 stages per step --
and two consumer groups taking the even / odd steps of the span), ldmatrix E4M3 -> f16 fragments, mma.sync
m16n8k16, P as E4M3 -> f16 for the PV MMA, one unnormalized partial (O, m, l) per (CTA, request, group).
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import ptx

PAGE = 64
STEP = 2 * PAGE               # the softmax step of the baseline's kernel
ROW = 128                     # bytes per pool slot (both heads)
PAGE_BYTES = PAGE * ROW       # 8 KB: one page of K (or V)
STAGE_BYTES = 2 * PAGE_BYTES  # K page then V page
NST = 8                       # ring stages (pages): 4 steps in flight
NEG = float("-inf")
LOG2_448 = 8.807354922057604  # log2(448): the E4M3 maximum, the baseline's P scale
MAX_BS = 44
MAX_SLOTS = 32
NGROUPS = 2
CONSUMER_WARPS = 8
PRODUCER_THREADS = 128
THREADS = CONSUMER_WARPS * 32 + PRODUCER_THREADS
SEG_O_BYTES = 2 * MAX_SLOTS * 64 * 4
SEG_ML_BYTES = 2 * MAX_SLOTS * 2 * 4


@cute.jit
def scan_steps(seqlens: Int64, bs: Int32, cum: Int32, tidx: Int32):
    """cum[b] (shared, bs + 1 ints) = 128-key steps of requests 0 .. b - 1; warp 0 (bs <= 44: two values per lane)."""
    if tidx < 32:
        v0 = Int32(0)
        v1 = Int32(0)
        if tidx < bs:
            v0 = (ptx.ld_b32(seqlens + Int64(tidx) * 4) + STEP - 1) // STEP
        if tidx + 32 < bs:
            v1 = (ptx.ld_b32(seqlens + Int64(tidx + 32) * 4) + STEP - 1) // STEP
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


class Attention4:
    threads = THREADS

    def __init__(self, G: int):
        self.G = G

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
        scan_steps(seqlens, bs, cum, tidx)
        cute.arch.barrier()
        T = ptx.lds_b32(cum + bs * 4)
        t0 = (T * cta) // self.G
        t1 = (T * (cta + 1)) // self.G
        b0 = Int32(0)
        if t1 > t0:
            while ptx.lds_b32(cum + (b0 + 1) * 4) <= t0:
                b0 = b0 + 1
        if warp >= CONSUMER_WARPS:
            self._producer(tidx - CONSUMER_WARPS * 32, t0, t1, b0, cum, kc, vc, ptab, seqlens, W, ring, bars)
        else:
            self._consumer(tidx, t0, t1, b0, cum, q8, seqlens, part_o, part_ml, ring, bars, scale_log2, cta)

    # ------------------------------------------------------------------------------------------- producer
    @cute.jit
    def _copy_page(self, ptid: Int32, pg: Int32, stage: Int32, kc: Int64, vc: Int64):
        """Thread ptid copies chunks q = ptid + 128 k (k < 8) of the 1024 16-byte chunks of a stage: tensor q // 512
        (K, V), row (q % 512) // 8, chunk j = q % 8, swizzled with the row."""
        slot0 = Int64(pg) * PAGE
        for k in cutlass.range_constexpr(8):
            q = ptid + 128 * k
            tensor = q // 512
            r = (q % 512) // 8
            j = q % 8
            src = (kc if tensor == 0 else vc) + (slot0 + Int64(r)) * ROW + Int64(j * 16)
            dst = stage + tensor * PAGE_BYTES + r * ROW + ((j ^ (r % 8)) * 16)
            ptx.cp_async_16(dst, src)

    @cute.jit
    def _producer(self, ptid: Int32, t0: Int32, t1: Int32, b0: Int32, cum: Int32, kc: Int64, vc: Int64, ptab: Int64,
                  seqlens: Int64, W: Int32, ring: Int32, bars: Int32):
        b = b0
        t = t0
        # the two page ids of the first step, prefetched one step ahead; a step's second page is absent when the
        # request's page count is odd and the step is its last (pg < 0): the stage is then signalled empty-handed
        pga_next = Int32(0)
        pgb_next = Int32(-1)
        if t < t1:
            while ptx.lds_b32(cum + (b + 1) * 4) <= t:
                b = b + 1
            pi = 2 * (t - ptx.lds_b32(cum + b * 4))
            npg = (ptx.ld_b32(seqlens + Int64(b) * 4) + PAGE - 1) // PAGE
            pga_next = ptx.ld_b32(ptab + Int64(b * W + pi) * 4)
            if pi + 1 < npg:
                pgb_next = ptx.ld_b32(ptab + Int64(b * W + pi + 1) * 4)
        while t < t1:
            pga = pga_next
            pgb = pgb_next
            tn = t + 1
            if tn < t1:
                while ptx.lds_b32(cum + (b + 1) * 4) <= tn:
                    b = b + 1
                pi = 2 * (tn - ptx.lds_b32(cum + b * 4))
                npg = (ptx.ld_b32(seqlens + Int64(b) * 4) + PAGE - 1) // PAGE
                pga_next = ptx.ld_b32(ptab + Int64(b * W + pi) * 4)
                pgb_next = Int32(-1)
                if pi + 1 < npg:
                    pgb_next = ptx.ld_b32(ptab + Int64(b * W + pi + 1) * 4)
            u = t - t0                                          # span-local step index
            for h in cutlass.range_constexpr(2):
                x = 2 * u + h                                   # span-local page index: stage, phase
                s = x % NST
                ph = (x // NST) & 1
                if x >= NST:
                    ptx.mbar_wait(bars + (NST + s) * 8, ph ^ 1)   # the group released this stage (page x - NST)
                pg = pga if h == 0 else pgb
                if pg >= 0:
                    self._copy_page(ptid, pg, ring + s * STAGE_BYTES, kc, vc)
                ptx.cp_async_mbar_arrive_noinc(bars + s * 8)
            t = t + 1

    # ------------------------------------------------------------------------------------------- consumer
    @cute.jit
    def _load_q(self, qf, q8: Int64, b: Int32, kh: Int32, mt: Int32, lane: Int32):
        g = lane // 4
        c = lane % 4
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
                qf[ks * 4 + half] = lo
                qf[ks * 4 + 2 + half] = hi

    @cute.jit
    def _scores(self, qf, sacc, lane: Int32, kh: Int32, kst: Int32, valid: Int32):
        """S = Q K^T of one page into sacc[32] (n-tile nt: elements 4 nt .. 4 nt + 3: rows g / g + 8, keys 8 nt +
        2 c, + 1), keys >= valid masked to -inf."""
        c = lane % 4
        mi = lane // 8
        r8 = lane % 8
        for p in cutlass.range_constexpr(4):
            acc0 = [Float32(0.0)] * 4
            acc1 = [Float32(0.0)] * 4
            for cp in cutlass.range_constexpr(2):
                key = 16 * p + 8 * (mi % 2) + r8
                ch = 4 * kh + 2 * cp + (mi // 2)
                a = kst + key * ROW + ((ch ^ (key % 8)) * 16)
                m0, m1, m2, m3 = ptx.ldmatrix_x4(a)
                b00, b01 = ptx.e4m3x4_to_f16x2x2(m0)
                b10, b11 = ptx.e4m3x4_to_f16x2x2(m1)
                b20, b21 = ptx.e4m3x4_to_f16x2x2(m2)
                b30, b31 = ptx.e4m3x4_to_f16x2x2(m3)
                ks = 2 * cp
                acc0 = list(ptx.mma_f16(qf[ks * 4], qf[ks * 4 + 1], qf[ks * 4 + 2], qf[ks * 4 + 3], b00, b01,
                                        acc0[0], acc0[1], acc0[2], acc0[3]))
                acc1 = list(ptx.mma_f16(qf[ks * 4], qf[ks * 4 + 1], qf[ks * 4 + 2], qf[ks * 4 + 3], b10, b11,
                                        acc1[0], acc1[1], acc1[2], acc1[3]))
                ks = 2 * cp + 1
                acc0 = list(ptx.mma_f16(qf[ks * 4], qf[ks * 4 + 1], qf[ks * 4 + 2], qf[ks * 4 + 3], b20, b21,
                                        acc0[0], acc0[1], acc0[2], acc0[3]))
                acc1 = list(ptx.mma_f16(qf[ks * 4], qf[ks * 4 + 1], qf[ks * 4 + 2], qf[ks * 4 + 3], b30, b31,
                                        acc1[0], acc1[1], acc1[2], acc1[3]))
            for e in cutlass.range_constexpr(4):
                sacc[(2 * p) * 4 + e] = acc0[e]
                sacc[(2 * p + 1) * 4 + e] = acc1[e]
        if valid < PAGE:
            neg = Float32(NEG)
            for nt in cutlass.range_constexpr(8):
                k = nt * 8 + c * 2
                ok0 = k < valid
                ok1 = k + 1 < valid
                sacc[nt * 4 + 0] = sacc[nt * 4 + 0] if ok0 else neg
                sacc[nt * 4 + 1] = sacc[nt * 4 + 1] if ok1 else neg
                sacc[nt * 4 + 2] = sacc[nt * 4 + 2] if ok0 else neg
                sacc[nt * 4 + 3] = sacc[nt * 4 + 3] if ok1 else neg

    @cute.jit
    def _probs_pv(self, sacc, o, lane: Int32, kh: Int32, vst: Int32, scale_log2: Float32, nm0: Float32,
                  nm1: Float32):
        """P = E4M3(exp2(s c + nm)) as f16 pairs, O += P V from the V page at vst; returns the two rows' sums of
        the unrounded f32 p."""
        mi = lane // 8
        r8 = lane % 8
        pf = []
        la0 = Float32(0.0)
        lb0 = Float32(0.0)
        la1 = Float32(0.0)
        lb1 = Float32(0.0)
        for nt in cutlass.range_constexpr(8):
            x0, x1 = ptx.ffma2(sacc[nt * 4 + 0], sacc[nt * 4 + 1], scale_log2, scale_log2, nm0, nm0)
            x2, x3 = ptx.ffma2(sacc[nt * 4 + 2], sacc[nt * 4 + 3], scale_log2, scale_log2, nm1, nm1)
            q0, p0, p1 = ptx.ex2x2_e4m3_f16x2(x0, x1)
            q1, p2, p3 = ptx.ex2x2_e4m3_f16x2(x2, x3)
            la0, lb0 = ptx.fadd2(la0, lb0, p0, p1)
            la1, lb1 = ptx.fadd2(la1, lb1, p2, p3)
            pf.append((q0, q1))
        for kk in cutlass.range_constexpr(4):
            pa0, pa1 = pf[2 * kk]
            pa2, pa3 = pf[2 * kk + 1]
            for cp in cutlass.range_constexpr(2):
                key = 16 * kk + 8 * (mi % 2) + r8
                ch = 4 * kh + 2 * cp + (mi // 2)
                a = vst + key * ROW + ((ch ^ (key % 8)) * 16)
                m0, m1, m2, m3 = ptx.ldmatrix_x4_trans(a)
                for h in cutlass.range_constexpr(2):
                    lo = m0 if h == 0 else m2
                    hi = m1 if h == 0 else m3
                    ev0 = ptx.e4m3x2_to_f16x2(ptx.prmt(lo, lo, Int32(0x0020)))
                    od0 = ptx.e4m3x2_to_f16x2(ptx.prmt(lo, lo, Int32(0x0031)))
                    ev1 = ptx.e4m3x2_to_f16x2(ptx.prmt(hi, hi, Int32(0x0020)))
                    od1 = ptx.e4m3x2_to_f16x2(ptx.prmt(hi, hi, Int32(0x0031)))
                    de = (2 * cp + h) * 2
                    do = de + 1
                    r0 = ptx.mma_f16(pa0, pa1, pa2, pa3, ev0, ev1, o[de * 4], o[de * 4 + 1], o[de * 4 + 2],
                                     o[de * 4 + 3])
                    r1 = ptx.mma_f16(pa0, pa1, pa2, pa3, od0, od1, o[do * 4], o[do * 4 + 1], o[do * 4 + 2],
                                     o[do * 4 + 3])
                    for e in cutlass.range_constexpr(4):
                        o[de * 4 + e] = r0[e]
                        o[do * 4 + e] = r1[e]
        return la0 + lb0, la1 + lb1

    @cute.jit
    def _finish(self, o, st, lane: Int32, kh: Int32, mt: Int32, slot: Int32, part_o: Int64, part_ml: Int64):
        g = lane // 4
        c = lane % 4
        l0 = st[2]
        l1 = st[3]
        for msk in (1, 2):
            l0 = l0 + ptx.shfl_xor_f32(l0, Int32(msk))
            l1 = l1 + ptx.shfl_xor_f32(l1, Int32(msk))
        base = part_o + (Int64(slot) * 2 + Int64(kh)) * (MAX_SLOTS * 64 * 4)
        row0 = Int64(mt * 16 + g)
        for ch in cutlass.range_constexpr(4):
            de = ch * 2
            do = de + 1
            col = Int64(ch * 16 + c * 4)
            ptx.st_v4_f32(base + (row0 * 64 + col) * 4, o[de * 4], o[do * 4], o[de * 4 + 1], o[do * 4 + 1])
            ptx.st_v4_f32(base + ((row0 + 8) * 64 + col) * 4, o[de * 4 + 2], o[do * 4 + 2], o[de * 4 + 3],
                          o[do * 4 + 3])
        if c == 0:
            mlb = part_ml + (Int64(slot) * 2 + Int64(kh)) * (MAX_SLOTS * 8)
            ptx.st_v2_f32(mlb + row0 * 8, st[0], l0)
            ptx.st_v2_f32(mlb + (row0 + 8) * 8, st[1], l1)

    @cute.jit
    def _consumer(self, tidx: Int32, t0: Int32, t1: Int32, b0: Int32, cum: Int32, q8: Int64, seqlens: Int64,
                  part_o: Int64, part_ml: Int64, ring: Int32, bars: Int32, scale_log2: Float32, cta: Int32):
        lane = tidx % 32
        warp = tidx // 32
        grp = warp // 4
        kh = (warp % 4) // 2
        mt = warp % 2
        qf = cute.make_rmem_tensor(cute.make_layout(16), Int32)
        o = cute.make_rmem_tensor(cute.make_layout(32), Float32)
        sa = cute.make_rmem_tensor(cute.make_layout(32), Float32)     # scores of the step's first page
        sb = cute.make_rmem_tensor(cute.make_layout(32), Float32)     # ... and second page
        st = cute.make_rmem_tensor(cute.make_layout(4), Float32)      # m0, m1 (scaled, the last step's), l0, l1
        neg = Float32(NEG)
        b = b0
        more = t1 > t0
        while more:
            cb0 = ptx.lds_b32(cum + b * 4)
            cb1 = ptx.lds_b32(cum + (b + 1) * 4)
            ta = t0 if t0 > cb0 else cb0
            tz = t1 if t1 < cb1 else cb1
            seqlen = ptx.ld_b32(seqlens + Int64(b) * 4)
            self._load_q(qf, q8, b, kh, mt, lane)
            for e in cutlass.range_constexpr(32):
                o[e] = Float32(0.0)
            st[0] = neg
            st[1] = neg
            st[2] = Float32(0.0)
            st[3] = Float32(0.0)
            t = ta
            if ((t - t0) % 2) != grp:
                t = t + 1
            while t < tz:
                u = t - t0
                xa = 2 * u
                xb = 2 * u + 1
                s_a = xa % NST
                s_b = xb % NST
                rem = seqlen - (t - cb0) * STEP
                valid0 = rem if rem < PAGE else Int32(PAGE)
                valid1 = rem - PAGE                          # <= 0: the step has one page
                ptx.mbar_wait(bars + s_a * 8, (xa // NST) & 1)
                self._scores(qf, sa, lane, kh, ring + s_a * STAGE_BYTES, valid0)
                ptx.mbar_wait(bars + s_b * 8, (xb // NST) & 1)
                if valid1 > 0:
                    self._scores(qf, sb, lane, kh, ring + s_b * STAGE_BYTES, valid1)
                else:
                    for e in cutlass.range_constexpr(32):
                        sb[e] = neg
                # ---- the step's row maxima (raw scores), quad-reduced
                m0 = neg
                m1 = neg
                for nt in cutlass.range_constexpr(8):
                    m0 = ptx.fmax(m0, ptx.fmax(ptx.fmax(sa[nt * 4 + 0], sa[nt * 4 + 1]),
                                               ptx.fmax(sb[nt * 4 + 0], sb[nt * 4 + 1])))
                    m1 = ptx.fmax(m1, ptx.fmax(ptx.fmax(sa[nt * 4 + 2], sa[nt * 4 + 3]),
                                               ptx.fmax(sb[nt * 4 + 2], sb[nt * 4 + 3])))
                for msk in (1, 2):
                    m0 = ptx.fmax(m0, ptx.shfl_xor_f32(m0, Int32(msk)))
                    m1 = ptx.fmax(m1, ptx.shfl_xor_f32(m1, Int32(msk)))
                mn0 = m0 * scale_log2                          # the step's reference (scaled base-2 domain)
                mn1 = m1 * scale_log2
                a0 = ptx.ex2(st[0] - mn0)                      # > 1 when the step max is below the previous one
                a1 = ptx.ex2(st[1] - mn1)
                st[0] = mn0
                st[1] = mn1
                for dt in cutlass.range_constexpr(8):
                    o[dt * 4 + 0] = o[dt * 4 + 0] * a0
                    o[dt * 4 + 1] = o[dt * 4 + 1] * a0
                    o[dt * 4 + 2] = o[dt * 4 + 2] * a1
                    o[dt * 4 + 3] = o[dt * 4 + 3] * a1
                l0 = st[2] * a0
                l1 = st[3] * a1
                nm0 = Float32(LOG2_448) - mn0
                nm1 = Float32(LOG2_448) - mn1
                pa0, pa1 = self._probs_pv(sa, o, lane, kh, ring + s_a * STAGE_BYTES + PAGE_BYTES, scale_log2, nm0,
                                          nm1)
                cute.arch.sync_warp()
                if lane == 0:
                    ptx.mbar_arrive(bars + (NST + s_a) * 8)
                l0 = l0 + pa0
                l1 = l1 + pa1
                if valid1 > 0:
                    pb0, pb1 = self._probs_pv(sb, o, lane, kh, ring + s_b * STAGE_BYTES + PAGE_BYTES, scale_log2,
                                              nm0, nm1)
                    l0 = l0 + pb0
                    l1 = l1 + pb1
                cute.arch.sync_warp()
                if lane == 0:
                    ptx.mbar_arrive(bars + (NST + s_b) * 8)
                st[2] = l0
                st[3] = l1
                t = t + 2
            self._finish(o, st, lane, kh, mt, 2 * (cta + b) + grp, part_o, part_ml)
            more = cb1 < t1
            b = b + 1


class Merge4:
    """attn2.Merge2 with the step-based CTA schedule (the partial slots of request b: 2 (c + b) + g for the CTAs c
    whose step spans overlap its steps)."""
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
        scan_steps(seqlens, bs, cum, tidx)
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
        M = Float32(NEG)
        c = c_lo
        while c <= c_hi:
            mls = []
            for k in cutlass.range_constexpr(4):
                for grp in cutlass.range_constexpr(NGROUPS):
                    cc = c + k
                    ccl = cc if cc <= c_hi else c_hi
                    seg = Int64(2 * (ccl + b) + grp) * 2 + Int64(kh)
                    mls.append(ptx.ld_v2_f32(part_ml + seg * (MAX_SLOTS * 8) + Int64(m) * 8))
            for k in cutlass.range_constexpr(4):
                cc = c + k
                in_range = cc <= c_hi
                non_empty = (cc * T) // G < ((cc + 1) * T) // G
                for grp in cutlass.range_constexpr(NGROUPS):
                    mv = mls[k * NGROUPS + grp][0]
                    mv = mv if in_range else Float32(NEG)
                    mv = mv if non_empty else Float32(NEG)
                    M = ptx.fmax(M, mv)
            c = c + 4
        acc = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        for e in cutlass.range_constexpr(16):
            acc[e] = Float32(0.0)
        L = Float32(0.0)
        c = c_lo
        while c <= c_hi:
            mls = []
            ovs = []
            for k in cutlass.range_constexpr(4):
                for grp in cutlass.range_constexpr(NGROUPS):
                    cc = c + k
                    ccl = cc if cc <= c_hi else c_hi
                    seg = Int64(2 * (ccl + b) + grp) * 2 + Int64(kh)
                    mls.append(ptx.ld_v2_f32(part_ml + seg * (MAX_SLOTS * 8) + Int64(m) * 8))
                    ob = part_o + seg * (MAX_SLOTS * 64 * 4) + Int64(m * 64 + dg * 16) * 4
                    for q in cutlass.range_constexpr(4):
                        ovs.append(ptx.ld_v4_f32(ob + q * 16))
            for k in cutlass.range_constexpr(4):
                cc = c + k
                in_range = cc <= c_hi
                non_empty = (cc * T) // G < ((cc + 1) * T) // G
                for grp in cutlass.range_constexpr(NGROUPS):
                    ii = k * NGROUPS + grp
                    w = ptx.ex2(mls[ii][0] - M)
                    w = w if in_range else Float32(0.0)
                    w = w if non_empty else Float32(0.0)
                    L = L + w * mls[ii][1]
                    for q in cutlass.range_constexpr(4):
                        v = ovs[ii * 4 + q]
                        for e in cutlass.range_constexpr(4):
                            acc[q * 4 + e] = acc[q * 4 + e] + w * v[e]
            c = c + 4
        if m < 28:
            inv = ptx.rcp(L)
            dst = out + (Int64(b * 7 + i) * 512 + Int64((kh * 4 + j) * 64 + dg * 16)) * 2
            words = []
            for q in cutlass.range_constexpr(8):
                words.append(ptx.pack_bf16x2(acc[2 * q] * inv, acc[2 * q + 1] * inv))
            ptx.st_v4_b32(dst, words[0], words[1], words[2], words[3])
            ptx.st_v4_b32(dst + 16, words[4], words[5], words[6], words[7])
