"""The draft's paged FP8 attention (CuTe DSL, inline-PTX mma.sync) and the merge of its split partials.

Per rank and layer: 2 KV heads, 4 query heads each, 7 draft rows per request, head 64, page 64, E4M3 K / V in
the pool ([slots, 2, 64]), E4M3 Q [rows, 8, 64]; every row attends over the whole [0, S + 7) of its request
(bidirectional in the block). The work of the whole batch is one flat list of 64-key tiles (one page each, both KV
heads); CTA c takes tiles [c T / G, (c + 1) T / G) -- equal work whatever the length distribution -- and writes one
unnormalized partial (O f32, row max m, row sum l) per request it touches into slot c + b. ``Merge`` combines a
request's partials (LSE-weighted) and writes the BF16 attention output [rows, 512].

CTA: 256 threads. Warps 4-7 are producers: they load a tile's four E4M3 pages (K / V of both heads, 16 KB) with
16-byte loads two tiles ahead (register staging), convert them exactly to FP16 into a double-buffered shared tile
(row stride 144 B: ldmatrix conflict-free), zero the keys past the request's length. Warps 0-3 are the MMA warps:
warp w handles KV head w // 2 and the 16 M slots 16 (w % 2) .. of the 28 (query head j, draft row i) pairs
(slot m = 7 j + i, 28..31 padding): S = Q K^T by mma.sync m16n8k16 (FP16 operands exact in E4M3, f32
accumulate; B fragments by ldmatrix), online softmax in the base-2 domain (scale 1 / 8 folded), P as FP16 straight
from the S fragments (the FA2 register reuse), O += P V with V^T fragments by ldmatrix.trans.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import ptx

PAGE = 64
TS = 144                      # FP16 tile row stride in bytes (64 dims * 2 + 16 padding)
TILE_BYTES = PAGE * TS        # one FP16 [64 keys][64 dims] tile
NEG = float("-inf")
MAX_BS = 44
MAX_SLOTS = 32                # M slots per KV head (28 valid)
LOG2E = 1.4426950408889634
BAR_FULL0, BAR_FULL1, BAR_EMPTY0, BAR_EMPTY1 = 1, 2, 3, 4
SEG_O_BYTES = 2 * MAX_SLOTS * 64 * 4      # per segment slot: [2 heads][32 slots][64] f32
SEG_ML_BYTES = 2 * MAX_SLOTS * 2 * 4      # [2 heads][32 slots][m, l]


@cute.jit
def _scan_lengths(seqlens: Int64, bs: Int32, cum: Int32, tidx: Int32):
    """cum[b] (shared, bs + 1 ints) = tiles of requests 0 .. b - 1 (64-key tiles, ceil(len / 64)); warp 0 does it
    (bs <= 44 < 64: two values per lane), the others wait at the barrier the caller issues."""
    if tidx < 32:
        v0 = Int32(0)
        v1 = Int32(0)
        if tidx < bs:
            v0 = (ptx.ld_b32(seqlens + Int64(tidx) * 4) + PAGE - 1) // PAGE
        if tidx + 32 < bs:
            v1 = (ptx.ld_b32(seqlens + Int64(tidx + 32) * 4) + PAGE - 1) // PAGE
        # inclusive scans (Hillis-Steele with shfl.up)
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
        if tidx + 32 < 64:
            if tidx + 33 <= bs:
                ptx.sts_b32(cum + (tidx + 33) * 4, s1)


class Attention:
    threads = 256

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
        lane = tidx % 32
        warp = tidx // 32
        smem = cutlass.utils.SmemAllocator()
        tiles = smem.allocate_array(cutlass.Int8, 2 * 4 * TILE_BYTES, byte_alignment=128).toint()
        cum = smem.allocate_array(Int32, MAX_BS + 2, byte_alignment=16).toint()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        _scan_lengths(seqlens, bs, cum, tidx)
        cute.arch.barrier()
        T = ptx.lds_b32(cum + bs * 4)
        t0 = (T * cta) // self.G
        t1 = (T * (cta + 1)) // self.G
        n = t1 - t0
        # the request holding tile t0 (an empty span skips the search: cum[bs + 1] is not defined)
        b0 = Int32(0)
        if n > 0:
            while ptx.lds_b32(cum + (b0 + 1) * 4) <= t0:
                b0 = b0 + 1
        if warp >= 4:
            self._producer(tidx - 128, t0, n, b0, cum, kc, vc, ptab, seqlens, W, tiles)
        else:
            self._consumer(tidx, t0, n, b0, cum, q8, seqlens, part_o, part_ml, tiles, scale_log2, cta)

    # ------------------------------------------------------------------------------------------- producer
    @cute.jit
    def _issue(self, regs, k0: cutlass.Constexpr[int], ptid: Int32, t: Int32, b: Int32, lt: Int32, kc: Int64,
               vc: Int64, ptab: Int64, W: Int32):
        """Loads of tile t (request b, local tile lt) into regs[k0 .. k0 + 32): 8 chunks of 16 bytes per thread."""
        page = ptx.ld_b32(ptab + Int64(b * W + lt) * 4)
        slot0 = Int64(page) * PAGE
        for k in cutlass.range_constexpr(8):
            idx = (k % 2) * 128 + ptid                   # 0..255 within the tensor: row idx // 4, chunk idx % 4
            r = idx // 4
            j = idx % 4
            tensor = k // 2                              # 0: K head 0, 1: K head 1, 2: V head 0, 3: V head 1
            base = kc if tensor < 2 else vc
            kh = tensor % 2
            addr = base + (slot0 + Int64(r)) * 128 + Int64(kh * 64 + j * 16)
            w0, w1, w2, w3 = ptx.ld_v4_b32(addr)
            regs[k0 + 4 * k + 0] = w0
            regs[k0 + 4 * k + 1] = w1
            regs[k0 + 4 * k + 2] = w2
            regs[k0 + 4 * k + 3] = w3

    @cute.jit
    def _convert(self, regs, k0: cutlass.Constexpr[int], ptid: Int32, valid: Int32, dst: Int32):
        """regs[k0 ..] (the tile's E4M3 chunks) -> FP16 tiles at dst (4 tiles: K0, K1, V0, V1), keys >= valid zeroed."""
        for k in cutlass.range_constexpr(8):
            idx = (k % 2) * 128 + ptid
            r = idx // 4
            j = idx % 4
            tensor = k // 2
            ok = r < valid
            out = []
            for e in cutlass.range_constexpr(4):
                w = regs[k0 + 4 * k + e]
                lo, hi = ptx.e4m3x4_to_f16x2x2(w)
                out.append(lo if ok else Int32(0))
                out.append(hi if ok else Int32(0))
            a = dst + tensor * TILE_BYTES + r * TS + j * 32
            ptx.sts_v4_b32(a, out[0], out[1], out[2], out[3])
            ptx.sts_v4_b32(a + 16, out[4], out[5], out[6], out[7])

    @cute.jit
    def _tile_req(self, t: Int32, b: Int32, cum: Int32):
        """Advance b until tile t belongs to request b; returns (b, local tile)."""
        while ptx.lds_b32(cum + (b + 1) * 4) <= t:
            b = b + 1
        return b, t - ptx.lds_b32(cum + b * 4)

    @cute.jit
    def _producer(self, ptid: Int32, t0: Int32, n: Int32, b0: Int32, cum: Int32, kc: Int64, vc: Int64, ptab: Int64,
                  seqlens: Int64, W: Int32, tiles: Int32):
        regs = cute.make_rmem_tensor(cute.make_layout(64), Int32)
        b = b0
        # prologue: tiles 0 and 1 in flight
        if n > 0:
            b, lt = self._tile_req(t0, b, cum)
            self._issue(regs, 0, ptid, t0, b, lt, kc, vc, ptab, W)
        if n > 1:
            b, lt = self._tile_req(t0 + 1, b, cum)
            self._issue(regs, 32, ptid, t0 + 1, b, lt, kc, vc, ptab, W)
        bc = b0                                           # the consumer-side request pointer for the converts
        i = Int32(0)
        while i < n:
            # ---- even tile i (register set 0, smem slot 0)
            if i >= 2:
                cute.arch.barrier(barrier_id=BAR_EMPTY0, number_of_threads=self.threads)
            bc, lt = self._tile_req(t0 + i, bc, cum)
            valid = ptx.ld_b32(seqlens + Int64(bc) * 4) - lt * PAGE
            self._convert(regs, 0, ptid, valid, tiles)
            cute.arch.barrier_arrive(barrier_id=BAR_FULL0, number_of_threads=self.threads)
            if i + 2 < n:
                b, lt2 = self._tile_req(t0 + i + 2, b, cum)
                self._issue(regs, 0, ptid, t0 + i + 2, b, lt2, kc, vc, ptab, W)
            # ---- odd tile i + 1 (register set 1, smem slot 1)
            if i + 1 < n:
                if i + 1 >= 2:
                    cute.arch.barrier(barrier_id=BAR_EMPTY1, number_of_threads=self.threads)
                bc, lt = self._tile_req(t0 + i + 1, bc, cum)
                valid = ptx.ld_b32(seqlens + Int64(bc) * 4) - lt * PAGE
                self._convert(regs, 32, ptid, valid, tiles + 4 * TILE_BYTES)
                cute.arch.barrier_arrive(barrier_id=BAR_FULL1, number_of_threads=self.threads)
                if i + 3 < n:
                    b, lt3 = self._tile_req(t0 + i + 3, b, cum)
                    self._issue(regs, 32, ptid, t0 + i + 3, b, lt3, kc, vc, ptab, W)
            i = i + 2

    # ------------------------------------------------------------------------------------------- consumer
    @cute.jit
    def _load_q(self, qf, q8: Int64, b: Int32, kh: Int32, mt: Int32, lane: Int32):
        """A fragments of Q for the 16 slots of m-tile mt (rows g, g + 8 of the lane's quad), 4 k-steps."""
        g = lane // 4
        c = lane % 4
        for half in cutlass.range_constexpr(2):
            m = mt * 16 + g + half * 8
            j = m // 7
            i = m - j * 7
            row = q8 + (Int64(b * 7 + i) * 8 + Int64(kh * 4 + j)) * 64
            for s in cutlass.range_constexpr(4):
                v0 = Int32(0)
                v1 = Int32(0)
                if m < 28:
                    v0 = ptx.e4m3x2_to_f16x2(ptx.ld_u16(row + Int64(s * 16 + c * 2)))
                    v1 = ptx.e4m3x2_to_f16x2(ptx.ld_u16(row + Int64(s * 16 + c * 2 + 8)))
                qf[s * 4 + half] = v0           # a0 (half 0) / a1 (half 1): k 2c, 2c+1
                qf[s * 4 + 2 + half] = v1       # a2 / a3: k 2c + 8, 2c + 9

    @cute.jit
    def _tile(self, qf, o, st, lane: Int32, kh: Int32, tbase: Int32, valid: Int32, scale_log2: Float32):
        """One 64-key tile from the FP16 tiles at tbase (K kh at + kh * TILE_BYTES, V kh at + (2 + kh) * ...)."""
        g = lane // 4
        c = lane % 4
        mi = lane // 8
        r = lane % 8
        kt = tbase + kh * TILE_BYTES
        vt = tbase + (2 + kh) * TILE_BYTES
        # ---- S = Q K^T: 8 n-tiles (8 keys each) x 4 k-steps
        s = []
        for p in cutlass.range_constexpr(4):            # n-tile pair p: n-tiles 2p, 2p+1
            acc0 = [Float32(0.0)] * 4
            acc1 = [Float32(0.0)] * 4
            for ks in cutlass.range_constexpr(4):
                # matrices: (nt 2p, dims 16ks..), (2p, +8), (2p+1, ..), (2p+1, +8)
                key = (2 * p + mi // 2) * 8 + r
                a = kt + key * TS + (16 * ks + 8 * (mi % 2)) * 2
                b0, b1, b2, b3 = ptx.ldmatrix_x4(a)
                acc0 = list(ptx.mma_f16(qf[ks * 4], qf[ks * 4 + 1], qf[ks * 4 + 2], qf[ks * 4 + 3], b0, b1,
                                        acc0[0], acc0[1], acc0[2], acc0[3]))
                acc1 = list(ptx.mma_f16(qf[ks * 4], qf[ks * 4 + 1], qf[ks * 4 + 2], qf[ks * 4 + 3], b2, b3,
                                        acc1[0], acc1[1], acc1[2], acc1[3]))
            s.append(acc0)
            s.append(acc1)
        # ---- mask + scale (base 2), row maxima
        neg = Float32(NEG)
        m0 = neg
        m1 = neg
        for nt in cutlass.range_constexpr(8):
            k = nt * 8 + c * 2
            ok0 = k < valid
            ok1 = k + 1 < valid
            s[nt][0] = s[nt][0] * scale_log2 if ok0 else neg
            s[nt][1] = s[nt][1] * scale_log2 if ok1 else neg
            s[nt][2] = s[nt][2] * scale_log2 if ok0 else neg
            s[nt][3] = s[nt][3] * scale_log2 if ok1 else neg
            m0 = ptx.fmax(m0, ptx.fmax(s[nt][0], s[nt][1]))
            m1 = ptx.fmax(m1, ptx.fmax(s[nt][2], s[nt][3]))
        for msk in (1, 2):
            m0 = ptx.fmax(m0, ptx.shfl_xor_f32(m0, Int32(msk)))
            m1 = ptx.fmax(m1, ptx.shfl_xor_f32(m1, Int32(msk)))
        mo0 = st[0]
        mo1 = st[1]
        mn0 = ptx.fmax(mo0, m0)
        mn1 = ptx.fmax(mo1, m1)
        a0 = ptx.ex2(mo0 - mn0)
        a1 = ptx.ex2(mo1 - mn1)
        st[0] = mn0
        st[1] = mn1
        l0 = st[2] * a0
        l1 = st[3] * a1
        for dt in cutlass.range_constexpr(8):
            o[dt * 4 + 0] = o[dt * 4 + 0] * a0
            o[dt * 4 + 1] = o[dt * 4 + 1] * a0
            o[dt * 4 + 2] = o[dt * 4 + 2] * a1
            o[dt * 4 + 3] = o[dt * 4 + 3] * a1
        # ---- P = exp2(s - m) as FP16 A fragments (k-step kt covers n-tiles 2kt, 2kt+1)
        pf = []
        for nt in cutlass.range_constexpr(8):
            p0 = ptx.ex2(s[nt][0] - mn0)
            p1 = ptx.ex2(s[nt][1] - mn0)
            p2 = ptx.ex2(s[nt][2] - mn1)
            p3 = ptx.ex2(s[nt][3] - mn1)
            l0 = l0 + p0
            l0 = l0 + p1
            l1 = l1 + p2
            l1 = l1 + p3
            pf.append((ptx.pack_f16x2(p0, p1), ptx.pack_f16x2(p2, p3)))
        st[2] = l0
        st[3] = l1
        # ---- O += P V: 4 k-steps (16 keys) x 8 dim tiles, V^T fragments by ldmatrix.trans
        for ks in cutlass.range_constexpr(4):
            pa0, pa1 = pf[2 * ks]           # rows g / g+8, keys 16ks + 2c..
            pa2, pa3 = pf[2 * ks + 1]       # keys 16ks + 8 + 2c..
            for dp in cutlass.range_constexpr(4):       # dim-tile pair dp: dims 16dp.., 16dp + 8..
                key = 16 * ks + 8 * (mi % 2) + r
                dim = 16 * dp + 8 * (mi // 2)
                a = vt + key * TS + dim * 2
                b0, b1, b2, b3 = ptx.ldmatrix_x4_trans(a)
                d0 = 2 * dp
                d1 = 2 * dp + 1
                r0 = ptx.mma_f16(pa0, pa1, pa2, pa3, b0, b1, o[d0 * 4], o[d0 * 4 + 1], o[d0 * 4 + 2], o[d0 * 4 + 3])
                r1 = ptx.mma_f16(pa0, pa1, pa2, pa3, b2, b3, o[d1 * 4], o[d1 * 4 + 1], o[d1 * 4 + 2], o[d1 * 4 + 3])
                for e in cutlass.range_constexpr(4):
                    o[d0 * 4 + e] = r0[e]
                    o[d1 * 4 + e] = r1[e]

    @cute.jit
    def _finish(self, o, st, lane: Int32, kh: Int32, mt: Int32, seg: Int32, part_o: Int64, part_ml: Int64):
        """Write the segment's partial: O (unnormalized), m, l (quad-reduced) for the warp's 16 slots."""
        g = lane // 4
        c = lane % 4
        l0 = st[2]
        l1 = st[3]
        for msk in (1, 2):
            l0 = l0 + ptx.shfl_xor_f32(l0, Int32(msk))
            l1 = l1 + ptx.shfl_xor_f32(l1, Int32(msk))
        base = part_o + (Int64(seg) * 2 + Int64(kh)) * (MAX_SLOTS * 64 * 4)
        row0 = Int64(mt * 16 + g)
        for dt in cutlass.range_constexpr(8):
            col = Int64(dt * 8 + c * 2)
            ptx.st_v2_f32(base + (row0 * 64 + col) * 4, o[dt * 4], o[dt * 4 + 1])
            ptx.st_v2_f32(base + ((row0 + 8) * 64 + col) * 4, o[dt * 4 + 2], o[dt * 4 + 3])
        if c == 0:
            mlb = part_ml + (Int64(seg) * 2 + Int64(kh)) * (MAX_SLOTS * 8)
            ptx.st_v2_f32(mlb + row0 * 8, st[0], l0)
            ptx.st_v2_f32(mlb + (row0 + 8) * 8, st[1], l1)

    @cute.jit
    def _consumer(self, tidx: Int32, t0: Int32, n: Int32, b0: Int32, cum: Int32, q8: Int64, seqlens: Int64,
                  part_o: Int64, part_ml: Int64, tiles: Int32, scale_log2: Float32, cta: Int32):
        lane = tidx % 32
        warp = tidx // 32
        kh = warp // 2
        mt = warp % 2
        qf = cute.make_rmem_tensor(cute.make_layout(16), Int32)
        o = cute.make_rmem_tensor(cute.make_layout(32), Float32)
        st = cute.make_rmem_tensor(cute.make_layout(4), Float32)     # m0, m1, l0, l1
        b = b0
        if n > 0:
            self._load_q(qf, q8, b, kh, mt, lane)
        for e in cutlass.range_constexpr(32):
            o[e] = Float32(0.0)
        st[0] = Float32(NEG)
        st[1] = Float32(NEG)
        st[2] = Float32(0.0)
        st[3] = Float32(0.0)
        i = Int32(0)
        while i < n:
            t = t0 + i
            # segment change?
            if ptx.lds_b32(cum + (b + 1) * 4) <= t:
                self._finish(o, st, lane, kh, mt, cta + b, part_o, part_ml)
                while ptx.lds_b32(cum + (b + 1) * 4) <= t:
                    b = b + 1
                self._load_q(qf, q8, b, kh, mt, lane)
                for e in cutlass.range_constexpr(32):
                    o[e] = Float32(0.0)
                st[0] = Float32(NEG)
                st[1] = Float32(NEG)
                st[2] = Float32(0.0)
                st[3] = Float32(0.0)
            lt = t - ptx.lds_b32(cum + b * 4)
            valid = ptx.ld_b32(seqlens + Int64(b) * 4) - lt * PAGE
            if i % 2 == 0:
                cute.arch.barrier(barrier_id=BAR_FULL0, number_of_threads=self.threads)
                self._tile(qf, o, st, lane, kh, tiles, valid, scale_log2)
                cute.arch.barrier_arrive(barrier_id=BAR_EMPTY0, number_of_threads=self.threads)
            else:
                cute.arch.barrier(barrier_id=BAR_FULL1, number_of_threads=self.threads)
                self._tile(qf, o, st, lane, kh, tiles + 4 * TILE_BYTES, valid, scale_log2)
                cute.arch.barrier_arrive(barrier_id=BAR_EMPTY1, number_of_threads=self.threads)
            i = i + 1
        if n > 0:
            self._finish(o, st, lane, kh, mt, cta + b, part_o, part_ml)


class Merge:
    """out[b * 7 + i, (4 kh + j) * 64 + d] = sum_s w_s O_s / sum_s w_s l_s over the request's segments (slots
    c + b of the CTAs whose spans overlap its tiles), w_s = exp2(m_s - max m). Grid (bs, 2): 128 threads, thread
    (slot m = t // 4, dims 16 (t % 4) ..)."""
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
        _scan_lengths(seqlens, bs, cum, tidx)
        cute.arch.barrier()
        T = ptx.lds_b32(cum + bs * 4)
        x0 = ptx.lds_b32(cum + b * 4)
        x1 = ptx.lds_b32(cum + (b + 1) * 4) - 1
        G = Int32(self.G)
        # c_lo: the CTA whose span starts at or before x0 (max such c); c_hi likewise for x1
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
        # pass 1: the global max of m over the segments
        M = Float32(NEG)
        c = c_lo
        while c <= c_hi:
            if (c * T) // G < ((c + 1) * T) // G:
                mlb = part_ml + (Int64(c + b) * 2 + Int64(kh)) * (MAX_SLOTS * 8)
                M = ptx.fmax(M, ptx.ld_f32(mlb + Int64(m) * 8))
            c = c + 1
        acc = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        for e in cutlass.range_constexpr(16):
            acc[e] = Float32(0.0)
        L = Float32(0.0)
        c = c_lo
        while c <= c_hi:
            if (c * T) // G < ((c + 1) * T) // G:
                seg = Int64(c + b) * 2 + Int64(kh)
                ml = ptx.ld_v2_f32(part_ml + seg * (MAX_SLOTS * 8) + Int64(m) * 8)
                w = ptx.ex2(ml[0] - M)
                L = L + w * ml[1]
                ob = part_o + seg * (MAX_SLOTS * 64 * 4) + Int64(m * 64 + dg * 16) * 4
                for q in cutlass.range_constexpr(4):
                    v = ptx.ld_v4_f32(ob + q * 16)
                    for e in cutlass.range_constexpr(4):
                        acc[q * 4 + e] = acc[q * 4 + e] + w * v[e]
            c = c + 1
        if m < 28:
            inv = ptx.rcp(L)
            dst = out + (Int64(b * 7 + i) * 512 + Int64((kh * 4 + j) * 64 + dg * 16)) * 2
            words = []
            for q in cutlass.range_constexpr(8):
                words.append(ptx.pack_bf16x2(acc[2 * q] * inv, acc[2 * q + 1] * inv))
            ptx.st_v4_b32(dst, words[0], words[1], words[2], words[3])
            ptx.st_v4_b32(dst + 16, words[4], words[5], words[6], words[7])
