"""Sparse MLA over each request's UNION of selected slots with the reference's split-KV numerics.

    O_g = sum_t exp(m_t - M_g) (P_t . V_t) = sum_k c_k V_k,     c_k = P_k exp(m_t(k) - M_g),  M_g = the group max
    l_g = sum_t exp(m_t - M_g) sum_k p_k                       (p: the unquantized 448 exp(s - m_t))

equal to the reference's sequential rescales up to FP32 rounding. The rows of a request select ~2.4-3.4k distinct
slots out of n x 2048 (but in unrelated orders, so tiles do not align across rows): gathering the union once for
the logits and once for P . V moves ~3.5x fewer bytes than per-row tiles (attn_split.py) at large M.

    UnionMap    grid B       per request (side stream): hash set of the rows' valid entries (k < len, sel >= 0) ->
                             ukeys (slots, union order), ucnt, umap[row, k] = the entry's union index (-1: masked)
    UnionQK     grid (kb, B) the union in 128-entry sub-tiles: logits L[b, q, u] (q = row * 8 + head), FP32, with the
                             two K-half mma.sync sums of attn_split (bit-identical logits)
    RowCoef     grid M       per row (one KV group: the reference's ncta == 1, M > 74): s from L via umap, tile maxes
                             -> running m_t and M, P, c_k scattered into the zero-at-rest C[b, q, u], l
    UnionPV     grid (kb, B) the union: C split into 3 E4M3 digits (relative ~2^-12) x V^T via FP8 mma.sync, C
                             re-zeroed after reading; the request's last CTA sums the CTA partials in order -> bf16(O / l)
"""
from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
from cutlass import BFloat16, Float32, Float8E4M3FN, Int32, Int64

from .noidx_simt import (FP8_MAX, KV_ROW, KV_WORDS, LDSM_T_B8, LDSM_X4_B16, MMA_K, MMA_ROWS_A, MMA_ROWS_B, NEG_BIG, WARP,
                         HASH_MUL, _block_excl_scan, _lane_rows, fp8_mma_op, packed_act_index)

TOPK = 2048
TOK = 128


def union_cap(n: int) -> int:
    return n * TOPK + TOK


# ================================================================================================================ map
class UnionMap:
    """One CTA per request (1024 threads): SMEM open-addressing hash set of the rows' valid selection entries
    (entry (r, k) valid iff k < min(pos + 1, 2048) and sel >= 0), compaction to ukeys[b, :U] in table order, then a
    probe per entry for umap[b n + r, k] = its union index (-1 if invalid)."""

    def __init__(self, n: int, ts: int = 16384, threads: int = 1024):
        assert n * TOPK <= ts * 3 // 4 and (n * TOPK) % threads == 0
        self.n, self.ts, self.threads = n, ts, threads
        self.warps = threads // WARP
        self.cap = union_cap(n)
        self.per = ts // threads
        self.wrange = ts // self.warps
        self.smem_bytes = ts * 4 + ts * 2 + 512

    @cute.jit
    def __call__(self, sel: cute.Tensor, pos: cute.Tensor, ukeys: cute.Tensor, ucnt: cute.Tensor, umap: cute.Tensor,
                 B: Int32, stream):
        self.kernel(sel, pos, ukeys, ucnt, umap).launch(grid=[B, 1, 1], block=[self.threads, 1, 1],
                                                       smem=self.smem_bytes, stream=stream)

    @cute.kernel
    def kernel(self, sel: cute.Tensor, pos: cute.Tensor, ukeys: cute.Tensor, ucnt: cute.Tensor, umap: cute.Tensor):
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        tab = smem.allocate_tensor(Int32, cute.make_layout((self.ts,)), byte_alignment=16)
        tidx = smem.allocate_tensor(cutlass.Int16, cute.make_layout((self.ts,)), byte_alignment=16)
        sb1 = smem.allocate_tensor(Int32, cute.make_layout((32,)), byte_alignment=16)
        sb2 = smem.allocate_tensor(Int32, cute.make_layout((32,)), byte_alignment=16)
        NE = self.n * TOPK // self.threads
        ents = []
        for i in cutlass.range_constexpr(NE):
            e = t + i * self.threads
            r = e // TOPK
            k = e - r * TOPK
            ln = pos[b * self.n + r].to(Int32) + 1
            sv = sel[b * (self.n * TOPK) + e]
            ents.append(sv if (sv >= 0) & (k < ln) else Int32(-1))
        for i in cutlass.range_constexpr(self.per):
            tab[t + i * self.threads] = Int32(-1)
        cute.arch.barrier()
        hmask = cutlass.Uint32(self.ts - 1)
        shift = 32 - (self.ts.bit_length() - 1)
        for i in cutlass.range_constexpr(NE):
            sv = ents[i]
            if sv >= 0:
                h = ((sv.to(cutlass.Uint32) * cutlass.Uint32(HASH_MUL)) >> shift) & hmask
                pending = Int32(1)
                while pending != Int32(0):
                    old = cute.arch.atomic_cas(tab.iterator + h.to(Int32), cmp=Int32(-1), val=sv)
                    if old == Int32(-1):
                        pending = Int32(0)
                    elif old == sv:
                        pending = Int32(0)
                    else:
                        h = (h + cutlass.Uint32(1)) & hmask
        cute.arch.barrier()
        # ---- compaction: per-warp counts of occupied words (lane-consecutive: conflict-free), scan, write
        wbase = warp * self.wrange
        cnt = Int32(0)
        for kq in cutlass.range_constexpr(self.wrange // WARP):
            occ = tab[wbase + kq * WARP + lane] != Int32(-1)
            cnt = cnt + cute.arch.popc(cute.arch.vote_ballot_sync(occ))
        off, total = _block_excl_scan(cnt if lane == 0 else Int32(0), sb1, sb2, self.warps)
        woff = cute.arch.shuffle_sync(off, 0)
        base = b * self.cap
        below = (Int32(1) << lane) - Int32(1)
        for kq in cutlass.range_constexpr(self.wrange // WARP):
            hw = wbase + kq * WARP + lane
            wd = tab[hw]
            occ = wd != Int32(-1)
            bal = cute.arch.vote_ballot_sync(occ)
            if occ:
                o = woff + cute.arch.popc(bal & below)
                ukeys[base + o] = wd
                tidx[hw] = o.to(cutlass.Int16)
            woff = woff + cute.arch.popc(bal)
        if t == 0:
            ucnt[b] = total
        cute.arch.barrier()
        # ---- umap: probe each valid entry's slot for its union index
        for i in cutlass.range_constexpr(NE):
            e = t + i * self.threads
            sv = ents[i]
            ui = Int32(-1)
            if sv >= 0:
                h = ((sv.to(cutlass.Uint32) * cutlass.Uint32(HASH_MUL)) >> shift) & hmask
                while tab[h.to(Int32)] != sv:
                    h = (h + cutlass.Uint32(1)) & hmask
                ui = tidx[h.to(Int32)].to(Int32) & Int32(0xFFFF)
            umap[b * (self.n * TOPK) + e] = ui


# ============================================================================================================= logits
class UnionQK:
    """grid (kb, B), 512 threads: CTA c computes the logits of union entries [c U / kb, (c + 1) U / kb) of request b
    against all Q = n * 8 queries -> L[b, q, u] FP32 (unscaled dot products: the exact attn_split sums -- two
    mma.sync K halves of 9 x 32 bytes each, added in fixed order -- so a row's logit equals the per-row kernel's
    bit for bit). Sub-tiles of 128 entries, cp.async double buffer (the gather of sub-tile j + 1 overlaps j's MMAs);
    warp (16-entry tile, K half), the n rows' B fragments in turn."""

    def __init__(self, n: int, kb: int, H: int = 8, pitch_pad: int = 4):
        assert H == MMA_ROWS_B and 1 <= n <= 5
        self.n, self.kb, self.H = n, kb, H
        self.Q = n * H
        self.cap = union_cap(n)
        self.KB = KV_ROW // MMA_K                              # 18 K chunks
        self.KH = 2
        self.kper = self.KB // self.KH
        self.warps, self.threads = 16, 512
        self.TT = TOK // MMA_ROWS_A
        assert self.TT * self.KH == self.warps
        self.pitch_w = KV_WORDS + pitch_pad
        self.ppr = KV_ROW // 16
        self.iters = TOK * self.ppr // self.threads
        self.q_bytes = self.KB * WARP * 8
        self.keys_w = TOK * self.pitch_w
        self.slice_max = (n * TOPK + kb - 1) // kb + 1
        self.idx_n = (self.slice_max + TOK - 1) // TOK * TOK + TOK
        self.smem_bytes = (2 * self.keys_w * 4 + n * self.q_bytes + self.KH * self.TT * WARP * 4 * 4 * n
                           + self.idx_n * 4 + 1024)
        assert self.smem_bytes <= 227 * 1024, self.smem_bytes

    @cute.jit
    def __call__(self, q8: cute.Tensor, kv32: cute.Tensor, ukeys: cute.Tensor, ucnt: cute.Tensor, L: cute.Tensor,
                 B: Int32, stream):
        tm = cute.make_tiled_mma(fp8_mma_op())
        self.kernel(q8, kv32, ukeys, ucnt, L, tm).launch(grid=[self.kb, B, 1], block=[self.threads, 1, 1],
                                                       smem=self.smem_bytes, stream=stream, use_pdl=True)

    @cute.jit
    def issue_gather(self, keys, boff, j, t, kv32, sidx, nent, pad, atom):
        for i in cutlass.range_constexpr(self.iters):
            piece = t + i * self.threads
            tl = piece // self.ppr
            pc = piece - tl * self.ppr
            e = j * TOK + tl
            s = sidx[e] if e < nent else pad
            src = cute.make_tensor((kv32.iterator + (s.to(Int64) * Int64(KV_WORDS) + Int64(pc * 4))).align(16),
                                   cute.make_layout((4,)))
            dst = cute.make_tensor((keys.iterator + (boff + tl * self.pitch_w + pc * 4)).align(16),
                                   cute.make_layout((4,)))
            cute.copy(atom, src, dst)
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def kernel(self, q8: cute.Tensor, kv32: cute.Tensor, ukeys: cute.Tensor, ucnt: cute.Tensor, L: cute.Tensor,
               tm: cute.TiledMma):
        t, _, _ = cute.arch.thread_idx()
        c, b, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        keys = smem.allocate_tensor(Int32, cute.make_layout((2 * self.keys_w,)), byte_alignment=16)
        qsm = smem.allocate_tensor(Float8E4M3FN, cute.make_layout((self.n * self.q_bytes,)), byte_alignment=16)
        lpart = smem.allocate_tensor(Float32, cute.make_layout((self.n * self.KH * self.TT * WARP * 4,)),
                                     byte_alignment=16)
        sidx = smem.allocate_tensor(Int32, cute.make_layout((self.idx_n,)), byte_alignment=16)
        atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), Int32,
                                   num_bits_per_copy=128)
        # ---- this CTA's slice of the union (UnionMap ran before this grid: a side-stream event edge)
        U = ucnt[b]
        lo = (c * U) // self.kb
        hi = ((c + 1) * U) // self.kb
        nent = hi - lo
        ubase = b * self.cap + lo
        for i in cutlass.range_constexpr((self.idx_n + self.threads - 1) // self.threads):
            e = t + i * self.threads
            if e < self.idx_n:
                sidx[e] = ukeys[ubase + e] if e < nent else Int32(0)
        cute.arch.barrier()
        pad = sidx[0]
        nsub = (nent + (TOK - 1)) // TOK
        if nsub > 0:
            self.issue_gather(keys, Int32(0), Int32(0), t, kv32, sidx, nent, pad, atom)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        # ---- the request's n queries, lane-packed B layout (row r at qsm + r * q_bytes)
        for i in cutlass.range_constexpr((self.n * self.q_bytes // 8 + self.threads - 1) // self.threads):
            qi = t + i * self.threads
            if qi < self.n * self.q_bytes // 8:
                hq = qi // (KV_ROW // 8)                       # query r * 8 + h
                k0 = (qi - hq * (KV_ROW // 8)) * 8
                rq = hq // self.H
                hh = hq - rq * self.H
                qv = cute.make_rmem_tensor((8,), Float8E4M3FN)
                cute.autovec_copy(cute.make_tensor((q8.iterator + ((b * self.Q + hq) * KV_ROW + k0)).align(8),
                                                   cute.make_layout((8,))), qv)
                for jq in cutlass.range_constexpr(2):
                    a4 = cute.make_rmem_tensor((4,), Float8E4M3FN)
                    for cc in cutlass.range_constexpr(4):
                        a4[cc] = qv[4 * jq + cc]
                    off = rq * self.q_bytes + packed_act_index(hh, k0 + 4 * jq)
                    cute.autovec_copy(a4, cute.make_tensor((qsm.iterator + off).align(4), cute.make_layout((4,))))
        thr = tm.get_slice(lane)
        row0, row1, k0_, k1_ = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        h0 = idc[((0, 0), 0, 0)][1]
        h1 = idc[((1, 1), 0, 0)][1]
        tile = warp // self.KH
        khalf = warp - tile * self.KH
        j0 = tile * MMA_ROWS_A + row0
        j1 = tile * MMA_ROWS_A + row1
        fref = cute.make_tensor(qsm.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))
        c_ref = cute.make_tensor(lpart.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
        for j in cutlass.range(nsub, unroll=1):
            par = j % 2
            if j + 1 < nsub:
                self.issue_gather(keys, (1 - par) * self.keys_w, j + 1, t, kv32, sidx, nent, pad, atom)
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            kbase = keys.iterator + par * self.keys_w
            arow = (tile * MMA_ROWS_A + (lane & 15)) * self.pitch_w + (lane >> 4) * 4
            for r in cutlass.range_constexpr(self.n):
                rC = tm.make_fragment_C(thr.partition_C(c_ref))
                rC.fill(0.0)
                for jj in cutlass.range_constexpr(self.kper):
                    kb = khalf * self.kper + jj
                    rbq = tm.make_fragment_B(thr.partition_B(fref))
                    cute.autovec_copy(cute.make_tensor((qsm.iterator + (r * self.q_bytes + (kb * WARP + lane) * 8)).align(8),
                                                       cute.make_layout(((4, 2), 1, 1))), rbq)
                    addr = (kbase + (arow + kb * 8)).toint()
                    w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_X4_B16, write_only_types=[Int32, Int32, Int32, Int32],
                                                          read_only_args=[addr])
                    ra32 = cute.make_rmem_tensor((4,), Int32)
                    ra32[0] = w0
                    ra32[1] = w1
                    ra32[2] = w2
                    ra32[3] = w3
                    ra = cute.make_tensor(cute.recast_ptr(ra32.iterator, dtype=Float8E4M3FN),
                                          cute.make_layout(((4, 2, 2), 1, 1)))
                    cute.gemm(tm, rC, ra, rbq, rC)
                # both K halves to smem ([r][half][tile][lane][4]); khalf 0 then adds them in fixed order (0 + 1)
                base4 = (((r * self.KH + khalf) * self.TT + tile) * WARP + lane) * 4
                lpart[base4 + 0] = rC[((0, 0), 0, 0)]
                lpart[base4 + 1] = rC[((1, 0), 0, 0)]
                lpart[base4 + 2] = rC[((0, 1), 0, 0)]
                lpart[base4 + 3] = rC[((1, 1), 0, 0)]
            cute.arch.barrier()
            if khalf == 0:
                e0 = lo + j * TOK + j0
                e1 = lo + j * TOK + j1
                for r in cutlass.range_constexpr(self.n):
                    b0 = (((r * self.KH + 0) * self.TT + tile) * WARP + lane) * 4
                    b1 = (((r * self.KH + 1) * self.TT + tile) * WARP + lane) * 4
                    qa = b * self.Q + r * self.H
                    if j * TOK + j0 < nent:
                        L[(qa + h0) * self.cap + e0] = lpart[b0 + 0] + lpart[b1 + 0]
                        L[(qa + h1) * self.cap + e0] = lpart[b0 + 1] + lpart[b1 + 1]
                    if j * TOK + j1 < nent:
                        L[(qa + h0) * self.cap + e1] = lpart[b0 + 2] + lpart[b1 + 2]
                        L[(qa + h1) * self.cap + e1] = lpart[b0 + 3] + lpart[b1 + 3]
            cute.arch.barrier()


# ======================================================================================================= coefficients
class RowCoef:
    """grid M, 512 threads (16 warps; warp w: head h = w % 8, entry parity par = w // 8: entries 128 t + 64 par +
    32 i + lane). Row m (request b, row r) of the reference's single KV group (ncta == 1):
        s_k  = L[b, q, umap[m, k]] * scale           k < len = min(pos + 1, 2048), umap >= 0 (else masked)
        m_t  = max of the tile maxes of tiles <= t,   M = m_{nt - 1}
        P_k  = e4m3(448 exp(s_k - m_t)),               p_k = 448 exp(s_k - m_t) (unquantized)
        c_k  = P_k exp(m_t - M)  -> C[b, q, umap[m, k]]  (C is zero at rest; UnionPV re-zeroes what it reads)
        l[m, h] = sum_t exp(m_t - M) sum_{k in t} p_k
    so that out = bf16(sum_k c_k V_k / l) is the reference's O_15 / l_15 up to FP32 rounding."""

    def __init__(self, n: int, scale: float, H: int = 8):
        assert H == 8
        self.n, self.scale, self.H = n, float(scale), H
        self.Q = n * H
        self.cap = union_cap(n)
        self.threads = 512
        self.smem_bytes = 2 * H * 16 * 2 * 4 + 1024

    @cute.jit
    def __call__(self, L: cute.Tensor, umap: cute.Tensor, pos: cute.Tensor, C: cute.Tensor, lout: cute.Tensor,
                 rows: Int32, stream):
        self.kernel(L, umap, pos, C, lout).launch(grid=[rows, 1, 1], block=[self.threads, 1, 1],
                                                 smem=self.smem_bytes, stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, L: cute.Tensor, umap: cute.Tensor, pos: cute.Tensor, C: cute.Tensor, lout: cute.Tensor):
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        tmx = smem.allocate_tensor(Float32, cute.make_layout((self.H * 16 * 2,)), byte_alignment=16)   # [h][t][par]
        lsm = smem.allocate_tensor(Float32, cute.make_layout((self.H * 2,)), byte_alignment=16)        # [h][par]
        b = m // self.n
        r = m - b * self.n
        p = pos[m].to(Int32)
        ln = p + 1
        ln = ln if ln < Int32(TOPK) else Int32(TOPK)
        nt = (ln + (TOK - 1)) // TOK
        h = warp % self.H
        par = warp // self.H
        q = r * self.H + h
        sc = Float32(self.scale)
        neg = Float32(NEG_BIG)
        cute.arch.griddepcontrol_wait()                        # L: the previous grid; umap: an event edge
        cute.arch.griddepcontrol_launch_dependents()
        lbase = (b * self.Q + q) * self.cap
        # ---- pass 1: the logits of this warp's entries, tile maxes
        svals = []
        uidx = []
        for tt in cutlass.range_constexpr(16):
            xm = neg
            for i in cutlass.range_constexpr(2):
                k = tt * TOK + par * 64 + i * 32 + lane
                ui = Int32(-1)
                if k < ln:
                    ui = umap[m * TOPK + k]
                x = neg
                if ui >= 0:
                    x = L[lbase + ui] * sc
                svals.append(x)
                uidx.append(ui)
                xm = x if x > xm else xm
            wmx = cute.arch.warp_redux_sync(xm, "fmax")
            if lane == 0:
                tmx[(h * 16 + tt) * 2 + par] = wmx
        cute.arch.barrier()
        # ---- the running maxes m_t (identical in both parity warps of a head) and M
        mts = []
        mrun = neg
        for tt in cutlass.range_constexpr(16):
            a0 = tmx[(h * 16 + tt) * 2]
            a1 = tmx[(h * 16 + tt) * 2 + 1]
            tv = a0 if a0 > a1 else a1
            if tt < nt:
                mrun = tv if tv > mrun else mrun
            mts.append(mrun)
        Mx = mrun
        # ---- pass 2: P, coefficients, l
        lacc = Float32(0.0)
        for tt in cutlass.range_constexpr(16):
            mt = mts[tt]
            sig = cute.math.exp(mt - Mx)
            sig = sig if mt > Float32(-1.0e38) else Float32(0.0)
            es = Float32(0.0)
            for i in cutlass.range_constexpr(2):
                x = svals[tt * 2 + i]
                ev = cute.math.exp(x - mt)
                ev = ev if x > Float32(-1.0e38) else Float32(0.0)
                pv = ev * Float32(FP8_MAX)
                es = es + pv
                if x > Float32(-1.0e38):
                    cq = pv.to(Float8E4M3FN).to(Float32) * sig
                    C[lbase + uidx[tt * 2 + i]] = cq
            lacc = lacc + cute.arch.warp_reduction(es, operator.add) * sig
        if lane == 0:
            lsm[h * 2 + par] = lacc
        cute.arch.barrier()
        if t < self.H:
            lout[m * self.H + t] = lsm[t * 2] + lsm[t * 2 + 1]


# ================================================================================================================ PV
class UnionPV:
    """grid (kb, B), 512 threads: CTA c of request b accumulates sum_u C[b, q, u] V_u over its union slice
    [c U / kb, (c + 1) U / kb) for all Q = n * 8 queries: per 128-entry sub-tile, the pool rows (cp.async double
    buffer; V^T = the staged rows read transposed by ldmatrix.trans) and C[q, u] split into `digits` E4M3 digits
    (d0 = e4m3(c), d1 = e4m3(16 (c - d0)), d2 = ...: relative 2^-12 for 3 digits) in the packed B layout of the FP8
    mma.sync m16n8k32; C is re-zeroed after reading. The CTA's FP32 partial [Q, 512] goes to `part`; the request's
    last CTA (acq_rel counter) sums the kb partials in CTA order and stores out[b n + r, h, :] = bf16(sum / l)."""

    def __init__(self, n: int, kb: int, H: int = 8, digits: int = 3, pitch_pad: int = 4):
        assert H == MMA_ROWS_B and 1 <= n <= 5 and digits in (1, 2, 3)
        self.n, self.kb, self.H, self.digits = n, kb, H, digits
        self.Q = n * H
        self.cap = union_cap(n)
        self.latent = 512
        self.R = TOK // MMA_K                                  # 4: 32-entry chunks of a sub-tile
        self.warps, self.threads = 16, 512
        self.dper = (self.latent // MMA_ROWS_A) // self.warps  # 2 latent tiles per warp
        self.pitch_w = KV_WORDS + pitch_pad
        self.ppr = KV_ROW // 16
        self.iters = TOK * self.ppr // self.threads
        self.keys_w = TOK * self.pitch_w
        self.slice_max = (n * TOPK + kb - 1) // kb + 1
        self.idx_n = (self.slice_max + TOK - 1) // TOK * TOK + TOK
        self.pd_bytes = digits * n * self.R * 256              # P digits: [digit][row][chunk][256 B packed]
        self.smem_bytes = 2 * self.keys_w * 4 + self.pd_bytes + self.idx_n * 4 + 1024
        assert self.smem_bytes <= 227 * 1024, self.smem_bytes

    @cute.jit
    def __call__(self, kv32: cute.Tensor, ukeys: cute.Tensor, ucnt: cute.Tensor, C: cute.Tensor, lrow: cute.Tensor,
                 part: cute.Tensor, cnt: cute.Tensor, out: cute.Tensor, B: Int32, stream):
        tm = cute.make_tiled_mma(fp8_mma_op())
        self.kernel(kv32, ukeys, ucnt, C, lrow, part, cnt, out, tm).launch(
            grid=[self.kb, B, 1], block=[self.threads, 1, 1], smem=self.smem_bytes, stream=stream, use_pdl=True)

    @cute.jit
    def issue_gather(self, keys, boff, j, t, kv32, sidx, nent, pad, atom):
        for i in cutlass.range_constexpr(self.iters):
            piece = t + i * self.threads
            tl = piece // self.ppr
            pc = piece - tl * self.ppr
            e = j * TOK + tl
            s = sidx[e] if e < nent else pad
            src = cute.make_tensor((kv32.iterator + (s.to(Int64) * Int64(KV_WORDS) + Int64(pc * 4))).align(16),
                                   cute.make_layout((4,)))
            dst = cute.make_tensor((keys.iterator + (boff + tl * self.pitch_w + pc * 4)).align(16),
                                   cute.make_layout((4,)))
            cute.copy(atom, src, dst)
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def kernel(self, kv32: cute.Tensor, ukeys: cute.Tensor, ucnt: cute.Tensor, C: cute.Tensor, lrow: cute.Tensor,
               part: cute.Tensor, cnt: cute.Tensor, out: cute.Tensor, tm: cute.TiledMma):
        t, _, _ = cute.arch.thread_idx()
        c, b, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        keys = smem.allocate_tensor(Int32, cute.make_layout((2 * self.keys_w,)), byte_alignment=16)
        probs = smem.allocate_tensor(Float8E4M3FN, cute.make_layout((self.pd_bytes,)), byte_alignment=16)
        sidx = smem.allocate_tensor(Int32, cute.make_layout((self.idx_n,)), byte_alignment=16)
        last = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), Int32,
                                   num_bits_per_copy=128)
        U = ucnt[b]
        lo = (c * U) // self.kb
        hi = ((c + 1) * U) // self.kb
        nent = hi - lo
        ubase = b * self.cap + lo
        for i in cutlass.range_constexpr((self.idx_n + self.threads - 1) // self.threads):
            e = t + i * self.threads
            if e < self.idx_n:
                sidx[e] = ukeys[ubase + e] if e < nent else Int32(0)
        cute.arch.barrier()
        pad = sidx[0]
        nsub = (nent + (TOK - 1)) // TOK
        if nsub > 0:
            self.issue_gather(keys, Int32(0), Int32(0), t, kv32, sidx, nent, pad, atom)
        cute.arch.griddepcontrol_wait()                        # C / l: the previous grid (RowCoef)
        cute.arch.griddepcontrol_launch_dependents()
        thr = tm.get_slice(lane)
        row0, row1, k0_, k1_ = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        h0 = idc[((0, 0), 0, 0)][1]
        h1 = idc[((1, 1), 0, 0)][1]
        fref = cute.make_tensor(probs.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))
        c_ref = cute.make_tensor(part.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
        Os = []
        for i in cutlass.range_constexpr(self.dper * self.n):
            oc = tm.make_fragment_C(thr.partition_C(c_ref))
            oc.fill(0.0)
            Os.append(oc)
        for j in cutlass.range(nsub, unroll=1):
            par = j % 2
            # ---- the sub-tile's coefficients: thread t -> (query q = t // 16 .. step 32, entries 8 (t % 16) ..)
            for qq in cutlass.range_constexpr((self.Q * 16 + self.threads - 1) // self.threads):
                f = t + qq * self.threads
                if f < self.Q * 16:
                    q = f // 16
                    e0 = (f - q * 16) * 8
                    rq = q // self.H
                    hq = q - rq * self.H
                    cbase = (b * self.Q + q) * self.cap + lo + j * TOK + e0
                    for ee in cutlass.range_constexpr(8):
                        e = j * TOK + e0 + ee
                        cv = Float32(0.0)
                        if e < nent:
                            cv = C[cbase + ee]
                            C[cbase + ee] = Float32(0.0)       # zero at rest for the next call
                        rem = cv
                        at = rq * (self.R * 256) + packed_act_index(hq, e0 + ee)
                        for dg in cutlass.range_constexpr(self.digits):
                            a8 = rem.to(Float8E4M3FN)
                            probs[dg * (self.n * self.R * 256) + at] = a8
                            rem = (rem - a8.to(Float32)) * Float32(16.0)
            if j + 1 < nsub:
                self.issue_gather(keys, (1 - par) * self.keys_w, j + 1, t, kv32, sidx, nent, pad, atom)
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()                                # rows of sub-tile j landed, digits written
            kbase = keys.iterator + par * self.keys_w
            for i in cutlass.range_constexpr(self.dper):
                dt = warp + i * self.warps
                for kc in cutlass.range_constexpr(self.R):
                    addr = (kbase + ((kc * WARP + lane) * self.pitch_w + dt * 4)).toint()
                    w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32],
                                                          read_only_args=[addr])
                    ra32 = cute.make_rmem_tensor((4,), Int32)
                    ra32[0] = w0
                    ra32[1] = w1
                    ra32[2] = w2
                    ra32[3] = w3
                    ra = cute.make_tensor(cute.recast_ptr(ra32.iterator, dtype=Float8E4M3FN),
                                          cute.make_layout(((4, 2, 2), 1, 1)))
                    for r in cutlass.range_constexpr(self.n):
                        for dg in cutlass.range_constexpr(self.digits):
                            rb = tm.make_fragment_B(thr.partition_B(fref))
                            src = probs.iterator + (dg * (self.n * self.R * 256) + r * (self.R * 256)
                                                    + (kc * WARP + lane) * 8)
                            cute.autovec_copy(cute.make_tensor(src.align(8), cute.make_layout(((4, 2), 1, 1))), rb)
                            if cutlass.const_expr(dg == 0):
                                cute.gemm(tm, Os[i * self.n + r], ra, rb, Os[i * self.n + r])
                            else:
                                rd = tm.make_fragment_C(thr.partition_C(c_ref))
                                rd.fill(0.0)
                                cute.gemm(tm, rd, ra, rb, rd)
                                oc = Os[i * self.n + r]
                                for xi in cutlass.range_constexpr(4):
                                    oc[xi] = oc[xi] + rd[xi] * Float32(1.0 / 16.0 ** dg)
            cute.arch.barrier()                                # buffer par and the digits free for reuse
        # ---- the CTA's partial [Q, 512]
        pbase = (b * self.kb + c) * self.Q
        for i in cutlass.range_constexpr(self.dper):
            dt = warp + i * self.warps
            for r in cutlass.range_constexpr(self.n):
                oc = Os[i * self.n + r]
                for a in cutlass.range_constexpr(2):
                    for bb in cutlass.range_constexpr(2):
                        hh = h0 if a == 0 else h1
                        dd = dt * MMA_ROWS_A + (row0 if bb == 0 else row1)
                        part[(pbase + r * self.H + hh) * self.latent + dd] = oc[((a, bb), 0, 0)]
        # ---- the request's last CTA sums the kb partials in CTA order
        cute.arch.barrier()
        if t == 0:
            cute.arch.fence_acq_rel_gpu()
            old = cute.arch.atomic_add(cnt.iterator + b, Int32(1), sem="acq_rel", scope="gpu")
            last[0] = old
        cute.arch.barrier()
        if last[0] == Int32(self.kb - 1):
            cute.arch.fence_acq_rel_gpu()
            for f in cutlass.range(t, self.Q * (self.latent // 4), self.threads, unroll=1):
                q = f // (self.latent // 4)
                d4 = (f - q * (self.latent // 4)) * 4
                acc = cute.make_rmem_tensor((4,), Float32)
                acc.fill(0.0)
                for cc in cutlass.range_constexpr(self.kb):
                    pv = cute.make_rmem_tensor((4,), Float32)
                    cute.autovec_copy(cute.make_tensor((part.iterator + (((b * self.kb + cc) * self.Q + q) * self.latent
                                                                         + d4)).align(16), cute.make_layout((4,))), pv)
                    for k in cutlass.range_constexpr(4):
                        acc[k] = acc[k] + pv[k]
                rq = q // self.H
                hq = q - rq * self.H
                lv = lrow[(b * self.n + rq) * self.H + hq]
                o4 = cute.make_rmem_tensor((4,), BFloat16)
                for k in cutlass.range_constexpr(4):
                    o4[k] = (acc[k] / lv).to(BFloat16)                # as attn_split's ncta 1 epilogue: O / l
                cute.autovec_copy(o4, cute.make_tensor((out.iterator + ((b * self.Q + q) * self.latent + d4)).align(8),
                                                       cute.make_layout((4,))))
            if t == 0:
                cnt[b] = Int32(0)
