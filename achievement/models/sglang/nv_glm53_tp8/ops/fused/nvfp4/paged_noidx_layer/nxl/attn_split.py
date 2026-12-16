"""Sparse MLA with the reference's split-KV numerics, bit-for-bit in structure.

    ncta = min((min(W * 64, 2048) + 255) // 256, max(1, SMs // M))      (W: page-table width, M: rows)

each group an online softmax (m_new = max(m_run, tile max); P = exp(s - m_new) * 448 -> e4m3; l += sum of the
UNQUANTIZED P; O = O * exp(m_run - m_new) + P_q . V in FP32), then for ncta > 1 a BF16 partial O / 448 per group
merged with a running max in group order and scaled by 448 / sum. Matching it (not just approximating the exact
softmax) keeps the attention output within FP32 rounding of the reference: the downstream NVFP4 MoE turns tiny
input differences into large residual-delta differences.

    AttnSplit   grid (ncta, M); CTA (c, m) runs group c of row m: cp.async double-buffered gathers of the tiles'
                packed FP8 pool rows, FP8 mma.sync logits (16 keys x 8 heads tiles, two K halves per warp pair),
                online softmax per head, P x V with P as one FP8 digit, O in registers; partial + stats, and the
                row's last-arriving CTA merges (ncta == 1: the CTA normalizes and stores directly).

Entries: the first len = min(position + 1, 2048) selection entries of the row (the reference's MLA length); an entry
< 0 inside them is masked. Padding rows gather a valid row of the group (no slot-0 hot spot) and never contribute.
"""
from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
from cutlass import BFloat16, Float32, Float8E4M3FN, Int32, Int64

from .noidx_simt import (FP8_MAX, KV_ROW, KV_WORDS, LDSM_T_B8, LDSM_X4_B16, MMA_K, MMA_ROWS_A, MMA_ROWS_B, NEG_BIG,
                         WARP, _lane_rows, fp8_mma_op, packed_act_index)

TOPK = 2048
TOK = 128


def split_ctas(M: int, W: int, sms: int) -> int:
    """The reference's number of KV groups per row (numCtasPerSeqKv of trtllm-gen's computeCtaAndClusterConfig)."""
    window = min(W * 64, TOPK)
    max_ctas = (window + 2 * TOK - 1) // (2 * TOK)
    return max(1, min(max_ctas, max(1, sms // M)))


class AttnSplit:
    def __init__(self, H: int, scale: float, ncta: int, pitch_pad: int = 4, balanced: bool = False,
                 query_cache: bool = False):
        assert H == MMA_ROWS_B and 1 <= ncta <= 16
        self.H, self.scale, self.ncta, self.balanced = H, float(scale), int(ncta), bool(balanced)
        self.query_cache = bool(query_cache)
        self.tok, self.latent = TOK, 512
        self.R = TOK // MMA_K                                  # 4: 32-key chunks of a tile (P x V K chunks)
        self.TT = TOK // MMA_ROWS_A                            # 8: 16-key logits tiles
        self.KB = KV_ROW // MMA_K                              # 18 logits K chunks
        self.warps, self.threads = 16, 512
        self.KH = 2                                            # warp = (16-key tile, K half)
        assert self.TT * self.KH == self.warps and self.KB % self.KH == 0
        self.kper = self.KB // self.KH
        self.pitch_w = KV_WORDS + pitch_pad                    # 148 words: conflict-free ldmatrix phases
        self.ppr = KV_ROW // 16                                # 36 sixteen-byte pieces per row
        self.iters = TOK * self.ppr // self.threads            # 9 pieces per thread per tile
        assert self.iters * self.threads == TOK * self.ppr
        self.dtiles = self.latent // MMA_ROWS_A                # 32 latent tiles
        self.dper = self.dtiles // self.warps                  # 2 per warp
        self.per_lane = TOK // WARP                            # 4 keys per lane in the softmax
        self.q_bytes = self.KB * WARP * 8                      # 4608: the lane-packed FP8 query of one row
        self.keys_w = TOK * self.pitch_w
        self.max_tiles = TOPK // TOK                           # 16
        self.idx_n = TOPK                                      # entry staging (the group's range only is used)
        self.smem_bytes = (2 * self.keys_w * 4 + self.q_bytes + H * TOK * 4 + self.TT * WARP * 4 * 4
                           + self.R * 256 + self.idx_n * 4 + 4 * H * 4 + 2048)
        assert self.smem_bytes <= 227 * 1024, self.smem_bytes

    @cute.jit
    def __call__(self, q8: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, partial: cute.Tensor,
                 stats: cute.Tensor, cnt: cute.Tensor, out: cute.Tensor, rows: Int32, stream):
        tm = cute.make_tiled_mma(fp8_mma_op())
        self.kernel(q8, kv32, sel, pos, partial, stats, cnt, out, tm).launch(
            grid=[self.ncta, rows, 1], block=[self.threads, 1, 1], smem=self.smem_bytes, stream=stream, use_pdl=True)

    @cute.jit
    def issue_gather(self, keys, boff, j, t, kv32, sidx, pad, atom):
        """cp.async the pool rows of tile j of the group (entries j * TOK ..) into the keys buffer at word `boff`;
        masked entries (< 0) gather the group's pad row."""
        for i in cutlass.range_constexpr(self.iters):
            piece = t + i * self.threads
            tl = piece // self.ppr
            pc = piece - tl * self.ppr
            s = sidx[j * TOK + tl]
            s = s if s >= 0 else pad
            src = cute.make_tensor((kv32.iterator + (s.to(Int64) * Int64(KV_WORDS) + Int64(pc * 4))).align(16),
                                   cute.make_layout((4,)))
            dst = cute.make_tensor((keys.iterator + (boff + tl * self.pitch_w + pc * 4)).align(16),
                                   cute.make_layout((4,)))
            cute.copy(atom, src, dst)
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def kernel(self, q8: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, partial: cute.Tensor,
               stats: cute.Tensor, cnt: cute.Tensor, out: cute.Tensor, tm: cute.TiledMma):
        t, _, _ = cute.arch.thread_idx()
        c, m, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        keys = smem.allocate_tensor(Int32, cute.make_layout((2 * self.keys_w,)), byte_alignment=16)
        qsm = smem.allocate_tensor(Float8E4M3FN, cute.make_layout((self.q_bytes,)), byte_alignment=16)
        lg = smem.allocate_tensor(Float32, cute.make_layout((self.H * TOK,)), byte_alignment=16)
        lpart = smem.allocate_tensor(Float32, cute.make_layout((self.TT * WARP * 4,)), byte_alignment=16)
        probs = smem.allocate_tensor(Float8E4M3FN, cute.make_layout((self.R * 256,)), byte_alignment=16)
        sidx = smem.allocate_tensor(Int32, cute.make_layout((self.idx_n,)), byte_alignment=16)
        alpha = smem.allocate_tensor(Float32, cute.make_layout((self.H,)), byte_alignment=16)
        sst = smem.allocate_tensor(Float32, cute.make_layout((2 * self.H,)), byte_alignment=16)
        last = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), Int32,
                                   num_bits_per_copy=128)

        # ---- this CTA's group of the row's tiles (positions and the selection are graph inputs: no producer)
        p = pos[m].to(Int32)
        ln = p + 1
        ln = ln if ln < Int32(TOPK) else Int32(TOPK)
        nt = (ln + (TOK - 1)) // TOK
        if cutlass.const_expr(self.balanced):
            t0 = (c * nt) // self.ncta
            t1 = ((c + 1) * nt) // self.ncta
        else:
            per = (nt + (self.ncta - 1)) // self.ncta
            t0 = c * per
            t1 = t0 + per
            t1 = t1 if t1 < nt else nt
            t0 = t0 if t0 < t1 else t1
        ntl = t1 - t0
        ebase = t0 * TOK
        nent = ln - ebase                                      # valid entries of the group (if ntl > 0)
        nent = nent if nent < ntl * TOK else ntl * TOK
        for i in cutlass.range_constexpr(self.idx_n // self.threads):
            e = t + i * self.threads
            if e < ntl * TOK:
                v = Int32(-1)
                if e < nent:
                    v = sel[m * TOPK + ebase + e]
                sidx[e] = v
        cute.arch.barrier()
        pad = Int32(0)
        if ntl > 0:
            pad = sidx[0]
            pad = pad if pad >= 0 else Int32(0)
        # the first tile's rows before the PDL wait: this call's own pool rows were written by LatentNorms, complete
        # before the q-producing GEMMs could trigger this grid (see attn.py)
        if ntl > 0:
            self.issue_gather(keys, Int32(0), Int32(0), t, kv32, sidx, pad, atom)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        # ---- the row's query into the lane-packed B layout: thread t moves 8 bytes (two 4-byte k groups)
        for i in cutlass.range_constexpr((self.q_bytes // 8 + self.threads - 1) // self.threads):
            qi = t + i * self.threads
            if qi < self.q_bytes // 8:
                hq = qi // (KV_ROW // 8)
                k0 = (qi - hq * (KV_ROW // 8)) * 8
                qv = cute.make_rmem_tensor((8,), Float8E4M3FN)
                cute.autovec_copy(cute.make_tensor((q8.iterator + ((m * self.H + hq) * KV_ROW + k0)).align(8),
                                                   cute.make_layout((8,))), qv)
                for jq in cutlass.range_constexpr(2):
                    a4 = cute.make_rmem_tensor((4,), Float8E4M3FN)
                    for cc in cutlass.range_constexpr(4):
                        a4[cc] = qv[4 * jq + cc]
                    off = packed_act_index(hq, k0 + 4 * jq)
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
        sc = Float32(self.scale)
        neg = Float32(NEG_BIG)
        fref = cute.make_tensor(qsm.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))
        c_ref = cute.make_tensor(stats.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))     # layout only
        Os = []
        for i in cutlass.range_constexpr(self.dper):
            oc = tm.make_fragment_C(thr.partition_C(c_ref))
            oc.fill(0.0)
            Os.append(oc)
        m_run = neg                                            # softmax warps (head = warp < H): online state
        l_run = Float32(0.0)

        query_fragments = []
        if cutlass.const_expr(self.query_cache):
            cute.arch.barrier()
            for query_chunk in cutlass.range_constexpr(self.kper):
                query_fragment = tm.make_fragment_B(thr.partition_B(fref))
                query_offset = ((khalf * self.kper + query_chunk) * WARP + lane) * 8
                cute.autovec_copy(cute.make_tensor((qsm.iterator + query_offset).align(8),
                                                   cute.make_layout(((4, 2), 1, 1))), query_fragment)
                query_fragments.append(query_fragment)

        for j in cutlass.range(ntl, unroll=1):
            par = j % 2
            if j + 1 < ntl:                                    # prefetch the next tile into the other buffer
                self.issue_gather(keys, (1 - par) * self.keys_w, j + 1, t, kv32, sidx, pad, atom)
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()                                # tile j's rows landed (every thread's pieces)
            kbase = keys.iterator + par * self.keys_w
            # ---- logits: warp = (16-key tile, K half); A = staged key rows (ldmatrix.x4), B = the packed query
            rC = tm.make_fragment_C(thr.partition_C(c_ref))
            rC.fill(0.0)
            arow = (tile * MMA_ROWS_A + (lane & 15)) * self.pitch_w + (lane >> 4) * 4
            for jj in cutlass.range_constexpr(self.kper):
                kb = khalf * self.kper + jj
                if cutlass.const_expr(self.query_cache):
                    rbq = query_fragments[jj]
                else:
                    rbq = tm.make_fragment_B(thr.partition_B(fref))
                    cute.autovec_copy(cute.make_tensor((qsm.iterator + (kb * WARP + lane) * 8).align(8),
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
            t00 = rC[((0, 0), 0, 0)]
            t10 = rC[((1, 0), 0, 0)]
            t01 = rC[((0, 1), 0, 0)]
            t11 = rC[((1, 1), 0, 0)]
            if khalf == 1:                                     # fixed-order combine of the two K halves
                base4 = (tile * WARP + lane) * 4
                lpart[base4 + 0] = t00
                lpart[base4 + 1] = t10
                lpart[base4 + 2] = t01
                lpart[base4 + 3] = t11
            cute.arch.barrier()
            if khalf == 0:
                base4 = (tile * WARP + lane) * 4
                t00 = t00 + lpart[base4 + 0]
                t10 = t10 + lpart[base4 + 1]
                t01 = t01 + lpart[base4 + 2]
                t11 = t11 + lpart[base4 + 3]
                ok0 = sidx[j * TOK + j0] >= 0
                ok1 = sidx[j * TOK + j1] >= 0
                lg[h0 * TOK + j0] = (t00 * sc) if ok0 else neg
                lg[h1 * TOK + j0] = (t10 * sc) if ok0 else neg
                lg[h0 * TOK + j1] = (t01 * sc) if ok1 else neg
                lg[h1 * TOK + j1] = (t11 * sc) if ok1 else neg
            cute.arch.barrier()
            # ---- online softmax, one warp per head: m_new = max(m_run, tile max); P = e4m3(exp(s - m_new) * 448)
            if warp < self.H:
                h = warp
                xs = []
                xmax = neg
                for cc in cutlass.range_constexpr(self.per_lane):
                    x = lg[h * TOK + lane + cc * WARP]
                    xs.append(x)
                    xmax = x if x > xmax else xmax
                tmax = cute.arch.warp_redux_sync(xmax, "fmax")
                mnew = tmax if tmax > m_run else m_run
                al = cute.math.exp(m_run - mnew)
                al = al if m_run > Float32(-1.0e38) else Float32(0.0)
                esum = Float32(0.0)
                for cc in cutlass.range_constexpr(self.per_lane):
                    ev = cute.math.exp(xs[cc] - mnew)
                    ev = ev if xs[cc] > Float32(-1.0e38) else Float32(0.0)
                    pv = ev * Float32(FP8_MAX)
                    esum = esum + pv                           # the unquantized P (x 448)
                    probs[packed_act_index(h, lane + cc * WARP)] = pv.to(Float8E4M3FN)
                l_run = l_run * al + cute.arch.warp_reduction(esum, operator.add)
                m_run = mnew
                if lane == 0:
                    alpha[h] = al
            cute.arch.barrier()
            # ---- P x V: warp owns latent tiles warp + 16 i; O rescaled, then the tile's 4 key chunks accumulated
            for i in cutlass.range_constexpr(self.dper):
                a0 = alpha[h0]
                a1 = alpha[h1]
                oc = Os[i]
                oc[((0, 0), 0, 0)] = oc[((0, 0), 0, 0)] * a0
                oc[((0, 1), 0, 0)] = oc[((0, 1), 0, 0)] * a0
                oc[((1, 0), 0, 0)] = oc[((1, 0), 0, 0)] * a1
                oc[((1, 1), 0, 0)] = oc[((1, 1), 0, 0)] * a1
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
                    rb = tm.make_fragment_B(thr.partition_B(fref))
                    cute.autovec_copy(cute.make_tensor((probs.iterator + (kc * WARP + lane) * 8).align(8),
                                                       cute.make_layout(((4, 2), 1, 1))), rb)
                    cute.gemm(tm, Os[i], ra, rb, Os[i])
            cute.arch.barrier()                                # buffer par, probs and alpha free for reuse

        # ---- the group's statistics (softmax warps) -> smem
        if warp < self.H:
            if lane == 0:
                sst[2 * warp] = m_run
                sst[2 * warp + 1] = l_run
        cute.arch.barrier()
        if cutlass.const_expr(self.ncta == 1):
            # one group: out = bf16(O / l)
            for i in cutlass.range_constexpr(self.dper):
                dt = warp + i * self.warps
                for a in cutlass.range_constexpr(2):
                    for bb in cutlass.range_constexpr(2):
                        hh = h0 if a == 0 else h1
                        dd = dt * MMA_ROWS_A + (row0 if bb == 0 else row1)
                        lv = sst[2 * hh + 1]
                        val = Os[i][((a, bb), 0, 0)] / lv
                        out[(m * self.H + hh) * self.latent + dd] = val.to(BFloat16)
        else:
            # partial bf16(O / 448) and (m, l) of group c; the row's last CTA merges in group order
            pbase = (m * self.ncta + c) * self.H
            for i in cutlass.range_constexpr(self.dper):
                dt = warp + i * self.warps
                for a in cutlass.range_constexpr(2):
                    for bb in cutlass.range_constexpr(2):
                        hh = h0 if a == 0 else h1
                        dd = dt * MMA_ROWS_A + (row0 if bb == 0 else row1)
                        val = Os[i][((a, bb), 0, 0)] / Float32(FP8_MAX)
                        partial[(pbase + hh) * self.latent + dd] = val.to(BFloat16)
            if t < 2 * self.H:
                stats[pbase * 2 + t] = sst[t]
            self.merge(t, m, partial, stats, cnt, out, last)

    @cute.jit
    def merge(self, t, m, partial, stats, cnt, out, last):
        cute.arch.barrier()                                    # every partial / stats store of this CTA is issued
        if t == 0:
            cute.arch.fence_acq_rel_gpu()                      # release them at gpu scope (cumulative over the barrier)
            old = cute.arch.atomic_add(cnt.iterator + m, Int32(1), sem="acq_rel", scope="gpu")
            last[0] = old
        cute.arch.barrier()
        if last[0] == Int32(self.ncta - 1):                    # block-uniform: this CTA arrived last for row m
            cute.arch.fence_acq_rel_gpu()                      # acquire the other CTAs' stores
            hm = t // (self.latent // 8)                       # 512 threads = 8 heads x 64 threads x 8 dims
            d0 = (t - hm * (self.latent // 8)) * 8
            mx = Float32(NEG_BIG)
            om = Float32(NEG_BIG)
            sm = Float32(0.0)
            acc = cute.make_rmem_tensor((8,), Float32)
            acc.fill(0.0)
            for cc in cutlass.range_constexpr(self.ncta):
                sb = ((m * self.ncta + cc) * self.H + hm)
                mloc = stats[sb * 2]
                lloc = stats[sb * 2 + 1]
                pv = cute.make_rmem_tensor((8,), BFloat16)
                cute.autovec_copy(cute.make_tensor((partial.iterator + (sb * self.latent + d0)).align(16),
                                                   cute.make_layout((8,))), pv)
                mx = mloc if mloc > mx else mx
                c0 = cute.math.exp(om - mx)
                c0 = c0 if om > Float32(-1.0e38) else Float32(0.0)
                c1 = cute.math.exp(mloc - mx)
                c1 = c1 if mloc > Float32(-1.0e38) else Float32(0.0)
                om = mx
                sm = sm * c0 + lloc * c1
                for k in cutlass.range_constexpr(8):
                    acc[k] = acc[k] * c0 + pv[k].to(Float32) * c1
            nsc = Float32(FP8_MAX) / sm
            o8 = cute.make_rmem_tensor((8,), BFloat16)
            for k in cutlass.range_constexpr(8):
                o8[k] = (acc[k] * nsc).to(BFloat16)
            cute.autovec_copy(o8, cute.make_tensor((out.iterator + ((m * self.H + hm) * self.latent + d0)).align(16),
                                                   cute.make_layout((8,))))
            if t == 0:
                cnt[m] = Int32(0)                              # re-arm (the next call's CTAs run after this grid)

