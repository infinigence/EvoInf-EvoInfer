from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Float8E4M3FN, Int32

from . import kernels as K
from .kernels import (WARP, _lane_rows, _fp8_mma_op, LDSM_T_B8, FP8_MAX, MMA_ROWS_A, MMA_ROWS_B, MMA_K, NEG_BIG)
from .kernels_shared import AttnLogitsPHB, AttnValuesTPHA


class AttnLogitsPHBS(AttnLogitsPHB):
    """AttnLogitsPHB + the per-tile softmax statistics (see the module docstring)."""

    @cute.jit
    def __call__(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, L: cute.Tensor,
                 ST: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(q8p, kv32, sel, pos, L, ST, tm).launch(grid=[self.M * self.tiles, 1, 1],
                                                           block=[WARP * self.segs, 1, 1],
                                                           stream=stream, use_pdl=K.PDL and K.PDL_LOGITS)

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, L: cute.Tensor,
               ST: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // self.tiles
        tile = bidx - m * self.tiles
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        j0 = tile * MMA_ROWS_A + row0
        j1 = tile * MMA_ROWS_A + row1
        # graph inputs, all pre-wait: the row's active-slot count and this lane's two slots
        p = pos[m].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        s0 = sel[m * self.topk + j0]
        s1 = sel[m * self.topk + j1]
        # bounded gather (AttnLogitsPHB): only 0 < s < capacity is an address, anything else reads row 0
        b0 = (s0 > 0) & (s0 < self.cap)
        b1 = (s1 > 0) & (s1 < self.cap)
        w0 = (s0 if b0 else 0) * (self.row // 4)
        w1 = (s1 if b1 else 0) * (self.row // 4)
        r32s = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            r32 = cute.make_rmem_tensor((4,), Int32)
            r32[0] = kv32[w0 + kb * 8 + (k0 >> 2)]
            r32[1] = kv32[w1 + kb * 8 + (k0 >> 2)]
            r32[2] = kv32[w0 + kb * 8 + (k1 >> 2)]
            r32[3] = kv32[w1 + kb * 8 + (k1 >> 2)]
            r32s.append(r32)
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                      # the FP8 query below comes from the producer grid
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
            srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8), cute.make_layout(((4, 2), 1, 1)))
            cute.autovec_copy(srcB, rb)
            rBs.append(rb)
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(L.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        for jj in cutlass.range_constexpr(self.seg_kb):
            rA = cute.make_tensor(cute.recast_ptr(r32s[jj].iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
            cute.gemm(tm, rC, rA, rBs[jj], rC)
        # combine the warps' partial sums (fixed order, warp 0), mask, scale, store L, then the tile statistics
        t00 = rC[((0, 0), 0, 0)]
        t10 = rC[((1, 0), 0, 0)]
        t01 = rC[((0, 1), 0, 0)]
        t11 = rC[((1, 1), 0, 0)]
        if cutlass.const_expr(self.segs > 1):
            smem = cutlass.utils.SmemAllocator()
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base = (seg * WARP + lane) * 4
            part[base + 0] = t00
            part[base + 1] = t10
            part[base + 2] = t01
            part[base + 3] = t11
            cute.arch.barrier()
        if seg == 0:
            if cutlass.const_expr(self.segs > 1):
                t00 = Float32(0.0)
                t10 = Float32(0.0)
                t01 = Float32(0.0)
                t11 = Float32(0.0)
                for sg in cutlass.range_constexpr(self.segs):
                    t00 = t00 + part[(sg * WARP + lane) * 4 + 0]
                    t10 = t10 + part[(sg * WARP + lane) * 4 + 1]
                    t01 = t01 + part[(sg * WARP + lane) * 4 + 2]
                    t11 = t11 + part[(sg * WARP + lane) * 4 + 3]
            sc = Float32(self.scale)
            neg = Float32(NEG_BIG)
            ok0 = (s0 >= 0) & (j0 < count)                  # the spec's active set (selmask predicate)
            ok1 = (s1 >= 0) & (j1 < count)
            v00 = (t00 * sc) if ok0 else neg
            v10 = (t10 * sc) if ok0 else neg
            v01 = (t01 * sc) if ok1 else neg
            v11 = (t11 * sc) if ok1 else neg
            L[(m * self.H + h0) * self.topk + j0] = v00
            L[(m * self.H + h1) * self.topk + j0] = v10
            L[(m * self.H + h0) * self.topk + j1] = v01
            L[(m * self.H + h1) * self.topk + j1] = v11
            # tile statistics per head: the 8 lanes sharing lane % 4 hold the same two heads (16 tokens)
            ma = v00 if v00 > v01 else v01
            mb = v10 if v10 > v11 else v11
            for off in cutlass.range_constexpr(3):
                oa = cute.arch.shuffle_sync_bfly(ma, offset=4 << off, mask=-1, mask_and_clamp=31)
                ob = cute.arch.shuffle_sync_bfly(mb, offset=4 << off, mask=-1, mask_and_clamp=31)
                ma = ma if ma > oa else oa
                mb = mb if mb > ob else ob
            ea = (cute.math.exp(v00 - ma) if ok0 else Float32(0.0)) + (cute.math.exp(v01 - ma) if ok1 else Float32(0.0))
            eb = (cute.math.exp(v10 - mb) if ok0 else Float32(0.0)) + (cute.math.exp(v11 - mb) if ok1 else Float32(0.0))
            for off in cutlass.range_constexpr(3):
                ea = ea + cute.arch.shuffle_sync_bfly(ea, offset=4 << off, mask=-1, mask_and_clamp=31)
                eb = eb + cute.arch.shuffle_sync_bfly(eb, offset=4 << off, mask=-1, mask_and_clamp=31)
            if lane < 4:
                ST[((m * self.H + h0) * self.tiles + tile) * 2] = ma
                ST[((m * self.H + h0) * self.tiles + tile) * 2 + 1] = ea
                ST[((m * self.H + h1) * self.tiles + tile) * 2] = mb
                ST[((m * self.H + h1) * self.tiles + tile) * 2 + 1] = eb


class AttnValuesTPHAS(AttnValuesTPHA):
    """AttnValuesTPHA whose probability digits are built in registers from L and ST (see the module docstring)."""

    def __init__(self, M: int, H: int, row_bytes: int, latent: int, topk: int, segs: int = 1, digits: int = 3,
                 valid_max: int = 0):
        super().__init__(M, H, row_bytes, latent, topk, segs, digits, valid_max)
        valid_max = valid_max or topk
        self.stat_tiles = (valid_max + MMA_ROWS_A - 1) // MMA_ROWS_A      # tiles the logits kernel launches
        assert self.stat_tiles % 4 == 0 and (self.stat_tiles // 4) % 2 == 0, self.stat_tiles
        self.st_vecs = self.stat_tiles // 4 // 2                           # 16-byte ST loads per lane (2 tiles each)

    @cute.jit
    def __call__(self, L: cute.Tensor, ST: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor,
                 compp: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(L, ST, kv32, sel, pos, compp, tm).launch(grid=[self.M * self.tiles, 1, 1],
                                                            block=[WARP * self.segs, 1, 1],
                                                            stream=stream, use_pdl=K.PDL)

    @cute.kernel
    def kernel(self, L: cute.Tensor, ST: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor,
               compp: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        row = bidx // self.tiles
        dt = bidx - row * self.tiles
        m = row
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        d0 = dt * MMA_ROWS_A + row0
        d1 = dt * MMA_ROWS_A + row1
        smem = cutlass.utils.SmemAllocator()
        stage = smem.allocate_tensor(Int32, cute.make_layout((self.segs * self.seg_kb * 128,)), byte_alignment=16)
        dummy = cute.make_tensor(L.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
        rCs = []
        for dg in cutlass.range_constexpr(self.digits):
            rc = tm.make_fragment_C(thr.partition_C(dummy))
            rc.fill(0.0)
            rCs.append(rc)
        p = pos[m].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        chunks = (count + (MMA_K - 1)) // MMA_K
        first = seg * self.seg_kb
        n = chunks - first
        n = n if n > 0 else Int32(0)
        n = n if n < self.seg_kb else Int32(self.seg_kb)
        # gather before the wait (AttnValuesTPHA): token indices, count-masked row words, warp stage
        svs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            svs.append(sel[m * self.topk + (first + jj) * MMA_K + lane])
        wvs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            sv = svs[jj]
            active = (sv > 0) & (((first + jj) * MMA_K + lane) < count)
            src = cute.make_tensor((kv32.iterator + ((sv if active else 0) * (self.row // 4) + dt * (MMA_ROWS_A // 4))).align(16),
                                   cute.make_layout((4,)))
            wv = cute.make_rmem_tensor((4,), Int32)
            cute.autovec_copy(src, wv)
            wvs.append(wv)
        wbase = seg * (self.seg_kb * 128)
        for jj in cutlass.range_constexpr(self.seg_kb):
            dst = cute.make_tensor((stage.iterator + (wbase + jj * 128 + lane * 4)).align(16), cute.make_layout((4,)))
            cute.autovec_copy(wvs[jj], dst)
        cute.arch.sync_warp()
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                     # L and ST are the producer's (attn_logits) data
        # 1. one burst of independent loads: this lane's quarter of the head's tile statistics, and the 8 logits
        #    of every chunk (two 16-byte loads per chunk: tokens k0..k0+3 and k1..k1+3 of the lane's head)
        hd = lane >> 2                                          # the B operand's head of this lane (packed_act_index)
        q = lane & 3
        sb = (m * self.H + hd) * (self.stat_tiles * 2) + q * (self.st_vecs * 4)
        stv = []
        for i in cutlass.range_constexpr(self.st_vecs):
            v4 = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((ST.iterator + (sb + i * 4)).align(16), cute.make_layout((4,))), v4)
            stv.append(v4)
        lrow = (m * self.H + hd) * self.topk
        lvs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = first + jj
            for sg in cutlass.range_constexpr(2):
                v4 = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((L.iterator + (lrow + kb * MMA_K + (k0 if sg == 0 else k1))).align(16),
                                                   cute.make_layout((4,))), v4)
                lvs.append(v4)
        # 2. all ldmatrix transposes of the staged value bytes
        r32s = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            addr = (stage.iterator + (wbase + jj * 128 + lane * 4)).toint()
            w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[addr])
            r32 = cute.make_rmem_tensor((4,), Int32)
            r32[0] = w0
            r32[1] = w1
            r32[2] = w2
            r32[3] = w3
            r32s.append(r32)
        # 3. the head's softmax statistics: M = max over the tiles, total = sum s_tile * exp(m_tile - M)
        #    (this lane holds tiles q * stat_tiles/4 .. + stat_tiles/4 - 1; the quad combines with two shuffles)
        mx = Float32(NEG_BIG)
        for i in cutlass.range_constexpr(self.st_vecs):
            for t in cutlass.range_constexpr(2):
                v = stv[i][2 * t]
                mx = mx if mx > v else v
        for off in cutlass.range_constexpr(2):
            o = cute.arch.shuffle_sync_bfly(mx, offset=1 << off, mask=-1, mask_and_clamp=31)
            mx = mx if mx > o else o
        tot = Float32(0.0)
        for i in cutlass.range_constexpr(self.st_vecs):
            for t in cutlass.range_constexpr(2):
                tot = tot + stv[i][2 * t + 1] * cute.math.exp(stv[i][2 * t] - mx)
        for off in cutlass.range_constexpr(2):
            tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=1 << off, mask=-1, mask_and_clamp=31)
        pscale = Float32(FP8_MAX) / tot
        # 4. the digits of every chunk, built in registers (the softmax kernel's split), then the MMA chain;
        #    only the MMAs keep the warp-uniform validity guard (inactive slots hold L = NEG_BIG -> digits 0)
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            rems = []
            for sg in cutlass.range_constexpr(2):
                for b in cutlass.range_constexpr(4):
                    rems.append(cute.math.exp(lvs[jj * 2 + sg][b] - mx) * pscale)
            for dg in cutlass.range_constexpr(self.digits):
                rb32 = cute.make_rmem_tensor((2,), Int32)
                for sg in cutlass.range_constexpr(2):
                    word = Int32(0)
                    for b in cutlass.range_constexpr(4):
                        a8 = rems[sg * 4 + b].to(Float8E4M3FN)
                        word = word | ((a8.bitcast(cutlass.Int8).to(Int32) & 0xFF) << (8 * b))
                        rems[sg * 4 + b] = (rems[sg * 4 + b] - a8.to(Float32)) * Float32(16.0)
                    rb32[sg] = word
                rBs.append(rb32)
        for jj in cutlass.range_constexpr(self.seg_kb):
            if jj < n:
                rA = cute.make_tensor(cute.recast_ptr(r32s[jj].iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
                for dg in cutlass.range_constexpr(self.digits):
                    rB = cute.make_tensor(cute.recast_ptr(rBs[jj * self.digits + dg].iterator, dtype=Float8E4M3FN),
                                          cute.make_layout(((4, 2), 1, 1)))
                    cute.gemm(tm, rCs[dg], rA, rB, rCs[dg])
        vals = []
        for a in cutlass.range_constexpr(2):
            for bb in cutlass.range_constexpr(2):
                val = rCs[0][((a, bb), 0, 0)]
                for dg in cutlass.range_constexpr(1, self.digits):
                    val = val + rCs[dg][((a, bb), 0, 0)] * Float32(1.0 / 16.0 ** dg)
                vals.append(val)
        if cutlass.const_expr(self.segs > 1):
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base4 = (seg * WARP + lane) * 4
            for i in cutlass.range_constexpr(4):
                part[base4 + i] = vals[i]
            cute.arch.barrier()
        inv = Float32(1.0 / FP8_MAX)
        if seg == 0:                                    # only warp 0 combines and writes; the others are done
            for a in cutlass.range_constexpr(2):
                for bb in cutlass.range_constexpr(2):
                    acc = vals[a * 2 + bb]
                    if cutlass.const_expr(self.segs > 1):
                        acc = Float32(0.0)
                        for sg in cutlass.range_constexpr(self.segs):
                            acc = acc + part[(sg * WARP + lane) * 4 + a * 2 + bb]
                    hh = h0 if a == 0 else h1
                    dd = d0 if bb == 0 else d1
                    compp[row * (self.H * self.latent) + hh * self.latent + dd] = (acc * inv).to(BFloat16)
