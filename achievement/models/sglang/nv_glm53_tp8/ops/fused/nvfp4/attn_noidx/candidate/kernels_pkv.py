from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Float8E4M3FN, Int32
from . import kernels as K
from . import kernels_shared as KS
from .kernels import WARP, MMA_ROWS_A, MMA_ROWS_B, MMA_K, FP8_MAX, LDSM_T_B8, _lane_rows


class PackSelectedKV:
    """32 slot rows per CTA, eight threads/row, five 16-byte vector rounds.

    All topk slots are written each call. Invalid, inactive or out-of-cache
    indices copy row zero, matching the on-contract consumers' fallback.
    Selection order is untouched; no input values are cached at setup.
    """

    def __init__(self, M: int, topk: int, cap: int):
        assert topk % 32 == 0 and cap % 64 == 0
        self.M, self.topk, self.cap = M, topk, cap

    @cute.jit
    def __call__(self, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor,
                 packed: cute.Tensor, stream):
        self.kernel(kv32, sel, pos, packed).launch(
            grid=[self.topk // 32, self.M, 1], block=[256, 1, 1], stream=stream, use_pdl=K.PDL)

    @cute.kernel
    def kernel(self, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, packed: cute.Tensor):
        t, _, _ = cute.arch.thread_idx()
        tile, m, _ = cute.arch.block_idx()
        slot = tile * 32 + t // 8
        lane8 = t % 8
        sv = sel[m * self.topk + slot]
        count = pos[m].to(Int32) + 1
        active = (slot < count) & (sv > 0) & (sv < self.cap)
        token = sv if active else Int32(0)
        # Graph inputs above are immutable during a call. Cache bytes below
        # belong to latent_norms2; no byte is read before its completion.
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        for part in cutlass.range_constexpr(5):
            vector = part * 8 + lane8
            if vector < 36:
                src = cute.make_tensor((kv32.iterator + token * 144 + vector * 4).align(16),
                                       cute.make_layout((4,)))
                dst = cute.make_tensor((packed.iterator + (m * self.topk + slot) * 144 + vector * 4).align(16),
                                       cute.make_layout((4,)))
                words = cute.make_rmem_tensor((4,), Int32)
                cute.autovec_copy(src, words)
                cute.autovec_copy(words, dst)


class AttnLogitsPacked(KS.AttnLogitsPHB):
    """PHB arithmetic, direct slot offsets into a published packed buffer."""

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, L: cute.Tensor, tm: cute.TiledMma):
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
        # Producer has already bounded and packed selection slots in their given order.
        w0 = (m * self.topk + j0) * (self.row // 4)
        w1 = (m * self.topk + j1) * (self.row // 4)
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
        self.combine_store(m, j0, j1, h0, h1, lane, seg, rC, L)


class AttnValuesPacked(KS.AttnValuesTPHA):
    """TPHA arithmetic, direct slot offsets into the same packed buffer."""

    @cute.kernel
    def kernel(self, D: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor, tm: cute.TiledMma):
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
        dummy = cute.make_tensor(D.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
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
        # kc's wait-then-trigger fences q2, whose activation wait fences pack_kv.
        # These slot rows are therefore published before this pre-wait read.
        wvs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            slot = (first + jj) * MMA_K + lane
            src = cute.make_tensor((kv32.iterator + ((m * self.topk + slot) * (self.row // 4)
                                   + dt * (MMA_ROWS_A // 4))).align(16), cute.make_layout((4,)))
            wv = cute.make_rmem_tensor((4,), Int32)
            cute.autovec_copy(src, wv)
            wvs.append(wv)
        wbase = seg * (self.seg_kb * 128)
        for jj in cutlass.range_constexpr(self.seg_kb):
            dst = cute.make_tensor((stage.iterator + (wbase + jj * 128 + lane * 4)).align(16), cute.make_layout((4,)))
            cute.autovec_copy(wvs[jj], dst)
        cute.arch.sync_warp()
        r32s = []
        if cutlass.const_expr(self.LDSM_PRE):                   # own smem only -- no producer data needed
            for jj in cutlass.range_constexpr(self.seg_kb):
                addr = (stage.iterator + (wbase + jj * 128 + lane * 4)).toint()
                w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[addr])
                r32 = cute.make_rmem_tensor((4,), Int32)
                r32[0] = w0
                r32[1] = w1
                r32[2] = w2
                r32[3] = w3
                r32s.append(r32)
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                     # only the digit planes are the producer's data
        # 1. ALL digit fragments of this warp's chunks, one burst of independent global loads
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = first + jj
            for dg in cutlass.range_constexpr(self.digits):
                rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(D.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
                srcB = cute.make_tensor((D.iterator + (m * self.digits + dg) * self.packed + (kb * WARP + lane) * 8).align(8),
                                        cute.make_layout(((4, 2), 1, 1)))
                cute.autovec_copy(srcB, rb)
                rBs.append(rb)
        # 2. all ldmatrix transposes of the staged value bytes (pre-wait under LDSM_PRE)
        if cutlass.const_expr(not self.LDSM_PRE):
            for jj in cutlass.range_constexpr(self.seg_kb):
                addr = (stage.iterator + (wbase + jj * 128 + lane * 4)).toint()
                w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[addr])
                r32 = cute.make_rmem_tensor((4,), Int32)
                r32[0] = w0
                r32[1] = w1
                r32[2] = w2
                r32[3] = w3
                r32s.append(r32)
        # 3. the MMA chain; only it keeps the warp-uniform validity guard
        for jj in cutlass.range_constexpr(self.seg_kb):
            if jj < n:
                rA = cute.make_tensor(cute.recast_ptr(r32s[jj].iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
                for dg in cutlass.range_constexpr(self.digits):
                    cute.gemm(tm, rCs[dg], rA, rBs[jj * self.digits + dg], rCs[dg])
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
