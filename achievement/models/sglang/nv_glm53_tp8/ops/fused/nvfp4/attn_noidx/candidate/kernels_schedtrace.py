"""Default-off logits scheduling observer; diagnostic timing only.

Arithmetic and the PDL boundary are AttnLogitsPHB's. Thread 0 records four
globaltimer landmarks and its SM ID in a private, per-CTA row. No atomic,
extra barrier, host read, or dependency is added. The end landmark is the
observer thread after combine_store, not a measurement of grid completion.
"""
import cutlass
import cutlass.cute as cute
from cutlass import Float8E4M3FN, Int32, Int64

from . import kernels as K
from .kernels import WARP, MMA_ROWS_A, MMA_ROWS_B, MMA_K, _fp8_mma_op, _lane_rows
from .kernels_shared import AttnLogitsPHB


class AttnLogitsScheduleTrace(AttnLogitsPHB):
    @cute.jit
    def __call__(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor,
                 L: cute.Tensor, trace: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(q8p, kv32, sel, L, trace, tm).launch(
            grid=[self.M * self.tiles, 1, 1], block=[WARP * self.segs, 1, 1],
            stream=stream, use_pdl=K.PDL and K.PDL_LOGITS)

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor,
               L: cute.Tensor, trace: cute.Tensor, tm: cute.TiledMma):
        thread, _, _ = cute.arch.thread_idx()
        entered, before_wait, after_wait = Int64(0), Int64(0), Int64(0)
        smid = Int32(0)
        if thread == 0:
            entered = cute.arch.globaltimer().to(Int64)
            smid = cute.arch.smid()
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
        s0 = sel[m * self.topk + j0]
        s1 = sel[m * self.topk + j1]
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
        if thread == 0:
            before_wait = cute.arch.globaltimer().to(Int64)
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()
        if thread == 0:
            after_wait = cute.arch.globaltimer().to(Int64)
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
        if thread == 0:
            ended = cute.arch.globaltimer().to(Int64)
            trace[bidx * 5 + 0] = entered
            trace[bidx * 5 + 1] = before_wait
            trace[bidx * 5 + 2] = after_wait
            trace[bidx * 5 + 3] = ended
            trace[bidx * 5 + 4] = smid.to(Int64)
