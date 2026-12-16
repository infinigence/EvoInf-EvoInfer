"""RMSNorm of the all-reduced latent partial (run_back's first step), CuTe-DSL (SIMT): one 224-thread CTA per row,
16 elements per thread.  y = bf16((x * rsqrt(mean(x^2) + eps)) * w), FP32 statistics (FlashInfer's order)."""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cutlass_dsl import Float32, Int32, Int64

from .k3m_ptx import (ptx_bf16x2_hi, ptx_bf16x2_lo, ptx_griddep_launch, ptx_griddep_wait, ptx_ld_global_nc_v4_b32,
                     ptx_pack_bf16x2, ptx_rsqrt, ptx_st_global_v4_u32)

D = 3584
THREADS = 224
EPS = 1e-5


class RmsNormKernel:
    def __init__(self, pdl: bool = True):
        self.pdl = pdl

    @cute.jit
    def __call__(self, x_ptr: cute.Pointer, w_ptr: cute.Pointer, y_ptr: cute.Pointer, n_rows: Int32,
                 stream: cuda.CUstream):
        @cute.struct
        class SharedStorage:
            red: cute.struct.MemRange[cutlass.Float32, 8]

        self.shared_storage = SharedStorage
        self.kernel(x_ptr, w_ptr, y_ptr).launch(grid=[n_rows, 1, 1], block=[THREADS, 1, 1], stream=stream,
                                                use_pdl=self.pdl)

    @cute.kernel
    def kernel(self, x_ptr: cute.Pointer, w_ptr: cute.Pointer, y_ptr: cute.Pointer):
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> 5
        lane = cute.arch.lane_idx()
        row, _, _ = cute.arch.block_idx()
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        red = storage.red.get_tensor(cute.make_layout(8))
        off = Int64(row) * (D * 2) + tid * 32
        wv = []
        for h in cutlass.range_constexpr(2):
            wv.extend(ptx_ld_global_nc_v4_b32(Int64(w_ptr.toint()) + tid * 32 + 16 * h))
        if cutlass.const_expr(self.pdl):
            ptx_griddep_launch()
            ptx_griddep_wait()
        xv = []
        for h in cutlass.range_constexpr(2):
            xv.extend(ptx_ld_global_nc_v4_b32(Int64(x_ptr.toint()) + off + 16 * h))
        x = []
        for q in cutlass.range_constexpr(8):
            x.append(ptx_bf16x2_lo(xv[q]))
            x.append(ptx_bf16x2_hi(xv[q]))
        ss = Float32(0.0)
        for i in cutlass.range_constexpr(16):
            ss = ss + x[i] * x[i]
        ss = cute.arch.warp_reduction_sum(ss)
        if lane == 0:
            red[warp] = ss
        cute.arch.barrier()
        tot = Float32(0.0)
        for w in cutlass.range_constexpr(THREADS // 32):
            tot = tot + red[w]
        rstd = ptx_rsqrt(tot / Float32(D) + Float32(EPS))
        o = []
        for q in cutlass.range_constexpr(8):
            o.append(ptx_pack_bf16x2((x[2 * q] * rstd) * ptx_bf16x2_lo(wv[q]),
                                     (x[2 * q + 1] * rstd) * ptx_bf16x2_hi(wv[q])))
        y = Int64(y_ptr.toint()) + off
        for h in cutlass.range_constexpr(2):
            ptx_st_global_v4_u32(y + 16 * h, o[4 * h], o[4 * h + 1], o[4 * h + 2], o[4 * h + 3])

