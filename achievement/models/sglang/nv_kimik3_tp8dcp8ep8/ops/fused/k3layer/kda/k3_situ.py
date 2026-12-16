"""The shared expert's activation of the K3 MoE block, standalone (the same math as k3m_route.RouteKernelWS's SiTU part,
so the shared path is unchanged bit for bit):

    act[n, j] = bf16(4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)),   g = F[n, j], u = F[n, 768 + j]   (FP32 F)

for N rows of the front GEMM's FP32 output F (row stride ``ld`` floats: 6016 for the replicated front GEMM, 2096 for
the rank-split one; with ``k_split`` S > 1 the S K-split partials F[s, n, :] -- stacked at a stride of N rows -- are
summed in split order, as the route kernel does). One 96-thread CTA per row, 8 outputs per thread, one 16-byte store
each. It lets the shared down GEMM run right after the front GEMM, before the route kernel (op_moe SITU_FIRST /
SHARED_SIDE).
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import make_ptr

from . import k3_seam as ks
from .op_moe.k3m_ptx import ptx_ex2      # (the route kernel's ex2.approx.ftz: the same bits)

GU = 1536
THREADS = GU // 2 // 8            # 96
LOG2E = 1.4426950408889634
SITU_BETA, SITU_LBETA = 4.0, 25.0
_COMPILED = {}


class Situ:
    def __init__(self, k_split: int = 1):
        assert k_split >= 1
        self.S = k_split

    @cute.jit
    def __call__(self, f_ptr: cute.Pointer, act_ptr: cute.Pointer, n_rows: Int32, ld: Int32, stream: cuda.CUstream):
        self.kernel(f_ptr, act_ptr, n_rows, ld).launch(grid=[n_rows, 1, 1], block=[THREADS, 1, 1], stream=stream,
                                                       use_pdl=True)

    @cute.kernel
    def kernel(self, f_ptr: cute.Pointer, act_ptr: cute.Pointer, n_rows: Int32, ld: Int32):
        t, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ks.griddep_launch()
        ks.griddep_wait()
        f_base = Int64(f_ptr.toint()) + Int64(row) * Int64(ld) * 4
        split_stride = Int64(n_rows) * Int64(ld) * 4
        j0 = t * 8
        gv = []
        uv = []
        for h in cutlass.range_constexpr(2):
            g4 = ks.ld_v4(f_base + (j0 + 4 * h) * 4)
            u4 = ks.ld_v4(f_base + (GU // 2 + j0 + 4 * h) * 4)
            for q in cutlass.range_constexpr(4):
                gv.append(ks.f32_from_bits(g4[q]))
                uv.append(ks.f32_from_bits(u4[q]))
        for s in cutlass.range_constexpr(1, self.S):
            for h in cutlass.range_constexpr(2):
                g4 = ks.ld_v4(f_base + split_stride * s + (j0 + 4 * h) * 4)
                u4 = ks.ld_v4(f_base + split_stride * s + (GU // 2 + j0 + 4 * h) * 4)
                for q in cutlass.range_constexpr(4):
                    gv[4 * h + q] = gv[4 * h + q] + ks.f32_from_bits(g4[q])
                    uv[4 * h + q] = uv[4 * h + q] + ks.f32_from_bits(u4[q])
        o = []
        for q in cutlass.range_constexpr(8):
            sg = Float32(1.0) / (Float32(1.0) + ptx_ex2((Float32(0.0) - gv[q]) * Float32(LOG2E)))
            gate = Float32(SITU_BETA) * cute.math.tanh(gv[q] * Float32(1.0 / SITU_BETA)) * sg
            up = Float32(SITU_LBETA) * cute.math.tanh(uv[q] * Float32(1.0 / SITU_LBETA))
            o.append(gate * up)
        ks.st_v4(Int64(act_ptr.toint()) + Int64(row) * (GU // 2 * 2) + j0 * 2, ks.pack(o[0], o[1]),
                 ks.pack(o[2], o[3]), ks.pack(o[4], o[5]), ks.pack(o[6], o[7]))


def _ptr(address, dtype):
    return make_ptr(dtype, address if isinstance(address, int) else address.data_ptr(), cute.AddressSpace.gmem,
                    assumed_align=16)


def situ(F, act, n_rows, ld, k_split=1):
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    args = (_ptr(F, cutlass.Float32), _ptr(act, cutlass.BFloat16), Int32(n_rows), Int32(ld), stream)
    key = ("situ", k_split)
    if key not in _COMPILED:
        _COMPILED[key] = cute.compile(Situ(k_split), *args)
    _COMPILED[key](*args)
