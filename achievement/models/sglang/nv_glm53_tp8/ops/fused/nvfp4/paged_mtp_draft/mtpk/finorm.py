"""RMSNorm and fused residual add + RMSNorm, bit-compatible with the reference's kernels.

Copied (Apache License 2.0, Copyright (c) 2025 by FlashInfer team) from flashinfer/norm/kernels/rmsnorm.py
(RMSNormKernel) and fused_add_rmsnorm.py (FusedAddRMSNormKernel) and their helpers in flashinfer/norm/utils.py,
reduced to the configuration the draft step uses (BF16, H = 6144, one CTA per row pair, no cluster). The reference
runs exactly these CuTe-DSL kernels (sgl_kernel.rmsnorm / fused_add_rmsnorm dispatch to them on SM100), so keeping
their thread-value layout, the TensorSSA reduction and the butterfly / block reduction order makes `pre` and the
final hidden bitwise identical to the reference's for identical inputs (the draft step's error cascade starts at
tiny differences of exactly these tensors).

    rmsnorm(x [M, H], w [H], y [M, H], eps)                y = bf16(x * rsqrt(mean(x^2) + eps) * w)
    fused_add_rmsnorm(x [M, H], r [M, H], w [H], eps)      r = bf16(x + r); x = bf16((x + r) * rstd * w)
"""
from __future__ import annotations

import math
import operator

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int64

from . import common

COPY_BITS = 128


@cute.jit
def warp_reduce(val, op, width: cutlass.Constexpr[int] = 32):
    for i in cutlass.range_constexpr(int(math.log2(width))):
        val = op(val, cute.arch.shuffle_sync_bfly(val, offset=1 << i))
    return val


@cute.jit
def block_reduce_multirow(val: Float32, op, reduction_buffer: cute.Tensor, init_val: Float32) -> Float32:
    lane_idx = cute.arch.lane_idx()
    warp_idx = cute.arch.warp_idx()
    warps_per_row = cute.size(reduction_buffer.shape[1])
    row_idx = warp_idx // warps_per_row
    col_idx = warp_idx % warps_per_row
    if lane_idx == 0:
        reduction_buffer[row_idx, col_idx] = val
    cute.arch.barrier()
    block_reduce_val = init_val
    if lane_idx < warps_per_row:
        block_reduce_val = reduction_buffer[row_idx, lane_idx]
    return warp_reduce(block_reduce_val, op)


@cute.jit
def row_reduce_sum_multirow(x: cute.TensorSSA, threads_per_row: cutlass.Constexpr[int], reduction_buffer: cute.Tensor):
    local_val = x.reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0)
    warp_width = min(threads_per_row, 32)
    warp_val = warp_reduce(local_val, operator.add, width=warp_width)
    warps_per_row = max(threads_per_row // 32, 1)
    if cutlass.const_expr(warps_per_row > 1):
        return block_reduce_multirow(warp_val, operator.add, reduction_buffer, Float32(0.0))
    else:
        return warp_val


@cute.jit
def predicate_k(tXcX: cute.Tensor, limit: int) -> cute.Tensor:
    tXpX = cute.make_rmem_tensor(
        cute.make_layout((cute.size(tXcX, mode=[0, 1]), cute.size(tXcX, mode=[1]), cute.size(tXcX, mode=[2])),
                         stride=(cute.size(tXcX, mode=[2]), 0, 1)), cutlass.Boolean)
    for rest_v in cutlass.range_constexpr(tXpX.shape[0]):
        for rest_k in cutlass.range_constexpr(tXpX.shape[2]):
            tXpX[rest_v, 0, rest_k] = cute.elem_less(tXcX[(0, rest_v), 0, rest_k][1], limit)
    return tXpX


class _Cfg:
    """FlashInfer's RMSNormKernel configuration for H (no cluster: asserted)."""

    def __init__(self, H: int, fused: bool):
        self.dtype = cutlass.BFloat16
        self.H = H
        elem_bytes = 2
        max_vec_size = COPY_BITS // 8 // elem_bytes
        h_align = H & (-H)
        self.vec_size = min(h_align, max_vec_size)
        self.copy_bits = self.vec_size * 16
        self.threads_per_row = (8 if H <= 64 else 16 if H <= 128 else 32 if H <= 3072 else 64 if H <= 6144
                                else 128 if H <= 16384 else 256)
        self.num_threads = 128 if H <= 16384 else 256
        self.rows_per_block = self.num_threads // self.threads_per_row
        self.warps_per_row = max(self.threads_per_row // 32, 1)
        self.num_vec_blocks = max(1, (H // self.vec_size + self.threads_per_row - 1) // self.threads_per_row)
        self.cols_per_tile = self.vec_size * self.num_vec_blocks * self.threads_per_row
        try:
            optin = torch.cuda.get_device_properties(torch.cuda.current_device()).shared_memory_per_block_optin
        except (RuntimeError, AssertionError):
            optin = 232448                          # sm103 (local compile checks without a GPU)
        tiles = 2 if fused else 1
        tile_bytes = tiles * self.rows_per_block * self.cols_per_tile * elem_bytes
        smem_needed = tile_bytes + self.rows_per_block * self.warps_per_row * 4
        limit = optin // 2 if fused else optin
        assert smem_needed <= limit, "this copy keeps only the cluster_n == 1 configuration"
        self.use_async_copy = tile_bytes <= optin // 2
        self.fused = fused

    def tv(self):
        shape = ((self.threads_per_row, self.rows_per_block), (self.vec_size, self.num_vec_blocks))
        stride = ((self.vec_size * self.rows_per_block, 1),
                  (self.rows_per_block, self.rows_per_block * self.vec_size * self.threads_per_row))
        return shape, stride

    def smem_bytes(self):
        tiles = 2 if self.fused else 1
        tile_bytes = tiles * self.rows_per_block * self.cols_per_tile * 2 if self.use_async_copy else 0
        return tile_bytes + self.rows_per_block * self.warps_per_row * 4


class RMSNormKernel(_Cfg):
    def __init__(self, H: int):
        super().__init__(H, False)

    @cute.jit
    def __call__(self, mX: cute.Tensor, mW: cute.Tensor, mY: cute.Tensor, M: Int64, eps: Float32, stream):
        tv_shape, tv_stride = self.tv()
        tv_layout = cute.make_layout(tv_shape, stride=tv_stride)
        tiler_mn = (self.rows_per_block, self.cols_per_tile)
        self.kernel(mX, mW, mY, M, eps, tv_layout, tiler_mn).launch(
            grid=[cute.ceil_div(M, self.rows_per_block), 1, 1], block=[self.num_threads, 1, 1],
            smem=self.smem_bytes(), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, mX: cute.Tensor, mW: cute.Tensor, mY: cute.Tensor, M: Int64, eps: Float32,
               tv_layout: cute.Layout, tiler_mn: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        H = self.H
        threads_per_row = tv_layout.shape[0][0]
        rows_per_block = tiler_mn[0]
        warps_per_row = max(threads_per_row // 32, 1)
        smem = cutlass.utils.SmemAllocator()
        if cutlass.const_expr(self.use_async_copy):
            sX = smem.allocate_tensor(mX.element_type, cute.make_ordered_layout(tiler_mn, order=(1, 0)),
                                      byte_alignment=16)
        reduction_buffer = smem.allocate_tensor(Float32, cute.make_layout((rows_per_block, warps_per_row)),
                                                byte_alignment=4)
        idX = cute.make_identity_tensor(mX.shape)
        gX = cute.local_tile(mX, tiler_mn, (bidx, 0))
        gY = cute.local_tile(mY, tiler_mn, (bidx, 0))
        cX = cute.local_tile(idX, tiler_mn, (bidx, 0))
        mW_2d = cute.make_tensor(mW.iterator, cute.prepend(mW.layout, cute.make_layout((tiler_mn[0],), stride=(0,))))
        gW = cute.local_tile(mW_2d, tiler_mn, (0, 0))
        copy_atom_sync = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), mX.element_type,
                                             num_bits_per_copy=self.copy_bits)
        copy_atom_store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), mY.element_type,
                                              num_bits_per_copy=self.copy_bits)
        if cutlass.const_expr(self.use_async_copy):
            copy_atom_async = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), mX.element_type,
                                                  num_bits_per_copy=self.copy_bits)
            tiled_copy_load = cute.make_tiled_copy(copy_atom_async, tv_layout, tiler_mn)
        else:
            tiled_copy_load = cute.make_tiled_copy(copy_atom_sync, tv_layout, tiler_mn)
        tiled_copy_W = cute.make_tiled_copy(copy_atom_sync, tv_layout, tiler_mn)
        tiled_copy_store = cute.make_tiled_copy(copy_atom_store, tv_layout, tiler_mn)
        thr_copy_X = tiled_copy_load.get_slice(tidx)
        thr_copy_W = tiled_copy_W.get_slice(tidx)
        thr_copy_O = tiled_copy_store.get_slice(tidx)
        tXgX = thr_copy_X.partition_S(gX)
        tXcX = thr_copy_X.partition_S(cX)
        tXrX = cute.make_fragment_like(tXgX)
        if cutlass.const_expr(self.use_async_copy):
            tXsX = thr_copy_X.partition_D(sX)
        tWgW = thr_copy_W.partition_S(gW)
        tWrW = cute.make_fragment_like(tWgW)
        tXrW = thr_copy_X.retile(tWrW)
        tXgO = thr_copy_O.partition_D(gY)
        tXrO = cute.make_fragment_like(tXgO)
        tXpX = predicate_k(tXcX, limit=H)
        tWpW = predicate_k(thr_copy_W.partition_S(cX), limit=H)
        row_coord = tXcX[(0, 0), 0, 0]
        row_in_bounds = row_coord[0] < M
        if cutlass.const_expr(self.use_async_copy):
            if row_in_bounds:
                cute.copy(copy_atom_async, tXgX, tXsX, pred=tXpX)
            cute.arch.cp_async_commit_group()
            cute.copy(copy_atom_sync, tWgW, tWrW, pred=tWpW)
            cute.arch.cp_async_wait_group(0)
            cute.autovec_copy(tXsX, tXrX)
        else:
            tXrX.store(cute.zeros_like(tXrX, dtype=mX.element_type))
            if row_in_bounds:
                cute.copy(copy_atom_sync, tXgX, tXrX, pred=tXpX)
            cute.copy(copy_atom_sync, tWgW, tWrW, pred=tWpW)
        x = tXrX.load().to(Float32)
        x_sq = x * x
        sum_sq = row_reduce_sum_multirow(x_sq, threads_per_row, reduction_buffer)
        mean_sq = sum_sq / Float32(H)
        rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)
        cute.arch.barrier()
        if cutlass.const_expr(self.use_async_copy):
            cute.autovec_copy(tXsX, tXrX)
            x = tXrX.load().to(Float32)
        w = tXrW.load().to(Float32)
        y = x * rstd * (w + Float32(0.0))
        tXrO.store(y.to(mY.element_type))
        if row_in_bounds:
            cute.copy(copy_atom_store, tXrO, tXgO, pred=tXpX)
        cute.arch.griddepcontrol_launch_dependents()


class FusedAddRMSNormKernel(_Cfg):
    def __init__(self, H: int):
        super().__init__(H, True)

    @cute.jit
    def __call__(self, mX: cute.Tensor, mR: cute.Tensor, mW: cute.Tensor, M: Int64, eps: Float32, stream):
        tv_shape, tv_stride = self.tv()
        tv_layout = cute.make_layout(tv_shape, stride=tv_stride)
        tiler_mn = (self.rows_per_block, self.cols_per_tile)
        self.kernel(mX, mR, mW, M, eps, tv_layout, tiler_mn).launch(
            grid=[cute.ceil_div(M, self.rows_per_block), 1, 1], block=[self.num_threads, 1, 1],
            smem=self.smem_bytes(), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, mX: cute.Tensor, mR: cute.Tensor, mW: cute.Tensor, M: Int64, eps: Float32,
               tv_layout: cute.Layout, tiler_mn: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        H = self.H
        threads_per_row = tv_layout.shape[0][0]
        rows_per_block = tiler_mn[0]
        warps_per_row = max(threads_per_row // 32, 1)
        smem = cutlass.utils.SmemAllocator()
        if cutlass.const_expr(self.use_async_copy):
            sX = smem.allocate_tensor(mX.element_type, cute.make_ordered_layout(tiler_mn, order=(1, 0)),
                                      byte_alignment=16)
            sR = smem.allocate_tensor(mR.element_type, cute.make_ordered_layout(tiler_mn, order=(1, 0)),
                                      byte_alignment=16)
        reduction_buffer = smem.allocate_tensor(Float32, cute.make_layout((rows_per_block, warps_per_row)),
                                                byte_alignment=4)
        idX = cute.make_identity_tensor(mX.shape)
        gX = cute.local_tile(mX, tiler_mn, (bidx, 0))
        gR = cute.local_tile(mR, tiler_mn, (bidx, 0))
        cX = cute.local_tile(idX, tiler_mn, (bidx, 0))
        mW_2d = cute.make_tensor(mW.iterator, cute.prepend(mW.layout, cute.make_layout((tiler_mn[0],), stride=(0,))))
        gW = cute.local_tile(mW_2d, tiler_mn, (0, 0))
        copy_atom_sync = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), mX.element_type,
                                             num_bits_per_copy=self.copy_bits)
        copy_atom_store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), mX.element_type,
                                              num_bits_per_copy=self.copy_bits)
        if cutlass.const_expr(self.use_async_copy):
            copy_atom_async = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), mX.element_type,
                                                  num_bits_per_copy=self.copy_bits)
            tiled_copy_load = cute.make_tiled_copy(copy_atom_async, tv_layout, tiler_mn)
        else:
            tiled_copy_load = cute.make_tiled_copy(copy_atom_sync, tv_layout, tiler_mn)
        tiled_copy_W = cute.make_tiled_copy(copy_atom_sync, tv_layout, tiler_mn)
        tiled_copy_store = cute.make_tiled_copy(copy_atom_store, tv_layout, tiler_mn)
        thr_copy_X = tiled_copy_load.get_slice(tidx)
        thr_copy_W = tiled_copy_W.get_slice(tidx)
        thr_copy_O = tiled_copy_store.get_slice(tidx)
        tXgX = thr_copy_X.partition_S(gX)
        tXcX = thr_copy_X.partition_S(cX)
        tXrX = cute.make_fragment_like(tXgX)
        tRgR = thr_copy_X.partition_S(gR)
        tRrR = cute.make_fragment_like(tRgR)
        if cutlass.const_expr(self.use_async_copy):
            tXsX = thr_copy_X.partition_D(sX)
            tRsR = thr_copy_X.partition_D(sR)
        tWgW = thr_copy_W.partition_S(gW)
        tWrW = cute.make_fragment_like(tWgW)
        tXrW = thr_copy_X.retile(tWrW)
        tXgO = thr_copy_O.partition_D(gX)
        tRgO = thr_copy_O.partition_D(gR)
        tXrO = cute.make_fragment_like(tXgO)
        tXpX = predicate_k(tXcX, limit=H)
        tWpW = predicate_k(thr_copy_W.partition_S(cX), limit=H)
        row_coord = tXcX[(0, 0), 0, 0]
        row_in_bounds = row_coord[0] < M
        if cutlass.const_expr(self.use_async_copy):
            if row_in_bounds:
                cute.copy(copy_atom_async, tXgX, tXsX, pred=tXpX)
                cute.copy(copy_atom_async, tRgR, tRsR, pred=tXpX)
            cute.arch.cp_async_commit_group()
            cute.copy(copy_atom_sync, tWgW, tWrW, pred=tWpW)
            cute.arch.cp_async_wait_group(0)
            cute.autovec_copy(tXsX, tXrX)
            cute.autovec_copy(tRsR, tRrR)
        else:
            tXrX.store(cute.zeros_like(tXrX, dtype=mX.element_type))
            tRrR.store(cute.zeros_like(tRrR, dtype=mR.element_type))
            if row_in_bounds:
                cute.copy(copy_atom_sync, tXgX, tXrX, pred=tXpX)
                cute.copy(copy_atom_sync, tRgR, tRrR, pred=tXpX)
            cute.copy(copy_atom_sync, tWgW, tWrW, pred=tWpW)
        x_in = tXrX.load().to(Float32)
        r_in = tRrR.load().to(Float32)
        h = x_in + r_in
        tXrO.store(h.to(mR.element_type))
        if row_in_bounds:
            cute.copy(copy_atom_store, tXrO, tRgO, pred=tXpX)
        h_sq = h * h
        sum_sq = row_reduce_sum_multirow(h_sq, threads_per_row, reduction_buffer)
        mean_sq = sum_sq / Float32(H)
        rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)
        cute.arch.barrier()
        w = tXrW.load().to(Float32)
        y = h * rstd * (w + Float32(0.0))
        tXrO.store(y.to(mX.element_type))
        if row_in_bounds:
            cute.copy(copy_atom_store, tXrO, tXgO, pred=tXpX)
        cute.arch.griddepcontrol_launch_dependents()


def _fake(H):
    return cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(64), H), stride_order=(1, 0),
                                                 assumed_align=math.gcd(128, H * 2))


def compile_rmsnorm(H: int):
    w = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (H,), assumed_align=16)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(RMSNormKernel(H), _fake(H), w, _fake(H), Int64(1), Float32(1e-6), stream,
                        options=f"--enable-tvm-ffi --gpu-arch {common.ARCH}")


def compile_fused_add_rmsnorm(H: int):
    w = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (H,), assumed_align=16)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(FusedAddRMSNormKernel(H), _fake(H), _fake(H), w, Int64(1), Float32(1e-6), stream,
                        options=f"--enable-tvm-ffi --gpu-arch {common.ARCH}")
