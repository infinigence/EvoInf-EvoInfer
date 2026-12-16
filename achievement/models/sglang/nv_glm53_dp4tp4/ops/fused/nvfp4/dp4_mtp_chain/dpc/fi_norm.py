"""    the row (x, or x and r for the fused add) -> threads 0 .. num_threads - 1 partition the (rows_per_block, H) tile
    with the reference's TV layout and copy atom -> h = x (+ r) in FP32, h^2, the TensorSSA reduce, the xor
    butterflies 1 .. 16, the 2-D block reduce -> sum; rstd = rsqrt(sum / H + eps) (fastmath)

The elementwise outputs (bf16((h * rstd) * w)) do not depend on the thread layout; the callers compute them.
"""
from __future__ import annotations

import math
import operator

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32

COPY_BITS = 128


class FiCfg:
    """RMSNormKernel's configuration for a BF16 row of H (cluster_n 1)."""

    def __init__(self, H: int):
        self.H = H
        elem_bytes = 2
        h_align = H & (-H)
        self.vec_size = min(h_align, COPY_BITS // 8 // elem_bytes)
        self.copy_bits = self.vec_size * 16
        self.threads_per_row = (8 if H <= 64 else 16 if H <= 128 else 32 if H <= 3072 else 64 if H <= 6144
                                else 128 if H <= 16384 else 256)
        self.num_threads = 128 if H <= 16384 else 256
        self.rows_per_block = self.num_threads // self.threads_per_row
        self.warps_per_row = max(self.threads_per_row // 32, 1)
        self.num_vec_blocks = max(1, (H // self.vec_size + self.threads_per_row - 1) // self.threads_per_row)
        self.cols_per_tile = self.vec_size * self.num_vec_blocks * self.threads_per_row
        assert self.cols_per_tile == H
        self.tv_shape = ((self.threads_per_row, self.rows_per_block), (self.vec_size, self.num_vec_blocks))
        self.tv_stride = ((self.vec_size * self.rows_per_block, 1),
                          (self.rows_per_block, self.rows_per_block * self.vec_size * self.threads_per_row))
        self.tile_elems = self.rows_per_block * H          # the staging tile (BF16 elements)
        self.red_words = self.rows_per_block * self.warps_per_row

    def stage_layout(self):
        return cute.make_layout((self.rows_per_block, self.H), stride=(self.H, 1))

    def red_layout(self):
        return cute.make_layout((self.rows_per_block, self.warps_per_row), stride=(self.warps_per_row, 1))

    @cute.jit
    def row_sumsq(self, sx: cute.Tensor, sr, red: cute.Tensor, tidx: Int32, bar_id: cutlass.Constexpr[int]):
        """The reference's sum of h^2 of the staged rows (threads 0 .. num_threads - 1 only): sx / sr shared BF16
        tensors (stage_layout(); sr None: rmsnorm, else h = x + r), red FP32 (red_layout()). Thread tidx gets the sum
        of tile row tidx // threads_per_row."""
        tv_layout = cute.make_layout(self.tv_shape, stride=self.tv_stride)
        tiler_mn = (self.rows_per_block, self.H)
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=self.copy_bits)
        tiled = cute.make_tiled_copy(atom, tv_layout, tiler_mn)
        thr = tiled.get_slice(tidx)
        tXsX = thr.partition_S(sx)
        tXrX = cute.make_fragment_like(tXsX)
        cute.autovec_copy(tXsX, tXrX)
        h = tXrX.load().to(Float32)
        if cutlass.const_expr(sr is not None):
            tRsR = thr.partition_S(sr)
            tRrR = cute.make_fragment_like(tRsR)
            cute.autovec_copy(tRsR, tRrR)
            h = h + tRrR.load().to(Float32)
        h_sq = h * h
        local_val = h_sq.reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0)
        warp_val = warp_reduce(local_val, operator.add, width=min(self.threads_per_row, 32))
        if cutlass.const_expr(self.warps_per_row > 1):
            warp_val = block_reduce_multirow(warp_val, operator.add, red, Float32(0.0), self.num_threads, bar_id)
        return warp_val


@cute.jit
def warp_reduce(val, op, width: cutlass.Constexpr[int] = 32):
    for i in cutlass.range_constexpr(int(math.log2(width))):
        val = op(val, cute.arch.shuffle_sync_bfly(val, offset=1 << i))
    return val


@cute.jit
def block_reduce_multirow(val: Float32, op, reduction_buffer: cute.Tensor, init_val: Float32,
                          nthr: cutlass.Constexpr[int], bar_id: cutlass.Constexpr[int]) -> Float32:
    """utils.block_reduce_multirow with its CTA barrier as a named barrier over the reduction's threads."""
    lane_idx = cute.arch.lane_idx()
    warp_idx = cute.arch.warp_idx()
    warps_per_row = cute.size(reduction_buffer.shape[1])
    row_idx = warp_idx // warps_per_row
    col_idx = warp_idx % warps_per_row
    if lane_idx == 0:
        reduction_buffer[row_idx, col_idx] = val
    cute.arch.barrier(barrier_id=bar_id, number_of_threads=nthr)
    block_reduce_val = init_val
    if lane_idx < warps_per_row:
        block_reduce_val = reduction_buffer[row_idx, lane_idx]
    return warp_reduce(block_reduce_val, op)


@cute.jit
def rstd_of(sum_sq: Float32, H: cutlass.Constexpr[int], eps: Float32) -> Float32:
    mean_sq = sum_sq / Float32(H)
    return cute.math.rsqrt(mean_sq + eps, fastmath=True)
