"""Attention-residual aggregation preserving the reference's FP32 operation order.

The seam specialization owns a contiguous rank slice, reduces attention partials
over NVLS, adds the prefix, aggregates its rows, and multicasts the result. The
entry waits for every producer; the two-level exit releases all multicast stores.
"""

import cuda.bindings.driver as cuda
import os
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import make_ptr

from . import k3_agg as primitives
from . import k3_seam as communication

HIDDEN = 7168
ROW_BYTES = HIDDEN * 2
THREADS = 256
WARPS = 8
CHUNKS = (0, 2, 4, 4, 5, 3, 4, 4, 5)
COMPILED = {}
BATCH_LOADS = os.environ.get("K3_EXACT_BATCH_LOADS", "1") == "1"


class ExactAggregate:
    def __init__(self, bank_rows, rank=-1, local_prefix=True, batch_loads=False):
        self.bank_rows = bank_rows
        self.rows = bank_rows + 1
        self.chunk_rows = CHUNKS[bank_rows]
        self.rank = rank
        self.local_prefix = local_prefix
        self.batch_loads = batch_loads

    @cute.jit
    def __call__(self, prefix: cute.Pointer, bank: cute.Pointer, score_weight: cute.Pointer,
                 output_weight: cute.Pointer, output: cute.Pointer, tokens: Int32,
                 partial_mc: cute.Pointer, partial_local: cute.Pointer, flags: cute.Pointer,
                 flags_mc: cute.Pointer, stream: cuda.CUstream):
        @cute.struct
        class Storage:
            ready: cutlass.Int64
            reduction: cute.struct.MemRange[cutlass.Float32, WARPS * self.chunk_rows * 2]
            square: cute.struct.MemRange[cutlass.Float32, WARPS]
            values: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.rows * ROW_BYTES], 128]

        self.storage = Storage
        self.kernel(prefix, bank, score_weight, output_weight, output, tokens,
                    partial_mc, partial_local, flags, flags_mc).launch(
            grid=(tokens, 1, 1), block=(THREADS, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, prefix: cute.Pointer, bank: cute.Pointer, score_weight: cute.Pointer,
               output_weight: cute.Pointer, output: cute.Pointer, tokens: Int32,
               partial_mc: cute.Pointer, partial_local: cute.Pointer, flags: cute.Pointer,
               flags_mc: cute.Pointer):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        token = block
        if cutlass.const_expr(self.rank >= 0):
            token = self.rank * tokens + block
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        allocator = utils.SmemAllocator()
        storage = allocator.allocate(self.storage)
        ready = Int32(storage.ready.ptr.toint())
        values = Int32(storage.values.data_ptr().toint())
        reduction = Int32(storage.reduction.data_ptr().toint())
        square = Int32(storage.square.data_ptr().toint())
        if thread == 0:
            primitives.mbar_init(ready, 1)
            primitives.mbar_init_fence()
        cute.arch.sync_threads()
        primitives.griddep_launch()
        if thread == 0:
            copy_rows = self.rows if self.rank < 0 else self.bank_rows
            primitives.mbar_expect_tx(ready, copy_rows * ROW_BYTES)
            for bank_row in cutlass.range_constexpr(self.bank_rows):
                primitives.bulk_g2s(values + bank_row * ROW_BYTES,
                    Int64(bank.toint()) + (Int64(token) * 8 + bank_row) * ROW_BYTES,
                    Int32(ROW_BYTES), ready)
            if cutlass.const_expr(self.rank < 0):
                primitives.griddep_wait()
                primitives.bulk_g2s(values + self.bank_rows * ROW_BYTES,
                    Int64(prefix.toint()) + Int64(token) * ROW_BYTES, Int32(ROW_BYTES), ready)
        if cutlass.const_expr(self.rank >= 0):
            primitives.griddep_wait()
            flag_address = Int64(flags.toint())
            multicast_flags = Int64(flags_mc.toint())
            if thread == 0:
                generation_address = flag_address + Int64(2 * communication.MAX_GRID + block) * 4
                generation = communication.ld_u32(generation_address) + 1
                communication.st_u32(generation_address, generation)
                communication.mc_arrive(multicast_flags + Int64(block) * 4, False)
                communication.spin_until(flag_address + Int64(block) * 4, generation * 8)
            cute.arch.sync_threads()
            reduced_words = [Int32(0)] * 16
            residual_words = [Int32(0)] * 16
            if cutlass.const_expr(self.batch_loads):
                for vector in cutlass.range_constexpr(4):
                    chunk = vector * THREADS + thread
                    if chunk < HIDDEN // 8:
                        offset = Int64(token) * ROW_BYTES + chunk * 16
                        reduced = communication.mc_ld_reduce(Int64(partial_mc.toint()) + offset)
                        residual = communication.ld_v4(Int64(prefix.toint()) + offset)
                        for pair in cutlass.range_constexpr(4):
                            reduced_words[vector * 4 + pair] = reduced[pair]
                            residual_words[vector * 4 + pair] = residual[pair]
            for vector in cutlass.range_constexpr(4):
                chunk = vector * THREADS + thread
                if chunk < HIDDEN // 8:
                    offset = Int64(token) * ROW_BYTES + chunk * 16
                    if cutlass.const_expr(self.batch_loads):
                        reduced = tuple(reduced_words[vector * 4 + pair] for pair in range(4))
                        residual = tuple(residual_words[vector * 4 + pair] for pair in range(4))
                    else:
                        reduced = communication.mc_ld_reduce(Int64(partial_mc.toint()) + offset)
                        residual = communication.ld_v4(Int64(prefix.toint()) + offset)
                    combined = []
                    for pair in cutlass.range_constexpr(4):
                        combined.append(primitives.pack(
                            primitives.lo(reduced[pair]) + primitives.lo(residual[pair]),
                            primitives.hi(reduced[pair]) + primitives.hi(residual[pair])))
                    for pair in cutlass.range_constexpr(4):
                        communication.st_shared_u32(
                            values + self.bank_rows * ROW_BYTES + chunk * 16 + pair * 4, combined[pair])
                    if cutlass.const_expr(self.local_prefix):
                        communication.st_v4(Int64(partial_local.toint()) + offset, *combined)
                    else:
                        communication.mc_st(Int64(partial_mc.toint()) + offset, *combined)
            cute.arch.sync_threads()
        primitives.mbar_wait(ready, 0)
        score_pairs = [(Float32(0.0), Float32(0.0))] * 16
        output_pairs = [(Float32(0.0), Float32(0.0))] * 16
        accumulator = [(Float32(0.0), Float32(0.0))] * 16
        for vector in cutlass.range_constexpr(4):
            chunk = vector * THREADS + thread
            if chunk < HIDDEN // 8:
                score_words = primitives.ld_global_nc_v4(Int64(score_weight.toint()) + chunk * 16)
                output_words = primitives.ld_global_nc_v4(Int64(output_weight.toint()) + chunk * 16)
                for pair in cutlass.range_constexpr(4):
                    score_pairs[vector * 4 + pair] = (primitives.lo(score_words[pair]),
                                                     primitives.hi(score_words[pair]))
                    output_pairs[vector * 4 + pair] = (primitives.lo(output_words[pair]),
                                                      primitives.hi(output_words[pair]))
        running_max = Float32(-3.402823466e38)
        running_sum = Float32(0.0)
        for chunk_index in cutlass.range_constexpr((self.rows + self.chunk_rows - 1) // self.chunk_rows):
            active_rows = min(self.chunk_rows, self.rows - chunk_index * self.chunk_rows)
            for chunk_row in cutlass.range_constexpr(active_rows):
                row = chunk_index * self.chunk_rows + chunk_row
                square_pair = (Float32(0.0), Float32(0.0))
                dot_pair = (Float32(0.0), Float32(0.0))
                for vector in cutlass.range_constexpr(4):
                    chunk = vector * THREADS + thread
                    if chunk < HIDDEN // 8:
                        words = primitives.ld_shared_v4(values + row * ROW_BYTES + chunk * 16)
                        for pair in cutlass.range_constexpr(4):
                            value_pair = (primitives.lo(words[pair]), primitives.hi(words[pair]))
                            square_pair = cute.arch.fma_packed_f32x2(value_pair, value_pair, square_pair)
                            dot_pair = cute.arch.fma_packed_f32x2(
                                value_pair, score_pairs[vector * 4 + pair], dot_pair)
                square_sum = cute.arch.warp_reduction_sum(square_pair[0] + square_pair[1])
                dot_sum = cute.arch.warp_reduction_sum(dot_pair[0] + dot_pair[1])
                if lane == 0:
                    primitives.st_shared_f32(reduction + (warp * self.chunk_rows * 2 + chunk_row) * 4,
                                             square_sum)
                    primitives.st_shared_f32(reduction + (warp * self.chunk_rows * 2 + self.chunk_rows + chunk_row) * 4,
                                             dot_sum)
            cute.arch.sync_threads()
            logit = Float32(0.0)
            if lane < active_rows:
                total_square = Float32(0.0)
                total_dot = Float32(0.0)
                for warp_index in cutlass.range_constexpr(WARPS):
                    total_square = total_square + primitives.ld_shared_f32(
                        reduction + (warp_index * self.chunk_rows * 2 + lane) * 4)
                    total_dot = total_dot + primitives.ld_shared_f32(
                        reduction + (warp_index * self.chunk_rows * 2 + self.chunk_rows + lane) * 4)
                logit = total_dot * primitives.rsqrt(total_square * Float32(1.0 / HIDDEN) + Float32(1e-5))
            logits = []
            maximum = Float32(-3.402823466e38)
            for chunk_row in cutlass.range_constexpr(active_rows):
                row_logit = cute.arch.shuffle_sync(logit, chunk_row)
                logits.append(row_logit)
                maximum = cute.arch.fmax(maximum, row_logit)
            maximum = cute.arch.fmax(running_max, maximum)
            correction = primitives.ex2((running_max - maximum) * Float32(primitives.LOG2E))
            weights = []
            weight_sum = Float32(0.0)
            for chunk_row in cutlass.range_constexpr(active_rows):
                weight = primitives.ex2((logits[chunk_row] - maximum) * Float32(primitives.LOG2E))
                weights.append(weight)
                weight_sum = weight_sum + weight
            running_sum = running_sum * correction + weight_sum
            running_max = maximum
            for vector in cutlass.range_constexpr(4):
                chunk = vector * THREADS + thread
                if chunk < HIDDEN // 8:
                    for pair in cutlass.range_constexpr(4):
                        accumulator[vector * 4 + pair] = cute.arch.mul_packed_f32x2(
                            accumulator[vector * 4 + pair], (correction, correction))
                    for chunk_row in cutlass.range_constexpr(active_rows):
                        row = chunk_index * self.chunk_rows + chunk_row
                        words = primitives.ld_shared_v4(values + row * ROW_BYTES + chunk * 16)
                        for pair in cutlass.range_constexpr(4):
                            accumulator[vector * 4 + pair] = cute.arch.fma_packed_f32x2(
                                (weights[chunk_row], weights[chunk_row]),
                                (primitives.lo(words[pair]), primitives.hi(words[pair])),
                                accumulator[vector * 4 + pair])
            cute.arch.sync_threads()
        squared_pair = (Float32(0.0), Float32(0.0))
        for pair_index in cutlass.range_constexpr(16):
            squared_pair = cute.arch.fma_packed_f32x2(accumulator[pair_index], accumulator[pair_index], squared_pair)
        sum_squared = cute.arch.warp_reduction_sum(squared_pair[0] + squared_pair[1])
        if lane == 0:
            primitives.st_shared_f32(square + warp * 4, sum_squared)
        cute.arch.sync_threads()
        total = Float32(0.0)
        for warp_index in cutlass.range_constexpr(WARPS):
            total = total + primitives.ld_shared_f32(square + warp_index * 4)
        inverse = primitives.rcp(running_sum)
        scale = inverse * primitives.rsqrt(total * inverse * inverse * Float32(1.0 / HIDDEN) + Float32(1e-5))
        for vector in cutlass.range_constexpr(4):
            chunk = vector * THREADS + thread
            if chunk < HIDDEN // 8:
                packed = []
                for pair in cutlass.range_constexpr(4):
                    scaled = cute.arch.mul_packed_f32x2(accumulator[vector * 4 + pair], (scale, scale))
                    weighted = cute.arch.mul_packed_f32x2(scaled, output_pairs[vector * 4 + pair])
                    packed.append(primitives.pack(weighted[0], weighted[1]))
                destination = Int64(output.toint()) + Int64(token) * ROW_BYTES + chunk * 16
                if cutlass.const_expr(self.rank >= 0):
                    communication.mc_st(destination, *packed)
                else:
                    primitives.st_global_v4(destination, *packed)
        if cutlass.const_expr(self.rank >= 0):
            cute.arch.sync_threads()
            if thread == 0:
                communication.gpu_exit_barrier(
                    flag_address, multicast_flags, block, tokens,
                    communication.F_DONE, communication.F_XGEN, communication.F_XFLAG)
            cute.arch.sync_threads()


def aggregate(prefix, bank, bank_rows, score_weight, output_weight, output):
    pointers = [make_ptr(cutlass.BFloat16, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
                for tensor in (prefix, bank, score_weight, output_weight, output)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    arguments = (*pointers, Int32(prefix.shape[0]), *[communication._ptr(0)] * 4, stream)
    key = (bank_rows, -1, True)
    if key not in COMPILED:
        COMPILED[key] = cute.compile(ExactAggregate(bank_rows), *arguments)
    COMPILED[key](*arguments)
    return output


def seam1(rank, nvb, p_mc, p_loc, y_mc, hidden, bank, score_weight, output_weight,
          flags, flags_mc, batch_size, x_local=False, exit_mode="gpu", y_loc=0, hn_loc=0):
    assert exit_mode == "gpu" and not communication.LAMPORT
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    pointers = [communication._ptr(value) for value in
                (hidden, bank, score_weight, output_weight, y_mc)]
    arguments = (*pointers, Int32(batch_size), communication._ptr(p_mc), communication._ptr(p_loc),
                 communication._ptr(flags, cutlass.Int32), communication._ptr(flags_mc, cutlass.Int32), stream)
    batch_loads = BATCH_LOADS and batch_size <= 32
    key = (nvb, rank, x_local, batch_loads)
    if key not in COMPILED:
        COMPILED[key] = cute.compile(ExactAggregate(nvb, rank, x_local, batch_loads), *arguments)
    COMPILED[key](*arguments)
