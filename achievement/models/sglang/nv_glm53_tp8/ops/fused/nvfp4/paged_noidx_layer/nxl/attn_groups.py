"""Selection-order sparse MLA using TMA gather4 and overlapping tcgen05 phases."""
from __future__ import annotations

import operator
import os

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Float8E4M3FN, Int32, Int64, Uint8
from cutlass.cute.experimental import iket
from cutlass.cute.nvgpu import tcgen05

from .noidx_attn import FENCE_AFTER, FENCE_BEFORE, LBO_K, idesc_f8, sw128, umma
from .noidx_attn2 import GATHER4, desc_address, gather4_atom

TOKENS = 128
HEADS = 8
QUERY_ROWS = 16
KV_WIDTH = 576
BLOCK_BYTES = TOKENS * 128
KEY_BYTES = 5 * BLOCK_BYTES
QUERY_BLOCK = QUERY_ROWS * 128
NEGATIVE = -3.0e38


class AttnGroupsTmem:
    def __init__(self, heads: int, scale: float, ncta: int, producer_warps: int = 4,
                 fast_exp: bool = False):
        assert heads == HEADS and 2 <= ncta <= 8
        assert 1 <= producer_warps <= 8
        self.scale = float(scale)
        self.groups = int(ncta)
        self.index_count = ((16 + self.groups - 1) // self.groups) * TOKENS
        self.producer_warps = int(producer_warps)
        self.mma_warp = 8 + self.producer_warps
        self.threads = (self.mma_warp + 1) * 32
        self.fast_exp = bool(fast_exp)
        self.instrument = os.environ.get("NXL_IKET", "") == "tmem"
        self.qk_instruction = idesc_f8(QUERY_ROWS, False)
        self.pv_instruction = idesc_f8(QUERY_ROWS, True)
        self.shared_bytes = (2 * KEY_BYTES + 5 * QUERY_BLOCK + QUERY_ROWS * TOKENS
                             + self.index_count * 4 + 8 * 132 * 4 + 4096)
        assert self.shared_bytes < 232448

    @cute.jit
    def __call__(self, query: cute.Tensor, pool: cute.Tensor, selection: cute.Tensor, positions: cute.Tensor,
                 partial: cute.Tensor, stats: cute.Tensor, counters: cute.Tensor, output: cute.Tensor,
                 rows: Int32, stream):
        slots = pool.shape[0] // (KV_WIDTH // 4)
        data = cute.make_tensor(cute.recast_ptr(pool.iterator, dtype=Uint8),
                                cute.make_layout((KV_WIDTH, slots), stride=(1, KV_WIDTH)))
        descriptor = gather4_atom(data)
        self.kernel(descriptor, query, selection, positions, partial, stats, counters, output).launch(
            grid=[rows, self.groups, 1], block=[self.threads, 1, 1], smem=self.shared_bytes,
            stream=stream, use_pdl=True, min_blocks_per_mp=1)

    @cute.jit
    def gather(self, indices, padding, descriptor, destination, barrier, tile, group):
        entry = tile * TOKENS + group * 4
        row_zero = indices[entry]
        row_one = indices[entry + 1]
        row_two = indices[entry + 2]
        row_three = indices[entry + 3]
        row_zero = row_zero if row_zero >= 0 else padding
        row_one = row_one if row_one >= 0 else padding
        row_two = row_two if row_two >= 0 else padding
        row_three = row_three if row_three >= 0 else padding
        for column_block in cutlass.range_constexpr(5):
            cute.arch.inline_ptx(GATHER4, read_only_args=[
                destination + group * 512 + column_block * BLOCK_BYTES,
                descriptor, Int32(column_block * 128), row_zero, row_one, row_two, row_three, barrier.toint()])

    @cute.kernel
    def kernel(self, descriptor: cute.CopyAtom, query: cute.Tensor, selection: cute.Tensor,
               positions: cute.Tensor, partial: cute.Tensor, stats: cute.Tensor,
               counters: cute.Tensor, output: cute.Tensor):
        thread, _, _ = cute.arch.thread_idx()
        row, group, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        if cutlass.const_expr(self.instrument):
            iket.range_push("lifetime")
        allocator = cutlass.utils.SmemAllocator()
        keys = allocator.allocate_tensor(Uint8, cute.make_layout((2 * KEY_BYTES,)), byte_alignment=1024)
        queries = allocator.allocate_tensor(Uint8, cute.make_layout((5 * QUERY_BLOCK,)), byte_alignment=1024)
        probabilities = allocator.allocate_tensor(Uint8, cute.make_layout((QUERY_ROWS * TOKENS,)), byte_alignment=1024)
        indices = allocator.allocate_tensor(Int32, cute.make_layout((self.index_count,)), byte_alignment=16)
        logits = allocator.allocate_tensor(Float32, cute.make_layout((8 * 132,)), byte_alignment=16)
        alpha = allocator.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        denominator = allocator.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        barriers = allocator.allocate_tensor(Int64, cute.make_layout((10,)), byte_alignment=8)
        addresses = allocator.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        last_arrival = allocator.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        full = barriers.iterator
        empty = barriers.iterator + 2
        score_full = barriers.iterator + 4
        score_free = barriers.iterator + 6
        probability_full = barriers.iterator + 8
        output_done = barriers.iterator + 9

        if thread == 0:
            for buffer in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(full + buffer, self.producer_warps)
                cute.arch.mbarrier_init(empty + buffer, 1)
                cute.arch.mbarrier_init(score_full + buffer, 1)
                cute.arch.mbarrier_init(score_free + buffer, 1)
            cute.arch.mbarrier_init(probability_full, 8)
            cute.arch.mbarrier_init(output_done, 1)
            addresses[1] = ((keys.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
            addresses[2] = ((queries.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
            addresses[3] = ((probabilities.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
        cute.arch.mbarrier_init_fence()
        if warp == self.mma_warp:
            cute.arch.alloc_tmem(128, addresses.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
        length = positions[row].to(Int32) + 1
        length = length if length < 2048 else Int32(2048)
        total_tiles = (length + 127) // 128
        if cutlass.const_expr(self.groups == 1):
            first_tile = Int32(0)
            tiles = total_tiles
        else:
            per_group = (total_tiles + self.groups - 1) // self.groups
            first_tile = group * per_group
            first_tile = first_tile if first_tile < total_tiles else total_tiles
            last_tile = first_tile + per_group
            last_tile = last_tile if last_tile < total_tiles else total_tiles
            tiles = last_tile - first_tile
        for batch in cutlass.range_constexpr((self.index_count + self.threads - 1) // self.threads):
            entry = thread + batch * self.threads
            if entry < self.index_count:
                selected = Int32(-1)
                position = first_tile * TOKENS + entry
                if (entry < tiles * TOKENS) & (position < length):
                    selected = selection[row * 2048 + position]
                indices[entry] = selected
        cute.arch.barrier()
        padding = indices[0]
        padding = padding if padding >= 0 else Int32(0)

        if warp >= 8 and warp < self.mma_warp:
            producer = warp - 8
            first_group = (producer * 32) // self.producer_warps
            last_group = ((producer + 1) * 32) // self.producer_warps
            descriptor_address = desc_address(descriptor)
            for tile in cutlass.range(tiles, unroll=1):
                buffer = tile % 2
                if cutlass.const_expr(self.instrument):
                    iket.range_push("producer_wait", tile)
                if tile >= 2:
                    cute.arch.mbarrier_wait(empty + buffer, ((tile - 2) // 2) % 2)
                if cutlass.const_expr(self.instrument):
                    iket.range_pop()
                    iket.range_push("producer_issue", tile)
                if lane == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(full + buffer, (last_group - first_group) * 5 * 512)
                    destination = keys.iterator.toint() + buffer * KEY_BYTES
                    for group in cutlass.range(first_group, last_group, unroll=1):
                        self.gather(indices, padding, descriptor_address, destination, full + buffer, tile, group)
                cute.arch.sync_warp()
                if cutlass.const_expr(self.instrument):
                    iket.range_pop()
        elif warp == self.mma_warp:
            tensor_address = addresses[0]
            cute.arch.barrier(barrier_id=2, number_of_threads=288)
            for tile in cutlass.range(tiles, unroll=1):
                buffer = tile % 2
                if cutlass.const_expr(self.instrument):
                    iket.range_push("mma_wait", tile)
                cute.arch.mbarrier_wait(full + buffer, (tile // 2) % 2)
                if tile >= 2:
                    cute.arch.mbarrier_wait(score_free + buffer, ((tile - 2) // 2) % 2)
                if cutlass.const_expr(self.instrument):
                    iket.range_pop()
                    iket.range_push("mma_qk", tile)
                cute.arch.inline_ptx(FENCE_AFTER)
                key_descriptor = addresses[1] + buffer * (KEY_BYTES // 16)
                query_descriptor = addresses[2]
                with cute.arch.elect_one():
                    for half in cutlass.range_constexpr(2):
                        for chunk in cutlass.range_constexpr(9):
                            contracted = half * 9 + chunk
                            column_block = contracted // 4
                            column_offset = (contracted % 4) * 32
                            umma(tensor_address + buffer * 32 + half * 16,
                                 key_descriptor + (column_block * BLOCK_BYTES + column_offset) // 16,
                                 query_descriptor + (column_block * QUERY_BLOCK + column_offset) // 16,
                                 Int32(0 if chunk == 0 else 1), self.qk_instruction)
                    tcgen05.commit(score_full + buffer)
                if cutlass.const_expr(self.instrument):
                    iket.range_pop()
        else:
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            for batch in cutlass.range_constexpr(3):
                piece = thread + batch * 256
                if piece < QUERY_ROWS * (KV_WIDTH // 16):
                    head = piece // (KV_WIDTH // 16)
                    column = (piece % (KV_WIDTH // 16)) * 16
                    values = cute.make_rmem_tensor((4,), Int32)
                    values.fill(0)
                    if head < HEADS:
                        source = cute.make_tensor(
                            cute.recast_ptr(query.iterator + (row * HEADS + head) * KV_WIDTH + column,
                                            dtype=Int32).align(16), cute.make_layout((4,)))
                        cute.autovec_copy(source, values)
                    offset = sw128((column // 128) * QUERY_BLOCK + head * 128 + column % 128)
                    destination = cute.make_tensor(cute.recast_ptr(queries.iterator + offset, dtype=Int32).align(16),
                                                   cute.make_layout((4,)))
                    cute.autovec_copy(values, destination)
            if thread < 128:
                zeros = cute.make_rmem_tensor((4,), Int32)
                zeros.fill(0)
                cute.autovec_copy(zeros, cute.make_tensor(
                    cute.recast_ptr(probabilities.iterator + thread * 16, dtype=Int32).align(16),
                    cute.make_layout((4,))))
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(barrier_id=2, number_of_threads=288)
            tensor_pointer = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=addresses.iterator)
            tensor_layout = cute.make_layout((128, 8), stride=(65536, 1))
            base_tensor = cute.make_tensor(tensor_pointer, tensor_layout)
            load_atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(8)), Float32)
            store_atom = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(8)), Float32)
            load_copy = tcgen05.make_tmem_copy(load_atom, base_tensor)
            store_copy = tcgen05.make_tmem_copy(store_atom, base_tensor)
            load_thread = load_copy.get_slice(thread % 128)
            store_thread = store_copy.get_slice(thread % 128)
            fragment_layout = load_thread.partition_D(cute.make_identity_tensor((128, 8)))
            score_low = cute.make_fragment_like(fragment_layout, Float32)
            score_high = cute.make_fragment_like(fragment_layout, Float32)
            accumulator = cute.make_fragment_like(fragment_layout, Float32)
            probability_values = cute.make_tensor(cute.recast_ptr(probabilities.iterator, dtype=Float8E4M3FN),
                                                  cute.make_layout((QUERY_ROWS * TOKENS,)))
            running_max = Float32(NEGATIVE)
            running_sum = Float32(0.0)
            for tile in cutlass.range(tiles, unroll=1):
                buffer = tile % 2
                if cutlass.const_expr(self.instrument):
                    iket.range_push("softmax_wait", tile)
                cute.arch.mbarrier_wait(score_full + buffer, (tile // 2) % 2)
                if cutlass.const_expr(self.instrument):
                    iket.range_pop()
                    iket.range_push("softmax", tile)
                if warp < 4:
                    low_tensor = cute.make_tensor(tensor_pointer + buffer * 32, tensor_layout)
                    high_tensor = cute.make_tensor(tensor_pointer + buffer * 32 + 16, tensor_layout)
                    cute.copy(load_copy, load_thread.partition_S(low_tensor), score_low)
                    cute.copy(load_copy, load_thread.partition_S(high_tensor), score_high)
                    cute.arch.fence_view_async_tmem_load()
                    valid = indices[tile * TOKENS + thread] >= 0
                    for head in cutlass.range_constexpr(HEADS):
                        value = (score_low[head] + score_high[head]) * Float32(self.scale)
                        logits[head * 132 + thread] = value if valid else Float32(NEGATIVE)
                cute.arch.inline_ptx(FENCE_BEFORE)
                cute.arch.barrier(barrier_id=1, number_of_threads=256)
                if thread == 0:
                    cute.arch.mbarrier_arrive(score_free + buffer)
                scores = []
                tile_max = Float32(NEGATIVE)
                for chunk in cutlass.range_constexpr(4):
                    score = logits[warp * 132 + lane + chunk * 32]
                    scores.append(score)
                    tile_max = score if score > tile_max else tile_max
                tile_max = cute.arch.warp_redux_sync(tile_max, "fmax")
                new_max = tile_max if tile_max > running_max else running_max
                rescale = cute.math.exp(running_max - new_max, fastmath=self.fast_exp)
                rescale = rescale if running_max > Float32(-1.0e38) else Float32(0.0)
                exponentials = []
                tile_sum = Float32(0.0)
                for chunk in cutlass.range_constexpr(4):
                    probability = cute.math.exp(scores[chunk] - new_max, fastmath=self.fast_exp)
                    probability = probability if scores[chunk] > Float32(-1.0e38) else Float32(0.0)
                    probability = probability * Float32(448.0)
                    exponentials.append(probability)
                    tile_sum = tile_sum + probability
                running_sum = running_sum * rescale + cute.arch.warp_reduction(tile_sum, operator.add)
                running_max = new_max
                if cutlass.const_expr(self.instrument):
                    iket.range_pop()
                    iket.range_push("previous_pv_wait", tile)
                if tile > 0:
                    cute.arch.mbarrier_wait(output_done, (tile - 1) % 2)
                if cutlass.const_expr(self.instrument):
                    iket.range_pop()
                    iket.range_push("rescale_pv", tile)
                for chunk in cutlass.range_constexpr(4):
                    probability_values[sw128(warp * TOKENS + lane + chunk * 32)] = exponentials[chunk].to(Float8E4M3FN)
                if lane == 0:
                    alpha[warp] = rescale
                cute.arch.barrier(barrier_id=1, number_of_threads=256)
                if tile > 0:
                    for half in cutlass.range_constexpr(2):
                        latent_tile = warp // 4 + half * 2
                        output_tensor = cute.make_tensor(tensor_pointer + 64 + latent_tile * 16, tensor_layout)
                        cute.copy(load_copy, load_thread.partition_S(output_tensor), accumulator)
                        cute.arch.fence_view_async_tmem_load()
                        for head in cutlass.range_constexpr(HEADS):
                            accumulator[head] = accumulator[head] * alpha[head]
                        cute.copy(store_copy, accumulator, store_thread.partition_D(output_tensor))
                    cute.arch.fence_view_async_tmem_store()
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.inline_ptx(FENCE_BEFORE)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(probability_full)
                if warp == 0:
                    cute.arch.mbarrier_wait(probability_full, tile % 2)
                    cute.arch.inline_ptx(FENCE_AFTER)
                    value_descriptor = addresses[1] - Int32(LBO_K) + buffer * (KEY_BYTES // 16)
                    probability_descriptor = addresses[3]
                    tensor_address = addresses[0]
                    with cute.arch.elect_one():
                        for latent_tile in cutlass.range_constexpr(4):
                            for contracted in cutlass.range_constexpr(4):
                                umma(tensor_address + 64 + latent_tile * 16,
                                     value_descriptor + (latent_tile * BLOCK_BYTES + contracted * 4096) // 16,
                                     probability_descriptor + contracted * 2,
                                     Int32(0) if (tile == 0 and contracted == 0) else Int32(1), self.pv_instruction)
                        tcgen05.commit(empty + buffer)
                        tcgen05.commit(output_done)
                if cutlass.const_expr(self.instrument):
                    iket.range_pop()
            if cutlass.const_expr(self.instrument):
                iket.range_push("epilogue")
            if tiles > 0:
                cute.arch.mbarrier_wait(output_done, (tiles - 1) % 2)
            if lane == 0:
                denominator[warp] = running_sum
                if cutlass.const_expr(self.groups > 1):
                    statistic = ((row * self.groups + group) * HEADS + warp) * 2
                    stats[statistic] = running_max
                    stats[statistic + 1] = running_sum
            cute.arch.barrier(barrier_id=1, number_of_threads=256)
            for half in cutlass.range_constexpr(2):
                latent_tile = warp // 4 + half * 2
                output_tensor = cute.make_tensor(tensor_pointer + 64 + latent_tile * 16, tensor_layout)
                if tiles > 0:
                    cute.copy(load_copy, load_thread.partition_S(output_tensor), accumulator)
                    cute.arch.fence_view_async_tmem_load()
                else:
                    accumulator.fill(0.0)
                latent_column = latent_tile * 128 + thread % 128
                for head in cutlass.range_constexpr(HEADS):
                    if cutlass.const_expr(self.groups == 1):
                        value = accumulator[head] / denominator[head]
                        output[(row * HEADS + head) * 512 + latent_column] = value.to(BFloat16)
                    else:
                        value = accumulator[head] / Float32(448.0)
                        offset = ((row * self.groups + group) * HEADS + head) * 512 + latent_column
                        partial[offset] = value.to(BFloat16)
            if cutlass.const_expr(self.instrument):
                iket.range_pop()
        cute.arch.barrier()
        if warp == self.mma_warp:
            tensor_pointer = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=addresses.iterator)
            cute.arch.dealloc_tmem(tensor_pointer, 128)
        if cutlass.const_expr(self.groups > 1):
            if cutlass.const_expr(self.instrument):
                iket.range_push("merge")
            self.merge(thread, row, partial, stats, counters, output, last_arrival)
            if cutlass.const_expr(self.instrument):
                iket.range_pop()
        if cutlass.const_expr(self.instrument):
            iket.range_pop()

    @cute.jit
    def merge(self, thread, row, partial, stats, counters, output, last_arrival):
        if thread == 0:
            cute.arch.fence_acq_rel_gpu()
            arrival = cute.arch.atomic_add(counters.iterator + row, Int32(1), sem="acq_rel", scope="gpu")
            last_arrival[0] = arrival
        cute.arch.barrier()
        if last_arrival[0] == self.groups - 1:
            cute.arch.fence_acq_rel_gpu()
            if thread < 256:
                head = thread // 32
                column = (thread % 32) * 16
                maximum = Float32(NEGATIVE)
                previous_maximum = Float32(NEGATIVE)
                denominator = Float32(0.0)
                accumulator = cute.make_rmem_tensor((16,), Float32)
                accumulator.fill(0.0)
                for group in cutlass.range_constexpr(self.groups):
                    offset = (row * self.groups + group) * HEADS + head
                    local_maximum = stats[offset * 2]
                    local_denominator = stats[offset * 2 + 1]
                    values = cute.make_rmem_tensor((16,), BFloat16)
                    cute.autovec_copy(cute.make_tensor((partial.iterator + offset * 512 + column).align(16),
                                                       cute.make_layout((16,))), values)
                    maximum = local_maximum if local_maximum > maximum else maximum
                    old_scale = cute.math.exp(previous_maximum - maximum)
                    old_scale = old_scale if previous_maximum > Float32(-1.0e38) else Float32(0.0)
                    local_scale = cute.math.exp(local_maximum - maximum)
                    local_scale = local_scale if local_maximum > Float32(-1.0e38) else Float32(0.0)
                    previous_maximum = maximum
                    denominator = denominator * old_scale + local_denominator * local_scale
                    for element in cutlass.range_constexpr(16):
                        accumulator[element] = accumulator[element] * old_scale + values[element].to(Float32) * local_scale
                scale = Float32(448.0) / denominator
                result = cute.make_rmem_tensor((16,), BFloat16)
                for element in cutlass.range_constexpr(16):
                    result[element] = (accumulator[element] * scale).to(BFloat16)
                cute.autovec_copy(result, cute.make_tensor((output.iterator + (row * HEADS + head) * 512 + column).align(16),
                                                           cute.make_layout((16,))))
                if thread == 0:
                    counters[row] = Int32(0)


