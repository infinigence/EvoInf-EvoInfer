"""Selection-order sparse MLA for ncta == 1 with a three-stage KV pipeline (TMA gather4, tcgen05 QK / PV in TMEM).

The single-group kernel of nxl.attn_tmem with the same arithmetic (two 288-element QK accumulators, 128-key online
softmax, E4M3 probabilities scaled by 448, sequential FP32 output rescaling, bf16(O / l)) and a deeper gather ring:
  * the 512 latent bytes of a key row stream into a 3-stage ring (4 SW128 column blocks, 64 KB per stage), its 64
    RoPE bytes into a separate 2-stage ring of 64-byte rows (SW64, 8 KB per stage) -- the rope is read by QK only,
    so its stage is free one QK after it was filled;
  * the query (N = 16 MMA rows, 8 heads) and the probability tile keep only their 8 real rows: rows 8 .. 15 of each
    operand block alias the next block's bytes (garbage that only reaches TMEM columns 8 .. 15, never read).
This fits 3 latent stages + the full index list + the logit staging in the 227 KB of shared memory.
"""
from __future__ import annotations

import operator
import os

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Float8E4M3FN, Int32, Int64, Uint8
from cutlass._mlir.dialects import cute_nvgpu as _ir
from cutlass.base_dsl import dsl_user_op
from cutlass.cute.experimental import iket
from cutlass.cute.nvgpu import cpasync as _cp
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.nvgpu.cpasync.copy import CopyBulkTensorTileG2SNonExecTrait

from .noidx_attn import DESC_HI, FENCE_AFTER, FENCE_BEFORE, LBO_K, idesc_f8, sw128
from .noidx_attn2 import GATHER4, desc_address, gather4_atom

TOKENS = 128
HEADS = 8
KV_WIDTH = 576
BLOCK_BYTES = TOKENS * 128               # one SW128 latent column block of a 128-key tile
LATENT_STAGE = 4 * BLOCK_BYTES           # 64 KB
ROPE_STAGE = TOKENS * 64                 # 8 KB: 128 rows x 64 bytes, SW64
LATENT_STAGES = 3
ROPE_STAGES = 2
NEGATIVE = -3.0e38
# smem descriptor bits 32..63 of a SW64 K-major operand: SBO 512 B (8 rows x 64 B), version 1, SWIZZLE_64B
DESC_HI_SW64 = 0x80004020
UMMA2 = ("{\n.reg .pred p;\n.reg .b64 da, db;\n"
         "mov.b64 da, {{$r1}, %s};\nmov.b64 db, {{$r2}, %s};\n"
         "setp.ne.b32 p, {$r3}, 0;\n"
         "tcgen05.mma.cta_group::1.kind::f8f6f4 [{$r0}], da, db, %s, p;\n}")

# shared memory map (bytes from the 1 KB-aligned base); every operand block keeps its 8 real rows, rows 8 .. 15 (SBO
# further) alias the next region's bytes
OFF_LATENT = 0
OFF_ROPE = LATENT_STAGES * LATENT_STAGE                       # 196608
OFF_QUERY = OFF_ROPE + ROPE_STAGES * ROPE_STAGE               # 212992: 4 latent blocks of 1 KB (SW128); block 3's
#                                                               rows 8 .. 15 alias P
OFF_PROB = OFF_QUERY + 4 * 1024                               # 217088: P rows 0..7 (SW128); rows 8 .. 15 alias the
#                                                               query rope block and the first index entries
OFF_QROPE = OFF_PROB + 1024                                   # 218112: the query rope, 8 rows x 64 B (SW64); rows
#                                                               8 .. 15 alias the index list
OFF_INDEX = OFF_QROPE + 512                                   # 218624
N_BARRIERS = 2 * LATENT_STAGES + 2 * ROPE_STAGES + 6


def layout(index_count: int) -> dict:
    """The offsets past the index list (index_count entries) and the launch's dynamic shared bytes."""
    off = {}
    off['logits'] = OFF_INDEX + index_count * 4
    off['alpha'] = off['logits'] + 8 * 132 * 4
    off['denom'] = off['alpha'] + 32
    off['barrier'] = off['denom'] + 32
    off['address'] = off['barrier'] + N_BARRIERS * 8
    off['arrival'] = off['address'] + 16
    off['bytes'] = off['arrival'] + 16 + 1024                  # + the 1 KB base alignment slack
    return off


@cute.jit
def sw64(lin: Int32) -> Int32:
    """Swizzle<2,4,3> (64-byte swizzle) of a byte offset from a 512-byte-aligned base: the 16-byte chunk index (bits
    4..5) XOR bits 7..8."""
    return lin ^ ((lin & Int32(0x180)) >> 3)


@cute.jit
def umma2(tmem: Int32, a_lo: Int32, b_lo: Int32, acc: Int32, idesc: cutlass.Constexpr[int],
          a_hi: cutlass.Constexpr[int], b_hi: cutlass.Constexpr[int]):
    cute.arch.inline_ptx(UMMA2 % (hex(a_hi), hex(b_hi), hex(idesc)), read_only_args=[tmem, a_lo, b_lo, acc])


@dsl_user_op
def gather4_rope_atom(data, *, loc=None, ip=None):
    """A 2D gather4 TMA descriptor over the pool viewed (576 bytes, slots): 4 rows x 64 bytes (a row's RoPE bytes at
    column 512) into a 64-byte-swizzled destination (4 consecutive rows of the SW64 rope stage)."""
    sw = cute.make_swizzle(2, 4, 3)
    shared = cute.make_composed_layout(sw, 0, cute.make_layout((64, 4), stride=(1, 64)))
    indices = cute.make_layout(data.shape, stride=(0, 1), loc=loc, ip=ip)
    vmap = cute.composition(cute.make_identity_layout(data.shape, loc=loc, ip=ip), (64, 4), loc=loc, ip=ip)
    atom, _ = _ir.atom_make_non_exec_2d_gather4_tma_load(
        data.value, indices, shared.value, vmap, _ir.GatherScatterTmaLoadEnum.sm_100, num_multicast=1, loc=loc, ip=ip)
    return cute.CopyAtom(_cp.CopyBulkTensorTileG2SOp(), CopyBulkTensorTileG2SNonExecTrait(atom))


class AttnTmem3:
    def __init__(self, heads: int, scale: float, ncta: int, producer_warps: int = 8, rope_tma: bool = True,
                 l2pf: int = 0):
        assert heads == HEADS and 1 <= ncta <= 8
        assert 1 <= producer_warps <= 8
        self.groups = int(ncta)
        # a group's contiguous ceil(tiles / ncta) 128-key tiles (the reference's KV split)
        self.index_count = ((16 + self.groups - 1) // self.groups) * TOKENS
        self.off = layout(self.index_count)
        self.scale = float(scale)
        self.producer_warps = int(producer_warps)
        self.mma_warp = 8 + self.producer_warps
        self.threads = (self.mma_warp + 1) * 32
        # rope_tma: the rope ring is filled by 64-byte gather4 boxes (else by cp.async from every producer thread)
        self.rope_tma = bool(rope_tma)
        self.l2pf = int(l2pf)
        self.instrument = os.environ.get("NXL_IKET", "") == "tmem3"
        self.qk_instruction = idesc_f8(16, False)
        self.pv_instruction = idesc_f8(16, True)
        self.shared_bytes = self.off['bytes']
        assert self.shared_bytes <= 232448

    @cute.jit
    def __call__(self, query: cute.Tensor, pool: cute.Tensor, selection: cute.Tensor, positions: cute.Tensor,
                 partial: cute.Tensor, stats: cute.Tensor, counters: cute.Tensor, output: cute.Tensor,
                 pft: cute.Tensor, rows: Int32, stream):
        slots = pool.shape[0] // (KV_WIDTH // 4)
        data = cute.make_tensor(cute.recast_ptr(pool.iterator, dtype=Uint8),
                                cute.make_layout((KV_WIDTH, slots), stride=(1, KV_WIDTH)))
        descriptor = gather4_atom(data)
        rope_descriptor = gather4_rope_atom(data)
        self.kernel(descriptor, rope_descriptor, query, selection, positions, partial, stats, counters, output,
                    pool, pft, rows).launch(
            grid=[rows, self.groups, 1], block=[self.threads, 1, 1], smem=self.shared_bytes,
            stream=stream, use_pdl=True, min_blocks_per_mp=1)

    @cute.kernel
    def kernel(self, descriptor: cute.CopyAtom, rope_descriptor: cute.CopyAtom, query: cute.Tensor,
               selection: cute.Tensor, positions: cute.Tensor, partial: cute.Tensor, stats: cute.Tensor,
               counters: cute.Tensor, output: cute.Tensor, pool: cute.Tensor, pft: cute.Tensor, rows: Int32):
        thread, _, _ = cute.arch.thread_idx()
        row, group, _ = cute.arch.block_idx()
        off = self.off
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        if cutlass.const_expr(self.instrument):
            iket.range_push("lifetime")
        allocator = cutlass.utils.SmemAllocator()
        raw = allocator.allocate_tensor(Uint8, cute.make_layout((off['bytes'] - 1024,)), byte_alignment=1024)
        base = raw.iterator
        indices = cute.make_tensor(cute.recast_ptr(base + OFF_INDEX, dtype=Int32).align(16),
                                   cute.make_layout((self.index_count,)))
        logits = cute.make_tensor(cute.recast_ptr(base + off['logits'], dtype=Float32).align(16),
                                  cute.make_layout((8 * 132,)))
        alpha = cute.make_tensor(cute.recast_ptr(base + off['alpha'], dtype=Float32).align(16), cute.make_layout((8,)))
        denominator = cute.make_tensor(cute.recast_ptr(base + off['denom'], dtype=Float32).align(16),
                                       cute.make_layout((8,)))
        barriers = cute.make_tensor(cute.recast_ptr(base + off['barrier'], dtype=Int64).align(8),
                                    cute.make_layout((N_BARRIERS,)))
        addresses = cute.make_tensor(cute.recast_ptr(base + off['address'], dtype=Int32).align(16),
                                     cute.make_layout((4,)))
        last_arrival = cute.make_tensor(cute.recast_ptr(base + off['arrival'], dtype=Int32).align(16),
                                        cute.make_layout((4,)))
        LS = cutlass.const_expr(LATENT_STAGES)
        RS = cutlass.const_expr(ROPE_STAGES)
        full = barriers.iterator                       # latent stage s landed (gather4 bytes)
        empty = barriers.iterator + LS                 # latent stage s free (the PV MMA's commit)
        rope_full = barriers.iterator + 2 * LS
        rope_free = barriers.iterator + 2 * LS + RS    # rope stage s free (the QK MMA's commit)
        score_full = barriers.iterator + 2 * LS + 2 * RS
        score_free = barriers.iterator + 2 * LS + 2 * RS + 2
        probability_full = barriers.iterator + 2 * LS + 2 * RS + 4
        output_done = barriers.iterator + 2 * LS + 2 * RS + 5
        base_int = base.toint()

        if thread == 0:
            for buffer in cutlass.range_constexpr(LS):
                cute.arch.mbarrier_init(full + buffer, self.producer_warps)
                cute.arch.mbarrier_init(empty + buffer, 1)
            for buffer in cutlass.range_constexpr(RS):
                cute.arch.mbarrier_init(rope_full + buffer,
                                        self.producer_warps if self.rope_tma else self.producer_warps * 32)
                cute.arch.mbarrier_init(rope_free + buffer, 1)
            for buffer in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(score_full + buffer, 1)
                cute.arch.mbarrier_init(score_free + buffer, 1)
            cute.arch.mbarrier_init(probability_full, 8)
            cute.arch.mbarrier_init(output_done, 1)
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
        # descriptor low words: start address >> 4 (| LBO 16 B for K-major SW128 operands)
        latent_lo = ((base_int + OFF_LATENT) & Int32(0x3FFFF)) >> 4
        rope_lo = ((base_int + OFF_ROPE) & Int32(0x3FFFF)) >> 4
        query_lo = ((base_int + OFF_QUERY) & Int32(0x3FFFF)) >> 4
        qrope_lo = ((base_int + OFF_QROPE) & Int32(0x3FFFF)) >> 4
        prob_lo = ((base_int + OFF_PROB) & Int32(0x3FFFF)) >> 4

        if warp >= 8 and warp < self.mma_warp:
            producer = warp - 8
            first_group = (producer * 32) // self.producer_warps
            last_group = ((producer + 1) * 32) // self.producer_warps
            descriptor_address = desc_address(descriptor)
            rope_descriptor_address = desc_address(rope_descriptor)
            pool_base = pool.iterator.toint()
            for tile in cutlass.range(tiles, unroll=1):
                stage = tile % LS
                rope_stage = tile % RS
                if cutlass.const_expr(self.instrument):
                    iket.range_push("producer_wait", tile)
                if tile >= RS:
                    cute.arch.mbarrier_wait(rope_free + rope_stage, ((tile - RS) // RS) % 2)
                if tile >= LS:
                    cute.arch.mbarrier_wait(empty + stage, ((tile - LS) // LS) % 2)
                if cutlass.const_expr(self.instrument):
                    iket.range_pop()
                    iket.range_push("producer_issue", tile)
                if cutlass.const_expr(not self.rope_tma):
                    # 64 rope bytes of each of the tile's 128 rows: 512 16-byte pieces over the producer threads
                    PT = cutlass.const_expr(self.producer_warps * 32)
                    pthread = producer * 32 + lane
                    rope_base = base_int + OFF_ROPE + rope_stage * ROPE_STAGE
                    for j in cutlass.range_constexpr((TOKENS * 4 + PT - 1) // PT):
                        c = pthread + j * PT
                        if c < TOKENS * 4:
                            r = c // 4
                            piece = c - r * 4
                            slot = indices[tile * TOKENS + r]
                            slot = slot if slot >= 0 else padding
                            cute.arch.inline_ptx("cp.async.cg.shared.global [{$r0}], [{$r1}], 16;", read_only_args=[
                                rope_base + sw64(r * 64 + piece * 16),
                                pool_base + slot.to(Int64) * Int64(KV_WIDTH) + Int64(512) + (piece * 16).to(Int64)])
                    cute.arch.inline_ptx("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [{$r0}];",
                                         read_only_args=[(rope_full + rope_stage).toint()])
                if lane == 0:
                    groups = last_group - first_group
                    cute.arch.mbarrier_arrive_and_expect_tx(full + stage, groups * 4 * 512)
                    if cutlass.const_expr(self.rope_tma):
                        cute.arch.mbarrier_arrive_and_expect_tx(rope_full + rope_stage, groups * 256)
                    destination = base_int + OFF_LATENT + stage * LATENT_STAGE
                    rope_destination = base_int + OFF_ROPE + rope_stage * ROPE_STAGE
                    for group in cutlass.range(first_group, last_group, unroll=1):
                        entry = tile * TOKENS + group * 4
                        row_zero = indices[entry]
                        row_one = indices[entry + 1]
                        row_two = indices[entry + 2]
                        row_three = indices[entry + 3]
                        row_zero = row_zero if row_zero >= 0 else padding
                        row_one = row_one if row_one >= 0 else padding
                        row_two = row_two if row_two >= 0 else padding
                        row_three = row_three if row_three >= 0 else padding
                        for column_block in cutlass.range_constexpr(4):
                            cute.arch.inline_ptx(GATHER4, read_only_args=[
                                destination + group * 512 + column_block * BLOCK_BYTES, descriptor_address,
                                Int32(column_block * 128), row_zero, row_one, row_two, row_three,
                                (full + stage).toint()])
                        if cutlass.const_expr(self.rope_tma):
                            cute.arch.inline_ptx(GATHER4, read_only_args=[
                                rope_destination + group * 256, rope_descriptor_address, Int32(512),
                                row_zero, row_one, row_two, row_three, (rope_full + rope_stage).toint()])
                cute.arch.sync_warp()
                if cutlass.const_expr(self.instrument):
                    iket.range_pop()
        elif warp == self.mma_warp:
            if cutlass.const_expr(self.l2pf > 0):
                if lane == 0:
                    pieces = pft.shape[0] // 2
                    blocks = rows * Int32(self.groups)
                    if cutlass.const_expr(self.l2pf == 2):
                        policy = cute.arch.inline_ptx("createpolicy.fractional.L2::evict_last.b64 {$w0}, 1.0;",
                                                      write_only_types=[Int64])
                    for piece in cutlass.range(row * Int32(self.groups) + group, pieces, blocks, unroll=1):
                        if cutlass.const_expr(self.l2pf == 2):
                            cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global.L2::cache_hint [{$r0}], {$r1}, {$r2};",
                                                 read_only_args=[pft[2 * piece], pft[2 * piece + 1].to(Int32), policy])
                        else:
                            cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], {$r1};",
                                                 read_only_args=[pft[2 * piece], pft[2 * piece + 1].to(Int32)])
            tensor_address = addresses[0]
            cute.arch.barrier(barrier_id=2, number_of_threads=288)
            for tile in cutlass.range(tiles, unroll=1):
                stage = tile % LS
                rope_stage = tile % RS
                buffer = tile % 2
                if cutlass.const_expr(self.instrument):
                    iket.range_push("mma_wait", tile)
                cute.arch.mbarrier_wait(full + stage, (tile // LS) % 2)
                cute.arch.mbarrier_wait(rope_full + rope_stage, (tile // RS) % 2)
                if tile >= 2:
                    cute.arch.mbarrier_wait(score_free + buffer, ((tile - 2) // 2) % 2)
                if cutlass.const_expr(self.instrument):
                    iket.range_pop()
                    iket.range_push("mma_qk", tile)
                cute.arch.inline_ptx(FENCE_AFTER)
                if cutlass.const_expr(not self.rope_tma):
                    cute.arch.fence_proxy("async.shared", space="cta")    # cp.async (generic proxy) -> the MMA
                key_descriptor = (latent_lo + stage * (LATENT_STAGE // 16)) | Int32(LBO_K)
                rope_key_descriptor = rope_lo + rope_stage * (ROPE_STAGE // 16) | Int32(LBO_K)
                query_descriptor = query_lo | Int32(LBO_K)
                qrope_descriptor = qrope_lo | Int32(LBO_K)
                with cute.arch.elect_one():
                    for half in cutlass.range_constexpr(2):
                        for chunk in cutlass.range_constexpr(9):
                            contracted = half * 9 + chunk
                            column_block = contracted // 4
                            column_offset = (contracted % 4) * 32
                            if cutlass.const_expr(column_block < 4):
                                umma2(tensor_address + buffer * 32 + half * 16,
                                      key_descriptor + (column_block * BLOCK_BYTES + column_offset) // 16,
                                      query_descriptor + (column_block * 1024 + column_offset) // 16,
                                      Int32(0 if chunk == 0 else 1), self.qk_instruction, DESC_HI, DESC_HI)
                            else:
                                umma2(tensor_address + buffer * 32 + half * 16,
                                      rope_key_descriptor + column_offset // 16, qrope_descriptor + column_offset // 16,
                                      Int32(0 if chunk == 0 else 1), self.qk_instruction, DESC_HI_SW64, DESC_HI_SW64)
                    tcgen05.commit(score_full + buffer)
                    tcgen05.commit(rope_free + rope_stage)
                if cutlass.const_expr(self.instrument):
                    iket.range_pop()
        else:
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            # the query: 8 heads x 576 bytes as 16-byte pieces; latent block c rows 0..7 at OFF_QUERY + 1 KB c (SW128),
            # the rope at OFF_QROPE (SW64)
            for batch in cutlass.range_constexpr(2):
                piece = thread + batch * 256
                if piece < HEADS * (KV_WIDTH // 16):
                    head = piece // (KV_WIDTH // 16)
                    column = (piece % (KV_WIDTH // 16)) * 16
                    values = cute.make_rmem_tensor((4,), Int32)
                    source = cute.make_tensor(
                        cute.recast_ptr(query.iterator + (row * HEADS + head) * KV_WIDTH + column,
                                        dtype=Int32).align(16), cute.make_layout((4,)))
                    cute.autovec_copy(source, values)
                    offset = Int32(0)
                    if column < 512:
                        offset = OFF_QUERY + sw128((column // 128) * 1024 + head * 128 + column % 128)
                    else:
                        offset = OFF_QROPE + sw64(head * 64 + (column - 512))
                    destination = cute.make_tensor(cute.recast_ptr(base + offset, dtype=Int32).align(16),
                                                   cute.make_layout((4,)))
                    cute.autovec_copy(values, destination)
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
            probability_values = cute.make_tensor(cute.recast_ptr(base + OFF_PROB, dtype=Float8E4M3FN),
                                                  cute.make_layout((8 * TOKENS,)))
            running_max = Float32(NEGATIVE)
            running_sum = Float32(0.0)
            for tile in cutlass.range(tiles, unroll=1):
                buffer = tile % 2
                stage = tile % LS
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
                rescale = cute.math.exp(running_max - new_max)
                rescale = rescale if running_max > Float32(-1.0e38) else Float32(0.0)
                exponentials = []
                tile_sum = Float32(0.0)
                for chunk in cutlass.range_constexpr(4):
                    probability = cute.math.exp(scores[chunk] - new_max)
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
                    value_descriptor = latent_lo + stage * (LATENT_STAGE // 16)
                    probability_descriptor = prob_lo | Int32(LBO_K)
                    tensor_address = addresses[0]
                    with cute.arch.elect_one():
                        for latent_tile in cutlass.range_constexpr(4):
                            for contracted in cutlass.range_constexpr(4):
                                umma2(tensor_address + 64 + latent_tile * 16,
                                      value_descriptor + (latent_tile * BLOCK_BYTES + contracted * 4096) // 16,
                                      probability_descriptor + contracted * 2,
                                      Int32(0) if (tile == 0 and contracted == 0) else Int32(1), self.pv_instruction,
                                      DESC_HI, DESC_HI)
                        tcgen05.commit(empty + stage)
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
        """The last-arriving group CTA of a row merges the row's BF16(O / 448) partials in group order with the running
        maximum (the reference's fmhaReduction), out = bf16(sum * 448 / l); its counter is re-armed to 0."""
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
