"""Isolated gather4 witness using four explicit coordinate-tensor sources.

This diagnostic is never called by the operator. Each CTA transfers exactly
four selected 96-byte row strips, preserving slot order, into a guarded and
128-byte-aligned shared-memory destination. The previous tg4 stays unchanged.
"""
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass.base_dsl import dsl_user_op
from cutlass._mlir.dialects import cute_nvgpu as _ir
from cutlass.cute.nvgpu import cpasync as cp
from cutlass.cute.nvgpu.cpasync.copy import CopyBulkTensorTileG2SNonExecTrait


@dsl_user_op
def four_row_atom(data, *, loc=None, ip=None):
    sl = cute.make_layout((24, 4), stride=(1, 24), loc=loc, ip=ip)
    indices = cute.make_layout(data.shape, stride=(0, 1), loc=loc, ip=ip)
    vmap = cute.composition(cute.make_identity_layout(data.shape, loc=loc, ip=ip),
                            (24, 4), loc=loc, ip=ip)
    atom, tensor = _ir.atom_make_non_exec_2d_gather4_tma_load(
        data.value, indices, sl, vmap,
        _ir.GatherScatterTmaLoadEnum.sm_100, num_multicast=1, loc=loc, ip=ip)
    return cute.CopyAtom(cp.CopyBulkTensorTileG2SOp(), CopyBulkTensorTileG2SNonExecTrait(atom)), tensor


class Gather4ExplicitWitness:
    def __init__(self, cap, rows):
        assert cap >= 64 and cap % 64 == 0
        assert rows in (6, 9)
        self.cap, self.rows = cap, rows

    @cute.jit
    def __call__(self, kv: cute.Tensor, selection: cute.Tensor,
                 observed: cute.Tensor, stream):
        data = cute.make_tensor(kv.iterator,
                                cute.make_layout((144, self.cap), stride=(1, 144)))
        atom, coords = four_row_atom(data)
        self.kernel(atom, coords, selection, observed).launch(
            grid=(self.rows * 4 * 6, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, atom: cute.CopyAtom, coords: cute.Tensor,
               selection: cute.Tensor, observed: cute.Tensor):
        bid, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        group, seg = bid // 6, bid % 6
        smem = cutlass.utils.SmemAllocator()
        stage = smem.allocate_tensor(Int32, cute.make_layout(160), byte_alignment=128)
        bar = smem.allocate_tensor(Int64, cute.make_layout(1), byte_alignment=8)
        for i in cutlass.range_constexpr(5):
            stage[lane + i * 32] = Int32(0x1347CBED)
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(bar.iterator, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        cute.arch.fence_proxy('async.shared', space='cta')
        sources = []
        for i in cutlass.range_constexpr(4):
            token = selection[group * 4 + i]
            bounded = token if (token >= 0) & (token < self.cap) else Int32(0)
            # One coordinate tensor per selected row. Its layout is a single
            # vector mode, so copy_atom_call emits one atom, without tiling.
            shifted = cute.domain_offset((seg * 24, bounded), coords)
            sources.append(cute.make_tensor(shifted.iterator,
                           cute.make_layout(((24, 4),), stride=((cute.E(0), cute.E(1)),))))
        dest = cute.make_tensor(stage.iterator + 32,
                                cute.make_layout(((24, 4),), stride=((1, 24),)))
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(bar.iterator, 384)
            cute.copy_atom_call(atom, sources, dest, tma_bar_ptr=bar.iterator)
        cute.arch.mbarrier_wait(bar.iterator, 0)
        for i in cutlass.range_constexpr(5):
            off = lane + i * 32
            observed[bid * 160 + off] = stage[off]
