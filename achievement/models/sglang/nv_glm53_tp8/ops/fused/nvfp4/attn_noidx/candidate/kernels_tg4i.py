"""Isolated inline-PTX gather4 transport; never called by an operator plan.

The descriptor uses the existing CuTe gather4 IR constructor. Copy-atom
lowering is bypassed: exactly one instruction consumes four explicit rows.
"""
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass.base_dsl import dsl_user_op
from cutlass._mlir.dialects import cute_nvgpu as _ir
from cutlass.cute.nvgpu import cpasync as cp
from cutlass.cute.nvgpu.cpasync.copy import CopyBulkTensorTileG2SNonExecTrait


@dsl_user_op
def gather_descriptor(data, *, loc=None, ip=None):
    shared = cute.make_layout((24, 4), stride=(1, 24), loc=loc, ip=ip)
    indices = cute.make_layout(data.shape, stride=(0, 1), loc=loc, ip=ip)
    vmap = cute.composition(cute.make_identity_layout(data.shape, loc=loc, ip=ip),
                            (24, 4), loc=loc, ip=ip)
    atom, _ = _ir.atom_make_non_exec_2d_gather4_tma_load(
        data.value, indices, shared, vmap,
        _ir.GatherScatterTmaLoadEnum.sm_100, num_multicast=1, loc=loc, ip=ip)
    return cute.CopyAtom(cp.CopyBulkTensorTileG2SOp(), CopyBulkTensorTileG2SNonExecTrait(atom))


@dsl_user_op
def descriptor_address(atom, *, loc=None, ip=None):
    pointer_type = cute.make_ptr(Int32, 0, cute.AddressSpace.generic,
                                 assumed_align=64, loc=loc, ip=ip).type
    executable = _ir.atom_make_exec_tma(atom._trait.value, loc=loc, ip=ip)
    pointer = _ir.get_tma_desc_addr(pointer_type, executable, loc=loc, ip=ip)
    return pointer.toint(loc=loc, ip=ip)


GATHER4 = (
    'cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.'
    'mbarrier::complete_tx::bytes '
    '[{$r0}], [{$r1}, {{$r2}, {$r3}, {$r4}, {$r5}, {$r6}}], [{$r7}];'
)


class Gather4InlineWitness:
    def __init__(self, cap, rows):
        assert cap >= 64 and cap % 64 == 0
        assert rows in (6, 9)
        self.cap, self.rows = cap, rows

    @cute.jit
    def __call__(self, kv: cute.Tensor, selection: cute.Tensor,
                 observed: cute.Tensor, stream):
        data = cute.make_tensor(kv.iterator,
                                cute.make_layout((144, self.cap), stride=(1, 144)))
        atom = gather_descriptor(data)
        self.kernel(atom, selection, observed).launch(
            grid=(self.rows * 4 * 6, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, atom: cute.CopyAtom, selection: cute.Tensor,
               observed: cute.Tensor):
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
        rows = []
        for i in cutlass.range_constexpr(4):
            token = selection[group * 4 + i]
            rows.append(token if (token >= 0) & (token < self.cap) else Int32(0))
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(bar.iterator, 384)
            # Shared pointer conversion is 32-bit; descriptor address is 64-bit.
            cute.arch.inline_ptx(GATHER4, read_only_args=[
                (stage.iterator + 32).toint(), descriptor_address(atom),
                seg * 24, rows[0], rows[1], rows[2], rows[3], bar.iterator.toint()])
        cute.arch.mbarrier_wait(bar.iterator, 0)
        for i in cutlass.range_constexpr(5):
            off = lane + i * 32
            observed[bid * 160 + off] = stage[off]
