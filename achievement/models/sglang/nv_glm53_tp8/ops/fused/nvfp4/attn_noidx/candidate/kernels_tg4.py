"""The pinned DSL documents gather4 but omits its Python constructor. This
small owned wrapper uses its existing CuTe IR operation and TMA trait.
"""
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Float8E4M3FN
from cutlass.base_dsl import dsl_user_op
from cutlass._mlir.dialects import cute_nvgpu as _ir
from cutlass.cute.nvgpu import cpasync as cp
from cutlass.cute.nvgpu.cpasync.copy import CopyBulkTensorTileG2SNonExecTrait
from . import kernels as K
from . import kernels_shared as KS
from .kernels import _fp8_mma_op, _lane_rows, MMA_ROWS_A, MMA_ROWS_B, MMA_K, WARP


@dsl_user_op
def make_gather4_atom(data, sl, tiler, *, loc=None, ip=None):
    indices = cute.make_layout(data.shape, stride=(0, 1), loc=loc, ip=ip)
    vmap = cute.composition(cute.make_identity_layout(data.shape, loc=loc, ip=ip), tiler,
                            loc=loc, ip=ip)
    atom, tensor = _ir.atom_make_non_exec_2d_gather4_tma_load(
        data.value, indices, sl, vmap,
        _ir.GatherScatterTmaLoadEnum.sm_100, num_multicast=1, loc=loc, ip=ip)
    return cute.CopyAtom(cp.CopyBulkTensorTileG2SOp(), CopyBulkTensorTileG2SNonExecTrait(atom)), tensor


@cute.jit
def fragment_words(stage: cute.Tensor, seg: Int32, lane: Int32, jj: cutlass.Constexpr):
    # Each lane supplies one b16 matrix row: row low/high groups,
    # then the next 16-byte K half. Exactly AttnLogitsPHB's four words.
    address = (stage.iterator + seg * 384 + lane % 16 * 24 + lane // 16 * 4 + jj * 8).toint()
    return cute.arch.inline_ptx(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[address])


class Gather4Witness:
    """Six warp-owned 16 x 96 byte strips plus their exact MMA fragments."""
    def __init__(self, cap=1088, rows=6, topk=32):
        self.cap, self.rows, self.topk = cap, rows, topk

    @cute.jit
    def __call__(self, kv: cute.Tensor, sel: cute.Tensor,
                 gathered: cute.Tensor, fragments: cute.Tensor, stream):
        # Int32 is a bitwise transfer type. Coordinates and width are words.
        data = cute.make_tensor(kv.iterator, cute.make_layout((144, self.cap), stride=(1, 144)))
        sl = cute.make_layout((24, 16), stride=(1, 24))
        atom, tensor = make_gather4_atom(data, sl, (24, 16))
        self.kernel(atom, tensor, sel, gathered, fragments).launch(
            grid=(self.rows * (self.topk // 16), 1, 1), block=(192, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, atom: cute.CopyAtom, data: cute.Tensor, sel: cute.Tensor,
               gathered: cute.Tensor, fragments: cute.Tensor):
        bid, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        m, tile = bid // (self.topk // 16), bid % (self.topk // 16)
        allocator = cutlass.utils.SmemAllocator()
        stage = allocator.allocate_tensor(Int32, cute.make_layout(6 * 384), byte_alignment=128)
        indices = allocator.allocate_tensor(Int32, cute.make_layout(6 * 16), byte_alignment=16)
        bars = allocator.allocate_tensor(Int64, cute.make_layout(6), byte_alignment=8)
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(bars.iterator + seg, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        self.gather(atom, data, sel, stage, indices, bars.iterator, m, tile, seg, lane)
        cute.arch.mbarrier_wait(bars.iterator + seg, 0)
        for i in cutlass.range_constexpr(12):
            off = lane + i * 32
            gathered[bid * 2304 + seg * 384 + off] = stage[seg * 384 + off]
        for jj in cutlass.range_constexpr(3):
            w0, w1, w2, w3 = fragment_words(stage, seg, lane, jj)
            out = ((bid * 6 + seg) * 3 + jj) * 128 + lane * 4
            fragments[out + 0] = w0
            fragments[out + 1] = w1
            fragments[out + 2] = w2
            fragments[out + 3] = w3

    @cute.jit
    def gather(self, atom: cute.CopyAtom, data: cute.Tensor, selection: cute.Tensor,
               stage: cute.Tensor, index_stage: cute.Tensor, bar: cute.Pointer,
               m: Int32, tile: Int32, seg: Int32, lane: Int32):
        if lane < 16:
            token = selection[m * self.topk + tile * 16 + lane]
            index_stage[seg * 16 + lane] = token if (token > 0) & (token < self.cap) else 0
        cute.arch.sync_warp()
        gi = cute.make_tensor(index_stage.iterator + seg * 16,
                              cute.make_layout((24, 16), stride=(0, 1)))
        ga = cute.local_tile(data, (24, 16), (seg, 0))
        sa = cute.make_tensor(stage.iterator + seg * 384,
                              cute.make_layout((24, 16), stride=(1, 24)))
        ts, tg, ti = cp.tma_partition(atom, 0, cute.make_layout(1),
                                     sa, [ga, gi])
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(bar + seg, 1536)
        cute.copy(atom, [tg, ti], ts, tma_bar_ptr=bar + seg)


class AttnLogitsTG4(KS.AttnLogitsPHB, Gather4Witness):
    @cute.jit
    def __call__(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor,
                 L: cute.Tensor, stream):
        assert self.segs == 6 and self.seg_kb == 3 and self.row == 576
        data = cute.make_tensor(kv32.iterator, cute.make_layout((144, self.cap), stride=(1, 144)))
        atom, tensor = make_gather4_atom(data, cute.make_layout((24, 16), stride=(1, 24)), (24, 16))
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(q8p, atom, tensor, sel, L, tm).launch(
            grid=(self.M * self.tiles, 1, 1), block=(192, 1, 1), stream=stream,
            use_pdl=K.PDL and K.PDL_LOGITS)

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, atom: cute.CopyAtom, data: cute.Tensor,
               sel: cute.Tensor, L: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        m, tile = bidx // self.tiles, bidx % self.tiles
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00, c11 = idc[((0, 0), 0, 0)], idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        j0, j1 = tile * MMA_ROWS_A + row0, tile * MMA_ROWS_A + row1
        allocator = cutlass.utils.SmemAllocator()
        stage = allocator.allocate_tensor(Int32, cute.make_layout(6 * 384), byte_alignment=128)
        indices = allocator.allocate_tensor(Int32, cute.make_layout(6 * 16), byte_alignment=16)
        bars = allocator.allocate_tensor(Int64, cute.make_layout(6), byte_alignment=8)
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(bars.iterator + seg, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        # The unchanged kc wait-then-trigger fences the earlier cache writer.
        self.gather(atom, data, sel, stage, indices, bars.iterator, m, tile, seg, lane)
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(
                q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
            srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8),
                                    cute.make_layout(((4, 2), 1, 1)))
            cute.autovec_copy(srcB, rb)
            rBs.append(rb)
        cute.arch.mbarrier_wait(bars.iterator + seg, 0)
        r32s = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            w0, w1, w2, w3 = fragment_words(stage, seg, lane, jj)
            r32 = cute.make_rmem_tensor((4,), Int32)
            r32[0], r32[1], r32[2], r32[3] = w0, w1, w2, w3
            r32s.append(r32)
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(
            L.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        for jj in cutlass.range_constexpr(self.seg_kb):
            rA = cute.make_tensor(cute.recast_ptr(r32s[jj].iterator, dtype=Float8E4M3FN),
                                  cute.make_layout(((4, 2, 2), 1, 1)))
            cute.gemm(tm, rC, rA, rBs[jj], rC)
        self.combine_store(m, j0, j1, h0, h1, lane, seg, rC, L)
