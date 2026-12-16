"""Inline gather4 logits: four explicit transfers per 16-row warp strip.

The descriptor/transport qualified by tg4i is shared with this successor.
PHB's query loads, MMA order and reduction stay unchanged. The preceding
kc wait-then-trigger fence must publish cache writes before this launch.
"""
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Float8E4M3FN
from . import kernels as K
from . import kernels_shared as KS
from .kernels import _fp8_mma_op, _lane_rows, MMA_ROWS_A, MMA_ROWS_B, MMA_K, WARP
from .kernels_tg4i import gather_descriptor, descriptor_address, GATHER4


@cute.jit
def gather_strip(atom: cute.CopyAtom, sel: cute.Tensor, stage: cute.Tensor,
                 bar: cute.Pointer, m: Int32, tile: Int32, seg: Int32,
                 topk: cutlass.Constexpr, cap: cutlass.Constexpr,
                 pitch: cutlass.Constexpr):
    with cute.arch.elect_one():
        cute.arch.mbarrier_arrive_and_expect_tx(bar + seg, 1536)
        for group in cutlass.range_constexpr(4):
            rows = []
            for i in cutlass.range_constexpr(4):
                token = sel[m * topk + tile * 16 + group * 4 + i]
                rows.append(token if (token >= 0) & (token < cap) else Int32(0))
            cute.arch.inline_ptx(GATHER4, read_only_args=[
                (stage.iterator + seg * pitch + group * 96).toint(),
                descriptor_address(atom), seg * 24,
                rows[0], rows[1], rows[2], rows[3], (bar + seg).toint()])


@cute.jit
def fragment_words(stage: cute.Tensor, seg: Int32, lane: Int32,
                   jj: cutlass.Constexpr, pitch: cutlass.Constexpr):
    address = (stage.iterator + seg * pitch + lane % 16 * 24
               + lane // 16 * 4 + jj * 8).toint()
    return cute.arch.inline_ptx(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[address])


class Gather4TileWitness:
    """Six full warp strips, each enclosed by 128-byte guards, plus fragments."""
    def __init__(self, cap, rows, topk=32):
        assert cap >= 64 and cap % 64 == 0 and rows in (6, 9)
        self.cap, self.rows, self.topk = cap, rows, topk

    @cute.jit
    def __call__(self, kv: cute.Tensor, sel: cute.Tensor,
                 gathered: cute.Tensor, fragments: cute.Tensor, stream):
        data = cute.make_tensor(kv.iterator, cute.make_layout((144, self.cap), stride=(1, 144)))
        atom = gather_descriptor(data)
        self.kernel(atom, sel, gathered, fragments).launch(
            grid=(self.rows * (self.topk // 16), 1, 1), block=(192, 1, 1),
            stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, atom: cute.CopyAtom, sel: cute.Tensor,
               gathered: cute.Tensor, fragments: cute.Tensor):
        cute.arch.griddepcontrol_launch_dependents()
        bid, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        m, tile = bid // (self.topk // 16), bid % (self.topk // 16)
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate_tensor(Int32, cute.make_layout(6 * 448), byte_alignment=128)
        stage = cute.make_tensor(storage.iterator + 32, cute.make_layout(6 * 448 - 32))
        bars = smem.allocate_tensor(Int64, cute.make_layout(6), byte_alignment=8)
        for i in cutlass.range_constexpr(14):
            storage[seg * 448 + lane + i * 32] = Int32(0x1347CBED)
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(bars.iterator + seg, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        cute.arch.fence_proxy('async.shared', space='cta')
        gather_strip(atom, sel, stage, bars.iterator, m, tile, seg,
                     self.topk, self.cap, 448)
        cute.arch.griddepcontrol_wait()
        cute.arch.mbarrier_wait(bars.iterator + seg, 0)
        for i in cutlass.range_constexpr(14):
            off = seg * 448 + lane + i * 32
            gathered[bid * 2688 + off] = storage[off]
        for jj in cutlass.range_constexpr(3):
            w0, w1, w2, w3 = fragment_words(stage, seg, lane, jj, 448)
            out = ((bid * 6 + seg) * 3 + jj) * 128 + lane * 4
            fragments[out + 0] = w0
            fragments[out + 1] = w1
            fragments[out + 2] = w2
            fragments[out + 3] = w3


class AttnLogitsTG4L(KS.AttnLogitsPHB):
    @cute.jit
    def __call__(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor,
                 L: cute.Tensor, stream):
        assert self.segs == 6 and self.seg_kb == 3 and self.row == 576
        data = cute.make_tensor(kv32.iterator, cute.make_layout((144, self.cap), stride=(1, 144)))
        atom = gather_descriptor(data)
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(q8p, atom, sel, L, tm).launch(
            grid=(self.M * self.tiles, 1, 1), block=(192, 1, 1), stream=stream,
            use_pdl=K.PDL and K.PDL_LOGITS)

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, atom: cute.CopyAtom,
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
        smem = cutlass.utils.SmemAllocator()
        stage = smem.allocate_tensor(Int32, cute.make_layout(6 * 384), byte_alignment=128)
        bars = smem.allocate_tensor(Int64, cute.make_layout(6), byte_alignment=8)
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(bars.iterator + seg, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        gather_strip(atom, sel, stage, bars.iterator, m, tile, seg,
                     self.topk, self.cap, 384)
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
            srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8), cute.make_layout(((4, 2), 1, 1)))
            cute.autovec_copy(srcB, rb)
            rBs.append(rb)
        cute.arch.mbarrier_wait(bars.iterator + seg, 0)
        r32s = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            w0, w1, w2, w3 = fragment_words(stage, seg, lane, jj, 384)
            r32 = cute.make_rmem_tensor((4,), Int32)
            r32[0], r32[1], r32[2], r32[3] = w0, w1, w2, w3
            r32s.append(r32)
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(L.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        for jj in cutlass.range_constexpr(self.seg_kb):
            rA = cute.make_tensor(cute.recast_ptr(r32s[jj].iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
            cute.gemm(tm, rC, rA, rBs[jj], rC)
        self.combine_store(m, j0, j1, h0, h1, lane, seg, rC, L)
