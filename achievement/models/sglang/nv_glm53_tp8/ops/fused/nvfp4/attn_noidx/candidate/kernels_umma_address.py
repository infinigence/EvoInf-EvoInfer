import cutlass
import cutlass.cute as cute
from cutlass import Float8E4M3FN, Float32, Int32
from cutlass.cute import experimental as cx
from cutlass.cute.nvgpu import tcgen05 as tc
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as bh

from . import kernels as K


@cute.jit
def key_vector(sa: cute.Tensor, tid: Int32, half: cutlass.Constexpr,
               stage: cutlass.Constexpr):
    r0, k16 = tid // 4, tid % 4 * 16
    coord = ((r0 + half * 32, k16 % 32), 0, k16 // 32, stage)
    # Outer layout is row*64 + k%64 + stage*64*64, divisible by 16.
    offset = cute.assume(sa.layout(coord), divby=16)
    return cute.make_tensor(sa.iterator + offset, cute.make_layout(16))


@cute.jit
def query_vector(sb: cute.Tensor, tid: Int32, stage: cutlass.Constexpr):
    head, k4 = tid // 16, tid % 16 * 4
    coord = ((head, k4 % 32), 0, k4 // 32, stage)
    # Outer layout is head*64 + k%64 + stage*8*64, divisible by 4.
    offset = cute.assume(sb.layout(coord), divby=4)
    return cute.make_tensor(sb.iterator + offset, cute.make_layout(4))


@cute.jit
def stage_keys(kv8: cute.Tensor, sa: cute.Tensor, tid: Int32,
               token0: Int32, token1: Int32):
    """Copy FP8 bytes with the original shared pointer and its swizzle tag."""
    r0, k16 = tid // 4, tid % 4 * 16
    cp = cute.make_copy_atom(
        K.cpasync.CopyG2SOp(cache_mode=K.cpasync.LoadCacheMode.GLOBAL),
        Float8E4M3FN, num_bits_per_copy=128)
    for st in cutlass.range_constexpr(9):
        for half in cutlass.range_constexpr(2):
            token = token0 if half == 0 else token1
            src = cute.make_tensor(kv8.iterator + cute.assume(token * 576 + st * 64 + k16, divby=16),
                                    cute.make_layout(16))
            dst = key_vector(sa, tid, half, st)
            cute.copy(cp, src, dst)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(7)


@cute.jit
def stage_queries(q8p: cute.Tensor, sb: cute.Tensor, tid: Int32, m: Int32):
    """Unpack four FP8 bytes as one typed copy, without recasting shared memory."""
    cp = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float8E4M3FN,
                             num_bits_per_copy=32)
    head, k4 = tid // 16, tid % 16 * 4
    for st in cutlass.range_constexpr(9):
        offset = m * 8 * 576 + K.packed_act_index(head, st * 64 + k4)
        src = cute.make_tensor(q8p.iterator + cute.assume(offset, divby=4), cute.make_layout(4))
        dst = query_vector(sb, tid, st)
        cute.copy(cp, src, dst)


class LogitsAddressWitness:
    def __init__(self):
        self.n, self.depth, self.ck, self.stages, self.ak = 8, 576, 64, 9, 32

    @cute.experimental.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, wa: cute.Tensor,
                 wb: cute.Tensor, out: cute.Tensor, stream):
        self.kernel(a, b, wa, wb, out).launch(
            grid=(1, 1, 1), block=(128, 1, 1), smem=65536, stream=stream)

    @cute.experimental.kernel
    def kernel(self, a: cute.Tensor, b: cute.Tensor, wa: cute.Tensor,
               wb: cute.Tensor, out: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        dtype = a.element_type
        major = tc.OperandMajorMode.K
        mma = bh.make_trivial_tiled_mma(dtype, dtype, major, tc.OperandMajorMode.K,
                                       Float32, tc.CtaGroup.ONE, (64, self.n))
        sa = cx.allocate(dtype, cute.AddressSpace.smem,
                         bh.make_smem_layout_a(mma, (64, self.n, self.ck), dtype, self.stages), alignment=1024)
        sb = cx.allocate(dtype, cute.AddressSpace.smem,
                         bh.make_smem_layout_b(mma, (64, self.n, self.ck), dtype, self.stages), alignment=1024)
        done = cx.allocate(cutlass.Int64, cute.AddressSpace.smem,
                           cute.make_layout(1), alignment=8).iterator
        base = cx.allocate(Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4).iterator
        if warp == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(done, 1)
            cute.arch.alloc_tmem(32, base, is_two_cta=False)
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        stage_keys(a, sa, tid, tid // 4, tid // 4 + 32)
        stage_queries(b, sb, tid, Int32(0))
        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_proxy('async.shared', space='cta')
        cute.arch.barrier()

        # Scalar typed reads export the logical operands as seen through the
        # original shared tensors, independently of vector staging and TMEM.
        for wa_group in cutlass.range(64 * self.depth // 128, unroll=1):
            wa_i, wa_k = (wa_group * 128 + tid) // self.depth, (wa_group * 128 + tid) % self.depth
            wa[wa_i * self.depth + wa_k] = sa[((wa_i, wa_k % self.ak), 0, wa_k % self.ck // self.ak, wa_k // self.ck)].to(Float32)
        for wb_group in cutlass.range(self.n * self.depth // 128, unroll=1):
            wb_j, wb_k = (wb_group * 128 + tid) // self.depth, (wb_group * 128 + tid) % self.depth
            wb[wb_j * self.depth + wb_k] = sb[((wb_j, wb_k % self.ak), 0, wb_k % self.ck // self.ak, wb_k // self.ck)].to(Float32)
        cute.arch.barrier()
        layout = cx.make_tmem_layout_acc(mma, (64, self.n), acc_stage=1)
        ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, base)
        acc = cute.make_tensor(ptr, layout)
        if warp == 0:
            atom = cute.make_mma_atom(mma.op)
            for mma_stage in cutlass.range_constexpr(self.stages):
                for kb in cutlass.range_constexpr(self.ck // self.ak):
                    atom.set(tc.Field.ACCUMULATE, mma_stage != 0 or kb != 0)
                    af = cute.append_ones(sa[None, None, kb, mma_stage], up_to_rank=3)
                    bf = cute.append_ones(sb[None, None, kb, mma_stage], up_to_rank=3)
                    cx.dot(atom, af, bf, acc[None, None, None, 0])
            with cute.arch.elect_one():
                tc.commit(done, None, tc.CtaGroup.ONE)
        cute.arch.mbarrier_wait(done, 0)
        view = acc[((None, None), 0, 0, 0)]
        shape = (64, self.n)
        load = bh.get_tmem_load_op((64, self.n, self.ck), utils.LayoutEnum.COL_MAJOR,
                                  Float32, Float32, shape, False)
        copy = tc.make_tmem_copy(load, view)
        identity = cute.make_identity_tensor(shape)
        rl = cx.make_t2r_rmem_layout(copy, cute.flat_divide(identity, shape), tid)
        result = cx.allocate(Float32, cute.AddressSpace.rmem, rl, alignment=32)
        thr = copy.get_slice(tid)
        coords = thr.partition_D(identity)
        cx.partition_and_copy(thr, view, result)
        cute.arch.fence_view_async_tmem_load()
        for oi in cutlass.range_constexpr(cute.size(result)):
            out_row, out_col = coords[oi]
            out[out_row * self.n + out_col] = result[oi]
        cute.arch.barrier()
        if warp == 0:
            cute.arch.dealloc_tmem(ptr, 32, is_two_cta=False)
