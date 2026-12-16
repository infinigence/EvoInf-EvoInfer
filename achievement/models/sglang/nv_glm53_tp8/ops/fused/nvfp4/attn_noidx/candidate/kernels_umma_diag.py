import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32
from cutlass.cute import experimental as cx
from cutlass.cute.nvgpu import tcgen05 as tc
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as bh

from . import kernels as K


class UmmaWitness:
    def __init__(self, kind, scalar):
        assert kind in ('bf16', 'values', 'logits')
        self.kind, self.scalar = kind, scalar
        self.n = 8 if kind == 'logits' else 32
        self.depth = {'bf16': 128, 'values': 512, 'logits': 576}[kind]
        self.ck = 512 if kind == 'values' else 64
        self.stages = self.depth // self.ck
        self.ak = 16 if kind == 'bf16' else 32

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
        major = tc.OperandMajorMode.MN if cutlass.const_expr(self.kind == 'values') else tc.OperandMajorMode.K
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

        if cutlass.const_expr(self.scalar):
            for ga in cutlass.range(64 * self.depth // 128, unroll=1):
                ai = (ga * 128 + tid) // self.depth
                ak = (ga * 128 + tid) % self.depth
                if cutlass.const_expr(self.kind == 'values'):
                    value_a = a[ak * 64 + ai]
                else:
                    value_a = a[ai * self.depth + ak]
                sa[((ai, ak % self.ak), 0, ak % self.ck // self.ak, ak // self.ck)] = value_a
            for gb in cutlass.range(self.n * self.depth // 128, unroll=1):
                bj = (gb * 128 + tid) // self.depth
                bk = (gb * 128 + tid) % self.depth
                if cutlass.const_expr(self.kind == 'bf16'):
                    value_b = b[bj * self.depth + bk]
                else:
                    value_b = b[bj // 8 * 8 * self.depth + K.packed_act_index(bj % 8, bk)]
                sb[((bj, bk % self.ak), 0, bk % self.ck // self.ak, bk // self.ck)] = value_b
        else:
            a32, b32 = cute.recast_tensor(a, Int32), cute.recast_tensor(b, Int32)
            cp = cute.make_copy_atom(K.cpasync.CopyG2SOp(cache_mode=K.cpasync.LoadCacheMode.GLOBAL),
                                     Int32, num_bits_per_copy=128)
            if cutlass.const_expr(self.kind == 'values'):
                sa32, sb32 = cute.recast_tensor(sa, Int32), cute.recast_tensor(sb, Int32)
                for group in cutlass.range_constexpr(16):
                    k = group * 32 + tid // 4
                    src_a = cute.make_tensor((a32.iterator + k * 16 + tid % 4 * 4).align(16),
                                             cute.make_layout(4))
                    dst_row = sa32[((None, k % 32), 0, k // 32, 0)]
                    dst_a = cute.local_tile(dst_row, (4,), (tid % 4,))
                    cute.copy(cp, src_a, dst_a)
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(7)
                for group in cutlass.range_constexpr(8):
                    head, k = tid // 16, (group * 16 + tid % 16) * 4
                    for digit in cutlass.range_constexpr(4):
                        at = digit * 8 * self.depth + K.packed_act_index(head, k)
                        sb32[((digit * 8 + head, k % 32 // 4), 0, k // 32, 0)] = b32[at // 4]
            else:
                r0, k16 = tid // 4, tid % 4 * 16
                for st in cutlass.range_constexpr(9):
                    for half in cutlass.range_constexpr(2):
                        row = r0 + half * 32
                        src_l = cute.make_tensor((a32.iterator + row * 144 + st * 16 + k16 // 4).align(16),
                                                 cute.make_layout(4))
                        ac = ((row, k16 % 32), 0, k16 // 32, st)
                        dst_l = cute.make_tensor(cute.recast_ptr((sa.iterator + sa.layout(ac)).align(16), dtype=Int32),
                                                 cute.make_layout(4))
                        cute.copy(cp, src_l, dst_l)
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(7)
                head, k4 = tid // 16, tid % 16 * 4
                for st in cutlass.range_constexpr(9):
                    value = b32[K.packed_act_index(head, st * 64 + k4) // 4]
                    bc = ((head, k4 % 32), 0, k4 // 32, st)
                    dst_b = cute.make_tensor(cute.recast_ptr((sb.iterator + sb.layout(bc)).align(4), dtype=Int32),
                                             cute.make_layout(1))
                    dst_b[0] = value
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
