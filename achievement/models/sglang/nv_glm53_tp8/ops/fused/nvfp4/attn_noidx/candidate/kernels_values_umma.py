import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32
from cutlass.cute import experimental as cx
from cutlass.cute.nvgpu import tcgen05 as tc
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as bh

from . import kernels as K


class AttnValuesUMMA:
    """64 latent columns x 32 (digit, head) columns, 512 slots per CTA.

    A uses MN-major FP8 so each selected row's 16 contiguous value bytes
    can be gathered directly into swizzled shared memory. B is K-major:
    the three signed digit planes occupy N=0..23, with zero padding to 32.
    Four deterministic K partials combine through per-thread acq_rel
    counters in the same launch. The input softmax/digit encoding is intact.
    """

    def __init__(self, rows, heads, topk, capacity):
        assert heads == 8 and topk == 2048 and capacity >= topk
        self.rows, self.topk, self.capacity = rows, topk, capacity
        self.tiles, self.splits, self.ck = 8, 4, 512
        self.packed = heads * topk

    @cute.experimental.jit
    def __call__(self, digits: cute.Tensor, kv32: cute.Tensor,
                 sel: cute.Tensor, pos: cute.Tensor, output: cute.Tensor,
                 partial: cute.Tensor, counters: cute.Tensor, stream):
        self.kernel(digits, kv32, sel, pos, output, partial, counters).launch(
            grid=(self.tiles, self.rows, self.splits), block=(128, 1, 1),
            smem=59392, stream=stream, use_pdl=K.PDL)

    @cute.experimental.kernel
    def kernel(self, digits: cute.Tensor, kv32: cute.Tensor,
               sel: cute.Tensor, pos: cute.Tensor, output: cute.Tensor,
               partial: cute.Tensor, counters: cute.Tensor):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tile, row, split = cute.arch.block_idx()
        mma = bh.make_trivial_tiled_mma(
            Float8E4M3FN, Float8E4M3FN,
            tc.OperandMajorMode.MN, tc.OperandMajorMode.K,
            Float32, tc.CtaGroup.ONE, (64, 32))
        sa = cx.allocate(Float8E4M3FN, cute.AddressSpace.smem,
                         bh.make_smem_layout_a(mma, (64, 32, self.ck), Float8E4M3FN, 1), alignment=1024)
        sb = cx.allocate(Float8E4M3FN, cute.AddressSpace.smem,
                         bh.make_smem_layout_b(mma, (64, 32, self.ck), Float8E4M3FN, 1), alignment=1024)
        done = cx.allocate(cutlass.Int64, cute.AddressSpace.smem,
                           cute.make_layout(1), alignment=8).iterator
        base = cx.allocate(Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4).iterator
        merged = cx.allocate(Float32, cute.AddressSpace.smem,
                             cute.make_layout((64, 32), stride=(1, 64)), alignment=16)
        if warp == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(done, 1)
            cute.arch.alloc_tmem(32, base, is_two_cta=False)
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        count = pos[row].to(Int32) + 1
        count = count if count < self.topk else Int32(self.topk)
        sa32 = cute.recast_tensor(sa, Int32)
        cp = cute.make_copy_atom(K.cpasync.CopyG2SOp(cache_mode=K.cpasync.LoadCacheMode.GLOBAL),
                                 Int32, num_bits_per_copy=128)
        # The existing kc wait-then-trigger fence orders the KV producer.
        # Four lanes gather 64 value bytes for one selection slot; the
        # tensor slices preserve the shared swizzle through the copy.
        for group in cutlass.range_constexpr(self.ck // 32):
            slot = group * 32 + tid // 4
            global_slot = split * self.ck + slot
            token = sel[row * self.topk + global_slot]
            token = token if (token > 0) & (global_slot < count) else 0
            src = cute.make_tensor(
                (kv32.iterator + token * 144 + tile * 16 + (tid % 4) * 4).align(16),
                cute.make_layout(4))
            dst_row = sa32[((None, slot % 32), 0, slot // 32, 0)]
            dst = cute.local_tile(dst_row, (4,), (tid % 4,))
            cute.copy(cp, src, dst)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(7)

        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()
        # Tensor indexing performs the K-major swizzled address mapping.
        # No numerical conversion: Int32 copies preserve signed FP8 bytes.
        dp32 = cute.recast_tensor(digits, Int32)
        sb32 = cute.recast_tensor(sb, Int32)
        for group in cutlass.range_constexpr(self.ck // 64):
            head = tid // 16
            k4 = group * 16 + tid % 16
            slot = k4 * 4
            for dg in cutlass.range_constexpr(3):
                at = (row * 3 + dg) * self.packed + K.packed_act_index(head, split * self.ck + slot)
                sb32[((dg * 8 + head, slot % 32 // 4), 0, slot // 32, 0)] = dp32[at // 4]
            sb32[((24 + head, slot % 32 // 4), 0, slot // 32, 0)] = Int32(0)
        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_proxy('async.shared', space='cta')
        cute.arch.barrier()

        layout = cx.make_tmem_layout_acc(mma, (64, 32), acc_stage=1)
        ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, base)
        acc = cute.make_tensor(ptr, layout)
        if warp == 0:
            atom = cute.make_mma_atom(mma.op)
            for kb in cutlass.range_constexpr(self.ck // 32):
                atom.set(tc.Field.ACCUMULATE, kb != 0)
                a = cute.append_ones(sa[None, None, kb, 0], up_to_rank=3)
                b = cute.append_ones(sb[None, None, kb, 0], up_to_rank=3)
                cx.dot(atom, a, b, acc[None, None, None, 0])
            with cute.arch.elect_one():
                tc.commit(done, None, tc.CtaGroup.ONE)
        cute.arch.mbarrier_wait(done, 0)

        view = acc[((None, None), 0, 0, 0)]
        shape = (64, 32)
        load = bh.get_tmem_load_op((64, 32, self.ck), utils.LayoutEnum.COL_MAJOR,
                                  Float32, Float32, shape, False)
        copy = tc.make_tmem_copy(load, view)
        identity = cute.make_identity_tensor(shape)
        rl = cx.make_t2r_rmem_layout(copy, cute.flat_divide(identity, shape), tid)
        result = cx.allocate(Float32, cute.AddressSpace.rmem, rl, alignment=32)
        thr = copy.get_slice(tid)
        coords = thr.partition_D(identity)
        cx.partition_and_copy(thr, view, result)
        cute.arch.fence_view_async_tmem_load()
        for i in cutlass.range_constexpr(cute.size(result)):
            col, dh = coords[i]
            merged[col, dh] = result[i]
        cute.arch.barrier()
        if warp == 0:
            cute.arch.dealloc_tmem(ptr, 32, is_two_cta=False)

        # Four columns per thread, each stored/combined by the same thread
        # in all four CTAs. Each acq_rel chain covers just those writes.
        head = tid // 16
        col0 = tid % 16 * 4
        pair = row * self.tiles + tile
        values = cute.make_rmem_tensor(4, Float32)
        for j in cutlass.range_constexpr(4):
            col = col0 + j
            values[j] = merged[col, head] + merged[col, head + 8] * Float32(1.0 / 16.0)
            values[j] = values[j] + merged[col, head + 16] * Float32(1.0 / 256.0)
        dst = cute.make_tensor((partial.iterator + ((pair * self.splits + split) * 512 + tid * 4)).align(16),
                               cute.make_layout(4))
        cute.autovec_copy(values, dst)
        old = cute.arch.atomic_add(counters.iterator + pair * 128 + tid, Int32(1),
                                   sem='acq_rel', scope='gpu')
        if old == self.splits - 1:
            total = cute.make_rmem_tensor(4, Float32)
            total.fill(0.0)
            for part in cutlass.range_constexpr(self.splits):
                tmp = cute.make_rmem_tensor(4, Float32)
                partial_src = cute.make_tensor((partial.iterator + ((pair * self.splits + part) * 512 + tid * 4)).align(16),
                                               cute.make_layout(4))
                cute.autovec_copy(partial_src, tmp)
                for j in cutlass.range_constexpr(4):
                    total[j] = total[j] + tmp[j]
            counters[pair * 128 + tid] = Int32(0)
            for j in cutlass.range_constexpr(4):
                output[row * 4096 + head * 512 + tile * 64 + col0 + j] = (total[j] * Float32(1.0 / 448.0)).to(BFloat16)
