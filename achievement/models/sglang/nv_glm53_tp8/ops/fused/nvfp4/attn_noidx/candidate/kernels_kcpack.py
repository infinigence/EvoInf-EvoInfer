"""M=9 UMMA absorbed-query producer with its own packed FP8/RoPE epilogue."""
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32
from cutlass.cute import experimental as cx
from cutlass.cute.nvgpu import tcgen05 as tc
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as bh

from . import kernels as K


class KcPacked(K.Bf16GemmUKc):
    """One BF16 weight pass, all decode rows, unchanged logits operand layout.

    The TMA/MMA ring follows Bf16GemmU. Warp 3 emits RoPE and the four
    epilogue warps round TMEM FP32 through BF16 before writing packed FP8.
    Every CTA passes the incoming PDL wait before triggering dependents;
    this is also the cache visibility fence for logits' pre-wait gather.
    """

    def __init__(self, rows, heads, latent, nope, rope):
        assert rows == 9 and heads == 8 and latent == 512 and nope == 192 and rope == 64
        super().__init__(rows, latent, nope, stages=3, cta_m=64, cta_k=64,
                         batch=heads, b_row=heads * (nope + rope), b_head=nope + rope)
        self.rope = rope
        self.row = latent + rope

    @cute.experimental.jit
    def __call__(self, weights: cute.Tensor, query: cute.Tensor,
                 cos_sin: cute.Tensor, positions: cute.Tensor,
                 packed: cute.Tensor, stream):
        a = cute.make_tensor(weights.iterator,
                             cute.make_layout((self.n_out, self.K, self.batch),
                                              stride=(self.K, 1, self.n_out * self.K)))
        b = cute.make_tensor(query.iterator,
                             cute.make_layout((self.rows, self.K, self.batch),
                                              stride=(self.b_row, 1, self.b_head)))
        self.kernel(a, b, query, cos_sin, positions, packed).launch(
            grid=(self.blocks, 1, self.batch), block=(256, 1, 1),
            smem=36864, stream=stream, use_pdl=K.PDL)

    @cute.experimental.kernel
    def kernel(self, a: cute.Tensor, b: cute.Tensor, query: cute.Tensor,
               cos_sin: cute.Tensor, positions: cute.Tensor, packed: cute.Tensor):
        mma = bh.make_trivial_tiled_mma(
            BFloat16, BFloat16, tc.OperandMajorMode.K, tc.OperandMajorMode.K,
            Float32, tc.CtaGroup.ONE, (self.cta_m, self.cta_n))
        mnk = (self.cta_m, self.cta_n, self.cta_k)
        sa = cx.allocate(BFloat16, cute.AddressSpace.smem,
                         bh.make_smem_layout_a(mma, mnk, BFloat16, self.stages), alignment=1024)
        sb = cx.allocate(BFloat16, cute.AddressSpace.smem,
                         bh.make_smem_layout_b(mma, mnk, BFloat16, self.stages), alignment=1024)
        full = cx.allocate(cutlass.Int64, cute.AddressSpace.smem,
                           cute.make_layout(self.stages), alignment=8).iterator
        empty = cx.allocate(cutlass.Int64, cute.AddressSpace.smem,
                            cute.make_layout(self.stages), alignment=8).iterator
        done = cx.allocate(cutlass.Int64, cute.AddressSpace.smem,
                           cute.make_layout(1), alignment=8).iterator
        lifetime = cx.allocate(cutlass.Int64, cute.AddressSpace.smem,
                               cute.make_layout(1), alignment=8).iterator
        base = cx.allocate(Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4).iterator
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tid, _, _ = cute.arch.thread_idx()
        tile, _, head = cute.arch.block_idx()
        if warp == 0:
            with cute.arch.elect_one():
                for i in range(self.stages):
                    cute.arch.mbarrier_init(full + i, 2)
                    cute.arch.mbarrier_init(empty + i, 1)
                cute.arch.mbarrier_init(done, 1)
                cute.arch.mbarrier_init(lifetime, 160)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        amap = cx.get_cta_v_map_ab(a, mnk, mma, 'A')
        bmap = cx.get_cta_v_map_ab(b, mnk, mma, 'B')
        ga = cute.local_tile(a, (self.cta_m, self.cta_k), (tile, None, head))
        gb = cute.local_tile(b, (self.cta_n, self.cta_k), (0, None, head))
        acc_layout = cx.make_tmem_layout_acc(mma, (self.cta_m, self.cta_n), acc_stage=1)
        if warp == 0:
            for kt in cutlass.range(self.k_tiles, unroll=1):
                cute.arch.mbarrier_wait(empty + kt, 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        full + kt, cute.size_in_bytes(BFloat16, cute.slice_(sa.layout, (None, None, None, 0))))
                cx.tma_load(ga[None, None, kt], sa[None, None, None, kt], (full + kt).value,
                            cta_v_map=amap, tma_operation_type=cx.OperationTypeEnum.SM90_TMA_LOAD,
                            update_expect_tx=False)
            if cutlass.const_expr(K.PDL):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            for kt in cutlass.range(self.stages, unroll=1):
                cute.arch.mbarrier_wait(empty + kt, 0)
        elif warp == 1:
            if cutlass.const_expr(K.PDL):
                cute.arch.griddepcontrol_wait()
            for kt in cutlass.range(self.k_tiles, unroll=1):
                cute.arch.mbarrier_wait(empty + kt, 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        full + kt, cute.size_in_bytes(BFloat16, cute.slice_(sb.layout, (None, None, None, 0))))
                cx.tma_load(gb[None, None, kt], sb[None, None, None, kt], (full + kt).value,
                            cta_v_map=bmap, tma_operation_type=cx.OperationTypeEnum.SM90_TMA_LOAD,
                            update_expect_tx=False)
            for kt in cutlass.range(self.stages, unroll=1):
                cute.arch.mbarrier_wait(empty + kt, 0)
        elif warp == 2:
            cute.arch.alloc_tmem(256, base, is_two_cta=False)
            cute.arch.mbarrier_arrive(lifetime)
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
            ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, base)
            acc = cute.make_tensor(ptr, acc_layout)[None, None, None, 0]
            atom = cute.make_mma_atom(mma.op)
            for kt in cutlass.range(self.k_tiles, unroll=1):
                cute.arch.mbarrier_wait(full + kt, 0)
                for kb in range(self.cta_k // cute.size(mma.shape_mnk, mode=[2])):
                    atom.set(tc.Field.ACCUMULATE, kt != 0 if kb == 0 else True)
                    af = cute.append_ones(sa[None, None, kb, kt], up_to_rank=3)
                    bf = cute.append_ones(sb[None, None, kb, kt], up_to_rank=3)
                    cx.dot(atom, af, bf, acc)
                with cute.arch.elect_one():
                    tc.commit(empty + kt, None, tc.CtaGroup.ONE)
            with cute.arch.elect_one():
                tc.commit(done, None, tc.CtaGroup.ONE)
            cute.arch.mbarrier_arrive(lifetime)
            cute.arch.mbarrier_wait(lifetime, 1)
            cute.arch.dealloc_tmem(ptr, 256, is_two_cta=False)
        elif warp == 3:
            if cutlass.const_expr(K.PDL):
                cute.arch.griddepcontrol_wait()
            # Eight column tiles distribute nine RoPE rows: tile 0 owns 0,8.
            lane = cute.arch.lane_idx()
            for group in cutlass.range_constexpr((self.rows + self.blocks - 1) // self.blocks):
                row = tile + group * self.blocks
                if row < self.rows:
                    offset = row * self.b_row + head * self.b_head + self.K + lane * 2
                    x = query[offset].to(Float32)
                    y = query[offset + 1].to(Float32)
                    pos = positions[row].to(Int32)
                    c = cos_sin[pos * self.rope + lane]
                    s = cos_sin[pos * self.rope + self.rope // 2 + lane]
                    out = row * self.batch * self.row
                    packed[out + K.packed_act_index(head, self.n_out + lane * 2)] = (x * c - y * s).to(Float8E4M3FN)
                    packed[out + K.packed_act_index(head, self.n_out + lane * 2 + 1)] = (x * s + y * c).to(Float8E4M3FN)
        elif warp >= 4:
            etid = tid - 128
            cute.arch.mbarrier_arrive(lifetime)
            cute.arch.mbarrier_wait(lifetime, 0)
            ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, base)
            view = cute.make_tensor(ptr, acc_layout)[((None, None), 0, 0, 0)]
            shape = (self.cta_m, self.cta_n)
            load = bh.get_tmem_load_op(mnk, utils.LayoutEnum.COL_MAJOR,
                                      BFloat16, Float32, shape, False)
            copy = tc.make_tmem_copy(load, view)
            identity = cute.make_identity_tensor(shape)
            rl = cx.make_t2r_rmem_layout(copy, cute.flat_divide(identity, shape), etid)
            result = cx.allocate(Float32, cute.AddressSpace.rmem, rl, alignment=32)
            thr = copy.get_slice(etid)
            coords = thr.partition_D(identity)
            cute.arch.mbarrier_wait(done, 0)
            cx.partition_and_copy(thr, view, result)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.mbarrier_arrive(lifetime)
            for i in cutlass.range_constexpr(cute.size(result)):
                col, row = coords[i]
                if row < self.rows:
                    offset = row * self.batch * self.row + K.packed_act_index(head, tile * self.cta_m + col)
                    packed[offset] = result[i].to(BFloat16).to(Float32).to(Float8E4M3FN)
