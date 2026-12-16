"""Default-off sparse QK / online softmax / PV fusion (TUNE fattn).

One CTA retains the reference's two consecutive 128-slot tiles in shared
memory. All eight heads reuse that one KV gather for both matrix products.
The second kernel merges the eight reference CTA partials in fixed order.
No sorting, persistent input cache, or weight precision change is involved.
"""
from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32

from . import kernels as K


class FusedSparseAttention:
    def __init__(self, M: int, H: int, topk: int, cap: int, scale: float):
        # This experiment is restricted to the long-context grid geometry.
        assert M in (6, 9) and H == 8 and topk == 2048 and cap >= topk
        self.M, self.H, self.topk, self.cap, self.scale = M, H, topk, cap, scale
        self.ctas, self.slots, self.row, self.latent = 8, 256, 576, 512
        self.threads = 512
        # KV words, logits, packed probabilities, and tile-0 rescale factors.
        self.smem_bytes = 256 * 576 + 8 * 256 * 4 + 8 * 256 + 8 * 4

    @cute.jit
    def __call__(self, Q: cute.Tensor, KV: cute.Tensor, sel: cute.Tensor,
                 pos: cute.Tensor, partial: cute.Tensor, stats: cute.Tensor, stream):
        tm = cute.make_tiled_mma(K._fp8_mma_op())
        self.kernel(Q, KV, sel, pos, partial, stats, tm).launch(
            grid=[self.M * self.ctas, 1, 1], block=[self.threads, 1, 1],
            smem=self.smem_bytes, stream=stream, use_pdl=K.PDL)

    @cute.kernel
    def kernel(self, Q: cute.Tensor, KV: cute.Tensor, sel: cute.Tensor,
               pos: cute.Tensor, partial: cute.Tensor, stats: cute.Tensor,
               tm: cute.TiledMma):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        m, group = b // self.ctas, b % self.ctas
        count = pos[m].to(Int32) + 1
        count = count if count < self.topk else Int32(self.topk)
        smem = cutlass.utils.SmemAllocator()
        keys = smem.allocate_tensor(Int32, cute.make_layout((256 * 144,)), byte_alignment=16)
        logits = smem.allocate_tensor(Float32, cute.make_layout((8 * 256,)), byte_alignment=16)
        probs = smem.allocate_tensor(Float8E4M3FN, cute.make_layout((8 * 256,)), byte_alignment=16)
        alpha = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)

        # Two threads own one full KV row. The existing kc wait-then-trigger
        # fence makes latent_norms2's KV writes visible before these loads.
        slot = t // 2
        token = sel[m * self.topk + group * 256 + slot]
        active = (group * 256 + slot < count) & (token >= 0) & (token < self.cap)
        token = token if active else Int32(0)
        atom = cute.make_copy_atom(
            K.cpasync.CopyG2SOp(cache_mode=K.cpasync.LoadCacheMode.GLOBAL),
            Int32, num_bits_per_copy=128)
        for batch in cutlass.range_constexpr(3):
            for i in cutlass.range_constexpr(6):
                word = (t % 2) * 72 + (batch * 6 + i) * 4
                src = cute.make_tensor((KV.iterator + token * 144 + word).align(16), cute.make_layout((4,)))
                dst = cute.make_tensor((keys.iterator + slot * 144 + word).align(16), cute.make_layout((4,)))
                cute.copy(atom, src, dst)
            cute.arch.cp_async_commit_group()
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()  # the packed query is the immediate producer's output
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        # Sixteen warps each own sixteen slots and all eight query heads.
        # Q uses exactly the established kc packed-B layout.
        thr = tm.get_slice(lane)
        r0, r1, k0, k1 = K._lane_rows(thr)
        ids = thr.partition_C(cute.make_identity_tensor((16, 8)))
        c00, c11 = ids[((0, 0), 0, 0)], ids[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        j0, j1 = warp * 16 + r0, warp * 16 + r1
        rc = tm.make_fragment_C(thr.partition_C(cute.make_tensor(partial.iterator, cute.make_layout((16, 8)))))
        rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Q.iterator, cute.make_layout((8, 32)))))
        ra32 = cute.make_rmem_tensor((4,), Int32)
        ra = cute.make_tensor(cute.recast_ptr(ra32.iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
        rc.fill(0.0)
        for kb in cutlass.range_constexpr(18):
            ra32[0] = keys[j0 * 144 + kb * 8 + (k0 >> 2)]
            ra32[1] = keys[j1 * 144 + kb * 8 + (k0 >> 2)]
            ra32[2] = keys[j0 * 144 + kb * 8 + (k1 >> 2)]
            ra32[3] = keys[j1 * 144 + kb * 8 + (k1 >> 2)]
            src = cute.make_tensor((Q.iterator + ((m * 18 + kb) * 32 + lane) * 8).align(8),
                                   cute.make_layout(((4, 2), 1, 1)))
            cute.autovec_copy(src, rb)
            cute.gemm(tm, rc, ra, rb, rc)
        logits[h0 * 256 + j0] = rc[((0, 0), 0, 0)] * Float32(self.scale)
        logits[h1 * 256 + j0] = rc[((1, 0), 0, 0)] * Float32(self.scale)
        logits[h0 * 256 + j1] = rc[((0, 1), 0, 0)] * Float32(self.scale)
        logits[h1 * 256 + j1] = rc[((1, 1), 0, 0)] * Float32(self.scale)
        cute.arch.barrier()

        # One warp per head computes the reference's online softmax exactly
        # once per 128-slot tile. Tile 1 uses max(max(tile 0), max(tile 1))
        # BEFORE FP8 rounding; it is not independently normalized.
        if warp < 8:
            h = warp
            neg = Float32(-3.0e38)
            running_max = neg
            running_sum = Float32(0.0)
            for tile in cutlass.range_constexpr(2):
                xs, oks = [], []
                xmax = neg
                for i in cutlass.range_constexpr(4):
                    j = tile * 128 + lane + i * 32
                    s = sel[m * self.topk + group * 256 + j]
                    ok = (s >= 0) & (group * 256 + j < count)
                    x = logits[h * 256 + j]
                    x = x if ok else neg
                    xs.append(x)
                    oks.append(ok)
                    xmax = x if x > xmax else xmax
                tile_max = cute.arch.warp_redux_sync(xmax, 'fmax')
                new_max = tile_max if tile_max > running_max else running_max
                rescale = cute.math.exp(running_max - new_max)
                subtotal = Float32(0.0)
                for i in cutlass.range_constexpr(4):
                    j = tile * 128 + lane + i * 32
                    e = cute.math.exp(xs[i] - new_max)
                    e = e if oks[i] else Float32(0.0)
                    subtotal = subtotal + e
                    probs[K.packed_act_index(h, j)] = (e * Float32(K.FP8_MAX)).to(Float8E4M3FN)
                total = cute.arch.warp_reduction(subtotal, operator.add) * Float32(K.FP8_MAX)
                running_sum = running_sum * rescale + total
                running_max = new_max
                if cutlass.const_expr(tile == 1):
                    if lane == 0:
                        alpha[h] = rescale
            if lane == 0:
                stats[(b * 8 + h) * 2] = running_max
                stats[(b * 8 + h) * 2 + 1] = running_sum
        cute.arch.barrier()

        # Each warp owns two 16-column output tiles. ldmatrix transposes the
        # SAME shared KV bytes into the established FP8 PV A fragments.
        for dtile in cutlass.range_constexpr(2):
            dt = warp + dtile * 16
            accum = []
            for tile in cutlass.range_constexpr(2):
                pv = tm.make_fragment_C(thr.partition_C(cute.make_tensor(partial.iterator, cute.make_layout((16, 8)))))
                pv.fill(0.0)
                for kk in cutlass.range_constexpr(4):
                    kb = tile * 4 + kk
                    address = (keys.iterator + (kb * 32 + lane) * 144 + dt * 4).toint()
                    w0, w1, w2, w3 = cute.arch.inline_ptx(
                        K.LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32],
                        read_only_args=[address])
                    ra32[0], ra32[1], ra32[2], ra32[3] = w0, w1, w2, w3
                    src = cute.make_tensor((probs.iterator + (kb * 32 + lane) * 8).align(8),
                                           cute.make_layout(((4, 2), 1, 1)))
                    cute.autovec_copy(src, rb)
                    cute.gemm(tm, pv, ra, rb, pv)
                accum.append(pv)
            for a in cutlass.range_constexpr(2):
                for bb in cutlass.range_constexpr(2):
                    h = h0 if a == 0 else h1
                    d = dt * 16 + (r0 if bb == 0 else r1)
                    val = accum[0][((a, bb), 0, 0)] * alpha[h] + accum[1][((a, bb), 0, 0)]
                    partial[(b * 8 + h) * 512 + d] = val


class MergeSparseAttention:
    def __init__(self, M: int):
        self.M = M

    @cute.jit
    def __call__(self, partial: cute.Tensor, stats: cute.Tensor, out: cute.Tensor, stream):
        self.kernel(partial, stats, out).launch(
            grid=[self.M * 8, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=K.PDL)

    @cute.kernel
    def kernel(self, partial: cute.Tensor, stats: cute.Tensor, out: cute.Tensor):
        K.pdl_start_tf(True)
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        m, h = b // 8, b % 8
        mx = stats[((m * 8 + lane) * 8 + h) * 2] if lane < 8 else Float32(-3.0e38)
        maximum = cute.arch.warp_redux_sync(mx, 'fmax')
        weights = []
        denominator = Float32(0.0)
        for group in cutlass.range_constexpr(8):
            at = ((m * 8 + group) * 8 + h) * 2
            weight = cute.math.exp(stats[at] - maximum)
            weights.append(weight)
            denominator = denominator + stats[at + 1] * weight
        for i in cutlass.range_constexpr(4):
            d = t + i * 128
            value = Float32(0.0)
            for group in cutlass.range_constexpr(8):
                value = value + partial[((m * 8 + group) * 8 + h) * 512 + d] * weights[group]
            out[b * 512 + d] = (value / denominator).to(BFloat16)
