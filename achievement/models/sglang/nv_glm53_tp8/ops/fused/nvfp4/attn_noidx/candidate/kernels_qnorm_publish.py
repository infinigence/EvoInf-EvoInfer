"""Final-region norm arithmetic shared by qnorm and its publication witness."""
import operator

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32
from cutlass.cute import experimental as cx
from .kernels_splitk_cta import cta_arrive, cta_rearm


class LatentRegionNorm:
    def __init__(self, rows, eps):
        self.rows, self.eps = rows, eps

    @cute.jit
    def finish(self, region: Int32, tid: Int32, u: cute.Tensor, nw: cute.Tensor,
               cos_sin: cute.Tensor, pos: cute.Tensor, invq: cute.Tensor,
               kv8: cute.Tensor, sums: cute.Tensor):
        lane, warp = tid % 32, tid // 32
        if region == 0:
            # Emulate LatentNorms2W's 16 warp sums without reassociation:
            # one four-element serial sum per lane, one warp sum per group.
            # Every (row, virtual warp) shared slot has exactly one writer.
            for m in cutlass.range_constexpr(self.rows):
                for j in cutlass.range_constexpr(4):
                    group = warp * 4 + j
                    k0 = group * 128 + lane * 4
                    xv = cute.make_rmem_tensor((4,), BFloat16)
                    cute.autovec_copy(cute.make_tensor(
                        (u.iterator + m * 2624 + k0).align(8), cute.make_layout(4)), xv)
                    sq = Float32(0.0)
                    for c in cutlass.range_constexpr(4):
                        v = xv[c].to(Float32)
                        sq = sq + v * v
                    wsum = cute.arch.warp_reduction(sq, operator.add)
                    if lane == 0:
                        sums[m * 16 + group] = wsum
            cute.arch.barrier(barrier_id=1, number_of_threads=128)
            for m in cutlass.range_constexpr(self.rows):
                part = Float32(0.0)
                if lane < 16:
                    part = sums[m * 16 + lane]
                total = cute.arch.warp_reduction(part, operator.add)
                if tid == 0:
                    invq[m] = cute.math.rsqrt(total / Float32(2048.0) + Float32(self.eps))
        else:
            # Original key reduction has four nonzero warp sums and twelve
            # zero warp sums. Keep that exact 16-entry second reduction.
            for m in cutlass.range_constexpr(self.rows):
                c0 = 2048 + tid * 4
                xv = cute.make_rmem_tensor((4,), BFloat16)
                cute.autovec_copy(cute.make_tensor(
                    (u.iterator + m * 2624 + c0).align(8), cute.make_layout(4)), xv)
                sq = Float32(0.0)
                for c in cutlass.range_constexpr(4):
                    v = xv[c].to(Float32)
                    sq = sq + v * v
                wsum = cute.arch.warp_reduction(sq, operator.add)
                if lane == 0:
                    sums[m * 16 + warp] = wsum
                if tid >= 4 and tid < 16:
                    sums[m * 16 + tid] = Float32(0.0)
            cute.arch.barrier(barrier_id=1, number_of_threads=128)
            for m in cutlass.range_constexpr(self.rows):
                part = Float32(0.0)
                if lane < 16:
                    part = sums[m * 16 + lane]
                total = cute.arch.warp_reduction(part, operator.add)
                r = cute.math.rsqrt(total / Float32(512.0) + Float32(self.eps))
                p = pos[m].to(Int32)
                c0 = 2048 + tid * 4
                xv = cute.make_rmem_tensor((4,), BFloat16)
                nv = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor(
                    (u.iterator + m * 2624 + c0).align(8), cute.make_layout(4)), xv)
                cute.autovec_copy(cute.make_tensor(
                    (nw.iterator + c0).align(16), cute.make_layout(4)), nv)
                for c in cutlass.range_constexpr(4):
                    y = ((xv[c].to(Float32) * r) * nv[c]).to(BFloat16).to(Float32)
                    kv8[p * 576 + tid * 4 + c] = y.to(Float8E4M3FN)
                if tid < 64:
                    i0 = m * 2624 + 2560 + tid
                    x0 = u[i0].to(Float32)
                    other = u[i0 ^ 1].to(Float32)
                    j = tid >> 1
                    cosv = cos_sin[p * 64 + j]
                    sinv = cos_sin[p * 64 + 32 + j]
                    rot = (x0 * cosv - other * sinv) if (tid & 1) == 0 else (other * sinv + x0 * cosv)
                    kv8[p * 576 + 512 + tid] = rot.to(Float8E4M3FN)


class QNormPublicationWitness:
    """Two-level publication with the operator's exact norm helper.

    Input partials are FP32, output u is rounded to BF16 before publication.
    Count/owner instrumentation is witness-only. Delays are bounded local
    waits; no CTA spins for progress from another CTA.
    """
    def __init__(self, rows, eps=1e-5, delayed_split=-1, delayed_tile=-1):
        self.rows, self.delayed_split, self.delayed_tile = rows, delayed_split, delayed_tile
        self.norm = LatentRegionNorm(rows, eps)

    @cute.experimental.jit
    def __call__(self, source: cute.Tensor, part: cute.Tensor, sem: cute.Tensor,
                 u: cute.Tensor, nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
                 invq: cute.Tensor, kv8: cute.Tensor, counts: cute.Tensor,
                 owners: cute.Tensor, stream):
        self.kernel(source, part, sem, u, nw, cos_sin, pos, invq, kv8, counts, owners).launch(
            grid=(41, 3, 1), block=(256, 1, 1), smem=4096, stream=stream)

    @cute.experimental.kernel
    def kernel(self, source: cute.Tensor, part: cute.Tensor, sem: cute.Tensor,
               u: cute.Tensor, nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
               invq: cute.Tensor, kv8: cute.Tensor, counts: cute.Tensor, owners: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        tile, split, _ = cute.arch.block_idx()
        vote = cx.allocate(Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4)
        region_vote = cx.allocate(Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4)
        sums = cx.allocate(Float32, cute.AddressSpace.smem, cute.make_layout(self.rows * 16), alignment=16)
        if tid >= 128:
            epi = tid - 128
            if cutlass.const_expr(self.delayed_split >= 0):
                if split == self.delayed_split:
                    start = cute.arch.globaltimer()
                    now = cute.arch.globaltimer()
                    while now - start < (epi // 32 + 1) * 5000:
                        now = cute.arch.globaltimer()
            for i in cutlass.range_constexpr((self.rows * 64 + 127) // 128):
                j = epi + i * 128
                if j < self.rows * 64:
                    off = (tile * 3 + split) * self.rows * 64 + j
                    part[off] = source[off]
            old = cta_arrive(sem, tile, epi, vote)
            if old == 2:
                for i in cutlass.range_constexpr((self.rows * 64 + 127) // 128):
                    j = (epi + 17) % 128 + i * 128
                    if j < self.rows * 64:
                        off = tile * 3 * self.rows * 64 + j
                        value = (part[off] + part[off + self.rows * 64]) + part[off + 2 * self.rows * 64]
                        row, col = j // 64, j % 64
                        u[row * 2624 + tile * 64 + col] = value.to(BFloat16)
                cta_rearm(sem, tile, epi)
                if cutlass.const_expr(self.delayed_tile >= 0):
                    if tile == self.delayed_tile:
                        start = cute.arch.globaltimer()
                        now = cute.arch.globaltimer()
                        while now - start < (epi // 32 + 1) * 5000:
                            now = cute.arch.globaltimer()
                region = Int32(0) if tile < 32 else Int32(1)
                participants = Int32(32) if tile < 32 else Int32(9)
                arrived = cta_arrive(sem, Int32(41) + region, epi, region_vote)
                if arrived == participants - 1:
                    self.norm.finish(region, epi, u, nw, cos_sin, pos, invq, kv8, sums)
                    if epi == 0:
                        cute.arch.atomic_add(counts.iterator + region, Int32(1), sem="relaxed", scope="gpu")
                        owners[region] = tile * 3 + split
                    cta_rearm(sem, Int32(41) + region, epi)
