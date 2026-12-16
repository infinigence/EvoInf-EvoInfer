"""TP8 seams of the MTP chain step: symmetric NVLS buffers and one-shot lamport seam kernels (M <= 32 rows).

  GatherSeam  seam 0 (EH): this rank's 768 residual columns (the column-split eh_proj, FP32 red sums) are rounded to
              BF16 and multicast into every rank's [M, 6144] gather buffer; then x0 = the gathered row and
              pre0 = rmsnorm(x0) * norm_in (FlashInfer RMSNorm order). Re-zeroes the FP32 sums.
  ReduceSeam  seams 1 / 2: this rank's BF16 partial row (or an FP32 accumulator rounded to BF16) is multicast into
              slot[rank] of every rank's seam buffer, the eight slots are summed and
                final=False: x = bf16(bf16(sum) + res); pre = bf16((x * rstd) * w), FlashInfer allreduce_fusion's
                             reduction tree for rstd (post-attention seam)
                final=True : out = bf16((f32(bf16(sum)) + f32(res)) * rstd * w) (all_reduce + fused_add_rmsnorm)
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

from . import ptx

H = 6144
SEAM_ROWS = 32                     # max token rows
SLOT_BYTES = SEAM_ROWS * H * 2     # one rank's slot of one reduce seam (and the whole gather buffer)
SEAM_BYTES = 8 * SLOT_BYTES        # one reduce seam (8 slots)
SENTINEL16 = -32768                # 0x8000
SEAM_THREADS = H // 8              # 768: thread t owns columns 8t .. 8t + 7
EH_COLS = H // 8                   # 768 residual columns per rank


class Symm:
    """The symmetric (NVLS multicast) seam buffers of this rank: [gather | reduce seam 1 | reduce seam 2]."""

    def __init__(self, tp, device):
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm
        self.rank, self.world = tp.rank, tp.world
        group = dist.group.WORLD
        total = SLOT_BYTES + 2 * SEAM_BYTES
        self.buf = symm.empty(total, dtype=torch.uint8, device=device)
        self.handle = symm.rendezvous(self.buf, group.group_name)
        assert self.handle.multicast_ptr != 0, 'NVLS multicast is required'
        self.mc = int(self.handle.multicast_ptr)
        self.local = int(self.buf.data_ptr())
        self.buf.view(torch.int16).fill_(SENTINEL16)
        torch.cuda.synchronize(device)
        dist.barrier(group=tp.group.cpu_group)

    def gather_local(self):
        return self.local

    def gather_mc(self):
        return self.mc

    def seam_local(self, s):
        """Local base of reduce seam s (1 or 2)."""
        return self.local + SLOT_BYTES + (s - 1) * SEAM_BYTES

    def seam_mc_slot(self, s):
        """Multicast address of slot[me] of reduce seam s (1 or 2)."""
        return self.mc + SLOT_BYTES + (s - 1) * SEAM_BYTES + self.rank * SLOT_BYTES


@cute.jit
def poll_sum8(slots: Int64, off: Int64):
    """Wait until the 16 bytes at `off` of all eight slots are written, put the sentinel back, return the eight
    FP32 sums (rank order 0..7) of the eight BF16 columns."""
    vals = []
    for r in cutlass.range_constexpr(8):
        w0, w1, w2, w3 = ptx.ld_v4_sys(slots + Int64(r * SLOT_BYTES) + off)
        vals.append([w0, w1, w2, w3])
    bad = Int32(0)
    for r in cutlass.range_constexpr(8):
        for e in cutlass.range_constexpr(4):
            bad = bad | ptx.has_neg_zero_bf16x2(vals[r][e])
    while bad != 0:
        bad = Int32(0)
        for r in cutlass.range_constexpr(8):
            w0, w1, w2, w3 = ptx.ld_v4_sys(slots + Int64(r * SLOT_BYTES) + off)
            vals[r] = [w0, w1, w2, w3]
        for r in cutlass.range_constexpr(8):
            for e in cutlass.range_constexpr(4):
                bad = bad | ptx.has_neg_zero_bf16x2(vals[r][e])
    acc = []
    for e in cutlass.range_constexpr(8):
        acc.append(Float32(0.0))
    for r in cutlass.range_constexpr(8):
        for e in cutlass.range_constexpr(4):
            acc[2 * e] = acc[2 * e] + ptx.bf16x2_lo(vals[r][e])
            acc[2 * e + 1] = acc[2 * e + 1] + ptx.bf16x2_hi(vals[r][e])
    S = Int32(ptx.SENTINEL_W)
    for r in cutlass.range_constexpr(8):
        ptx.st_v4(slots + Int64(r * SLOT_BYTES) + off, S, S, S, S)
    return acc


@cute.jit
def poll_one(a: Int64):
    """Wait until the 16 bytes at `a` (one gather column group) are written; return the four words, put the
    sentinel back."""
    w0, w1, w2, w3 = ptx.ld_v4_sys(a)
    bad = ptx.has_neg_zero_bf16x2(w0) | ptx.has_neg_zero_bf16x2(w1) | ptx.has_neg_zero_bf16x2(w2) | \
        ptx.has_neg_zero_bf16x2(w3)
    while bad != 0:
        w0, w1, w2, w3 = ptx.ld_v4_sys(a)
        bad = ptx.has_neg_zero_bf16x2(w0) | ptx.has_neg_zero_bf16x2(w1) | ptx.has_neg_zero_bf16x2(w2) | \
            ptx.has_neg_zero_bf16x2(w3)
    S = Int32(ptx.SENTINEL_W)
    ptx.st_v4(a, S, S, S, S)
    return w0, w1, w2, w3


@cute.jit
def fma_f32(a: Float32, b: Float32, c: Float32) -> Float32:
    return cute.arch.inline_ptx("fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};", write_only_types=[Float32],
                                read_only_args=[a, b, c])


@cute.jit
def flashinfer_rms_768(xs, red: Int32, eps: float) -> Float32:
    """FlashInfer RMSNormKernel's rstd for d = 6144, 768 threads x 8 values: per thread an FMA sum of squares, warp
    butterflies 16..1, then warp 0 sums the 24 warp totals by butterflies; rsqrt.approx.ftz(mean + eps)."""
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = tidx // 32
    s = xs[0] * xs[0]
    for e in cutlass.range_constexpr(1, 8):
        s = fma_f32(xs[e], xs[e], s)
    for d in cutlass.range_constexpr(5):
        s = s + ptx.shfl_xor_f32(s, Int32(16 >> d))
    if lane == 0:
        ptx.sts_f32(red + warp * 4, s)
    cute.arch.barrier()
    t = Float32(0.0)
    if lane < 24:
        t = ptx.lds_f32(red + lane * 4)
    for d in cutlass.range_constexpr(5):
        t = t + ptx.shfl_xor_f32(t, Int32(16 >> d))
    mean = cute.arch.inline_ptx("div.approx.ftz.f32 {$w0}, {$r0}, 0f45C00000;", write_only_types=[Float32],
                                read_only_args=[t])          # / 6144.0
    return cute.arch.inline_ptx("rsqrt.approx.ftz.f32 {$w0}, {$r0};", write_only_types=[Float32],
                                read_only_args=[mean + Float32(eps)])


class GatherSeam:
    """Seam 0, one CTA per token row (768 threads). Threads t < 96 push this rank's 768 columns (FP32 sums at
    `acc` [M, 768], zeroed after reading) as BF16 into the gather buffer; every thread then waits for its 8 columns,
    stores x0 = the gathered row and pre0 = bf16((x * rstd) * norm_in)."""

    def __init__(self, eps: float):
        self.eps = eps

    @cute.jit
    def __call__(self, dummy: cute.Tensor, acc: Int64, gmc: Int64, glocal: Int64, x: Int64, w: Int64, pre: Int64,
                 col0: Int32, M: Int32, stream):
        self.kernel(acc, gmc, glocal, x, w, pre, col0).launch(grid=[M, 1, 1], block=[SEAM_THREADS, 1, 1],
                                                              stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, acc: Int64, gmc: Int64, glocal: Int64, x: Int64, w: Int64, pre: Int64, col0: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_array(Float32, 32, byte_alignment=16).toint()
        g0, g1, g2, g3 = ptx.ld_v4(w + Int64(tidx * 16))          # the norm weight (constant)
        gw = [g0, g1, g2, g3]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if tidx < EH_COLS // 8:
            src = acc + Int64(m * EH_COLS + tidx * 8) * 4
            a0, a1, a2, a3 = ptx.ld_v4_f32_cg(src)
            a4, a5, a6, a7 = ptx.ld_v4_f32_cg(src + 16)
            zi = Int32(0)
            ptx.st_v4(src, zi, zi, zi, zi)                    # re-zero the split-K sums (integer zero: no FP
            ptx.st_v4(src + 16, zi, zi, zi, zi)               # immediates in inline PTX)
            ptx.mc_st_v4(gmc + Int64(m * H + col0 + tidx * 8) * 2,
                         ptx.no_neg_zero_bf16x2(ptx.pack_bf16x2(a0, a1)),
                         ptx.no_neg_zero_bf16x2(ptx.pack_bf16x2(a2, a3)),
                         ptx.no_neg_zero_bf16x2(ptx.pack_bf16x2(a4, a5)),
                         ptx.no_neg_zero_bf16x2(ptx.pack_bf16x2(a6, a7)))
        off = Int64(m * H + tidx * 8) * 2
        w0, w1, w2, w3 = poll_one(glocal + off)
        ws = [w0, w1, w2, w3]
        ptx.st_v4(x + off, w0, w1, w2, w3)
        xs = []
        for e in cutlass.range_constexpr(4):
            xs.append(ptx.bf16x2_lo(ws[e]))
            xs.append(ptx.bf16x2_hi(ws[e]))
        r = flashinfer_rms_768(xs, red, self.eps)
        o = []
        for e in cutlass.range_constexpr(4):
            o.append(ptx.pack_bf16x2((xs[2 * e] * r) * ptx.bf16x2_lo(gw[e]),
                                     (xs[2 * e + 1] * r) * ptx.bf16x2_hi(gw[e])))
        ptx.st_v4(pre + off, o[0], o[1], o[2], o[3])


class ReduceSeam:
    """Seams 1 / 2, one CTA per token row (768 threads, 8 columns each). The CTA first pushes this rank's row of
    the partial (`src`: BF16 [M, H], or FP32 [M, H] when src_f32 -- then rounded to BF16 and re-zeroed) into its slot
    on every rank, then polls the eight slots of its own copy (see the module docstring for the arithmetic)."""

    def __init__(self, final: bool, eps: float, src_f32: bool):
        self.final, self.eps, self.src_f32 = final, eps, src_f32

    @cute.jit
    def __call__(self, dummy: cute.Tensor, src: Int64, mc_slot: Int64, slots: Int64, res: Int64, x: Int64,
                 w: Int64, pre: Int64, M: Int32, stream):
        self.kernel(src, mc_slot, slots, res, x, w, pre).launch(grid=[M, 1, 1], block=[SEAM_THREADS, 1, 1],
                                                                 stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, src: Int64, mc_slot: Int64, slots: Int64, res: Int64, x: Int64, w: Int64, pre: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_array(Float32, 32, byte_alignment=16).toint()
        g0, g1, g2, g3 = ptx.ld_v4(w + Int64(tidx * 16))          # the norm weight (constant)
        gw = [g0, g1, g2, g3]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        off = Int64(m * H + tidx * 8) * 2
        # ---- push this rank's partial row
        pw = []
        if cutlass.const_expr(self.src_f32):
            sa = src + Int64(m * H + tidx * 8) * 4
            a0, a1, a2, a3 = ptx.ld_v4_f32_cg(sa)
            a4, a5, a6, a7 = ptx.ld_v4_f32_cg(sa + 16)
            zi = Int32(0)
            ptx.st_v4(sa, zi, zi, zi, zi)
            ptx.st_v4(sa + 16, zi, zi, zi, zi)
            pw = [ptx.pack_bf16x2(a0, a1), ptx.pack_bf16x2(a2, a3), ptx.pack_bf16x2(a4, a5),
                  ptx.pack_bf16x2(a6, a7)]
        else:
            p0, p1, p2, p3 = ptx.ld_v4_cg(src + off)
            pw = [p0, p1, p2, p3]
        ptx.mc_st_v4(mc_slot + off, ptx.no_neg_zero_bf16x2(pw[0]), ptx.no_neg_zero_bf16x2(pw[1]),
                     ptx.no_neg_zero_bf16x2(pw[2]), ptx.no_neg_zero_bf16x2(pw[3]))
        r0, r1, r2, r3 = ptx.ld_v4_cg(res + off)
        rw = [r0, r1, r2, r3]
        acc = poll_sum8(slots, off)
        sq = Float32(0.0)
        xs = []
        for e in cutlass.range_constexpr(4):
            lo = ptx.round_bf16(acc[2 * e]) + ptx.bf16x2_lo(rw[e])
            hi = ptx.round_bf16(acc[2 * e + 1]) + ptx.bf16x2_hi(rw[e])
            if cutlass.const_expr(self.final):
                xs.append(lo)
                xs.append(hi)
            else:
                xs.append(ptx.pack_bf16x2(lo, hi))
        if cutlass.const_expr(self.final):
            r = flashinfer_rms_768(xs, red, self.eps)
            o = []
            for e in cutlass.range_constexpr(4):
                o.append(ptx.pack_bf16x2((xs[2 * e] * r) * ptx.bf16x2_lo(gw[e]),
                                         (xs[2 * e + 1] * r) * ptx.bf16x2_hi(gw[e])))
            ptx.st_v4(x + off, o[0], o[1], o[2], o[3])
        else:
            ptx.st_v4(x + off, xs[0], xs[1], xs[2], xs[3])
            for e in cutlass.range_constexpr(4):
                xl = ptx.bf16x2_lo(xs[e])
                xh = ptx.bf16x2_hi(xs[e])
                sq = sq + ptx.round_bf16(xl * xl)
                sq = sq + ptx.round_bf16(xh * xh)
            # FlashInfer's allreduce_fusion tree: warp butterflies, then per CTA j of its 8-CTA cluster (warps
            # 3j..3j+2) the 3-lane butterfly (w0 + w2) + w1, then the cluster's sequential sum over j
            lane = tidx % 32
            warp = tidx // 32
            for d in cutlass.range_constexpr(5):
                sq = sq + ptx.shfl_xor_f32(sq, Int32(16 >> d))
            if lane == 0:
                ptx.sts_f32(red + warp * 4, sq)
            cute.arch.barrier()
            ws = []
            for q in cutlass.range_constexpr(6):
                v0, v1, v2, v3 = ptx.lds_v4_f32(red + q * 16)
                ws += [v0, v1, v2, v3]
            full = Float32(0.0)
            for j in cutlass.range_constexpr(8):
                full = full + ((ws[3 * j] + ws[3 * j + 2]) + ws[3 * j + 1])
            mean = cute.arch.inline_ptx("div.approx.ftz.f32 {$w0}, {$r0}, 0f45C00000;", write_only_types=[Float32],
                                        read_only_args=[full])          # / 6144.0
            r = cute.arch.inline_ptx("rsqrt.approx.ftz.f32 {$w0}, {$r0};", write_only_types=[Float32],
                                     read_only_args=[mean + Float32(self.eps)])
            o = []
            for e in cutlass.range_constexpr(4):
                o.append(ptx.pack_bf16x2((ptx.bf16x2_lo(xs[e]) * r) * ptx.bf16x2_lo(gw[e]),
                                         (ptx.bf16x2_hi(xs[e]) * r) * ptx.bf16x2_hi(gw[e])))
            ptx.st_v4(pre + off, o[0], o[1], o[2], o[3])
