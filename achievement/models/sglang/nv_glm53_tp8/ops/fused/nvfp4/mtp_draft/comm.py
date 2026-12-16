"""Inter-GPU communication of the draft step: symmetric buffers and the one-shot lamport seams.

Each TP seam (eh partials, attention partials, MoE partials) is a one-shot all-reduce over NVLink:

  * the producing GEMV's epilogue writes its finished BF16 output tile with ONE multimem.st (NVLS multicast) per
    16 bytes into slot[me] of every rank's seam buffer -- the switch replicates it to all eight GPUs;
  * the seam kernel polls its own copy of the eight slots: BF16 -0.0 (0x8000) is the "not yet written" sentinel
    (a writer turns -0.0 into +0.0, numerically identical), so the data is its own flag -- no barrier, no fence
    round trip; every rank sums the eight slots in rank order 0..7 in FP32, so all ranks get the same bits;
  * the reader puts the sentinel back after reading. A seam buffer is reused only by the same seam of the next
    call, which no rank can reach before every rank has passed the later seams of this call (each later seam
    needs every rank's contribution), so one buffer per seam suffices.

Seam arithmetic (FlashInfer's fused allreduce + residual + RMSNorm, the baseline's seams 0 and 1), reproduced
bit for bit including its reduction tree (8-CTA cluster x 96 threads x 8 elements, -use_fast_math):
    x = bf16(bf16(sum_r slot_r) + residual)           (bf16 add)
    rstd = rsqrt.approx.ftz(div.approx.ftz(sum(bf16(x * x)), H) + eps)
    pre = bf16((x * rstd) * w)                        (the next layer's normalized input)
The final seam (FlashInfer's fused_add_rmsnorm after SGLang's all-reduce):
    x = f32(bf16(sum_r slot_r)) + f32(residual);  out = bf16(x * rsqrt(sum(x * x) / H + eps) * w)
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

from . import ptx

H = 6144
SEAMS = 3
SEAM_ROWS = 8                      # max token rows
SLOT_BYTES = SEAM_ROWS * H * 2     # one rank's slot of one seam
SEAM_BYTES = 8 * SLOT_BYTES        # one seam (8 slots)
SENTINEL16 = -32768                # 0x8000
SEAM_THREADS = H // 8              # 768: thread t owns columns 8t .. 8t + 7


class Symm:
    """The symmetric (NVLS multicast) seam buffers of this rank."""

    def __init__(self, tp, device):
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm
        self.rank, self.world = tp.rank, tp.world
        group = dist.group.WORLD
        self.buf = symm.empty(SEAMS * SEAM_BYTES, dtype=torch.uint8, device=device)
        self.handle = symm.rendezvous(self.buf, group.group_name)
        assert self.handle.multicast_ptr != 0, 'NVLS multicast is required'
        self.mc = int(self.handle.multicast_ptr)
        self.local = int(self.buf.data_ptr())
        self.buf.view(torch.int16).fill_(SENTINEL16)
        torch.cuda.synchronize(device)
        dist.barrier(group=tp.group.cpu_group)

    def seam_local(self, s):
        return self.local + s * SEAM_BYTES

    def seam_mc_slot(self, s):
        """Multicast address of slot[me] of seam s (a producer's epilogue writes its rows there)."""
        return self.mc + s * SEAM_BYTES + self.rank * SLOT_BYTES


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
def block_sum_768(v: Float32, red: Int32) -> Float32:
    """Sum over the 768 threads (24 warps) of the block; every thread gets the same bits."""
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = tidx // 32
    v = ptx.warp_sum(v)
    if lane == 0:
        ptx.sts_f32(red + warp * 4, v)
    cute.arch.barrier()
    t = Float32(0.0)
    if lane < 24:
        t = ptx.lds_f32(red + lane * 4)
    return ptx.warp_sum(t)


class Seam:
    """One seam, one CTA per token row (768 threads, 8 columns each).
    final=False: x = bf16(bf16(sum) + res) (res optional) -> x [M, H] BF16, rstd [M] FP32 and the normalized
                 pre = bf16((x * rstd) * w) [M, H] BF16.
    final=True : out = bf16((f32(bf16(sum)) + f32(res)) * rstd * w) -> out [M, H] BF16."""

    PROBE = None

    def __init__(self, has_res: bool, final: bool, eps: float):
        self.has_res, self.final, self.eps = has_res, final, eps

    @cute.jit
    def __call__(self, dummy: cute.Tensor, slots: Int64, res: Int64, x: Int64, rstd: Int64, w: Int64, pre: Int64,
                 flag: Int64, M: Int32, stream):
        self.kernel(slots, res, x, rstd, w, pre, flag).launch(grid=[M, 1, 1], block=[SEAM_THREADS, 1, 1],
                                                                stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, slots: Int64, res: Int64, x: Int64, rstd: Int64, w: Int64, pre: Int64, flag: Int64):
        ptx.probe(self.PROBE, 0)
        tidx, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_array(Float32, 32, byte_alignment=16).toint()
        cute.arch.griddepcontrol_launch_dependents()
        off = Int64(m * H + tidx * 8) * 2
        rw = [Int32(0), Int32(0), Int32(0), Int32(0)]
        g0, g1, g2, g3 = ptx.ld_v4(w + Int64(tidx * 16))          # the norm weight (constant)
        gw = [g0, g1, g2, g3]
        # the slots are written by peers (no griddepcontrol needed for them); the residual is a previous grid's
        cute.arch.griddepcontrol_wait()
        ptx.probe(self.PROBE, 1)
        if flag != Int64(0):
            if (m == 0) & (tidx == 0):
                ptx.st_b32(flag, Int32(-1))        # re-arm a flag the previous grids consumed (MoeDown's meta[0])
        if cutlass.const_expr(self.has_res):
            r0, r1, r2, r3 = ptx.ld_v4_cg(res + off)
            rw = [r0, r1, r2, r3]
        acc = poll_sum8(slots, off)
        ptx.probe(self.PROBE, 2)
        sq = Float32(0.0)
        xs = []
        for e in cutlass.range_constexpr(4):
            lo = ptx.round_bf16(acc[2 * e])
            hi = ptx.round_bf16(acc[2 * e + 1])
            if cutlass.const_expr(self.has_res):
                lo = lo + ptx.bf16x2_lo(rw[e])
                hi = hi + ptx.bf16x2_hi(rw[e])
            if cutlass.const_expr(self.final):
                xs.append(lo)
                xs.append(hi)
                sq = sq + lo * lo
                sq = sq + hi * hi
            else:
                wv = ptx.pack_bf16x2(lo, hi)
                xs.append(wv)
                xl = ptx.bf16x2_lo(wv)
                xh = ptx.bf16x2_hi(wv)
                sq = sq + ptx.round_bf16(xl * xl)
                sq = sq + ptx.round_bf16(xh * xh)
        if cutlass.const_expr(self.final):
            tot = block_sum_768(sq, red)
            r = cute.math.rsqrt(tot / Float32(float(H)) + Float32(self.eps))
            o = []
            for e in cutlass.range_constexpr(4):
                o.append(ptx.pack_bf16x2((xs[2 * e] * r) * ptx.bf16x2_lo(gw[e]),
                                         (xs[2 * e + 1] * r) * ptx.bf16x2_hi(gw[e])))
            ptx.st_v4(x + off, o[0], o[1], o[2], o[3])
        else:
            ptx.st_v4(x + off, xs[0], xs[1], xs[2], xs[3])
            # FlashInfer's tree: warp butterflies, then per CTA j of its 8-CTA cluster (warps 3j..3j+2) the
            # 3-lane butterfly (w0 + w2) + w1, then the cluster's sequential sum over j
            lane = tidx % 32
            warp = tidx // 32
            for d in cutlass.range_constexpr(5):
                sq = sq + ptx.shfl_xor_f32(sq, Int32(16 >> d))
            if lane == 0:
                ptx.sts_f32(red + warp * 4, sq)
            cute.arch.barrier()
            # every thread evaluates the tree itself (broadcast reads): no second barrier
            ws = []
            for q in cutlass.range_constexpr(6):
                w0, w1, w2, w3 = ptx.lds_v4_f32(red + q * 16)
                ws += [w0, w1, w2, w3]
            full = Float32(0.0)
            for j in cutlass.range_constexpr(8):
                full = full + ((ws[3 * j] + ws[3 * j + 2]) + ws[3 * j + 1])
            mean = cute.arch.inline_ptx("div.approx.ftz.f32 {$w0}, {$r0}, 0f45C00000;", write_only_types=[Float32],
                                        read_only_args=[full])          # / 6144.0
            r = cute.arch.inline_ptx("rsqrt.approx.ftz.f32 {$w0}, {$r0};", write_only_types=[Float32],
                                     read_only_args=[mean + Float32(self.eps)])
            if tidx == 0:
                ptx.st_f32(rstd + Int64(m) * 4, r)
            o = []
            for e in cutlass.range_constexpr(4):
                o.append(ptx.pack_bf16x2((ptx.bf16x2_lo(xs[e]) * r) * ptx.bf16x2_lo(gw[e]),
                                         (ptx.bf16x2_hi(xs[e]) * r) * ptx.bf16x2_hi(gw[e])))
            ptx.st_v4(pre + off, o[0], o[1], o[2], o[3])
        ptx.probe(self.PROBE, 3)
