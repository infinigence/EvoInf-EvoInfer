"""The draft step's three TP8 seams as one-shot NVLS multicast Lamport exchanges (one CTA of 768 threads per row,
thread t owns the 16-byte chunk of columns 8t .. 8t + 7).

Protocol (mtp_draft/comm.py, idx_layer/allreduce_norm.py): every rank's symmetric buffer holds a slot per source rank
(the gather has one row of columns instead); a producer writes its chunk with ONE multimem.st (the switch replicates it
to all eight GPUs); BF16 -0.0 (0x8000) is the "not yet written" sentinel (writers turn -0.0 into +0.0), so the data
is its own flag; a reader polls its LOCAL copy, sums the slots in rank order 0..7 in FP32 (every rank gets the same
bits) and puts the sentinel back. A rank never reads its own slot (its own chunk is in registers), so its own
multicast copy is never refilled. Reuse across calls: rank j writes my buffer of seam X at call k + 1 only after it
passed a later seam of call k that needs my contribution, which I issue after my seam X of call k (refills included)
completed -- the three seams alternate gather -> reduce -> final -> gather ...

  gather  (EH):            x0 = the eight ranks' 768-column EH slices (the input RMSNorm is finorm.RMSNormKernel)
  reduce  (post-attention): FlashInfer's MNNVL allreduce_fusion (kARResidualRMSNorm) bit for bit:
                           x1 = bf16(bf16(sum_r attended_r) + x0), normed = RMSNorm(x1) * norm_post, with
                           M <= 10: the one-shot kernel's arithmetic (bf16 squares, (x * r) * g), M >= 11: the two-shot
                           + rmsNormLamport arithmetic (fp32 squares, (g * x) * r); the squares' reduction tree is the
                           (cluster, block) grid FlashInfer's adjustGridConfig picks for M (see TREES)
  final   (MoE output):    per rank p = bf16(bf16(sum_k w_k y_k) + shared) (TRT-LLM's MoE finalize: k-ordered FMA
                           chain over the bf16 expert outputs, then the shared expert's bf16 add), the all-reduce as
                           the reference's eager sglang custom all-reduce runs it: M * 12 KB <= 0.75 MB 1shot_push =
                           rank-order fp32 sums (Lamport slots), above that 2shot_pull over NVLS = the switch's
                           multimem.ld_reduce.acc::f32.bf16x2 ('final_mc': every rank stores its row into its own
                           symmetric buffer, one multicast flag add per row, then the ld_reduce) -> out (pre-norm; the
                           head norm is finorm.FusedAddRMSNormKernel)
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

from . import ptx

H = 6144
NT = H // 8              # 768 threads, one 16-byte chunk each
MAXR = 128               # rows a buffer holds
SLOT_BYTES = MAXR * H * 2
SENT = ptx.SENTINEL_W
TOPK_E = 8


def tree_for(M: int):
    """FlashInfer MNNVL adjustGridConfig(numTokens=M, dim=6144, eltsPerThread=8, useCluster=True) on 148 SMs:
    (cluster size, CTA size) of the one-shot / rmsNormLamport kernels, i.e. the squares' reduction tree."""
    if M <= 18:
        return 8, 96
    if M <= 37:
        return 4, 192
    if M <= 74:
        return 2, 384
    return 1, 768


class Buffers:
    """This rank's symmetric (NVLS multicast) seam buffers, sentinel-filled."""

    def __init__(self, tp, device):
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm
        self.rank, self.world = tp.rank, tp.world
        assert self.world == 8
        group = dist.group.WORLD
        self.bufs, self.handles = {}, {}
        for name, nbytes, fill in (("gather", SLOT_BYTES, SENT), ("reduce", 8 * SLOT_BYTES, SENT),
                                   ("final", 8 * SLOT_BYTES, SENT), ("final_mc", SLOT_BYTES, 0), ("flags", 4 * MAXR, 0),
                                   ("final_out", SLOT_BYTES, SENT), ("rs", SLOT_BYTES, SENT),
                                   ("x1g", SLOT_BYTES, SENT)):
            buf = symm.empty(nbytes, dtype=torch.uint8, device=device)
            hd = symm.rendezvous(buf, group.group_name)
            assert hd.multicast_ptr != 0, "NVLS multicast is required"
            buf.view(torch.int32).fill_(fill)
            self.bufs[name], self.handles[name] = buf, hd
        torch.cuda.synchronize(device)
        dist.barrier(group=tp.group.cpu_group)

    def local(self, name):
        return int(self.bufs[name].data_ptr())

    def mc(self, name):
        return int(self.handles[name].multicast_ptr)

    def peers(self, name):
        """The 8 ranks' (P2P-mapped) addresses of buffer `name`."""
        return [int(x) for x in self.handles[name].buffer_ptrs]


WATCHDOG_NS = 300 * 10 ** 9      # a poll that waits longer than this traps (a peer that never writes: fail, not hang)


@cute.jit
def _watchdog(it: Int32, t0: Int64):
    """Every 4096 poll iterations: trap once the poll has waited WATCHDOG_NS (a deadlocked exchange ends the
    process instead of the GPU job's time limit; legitimate rank skew -- first-call compiles -- is seconds)."""
    if (it & 4095) == 0:
        if ptx.globaltimer() - t0 > Int64(WATCHDOG_NS):
            cute.arch.inline_ptx("trap;", read_only_args=[])


@cute.jit
def _poll(a: Int64):
    """Spin on the 16 bytes at a (relaxed sys loads) until none of the 8 BF16 halves is the sentinel."""
    w0, w1, w2, w3 = ptx.ld_v4_sys(a)
    bad = ptx.has_neg_zero_bf16x2(w0) | ptx.has_neg_zero_bf16x2(w1) | ptx.has_neg_zero_bf16x2(w2) | \
        ptx.has_neg_zero_bf16x2(w3)
    if bad != 0:
        t0 = ptx.globaltimer()
        it = Int32(1)
        while bad != 0:
            w0, w1, w2, w3 = ptx.ld_v4_sys(a)
            bad = ptx.has_neg_zero_bf16x2(w0) | ptx.has_neg_zero_bf16x2(w1) | ptx.has_neg_zero_bf16x2(w2) | \
                ptx.has_neg_zero_bf16x2(w3)
            _watchdog(it, t0)
            it = it + 1
    return w0, w1, w2, w3


@cute.jit
def _sanitize4(w0: Int32, w1: Int32, w2: Int32, w3: Int32):
    return (ptx.no_neg_zero_bf16x2(w0), ptx.no_neg_zero_bf16x2(w1), ptx.no_neg_zero_bf16x2(w2),
            ptx.no_neg_zero_bf16x2(w3))


@cute.jit
def _fma(a: Float32, b: Float32, c: Float32) -> Float32:
    return cute.arch.inline_ptx("fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};", write_only_types=[Float32],
                                read_only_args=[a, b, c])


@cute.jit
def _add(a: Float32, b: Float32) -> Float32:
    """add.rn.f32 (never contracted into an FMA)."""
    return cute.arch.inline_ptx("add.rn.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b])


@cute.jit
def _mul(a: Float32, b: Float32) -> Float32:
    """mul.rn.f32 (never contracted into an FMA)."""
    return cute.arch.inline_ptx("mul.rn.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b])


def _butterfly(vals):
    """warpReduceSumFull (masks 16, 8, 4, 2, 1) over 32 lane values at trace time (None = a zero lane); every lane
    ends with the same bits (each pairwise step is commutative), so lane 0's tree is the result."""
    v = list(vals) + [None] * (32 - len(vals))
    for mask in (16, 8, 4, 2, 1):
        nv = []
        for lane in range(32):
            a, b = v[lane], v[lane ^ mask]
            nv.append(a if b is None else (b if a is None else _add(a, b)))
        v = nv
    return v[0]


@cute.jit
def _ld_reduce_bf16(a: Int64):
    """multimem.ld_reduce (fp32 accumulation) of 8 bf16 over every rank's copy at the multicast address a."""
    return cute.arch.inline_ptx("multimem.ld_reduce.weak.add.acc::f32.v4.bf16x2 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                write_only_types=[Int32] * 4, read_only_args=[a])


@cute.jit
def _mc_flag_add(a: Int64):
    cute.arch.inline_ptx("fence.acq_rel.sys; multimem.red.release.sys.global.add.u32 [{$r0}], 1;", read_only_args=[a])


@cute.jit
def _ld_acquire_sys(a: Int64) -> Int32:
    return cute.arch.inline_ptx("ld.acquire.sys.global.b32 {$w0}, [{$r0}];", write_only_types=[Int32],
                                read_only_args=[a])


@cute.jit
def _finalize_row(part: Int64, tab: Int64, meta: Int64, m: Int32, tidx: Int32):
    """TRT-LLM's MoE finalize for row m, columns 8 tidx .. + 7: acc = sum_k fma(w_k, y_k, acc) over the token's top-8
    slots in order (fp32, the bf16 expert rows y and bf16-valued weights), bf16; then the shared expert's bf16 add
    (fp32 sum, one rounding). (Inline-PTX operands must not be FP constants: the chain starts with fma(w, y, 0) ==
    mul(w, y).) Returns 4 bf16x2 words."""
    acc = [None] * 8
    tb = tab + Int64(m * TOPK_E) * 4
    wb = tab + Int64(4 * TOPK_E * 128) + Int64(m * TOPK_E) * 4
    for k in cutlass.range_constexpr(TOPK_E):
        sl = ptx.ld_b32_cg(tb + Int64(k) * 4)
        wk = ptx.ld_f32_cg(wb + Int64(k) * 4)
        y0, y1, y2, y3 = ptx.ld_v4_cg(part + (Int64(sl) * H + Int64(tidx * 8)) * 2)
        ys = [y0, y1, y2, y3]
        for e in cutlass.range_constexpr(4):
            for hv in cutlass.range_constexpr(2):
                yv = ptx.bf16x2_lo(ys[e]) if hv == 0 else ptx.bf16x2_hi(ys[e])
                if cutlass.const_expr(k == 0):
                    acc[2 * e + hv] = _mul(wk, yv)
                else:
                    acc[2 * e + hv] = _fma(wk, yv, acc[2 * e + hv])
    shrow = ptx.ld_b32_cg(meta + 4) + m
    s0, s1, s2, s3 = ptx.ld_v4_cg(part + (Int64(shrow) * H + Int64(tidx * 8)) * 2)
    ss = [s0, s1, s2, s3]
    pw = []
    for e in cutlass.range_constexpr(4):
        lo = _add(ptx.round_bf16(acc[2 * e]), ptx.bf16x2_lo(ss[e]))
        hi = _add(ptx.round_bf16(acc[2 * e + 1]), ptx.bf16x2_hi(ss[e]))
        pw.append(ptx.pack_bf16x2(lo, hi))
    return pw


@cute.jit
def _div_rn_6144(a: Float32) -> Float32:
    return cute.arch.inline_ptx("div.rn.f32 {$w0}, {$r0}, 0f45C00000;", write_only_types=[Float32], read_only_args=[a])


@cute.jit
def _cute_rmsnorm(hf, gw, sq: Int32, red2: Int32, tidx: Int32, lane: Int32, warp: Int32, eps: cutlass.Constexpr):
    """FlashInfer's CuTe RMSNormKernel / FusedAddRMSNormKernel statistics for H = 6144, bit for bit (finorm.py):
    the kernel's lane l (of 64 per row) chains the fp32 squares of columns 512 b + 8 l + v (b < 12, v < 8) in that
    order, butterflies over its warp (1 .. 16), the two warp sums added; mean = div.rn(sum, 6144), rstd =
    rsqrt.approx.ftz(eps + mean); y = bf16((h * rstd) * w). This CTA's thread t holds columns 8 t .. 8 t + 7 (= b
    t // 64, l = t % 64) as hf (8 fp32): the squares go through shared memory (sq: 768 x 8 fp32), threads 0..63
    run the 64 chains. Returns the 4 bf16x2 output words."""
    for v in cutlass.range_constexpr(8):
        ptx.sts_f32(sq + (tidx * 8 + v) * 4, _mul(hf[v], hf[v]))
    cute.arch.barrier()
    if tidx < 64:
        c = Float32(0.0)
        for b in cutlass.range_constexpr(12):
            base = sq + ((64 * b + tidx) * 8) * 4
            q0, q1, q2, q3 = ptx.lds_v4_f32(base)
            q4, q5, q6, q7 = ptx.lds_v4_f32(base + 16)
            qs = [q0, q1, q2, q3, q4, q5, q6, q7]
            for v in cutlass.range_constexpr(8):
                if cutlass.const_expr(b == 0 and v == 0):
                    c = qs[0]                                   # (0 + sq: the squares are >= +0)
                else:
                    c = _add(c, qs[v])
        for d in cutlass.range_constexpr(5):
            c = _add(c, ptx.shfl_xor_f32(c, Int32(1 << d)))
        if lane == 0:
            ptx.sts_f32(red2 + warp * 4, c)
    cute.arch.barrier()
    tot = _add(ptx.lds_f32(red2), ptx.lds_f32(red2 + 4))
    mean = _div_rn_6144(tot)
    r = cute.arch.inline_ptx("rsqrt.approx.ftz.f32 {$w0}, {$r0};", write_only_types=[Float32],
                             read_only_args=[mean + Float32(eps)])
    o = []
    for e in cutlass.range_constexpr(4):
        o.append(ptx.pack_bf16x2(_mul(_mul(hf[2 * e], r), ptx.bf16x2_lo(gw[e])),
                                 _mul(_mul(hf[2 * e + 1], r), ptx.bf16x2_hi(gw[e]))))
    return o


class FinalMC:
    """The output seam for M * 12 KB > 0.75 MB (the reference's eager 2shot_pull over NVLS): row CTA m finalizes its
    row (_finalize_row), stores it into this rank's symmetric buffer (local), fence + one multicast red.add on every
    rank's flag[m], thread 0 waits for flag[m] == 8 (acquire) and resets it, then every thread sums its chunk over the
    eight ranks with multimem.ld_reduce.acc::f32.bf16x2 (the switch's reduction, as the reference's) -> out.
    Reuse: rank j touches my buffer / flag of call k + 1 only after its gather seam of call k + 1, which needs my EH
    slice of call k + 1, issued after this kernel of call k (and its flag reset) completed."""

    @cute.jit
    def __call__(self, dummy: cute.Tensor, part: Int64, tab: Int64, meta: Int64, buf_loc: Int64, buf_mc: Int64,
                 flag_loc: Int64, flag_mc: Int64, out: Int64, M: Int32, stream):
        self.kernel(part, tab, meta, buf_loc, buf_mc, flag_loc, flag_mc, out).launch(
            grid=[M, 1, 1], block=[NT, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, part: Int64, tab: Int64, meta: Int64, buf_loc: Int64, buf_mc: Int64, flag_loc: Int64,
               flag_mc: Int64, out: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        off = Int64(m * H + tidx * 8) * 2
        pw = _finalize_row(part, tab, meta, m, tidx)
        ptx.st_v4(buf_loc + off, pw[0], pw[1], pw[2], pw[3])
        cute.arch.barrier()
        if tidx == 0:
            _mc_flag_add(flag_mc + Int64(m) * 4)
            v = _ld_acquire_sys(flag_loc + Int64(m) * 4)
            t0 = ptx.globaltimer()
            it = Int32(1)
            while v < 8:
                v = _ld_acquire_sys(flag_loc + Int64(m) * 4)
                _watchdog(it, t0)
                it = it + 1
            ptx.st_b32(flag_loc + Int64(m) * 4, Int32(0))
        cute.arch.barrier()
        s0, s1, s2, s3 = _ld_reduce_bf16(buf_mc + off)
        ptx.st_v4(out + off, s0, s1, s2, s3)


class FinalMC2:
    """FinalMC as a two-shot exchange (each GPU pulls 1/8 of the rows through the switch instead of all of them):
    row CTA m finalizes its row into this rank's symmetric buffer, one multicast red.add on every rank's flag[m];
    thread 0 waits for flag[m] == 8 and resets it; the row's owner rank (m % 8) sums it over the eight ranks with
    multimem.ld_reduce.acc::f32.bf16x2 (the same switch reduction: the same bits as FinalMC) and multicast-stores the
    sanitized result into every rank's 'final_out' rows; every rank polls its local copy (Lamport, sentinel -0.0) ->
    out, and re-arms the sentinel. Reuse as FinalMC (the gather seam of the next call orders every rank's re-arm
    before any rank's next write)."""

    def __init__(self, eps: float = 1e-5, fuse_norm: bool = False):
        # fuse_norm: hidden = the head norm (CuTe FusedAddRMSNormKernel bits) of (sum + x1) instead of the sum
        self.eps, self.fuse_norm = float(eps), bool(fuse_norm)

    @cute.jit
    def __call__(self, dummy: cute.Tensor, part: Int64, tab: Int64, meta: Int64, buf_loc: Int64, buf_mc: Int64,
                 flag_loc: Int64, flag_mc: Int64, out: Int64, res_loc: Int64, res_mc: Int64, x1: Int64, wnorm: Int64,
                 rank: Int32, M: Int32, stream):
        self.kernel(part, tab, meta, buf_loc, buf_mc, flag_loc, flag_mc, out, res_loc, res_mc, x1, wnorm, rank).launch(
            grid=[M, 1, 1], block=[NT, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, part: Int64, tab: Int64, meta: Int64, buf_loc: Int64, buf_mc: Int64, flag_loc: Int64,
               flag_mc: Int64, out: Int64, res_loc: Int64, res_mc: Int64, x1: Int64, wnorm: Int64, rank: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        gw = [Int32(0), Int32(0), Int32(0), Int32(0)]
        sq = Int32(0)
        red2 = Int32(0)
        if cutlass.const_expr(self.fuse_norm):
            smem = cutlass.utils.SmemAllocator()
            sq = smem.allocate_array(Float32, NT * 8, byte_alignment=16).toint()
            red2 = smem.allocate_array(Float32, 4, byte_alignment=16).toint()
            g0, g1, g2, g3 = ptx.ld_v4(wnorm + Int64(tidx * 16))       # the head norm weight (constant)
            gw = [g0, g1, g2, g3]
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        off = Int64(m * H + tidx * 8) * 2
        pw = _finalize_row(part, tab, meta, m, tidx)
        ptx.st_v4(buf_loc + off, pw[0], pw[1], pw[2], pw[3])
        cute.arch.barrier()
        if tidx == 0:
            _mc_flag_add(flag_mc + Int64(m) * 4)
            v = _ld_acquire_sys(flag_loc + Int64(m) * 4)
            t0 = ptx.globaltimer()
            it = Int32(1)
            while v < 8:
                v = _ld_acquire_sys(flag_loc + Int64(m) * 4)
                _watchdog(it, t0)
                it = it + 1
            ptx.st_b32(flag_loc + Int64(m) * 4, Int32(0))
        cute.arch.barrier()
        if (m & 7) == rank:
            s0, s1, s2, s3 = _ld_reduce_bf16(buf_mc + off)
            s0, s1, s2, s3 = _sanitize4(s0, s1, s2, s3)
            ptx.mc_st_v4(res_mc + off, s0, s1, s2, s3)
        v0, v1, v2, v3 = _poll(res_loc + off)
        ptx.st_v4(res_loc + off, Int32(SENT), Int32(SENT), Int32(SENT), Int32(SENT))
        if cutlass.const_expr(self.fuse_norm):
            xr0, xr1, xr2, xr3 = ptx.ld_v4_cg(x1 + off)
            vs = [v0, v1, v2, v3]
            xr = [xr0, xr1, xr2, xr3]
            hf = []
            for e in cutlass.range_constexpr(4):
                hf += [_add(ptx.bf16x2_lo(vs[e]), ptx.bf16x2_lo(xr[e])), _add(ptx.bf16x2_hi(vs[e]), ptx.bf16x2_hi(xr[e]))]
            o = _cute_rmsnorm(hf, gw, sq, red2, tidx, lane, warp, self.eps)
            ptx.st_v4(out + off, o[0], o[1], o[2], o[3])
        else:
            ptx.st_v4(out + off, v0, v1, v2, v3)


class Seam:
    """mode 'gather' | 'reduce' | 'final' (see the module docstring); reduce: oneshot (M <= 10) and the tree of
    tree_for(M) are compile-time. Arguments (byte addresses):
       part     gather: this rank's EH slice [M, 768] bf16 | reduce: attended [M, 6144] bf16 | final: the expert
                output rows y [slots, 6144] bf16 (routed pairs, then the shared expert's rows from meta[1])
       mc, loc  the seam buffer's multicast / local base
       resid    reduce: x0 [M, 6144] bf16 | final: the routing table pslot [M, 8] int32 then the slot weights
                (pwt, fp32 [M, 8] of bf16 values) at resid + 4 * 8 * 128
       gamma    reduce: norm_post [6144] bf16 | final: meta (int32; meta[1] = the routed slots)
       out_res  gather: x0 | reduce: x1 | final: unused
       out_norm reduce: normed | final: the all-reduced bf16 sum (the head norm's input) | gather: unused"""

    def __init__(self, mode: str, rank: int, eps: float, M_hint: int = 1, fuse_norm: bool = False):
        assert mode in ("gather", "reduce", "final")
        self.mode, self.rank, self.eps = mode, rank, float(eps)
        self.oneshot = M_hint <= 10
        self.cluster, self.block = tree_for(M_hint)
        # fuse_norm: gather -> also pre = RMSNorm(x0) * gamma (FlashInfer's CuTe RMSNormKernel bits) into out_norm;
        # final (SeamFinalN) -> the head norm (CuTe FusedAddRMSNormKernel bits) of (sum + x1)
        self.fuse_norm = bool(fuse_norm)

    @cute.jit
    def norm_tail(self, xs, gw, red: Int32, lane: Int32, warp: Int32, dst: Int64):
        """FlashInfer's RMSNorm of the row (allreduce_fusion arithmetic) from this thread's x chunk xs (4 bf16x2
        words) and norm weights gw -> dst (this thread's chunk of the normed row). One-shot (M <= 10): bf16-rounded
        squares, (x * r) * g; two-shot: fp32 squares, (g * x) * r; the squares' tree = the (cluster, block) grid."""
        # per-thread sum of squares over the 8 elements in order (one-shot: bf16-rounded squares; two-shot:
        # fp32 squares, exact for bf16 values, so FMA or mul + add give the same bits)
        # (the chains start at the first term: 0 + s_0 == s_0 for these non-negative squares)
        sq = None
        for e in cutlass.range_constexpr(4):
            for hv in cutlass.range_constexpr(2):
                xv = ptx.bf16x2_lo(xs[e]) if hv == 0 else ptx.bf16x2_hi(xs[e])
                if cutlass.const_expr(self.oneshot):
                    t = ptx.round_bf16(_mul(xv, xv))
                    sq = t if (e == 0 and hv == 0) else _add(sq, t)
                else:
                    sq = _mul(xv, xv) if (e == 0 and hv == 0) else _fma(xv, xv, sq)
        # warpReduceSumFull, then each virtual CTA (`block` threads) butterflies its warp sums, then the
        # cluster's sequential sum over the virtual CTAs
        for d in cutlass.range_constexpr(5):
            sq = _add(sq, ptx.shfl_xor_f32(sq, Int32(16 >> d)))
        if lane == 0:
            ptx.sts_f32(red + warp * 4, sq)
        cute.arch.barrier()
        ws = []
        for q in cutlass.range_constexpr(6):
            w0, w1, w2, w3 = ptx.lds_v4_f32(red + q * 16)
            ws += [w0, w1, w2, w3]
        wpb = self.block // 32
        blocks = []
        for j in cutlass.range_constexpr(self.cluster):
            blocks.append(_butterfly(ws[j * wpb:(j + 1) * wpb]))
        full = blocks[0]                                    # (0 + b_0) + b_1 + ...
        for j in cutlass.range_constexpr(1, self.cluster):
            full = _add(full, blocks[j])
        mean = cute.arch.inline_ptx("div.approx.ftz.f32 {$w0}, {$r0}, 0f45C00000;", write_only_types=[Float32],
                                    read_only_args=[full])          # / 6144.0
        r = cute.arch.inline_ptx("rsqrt.approx.ftz.f32 {$w0}, {$r0};", write_only_types=[Float32],
                                 read_only_args=[mean + Float32(self.eps)])
        o = []
        for e in cutlass.range_constexpr(4):
            xl = ptx.bf16x2_lo(xs[e])
            xh = ptx.bf16x2_hi(xs[e])
            gl = ptx.bf16x2_lo(gw[e])
            gh = ptx.bf16x2_hi(gw[e])
            if cutlass.const_expr(self.oneshot):
                o.append(ptx.pack_bf16x2(_mul(_mul(xl, r), gl), _mul(_mul(xh, r), gh)))
            else:
                o.append(ptx.pack_bf16x2(_mul(_mul(gl, xl), r), _mul(_mul(gh, xh), r)))
        ptx.st_v4(dst, o[0], o[1], o[2], o[3])

    @cute.jit
    def __call__(self, dummy: cute.Tensor, part: Int64, mc: Int64, loc: Int64, resid: Int64, gamma: Int64,
                 out_res: Int64, out_norm: Int64, wnorm: Int64, M: Int32, stream):
        self.kernel(part, mc, loc, resid, gamma, out_res, out_norm, wnorm).launch(
            grid=[M, 1, 1], block=[NT, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, part: Int64, mc: Int64, loc: Int64, resid: Int64, gamma: Int64, out_res: Int64, out_norm: Int64,
               wnorm: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_array(Float32, 32, byte_alignment=16).toint()
        gw = [Int32(0), Int32(0), Int32(0), Int32(0)]
        if cutlass.const_expr(self.mode == "reduce" or (self.mode == "gather" and self.fuse_norm)):
            g0, g1, g2, g3 = ptx.ld_v4(gamma + Int64(tidx * 16))       # the norm weight (constant)
            gw = [g0, g1, g2, g3]
        if cutlass.const_expr(self.mode == "final" and self.fuse_norm):
            g0, g1, g2, g3 = ptx.ld_v4(wnorm + Int64(tidx * 16))       # the head norm weight (constant)
            gw = [g0, g1, g2, g3]
        sq = Int32(0)
        red2 = Int32(0)
        if cutlass.const_expr(self.fuse_norm):
            sq = smem.allocate_array(Float32, NT * 8, byte_alignment=16).toint()
            red2 = smem.allocate_array(Float32, 4, byte_alignment=16).toint()
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        off = Int64(m * H + tidx * 8) * 2                               # byte offset of this chunk in a [*, 6144] bf16
        if cutlass.const_expr(self.mode == "gather"):
            c0 = self.rank * (NT // 8)
            xw = [Int32(0), Int32(0), Int32(0), Int32(0)]
            if (tidx >= c0) & (tidx < c0 + NT // 8):
                p0, p1, p2, p3 = ptx.ld_v4_cg(part + Int64(m * 768 + (tidx - c0) * 8) * 2)
                p0, p1, p2, p3 = _sanitize4(p0, p1, p2, p3)
                ptx.mc_st_v4(mc + off, p0, p1, p2, p3)
                xw = [p0, p1, p2, p3]
            else:
                v0, v1, v2, v3 = _poll(loc + off)
                xw = [v0, v1, v2, v3]
                ptx.st_v4(loc + off, Int32(SENT), Int32(SENT), Int32(SENT), Int32(SENT))
            ptx.st_v4(out_res + off, xw[0], xw[1], xw[2], xw[3])
            if cutlass.const_expr(self.fuse_norm):
                hf = []
                for e in cutlass.range_constexpr(4):
                    hf += [ptx.bf16x2_lo(xw[e]), ptx.bf16x2_hi(xw[e])]
                o = _cute_rmsnorm(hf, gw, sq, red2, tidx, lane, warp, self.eps)
                ptx.st_v4(out_norm + off, o[0], o[1], o[2], o[3])
        else:
            # ---- this rank's partial chunk -> slot `rank` of every rank
            pw = [Int32(0), Int32(0), Int32(0), Int32(0)]
            if cutlass.const_expr(self.mode == "reduce"):
                p0, p1, p2, p3 = ptx.ld_v4_cg(part + off)
                pw = [p0, p1, p2, p3]
            else:
                pw = _finalize_row(part, resid, gamma, m, tidx)
            p0, p1, p2, p3 = _sanitize4(pw[0], pw[1], pw[2], pw[3])
            pw = [p0, p1, p2, p3]
            ptx.mc_st_v4(mc + Int64(self.rank * SLOT_BYTES) + off, p0, p1, p2, p3)
            rw = [Int32(0), Int32(0), Int32(0), Int32(0)]
            if cutlass.const_expr(self.mode == "reduce"):
                r0, r1, r2, r3 = ptx.ld_v4_cg(resid + off)
                rw = [r0, r1, r2, r3]
            # ---- the other ranks' slots (rank order sum in fp32)
            vals = []
            for s in cutlass.range_constexpr(8):
                if cutlass.const_expr(s == self.rank):
                    vals.append(pw)
                else:
                    v0, v1, v2, v3 = _poll(loc + Int64(s * SLOT_BYTES) + off)
                    vals.append([v0, v1, v2, v3])
            for s in cutlass.range_constexpr(8):
                if cutlass.const_expr(s != self.rank):
                    ptx.st_v4(loc + Int64(s * SLOT_BYTES) + off, Int32(SENT), Int32(SENT), Int32(SENT), Int32(SENT))
            # (0 + v_0) + v_1 + ...: the slots are sanitized (no -0.0), so the sum may start at v_0
            acc = [None] * 8
            for s in cutlass.range_constexpr(8):
                for e in cutlass.range_constexpr(4):
                    lo = ptx.bf16x2_lo(vals[s][e])
                    hi = ptx.bf16x2_hi(vals[s][e])
                    if cutlass.const_expr(s == 0):
                        acc[2 * e] = lo
                        acc[2 * e + 1] = hi
                    else:
                        acc[2 * e] = _add(acc[2 * e], lo)
                        acc[2 * e + 1] = _add(acc[2 * e + 1], hi)
            if cutlass.const_expr(self.mode == "final"):
                o = []
                for e in cutlass.range_constexpr(4):
                    o.append(ptx.pack_bf16x2(acc[2 * e], acc[2 * e + 1]))
                if cutlass.const_expr(self.fuse_norm):
                    # head norm: h = bf16(sum) + x1 (fp32), hidden = bf16((h * rstd) * w) (out_res = x1,
                    # gw = the head norm weights from wnorm)
                    xr0, xr1, xr2, xr3 = ptx.ld_v4_cg(out_res + off)
                    xr = [xr0, xr1, xr2, xr3]
                    hf = []
                    for e in cutlass.range_constexpr(4):
                        hf += [_add(ptx.bf16x2_lo(o[e]), ptx.bf16x2_lo(xr[e])),
                               _add(ptx.bf16x2_hi(o[e]), ptx.bf16x2_hi(xr[e]))]
                    o = _cute_rmsnorm(hf, gw, sq, red2, tidx, lane, warp, self.eps)
                ptx.st_v4(out_norm + off, o[0], o[1], o[2], o[3])
            else:
                # x = bf16(bf16(sum) + residual): the bf16 add of the reduced word and the residual word
                xs = []
                for e in cutlass.range_constexpr(4):
                    lo = _add(ptx.round_bf16(acc[2 * e]), ptx.bf16x2_lo(rw[e]))
                    hi = _add(ptx.round_bf16(acc[2 * e + 1]), ptx.bf16x2_hi(rw[e]))
                    xs.append(ptx.pack_bf16x2(lo, hi))
                ptx.st_v4(out_res + off, xs[0], xs[1], xs[2], xs[3])
                self.norm_tail(xs, gw, red, lane, warp, out_norm + off)


class Reduce2(Seam):
    """The post-attention seam as a two-shot exchange (the same bits as Seam('reduce')): rank o owns the columns
    [768 o, 768 (o + 1)) of every row. Row CTA m, thread t (chunk t, owner o = t // 96):
      1. its partial chunk -> slot `rank` of the owner's 'rs' buffer (one P2P 16-byte store; the owner keeps its own)
      2. the owner threads poll their 7 slots, sum in rank order (fp32), x = bf16(bf16(sum) + x0), multicast x into
         every rank's 'x1g' row (Lamport, sentinel -0.0) and re-arm the slots
      3. every other thread polls its chunk of x in its local 'x1g' copy (and re-arms it) -> x1, then the norm.
    peers: the 8 ranks' 'rs' buffer bases (P2P addresses)."""

    def __init__(self, rank: int, eps: float, M_hint: int):
        super().__init__("reduce", rank, eps, M_hint)

    @cute.jit
    def __call__(self, dummy: cute.Tensor, part: Int64, rs_loc: Int64, p0: Int64, p1: Int64, p2: Int64, p3: Int64,
                 p4: Int64, p5: Int64, p6: Int64, p7: Int64, xg_mc: Int64, xg_loc: Int64, resid: Int64, gamma: Int64,
                 out_res: Int64, out_norm: Int64, M: Int32, stream):
        self.kernel(part, rs_loc, p0, p1, p2, p3, p4, p5, p6, p7, xg_mc, xg_loc, resid, gamma, out_res,
                    out_norm).launch(grid=[M, 1, 1], block=[NT, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, part: Int64, rs_loc: Int64, p0: Int64, p1: Int64, p2: Int64, p3: Int64, p4: Int64, p5: Int64,
               p6: Int64, p7: Int64, xg_mc: Int64, xg_loc: Int64, resid: Int64, gamma: Int64, out_res: Int64,
               out_norm: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_array(Float32, 32, byte_alignment=16).toint()
        g0, g1, g2, g3 = ptx.ld_v4(gamma + Int64(tidx * 16))       # the norm weight (constant)
        gw = [g0, g1, g2, g3]
        CPO = NT // 8                                              # chunks per owner (96)
        o = tidx // CPO
        c = tidx - o * CPO
        pb = p0
        pb = p1 if o == 1 else pb
        pb = p2 if o == 2 else pb
        pb = p3 if o == 3 else pb
        pb = p4 if o == 4 else pb
        pb = p5 if o == 5 else pb
        pb = p6 if o == 6 else pb
        pb = p7 if o == 7 else pb
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        off = Int64(m * H + tidx * 8) * 2                               # this chunk in a [*, 6144] bf16 row
        soff = Int64(m * NT + c * 8) * 2                                # this chunk in a [MAXR, 768] slot
        q0, q1, q2, q3 = ptx.ld_v4_cg(part + off)
        q0, q1, q2, q3 = _sanitize4(q0, q1, q2, q3)
        xs = [Int32(0), Int32(0), Int32(0), Int32(0)]
        if o != self.rank:
            ptx.st_v4_sys(pb + Int64(self.rank * MAXR * NT * 2) + soff, q0, q1, q2, q3)
            v0, v1, v2, v3 = _poll(xg_loc + off)
            ptx.st_v4(xg_loc + off, Int32(SENT), Int32(SENT), Int32(SENT), Int32(SENT))
            xs = [v0, v1, v2, v3]
        else:
            pw = [q0, q1, q2, q3]
            r0, r1, r2, r3 = ptx.ld_v4_cg(resid + off)
            rw = [r0, r1, r2, r3]
            vals = []
            for s in cutlass.range_constexpr(8):
                if cutlass.const_expr(s == self.rank):
                    vals.append(pw)
                else:
                    v0, v1, v2, v3 = _poll(rs_loc + Int64(s * MAXR * NT * 2) + soff)
                    vals.append([v0, v1, v2, v3])
            for s in cutlass.range_constexpr(8):
                if cutlass.const_expr(s != self.rank):
                    ptx.st_v4(rs_loc + Int64(s * MAXR * NT * 2) + soff, Int32(SENT), Int32(SENT), Int32(SENT),
                              Int32(SENT))
            acc = [None] * 8
            for s in cutlass.range_constexpr(8):
                for e in cutlass.range_constexpr(4):
                    lo = ptx.bf16x2_lo(vals[s][e])
                    hi = ptx.bf16x2_hi(vals[s][e])
                    if cutlass.const_expr(s == 0):
                        acc[2 * e] = lo
                        acc[2 * e + 1] = hi
                    else:
                        acc[2 * e] = _add(acc[2 * e], lo)
                        acc[2 * e + 1] = _add(acc[2 * e + 1], hi)
            xw = []
            for e in cutlass.range_constexpr(4):
                lo = _add(ptx.round_bf16(acc[2 * e]), ptx.bf16x2_lo(rw[e]))
                hi = _add(ptx.round_bf16(acc[2 * e + 1]), ptx.bf16x2_hi(rw[e]))
                xw.append(ptx.pack_bf16x2(lo, hi))
            x0_, x1_, x2_, x3_ = _sanitize4(xw[0], xw[1], xw[2], xw[3])
            # the re-arms are performed before any rank sees x (its next partial for these slots follows it)
            ptx.fence_acq_rel_sys()
            ptx.mc_st_v4(xg_mc + off, x0_, x1_, x2_, x3_)
            xs = [x0_, x1_, x2_, x3_]
        ptx.st_v4(out_res + off, xs[0], xs[1], xs[2], xs[3])
        self.norm_tail(xs, gw, red, lane, warp, out_norm + off)
