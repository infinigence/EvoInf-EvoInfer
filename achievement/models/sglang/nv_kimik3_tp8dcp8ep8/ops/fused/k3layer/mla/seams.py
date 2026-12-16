"""CuTe-DSL kernels around the MLA and MoE operators: the attention-residual aggregations and every collective.

Aggregate     softmax over the nvb bank rows and the prefix of RMSNorm(row) . (score_norm * proj), the weighted
              sum, its RMSNorm * out_norm: SGLang's attn_res_fused_tma bit for bit (see the section).  One CTA per
              token row; the first chunk's bank rows (inputs no kernel of the layer writes) are loaded before the
              PDL wait, the prefix after it; later chunks' bank rows are prefetched to L2.
Arrive        the DCP exchange's completion: the attention epilogue stores every record straight into its owner's
              receive buffer (vmm.Window); once this rank's attention grids completed, one release on the
              multicast flag tells every rank, and each rank waits for all eight.
Copy          the exchange without the window: this rank's packed send buffer pushed into the owners' receive
              buffers (16-byte loads / NVLink stores), then the same arrival.
ReduceX       o_proj all-reduce in place over NVLS: rank r owns rows [r N / 8, (r + 1) N / 8); each CTA
              multimem.ld_reduce's one owned row (FP32 accumulation in the switch), adds the prefix h in FP32,
              rounds once and multimem.st's the row to every rank.
ReduceMoE     the shared expert's and the latent's all-reduces in one grid: shared rows as ReduceX without the
              prefix, latent rows with SGLang's RMSNorm (on the BF16 sum) fused.

Every kernel triggers its dependent grid right after its own PDL wait (the dependents wait for its completion
before they read what it wrote), so the next kernel's CTAs are resident while a meeting runs.

Synchronization: CTA c of a collective meets CTA c of the same grid on every rank (a flag word per CTA, bumped
by one multimem.red.release.sys per rank, polled with ld.acquire.sys against a per-CTA epoch).  The entry
meeting follows the PDL wait, so it certifies every rank's inputs; the exit meeting certifies every rank's
multicast stores into this rank's copy.  A grid completes on a rank only after each of its CTAs met its
counterparts, so the next kernel there may reuse every buffer the collective touched (each rank's inputs were
read by all owners).  The exchange needs no exit meeting: a peer writes this rank's receive buffer again only
in its next call's attention, after the o_proj all-reduce's entry meeting, which this rank reaches only once
its combine (the reader) completed.
"""
from __future__ import annotations

import functools
import math
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.cute.runtime import make_ptr

HIDDEN, LATENT = 7168, 3584
EPS = 1e-5
LOG2_E = 1.4426950408889634
SLOTS = 256                      # meeting slots per collective: entry meetings 0 .. 127, exit meetings 128 .. 255
SLOT_BYTES = 128                 # one flag per 128-byte line (SGLang's Semaphore size): no two CTAs' flags share a
                                 # line, so the 8 ranks' reductions and the pollers never contend for one
AGG_THREADS = 224                # 7168 = 224 threads x 4 vectors x 8 BF16
ROW_THREADS = 224                # one 7168-row: 896 16-byte vectors = 224 x 4; a 3584-row: 224 x 2
COPY_CTAS, COPY_THREADS, COPY_UNROLL = 132, 256, 8


# ---------------------------------------------------------------- inline PTX
def _asm(res, ops, s, cons, *, loc=None, ip=None):
    return llvm.inline_asm(res, ops, s, cons, has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


def _asm_pure(res, ops, s, cons, *, loc=None, ip=None):
    return llvm.inline_asm(res, ops, s, cons, has_side_effects=False, asm_dialect=0, loc=loc, ip=ip)


def _i32(v, loc, ip):
    return Int32(v).ir_value(loc=loc, ip=ip)


def _i64(v, loc, ip):
    return Int64(v).ir_value(loc=loc, ip=ip)


def _f32(v, loc, ip):
    return Float32(v).ir_value(loc=loc, ip=ip)


_V4 = "!llvm.struct<(i32, i32, i32, i32)>"


def _words(r, loc, ip):
    return tuple(Int32(llvm.extractvalue(T.i32(), r, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def griddep_wait(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "", loc=loc, ip=ip)


@dsl_user_op
def griddep_launch(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.launch_dependents;", "", loc=loc, ip=ip)


@dsl_user_op
def ld_v4(addr, *, loc=None, ip=None):
    """16-byte load of an input no kernel of this grid writes (the compiler may batch these)."""
    r = _asm_pure(ir.Type.parse(_V4), [_i64(addr, loc, ip)], "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
                  "=r,=r,=r,=r,l", loc=loc, ip=ip)
    return _words(r, loc, ip)


@dsl_user_op
def ld_v4_ordered(addr, *, loc=None, ip=None):
    """16-byte load of an input (L1-cacheable), kept in program order: never merged with another load of the same
    address, never hoisted past a warp collective (the issue order is the pipeline the code spells out)."""
    r = _asm(ir.Type.parse(_V4), [_i64(addr, loc, ip)], "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
             "=r,=r,=r,=r,l", loc=loc, ip=ip)
    return _words(r, loc, ip)


@dsl_user_op
def ld_v4_strong(addr, *, loc=None, ip=None):
    """16-byte load (L2-coherent: data another grid or another GPU wrote)."""
    r = _asm(ir.Type.parse(_V4), [_i64(addr, loc, ip)], "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];",
             "=r,=r,=r,=r,l", loc=loc, ip=ip)
    return _words(r, loc, ip)


@dsl_user_op
def st_v4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip), _i32(c, loc, ip), _i32(d, loc, ip)],
         "st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", loc=loc, ip=ip)


@dsl_user_op
def mc_ld_reduce_bf16x8(addr, *, loc=None, ip=None):
    """The eight ranks' sum of 8 BF16 at a multicast address (FP32 accumulation, one rounding)."""
    r = _asm(ir.Type.parse(_V4), [_i64(addr, loc, ip)],
             "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0, $1, $2, $3}, [$4];",
             "=r,=r,=r,=r,l", loc=loc, ip=ip)
    return _words(r, loc, ip)


@dsl_user_op
def mc_st_v4(addr, a, b, c, d, *, loc=None, ip=None):
    """16 bytes stored at a multicast address: every rank's copy."""
    _asm(None, [_i64(addr, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip), _i32(c, loc, ip), _i32(d, loc, ip)],
         "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", loc=loc, ip=ip)


@dsl_user_op
def mc_arrive(addr, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip)], "multimem.red.release.sys.global.add.u32 [$0], 1;", "l", loc=loc, ip=ip)


@dsl_user_op
def mc_arrive_relaxed(addr, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip)], "multimem.red.relaxed.sys.global.add.u32 [$0], 1;", "l", loc=loc, ip=ip)


@dsl_user_op
def ld_acquire_sys(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_i64(addr, loc, ip)], "ld.acquire.sys.global.u32 $0, [$1];", "=r,l",
                      loc=loc, ip=ip))


@dsl_user_op
def ld_relaxed_sys(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_i64(addr, loc, ip)], "ld.relaxed.sys.global.u32 $0, [$1];", "=r,l",
                      loc=loc, ip=ip))


@dsl_user_op
def ld_local_u32(addr, *, loc=None, ip=None) -> Int32:
    """A word another grid of this GPU wrote (relaxed, gpu scope: never a stale L1 line)."""
    return Int32(_asm(T.i32(), [_i64(addr, loc, ip)], "ld.relaxed.gpu.global.u32 $0, [$1];", "=r,l", loc=loc,
                      ip=ip))


@dsl_user_op
def st_local_u32(addr, val, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i32(val, loc, ip)], "st.relaxed.gpu.global.u32 [$0], $1;", "l,r", loc=loc,
         ip=ip)


@dsl_user_op
def fence_sys(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.sys;", "", loc=loc, ip=ip)


@dsl_user_op
def lo(w, *, loc=None, ip=None) -> Float32:
    return Float32(_asm_pure(T.f32(), [_i32(w, loc, ip)], "shl.b32 $0, $1, 16;", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def hi(w, *, loc=None, ip=None) -> Float32:
    return Float32(_asm_pure(T.f32(), [_i32(w, loc, ip)], "and.b32 $0, $1, 0xffff0000;", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def pack(a, b, *, loc=None, ip=None) -> Int32:
    """RNE BF16 pair, ``a`` in the low half."""
    return Int32(_asm_pure(T.i32(), [_f32(b, loc, ip), _f32(a, loc, ip)], "cvt.rn.bf16x2.f32 $0, $1, $2;",
                           "=r,f,f", loc=loc, ip=ip))


@dsl_user_op
def bf16_round(x, *, loc=None, ip=None) -> Float32:
    return Float32(_asm_pure(T.f32(), [_f32(x, loc, ip)],
                             "{\n\t.reg .b32 t;\n\tcvt.rn.bf16x2.f32 t, $1, $1;\n\tshl.b32 $0, t, 16;\n\t}", "=f,f",
                             loc=loc, ip=ip))


@dsl_user_op
def ex2(x, *, loc=None, ip=None) -> Float32:
    return Float32(_asm_pure(T.f32(), [_f32(x, loc, ip)], "ex2.approx.ftz.f32 $0, $1;", "=f,f", loc=loc, ip=ip))


@dsl_user_op
def rsqrt(x, *, loc=None, ip=None) -> Float32:
    return Float32(_asm_pure(T.f32(), [_f32(x, loc, ip)], "rsqrt.approx.f32 $0, $1;", "=f,f", loc=loc, ip=ip))


@dsl_user_op
def rcp(x, *, loc=None, ip=None) -> Float32:
    return Float32(_asm_pure(T.f32(), [_f32(x, loc, ip)], "rcp.rn.f32 $0, $1;", "=f,f", loc=loc, ip=ip))


# ---------------------------------------------------------------- the cross-rank meeting of one CTA
@cute.jit
def meet(flags: Int64, flags_mc: Int64, epochs: Int64, slot: Int32, ordered: cutlass.Constexpr = True):
    """CTA ``slot``'s meeting with the CTAs of the same slot on every rank (see the module docstring).
    ``ordered``: release / acquire (the CTA's earlier stores, multicast ones included, are visible to every rank
    once it passes); an unordered (relaxed) meeting only certifies that every rank got here -- enough at a
    collective's entry, after the PDL wait: the producer grid's completion already flushed its outputs."""
    tid, _, _ = cute.arch.thread_idx()
    cute.arch.barrier()
    if tid == 0:
        epoch = ld_local_u32(epochs + Int64(slot) * 4) + 1
        st_local_u32(epochs + Int64(slot) * 4, epoch)
        word = Int64(slot) * SLOT_BYTES
        target = epoch * 8
        if cutlass.const_expr(ordered):
            mc_arrive(flags_mc + word)
            seen = ld_acquire_sys(flags + word)
            while seen - target < 0:
                seen = ld_acquire_sys(flags + word)
        else:
            mc_arrive_relaxed(flags_mc + word)
            seen = ld_relaxed_sys(flags + word)
            while seen - target < 0:
                seen = ld_relaxed_sys(flags + word)
    cute.arch.barrier()


@cute.jit
def block_sum2(a: Float32, b: Float32, buf: cute.Tensor, parity: Int32, warps: cutlass.Constexpr):
    """(sum a, sum b) over the CTA; ``buf`` (shared) holds 2 x 2 x warps floats, double-buffered by ``parity``:
    one barrier per call is enough when consecutive calls alternate parity."""
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    a = cute.arch.warp_reduction_sum(a)
    b = cute.arch.warp_reduction_sum(b)
    if lane == 0:
        buf[parity * 2 * warps + warp] = a
        buf[parity * 2 * warps + warps + warp] = b
    cute.arch.barrier()
    ta = Float32(0.0)
    tb = Float32(0.0)
    for w in cutlass.range_constexpr(warps):
        ta += buf[parity * 2 * warps + w]
        tb += buf[parity * 2 * warps + warps + w]
    return ta, tb


# ---------------------------------------------------------------- attention-residual aggregation
# SGLang's attn_res_fused_tma, bit for bit (its sm_103a build: nvcc --use_fast_math; read from its SASS): the x_norm
# the attention projects is then the baseline's to the last bit, so the FP8 KV rows the layer writes differ from
# the baseline's only through the qkv_a GEMM's accumulation order (one flipped E4M3 rounding of an outlier costs a
# KV row ~0.02 rel L2, the check's bound).
#
#   threads    256 (SGLang's 8 consumer warps); thread t: group g = t // 128, lane-in-group i = t % 128, and the
#              8-element vectors at tile * 1024 + 8 i of the tiles g, g + 2, g + 4, g + 6 (< 7) of each row
#   chunks     the rows (bank 0 .. nvb - 1, prefix) in chunks of CHUNK_ROWS[nvb] (SGLang's tuning table)
#   score      per row two FP32 lanes (even / odd elements) of fma.rn chains for sum x^2 and sum x cw, in (tile,
#              pair) order; lanes added (add.ftz), a 16-8-4-2-1 butterfly (add.ftz), the 8 warp partials summed in
#              warp order from 0; logit = dot * rsqrt.approx.ftz(fma.rn.ftz(sum_sq, f32(1 / 7168), eps))
#   softmax    per chunk: m' = max(m, logits) (m = -FLT_MAX before the first), c = ex2.approx.ftz((m - m') log2e),
#              w_r = ex2.approx.ftz((l_r - m') log2e), run_sum = fma.rn.ftz(run_sum, c, sum_r w_r)
#   fold       acc = mul.rn(acc, c), then acc = fma.rn(w_r, row_r, acc) for the chunk's rows in order
#   norm       inv = rcp.approx.ftz(run_sum); per thread one fma.rn chain of acc^2 per lane over its 16 pairs,
#              lanes added, butterfly, warp partials summed; scale = inv * rsqrt(fma(inv * (inv * ssq), 1/7168,
#              eps)); out = bf16x2.rn((acc * scale) * out_norm)
CHUNK_ROWS = (0, 2, 4, 4, 5, 3, 4, 4, 5)
AGG_WARPS = 8
INV_DIM = 1.0 / HIDDEN                       # f32(1 / 7168) = 0x39124925, as nvcc folds "/ 7168.f" into the fma
LOG2E_F = 1.44269504088896340736             # f32 0x3FB8AA3B
FLT_MAX = 3.4028234663852886e38


def _f(v, loc, ip):
    return Float32(v).ir_value(loc=loc, ip=ip)


def _op(text, *args, loc=None, ip=None):
    cons = "=f" + ",f" * len(args)
    return Float32(_asm_pure(T.f32(), [_f(a, loc, ip) for a in args], text, cons, loc=loc, ip=ip))


@dsl_user_op
def add_ftz(a, b, *, loc=None, ip=None):
    return _op("add.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def sub_ftz(a, b, *, loc=None, ip=None):
    return _op("sub.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def mul_ftz(a, b, *, loc=None, ip=None):
    return _op("mul.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def fma_ftz(a, b, c, *, loc=None, ip=None):
    return _op("fma.rn.ftz.f32 $0, $1, $2, $3;", a, b, c, loc=loc, ip=ip)


@dsl_user_op
def max_ftz(a, b, *, loc=None, ip=None):
    return _op("max.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def fma_rn(a, b, c, *, loc=None, ip=None):
    """one lane of fma.rn.f32x2 (no flush)"""
    return _op("fma.rn.f32 $0, $1, $2, $3;", a, b, c, loc=loc, ip=ip)


@dsl_user_op
def mul_rn(a, b, *, loc=None, ip=None):
    return _op("mul.rn.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def ex2_ftz(x, *, loc=None, ip=None):
    return _op("ex2.approx.ftz.f32 $0, $1;", x, loc=loc, ip=ip)


@dsl_user_op
def rsqrt_ftz(x, *, loc=None, ip=None):
    return _op("rsqrt.approx.ftz.f32 $0, $1;", x, loc=loc, ip=ip)


@dsl_user_op
def rcp_ftz(x, *, loc=None, ip=None):
    return _op("rcp.approx.ftz.f32 $0, $1;", x, loc=loc, ip=ip)


@dsl_user_op
def bfly(v, mask: int, *, loc=None, ip=None):
    """lane ^ mask's value (a warp collective: side effects, so it is never moved or merged)"""
    return Float32(_asm(T.f32(), [_f(v, loc, ip)], f"shfl.sync.bfly.b32 $0, $1, {mask}, 0x1f, 0xffffffff;",
                        "=f,f", loc=loc, ip=ip))


@cute.jit
def warp_sum(v: Float32):
    """SGLang's warp::reduce_sum: v += shfl_xor(v, m) for m = 16, 8, 4, 2, 1"""
    for m in cutlass.range_constexpr(5):
        v = add_ftz(v, bfly(v, 16 >> m))
    return v


@dsl_user_op
def prefetch_l2(addr, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip)], "prefetch.global.L2 [$0];", "l", loc=loc, ip=ip)


class Aggregate:
    """out[t] = RMSNorm(sum_j softmax_j(score_j) row_j) * out_norm over rows (bank[t, 0 .. nvb - 1], prefix[t]),
    score_j = RMSNorm(row_j) . cw -- SGLang's attn_res_fused_tma bit for bit (see above).  One CTA per token.

    The arithmetic is SGLang's; only the order the rows are touched in differs (results do not depend on it):
    pass 1 streams the rows (AHEAD in flight) through the score chains and parks each row's warp partials in
    shared memory (one barrier for all rows), the chunks' softmax is then evaluated exactly as SGLang's online
    form evaluates it, and pass 2 streams the rows again (L1 / L2 hits) through the fold, rescaling at the chunk
    boundaries.  The bank rows (inputs) go to L2 before the PDL wait; the prefix (the previous kernel's output) is
    read after it, through L2 only."""
    AHEAD = 2

    def __init__(self, nvb: int):
        self.nvb = nvb
        self.rows = nvb + 1
        cr = CHUNK_ROWS[nvb]
        self.chunks = [(c, min(cr, self.rows - c)) for c in range(0, self.rows, cr)]

    @cute.jit
    def __call__(self, prefix: cute.Pointer, bank: cute.Pointer, cw: cute.Pointer, ow: cute.Pointer,
                 out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.kernel(prefix, bank, cw, ow, out).launch(grid=(rows, 1, 1), block=(32 * AGG_WARPS, 1, 1),
                                                      stream=stream, use_pdl=True)

    @cute.jit
    def _row(self, bases, j: cutlass.Constexpr, offs):
        if cutlass.const_expr(j == self.nvb):
            return [ld_v4_strong(bases[j] + offs[si]) for si in range(4)]
        return [ld_v4_ordered(bases[j] + offs[si]) for si in range(4)]

    @cute.kernel
    def kernel(self, prefix: cute.Pointer, bank: cute.Pointer, cw: cute.Pointer, ow: cute.Pointer,
               out: cute.Pointer):
        t, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid // 32
        lane = tid % 32
        g = tid // 128
        own3 = g == 0                                   # the fourth tile (6) is group 0's only
        R = self.rows
        smem = utils.SmemAllocator()
        # [rms, dot][row][warp], then the norm's [warp]
        part = smem.allocate_tensor(Float32, cute.make_layout(2 * 9 * AGG_WARPS + AGG_WARPS), byte_alignment=16)
        row_bytes = HIDDEN * 2
        # byte offsets of this thread's vectors in a row (group 1's fourth: a duplicate of tile 6, discarded)
        offs = [Int64((cutlass.min(2 * si + g, 6) * 1024 + (tid % 128) * 8) * 2) for si in range(4)]
        bank_row = Int64(bank.toint()) + Int64(t) * (8 * row_bytes)
        bases = [bank_row + j * row_bytes for j in range(self.nvb)] + [Int64(prefix.toint()) + Int64(t) * row_bytes]
        for j in cutlass.range_constexpr(self.AHEAD, self.nvb):
            for si in cutlass.range_constexpr(4):
                prefetch_l2(bases[j] + offs[si])
        cwv = [ld_v4(Int64(cw.toint()) + offs[si]) for si in range(4)]
        eps = Float32(EPS)
        # ---- pass 1: the scores
        pending = []
        for j in cutlass.range_constexpr(min(self.AHEAD, self.nvb)):
            pending.append(self._row(bases, j, offs))
        griddep_wait()
        griddep_launch()
        for j in cutlass.range_constexpr(R):
            nxt = j + min(self.AHEAD, self.nvb)
            if cutlass.const_expr(nxt < R):
                pending.append(self._row(bases, nxt, offs))
            cur = pending[j]
            rx = Float32(0.0)
            ry = Float32(0.0)
            dx = Float32(0.0)
            dy = Float32(0.0)
            for si in cutlass.range_constexpr(4):
                for pq in cutlass.range_constexpr(4):
                    a = lo(cur[si][pq])
                    b = hi(cur[si][pq])
                    nrx = fma_rn(a, a, rx)
                    nry = fma_rn(b, b, ry)
                    ndx = fma_rn(a, lo(cwv[si][pq]), dx)
                    ndy = fma_rn(b, hi(cwv[si][pq]), dy)
                    if cutlass.const_expr(si == 3):
                        rx = nrx if own3 else rx
                        ry = nry if own3 else ry
                        dx = ndx if own3 else dx
                        dy = ndy if own3 else dy
                    else:
                        rx, ry, dx, dy = nrx, nry, ndx, ndy
            rms = warp_sum(add_ftz(rx, ry))
            dot = warp_sum(add_ftz(dx, dy))
            if lane == 0:
                part[(0 * 9 + j) * AGG_WARPS + warp] = rms
                part[(1 * 9 + j) * AGG_WARPS + warp] = dot
        cute.arch.barrier()
        logits = []
        for j in cutlass.range_constexpr(R):
            tr = Float32(0.0)
            td = Float32(0.0)
            for w in cutlass.range_constexpr(AGG_WARPS):
                tr = add_ftz(tr, part[(0 * 9 + j) * AGG_WARPS + w])
                td = add_ftz(td, part[(1 * 9 + j) * AGG_WARPS + w])
            logits.append(mul_ftz(td, rsqrt_ftz(fma_ftz(tr, Float32(INV_DIM), eps))))
        # ---- the chunks' online softmax, as SGLang evaluates it
        run_max = Float32(-FLT_MAX)
        run_sum = Float32(0.0)
        corrs = []
        ws = []
        for ci in cutlass.range_constexpr(len(self.chunks)):
            c0, n = self.chunks[ci]
            cmax = Float32(-FLT_MAX)
            for r in cutlass.range_constexpr(n):
                cmax = max_ftz(cmax, logits[c0 + r])
            new_max = max_ftz(run_max, cmax)
            corrs.append(ex2_ftz(mul_ftz(sub_ftz(run_max, new_max), Float32(LOG2E_F))))
            wsum = Float32(0.0)
            for r in cutlass.range_constexpr(n):
                w = ex2_ftz(mul_ftz(sub_ftz(logits[c0 + r], new_max), Float32(LOG2E_F)))
                ws.append(w)
                wsum = add_ftz(wsum, w)
            run_sum = fma_ftz(run_sum, corrs[ci], wsum)
            run_max = new_max
        # ---- pass 2: the fold
        acc = [Float32(0.0)] * 32
        pending = []
        for j in cutlass.range_constexpr(min(self.AHEAD, R)):
            pending.append(self._row(bases, j, offs))
        for ci in cutlass.range_constexpr(len(self.chunks)):
            c0, n = self.chunks[ci]
            for k in cutlass.range_constexpr(32):
                acc[k] = mul_rn(acc[k], corrs[ci])
            for r in cutlass.range_constexpr(n):
                j = c0 + r
                if cutlass.const_expr(j + self.AHEAD < R):
                    pending.append(self._row(bases, j + self.AHEAD, offs))
                cur = pending[j]
                for si in cutlass.range_constexpr(4):
                    for pq in cutlass.range_constexpr(4):
                        k = si * 8 + 2 * pq
                        acc[k] = fma_rn(ws[j], lo(cur[si][pq]), acc[k])
                        acc[k + 1] = fma_rn(ws[j], hi(cur[si][pq]), acc[k + 1])
        # ---- the output norm
        inv = rcp_ftz(run_sum)
        sx = Float32(0.0)
        sy = Float32(0.0)
        for si in cutlass.range_constexpr(4):
            for pq in cutlass.range_constexpr(4):
                k = si * 8 + 2 * pq
                nsx = fma_rn(acc[k], acc[k], sx)
                nsy = fma_rn(acc[k + 1], acc[k + 1], sy)
                if cutlass.const_expr(si == 3):
                    sx = nsx if own3 else sx
                    sy = nsy if own3 else sy
                else:
                    sx, sy = nsx, nsy
        ssq = warp_sum(add_ftz(sx, sy))
        if lane == 0:
            part[2 * 9 * AGG_WARPS + warp] = ssq
        cute.arch.barrier()
        tot = Float32(0.0)
        for w in cutlass.range_constexpr(AGG_WARPS):
            tot = add_ftz(tot, part[2 * 9 * AGG_WARPS + w])
        tq = mul_ftz(inv, mul_ftz(inv, tot))
        scale = mul_ftz(inv, rsqrt_ftz(fma_ftz(tq, Float32(INV_DIM), eps)))
        owv = [ld_v4(Int64(ow.toint()) + offs[si]) for si in range(4)]
        out_row = Int64(out.toint()) + Int64(t) * row_bytes
        for si in cutlass.range_constexpr(4):
            wv = []
            for pq in cutlass.range_constexpr(4):
                k = si * 8 + 2 * pq
                wv.append(pack(mul_rn(mul_rn(acc[k], scale), lo(owv[si][pq])),
                               mul_rn(mul_rn(acc[k + 1], scale), hi(owv[si][pq]))))
            if cutlass.const_expr(si == 3):
                if own3:
                    st_v4(out_row + offs[si], wv[0], wv[1], wv[2], wv[3])
            else:
                st_v4(out_row + offs[si], wv[0], wv[1], wv[2], wv[3])


# ---------------------------------------------------------------- the DCP exchange
class Arrive:
    """This rank's attention grids completed (PDL wait): release to every rank, wait for all eight."""

    @cute.jit
    def __call__(self, flags: Int64, flags_mc: Int64, epochs: Int64, stream: cuda.CUstream):
        self.kernel(flags, flags_mc, epochs).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, flags: Int64, flags_mc: Int64, epochs: Int64):
        tid, _, _ = cute.arch.thread_idx()
        griddep_wait()
        # the combine's CTAs may become resident during the meeting (they wait for this grid's completion)
        griddep_launch()
        # the producer grids' stores (remote ones in window mode) system-wide before the release
        if tid == 0:
            fence_sys()
        meet(flags, flags_mc, epochs, Int32(0))


class Copy:
    """send [8, N, 12, 514] (packed, local) -> chunk p into rank p's receive block ``rank`` (peers[p] + rank BLK),
    16-byte loads / stores, COPY_UNROLL in flight per thread; then CTA 0 .. G - 1 meet (each meeting slot c is CTA
    c of every rank, so a rank's grid completes once every rank's pushes completed)."""

    @cute.jit
    def __call__(self, send: Int64, peers: cute.Pointer, block_bytes: Int64, rank: Int32, chunk_bytes: Int32,
                 flags: Int64, flags_mc: Int64, epochs: Int64, stream: cuda.CUstream):
        self.kernel(send, peers, block_bytes, rank, chunk_bytes, flags, flags_mc, epochs).launch(
            grid=(COPY_CTAS, 1, 1), block=(COPY_THREADS, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, send: Int64, peers: cute.Pointer, block_bytes: Int64, rank: Int32, chunk_bytes: Int32,
               flags: Int64, flags_mc: Int64, epochs: Int64):
        c, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        addr = cute.make_tensor(peers, cute.make_layout(8))
        griddep_wait()
        griddep_launch()
        vecs = chunk_bytes // 16
        step = COPY_CTAS * COPY_THREADS
        for p in cutlass.range_constexpr(8):
            src = send + Int64(p) * Int64(chunk_bytes)
            dst = addr[p] + Int64(rank) * block_bytes
            v = c * COPY_THREADS + tid
            while v + (COPY_UNROLL - 1) * step < vecs:
                vals = []
                for u in cutlass.range_constexpr(COPY_UNROLL):
                    vals.append(ld_v4_strong(src + Int64(v + u * step) * 16))
                for u in cutlass.range_constexpr(COPY_UNROLL):
                    st_v4(dst + Int64(v + u * step) * 16, *vals[u])
                v += COPY_UNROLL * step
            while v < vecs:
                w = ld_v4_strong(src + Int64(v) * 16)
                st_v4(dst + Int64(v) * 16, *w)
                v += step
        meet(flags, flags_mc, epochs, c)


# ---------------------------------------------------------------- all-reduces over NVLS
class ReduceX:
    """x = allreduce(partial) + h in place in the symmetric buffer (``buf_mc``: its multicast address); CTA b owns
    row rank * N / 8 + b."""

    @cute.jit
    def __call__(self, buf_mc: Int64, h: Int64, rows: Int32, rank: Int32, flags: Int64, flags_mc: Int64,
                 epochs: Int64, stream: cuda.CUstream):
        self.kernel(buf_mc, h, rows, rank, flags, flags_mc, epochs).launch(
            grid=(rows // 8, 1, 1), block=(ROW_THREADS, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, buf_mc: Int64, h: Int64, rows: Int32, rank: Int32, flags: Int64, flags_mc: Int64,
               epochs: Int64):
        b, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        row = rank * (rows // 8) + b
        row_off = Int64(row) * (HIDDEN * 2)
        # h is this call's input (complete before the layer's first kernel): loaded ahead of the wait
        hv = []
        for k in cutlass.range_constexpr(4):
            hv.append(ld_v4_strong(h + row_off + Int64(k * ROW_THREADS + tid) * 16))
        griddep_wait()
        griddep_launch()
        meet(flags, flags_mc, epochs, b, False)
        sums = []
        for k in cutlass.range_constexpr(4):
            sums.append(mc_ld_reduce_bf16x8(buf_mc + row_off + Int64(k * ROW_THREADS + tid) * 16))
        for k in cutlass.range_constexpr(4):
            wv = []
            for w in cutlass.range_constexpr(4):
                wv.append(pack(lo(sums[k][w]) + lo(hv[k][w]), hi(sums[k][w]) + hi(hv[k][w])))
            mc_st_v4(buf_mc + row_off + Int64(k * ROW_THREADS + tid) * 16, wv[0], wv[1], wv[2], wv[3])
        meet(flags, flags_mc, epochs, b + 128)


class ReduceMoE:
    """shared = allreduce(shared partial), latent = RMSNorm(allreduce(latent partial)) * norm_w, both in place;
    CTA b < N / 8 owns latent row rank N / 8 + b, CTA N / 8 + b the same shared row."""

    @cute.jit
    def __call__(self, lat_mc: Int64, sh_mc: Int64, norm_w: Int64, rows: Int32, rank: Int32, flags: Int64,
                 flags_mc: Int64, epochs: Int64, stream: cuda.CUstream):
        self.kernel(lat_mc, sh_mc, norm_w, rows, rank, flags, flags_mc, epochs).launch(
            grid=(rows // 4, 1, 1), block=(ROW_THREADS, 1, 1), smem=4 * 4 * (ROW_THREADS // 32) + 64,
            stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, lat_mc: Int64, sh_mc: Int64, norm_w: Int64, rows: Int32, rank: Int32, flags: Int64,
               flags_mc: Int64, epochs: Int64):
        b, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        smem = utils.SmemAllocator()
        scratch = smem.allocate_tensor(Float32, cute.make_layout(4 * (ROW_THREADS // 32)), byte_alignment=16)
        own = rows // 8
        griddep_wait()
        griddep_launch()
        meet(flags, flags_mc, epochs, b, False)
        if b < own:
            row_off = Int64(rank * own + b) * (LATENT * 2)
            sums = []
            for k in cutlass.range_constexpr(2):
                sums.append(mc_ld_reduce_bf16x8(lat_mc + row_off + Int64(k * ROW_THREADS + tid) * 16))
            wts = []
            for k in cutlass.range_constexpr(2):
                wts.append(ld_v4(norm_w + Int64(k * ROW_THREADS + tid) * 16))
            sq = Float32(0.0)
            for k in cutlass.range_constexpr(2):
                for w in cutlass.range_constexpr(4):
                    a = lo(sums[k][w])
                    c = hi(sums[k][w])
                    sq += a * a + c * c
            sq, _ = block_sum2(sq, Float32(0.0), scratch, Int32(0), ROW_THREADS // 32)
            f = rsqrt(sq * Float32(1.0 / LATENT) + Float32(EPS))
            for k in cutlass.range_constexpr(2):
                wv = []
                for w in cutlass.range_constexpr(4):
                    wv.append(pack(lo(sums[k][w]) * f * lo(wts[k][w]), hi(sums[k][w]) * f * hi(wts[k][w])))
                mc_st_v4(lat_mc + row_off + Int64(k * ROW_THREADS + tid) * 16, wv[0], wv[1], wv[2], wv[3])
        else:
            row_off = Int64(rank * own + b - own) * (HIDDEN * 2)
            sums = []
            for k in cutlass.range_constexpr(4):
                sums.append(mc_ld_reduce_bf16x8(sh_mc + row_off + Int64(k * ROW_THREADS + tid) * 16))
            for k in cutlass.range_constexpr(4):
                mc_st_v4(sh_mc + row_off + Int64(k * ROW_THREADS + tid) * 16, *sums[k])
        meet(flags, flags_mc, epochs, b + 128)


# ---------------------------------------------------------------- the W_UV-first exchange (K3_A2A=uv)
@dsl_user_op
def ld_f32_cg(addr, *, loc=None, ip=None) -> Float32:
    """4-byte load through L2 (data another GPU wrote, read after a meeting)."""
    return Float32(_asm(T.f32(), [_i64(addr, loc, ip)], "ld.global.cg.f32 $0, [$1];", "=f,l", loc=loc, ip=ip))


@dsl_user_op
def as_f32(w, *, loc=None, ip=None) -> Float32:
    """The FP32 whose bits are the word ``w``."""
    return Float32(_asm_pure(T.f32(), [_i32(w, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def div_rn(a, b, *, loc=None, ip=None) -> Float32:
    return _op("div.rn.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def rcp_approx(x, *, loc=None, ip=None) -> Float32:
    """rcp.approx.f32 (no flush), as uvgate_cute._rcp."""
    return _op("rcp.approx.f32 $0, $1;", x, loc=loc, ip=ip)


UV_REC = 528                       # BF16 per attention record (512 partial + the FP32 LSE + padding)
UV_V = 128                         # W_UV output features per head
UV_TB = 16                         # tokens per CombGate CTA


class CombGate:
    """The owner's half of the W_UV-first DCP exchange.  Every rank s projected its own normalized partial of every
    (head h, token t) through W_UV before the exchange (uv_s[h][t][128], BF16, op_mla.run_uvsend), and kept the
    record's LSE (rec_s, head-major records: (h * N + t) * 528 BF16, the FP32 LSE at BF16 512).  CTA (j, token
    block) of rank r pulls heads 12 r + j of its 16 tokens from the 8 ranks' symmetric buffers and computes, in
    CombineT's arithmetic (NaN / +inf LSE -> -inf, weights exp(lse - max) in rank order, the FP32 sum over the
    ranks divided by the weight sum), o = bf16(sum_s w_s uv_s / sum_s w_s), then UvGate's gate
    x[t, 128 j + v] = bf16(o * bf16(sigmoid(bf16(g32[t, 128 j + v])))) and re-zeroes g32 (the g_proj split-K sum's
    accumulator) -- W_UV commuted with the LSE combine: one BF16 rounding of each rank's projected partial instead of
    one of the combined 512-wide row.  256 threads: thread (token tl = tid / 16, vector c = tid % 16) owns features
    8 c .. 8 c + 7 of token t0 + tl."""

    @cute.jit
    def __call__(self, uv_peers: cute.Pointer, rec_peers: cute.Pointer, g32: Int64, x: Int64, rows: Int32,
                 rank: Int32, stream: cuda.CUstream):
        blocks = (rows + UV_TB - 1) // UV_TB
        self.kernel(uv_peers, rec_peers, g32, x, rows, rank).launch(
            grid=(12 * blocks, 1, 1), block=(256, 1, 1), smem=UV_TB * 8 * 4 + 64, stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, uv_peers: cute.Pointer, rec_peers: cute.Pointer, g32: Int64, x: Int64, rows: Int32,
               rank: Int32):
        u, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        j = u % 12
        t0 = (u // 12) * UV_TB
        uvp = cute.make_tensor(uv_peers, cute.make_layout(8))
        rcp_ = cute.make_tensor(rec_peers, cute.make_layout(8))
        smem = utils.SmemAllocator()
        lse_s = smem.allocate_tensor(Float32, cute.make_layout(UV_TB * 8), byte_alignment=16)
        h = rank * 12 + j
        tl = tid // 16
        c = tid - tl * 16
        t = t0 + tl
        # rows past the batch read the last valid row (unconditional loads, predicated stores)
        tc = cutlass.min(t, rows - 1)
        row = Int64(h) * Int64(rows) + Int64(tc)
        g_off = (Int64(tc) * 1536 + Int64(j * UV_V + c * 8)) * 4
        griddep_wait()
        griddep_launch()
        # the 8 ranks' projected records first: their remote round trip overlaps the LSEs' (below)
        vals = []
        for sidx in cutlass.range_constexpr(8):
            vals.append(ld_v4_strong(Int64(uvp[sidx]) + (row * UV_V + Int64(c * 8)) * 2))
        gv = [ld_v4_strong(g32 + g_off), ld_v4_strong(g32 + g_off + 16)]
        # the 16 tokens' LSEs from the 8 ranks' records (thread < 128: token tid / 8, rank tid % 8)
        if tid < UV_TB * 8:
            tl2 = tid // 8
            src = tid - tl2 * 8
            t2 = t0 + tl2
            val = Float32(-math.inf)
            if t2 < rows:
                val = ld_f32_cg(Int64(rcp_[src]) + ((Int64(h) * Int64(rows) + Int64(t2)) * UV_REC + 512) * 2)
            lse_s[tid] = val
        cute.arch.barrier()
        if t < rows:
            neg_inf = Float32(-math.inf)
            lse = []
            m = neg_inf
            for sidx in cutlass.range_constexpr(8):
                v = lse_s[tl * 8 + sidx]
                if cute.math.isnan(v) or v == Float32(math.inf):
                    v = neg_inf
                lse.append(v)
                m = cute.arch.fmax(m, v)
            if m == neg_inf:
                m = Float32(0.0)
            wsum = Float32(0.0)
            wts = []
            for sidx in cutlass.range_constexpr(8):
                wv = cute.math.exp2((lse[sidx] - m) * Float32(LOG2_E), fastmath=True)
                wts.append(wv)
                wsum = wsum + wv
            outw = []
            for q in cutlass.range_constexpr(4):
                a0 = Float32(0.0)
                a1 = Float32(0.0)
                for sidx in cutlass.range_constexpr(8):
                    a0 = a0 + wts[sidx] * lo(vals[sidx][q])
                    a1 = a1 + wts[sidx] * hi(vals[sidx][q])
                o0 = bf16_round(div_rn(a0, wsum))
                o1 = bf16_round(div_rn(a1, wsum))
                gs = []
                for e in cutlass.range_constexpr(2):
                    gw = gv[(2 * q + e) // 4][(2 * q + e) % 4]
                    gb = bf16_round(as_f32(gw))
                    sg = rcp_approx(Float32(1.0) + cute.math.exp2(-gb * Float32(LOG2_E), fastmath=True))
                    gs.append(bf16_round(sg))
                outw.append(pack(o0 * gs[0], o1 * gs[1]))
            x_off = (Int64(t) * 1536 + Int64(j * UV_V + c * 8)) * 2
            st_v4(x + x_off, outw[0], outw[1], outw[2], outw[3])
            z = Int32(0)
            st_v4(g32 + g_off, z, z, z, z)
            st_v4(g32 + g_off + 16, z, z, z, z)


# ---------------------------------------------------------------- host side
def ptr(tensor, dtype=BFloat16):
    return make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


def stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


@functools.cache
def compiled(kind, parameter=0):
    null_bf = make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16)
    null_long = make_ptr(Int64, 0, cute.AddressSpace.gmem, assumed_align=16)
    fake = cute.runtime.make_fake_stream()
    I64, I32 = Int64(0), Int32(0)
    if kind == "aggregate":
        return cute.compile(Aggregate(parameter), null_bf, null_bf, null_bf, null_bf, null_bf, I32, fake)
    if kind == "arrive":
        return cute.compile(Arrive(), I64, I64, I64, fake)
    if kind == "copy":
        return cute.compile(Copy(), I64, null_long, I64, I32, I32, I64, I64, I64, fake)
    if kind == "reduce_x":
        return cute.compile(ReduceX(), I64, I64, I32, I32, I64, I64, I64, fake)
    if kind == "reduce_moe":
        return cute.compile(ReduceMoE(), I64, I64, I64, I32, I32, I64, I64, I64, fake)
    if kind == "comb_gate":
        return cute.compile(CombGate(), null_long, null_long, I64, I64, I32, I32, fake)
    raise ValueError(kind)


class Symmetric:
    """A torch symmetric-memory buffer: this rank's tensor, every rank's address, the multicast address."""

    def __init__(self, target, nbytes, dtype=torch.bfloat16):
        from torch._C._distributed_c10d import _SymmetricMemory

        elements = nbytes // torch.empty((), dtype=dtype).element_size()
        with torch.inference_mode(False):
            self.tensor = _SymmetricMemory.empty_strided_p2p((elements,), [1], dtype, target.device,
                                                             target.group_name)
        self.handle = _SymmetricMemory.rendezvous(self.tensor)
        self.peers = [int(p) for p in self.handle.buffer_ptrs]
        self.mc = int(self.handle.multicast_ptr)
        if not self.mc:
            raise RuntimeError("NVLS multicast is required")
        self.peers_dev = torch.tensor(self.peers, dtype=torch.int64, device=target.device)


class Flags:
    """One collective's meeting words (symmetric, zeroed once) and this rank's per-slot epochs (local)."""

    def __init__(self, target):
        self.sym = Symmetric(target, SLOTS * SLOT_BYTES, torch.int32)
        self.sym.tensor.zero_()
        self.epochs = torch.zeros(SLOTS, dtype=torch.int32, device=target.device)
        self.args = (Int64(self.sym.tensor.data_ptr()), Int64(self.sym.mc), Int64(self.epochs.data_ptr()))
