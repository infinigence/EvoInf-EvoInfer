"""Attention-residual aggregation of the K3 layer (SGLang's attn_res_fused_tma math), CuTe DSL:

    rows    = bank[t, 0 .. nvb - 1], prefix[t]                          (R = nvb + 1 rows of 7168 per token)
    score_j = (row_j . cw) * rsqrt(mean(row_j^2) + eps)                 (cw = bf16(res_norm * res_proj))
    out[t]  = bf16(RMSNorm(sum_j softmax(score)_j row_j) * ow)          (FP32 throughout, one rounding)

Persistent CTAs (at most one per SM), 8 warps. Warp 7 (one lane) streams every row of the CTA's tokens (token =
blockIdx + k * gridDim) into a ring of SLOTS 14 KB smem slots, one bulk copy per row on the slot's full barrier. The
bank rows of the first ring fill are issued before griddepcontrol.wait (the bank is a call input no kernel of the layer
writes), every prefix row after it (the previous kernel writes the prefix). Warps 0-6 (224 threads, 32 columns each =
four 16-byte vectors per row) take each token in two passes over its smem rows: per row the sum of squares and the dot
with cw, one CTA reduction for all R rows, softmax weights; then the weighted sum (each slot released after its second
read), its sum of squares, one more CTA reduction, and the scaled BF16 row stored with 16-byte stores.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

HIDDEN = 7168
ROW_BYTES = HIDDEN * 2
CONSUMER_WARPS = 7
CONSUMERS = CONSUMER_WARPS * 32          # 224 threads x 4 vectors x 8 columns = 7168
THREADS = CONSUMERS + 32
VECS = HIDDEN // (CONSUMERS * 8)         # 4
SLOTS = 15                               # 15 x 14 KB = 210 KB of row slots
EPS = 1e-5
LOG2E = 1.4426950408889634
BAR_CONSUMERS = 1


def _asm(res, ops, s, cons, *, loc=None, ip=None):
    return llvm.inline_asm(res, ops, s, cons, has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


def _pure(res, ops, s, cons, *, loc=None, ip=None):
    return llvm.inline_asm(res, ops, s, cons, has_side_effects=False, asm_dialect=0, loc=loc, ip=ip)


def _v(x, ty, loc, ip):
    return ty(x).ir_value(loc=loc, ip=ip)


@dsl_user_op
def griddep_wait(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "", loc=loc, ip=ip)


@dsl_user_op
def griddep_launch(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.launch_dependents;", "", loc=loc, ip=ip)


@dsl_user_op
def mbar_init(addr, count, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int32, loc, ip), _v(count, Int32, loc, ip)], "mbarrier.init.shared::cta.b64 [$0], $1;",
         "r,r", loc=loc, ip=ip)


@dsl_user_op
def mbar_init_fence(*, loc=None, ip=None):
    _asm(None, [], "fence.mbarrier_init.release.cluster;", "", loc=loc, ip=ip)


@dsl_user_op
def mbar_expect_tx(addr, nbytes, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int32, loc, ip), _v(nbytes, Int32, loc, ip)],
         "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r", loc=loc, ip=ip)


@dsl_user_op
def mbar_arrive(addr, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int32, loc, ip)], "mbarrier.arrive.shared::cta.b64 _, [$0];", "r", loc=loc, ip=ip)


@dsl_user_op
def mbar_wait(addr, parity, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int32, loc, ip), _v(parity, Int32, loc, ip)],
         "{\n\t.reg .pred p;\n\tLAB_WAIT:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1;\n\t"
         "@!p bra LAB_WAIT;\n\t}", "r,r", loc=loc, ip=ip)


@dsl_user_op
def bulk_g2s(dst, src, nbytes, mbar, *, loc=None, ip=None):
    _asm(None, [_v(dst, Int32, loc, ip), _v(src, Int64, loc, ip), _v(nbytes, Int32, loc, ip),
                _v(mbar, Int32, loc, ip)],
         "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];", "r,l,r,r",
         loc=loc, ip=ip)


@dsl_user_op
def ld_shared_v4(addr, *, loc=None, ip=None):
    st = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
    r = _asm(st, [_v(addr, Int32, loc, ip)], "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r",
             loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), r, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_global_nc_v4(addr, *, loc=None, ip=None):
    st = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
    r = _pure(st, [_v(addr, Int64, loc, ip)], "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
              loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), r, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def st_global_v4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int64, loc, ip)] + [_v(x, Int32, loc, ip) for x in (a, b, c, d)],
         "st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", loc=loc, ip=ip)


@dsl_user_op
def st_shared_f32(addr, val, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int32, loc, ip), _v(val, Float32, loc, ip)], "st.shared.f32 [$0], $1;", "r,f",
         loc=loc, ip=ip)


@dsl_user_op
def ld_shared_f32(addr, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_v(addr, Int32, loc, ip)], "ld.shared.f32 $0, [$1];", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def lo(w, *, loc=None, ip=None) -> Float32:
    """The low BF16 of a packed pair as FP32."""
    return Float32(_pure(T.f32(), [_v(w, Int32, loc, ip)], "shl.b32 $0, $1, 16;", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def hi(w, *, loc=None, ip=None) -> Float32:
    """The high BF16 of a packed pair as FP32."""
    return Float32(_pure(T.f32(), [_v(w, Int32, loc, ip)], "and.b32 $0, $1, 0xffff0000;", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def pack(a, b, *, loc=None, ip=None) -> Int32:
    """Two FP32 -> one packed BF16 pair (a low), round to nearest."""
    return Int32(_pure(T.i32(), [_v(b, Float32, loc, ip), _v(a, Float32, loc, ip)], "cvt.rn.bf16x2.f32 $0, $1, $2;",
                       "=r,f,f", loc=loc, ip=ip))


@dsl_user_op
def rsqrt(x, *, loc=None, ip=None) -> Float32:
    return Float32(_pure(T.f32(), [_v(x, Float32, loc, ip)], "rsqrt.approx.f32 $0, $1;", "=f,f", loc=loc, ip=ip))


@dsl_user_op
def ex2(x, *, loc=None, ip=None) -> Float32:
    return Float32(_pure(T.f32(), [_v(x, Float32, loc, ip)], "ex2.approx.f32 $0, $1;", "=f,f", loc=loc, ip=ip))


@dsl_user_op
def rcp(x, *, loc=None, ip=None) -> Float32:
    return Float32(_pure(T.f32(), [_v(x, Float32, loc, ip)], "rcp.approx.f32 $0, $1;", "=f,f", loc=loc, ip=ip))


class Aggregate:
    """One compiled kernel per nvb (1 .. 8)."""

    def __init__(self, nvb: int):
        assert 1 <= nvb <= 8
        self.nvb = nvb
        self.R = nvb + 1

    @cute.jit
    def __call__(self, prefix: cute.Pointer, bank: cute.Pointer, cw: cute.Pointer, ow: cute.Pointer,
                 out: cute.Pointer, n_tok: Int32, grid: Int32, stream: cuda.CUstream):
        R = self.R

        @cute.struct
        class Storage:
            full: cute.struct.MemRange[cutlass.Int64, SLOTS]
            empty: cute.struct.MemRange[cutlass.Int64, SLOTS]
            red1: cute.struct.MemRange[cutlass.Float32, CONSUMER_WARPS * 2 * R]
            red2: cute.struct.MemRange[cutlass.Float32, 8]
            buf: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, SLOTS * ROW_BYTES], 128]

        self.storage = Storage
        kw = {"preferred_smem_carveout": CARVEOUT} if CARVEOUT >= 0 else {}
        self.kernel(prefix, bank, cw, ow, out, n_tok).launch(grid=[grid, 1, 1], block=[THREADS, 1, 1], **kw,
                                                             stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, prefix: cute.Pointer, bank: cute.Pointer, cw: cute.Pointer, ow: cute.Pointer,
               out: cute.Pointer, n_tok: Int32):
        R, nvb = self.R, self.nvb
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        bid, _, _ = cute.arch.block_idx()
        grid, _, _ = cute.arch.grid_dim()
        smem = utils.SmemAllocator()
        st = smem.allocate(self.storage)
        full0 = Int32(st.full.data_ptr().toint())
        empty0 = Int32(st.empty.data_ptr().toint())
        red1 = Int32(st.red1.data_ptr().toint())
        red2 = Int32(st.red2.data_ptr().toint())
        buf = Int32(st.buf.data_ptr().toint())
        # this CTA's tokens: bid, bid + grid, ...
        my_tok = (n_tok - bid + grid - 1) // grid
        total = my_tok * R
        if tid == 0:
            for s in cutlass.range_constexpr(SLOTS):
                mbar_init(full0 + s * 8, 1)
                mbar_init(empty0 + s * 8, CONSUMERS)
            mbar_init_fence()
        cute.arch.sync_threads()
        griddep_launch()

        if warp == CONSUMER_WARPS:
            if lane == 0:
                # ---- producer: bank rows of the first ring fill before the PDL wait, then everything else in order
                pre = cutlass.min(total, SLOTS)
                for k in cutlass.range(pre, unroll=1):
                    lt = k // R
                    j = k - lt * R
                    if j < nvb:
                        tok = bid + lt * grid
                        mbar_expect_tx(full0 + k * 8, ROW_BYTES)
                        bulk_g2s(buf + k * ROW_BYTES, Int64(bank.toint()) + (Int64(tok) * 8 + j) * ROW_BYTES,
                                 ROW_BYTES, full0 + k * 8)
                griddep_wait()
                for k in cutlass.range(total, unroll=1):
                    lt = k // R
                    j = k - lt * R
                    tok = bid + lt * grid
                    u = k // SLOTS
                    slot = k - u * SLOTS
                    src = Int64(prefix.toint()) + Int64(tok) * ROW_BYTES
                    if j < nvb:
                        src = Int64(bank.toint()) + (Int64(tok) * 8 + j) * ROW_BYTES
                    if k < SLOTS:
                        if j == nvb:
                            mbar_expect_tx(full0 + slot * 8, ROW_BYTES)
                            bulk_g2s(buf + slot * ROW_BYTES, src, ROW_BYTES, full0 + slot * 8)
                    else:
                        mbar_wait(empty0 + slot * 8, (u - 1) & 1)
                        mbar_expect_tx(full0 + slot * 8, ROW_BYTES)
                        bulk_g2s(buf + slot * ROW_BYTES, src, ROW_BYTES, full0 + slot * 8)
        else:
            # ---- consumers: 224 threads, columns (c * 224 + tid) * 8 .. + 8 for c < 4
            cwv = []
            owv = []
            for c in cutlass.range_constexpr(VECS):
                off = (c * CONSUMERS + tid) * 16
                cwv.extend(ld_global_nc_v4(Int64(cw.toint()) + off))
                owv.extend(ld_global_nc_v4(Int64(ow.toint()) + off))
            griddep_wait()
            k0 = Int32(0)
            for lt in cutlass.range(my_tok, unroll=1):
                tok = bid + lt * grid
                # pass 1: sum of squares and dot with cw of every row
                part = []
                for j in cutlass.range_constexpr(R):
                    k = k0 + j
                    u = k // SLOTS
                    slot = k - u * SLOTS
                    mbar_wait(full0 + slot * 8, u & 1)
                    base = buf + slot * ROW_BYTES + tid * 16
                    ss = Float32(0.0)
                    dt = Float32(0.0)
                    for c in cutlass.range_constexpr(VECS):
                        w = ld_shared_v4(base + c * CONSUMERS * 16)
                        for q in cutlass.range_constexpr(4):
                            a, b = lo(w[q]), hi(w[q])
                            ss = ss + a * a + b * b
                            dt = dt + a * lo(cwv[4 * c + q]) + b * hi(cwv[4 * c + q])
                    part.append(ss)
                    part.append(dt)
                for i in cutlass.range_constexpr(2 * R):
                    part[i] = cute.arch.warp_reduction_sum(part[i])
                if lane == 0:
                    for i in cutlass.range_constexpr(2 * R):
                        st_shared_f32(red1 + (warp * 2 * R + i) * 4, part[i])
                cute.arch.barrier(barrier_id=BAR_CONSUMERS, number_of_threads=CONSUMERS)
                # lane i < 2R totals value i over the 7 warps, then every lane takes all of them
                tot = Float32(0.0)
                if lane < 2 * R:
                    for w7 in cutlass.range_constexpr(CONSUMER_WARPS):
                        tot = tot + ld_shared_f32(red1 + (w7 * 2 * R + lane) * 4)
                score = []
                for j in cutlass.range_constexpr(R):
                    ssj = cute.arch.shuffle_sync(tot, 2 * j)
                    dtj = cute.arch.shuffle_sync(tot, 2 * j + 1)
                    score.append(dtj * rsqrt(ssj * Float32(1.0 / HIDDEN) + Float32(EPS)))
                m = score[0]
                for j in cutlass.range_constexpr(1, R):
                    m = cute.arch.fmax(m, score[j])
                wt = []
                zsum = Float32(0.0)
                for j in cutlass.range_constexpr(R):
                    e = ex2((score[j] - m) * Float32(LOG2E))
                    wt.append(e)
                    zsum = zsum + e
                # pass 2: the weighted sum
                acc = [Float32(0.0)] * (VECS * 8)
                for j in cutlass.range_constexpr(R):
                    k = k0 + j
                    u = k // SLOTS
                    slot = k - u * SLOTS
                    base = buf + slot * ROW_BYTES + tid * 16
                    for c in cutlass.range_constexpr(VECS):
                        w = ld_shared_v4(base + c * CONSUMERS * 16)
                        for q in cutlass.range_constexpr(4):
                            acc[8 * c + 2 * q] = acc[8 * c + 2 * q] + wt[j] * lo(w[q])
                            acc[8 * c + 2 * q + 1] = acc[8 * c + 2 * q + 1] + wt[j] * hi(w[q])
                    mbar_arrive(empty0 + slot * 8)
                k0 = k0 + R
                sq = Float32(0.0)
                for i in cutlass.range_constexpr(VECS * 8):
                    sq = sq + acc[i] * acc[i]
                sq = cute.arch.warp_reduction_sum(sq)
                if lane == 0:
                    st_shared_f32(red2 + warp * 4, sq)
                cute.arch.barrier(barrier_id=BAR_CONSUMERS, number_of_threads=CONSUMERS)
                total_sq = Float32(0.0)
                for w7 in cutlass.range_constexpr(CONSUMER_WARPS):
                    total_sq = total_sq + ld_shared_f32(red2 + w7 * 4)
                inv = rcp(zsum)
                scale = inv * rsqrt(total_sq * inv * inv * Float32(1.0 / HIDDEN) + Float32(EPS))
                obase = Int64(out.toint()) + Int64(tok) * ROW_BYTES + tid * 16
                for c in cutlass.range_constexpr(VECS):
                    o = []
                    for q in cutlass.range_constexpr(4):
                        o.append(pack(acc[8 * c + 2 * q] * scale * lo(owv[4 * c + q]),
                                      acc[8 * c + 2 * q + 1] * scale * hi(owv[4 * c + q])))
                    st_global_v4(obase + c * CONSUMERS * 16, o[0], o[1], o[2], o[3])


_COMPILED = {}
_SMS = {}
# preferred shared-memory carve-out (percent, -1 = driver default) of the aggregation kernel (see k3_tail.CARVEOUT)
import os as _os
CARVEOUT = int(_os.environ.get("K3_AGG_CARVEOUT", "-1"))


def _ptr(t, dtype=cutlass.BFloat16):
    address = t if isinstance(t, int) else t.data_ptr()
    return make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=16)


def aggregate(prefix, bank, nvb, cw, ow, out):
    """out[N, 7168] = the aggregation of bank[:, :nvb] and prefix (all BF16, contiguous; bank [N, 8, 7168])."""
    n = prefix.shape[0]
    dev = prefix.device
    if dev not in _SMS:
        _SMS[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
    grid = min(n, _SMS[dev])
    stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (_ptr(prefix), _ptr(bank), _ptr(cw), _ptr(ow), _ptr(out), Int32(n), Int32(grid), stream)
    key = (nvb, CARVEOUT)
    if key not in _COMPILED:
        _COMPILED[key] = cute.compile(Aggregate(nvb), *args)
    _COMPILED[key](*args)
    return out
