"""Attention-residual aggregation of the K3 layer (SGLang's attn_res_fused_tma math), CuTe DSL, v2 of k3_agg.py:

    rows    = bank[t, 0 .. nvb - 1], prefix[t]                          (R = nvb + 1 rows of 7168 per token)
    score_j = (row_j . cw) * rsqrt(mean(row_j^2) + eps)                 (cw = bf16(res_norm * res_proj))
    out[t]  = bf16(RMSNorm(sum_j softmax(score)_j row_j) * ow)          (FP32 throughout, one rounding)

Persistent CTAs (at most one per SM), 15 warps. Warp 14 (one lane) streams every row of the CTA's tokens (token =
blockIdx + k * gridDim) into a ring of SLOTS 14 KB smem slots, one bulk copy per row on the slot's full barrier; the
bank rows of the first ring fill go before griddepcontrol.wait (the bank is a call input no kernel writes), every
prefix row after it. Warps 0-13 (448 threads, two 16-byte vectors = 16 columns of each row per thread) take each
token in two passes over its smem rows: per row the sum of squares and the dot with cw (packed f32x2 FMAs on two
accumulator pairs each: no long dependent chains), one CTA reduction for all 2R values, the softmax weights; then
the weighted sum (each slot released after its second read), its sum of squares, a CTA reduction, and the scaled
BF16 row stored with 16-byte stores. k3_agg.py (7 consumer warps, scalar FMA chains, cw re-converted per row) was
consumer-bound at nvb 8: ~15 us per call at bs48 vs a ~7 us HBM floor.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import make_ptr

from .k3_agg import (bulk_g2s, ex2, griddep_launch, griddep_wait, hi, ld_global_nc_v4, ld_shared_f32, ld_shared_v4,
                    lo, mbar_arrive, mbar_expect_tx, mbar_init, mbar_init_fence, mbar_wait, pack, rcp, rsqrt,
                    st_global_v4, st_shared_f32)

HIDDEN = 7168
ROW_BYTES = HIDDEN * 2
CONSUMER_WARPS = 14
CONSUMERS = CONSUMER_WARPS * 32          # 448 threads x 2 vectors x 8 columns = 7168
THREADS = CONSUMERS + 32
VECS = HIDDEN // (CONSUMERS * 8)         # 2
WORDS = VECS * 4                         # 8 packed BF16 pairs per thread per row
SLOTS = 15
EPS = 1e-5
LOG2E = 1.4426950408889634
BAR_CONSUMERS = 1


def _fma2(a, b, c):
    return cute.arch.fma_packed_f32x2(a, b, c)


def _mul2(a, b):
    return cute.arch.mul_packed_f32x2(a, b)


class Aggregate2:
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
            red2: cute.struct.MemRange[cutlass.Float32, CONSUMER_WARPS]
            buf: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, SLOTS * ROW_BYTES], 128]

        self.storage = Storage
        self.kernel(prefix, bank, cw, ow, out, n_tok).launch(grid=[grid, 1, 1], block=[THREADS, 1, 1],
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
        st = utils.SmemAllocator().allocate(self.storage)
        full0 = Int32(st.full.data_ptr().toint())
        empty0 = Int32(st.empty.data_ptr().toint())
        red1 = Int32(st.red1.data_ptr().toint())
        red2 = Int32(st.red2.data_ptr().toint())
        buf = Int32(st.buf.data_ptr().toint())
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
            # ---- consumers: 448 threads, columns (c * 448 + tid) * 8 .. + 8 for c < 2
            cwf = []
            owv = []
            for c in cutlass.range_constexpr(VECS):
                off = (c * CONSUMERS + tid) * 16
                wv = ld_global_nc_v4(Int64(cw.toint()) + off)
                for q in cutlass.range_constexpr(4):
                    cwf.append((lo(wv[q]), hi(wv[q])))
                owv.extend(ld_global_nc_v4(Int64(ow.toint()) + off))
            griddep_wait()
            zero2 = (Float32(0.0), Float32(0.0))
            k0 = Int32(0)
            for lt in cutlass.range(my_tok, unroll=1):
                tok = bid + lt * grid
                part = []
                for j in cutlass.range_constexpr(R):
                    k = k0 + j
                    u = k // SLOTS
                    slot = k - u * SLOTS
                    mbar_wait(full0 + slot * 8, u & 1)
                    base = buf + slot * ROW_BYTES + tid * 16
                    ws = []
                    for c in cutlass.range_constexpr(VECS):
                        ws.extend(ld_shared_v4(base + c * CONSUMERS * 16))
                    ss = [zero2, zero2]
                    dt = [zero2, zero2]
                    for q in cutlass.range_constexpr(WORDS):
                        x2 = (lo(ws[q]), hi(ws[q]))
                        ss[q & 1] = _fma2(x2, x2, ss[q & 1])
                        dt[q & 1] = _fma2(x2, cwf[q], dt[q & 1])
                    part.append((ss[0][0] + ss[0][1]) + (ss[1][0] + ss[1][1]))
                    part.append((dt[0][0] + dt[0][1]) + (dt[1][0] + dt[1][1]))
                for i in cutlass.range_constexpr(2 * R):
                    part[i] = cute.arch.warp_reduction_sum(part[i])
                if lane == 0:
                    for i in cutlass.range_constexpr(2 * R):
                        st_shared_f32(red1 + (warp * 2 * R + i) * 4, part[i])
                cute.arch.barrier(barrier_id=BAR_CONSUMERS, number_of_threads=CONSUMERS)
                tot = Float32(0.0)
                if lane < 2 * R:
                    for w14 in cutlass.range_constexpr(CONSUMER_WARPS):
                        tot = tot + ld_shared_f32(red1 + (w14 * 2 * R + lane) * 4)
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
                acc = [zero2] * WORDS
                for j in cutlass.range_constexpr(R):
                    k = k0 + j
                    u = k // SLOTS
                    slot = k - u * SLOTS
                    base = buf + slot * ROW_BYTES + tid * 16
                    ws = []
                    for c in cutlass.range_constexpr(VECS):
                        ws.extend(ld_shared_v4(base + c * CONSUMERS * 16))
                    mbar_arrive(empty0 + slot * 8)
                    w2 = (wt[j], wt[j])
                    for q in cutlass.range_constexpr(WORDS):
                        acc[q] = _fma2(w2, (lo(ws[q]), hi(ws[q])), acc[q])
                k0 = k0 + R
                sq = [zero2, zero2]
                for q in cutlass.range_constexpr(WORDS):
                    sq[q & 1] = _fma2(acc[q], acc[q], sq[q & 1])
                sqs = cute.arch.warp_reduction_sum((sq[0][0] + sq[0][1]) + (sq[1][0] + sq[1][1]))
                if lane == 0:
                    st_shared_f32(red2 + warp * 4, sqs)
                cute.arch.barrier(barrier_id=BAR_CONSUMERS, number_of_threads=CONSUMERS)
                total_sq = Float32(0.0)
                for w14 in cutlass.range_constexpr(CONSUMER_WARPS):
                    total_sq = total_sq + ld_shared_f32(red2 + w14 * 4)
                inv = rcp(zsum)
                scale = inv * rsqrt(total_sq * inv * inv * Float32(1.0 / HIDDEN) + Float32(EPS))
                s2 = (scale, scale)
                obase = Int64(out.toint()) + Int64(tok) * ROW_BYTES + tid * 16
                for c in cutlass.range_constexpr(VECS):
                    o = []
                    for q in cutlass.range_constexpr(4):
                        i = 4 * c + q
                        y = _mul2(_mul2(acc[i], s2), (lo(owv[i]), hi(owv[i])))
                        o.append(pack(y[0], y[1]))
                    st_global_v4(obase + c * CONSUMERS * 16, o[0], o[1], o[2], o[3])


_COMPILED = {}
_SMS = {}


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
    if nvb not in _COMPILED:
        _COMPILED[nvb] = cute.compile(Aggregate2(nvb), *args)
    _COMPILED[nvb](*args)
    return out
