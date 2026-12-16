"""The layer's two seams and its two collectives, CuTe-DSL, over symmetric memory -- v2 (lean signalling).

    SeamGather  grid (M,) x 256: row m of this rank r --
                  h = attn[m] + residual[m] (FP32), res_mid[m] = bf16(h), x = bf16(h rsqrt(mean h^2 + eps) w_post)
                  (sgl_kernel / FlashInfer fused_add_rmsnorm: the norm of the FP32 sum), stored by multimem.st into row
                  r M + m of the gather buffer G of every rank (one 16-byte NVLS store reaches the four GPUs). Each CTA
                  then adds 1 to counter A of every rank (multimem.red.release.sys: its rows are in every G); CTA 0
                  waits until A reaches the call's cumulative target T_A + 4 M and advances T_A: the grid completes once
                  every rank's rows are in this rank's G (the MoE after it waits for the grid).
    ReduceSeam  grid (M,) x 256: CTA 0 adds 1 to counter C of every rank (this rank's MoE partial P, written by the grid
                  before, is complete); every CTA waits until C reaches 4 (E + 1) (every partial complete; E the call
                  epoch), then row m: y = multimem.ld_reduce (FP32 accumulation of the four ranks' BF16 P rows r M + m,
                  one BF16 rounding: the reduce-scatter), h = res_mid[m] + y (FP32), residual_next[m] = bf16(h),
                  pre_next[m] = bf16(h rsqrt(mean h^2 + eps) w_next). The last CTA (local counter) advances E.

Ordering (single buffers, counters never reset, the same on every rank -- every rank runs the same calls): rank s
writes G of rank r in call k + 1 only after its ReduceSeam of call k saw C >= 4 (k + 1), i.e. after rank r's MoE of
call k completed; rank s's MoE writes P_s in call k + 1 only after its SeamGather saw rank r's rows of call k + 1, i.e.
after rank r's ReduceSeam of call k completed (every kernel of the chain waits for its predecessor before it ends).
"""
from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64

from .comm import (HID, THREADS, VPT, WARPS, _row_sumsq, atom_add_acq_rel_gpu, ld_relaxed_gpu, ld_v4, mc_ld_reduce_bf16x8,
                  mc_st_v4, pack_bf16x2, st_relaxed_gpu, st_v4, unpack_bf16x2, _asm, _fake)
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

# int32 word offsets
CNT_A = 0                                  # symmetric counters (128-byte lines of their own)
CNT_C = 32
FLAG_WORDS = 256
ST_EPOCH = 0                               # local state: the call epoch E
ST_TGT_A = 32                              # the gather's cumulative arrivals so far (sum of 4 M over the calls)
ST_CNT_C = 64                              # ReduceSeam's CTA counter (zero at rest)
ST_WORDS = 128


@dsl_user_op
def mc_red_add_release(addr: Int64, v: Int32, *, loc=None, ip=None):
    _asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
         "multimem.red.release.sys.global.add.u32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def ld_acquire_sys_u(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [Int64(addr).ir_value(loc=loc, ip=ip)], "ld.acquire.sys.global.u32 $0, [$1];",
                      "=r,l", loc, ip))


@cute.jit
def spin_reach(addr: Int64, target: Int32):
    """Spin until the counter at addr has reached target (wrap-safe: (int)(v - target) >= 0)."""
    v = ld_acquire_sys_u(addr)
    while (v - target) < Int32(0):
        v = ld_acquire_sys_u(addr)


class SeamGather:
    @cute.jit
    def __call__(self, attn: cute.Tensor, resid: cute.Tensor, w: cute.Tensor, res_mid: cute.Tensor, g_mc: Int64,
                 fl_mc: Int64, fl: Int64, st: Int64, rank: Int32, eps: Float32, rows: Int32, stream):
        self.kernel(attn, resid, w, res_mid, g_mc, fl_mc, fl, st, rank, eps, rows).launch(
            grid=[rows, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, attn: cute.Tensor, resid: cute.Tensor, w: cute.Tensor, res_mid: cute.Tensor, g_mc: Int64,
               fl_mc: Int64, fl: Int64, st: Int64, rank: Int32, eps: Float32, rows: Int32):
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), byte_alignment=16)
        wb = w.iterator.toint()
        wv = [ld_v4(wb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        rowb = (m * Int32(HID * 2)).to(Int64)
        ab = attn.iterator.toint() + rowb
        rb = resid.iterator.toint() + rowb
        av = [ld_v4(ab + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        rv = [ld_v4(rb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        h = []
        for i in cutlass.range_constexpr(VPT):
            for e in cutlass.range_constexpr(4):
                a0, a1 = unpack_bf16x2(av[i][e])
                r0, r1 = unpack_bf16x2(rv[i][e])
                h.append(a0 + r0)
                h.append(a1 + r1)
        mb = res_mid.iterator.toint() + rowb
        for i in cutlass.range_constexpr(VPT):
            st_v4(mb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64),
                  pack_bf16x2(h[8 * i], h[8 * i + 1]), pack_bf16x2(h[8 * i + 2], h[8 * i + 3]),
                  pack_bf16x2(h[8 * i + 4], h[8 * i + 5]), pack_bf16x2(h[8 * i + 6], h[8 * i + 7]))
        tot = _row_sumsq(h, red, t)
        rstd = cute.math.rsqrt(tot / Float32(HID) + eps)
        gb = g_mc + ((rank * rows + m) * Int32(HID * 2)).to(Int64)
        for i in cutlass.range_constexpr(VPT):
            y = []
            for e in cutlass.range_constexpr(4):
                w0, w1 = unpack_bf16x2(wv[i][e])
                y.append(pack_bf16x2((h[8 * i + 2 * e] * rstd) * w0, (h[8 * i + 2 * e + 1] * rstd) * w1))
            mc_st_v4(gb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64), y[0], y[1], y[2], y[3])
        cute.arch.barrier()
        if t == 0:
            mc_red_add_release(fl_mc + Int64(4 * CNT_A), Int32(1))     # this CTA's row is in every G
            if m == 0:
                tgt = ld_relaxed_gpu(st + Int64(4 * ST_TGT_A)) + Int32(4) * rows
                spin_reach(fl + Int64(4 * CNT_A), tgt)
                st_relaxed_gpu(st + Int64(4 * ST_TGT_A), tgt)


class ReduceSeam:
    @cute.jit
    def __call__(self, res: cute.Tensor, w: cute.Tensor, pre_out: cute.Tensor, p_mc: Int64, fl_mc: Int64, fl: Int64,
                 st: Int64, rank: Int32, eps: Float32, rows: Int32, stream):
        self.kernel(res, w, pre_out, p_mc, fl_mc, fl, st, rank, eps, rows).launch(
            grid=[rows, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, res: cute.Tensor, w: cute.Tensor, pre_out: cute.Tensor, p_mc: Int64, fl_mc: Int64, fl: Int64,
               st: Int64, rank: Int32, eps: Float32, rows: Int32):
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), byte_alignment=16)
        wb = w.iterator.toint()
        wv = [ld_v4(wb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        rowb = (m * Int32(HID * 2)).to(Int64)
        cute.arch.griddepcontrol_wait()
        ep = Int32(0)
        if t == 0:
            if m == 0:
                mc_red_add_release(fl_mc + Int64(4 * CNT_C), Int32(1))  # this rank's partial is complete
            ep = ld_relaxed_gpu(st + Int64(4 * ST_EPOCH)) + Int32(1)
            spin_reach(fl + Int64(4 * CNT_C), Int32(4) * ep)
        cute.arch.barrier()
        cute.arch.griddepcontrol_launch_dependents()
        pb = p_mc + ((rank * rows + m) * Int32(HID * 2)).to(Int64)
        yv = [mc_ld_reduce_bf16x8(pb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        rb = res.iterator.toint() + rowb
        rv = [ld_v4(rb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        h = []
        for i in cutlass.range_constexpr(VPT):
            for e in cutlass.range_constexpr(4):
                y0, y1 = unpack_bf16x2(yv[i][e])
                r0, r1 = unpack_bf16x2(rv[i][e])
                h.append(y0 + r0)
                h.append(y1 + r1)
        for i in cutlass.range_constexpr(VPT):
            st_v4(rb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64),
                  pack_bf16x2(h[8 * i], h[8 * i + 1]), pack_bf16x2(h[8 * i + 2], h[8 * i + 3]),
                  pack_bf16x2(h[8 * i + 4], h[8 * i + 5]), pack_bf16x2(h[8 * i + 6], h[8 * i + 7]))
        tot = _row_sumsq(h, red, t)
        rstd = cute.math.rsqrt(tot / Float32(HID) + eps)
        ob = pre_out.iterator.toint() + rowb
        for i in cutlass.range_constexpr(VPT):
            y = []
            for e in cutlass.range_constexpr(4):
                w0, w1 = unpack_bf16x2(wv[i][e])
                y.append(pack_bf16x2((h[8 * i + 2 * e] * rstd) * w0, (h[8 * i + 2 * e + 1] * rstd) * w1))
            st_v4(ob + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64), y[0], y[1], y[2], y[3])
        if t == 0:
            old = atom_add_acq_rel_gpu(st + Int64(4 * ST_CNT_C), Int32(1))
            if old == rows - Int32(1):
                st_relaxed_gpu(st + Int64(4 * ST_CNT_C), Int32(0))
                st_relaxed_gpu(st + Int64(4 * ST_EPOCH), ep)        # every CTA of the grid has read E


def compile_seam_gather():
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(SeamGather(), _fake(BFloat16), _fake(BFloat16), _fake(BFloat16), _fake(BFloat16), Int64(0),
                        Int64(0), Int64(0), Int64(0), Int32(0), Float32(1e-5), Int32(1), stream,
                        options='--enable-tvm-ffi')


def compile_reduce_seam():
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(ReduceSeam(), _fake(BFloat16), _fake(BFloat16), _fake(BFloat16), Int64(0), Int64(0),
                        Int64(0), Int64(0), Int32(0), Float32(1e-5), Int32(1), stream, options='--enable-tvm-ffi')
