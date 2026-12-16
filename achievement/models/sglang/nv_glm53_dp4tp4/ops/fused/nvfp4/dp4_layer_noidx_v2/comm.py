"""The layer's two seams and its two collectives, CuTe-DSL, over symmetric memory (torch _SymmetricMemory: every rank's
buffers mapped on every rank, and one NVLS multicast mapping per buffer).

    SeamGather  grid (M,) x 256: row m of this rank r --
                  h = attn[m] + residual[m] (FP32), res_mid[m] = bf16(h), x = bf16(h rsqrt(mean h^2 + eps) w_post)
                  (sgl_kernel / FlashInfer fused_add_rmsnorm: the norm of the FP32 sum), and x is stored by
                  multimem.st into row r M + m of the gather buffer G of every rank (the all-gather: one 16-byte NVLS
                  store reaches the four GPUs).
                  The CTAs count themselves on a local counter; the last one releases this call's epoch E + 1 into
                  flag A[r] of every rank (multimem.st.release.sys) and waits until A[s] >= E + 1 for every rank s: the
                  grid completes only once every rank's rows are in this rank's G (the MoE after it waits for the grid).
    ReduceSeam  grid (M,) x 256: CTA 0 releases E + 1 into flag C[r] of every rank (this rank's MoE partial P, written by
                  the grid before, is complete); every CTA waits for C[s] >= E + 1 (every partial is complete), then row
                  m: y = multimem.ld_reduce (FP32 accumulation of the four ranks' BF16 P rows r M + m, one BF16 rounding:
                  the reduce-scatter), h = res_mid[m] + y (FP32), residual_next[m] = bf16(h), pre_next[m] = bf16(h
                  rsqrt(mean h^2 + eps) w_next). The last CTA re-arms the counter and advances the epoch E.

Ordering (single buffers, no reset of the flags: the epoch E only grows, the same on every rank -- every rank runs the
same calls): rank s writes G of rank r in call k + 1 only after its ReduceSeam of call k saw C[r] >= k + 1, i.e. after
rank r's MoE of call k completed; rank s's MoE writes P_s in call k + 1 only after its SeamGather saw A[r] >= k + 2, i.e.
after rank r's ReduceSeam of call k completed (every kernel of the chain waits for its predecessor before it ends).
The flag and counter words live in their own 128-byte lines.
"""
from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

HID = 6144
THREADS = 256
VPT = HID // 8 // THREADS                  # 16-byte chunks (8 BF16) per thread: 3
WARPS = THREADS // 32
# int32 word offsets
FLAG_A = 0                                 # symmetric flags: A[s] at FLAG_A + 32 s (the gather's arrivals)
FLAG_C = 128                               # ... C[s] at FLAG_C + 32 s (the partials' completion)
FLAG_WORDS = 256
ST_EPOCH = 0                               # local state: the call epoch E
ST_CNT_A = 32                              # SeamGather's CTA counter (zero at rest)
ST_CNT_C = 64                              # ReduceSeam's CTA counter (zero at rest)
ST_WORDS = 128


# ----------------------------------------------------------------------------------------------- PTX helpers
def _asm(ret, vals, body, cons, loc, ip):
    return llvm.inline_asm(ret, vals, body, cons, has_side_effects=True, is_align_stack=False,
                           asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


def _v4(res, loc, ip):
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_v4(addr: Int64, *, loc=None, ip=None):
    res = _asm(llvm.StructType.get_literal([T.i32()] * 4), [Int64(addr).ir_value(loc=loc, ip=ip)],
               "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc, ip)
    return _v4(res, loc, ip)


@dsl_user_op
def st_v4(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None):
    _asm(None, [Int64(addr).ir_value(loc=loc, ip=ip)] + [Int32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
         "st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", loc, ip)


@dsl_user_op
def mc_st_v4(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None):
    """16 bytes to the same offset of every rank's buffer (NVLS multicast address)."""
    _asm(None, [Int64(addr).ir_value(loc=loc, ip=ip)] + [Int32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
         "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", loc, ip)


@dsl_user_op
def mc_ld_reduce_bf16x8(addr: Int64, *, loc=None, ip=None):
    """The sum over the ranks of 8 BF16 at a multicast address (FP32 accumulation, one BF16 rounding)."""
    res = _asm(llvm.StructType.get_literal([T.i32()] * 4), [Int64(addr).ir_value(loc=loc, ip=ip)],
               "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0, $1, $2, $3}, [$4];",
               "=r,=r,=r,=r,l", loc, ip)
    return _v4(res, loc, ip)


@dsl_user_op
def mc_st_release_u32(addr: Int64, v: Int32, *, loc=None, ip=None):
    _asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
         "multimem.st.release.sys.global.u32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def ld_acquire_sys(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [Int64(addr).ir_value(loc=loc, ip=ip)], "ld.acquire.sys.global.s32 $0, [$1];",
                      "=r,l", loc, ip))


@dsl_user_op
def ld_relaxed_gpu(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [Int64(addr).ir_value(loc=loc, ip=ip)], "ld.relaxed.gpu.global.s32 $0, [$1];",
                      "=r,l", loc, ip))


@dsl_user_op
def st_relaxed_gpu(addr: Int64, v: Int32, *, loc=None, ip=None):
    _asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
         "st.relaxed.gpu.global.s32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def atom_add_acq_rel_gpu(addr: Int64, v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [Int64(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
                      "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;", "=r,l,r", loc, ip))


@dsl_user_op
def fence_acq_rel_sys(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.sys;", "", loc, ip)


@dsl_user_op
def nanosleep(ns: int, *, loc=None, ip=None):
    _asm(None, [], f"nanosleep.u32 {ns};", "", loc, ip)


@dsl_user_op
def unpack_bf16x2(w: Int32, *, loc=None, ip=None):
    """One word of two BF16 -> (lo, hi) FP32 (exact)."""
    res = _asm(llvm.StructType.get_literal([T.f32(), T.f32()]), [Int32(w).ir_value(loc=loc, ip=ip)],
               "{\n.reg .b32 l, h;\nshl.b32 l, $2, 16;\nand.b32 h, $2, 0xFFFF0000;\nmov.b32 $0, l;\nmov.b32 $1, h;\n}",
               "=f,=f,r", loc, ip)
    return (Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)))


@dsl_user_op
def pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [Float32(hi).ir_value(loc=loc, ip=ip), Float32(lo).ir_value(loc=loc, ip=ip)],
                      "cvt.rn.bf16x2.f32 $0, $1, $2;", "=r,f,f", loc, ip))


@cute.jit
def spin_geq_sys(addr: Int64, target: Int32):
    v = ld_acquire_sys(addr)
    while v < target:
        nanosleep(32)
        v = ld_acquire_sys(addr)


# ----------------------------------------------------------------------------------------------- the row math
@cute.jit
def _row_sumsq(h, red, t):
    """The CTA's sum of h^2 (h: this thread's 8 VPT FP32 values) -> every thread."""
    s = Float32(0.0)
    for k in cutlass.range_constexpr(8 * VPT):
        s = s + h[k] * h[k]
    s = cute.arch.warp_reduction(s, operator.add)
    warp = t // 32
    if t % 32 == 0:
        red[warp] = s
    cute.arch.barrier()
    tot = Float32(0.0)
    for w in cutlass.range_constexpr(WARPS):
        tot = tot + red[w]
    return tot


class SeamGather:
    """Post-attention fused add + RMSNorm and the all-gather of the normed rows (module docstring)."""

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
        # the norm weight has no producer in the chain: before the PDL wait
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
            fence_acq_rel_sys()
            ep = ld_relaxed_gpu(st + Int64(4 * ST_EPOCH)) + Int32(1)
            old = atom_add_acq_rel_gpu(st + Int64(4 * ST_CNT_A), Int32(1))
            if old == rows - Int32(1):
                st_relaxed_gpu(st + Int64(4 * ST_CNT_A), Int32(0))
                fence_acq_rel_sys()
                mc_st_release_u32(fl_mc + ((Int32(FLAG_A) + rank * Int32(32)) * Int32(4)).to(Int64), ep)
                for s in cutlass.range_constexpr(4):
                    spin_geq_sys(fl + Int64(4 * (FLAG_A + 32 * s)), ep)
                fence_acq_rel_sys()


class ReduceSeam:
    """The reduce-scatter of the MoE partials and the next layer's fused add + RMSNorm (module docstring)."""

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
        cute.arch.griddepcontrol_wait()
        if t == 0:
            ep = ld_relaxed_gpu(st + Int64(4 * ST_EPOCH)) + Int32(1)
            if m == 0:
                # this rank's partial (the MoE grid before this one) is complete: release it to every rank
                fence_acq_rel_sys()
                mc_st_release_u32(fl_mc + ((Int32(FLAG_C) + rank * Int32(32)) * Int32(4)).to(Int64), ep)
            for s in cutlass.range_constexpr(4):
                spin_geq_sys(fl + Int64(4 * (FLAG_C + 32 * s)), ep)
            fence_acq_rel_sys()
        cute.arch.barrier()
        cute.arch.griddepcontrol_launch_dependents()
        rowb = (m * Int32(HID * 2)).to(Int64)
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
        cute.arch.barrier()
        if t == 0:
            ep = ld_relaxed_gpu(st + Int64(4 * ST_EPOCH)) + Int32(1)
            old = atom_add_acq_rel_gpu(st + Int64(4 * ST_CNT_C), Int32(1))
            if old == rows - Int32(1):
                st_relaxed_gpu(st + Int64(4 * ST_CNT_C), Int32(0))
                st_relaxed_gpu(st + Int64(4 * ST_EPOCH), ep)        # every CTA of the grid has read E


# ----------------------------------------------------------------------------------------------- compile
def _fake(dtype, align=16):
    return cute.runtime.make_fake_compact_tensor(dtype, (cute.sym_int(),), stride_order=(0,), assumed_align=align)


def compile_seam_gather():
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(SeamGather(), _fake(BFloat16), _fake(BFloat16), _fake(BFloat16), _fake(BFloat16), Int64(0),
                        Int64(0), Int64(0), Int64(0), Int32(0), Float32(1e-5), Int32(1), stream,
                        options='--enable-tvm-ffi')


def compile_reduce_seam():
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(ReduceSeam(), _fake(BFloat16), _fake(BFloat16), _fake(BFloat16), Int64(0), Int64(0),
                        Int64(0), Int64(0), Int32(0), Float32(1e-5), Int32(1), stream, options='--enable-tvm-ffi')
