"""comm2's SeamGather with a one-shot Lamport reduce-scatter (cutecomm's all_reduce_one_shot_lamport, scattered):

    ReduceSeam  grid (M,) x 256, after griddepcontrol.wait (this rank's MoE partial P is complete): CTA m pushes row
                o M + m of P to slot [this rank][m] of owner o's receive buffer R (unicast 16-byte stores through the
                peer mappings; its own slot locally), every BF16 -0.0 sent as +0.0. R is all -0.0 (0x8000) at rest:
                the data is its own flag. CTA m then polls its four slots R[0 .. 3][m] (system-scope relaxed loads)
                until no element is -0.0, sums them in FP32 in rank order 0 .. 3 (one BF16 rounding), h = res_mid + y,
                residual_next = bf16(h), pre_next = bf16(RMSNorm(h) w_next), and re-fills its slots with -0.0.

No counters, no flag round trip: one NVLink transfer per call. Reuse of R: rank s pushes into R of rank r for call
k + 1 only after its SeamGather of call k + 1 saw rank r's rows, i.e. after rank r's ReduceSeam of call k (its reads
and re-fills) completed. Mapping -0.0 to +0.0 changes no sum.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from .comm import HID, THREADS, VPT, WARPS, _asm, _fake, _row_sumsq, ld_v4, pack_bf16x2, st_v4, unpack_bf16x2, _v4
from .comm2 import CNT_A, CNT_C, FLAG_WORDS, ST_CNT_C, ST_EPOCH, ST_TGT_A, ST_WORDS, SeamGather, \
    compile_seam_gather  # noqa: F401

LAMPORT = True                             # kernel.py: R (sentinel-filled) and the peer bases for ReduceSeam
SENTINEL = -32768                          # int16 view of BF16 -0.0
MAX_ROWS = 192                             # R: [4 sources][MAX_ROWS][HID] BF16


@dsl_user_op
def ld_v4_sys(addr: Int64, *, loc=None, ip=None):
    """16 bytes, relaxed at system scope (sees the peers' pushes; never an L1 hit)."""
    res = _asm(llvm.StructType.get_literal([T.i32()] * 4), [Int64(addr).ir_value(loc=loc, ip=ip)],
               "ld.relaxed.sys.global.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc, ip)
    return _v4(res, loc, ip)


@dsl_user_op
def unzero2(w: Int32, *, loc=None, ip=None) -> Int32:
    """Two BF16 halves with -0.0 (0x8000) replaced by +0.0."""
    return Int32(_asm(T.i32(), [Int32(w).ir_value(loc=loc, ip=ip)],
                      "{\n.reg .b32 lo, hi;\n.reg .pred pl, ph;\nand.b32 lo, $1, 0xFFFF;\nand.b32 hi, $1, 0xFFFF0000;\n"
                      "setp.eq.b32 pl, lo, 0x8000;\nsetp.eq.b32 ph, hi, 0x80000000;\nselp.b32 lo, 0, lo, pl;\n"
                      "selp.b32 hi, 0, hi, ph;\nor.b32 $0, lo, hi;\n}", "=r,r", loc, ip))


@dsl_user_op
def f16x2_to_bf16x2(w: Int32, *, loc=None, ip=None) -> Int32:
    """Two FP16 halves -> two BF16 (RN through FP32: bf16(f32(h)), the MoE finalize's rounding, bit for bit)."""
    return Int32(_asm(T.i32(), [Int32(w).ir_value(loc=loc, ip=ip)],
                      "{\n.reg .f16 l, h;\n.reg .f32 fl, fh;\nmov.b32 {l, h}, $1;\ncvt.f32.f16 fl, l;\n"
                      "cvt.f32.f16 fh, h;\ncvt.rn.bf16x2.f32 $0, fh, fl;\n}", "=r,r", loc, ip))


@dsl_user_op
def has_sentinel4(a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> Int32:
    """1 if any of the eight BF16 halves of (a, b, c, d) is -0.0, else 0."""
    return Int32(_asm(T.i32(), [Int32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
                      "{\n.reg .b32 t;\n.reg .pred p, q;\nmov.b32 $0, 0;\n"
                      "and.b32 t, $1, 0xFFFF;\nsetp.eq.b32 p, t, 0x8000;\nand.b32 t, $1, 0xFFFF0000;\n"
                      "setp.eq.or.b32 p, t, 0x80000000, p;\n"
                      "and.b32 t, $2, 0xFFFF;\nsetp.eq.or.b32 p, t, 0x8000, p;\nand.b32 t, $2, 0xFFFF0000;\n"
                      "setp.eq.or.b32 p, t, 0x80000000, p;\n"
                      "and.b32 t, $3, 0xFFFF;\nsetp.eq.or.b32 p, t, 0x8000, p;\nand.b32 t, $3, 0xFFFF0000;\n"
                      "setp.eq.or.b32 p, t, 0x80000000, p;\n"
                      "and.b32 t, $4, 0xFFFF;\nsetp.eq.or.b32 p, t, 0x8000, p;\nand.b32 t, $4, 0xFFFF0000;\n"
                      "setp.eq.or.b32 p, t, 0x80000000, p;\nselp.b32 $0, 1, 0, p;\n}", "=r,r,r,r,r", loc, ip))


@cute.jit
def poll_load(addrs):
    """Poll the 16-byte chunks at addrs (system-scope relaxed loads) until no BF16 -0.0 is left and return the last
    loads: they are the data (every element is either the sentinel or its final value), no second read."""
    qs = [ld_v4_sys(a) for a in addrs]
    pend = Int32(0)
    for q in qs:
        pend = pend | has_sentinel4(q[0], q[1], q[2], q[3])
    while pend != Int32(0):
        qs = [ld_v4_sys(a) for a in addrs]
        pend = Int32(0)
        for q in qs:
            pend = pend | has_sentinel4(q[0], q[1], q[2], q[3])
    return qs


class ReduceSeam:
    @cute.jit
    def __call__(self, res: cute.Tensor, w: cute.Tensor, pre_out: cute.Tensor, p_loc: Int64, r0: Int64, r1: Int64,
                 r2: Int64, r3: Int64, rank: Int32, eps: Float32, rows: Int32, stream):
        self.kernel(res, w, pre_out, p_loc, r0, r1, r2, r3, rank, eps, rows).launch(
            grid=[rows, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, res: cute.Tensor, w: cute.Tensor, pre_out: cute.Tensor, p_loc: Int64, r0: Int64, r1: Int64,
               r2: Int64, r3: Int64, rank: Int32, eps: Float32, rows: Int32):
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), byte_alignment=16)
        wb = w.iterator.toint()
        wv = [ld_v4(wb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        rowb = (m * Int32(HID * 2)).to(Int64)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        # ---- push: row o M + m of P to slot [rank][m] of owner o's R
        rbase = [r0, r1, r2, r3]
        slot_off = ((rank * Int32(MAX_ROWS) + m) * Int32(HID * 2)).to(Int64)
        for o in cutlass.range_constexpr(4):
            src = p_loc + ((Int32(o) * rows + m) * Int32(HID * 2)).to(Int64)
            pv = [ld_v4(src + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
            for i in cutlass.range_constexpr(VPT):
                c = ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)
                st_v4(rbase[o] + slot_off + c, unzero2(pv[i][0]), unzero2(pv[i][1]), unzero2(pv[i][2]),
                      unzero2(pv[i][3]))
        rb = res.iterator.toint() + rowb
        rv = [ld_v4(rb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        # ---- receive: this rank's four slots of row m (the local R), polled until no sentinel is left
        own = r0
        if rank == Int32(1):
            own = r1
        if rank == Int32(2):
            own = r2
        if rank == Int32(3):
            own = r3
        h = [Float32(0.0)] * (8 * VPT)
        sums = [[Float32(0.0)] * 8 for _ in range(VPT)]
        for s in cutlass.range_constexpr(4):
            base = own + ((Int32(s * MAX_ROWS) + m) * Int32(HID * 2)).to(Int64)
            for i in cutlass.range_constexpr(VPT):
                a = base + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)
                q0, q1, q2, q3 = ld_v4_sys(a)
                while has_sentinel4(q0, q1, q2, q3) != Int32(0):
                    q0, q1, q2, q3 = ld_v4_sys(a)
                qs = (q0, q1, q2, q3)
                for e in cutlass.range_constexpr(4):
                    lo, hi = unpack_bf16x2(qs[e])
                    sums[i][2 * e] = sums[i][2 * e] + lo
                    sums[i][2 * e + 1] = sums[i][2 * e + 1] + hi
        # ---- re-arm the slots (every element -0.0) for the next call
        sw = Int32(-2147450880)                              # 0x80008000: two BF16 -0.0
        for s in cutlass.range_constexpr(4):
            base = own + ((Int32(s * MAX_ROWS) + m) * Int32(HID * 2)).to(Int64)
            for i in cutlass.range_constexpr(VPT):
                st_v4(base + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64), sw, sw, sw, sw)
        for i in cutlass.range_constexpr(VPT):
            for e in cutlass.range_constexpr(4):
                ya, yb = unpack_bf16x2(pack_bf16x2(sums[i][2 * e], sums[i][2 * e + 1]))
                r0f, r1f = unpack_bf16x2(rv[i][e])
                h[8 * i + 2 * e] = ya + r0f
                h[8 * i + 2 * e + 1] = yb + r1f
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


def compile_reduce_seam():
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(ReduceSeam(), _fake(BFloat16), _fake(BFloat16), _fake(BFloat16), Int64(0), Int64(0), Int64(0),
                        Int64(0), Int64(0), Int32(0), Float32(1e-5), Int32(1), stream, options='--enable-tvm-ffi')
