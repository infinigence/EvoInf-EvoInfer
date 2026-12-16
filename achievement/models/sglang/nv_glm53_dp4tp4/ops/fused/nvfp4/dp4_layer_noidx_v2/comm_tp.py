"""Tensor-parallel o_proj for the small widths (M <= TP_MAX_M rows per rank), every cross-rank hop Lamport (data as
flag, buffers all -0.0 at rest, -0.0 sent as +0.0):

    OinBcastL    grid (4 M,) x 256, CTA b = (q, m) = (b // M, b % M), after griddepcontrol.wait (w_vc's o_in is
                 complete): quarter q of this rank's o_in row m (4096 BF16) -- and for q == 0 its residual row m --
                 multimem.st'ed into row r M + m of every rank's GO / GRES; then the CTA polls local GO row q M + m
                 (rank q's row m) until no -0.0 is left: the grid completes once every rank's o_in is in this rank's GO
    o_proj TP    (kernel.py) dp4_gemm2.Gemm2 red mode: this rank's 1536 output columns (o_proj rows [1536 r,
                 1536 r + 1536), a quarter of the weight stream) of all 4 M gathered rows, FP32 split-K by bulk
                 reductions into Y32 [4 M, 1536] (zero at rest)
    TPSeamL      grid (4 M,) x 256, CTA t = gathered row t, after griddepcontrol.wait (Y32 complete): the row's 1536
                 FP32 columns rounded once to BF16 and multimem.st'ed into columns [1536 r, 1536 r + 1536) of row t of
                 every rank's ATT; Y32's row re-zeroed and GO's row re-armed (the GEMM that read it has completed);
                 then the CTA polls local ATT row t and GRES row t until no -0.0 is left and runs the post-attention
                 seam of row t on every rank (the same bits everywhere): h = att + res (FP32), res_mid = bf16(h) for
                 this rank's own rows, x = bf16(h rsqrt(mean h^2 + eps) w_post) into row t of the local MoE input X;
                 ATT / GRES row t back to -0.0. No all-gather round after it: X is the gathered MoE input.
    ReduceSeamLT comm9.ReduceSeamL without the gather buffer's re-arm (GL is not used on this path).

Re-arm order (no fences): rank s writes GO / GRES / ATT of rank r in call k + 1 only after its call k + 1 observed
rank r's o_in rows of call k + 1 (OinBcastL's poll) or, for GO / GRES, after its reduce-scatter k observed rank r's
push -- both sent by rank r after its TPSeamL of call k (the re-arms) completed, by kernel boundaries.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from .comm import HID, THREADS, VPT, WARPS, _asm, _fake, _row_sumsq, ld_v4, mc_st_v4, pack_bf16x2, st_v4, \
    unpack_bf16x2
from .comm6 import MAX_ROWS, f16x2_to_bf16x2, has_sentinel4, ld_v4_sys, poll_load, unzero2

SENT2 = -2147450880                        # 0x80008000: two BF16 -0.0
OIN = 16384                                # o_proj's input width (64 heads x 256)
TP_COLS = HID // 4                         # 1536 output columns per rank
OQ = OIN // 4 // 8 // THREADS              # 16-byte chunks per thread of an o_in quarter row (2)
OV = OIN // 8 // THREADS                   # ... of a whole o_in row (8)


@dsl_user_op
def ld_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = _asm(llvm.StructType.get_literal([T.f32()] * 4), [Int64(addr).ir_value(loc=loc, ip=ip)],
               "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", loc, ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@cute.jit
def _poll(addrs):
    pend = Int32(1)
    while pend != Int32(0):
        qs = [ld_v4_sys(a) for a in addrs]
        pend = Int32(0)
        for q in qs:
            pend = pend | has_sentinel4(q[0], q[1], q[2], q[3])


class OinBcastL:
    """res_early: the residual rows (a call input) multicast before the PDL wait, under W_vc (every grid in front of
    this one fires launch_dependents only after its own griddepcontrol.wait: the call's inputs are final)."""

    def __init__(self, res_early: bool = False):
        self.res_early = res_early

    @cute.jit
    def __call__(self, oin: cute.Tensor, resid: cute.Tensor, go_mc: Int64, gres_mc: Int64, go_loc: Int64,
                 rank: Int32, rows: Int32, stream):
        self.kernel(oin, resid, go_mc, gres_mc, go_loc, rank, rows).launch(
            grid=[4 * rows, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, oin: cute.Tensor, resid: cute.Tensor, go_mc: Int64, gres_mc: Int64, go_loc: Int64, rank: Int32,
               rows: Int32):
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        q = b // rows
        m = b - q * rows
        if cutlass.const_expr(self.res_early):
            self.residual(resid, gres_mc, rank, rows, t, q, m)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        src = oin.iterator.toint() + ((m * Int32(OIN) + q * Int32(OIN // 4)) * Int32(2)).to(Int64)
        dst = go_mc + (((rank * rows + m) * Int32(OIN) + q * Int32(OIN // 4)) * Int32(2)).to(Int64)
        ov = [ld_v4(src + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(OQ)]
        if cutlass.const_expr(not self.res_early):
            self.residual(resid, gres_mc, rank, rows, t, q, m)
        for i in cutlass.range_constexpr(OQ):
            mc_st_v4(dst + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64), unzero2(ov[i][0]), unzero2(ov[i][1]),
                     unzero2(ov[i][2]), unzero2(ov[i][3]))
        # rank q's row m in the local GO: the thread's chunks polled as one batch of independent loads
        base = go_loc + ((q * rows + m) * Int32(OIN * 2)).to(Int64)
        _poll([base + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64) for i in range(OV)])

    @cute.jit
    def residual(self, resid: cute.Tensor, gres_mc: Int64, rank: Int32, rows: Int32, t: Int32, q: Int32, m: Int32):
        """CTA (0, m): this rank's residual row m into row r M + m of every rank's GRES."""
        if q == Int32(0):
            rsrc = resid.iterator.toint() + (m * Int32(HID * 2)).to(Int64)
            rdst = gres_mc + ((rank * rows + m) * Int32(HID * 2)).to(Int64)
            rv = [ld_v4(rsrc + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
            for i in cutlass.range_constexpr(VPT):
                mc_st_v4(rdst + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64), unzero2(rv[i][0]),
                         unzero2(rv[i][1]), unzero2(rv[i][2]), unzero2(rv[i][3]))


class TPSeamL:
    @cute.jit
    def __call__(self, y32: cute.Tensor, w: cute.Tensor, res_mid: cute.Tensor, x: cute.Tensor, att_mc: Int64,
                 att_loc: Int64, gres_loc: Int64, go_loc: Int64, rank: Int32, eps: Float32, rows: Int32, stream):
        self.kernel(y32, w, res_mid, x, att_mc, att_loc, gres_loc, go_loc, rank, eps, rows).launch(
            grid=[4 * rows, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, y32: cute.Tensor, w: cute.Tensor, res_mid: cute.Tensor, x: cute.Tensor, att_mc: Int64,
               att_loc: Int64, gres_loc: Int64, go_loc: Int64, rank: Int32, eps: Float32, rows: Int32):
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), byte_alignment=16)
        wb = w.iterator.toint()
        wv = [ld_v4(wb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        rowb = (b * Int32(HID * 2)).to(Int64)
        z = Int32(0)
        # this rank's slice of row b: 8 FP32 columns per thread (threads 0 .. 191), one BF16 rounding
        if t < Int32(TP_COLS // 8):
            ya = y32.iterator.toint() + ((b * Int32(TP_COLS) + t * Int32(8)) * Int32(4)).to(Int64)
            f0 = ld_v4_f32(ya)
            f1 = ld_v4_f32(ya + Int64(16))
            wd = []
            for f in (f0, f1):
                for e in cutlass.range_constexpr(2):
                    wd.append(unzero2(pack_bf16x2(f[2 * e], f[2 * e + 1])))
            mc_st_v4(att_mc + rowb + ((rank * Int32(TP_COLS) + t * Int32(8)) * Int32(2)).to(Int64),
                     wd[0], wd[1], wd[2], wd[3])
            st_v4(ya, z, z, z, z)
            st_v4(ya + Int64(16), z, z, z, z)
        # GO's row b back to -0.0: the TP GEMM that read it has completed (this grid's PDL wait)
        sw = Int32(SENT2)
        gob = go_loc + (b * Int32(OIN * 2)).to(Int64)
        for i in cutlass.range_constexpr(OV):
            st_v4(gob + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64), sw, sw, sw, sw)
        # every rank's slice of row b and the row's residual landed: polled as one batch
        addrs = []
        for base in (att_loc + rowb, gres_loc + rowb):
            for i in cutlass.range_constexpr(VPT):
                addrs.append(base + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64))
        qs = poll_load(addrs)
        h = []
        for i in cutlass.range_constexpr(VPT):
            for e in cutlass.range_constexpr(4):
                a0, a1 = unpack_bf16x2(qs[i][e])
                r0, r1 = unpack_bf16x2(qs[VPT + i][e])
                h.append(a0 + r0)
                h.append(a1 + r1)
        for a in addrs:
            st_v4(a, sw, sw, sw, sw)
        own = b - rank * rows
        if (own >= Int32(0)) & (own < rows):
            mb = res_mid.iterator.toint() + (own * Int32(HID * 2)).to(Int64)
            for i in cutlass.range_constexpr(VPT):
                st_v4(mb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64),
                      pack_bf16x2(h[8 * i], h[8 * i + 1]), pack_bf16x2(h[8 * i + 2], h[8 * i + 3]),
                      pack_bf16x2(h[8 * i + 4], h[8 * i + 5]), pack_bf16x2(h[8 * i + 6], h[8 * i + 7]))
        tot = _row_sumsq(h, red, t)
        rstd = cute.math.rsqrt(tot / Float32(HID) + eps)
        xb = x.iterator.toint() + rowb
        for i in cutlass.range_constexpr(VPT):
            y = []
            for e in cutlass.range_constexpr(4):
                w0, w1 = unpack_bf16x2(wv[i][e])
                y.append(pack_bf16x2((h[8 * i + 2 * e] * rstd) * w0, (h[8 * i + 2 * e + 1] * rstd) * w1))
            st_v4(xb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64), y[0], y[1], y[2], y[3])


class ReduceSeamLT:
    """comm9.ReduceSeamL (Lamport push into the owners' R, poll, rank-order sum, the next seam) without the re-arm of
    the gather buffer GL (the tensor-parallel path does not use it)."""

    def __init__(self, src_f16: bool = False, col0: int = 0):
        self.src_f16 = src_f16              # p_loc: the MoE's FP16 accumulator (comm9.ReduceSeamL)
        self.col0 = col0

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
        pv = []
        for o in cutlass.range_constexpr(4):
            src = p_loc + ((Int32(o) * rows + m) * Int32(HID * 2)).to(Int64)
            pv.append([None if THREADS * i * 8 + THREADS * 8 <= self.col0 else
                       ld_v4(src + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)])
        rb = res.iterator.toint() + rowb
        rv = [ld_v4(rb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        rbase = [r0, r1, r2, r3]
        slot_off = ((rank * Int32(MAX_ROWS) + m) * Int32(HID * 2)).to(Int64)
        for o in cutlass.range_constexpr(4):
            for i in cutlass.range_constexpr(VPT):
                c = ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)
                c8 = THREADS * i * 8
                if cutlass.const_expr(self.col0 > 0 and c8 + THREADS * 8 <= self.col0):
                    pass
                elif cutlass.const_expr(self.col0 > 0 and c8 < self.col0):
                    if t >= Int32((self.col0 - c8) // 8):
                        st_v4(rbase[o] + slot_off + c, unzero2(f16x2_to_bf16x2(pv[o][i][0])),
                              unzero2(f16x2_to_bf16x2(pv[o][i][1])), unzero2(f16x2_to_bf16x2(pv[o][i][2])),
                              unzero2(f16x2_to_bf16x2(pv[o][i][3])))
                elif cutlass.const_expr(self.src_f16):
                    st_v4(rbase[o] + slot_off + c, unzero2(f16x2_to_bf16x2(pv[o][i][0])),
                          unzero2(f16x2_to_bf16x2(pv[o][i][1])), unzero2(f16x2_to_bf16x2(pv[o][i][2])),
                          unzero2(f16x2_to_bf16x2(pv[o][i][3])))
                else:
                    st_v4(rbase[o] + slot_off + c, unzero2(pv[o][i][0]), unzero2(pv[o][i][1]), unzero2(pv[o][i][2]),
                          unzero2(pv[o][i][3]))
        sw = Int32(SENT2)
        own = r0
        if rank == Int32(1):
            own = r1
        if rank == Int32(2):
            own = r2
        if rank == Int32(3):
            own = r3
        addrs = []
        for s in cutlass.range_constexpr(4):
            base = own + ((Int32(s * MAX_ROWS) + m) * Int32(HID * 2)).to(Int64)
            for i in cutlass.range_constexpr(VPT):
                addrs.append(base + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64))
        qs = poll_load(addrs)
        sums = [[Float32(0.0)] * 8 for _ in range(VPT)]
        for s in cutlass.range_constexpr(4):
            for i in cutlass.range_constexpr(VPT):
                q = qs[s * VPT + i]
                for e in cutlass.range_constexpr(4):
                    lo, hi = unpack_bf16x2(q[e])
                    sums[i][2 * e] = sums[i][2 * e] + lo
                    sums[i][2 * e + 1] = sums[i][2 * e + 1] + hi
        for a in addrs:
            st_v4(a, sw, sw, sw, sw)
        h = []
        for i in cutlass.range_constexpr(VPT):
            for e in cutlass.range_constexpr(4):
                ya, yb = unpack_bf16x2(pack_bf16x2(sums[i][2 * e], sums[i][2 * e + 1]))
                r0f, r1f = unpack_bf16x2(rv[i][e])
                h.append(ya + r0f)
                h.append(yb + r1f)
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


def compile_oin_bcast(res_early: bool = False):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(OinBcastL(res_early), _fake(BFloat16), _fake(BFloat16), Int64(0), Int64(0), Int64(0), Int32(0),
                        Int32(1), stream, options='--enable-tvm-ffi')


def compile_tp_seam():
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(TPSeamL(), _fake(Float32), _fake(BFloat16), _fake(BFloat16), _fake(BFloat16), Int64(0),
                        Int64(0), Int64(0), Int64(0), Int32(0), Float32(1e-5), Int32(1), stream,
                        options='--enable-tvm-ffi')


def compile_reduce_seam_lt(src_f16: bool = False, col0: int = 0):
    assert col0 == 0 or src_f16
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(ReduceSeamLT(src_f16, col0), _fake(BFloat16), _fake(BFloat16), _fake(BFloat16), Int64(0), Int64(0),
                        Int64(0), Int64(0), Int64(0), Int32(0), Float32(1e-5), Int32(1), stream,
                        options='--enable-tvm-ffi')
