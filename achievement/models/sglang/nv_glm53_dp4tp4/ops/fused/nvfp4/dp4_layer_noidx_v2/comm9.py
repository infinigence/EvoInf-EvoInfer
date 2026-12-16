"""Lamport (data-as-flag) gather at every width and its two reduce-scatters (a Lamport push for M <= 96, comm2's
multimem pull above), both re-arming the gather buffer's rows of their call.

    SeamGatherL  grid (M,) x 256: row m of this rank r -- h = attn[m] + residual[m] (FP32), res_mid[m] = bf16(h),
                 x = bf16(h rsqrt(mean h^2 + eps) w_post), every -0.0 sent as +0.0, multimem.st into row r M + m of
                 every rank's gather buffer GL (all -0.0 at rest); then the CTA polls its four local rows r' M + m
                 (r' = 0 .. 3) -- the 4 x 3 chunks of a thread as one batch of independent loads -- until no -0.0 is
                 left. No release fence, no counter: the grid completes once every rank's rows are in this rank's GL.
    ReduceSeamL  comm6's reduce-scatter (push P rows into the owners' R, poll -- one batch of independent loads per
                 round --, sum in rank order, norm) and the re-arm of this CTA's four GL rows r' M + m (every element
                 -0.0) after the push.
    ReduceSeamM  comm2's reduce-scatter (counter C, multimem.ld_reduce) and the same GL re-arm.

GL is double-buffered: every executed call selects its slot from the device phase
advanced by LatentNorms. Odd/even graph lengths and repeated capture/replay do not affect alternation. Every
call re-arms exactly the rows its seam wrote, in its reduce-scatter, after that rank's MoE (the reader)
completed. Rank s next writes GL[k % 2] of rank r in call k + 2's seam, which runs after rank s's seam k + 1 observed
rank r's seam k + 1 rows -- sent by rank r only after its reduce-scatter k (the re-arm) completed: the re-arm is
performed before any peer's next write, by a kernel boundary, with no fence on the critical path.
Mapping -0.0 to +0.0 changes no result (the router, the NVFP4 quantization and the shared expert treat both alike).
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64

from .comm import HID, THREADS, VPT, WARPS, _fake, _row_sumsq, atom_add_acq_rel_gpu, ld_relaxed_gpu, ld_v4, \
    mc_ld_reduce_bf16x8, mc_st_v4, pack_bf16x2, st_relaxed_gpu, st_v4, unpack_bf16x2
from .call_phase import phase_offsets
from .comm2 import CNT_C, ST_CNT_C, ST_EPOCH, mc_red_add_release, spin_reach
from .comm6 import MAX_ROWS, SENTINEL, f16x2_to_bf16x2, has_sentinel4, ld_v4_sys, poll_load, unzero2  # noqa: F401

SENT2 = -2147450880                        # 0x80008000: two BF16 -0.0


class SeamGatherL:
    def __init__(self, xl: bool = False):
        # xl: row m's x also into the local XL (the MoE's early router input: MoeKernel(early_rt)), each CTA counting
        # itself on CNTX (release) once its row is stored -- as comm_tpk.KSeamL(xl)
        self.xl = xl

    @cute.jit
    def __call__(self, attn: cute.Tensor, resid: cute.Tensor, w: cute.Tensor, res_mid: cute.Tensor, g_mc: Int64,
                 g_loc: Int64, rank: Int32, eps: Float32, rows: Int32, xl: Int64, cntx: Int64, phase_ptr: Int64, stream):
        self.kernel(attn, resid, w, res_mid, g_mc, g_loc, rank, eps, rows, xl, cntx, phase_ptr).launch(
            grid=[rows, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, attn: cute.Tensor, resid: cute.Tensor, w: cute.Tensor, res_mid: cute.Tensor, g_mc: Int64,
               g_loc: Int64, rank: Int32, eps: Float32, rows: Int32, xl: Int64, cntx: Int64, phase_ptr: Int64):
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), byte_alignment=16)
        wb = w.iterator.toint()
        wv = [ld_v4(wb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        cute.arch.griddepcontrol_wait()
        go, xo, co, _ = phase_offsets(phase_ptr)
        g_mc = g_mc + go
        g_loc = g_loc + go
        xl = xl + xo
        cntx = cntx + co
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
        xb = xl + (m * Int32(HID * 2)).to(Int64)
        for i in cutlass.range_constexpr(VPT):
            y = []
            for e in cutlass.range_constexpr(4):
                w0, w1 = unpack_bf16x2(wv[i][e])
                y.append(unzero2(pack_bf16x2((h[8 * i + 2 * e] * rstd) * w0, (h[8 * i + 2 * e + 1] * rstd) * w1)))
            mc_st_v4(gb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64), y[0], y[1], y[2], y[3])
            if cutlass.const_expr(self.xl):
                st_v4(xb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64), y[0], y[1], y[2], y[3])
        if cutlass.const_expr(self.xl):
            cute.arch.barrier()                      # every thread's XL stores of the row issued
            if t == 0:
                cute.arch.inline_ptx("red.release.gpu.global.add.s32 [{$r0}], {$r1};", read_only_args=[cntx, Int32(1)])
        # every rank's row m landed in the local GL: the thread's 4 x VPT chunks polled as one batch
        addrs = []
        for r in cutlass.range_constexpr(4):
            base = g_loc + ((Int32(r) * rows + m) * Int32(HID * 2)).to(Int64)
            for i in cutlass.range_constexpr(VPT):
                addrs.append(base + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64))
        pend = Int32(1)
        while pend != Int32(0):
            qs = [ld_v4_sys(a) for a in addrs]
            pend = Int32(0)
            for q in qs:
                pend = pend | has_sentinel4(q[0], q[1], q[2], q[3])


class ReduceSeamL:
    def __init__(self, src_f16: bool = False, col0: int = 0, dec: bool = False):
        self.src_f16 = src_f16
        self.col0 = col0
        # dec: also re-arm the call's MoE decision slots DEC rows r' M + m (-1) and (CTA 0) the XL ready counter
        # (MoeKernel(early_rt)): the MoE that read them has completed
        self.dec = dec

    @cute.jit
    def __call__(self, res: cute.Tensor, w: cute.Tensor, pre_out: cute.Tensor, p_loc: Int64, r0: Int64, r1: Int64,
                 r2: Int64, r3: Int64, g_loc: Int64, rank: Int32, eps: Float32, rows: Int32, dec: Int64, cntx: Int64, phase_ptr: Int64,
                 stream):
        self.kernel(res, w, pre_out, p_loc, r0, r1, r2, r3, g_loc, rank, eps, rows, dec, cntx, phase_ptr).launch(
            grid=[rows, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, res: cute.Tensor, w: cute.Tensor, pre_out: cute.Tensor, p_loc: Int64, r0: Int64, r1: Int64,
               r2: Int64, r3: Int64, g_loc: Int64, rank: Int32, eps: Float32, rows: Int32, dec: Int64, cntx: Int64, phase_ptr: Int64):
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), byte_alignment=16)
        wb = w.iterator.toint()
        wv = [ld_v4(wb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        rowb = (m * Int32(HID * 2)).to(Int64)
        cute.arch.griddepcontrol_wait()
        go, _, co, do = phase_offsets(phase_ptr)
        g_loc = g_loc + go
        dec = dec + do
        cntx = cntx + co
        cute.arch.griddepcontrol_launch_dependents()
        pv = []
        for o in cutlass.range_constexpr(4):
            src = p_loc + ((Int32(o) * rows + m) * Int32(HID * 2)).to(Int64)
            # (chunk indices whose columns the MoE pushed entirely are not loaded)
            pv.append([None if THREADS * i * 8 + THREADS * 8 <= self.col0 else
                       ld_v4(src + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)])
        rb = res.iterator.toint() + rowb
        rv = [ld_v4(rb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        rbase = [r0, r1, r2, r3]
        slot_off = ((rank * Int32(MAX_ROWS) + m) * Int32(HID * 2)).to(Int64)
        for o in cutlass.range_constexpr(4):
            for i in cutlass.range_constexpr(VPT):
                c = ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)
                c8 = THREADS * i * 8                # the chunk's first column for t = 0 (8 columns per chunk)
                if cutlass.const_expr(self.col0 > 0 and c8 + THREADS * 8 <= self.col0):
                    pass                            # every column of this chunk index was pushed by the MoE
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
        # the gather buffer's rows of this CTA back to -0.0 (the MoE that read them has completed)
        sw = Int32(SENT2)
        for r in cutlass.range_constexpr(4):
            gbase = g_loc + ((Int32(r) * rows + m) * Int32(HID * 2)).to(Int64)
            for i in cutlass.range_constexpr(VPT):
                st_v4(gbase + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64), sw, sw, sw, sw)
        if cutlass.const_expr(self.dec):
            if t < 8:
                da = dec + (((t >> 1) * rows + m) * Int32(32) + (t & 1) * Int32(16)).to(Int64)
                st_v4(da, Int32(-1), Int32(-1), Int32(-1), Int32(-1))
            if (m == 0) & (t == 0):
                cute.arch.inline_ptx("st.relaxed.gpu.global.s32 [{$r0}], {$r1};", read_only_args=[cntx, Int32(0)])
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


class ReduceSeamM:
    """comm2's reduce-scatter (multimem.ld_reduce pull after the call-epoch counter C) for the larger widths, plus the
    re-arm of this CTA's four GL rows r' M + m (the gather is Lamport at every width)."""

    @cute.jit
    def __call__(self, res: cute.Tensor, w: cute.Tensor, pre_out: cute.Tensor, p_mc: Int64, fl_mc: Int64, fl: Int64,
                 st: Int64, g_loc: Int64, rank: Int32, eps: Float32, rows: Int32, phase_ptr: Int64, stream):
        self.kernel(res, w, pre_out, p_mc, fl_mc, fl, st, g_loc, rank, eps, rows, phase_ptr).launch(
            grid=[rows, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, res: cute.Tensor, w: cute.Tensor, pre_out: cute.Tensor, p_mc: Int64, fl_mc: Int64, fl: Int64,
               st: Int64, g_loc: Int64, rank: Int32, eps: Float32, rows: Int32, phase_ptr: Int64):
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), byte_alignment=16)
        wb = w.iterator.toint()
        wv = [ld_v4(wb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        rowb = (m * Int32(HID * 2)).to(Int64)
        cute.arch.griddepcontrol_wait()
        go, _, _, _ = phase_offsets(phase_ptr)
        g_loc = g_loc + go
        ep = Int32(0)
        if t == 0:
            if m == 0:
                mc_red_add_release(fl_mc + Int64(4 * CNT_C), Int32(1))     # this rank's partial is complete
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
        # the gather buffer's rows of this CTA back to -0.0 (the MoE that read them has completed)
        sw = Int32(SENT2)
        for r in cutlass.range_constexpr(4):
            gbase = g_loc + ((Int32(r) * rows + m) * Int32(HID * 2)).to(Int64)
            for i in cutlass.range_constexpr(VPT):
                st_v4(gbase + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64), sw, sw, sw, sw)
        if t == 0:
            old = atom_add_acq_rel_gpu(st + Int64(4 * ST_CNT_C), Int32(1))
            if old == rows - Int32(1):
                st_relaxed_gpu(st + Int64(4 * ST_CNT_C), Int32(0))
                st_relaxed_gpu(st + Int64(4 * ST_EPOCH), ep)


def compile_reduce_seam_m():
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(ReduceSeamM(), _fake(BFloat16), _fake(BFloat16), _fake(BFloat16), Int64(0), Int64(0),
                        Int64(0), Int64(0), Int64(0), Int32(0), Float32(1e-5), Int32(1), Int64(0), stream,
                        options='--enable-tvm-ffi')


def compile_seam_gather_l(xl: bool = False):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(SeamGatherL(xl), _fake(BFloat16), _fake(BFloat16), _fake(BFloat16), _fake(BFloat16), Int64(0),
                        Int64(0), Int32(0), Float32(1e-5), Int32(1), Int64(0), Int64(0), Int64(0), stream,
                        options='--enable-tvm-ffi')


def compile_reduce_seam_l(src_f16: bool = False, col0: int = 0, dec: bool = False):
    assert col0 == 0 or src_f16
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(ReduceSeamL(src_f16, col0, dec), _fake(BFloat16), _fake(BFloat16), _fake(BFloat16), Int64(0),
                        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int32(0), Float32(1e-5), Int32(1), Int64(0),
                        Int64(0), Int64(0), stream, options='--enable-tvm-ffi')
