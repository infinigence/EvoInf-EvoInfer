"""    SeamGather  grid (M,) x 256, row m of this rank r: a = bf16(attn32[m]) (o_proj's split-K FP32 sum: the reference's
                BF16 o_proj output; the row re-zeroed for the next call's reductions), h = a + residual[m] (FP32),
                res_mid[m] = bf16(h), x = bf16((h rsqrt(mean h^2 + eps)) w_post) (sgl_kernel fused_add_rmsnorm), every
                -0.0 sent as +0.0, multimem.st into row r M + m of every rank's gather buffer GL (all -0.0 at rest);
                then the CTA polls its four local rows r' M + m until no -0.0 is left -- the data is its own flag.
    ReduceSeam  grid (M,) x 256, row m: for every owner o, the partial row q = o M + m of this rank's MoE --
                p = bf16(bf16(sum_k fma(w_k, y[slot_k])) + y[SH0 + q]) (TRT-LLM's finalize, then the shared expert's
                bf16 add) -- pushed into slot [r][m] of owner o's receive buffer R (all -0.0 at rest); this CTA's four
                GL rows back to -0.0 (the MoE that read them has completed); then its four slots R[0 .. 3][m] polled
                until no -0.0 is left, summed in rank order (FP32, one BF16 rounding), h = res_mid[m] + y (FP32),
                out[m] = bf16((h rsqrt(mean h^2 + eps)) w_head) (shared_head.norm), the slots re-filled with -0.0.

GL is double-buffered by a host call parity (every rank runs the same calls, and the harness's graphs hold even call
counts): call k uses GL[k % 2]. Rank s writes GL[k % 2] of rank r in call k + 2 only after its seam of call k + 1
observed rank r's call k + 1 rows, sent after rank r's reduce-scatter k (the re-arm) completed. Rank s pushes into R of
rank r for call k + 1 only after its seam of call k + 1 saw rank r's rows, i.e. after rank r's reduce-scatter of call
k (its reads and re-fills) completed. Mapping -0.0 to +0.0 changes no result.
"""
from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from . import fi_norm, norm, ptx

HID = 6144
THREADS = 256
VPT = HID // 8 // THREADS                  # 16-byte chunks (8 BF16) per thread: 3
WARPS = THREADS // 32
MAX_ROWS = 32                              # rows per rank (R: [4 sources][MAX_ROWS][HID] BF16)
SENTINEL = -32768                          # int16 view of BF16 -0.0
SENT2 = -2147450880                        # 0x80008000: two BF16 -0.0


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
def ld_v4_sys(addr: Int64, *, loc=None, ip=None):
    """16 bytes, relaxed at system scope (sees the peers' pushes; never an L1 hit)."""
    res = _asm(llvm.StructType.get_literal([T.i32()] * 4), [Int64(addr).ir_value(loc=loc, ip=ip)],
               "ld.relaxed.sys.global.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc, ip)
    return _v4(res, loc, ip)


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


@dsl_user_op
def unzero2(w: Int32, *, loc=None, ip=None) -> Int32:
    """Two BF16 halves with -0.0 (0x8000) replaced by +0.0."""
    return Int32(_asm(T.i32(), [Int32(w).ir_value(loc=loc, ip=ip)],
                      "{\n.reg .b32 lo, hi;\n.reg .pred pl, ph;\nand.b32 lo, $1, 0xFFFF;\nand.b32 hi, $1, 0xFFFF0000;\n"
                      "setp.eq.b32 pl, lo, 0x8000;\nsetp.eq.b32 ph, hi, 0x80000000;\nselp.b32 lo, 0, lo, pl;\n"
                      "selp.b32 hi, 0, hi, ph;\nor.b32 $0, lo, hi;\n}", "=r,r", loc, ip))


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


FI = fi_norm.FiCfg(HID)                    # the reference's rmsnorm / fused_add_rmsnorm configuration for 6144


class _NormSmem:
    """Shared memory of the staged reference reduction: two (2, 6144) BF16 tiles (x, r), its block-reduce buffer."""

    @staticmethod
    def alloc(smem):
        sx = smem.allocate_tensor(BFloat16, FI.stage_layout(), byte_alignment=16)
        sr = smem.allocate_tensor(BFloat16, FI.stage_layout(), byte_alignment=16)
        red = smem.allocate_tensor(Float32, FI.red_layout(), byte_alignment=16)
        rs = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
        return sx, sr, red, rs


@cute.jit
def _fi_rstd(sx, sr, red, rs, xw, rw, t, eps):
    """The reference's rstd of this CTA's row: xw / rw this thread's VPT chunks of x / r (4 BF16x2 words each, chunk
    i = elements 8 (t + 256 i) .. + 7; rw None: rmsnorm of x) staged at tile row 0, FlashInfer's reduction by threads
    0 .. 127 (fi_norm), the result broadcast to every thread."""
    for i in cutlass.range_constexpr(VPT):
        c = (t + Int32(THREADS * i)) * Int32(16)
        cute.arch.inline_ptx("st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                             read_only_args=[sx.iterator.toint() + c, xw[i][0], xw[i][1], xw[i][2], xw[i][3]])
        if cutlass.const_expr(rw is not None):
            cute.arch.inline_ptx("st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                                 read_only_args=[sr.iterator.toint() + c, rw[i][0], rw[i][1], rw[i][2], rw[i][3]])
    cute.arch.barrier()
    if t < Int32(FI.num_threads):
        ssum = Float32(0.0)
        if cutlass.const_expr(rw is not None):
            ssum = FI.row_sumsq(sx, sr, red, t, 1)
        else:
            ssum = FI.row_sumsq(sx, None, red, t, 1)
        if t == Int32(0):
            rs[0] = fi_norm.rstd_of(ssum, HID, eps)
    cute.arch.barrier()
    return rs[0]


class _NormSmem2:

    @staticmethod
    def alloc(smem):
        ssq = smem.allocate_tensor(Float32, cute.make_layout((HID,)), byte_alignment=16)
        red = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
        rs = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
        return ssq, red, rs


@cute.jit
def _fi_rstd2(ssq, red, rs, h, t, eps):
    sq = ssq.iterator.toint()
    for i in cutlass.range_constexpr(VPT):
        c = (t + Int32(THREADS * i)) * Int32(32)
        for q in cutlass.range_constexpr(2):
            v = [_mul(h[8 * i + 4 * q + k], h[8 * i + 4 * q + k]) for k in range(4)]
            ptx.sts_v4_f32(sq + c + Int32(16 * q), v[0], v[1], v[2], v[3])
    cute.arch.barrier()
    if t < Int32(64):
        # the chain starts from a register zero (a Python constant as an inline-PTX operand fails in NVVM)
        acc = cute.arch.inline_ptx("mov.b32 {$w0}, 0;", write_only_types=[Float32], read_only_args=[])
        for j in cutlass.range_constexpr(HID // 8 // 64):              # the reference thread's 12 chunks, in order
            cj = (t + Int32(64 * j)) * Int32(32)
            for q in cutlass.range_constexpr(2):
                x0, x1, x2, x3 = ptx.lds_v4_f32(sq + cj + Int32(16 * q))
                acc = _add(acc, x0)
                acc = _add(acc, x1)
                acc = _add(acc, x2)
                acc = _add(acc, x3)
        acc = fi_norm.warp_reduce(acc, operator.add, 32)
        lane = t % Int32(32)
        if lane == Int32(0):
            red[t // Int32(32)] = acc
        cute.arch.barrier(barrier_id=1, number_of_threads=64)
        if t == Int32(0):
            rs[0] = fi_norm.rstd_of(_add(red[0], red[1]), HID, eps)
    cute.arch.barrier()
    return rs[0]


@cute.jit
def _fma(a: Float32, b: Float32, c: Float32) -> Float32:
    return cute.arch.inline_ptx("fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};", write_only_types=[Float32],
                                read_only_args=[a, b, c])


@cute.jit
def _mul(a: Float32, b: Float32) -> Float32:
    return cute.arch.inline_ptx("mul.rn.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b])


@cute.jit
def _add(a: Float32, b: Float32) -> Float32:
    return cute.arch.inline_ptx("add.rn.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b])


# ----------------------------------------------------------------------------------------------- the seams
class SeamGather:
    def __init__(self, bf16_in: bool = False):
        # bf16_in: attn32 is the o_proj's BF16 output (its ordered split-K sum); else its FP32 reduction (re-zeroed)
        self.bf16_in = bool(bf16_in)

    @cute.jit
    def __call__(self, attn32: cute.Tensor, resid: cute.Tensor, w: cute.Tensor, res_mid: cute.Tensor, g_mc: Int64,
                 g_loc: Int64, rank: Int32, eps: Float32, rows: Int32, stream):
        self.kernel(attn32, resid, w, res_mid, g_mc, g_loc, rank, eps, rows).launch(
            grid=[rows, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, attn32: cute.Tensor, resid: cute.Tensor, w: cute.Tensor, res_mid: cute.Tensor, g_mc: Int64,
               g_loc: Int64, rank: Int32, eps: Float32, rows: Int32):
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        sx, sr, red, rs = _NormSmem.alloc(smem)
        wb = w.iterator.toint()
        wv = [ld_v4(wb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        rowb = (m * Int32(HID * 2)).to(Int64)
        rb = resid.iterator.toint() + rowb
        aw = []
        if cutlass.const_expr(self.bf16_in):
            abb = attn32.iterator.toint() + rowb
            for i in cutlass.range_constexpr(VPT):
                q0, q1, q2, q3 = ptx.ld_v4_cg(abb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64))
                aw.append([q0, q1, q2, q3])
        else:
            ab = attn32.iterator.toint() + (m * Int32(HID * 4)).to(Int64)
            av = []
            for i in cutlass.range_constexpr(VPT):
                c = ((t + Int32(THREADS * i)) * Int32(32)).to(Int64)
                x0, x1, x2, x3 = ptx.ld_v4_f32_cg(ab + c)
                x4, x5, x6, x7 = ptx.ld_v4_f32_cg(ab + c + Int64(16))
                av.append([x0, x1, x2, x3, x4, x5, x6, x7])
            zf = cute.arch.inline_ptx("mov.b32 {$w0}, 0;", write_only_types=[Float32], read_only_args=[])
            for i in cutlass.range_constexpr(VPT):
                c = ((t + Int32(THREADS * i)) * Int32(32)).to(Int64)
                ptx.st_v4_f32(ab + c, zf, zf, zf, zf)                 # re-armed for the next call's reductions
                ptx.st_v4_f32(ab + c + Int64(16), zf, zf, zf, zf)
            for i in cutlass.range_constexpr(VPT):
                aw.append([pack_bf16x2(av[i][2 * e], av[i][2 * e + 1]) for e in range(4)])   # the BF16 o_proj out
        rv = [ld_v4(rb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        h = []
        for i in cutlass.range_constexpr(VPT):
            for e in cutlass.range_constexpr(4):
                a0, a1 = unpack_bf16x2(aw[i][e])
                r0, r1 = unpack_bf16x2(rv[i][e])
                h.append(a0 + r0)
                h.append(a1 + r1)
        mb = res_mid.iterator.toint() + rowb
        for i in cutlass.range_constexpr(VPT):
            st_v4(mb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64),
                  pack_bf16x2(h[8 * i], h[8 * i + 1]), pack_bf16x2(h[8 * i + 2], h[8 * i + 3]),
                  pack_bf16x2(h[8 * i + 4], h[8 * i + 5]), pack_bf16x2(h[8 * i + 6], h[8 * i + 7]))
        rstd = _fi_rstd(sx, sr, red, rs, aw, rv, t, eps)       # fused_add_rmsnorm(attn, residual)
        gb = g_mc + ((rank * rows + m) * Int32(HID * 2)).to(Int64)
        for i in cutlass.range_constexpr(VPT):
            y = []
            for e in cutlass.range_constexpr(4):
                w0, w1 = unpack_bf16x2(wv[i][e])
                y.append(unzero2(pack_bf16x2((h[8 * i + 2 * e] * rstd) * w0, (h[8 * i + 2 * e + 1] * rstd) * w1)))
            mc_st_v4(gb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64), y[0], y[1], y[2], y[3])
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


class ReduceSeam:
    """grid (M, 4) x 256, CTA (m, o): the finalize of partial row q = o M + m of this rank's MoE (TRT-LLM's: the
    k-ordered FMA chain of the 8 BF16 expert rows, one BF16 rounding, then the shared expert's BF16 add) pushed into
    slot [r][m] of owner o's receive buffer R; with rearm_gl, GL row q back to -0.0. The CTA with o == r then receives
    row m: its four slots polled until no -0.0 is left, summed in rank order (FP32, one BF16 rounding), h = res_mid[m]
    + y, out[m] = bf16((h rstd) w_head) (shared_head.norm, the reference's reduction), the slots re-filled with -0.0."""

    def __init__(self, sh0: int, tab_w: int, rearm_gl: bool = True, solo: bool = False, parts: int = 1):
        self.solo = bool(solo)
        assert parts in (1, 2, 4) and (HID // 8) % parts == 0
        self.parts = int(parts)
        # rearm_gl: re-fill this CTA's GL row of the call (the gather path; the TP path's MoE input is local)
        self.sh0, self.tab_w, self.rearm_gl = int(sh0), int(tab_w), bool(rearm_gl)

    @cute.jit
    def __call__(self, res_mid: cute.Tensor, w: cute.Tensor, out: cute.Tensor, ybuf: Int64, tab: Int64, r0: Int64,
                 r1: Int64, r2: Int64, r3: Int64, g_loc: Int64, ghh_mc: Int64, rank: Int32, eps: Float32, rows: Int32,
                 stream):
        self.kernel(res_mid, w, out, ybuf, tab, r0, r1, r2, r3, g_loc, ghh_mc, rank, eps, rows).launch(
            grid=[rows, 4 * self.parts, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True,
            smem=120 * 1024 if self.solo else 0)

    @cute.kernel
    def kernel(self, res_mid: cute.Tensor, w: cute.Tensor, out: cute.Tensor, ybuf: Int64, tab: Int64, r0: Int64,
               r1: Int64, r2: Int64, r3: Int64, g_loc: Int64, ghh_mc: Int64, rank: Int32, eps: Float32, rows: Int32):
        t, _, _ = cute.arch.thread_idx()
        m, obk, _ = cute.arch.block_idx()
        PARTS = self.parts
        o = obk // Int32(PARTS)
        pt = obk - o * Int32(PARTS)
        smem = cutlass.utils.SmemAllocator()
        ssq, red, rs = _NormSmem2.alloc(smem)
        rowb = (m * Int32(HID * 2)).to(Int64)
        recv = (o == rank) & (pt == Int32(0))
        wv = [ld_v4(w.iterator.toint() + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        q = o * rows + m
        tb = tab + (q * Int32(8)).to(Int64) * Int64(4)
        wtb = tab + ((Int32(self.tab_w) + q * Int32(8)).to(Int64)) * Int64(4)
        sls = []
        wks = []
        for k in cutlass.range_constexpr(8):
            sls.append(ptx.ld_b32_cg(tb + Int64(4 * k)))
            wks.append(ptx.ld_f32_cg(wtb + Int64(4 * k)))
        rb = res_mid.iterator.toint() + rowb                     # (every CTA of row m: 4 x one 12-KB L2 read)
        rv = [ld_v4(rb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        # ---- the finalize of partial row o M + m, pushed to owner o
        own = r0
        if o == Int32(1):
            own = r1
        if o == Int32(2):
            own = r2
        if o == Int32(3):
            own = r3
        dst = own + ((rank * Int32(MAX_ROWS) + m) * Int32(HID * 2)).to(Int64)
        NCHP = (HID // 8) // PARTS                               # 16-byte chunks of this CTA's column range
        VPTP = (NCHP + THREADS - 1) // THREADS
        for i in cutlass.range_constexpr(VPTP):
            ci = t + Int32(THREADS * i)
            if ci < Int32(NCHP):
                c = ((pt * Int32(NCHP) + ci) * Int32(16)).to(Int64)
                ys = [ptx.ld_v4_cg(ybuf + (sls[k].to(Int64) * Int64(HID)) * Int64(2) + c) for k in range(8)]
                ss = ptx.ld_v4_cg(ybuf + ((Int32(self.sh0) + q).to(Int64) * Int64(HID)) * Int64(2) + c)
                pw = []
                for e in cutlass.range_constexpr(4):
                    vals = []
                    for hv in cutlass.range_constexpr(2):
                        acc = Float32(0.0)
                        for k in cutlass.range_constexpr(8):
                            yv = ptx.bf16x2_lo(ys[k][e]) if hv == 0 else ptx.bf16x2_hi(ys[k][e])
                            if cutlass.const_expr(k == 0):
                                acc = _mul(wks[k], yv)
                            else:
                                acc = _fma(wks[k], yv, acc)
                        sv = ptx.bf16x2_lo(ss[e]) if hv == 0 else ptx.bf16x2_hi(ss[e])
                        vals.append(_add(ptx.round_bf16(acc), sv))
                    pw.append(unzero2(pack_bf16x2(vals[0], vals[1])))
                st_v4(dst + c, pw[0], pw[1], pw[2], pw[3])
        sw = Int32(SENT2)
        if cutlass.const_expr(self.rearm_gl):
            # this CTA's GL row back to -0.0 (the MoE that read it has completed)
            if pt == Int32(0):
                gbase = g_loc + ((o * rows + m) * Int32(HID * 2)).to(Int64)
                for i in cutlass.range_constexpr(VPT):
                    st_v4(gbase + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64), sw, sw, sw, sw)
        if recv:
            mine = r0
            if rank == Int32(1):
                mine = r1
            if rank == Int32(2):
                mine = r2
            if rank == Int32(3):
                mine = r3
            addrs = []
            for s in cutlass.range_constexpr(4):
                base = mine + ((Int32(s * MAX_ROWS) + m) * Int32(HID * 2)).to(Int64)
                for i in cutlass.range_constexpr(VPT):
                    addrs.append(base + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64))
            qs = poll_load(addrs)
            sums = [[Float32(0.0)] * 8 for _ in range(VPT)]
            for s in cutlass.range_constexpr(4):
                for i in cutlass.range_constexpr(VPT):
                    qq = qs[s * VPT + i]
                    for e in cutlass.range_constexpr(4):
                        lo, hi = unpack_bf16x2(qq[e])
                        sums[i][2 * e] = sums[i][2 * e] + lo
                        sums[i][2 * e + 1] = sums[i][2 * e + 1] + hi
            for a in addrs:
                st_v4(a, sw, sw, sw, sw)
            h = []
            yw = []
            for i in cutlass.range_constexpr(VPT):
                wi = []
                for e in cutlass.range_constexpr(4):
                    wy = pack_bf16x2(sums[i][2 * e], sums[i][2 * e + 1])                     # the reduce-scatter's BF16
                    wi.append(wy)
                    ya, yb = unpack_bf16x2(wy)
                    r0f, r1f = unpack_bf16x2(rv[i][e])
                    h.append(ya + r0f)
                    h.append(yb + r1f)
                yw.append(wi)
            rstd = _fi_rstd2(ssq, red, rs, h, t, eps)             # fused_add_rmsnorm(y, residual): shared_head.norm
            ob = out.iterator.toint() + rowb
            gh = ghh_mc + ((rank * rows + m) * Int32(HID * 2)).to(Int64)
            for i in cutlass.range_constexpr(VPT):
                y = []
                for e in cutlass.range_constexpr(4):
                    w0, w1 = unpack_bf16x2(wv[i][e])
                    y.append(pack_bf16x2((h[8 * i + 2 * e] * rstd) * w0, (h[8 * i + 2 * e + 1] * rstd) * w1))
                co = ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)
                st_v4(ob + co, y[0], y[1], y[2], y[3])
                mc_st_v4(gh + co, unzero2(y[0]), unzero2(y[1]), unzero2(y[2]), unzero2(y[3]))


def _fake(dtype, align=16):
    return cute.runtime.make_fake_compact_tensor(dtype, (cute.sym_int(),), stride_order=(0,), assumed_align=align)


def compile_seam_gather(bf16_in=False):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(SeamGather(bf16_in), _fake(BFloat16 if bf16_in else Float32), _fake(BFloat16), _fake(BFloat16), _fake(BFloat16), Int64(0),
                        Int64(0), Int32(0), Float32(1e-5), Int32(1), stream, options='--enable-tvm-ffi')


def compile_reduce_seam(sh0, tab_w, rearm_gl=True, solo=False, parts=1):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(ReduceSeam(sh0, tab_w, rearm_gl, solo, parts), _fake(BFloat16), _fake(BFloat16), _fake(BFloat16), Int64(0), Int64(0),
                        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int32(0), Float32(1e-5), Int32(1),
                        stream, options='--enable-tvm-ffi')
