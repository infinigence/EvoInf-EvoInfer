"""The layer's two seams and its two collectives (DP4 TP4, four ranks on one NVSwitch), as CuTe-DSL kernels over
torch symmetric memory (peer / NVLS multicast mappings set up in prepare):

  SeamGather   post-attention seam + all-gather, one CTA per row m of this rank:
               x = attn + residual (FP32), rmid = BF16(x), y = BF16(x rsqrt(mean(x^2) + eps) w_post)
               (sgl_kernel.fused_add_rmsnorm: the norm of the unrounded FP32 sum); y is multimem.st'ed into every rank's
               gather buffer at row rank M + m (one NVLS store reaches all four copies); then the row's arrival flag is
               raised on every rank (multimem.red.release.sys) and the CTA acquire-spins until row m of every rank has
               arrived in its own copy -- the grid completes only once the whole [4 M, 6144] gather is local
  RsSeam       reduce-scatter + the next layer's input seam, one CTA per row m of this rank: raises its "partial
               complete" flag on every rank (its predecessor, the MoE, has completed on this rank) and acquire-spins
               until every rank's has; y = multimem.ld_reduce (FP32 accumulation, BF16 result) of row rank M + m of the
               four partials; x = y + rmid (FP32), residual_next = BF16(x), pre_next = BF16(x rsqrt(..) w_next)

Flags: int32 slots per (source rank, row), monotonic counts (one per call); each row's CTA keeps its own call count in
a local counter, so the target of a wait is count + 1. A rank can be at most one collective ahead of another (the
reduce-scatter of call k finishes on a rank only after every rank's MoE of call k completed, the gather of call k + 1
only after every rank's reduce-scatter of call k), so the gather / partial buffers are never overwritten while read.
"""
from __future__ import annotations

import operator

import torch

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

HID = 6144
WORLD = 4
MAXM = 192                     # rows per rank at most (32 requests x 6)
THREADS = 256
VPT = HID // 8 // THREADS      # 16-byte vectors per thread per row (3)
FA = 0                         # flag regions: the gather's arrivals, the reduce-scatter's partial-complete flags
FB = WORLD * MAXM
FC = 2 * WORLD * MAXM          # tensor-parallel o_proj (small batches): o_in gathered (4 slots), attended pushed (4)
FD = FC + 16
FE = FD + 48                   # OinBcast(rel)'s cumulative arrival counters: slot FE + 32 q (own 128-byte line) counts
                               # rank q's CTAs (+ 1 each per call); compared wrap-safe
NFLAGS = FE + 4 * 32 + 32
EPOCH = NFLAGS - 1             # (local counter) the call epoch: advanced by SeamGather's CTA 0, read by RsSum
TP_EP = NFLAGS - 2             # (local counter) the TP hops' epoch: advanced by OinBcast's CTA 0 (calls without rel:
                               # GemmTP's FC flags count exactly those calls)
TP_T = NFLAGS - 3              # (local counter) OinBcast(rel)'s cumulative target per source rank: + M per rel call
TP_MAXM = 64                   # rows per rank of the tensor-parallel o_proj path at most
TPK_MAXM = 96                  # rows per rank of the K-split o_proj path at most (GOK, RK)
OIN = 16384                    # o_proj's input width (64 heads x 256)
ARCH = "sm_103a"


def _asm(ret, vals, body, cons, loc, ip, side=True):
    return llvm.inline_asm(ret, vals, body, cons, has_side_effects=side, is_align_stack=False,
                           asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


def _v(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


@dsl_user_op
def ld_v4(addr: Int64, *, loc=None, ip=None):
    res = _asm(llvm.StructType.get_literal([T.i32()] * 4), [_v(Int64(addr), loc, ip)],
               "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc, ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def st_v4(addr: Int64, a: Uint32, b: Uint32, c: Uint32, d: Uint32, *, loc=None, ip=None) -> None:
    _asm(None, [_v(Int64(addr), loc, ip)] + [_v(Uint32(x), loc, ip) for x in (a, b, c, d)],
         "st.global.v4.u32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", loc, ip)


@dsl_user_op
def mc_st_v4(addr: Int64, a: Uint32, b: Uint32, c: Uint32, d: Uint32, *, loc=None, ip=None) -> None:
    """16 bytes to a multicast address: one NVLS store, every rank's copy written."""
    _asm(None, [_v(Int64(addr), loc, ip)] + [_v(Uint32(x), loc, ip) for x in (a, b, c, d)],
         "multimem.st.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", loc, ip)


@dsl_user_op
def mc_ld_reduce_bf16x8(addr: Int64, *, loc=None, ip=None):
    """The sum over the ranks of 8 BF16 at a multicast address (FP32 accumulation in the switch, BF16 result)."""
    res = _asm(llvm.StructType.get_literal([T.i32()] * 4), [_v(Int64(addr), loc, ip)],
               "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0, $1, $2, $3}, [$4];",
               "=r,=r,=r,=r,l", loc, ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def mc_red_release_add(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    """+v on every rank's copy of a multicast int32, release at system scope."""
    _asm(None, [_v(Int64(addr), loc, ip), _v(Int32(v), loc, ip)],
         "multimem.red.release.sys.global.add.u32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def ld_acquire_sys(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_v(Int64(addr), loc, ip)], "ld.acquire.sys.global.b32 $0, [$1];", "=r,l", loc, ip))


@dsl_user_op
def ld_relaxed_sys(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_v(Int64(addr), loc, ip)], "ld.relaxed.sys.global.b32 $0, [$1];", "=r,l", loc, ip))


@dsl_user_op
def ld_v4_sys(addr: Int64, *, loc=None, ip=None):
    """16 bytes, relaxed at system scope (sees the peers' multicast stores; never an L1 hit)."""
    res = _asm(llvm.StructType.get_literal([T.i32()] * 4), [_v(Int64(addr), loc, ip)],
               "ld.relaxed.sys.global.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc, ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def unzero2(w: Uint32, *, loc=None, ip=None) -> Uint32:
    """Two BF16 halves with -0.0 (0x8000, the Lamport sentinel) replaced by +0.0."""
    return Uint32(_asm(T.i32(), [_v(Uint32(w), loc, ip)],
                       "{\n.reg .b32 lo, hi;\n.reg .pred pl, ph;\nand.b32 lo, $1, 0xFFFF;\nand.b32 hi, $1, 0xFFFF0000;\n"
                       "setp.eq.b32 pl, lo, 0x8000;\nsetp.eq.b32 ph, hi, 0x80000000;\nselp.b32 lo, 0, lo, pl;\n"
                       "selp.b32 hi, 0, hi, ph;\nor.b32 $0, lo, hi;\n}", "=r,r", loc, ip, False))


@dsl_user_op
def ld_v4_cg(addr: Int64, *, loc=None, ip=None):
    """16 bytes through L2 only (ld.global.cg)."""
    res = _asm(llvm.StructType.get_literal([T.i32()] * 4), [_v(Int64(addr), loc, ip)],
               "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc, ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def f16x2_to_bf16x2_nz(w: Uint32, *, loc=None, ip=None) -> Uint32:
    """Two FP16 halves -> two BF16 (RN through FP32: the MoE finalize's rounding) with every -0.0 sent as +0.0."""
    return Uint32(_asm(T.i32(), [_v(Uint32(w), loc, ip)],
                       "{\n.reg .f16 l, h;\n.reg .f32 fl, fh;\n.reg .b32 r, lo, hi;\n.reg .pred pl, ph;\n"
                       "mov.b32 {l, h}, $1;\ncvt.f32.f16 fl, l;\ncvt.f32.f16 fh, h;\ncvt.rn.bf16x2.f32 r, fh, fl;\n"
                       "and.b32 lo, r, 0xFFFF;\nand.b32 hi, r, 0xFFFF0000;\nsetp.eq.b32 pl, lo, 0x8000;\n"
                       "setp.eq.b32 ph, hi, 0x80000000;\nselp.b32 lo, 0, lo, pl;\nselp.b32 hi, 0, hi, ph;\n"
                       "or.b32 $0, lo, hi;\n}", "=r,r", loc, ip, False))


@dsl_user_op
def has_sentinel4(a: Uint32, b: Uint32, c: Uint32, d: Uint32, *, loc=None, ip=None) -> Int32:
    """1 if any of the eight BF16 halves of (a, b, c, d) is -0.0, else 0."""
    body = "{\n.reg .b32 t;\n.reg .pred p;\nand.b32 t, $1, 0xFFFF;\nsetp.eq.b32 p, t, 0x8000;\n"
    body += "and.b32 t, $1, 0xFFFF0000;\nsetp.eq.or.b32 p, t, 0x80000000, p;\n"
    for r in (2, 3, 4):
        body += (f"and.b32 t, ${r}, 0xFFFF;\nsetp.eq.or.b32 p, t, 0x8000, p;\n"
                 f"and.b32 t, ${r}, 0xFFFF0000;\nsetp.eq.or.b32 p, t, 0x80000000, p;\n")
    body += "selp.b32 $0, 1, 0, p;\n}"
    return Int32(_asm(T.i32(), [_v(Uint32(x), loc, ip) for x in (a, b, c, d)], body, "=r,r,r,r,r", loc, ip, False))


@dsl_user_op
def red_release_gpu_add(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [_v(addr, loc, ip), _v(v, loc, ip)], "red.release.gpu.global.add.s32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def st_relaxed_i32(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [_v(addr, loc, ip), _v(v, loc, ip)], "st.relaxed.gpu.global.s32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def fence_sys(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.acq_rel.sys;", "", loc, ip)


@dsl_user_op
def nanosleep(ns: int, *, loc=None, ip=None) -> None:
    _asm(None, [], f"nanosleep.u32 {ns};", "", loc, ip)


@dsl_user_op
def bits_f32(a: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_v(Uint32(a), loc, ip)], "mov.b32 $0, $1;", "=f,r", loc, ip, False))


@dsl_user_op
def bf_lo(u: Uint32, *, loc=None, ip=None) -> Float32:
    return bits_f32(Uint32(u) << 16, loc=loc, ip=ip)


@dsl_user_op
def bf_hi(u: Uint32, *, loc=None, ip=None) -> Float32:
    return bits_f32(Uint32(u) & Uint32(0xFFFF0000), loc=loc, ip=ip)


@dsl_user_op
def pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """bf16(hi) << 16 | bf16(lo), round to nearest even."""
    return Uint32(_asm(T.i32(), [_v(Float32(lo), loc, ip), _v(Float32(hi), loc, ip)],
                       "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", loc, ip, False))


@dsl_user_op
def has_sentinel_f32x4(a: Uint32, b: Uint32, c: Uint32, d: Uint32, *, loc=None, ip=None) -> Int32:
    """1 if any of the four FP32 words is -0.0 (0x80000000, the Lamport sentinel of an FP32 slot), else 0."""
    body = ("{\n.reg .pred p;\nsetp.eq.b32 p, $1, 0x80000000;\nsetp.eq.or.b32 p, $2, 0x80000000, p;\n"
            "setp.eq.or.b32 p, $3, 0x80000000, p;\nsetp.eq.or.b32 p, $4, 0x80000000, p;\nselp.b32 $0, 1, 0, p;\n}")
    return Int32(_asm(T.i32(), [_v(Uint32(x), loc, ip) for x in (a, b, c, d)], body, "=r,r,r,r,r", loc, ip, False))


@cute.jit
def _pick(r: Int32, a0: Int64, a1: Int64, a2: Int64, a3: Int64):
    v = a3
    if r == Int32(0):
        v = a0
    if r == Int32(1):
        v = a1
    if r == Int32(2):
        v = a2
    return v


@cute.jit
def wait_geq(addr: Int64, target: Int32):
    """Spin (relaxed, system scope) until the flag reaches target, then one acquire load of it."""
    v = ld_relaxed_sys(addr)
    while v < target:
        v = ld_relaxed_sys(addr)
    ld_acquire_sys(addr)


@cute.jit
def row_rms(ss: Float32, red: cute.Tensor, eps: cutlass.Constexpr[float]) -> Float32:
    """rsqrt(mean of the row's squares + eps) over the CTA (every thread gets it; the 8 warp sums in one order)."""
    lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
    ws = cute.arch.warp_reduction(ss, operator.add)
    if lane == 0:
        red[warp] = ws
    cute.arch.barrier()
    tot = ((red[0] + red[1]) + (red[2] + red[3])) + ((red[4] + red[5]) + (red[6] + red[7]))
    return cute.math.rsqrt(tot / Float32(float(HID)) + Float32(eps))


class SeamGather:
    def __init__(self, eps: float):
        self.eps = float(eps)

    @cute.jit
    def __call__(self, attn: cute.Tensor, res: cute.Tensor, w: cute.Tensor, rmid: cute.Tensor, ctr: cute.Tensor,
                 g_mc: Int64, f_mc: Int64, f_own: Int64, M: Int32, rank: Int32, stream):
        self.kernel(attn, res, w, rmid, ctr, g_mc, f_mc, f_own, M, rank).launch(
            grid=[M, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, attn: cute.Tensor, res: cute.Tensor, w: cute.Tensor, rmid: cute.Tensor, ctr: cute.Tensor,
               g_mc: Int64, f_mc: Int64, f_own: Int64, M: Int32, rank: Int32):
        self.seam(attn, res, w, rmid, ctr, g_mc, f_mc, f_own, M, rank, False)

    @cute.jit
    def seam(self, attn: cute.Tensor, res: cute.Tensor, w: cute.Tensor, rmid: cute.Tensor, ctr: cute.Tensor,
             g_mc: Int64, f_mc: Int64, f_own: Int64, M: Int32, rank: Int32, tp: cutlass.Constexpr[bool]):
        tid, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        # the norm weight is an input: before the PDL wait
        wa = w.iterator.toint()
        wv = [ld_v4(wa + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(tp):
            if tid == 0:
                ep = ctr[TP_EP]
                if m == 0:
                    fence_sys()
                    mc_red_release_add(f_mc + Int64((FD + rank) * 4), Int32(1))
                for q in cutlass.range_constexpr(WORLD):
                    wait_geq(f_own + Int64((FD + q) * 4), ep)
            cute.arch.barrier()
        row = Int64(m) * Int64(HID * 2)
        aa = attn.iterator.toint() + row
        ra = res.iterator.toint() + row
        av = [ld_v4(aa + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        rv = [ld_v4(ra + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        ma = rmid.iterator.toint() + row
        xs = []
        ss = Float32(0.0)
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                xl = bf_lo(av[j][k]) + bf_lo(rv[j][k])
                xh = bf_hi(av[j][k]) + bf_hi(rv[j][k])
                ss = ss + xl * xl
                ss = ss + xh * xh
                xs.append(xl)
                xs.append(xh)
                pk.append(pack_bf16x2(xl, xh))
            st_v4(ma + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])
        rr = row_rms(ss, red, self.eps)
        ga = g_mc + (Int64(rank) * Int64(M) + Int64(m)) * Int64(HID * 2)
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                pk.append(pack_bf16x2((xs[8 * j + 2 * k] * rr) * bf_lo(wv[j][k]),
                                      (xs[8 * j + 2 * k + 1] * rr) * bf_hi(wv[j][k])))
            mc_st_v4(ga + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])
        cute.arch.barrier()
        if tid == 0:
            ep = ctr[FA + m] + 1
            ctr[FA + m] = ep
            if m == 0:
                ctr[EPOCH] = ctr[EPOCH] + 1
            mc_red_release_add(f_mc + Int64((FA + rank * MAXM + m) * 4), Int32(1))
            for q in cutlass.range_constexpr(WORLD):
                wait_geq(f_own + Int64((FA + q * MAXM + m) * 4), ep)


class SeamGatherL:
    """Lamport (data-as-flag) post-attention seam + all-gather, one CTA per row m of this rank: the seam as
    SeamGather's, every -0.0 of the normed row sent as +0.0, multimem.st'ed into row rank M + m of every rank's gather
    buffer GL (every element -0.0 at rest); then the CTA polls its four local rows q M + m (q = 0 .. 3) -- a thread's
    4 x 3 chunks as one batch of independent loads per round -- until no -0.0 is left: no release, no flag round trip.
    The grid completes once the whole [4 M, 6144] gather is local. RsSum(rearm) re-fills the rows with -0.0 after this
    rank's MoE (their reader) completed; two GL buffers alternate by call parity, so a peer's next store into a buffer
    (two calls later) follows the re-fill by a kernel boundary on this rank (its seam of the call in between)."""

    def __init__(self, eps: float, xl: bool = False):
        self.eps = float(eps)
        # xl: the normed row also plain-stored into the local XL (the MoE's early router input, moe_dp4 MoeKernel(ert)),
        # each row CTA then counting itself on CNTX (release) -- before its gather poll
        self.xl = bool(xl)

    @cute.jit
    def __call__(self, attn: cute.Tensor, res: cute.Tensor, w: cute.Tensor, rmid: cute.Tensor, ctr: cute.Tensor,
                 g_mc: Int64, g_loc: Int64, M: Int32, rank: Int32, xl_addr: Int64, cntx: Int64, stream):
        self.kernel(attn, res, w, rmid, ctr, g_mc, g_loc, M, rank, xl_addr, cntx).launch(
            grid=[M, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, attn: cute.Tensor, res: cute.Tensor, w: cute.Tensor, rmid: cute.Tensor, ctr: cute.Tensor,
               g_mc: Int64, g_loc: Int64, M: Int32, rank: Int32, xl_addr: Int64, cntx: Int64):
        tid, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        wa = w.iterator.toint()
        wv = [ld_v4(wa + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if (m == 0) & (tid == 0):
            ctr[EPOCH] = ctr[EPOCH] + 1                 # this call's epoch (RsSum's flag target)
        row = Int64(m) * Int64(HID * 2)
        aa = attn.iterator.toint() + row
        ra = res.iterator.toint() + row
        av = [ld_v4(aa + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        rv = [ld_v4(ra + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        ma = rmid.iterator.toint() + row
        xs = []
        ss = Float32(0.0)
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                xl = bf_lo(av[j][k]) + bf_lo(rv[j][k])
                xh = bf_hi(av[j][k]) + bf_hi(rv[j][k])
                ss = ss + xl * xl
                ss = ss + xh * xh
                xs.append(xl)
                xs.append(xh)
                pk.append(pack_bf16x2(xl, xh))
            st_v4(ma + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])
        rr = row_rms(ss, red, self.eps)
        ga = g_mc + (Int64(rank) * Int64(M) + Int64(m)) * Int64(HID * 2)
        xa = xl_addr + Int64(m) * Int64(HID * 2)
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                pk.append(unzero2(pack_bf16x2((xs[8 * j + 2 * k] * rr) * bf_lo(wv[j][k]),
                                              (xs[8 * j + 2 * k + 1] * rr) * bf_hi(wv[j][k]))))
            mc_st_v4(ga + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])
            if cutlass.const_expr(self.xl):
                st_v4(xa + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])
        if cutlass.const_expr(self.xl):
            cute.arch.barrier()                      # every thread's XL stores of the row issued
            if tid == 0:
                red_release_gpu_add(cntx, Int32(1))
        addrs = []
        for q in cutlass.range_constexpr(WORLD):
            base = g_loc + (Int64(q) * Int64(M) + Int64(m)) * Int64(HID * 2)
            for j in cutlass.range_constexpr(VPT):
                addrs.append(base + Int64((tid + THREADS * j) * 16))
        pend = Int32(1)
        while pend != Int32(0):
            vs = [ld_v4_sys(a) for a in addrs]
            pend = Int32(0)
            for v in vs:
                pend = pend | has_sentinel4(v[0], v[1], v[2], v[3])


class RsSeam:
    def __init__(self, eps: float):
        self.eps = float(eps)

    @cute.jit
    def __call__(self, rmid: cute.Tensor, w: cute.Tensor, pre_next: cute.Tensor, res_next: cute.Tensor,
                 ctr: cute.Tensor, p_mc: Int64, f_mc: Int64, f_own: Int64, M: Int32, rank: Int32, stream):
        self.kernel(rmid, w, pre_next, res_next, ctr, p_mc, f_mc, f_own, M, rank).launch(
            grid=[M, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, rmid: cute.Tensor, w: cute.Tensor, pre_next: cute.Tensor, res_next: cute.Tensor,
               ctr: cute.Tensor, p_mc: Int64, f_mc: Int64, f_own: Int64, M: Int32, rank: Int32):
        tid, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        wa = w.iterator.toint()
        wv = [ld_v4(wa + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        cute.arch.griddepcontrol_wait()                 # this rank's MoE partial is complete
        cute.arch.griddepcontrol_launch_dependents()
        if tid == 0:
            ep = ctr[FB + m] + 1
            ctr[FB + m] = ep
            fence_sys()
            mc_red_release_add(f_mc + Int64((FB + rank * MAXM + m) * 4), Int32(1))
            for q in cutlass.range_constexpr(WORLD):
                wait_geq(f_own + Int64((FB + q * MAXM + m) * 4), ep)
        cute.arch.barrier()
        row = Int64(m) * Int64(HID * 2)
        pa = p_mc + (Int64(rank) * Int64(M) + Int64(m)) * Int64(HID * 2)
        yv = [mc_ld_reduce_bf16x8(pa + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        ma = rmid.iterator.toint() + row
        rv = [ld_v4(ma + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        na = res_next.iterator.toint() + row
        xs = []
        ss = Float32(0.0)
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                xl = bf_lo(yv[j][k]) + bf_lo(rv[j][k])
                xh = bf_hi(yv[j][k]) + bf_hi(rv[j][k])
                ss = ss + xl * xl
                ss = ss + xh * xh
                xs.append(xl)
                xs.append(xh)
                pk.append(pack_bf16x2(xl, xh))
            st_v4(na + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])
        rr = row_rms(ss, red, self.eps)
        oa = pre_next.iterator.toint() + row
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                pk.append(pack_bf16x2((xs[8 * j + 2 * k] * rr) * bf_lo(wv[j][k]),
                                      (xs[8 * j + 2 * k + 1] * rr) * bf_hi(wv[j][k])))
            st_v4(oa + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])


class RsSum:
    """Reduce-scatter + the next layer's input seam when the MoE pushed its partial rows to their owners (moe_dp4
    push mode: rank r's partial row t of owner q in q's receive buffer at [r][t - q M]): CTA 0 releases this rank's
    "pushes complete" flag on every rank once its MoE has completed (after the PDL wait: the MoE grid's writes, peer
    stores included, are performed), every CTA waits for the four ranks' flags, then row m = the four local copies
    summed in rank order (FP32, one BF16 rounding), x = y + rmid, residual_next = BF16(x), pre_next = RMSNorm(x) w."""

    def __init__(self, eps: float, rearm: bool = False):
        self.eps = float(eps)
        self.rearm = bool(rearm)     # re-fill the call's Lamport gather rows q M + m with -0.0 (SeamGatherL's buffer)

    @cute.jit
    def __call__(self, rmid: cute.Tensor, w: cute.Tensor, pre_next: cute.Tensor, res_next: cute.Tensor,
                 ctr: cute.Tensor, recv: cute.Tensor, f_mc: Int64, f_own: Int64, g_loc: Int64, M: Int32, rank: Int32,
                 stream):
        self.kernel(rmid, w, pre_next, res_next, ctr, recv, f_mc, f_own, g_loc, M, rank).launch(
            grid=[M, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, rmid: cute.Tensor, w: cute.Tensor, pre_next: cute.Tensor, res_next: cute.Tensor,
               ctr: cute.Tensor, recv: cute.Tensor, f_mc: Int64, f_own: Int64, g_loc: Int64, M: Int32, rank: Int32):
        tid, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        wa = w.iterator.toint()
        wv = [ld_v4(wa + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        cute.arch.griddepcontrol_wait()                 # this rank's MoE (its partial pushes included) has completed
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.rearm):
            # the MoE that read the gather rows has completed: back to -0.0 (plain stores, drained under the flag wait)
            sw = Uint32(0x80008000)
            for q in cutlass.range_constexpr(WORLD):
                gb = g_loc + (Int64(q) * Int64(M) + Int64(m)) * Int64(HID * 2)
                for j in cutlass.range_constexpr(VPT):
                    st_v4(gb + Int64((tid + THREADS * j) * 16), sw, sw, sw, sw)
        if tid == 0:
            ep = ctr[EPOCH]                             # this call's epoch (SeamGather advanced it)
            if m == 0:
                fence_sys()
                mc_red_release_add(f_mc + Int64((FB + rank) * 4), Int32(1))
            for q in cutlass.range_constexpr(WORLD):
                wait_geq(f_own + Int64((FB + q) * 4), ep)
        cute.arch.barrier()
        row = Int64(m) * Int64(HID * 2)
        ra = recv.iterator.toint()
        pv = [[ld_v4(ra + (Int64(q) * Int64(M) * Int64(HID * 2) + row) + Int64((tid + THREADS * j) * 16))
               for q in range(WORLD)] for j in range(VPT)]
        ma = rmid.iterator.toint() + row
        rv = [ld_v4(ma + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        na = res_next.iterator.toint() + row
        xs = []
        ss = Float32(0.0)
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                lo = ((bf_lo(pv[j][0][k]) + bf_lo(pv[j][1][k])) + bf_lo(pv[j][2][k])) + bf_lo(pv[j][3][k])
                hi = ((bf_hi(pv[j][0][k]) + bf_hi(pv[j][1][k])) + bf_hi(pv[j][2][k])) + bf_hi(pv[j][3][k])
                y = pack_bf16x2(lo, hi)                 # the reduce-scatter's BF16 output
                xl = bf_lo(y) + bf_lo(rv[j][k])
                xh = bf_hi(y) + bf_hi(rv[j][k])
                ss = ss + xl * xl
                ss = ss + xh * xh
                xs.append(xl)
                xs.append(xh)
                pk.append(pack_bf16x2(xl, xh))
            st_v4(na + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])
        rr = row_rms(ss, red, self.eps)
        oa = pre_next.iterator.toint() + row
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                pk.append(pack_bf16x2((xs[8 * j + 2 * k] * rr) * bf_lo(wv[j][k]),
                                      (xs[8 * j + 2 * k + 1] * rr) * bf_hi(wv[j][k])))
            st_v4(oa + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])


class RsSumL:
    """Lamport reduce-scatter + the next layer's input seam: the MoE pushed its partial rows to their owners with every
    BF16 -0.0 sent as +0.0 (moe_dp4 push mode 2) into receive slots that are all -0.0 at rest, so the data is its own
    flag: after the PDL wait (this rank's MoE has completed) CTA m loads its four slots [q][m] (q = 0 .. 3) as one batch
    and re-loads a chunk until none of its BF16 is -0.0 -- no fence, no release, no flag round trip --, sums them in
    rank order (FP32, one BF16 rounding), re-fills the slots with -0.0, then x = y + rmid, residual_next = BF16(x),
    pre_next = RMSNorm(x) w. A peer pushes into these slots again in its next MoE, after its gather of the next call,
    which needs this rank's next seam -- launched after this kernel: the re-fill is ordered by kernel boundaries.
    rearm: also re-fill the call's Lamport gather rows q M + m (SeamGatherL's GL).
    push_col0 >= 0: the MoE left its partial in the FP16 accumulator (moe_dp4 no_fin) and pushed columns
    [0, push_col0) of every partial row itself (its early push, ep_rb row blocks); first this kernel pushes columns
    [push_col0, HID) of its four rows q M + m, bf16(fp16) with -0.0 sent as +0.0 (the finalize's rounding), into slot
    [rank][m] of owner q's receive buffer (a peer's next push into them follows the same kernel-boundary argument)."""

    def __init__(self, eps: float, rearm: bool = False, push_col0: int = -1, dec: bool = False):
        self.eps = float(eps)
        self.rearm = bool(rearm)
        self.push_col0 = int(push_col0)
        assert self.push_col0 < 0 or (self.push_col0 % 512 == 0 and self.push_col0 <= HID)
        # dec: also re-arm the call's MoE decision slots DEC[q M + m] (q < 4: -1) and (CTA 0) the XL ready counter
        # CNTX (0): the MoE that read them (moe_dp4 MoeKernel(ert)) has completed; a peer's next store into this
        # parity's slots (its MoE two calls later) follows by the kernel-boundary argument of the GL re-fill
        self.dec = bool(dec)

    @cute.jit
    def __call__(self, rmid: cute.Tensor, w: cute.Tensor, pre_next: cute.Tensor, res_next: cute.Tensor,
                 recv: cute.Tensor, g_loc: Int64, acc: Int64, r0: Int64, r1: Int64, r2: Int64, r3: Int64, M: Int32,
                 rank: Int32, dec: Int64, cntx: Int64, stream):
        self.kernel(rmid, w, pre_next, res_next, recv, g_loc, acc, r0, r1, r2, r3, M, rank, dec, cntx).launch(
            grid=[M, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, rmid: cute.Tensor, w: cute.Tensor, pre_next: cute.Tensor, res_next: cute.Tensor,
               recv: cute.Tensor, g_loc: Int64, acc: Int64, r0: Int64, r1: Int64, r2: Int64, r3: Int64, M: Int32,
               rank: Int32, dec: Int64, cntx: Int64):
        tid, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        wa = w.iterator.toint()
        wv = [ld_v4(wa + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        cute.arch.griddepcontrol_wait()                 # this rank's MoE has completed
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(0 <= self.push_col0 < HID):
            # the pushes first (the peers' critical path): chunk idx = tid + 256 it of the 4 x NV 16-byte chunks,
            # row q = idx // NV, columns col0 + 8 (idx % NV) .. + 7 (FP16 source, BF16 destination: the same offsets)
            NV = (HID - self.push_col0) // 8
            pvs = []
            pds = []
            for it in cutlass.range_constexpr(4 * NV // THREADS):
                idx = tid + THREADS * it
                q = idx // NV
                c = (idx - q * NV) * 8 + self.push_col0
                pvs.append(ld_v4_cg(acc + (Int64(q) * Int64(M) + Int64(m)) * Int64(HID * 2) + Int64(c * 2)))
                base = r3
                base = r2 if q == 2 else base
                base = r1 if q == 1 else base
                base = r0 if q == 0 else base
                pds.append(base + (Int64(rank) * Int64(M) + Int64(m)) * Int64(HID * 2) + Int64(c * 2))
            for it in cutlass.range_constexpr(4 * NV // THREADS):
                a0, a1, a2, a3 = pvs[it]
                st_v4(pds[it], f16x2_to_bf16x2_nz(a0), f16x2_to_bf16x2_nz(a1), f16x2_to_bf16x2_nz(a2),
                      f16x2_to_bf16x2_nz(a3))
        sw = Uint32(0x80008000)
        if cutlass.const_expr(self.rearm):
            for q in cutlass.range_constexpr(WORLD):
                gb = g_loc + (Int64(q) * Int64(M) + Int64(m)) * Int64(HID * 2)
                for j in cutlass.range_constexpr(VPT):
                    st_v4(gb + Int64((tid + THREADS * j) * 16), sw, sw, sw, sw)
        if cutlass.const_expr(self.dec):
            if tid < 2 * WORLD:
                nm = Uint32(0xFFFFFFFF)
                st_v4(dec + ((Int64(tid >> 1) * Int64(M) + Int64(m)) * Int64(32) + Int64((tid & 1) * 16)), nm, nm, nm,
                      nm)
            if (m == 0) & (tid == 0):
                st_relaxed_i32(cntx, Int32(0))
        row = Int64(m) * Int64(HID * 2)
        ma = rmid.iterator.toint() + row
        rv = [ld_v4(ma + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        ra = recv.iterator.toint()
        addrs = [[(ra + (Int64(q) * Int64(M) * Int64(HID * 2) + row)) + Int64((tid + THREADS * j) * 16)
                  for q in range(WORLD)] for j in range(VPT)]
        first = [[ld_v4_sys(addrs[j][q]) for q in range(WORLD)] for j in range(VPT)]
        pv = []
        for j in cutlass.range_constexpr(VPT):
            pj = []
            for q in cutlass.range_constexpr(WORLD):
                a0, a1, a2, a3 = first[j][q]
                while has_sentinel4(a0, a1, a2, a3) != Int32(0):
                    a0, a1, a2, a3 = ld_v4_sys(addrs[j][q])
                pj.append((a0, a1, a2, a3))
            pv.append(pj)
        for j in cutlass.range_constexpr(VPT):
            for q in cutlass.range_constexpr(WORLD):
                st_v4(addrs[j][q], sw, sw, sw, sw)
        na = res_next.iterator.toint() + row
        xs = []
        ss = Float32(0.0)
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                lo = ((bf_lo(pv[j][0][k]) + bf_lo(pv[j][1][k])) + bf_lo(pv[j][2][k])) + bf_lo(pv[j][3][k])
                hi = ((bf_hi(pv[j][0][k]) + bf_hi(pv[j][1][k])) + bf_hi(pv[j][2][k])) + bf_hi(pv[j][3][k])
                y = pack_bf16x2(lo, hi)                 # the reduce-scatter's BF16 output
                xl = bf_lo(y) + bf_lo(rv[j][k])
                xh = bf_hi(y) + bf_hi(rv[j][k])
                ss = ss + xl * xl
                ss = ss + xh * xh
                xs.append(xl)
                xs.append(xh)
                pk.append(pack_bf16x2(xl, xh))
            st_v4(na + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])
        rr = row_rms(ss, red, self.eps)
        oa = pre_next.iterator.toint() + row
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                pk.append(pack_bf16x2((xs[8 * j + 2 * k] * rr) * bf_lo(wv[j][k]),
                                      (xs[8 * j + 2 * k + 1] * rr) * bf_hi(wv[j][k])))
            st_v4(oa + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])


class OinBcast:
    """Tensor-parallel o_proj, step 1: this rank's M rows of o_in (the w_vc output, [M, 16384] BF16) multimem.st'ed
    into every rank's gathered o_in at rows [rank M, (rank + 1) M); CTA 0 advances the local TP epoch (the consumers'
    handshake target: GemmTP, SeamGatherTP).
    rel: every CTA, after its stores (CTA barrier), adds 1 to this rank's cumulative counter FE + 32 rank on every rank
    by one multimem.red.release.sys (no fence, no grid boundary in the hand-off), and CTA 0 advances the local target
    TP_T by M: GemmTP(cum) waits for each rank's counter >= TP_T instead of a release by its own first CTA after this
    grid completed (one counter per source rank, each on its own line: M reductions per address, not 4 M)."""
    T = 256

    def __init__(self, rel: bool = False):
        self.rel = bool(rel)

    @cute.jit
    def __call__(self, oin: cute.Tensor, res: cute.Tensor, ctr: cute.Tensor, g_mc: Int64, r_mc: Int64, f_mc: Int64,
                 M: Int32, rank: Int32, stream):
        self.kernel(oin, res, ctr, g_mc, r_mc, f_mc, M, rank).launch(grid=[M, 1, 1], block=[self.T, 1, 1],
                                                                     stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, oin: cute.Tensor, res: cute.Tensor, ctr: cute.Tensor, g_mc: Int64, r_mc: Int64, f_mc: Int64,
               M: Int32, rank: Int32):
        tid, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        # the residual rows are a call input: multicast before the PDL wait (into every rank's gathered residual)
        RV = HID * 2 // 16 // self.T                     # 3
        ra = res.iterator.toint() + Int64(m) * Int64(HID * 2)
        rd = r_mc + (Int64(rank) * Int64(M) + Int64(m)) * Int64(HID * 2)
        rv = [ld_v4(ra + Int64((tid + self.T * j) * 16)) for j in range(RV)]
        for j in cutlass.range_constexpr(RV):
            mc_st_v4(rd + Int64((tid + self.T * j) * 16), rv[j][0], rv[j][1], rv[j][2], rv[j][3])
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if (m == 0) & (tid == 0):
            if cutlass.const_expr(self.rel):
                ctr[TP_T] = ctr[TP_T] + M
            else:
                ctr[TP_EP] = ctr[TP_EP] + 1
        NV = OIN * 2 // 16 // self.T                     # 16-byte vectors per thread (8)
        sa = oin.iterator.toint() + Int64(m) * Int64(OIN * 2)
        da = g_mc + (Int64(rank) * Int64(M) + Int64(m)) * Int64(OIN * 2)
        vs = [ld_v4(sa + Int64((tid + self.T * j) * 16)) for j in range(NV)]
        for j in cutlass.range_constexpr(NV):
            mc_st_v4(da + Int64((tid + self.T * j) * 16), vs[j][0], vs[j][1], vs[j][2], vs[j][3])
        if cutlass.const_expr(self.rel):
            cute.arch.barrier()                         # the CTA's stores (residual + o_in rows) before the release
            if tid == 0:
                mc_red_release_add(f_mc + Int64((FE + 32 * rank) * 4), Int32(1))


class SeamAll:
    """The post-attention seam of the tensor-parallel o_proj path, for ALL 4 M gathered rows on every rank (no
    all-gather round): GemmTP multicast each rank's 1536-column slice of every row's attended output into every rank's
    attended buffer, OinBcast the residual rows into the gathered residual; after the PDL wait CTA 0 releases this
    rank's "slices complete" flag, every CTA waits for the four ranks', then row t (CTA t): x = attended + residual
    (FP32), y = BF16(x rsqrt(mean x^2 + eps) w) into the local gathered buffer (the same bits on every rank), and for
    this rank's own rows rmid = BF16(x). CTA 0 also advances the call epoch (RsSum's target)."""

    def __init__(self, eps: float):
        self.eps = float(eps)

    @cute.jit
    def __call__(self, att: cute.Tensor, gres: cute.Tensor, w: cute.Tensor, rmid: cute.Tensor, gath: cute.Tensor,
                 ctr: cute.Tensor, f_mc: Int64, f_own: Int64, M: Int32, rank: Int32, stream):
        self.kernel(att, gres, w, rmid, gath, ctr, f_mc, f_own, M, rank).launch(
            grid=[WORLD * M, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, att: cute.Tensor, gres: cute.Tensor, w: cute.Tensor, rmid: cute.Tensor, gath: cute.Tensor,
               ctr: cute.Tensor, f_mc: Int64, f_own: Int64, M: Int32, rank: Int32):
        tid, _, _ = cute.arch.thread_idx()
        t, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        wa = w.iterator.toint()
        wv = [ld_v4(wa + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if tid == 0:
            ep = ctr[TP_EP]
            if t == 0:
                ctr[EPOCH] = ctr[EPOCH] + 1
                fence_sys()
                mc_red_release_add(f_mc + Int64((FD + rank) * 4), Int32(1))
            for q in cutlass.range_constexpr(WORLD):
                wait_geq(f_own + Int64((FD + q) * 4), ep)
        cute.arch.barrier()
        row = Int64(t) * Int64(HID * 2)
        aa = att.iterator.toint() + row
        ra = gres.iterator.toint() + row
        av = [ld_v4(aa + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        rv = [ld_v4(ra + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        own = (t >= rank * M) & (t < rank * M + M)
        ma = rmid.iterator.toint() + Int64(t - rank * M) * Int64(HID * 2)
        xs = []
        ss = Float32(0.0)
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                xl = bf_lo(av[j][k]) + bf_lo(rv[j][k])
                xh = bf_hi(av[j][k]) + bf_hi(rv[j][k])
                ss = ss + xl * xl
                ss = ss + xh * xh
                xs.append(xl)
                xs.append(xh)
                pk.append(pack_bf16x2(xl, xh))
            if own:
                st_v4(ma + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])
        rr = row_rms(ss, red, self.eps)
        ga = gath.iterator.toint() + row
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                pk.append(pack_bf16x2((xs[8 * j + 2 * k] * rr) * bf_lo(wv[j][k]),
                                      (xs[8 * j + 2 * k + 1] * rr) * bf_hi(wv[j][k])))
            st_v4(ga + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])


class SeamAllL:
    """SeamAll with a Lamport hand-off from GemmTP: the attended buffer is all -0.0 at rest and GemmTP(lam_out) stores
    every -0.0 of its row slices as +0.0, so CTA t (after the PDL wait: this rank's GemmTP has completed) polls row t
    until none of its BF16 is -0.0 -- no fence, no release, no flag round trip --, re-fills it with -0.0 and computes the
    seam as SeamAll. The gathered residual rows are visible by then (OinBcast stores them before the peers' GemmTP
    handshake releases, which this rank's GemmTP acquired). A peer's GemmTP stores into the row again only after the
    next call's o_in handshake, which needs this rank's next OinBcast: the re-fill is ordered by kernel boundaries."""

    def __init__(self, eps: float):
        self.eps = float(eps)

    @cute.jit
    def __call__(self, att: cute.Tensor, gres: cute.Tensor, w: cute.Tensor, rmid: cute.Tensor, gath: cute.Tensor,
                 ctr: cute.Tensor, M: Int32, rank: Int32, stream):
        self.kernel(att, gres, w, rmid, gath, ctr, M, rank).launch(
            grid=[WORLD * M, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, att: cute.Tensor, gres: cute.Tensor, w: cute.Tensor, rmid: cute.Tensor, gath: cute.Tensor,
               ctr: cute.Tensor, M: Int32, rank: Int32):
        tid, _, _ = cute.arch.thread_idx()
        t, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        wa = w.iterator.toint()
        wv = [ld_v4(wa + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if (t == 0) & (tid == 0):
            ctr[EPOCH] = ctr[EPOCH] + 1
        row = Int64(t) * Int64(HID * 2)
        aa = att.iterator.toint() + row
        ra = gres.iterator.toint() + row
        rv = [ld_v4(ra + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        addrs = [aa + Int64((tid + THREADS * j) * 16) for j in range(VPT)]
        first = [ld_v4_sys(a) for a in addrs]
        av = []
        for j in cutlass.range_constexpr(VPT):
            a0, a1, a2, a3 = first[j]
            while has_sentinel4(a0, a1, a2, a3) != Int32(0):
                a0, a1, a2, a3 = ld_v4_sys(addrs[j])
            av.append((a0, a1, a2, a3))
        sw = Uint32(0x80008000)
        for j in cutlass.range_constexpr(VPT):
            st_v4(addrs[j], sw, sw, sw, sw)
        own = (t >= rank * M) & (t < rank * M + M)
        ma = rmid.iterator.toint() + Int64(t - rank * M) * Int64(HID * 2)
        xs = []
        ss = Float32(0.0)
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                xl = bf_lo(av[j][k]) + bf_lo(rv[j][k])
                xh = bf_hi(av[j][k]) + bf_hi(rv[j][k])
                ss = ss + xl * xl
                ss = ss + xh * xh
                xs.append(xl)
                xs.append(xh)
                pk.append(pack_bf16x2(xl, xh))
            if own:
                st_v4(ma + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])
        rr = row_rms(ss, red, self.eps)
        ga = gath.iterator.toint() + row
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                pk.append(pack_bf16x2((xs[8 * j + 2 * k] * rr) * bf_lo(wv[j][k]),
                                      (xs[8 * j + 2 * k + 1] * rr) * bf_hi(wv[j][k])))
            st_v4(ga + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])


class OinA2A:
    """The K-split o_proj's first hop (mid widths, a group of G ranks g0 .. g0 + G - 1, rank = g0 + l): grid G M,
    CTA b = (j, m) = (b // M, b % M) after the PDL wait (W_vc's o_in is complete) stores slice j (columns
    [KG j, KG (j + 1)), KG = 16384 / G) of this rank's o_in row m, every -0.0 sent as +0.0, into row l M + m of member
    g0 + j's GOK (a peer store; its own slice a local one), then polls its local GOK row j M + m (member j's row m)
    until no -0.0 is left: the grid completes once the group's G M o_in slices of this rank's K slice are local.
    GOK is all -0.0 at rest; KSeamP re-arms it after the GEMM that reads it (a member's next store into it follows
    by kernel boundaries: its reduce-scatter of the call observed this rank's MoE pushes, sent after KSeamP)."""

    def __init__(self, G: int):
        assert G in (2, 4)
        self.G = G

    @cute.jit
    def __call__(self, oin: cute.Tensor, g0: Int64, g1: Int64, g2: Int64, g3: Int64, M: Int32, rank: Int32, stream):
        self.kernel(oin, g0, g1, g2, g3, M, rank).launch(grid=[self.G * M, 1, 1], block=[THREADS, 1, 1],
                                                         stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, oin: cute.Tensor, g0: Int64, g1: Int64, g2: Int64, g3: Int64, M: Int32, rank: Int32):
        KG = OIN // self.G
        NV = KG * 2 // 16 // THREADS
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        j = b // M
        m = b - j * M
        l = rank % Int32(self.G)
        dst = _pick(rank - l + j, g0, g1, g2, g3) + (Int64(l) * Int64(M) + Int64(m)) * Int64(KG * 2)
        loc = _pick(rank, g0, g1, g2, g3)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        src = oin.iterator.toint() + Int64(m) * Int64(OIN * 2) + Int64(j) * Int64(KG * 2)
        vs = [ld_v4(src + Int64((tid + THREADS * i) * 16)) for i in range(NV)]
        for i in cutlass.range_constexpr(NV):
            st_v4(dst + Int64((tid + THREADS * i) * 16), unzero2(vs[i][0]), unzero2(vs[i][1]), unzero2(vs[i][2]),
                  unzero2(vs[i][3]))
        base = loc + (Int64(j) * Int64(M) + Int64(m)) * Int64(KG * 2)
        addrs = [base + Int64((tid + THREADS * i) * 16) for i in range(NV)]
        pend = Int32(1)
        while pend != Int32(0):
            pv = [ld_v4_sys(a) for a in addrs]
            pend = Int32(0)
            for v in pv:
                pend = pend | has_sentinel4(v[0], v[1], v[2], v[3])


class KSeamP:
    """The K-split o_proj's reduce-scatter + the post-attention seam + the Lamport all-gather, one CTA per row m of
    this rank (grid M): after the PDL wait (this rank's GemmKS has completed: its pushes are performed, GOK is read)
    CTA m re-arms GOK rows j M + m (j < G) with -0.0, polls its receive slots (s, m) (s < G: the group's FP32
    partials of row m, each the sum over member s's K slice; RK is [G][KMAX][6144] FP32, all -0.0 at rest) until no
    -0.0 is left, sums them in rank order (FP32; one BF16 rounding: the o_proj output, the DP path's attended row),
    re-arms them, then runs SeamGatherL's arithmetic on the row: rmid, the normed row multicast into row rank M + m of
    every rank's GL, the poll of GL rows q M + m. A member's next push into the slots follows by kernel boundaries (its
    GemmKS of the next call waits for this rank's next o_in slices, sent after this kernel)."""

    def __init__(self, eps: float, G: int, kmax: int, xl: bool = False):
        assert G in (2, 4)
        self.eps = float(eps)
        self.G = G
        self.kmax = kmax
        self.xl = bool(xl)              # as SeamGatherL(xl): the normed row into XL + a CNTX release

    @cute.jit
    def __call__(self, res: cute.Tensor, w: cute.Tensor, rmid: cute.Tensor, ctr: cute.Tensor, rk_loc: Int64,
                 gok_loc: Int64, g_mc: Int64, g_loc: Int64, M: Int32, rank: Int32, xl_addr: Int64, cntx: Int64, stream):
        self.kernel(res, w, rmid, ctr, rk_loc, gok_loc, g_mc, g_loc, M, rank, xl_addr, cntx).launch(
            grid=[M, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, res: cute.Tensor, w: cute.Tensor, rmid: cute.Tensor, ctr: cute.Tensor, rk_loc: Int64,
               gok_loc: Int64, g_mc: Int64, g_loc: Int64, M: Int32, rank: Int32, xl_addr: Int64, cntx: Int64):
        G = self.G
        KG = OIN // G
        NG = G * KG * 2 // 16 // THREADS             # 16-byte GOK chunks per thread (G rows of KG BF16)
        tid, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        row = Int64(m) * Int64(HID * 2)
        # the norm weight and the residual row are call inputs: before the PDL wait
        wa = w.iterator.toint()
        wv = [ld_v4(wa + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        ra = res.iterator.toint() + row
        rv = [ld_v4(ra + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if (m == 0) & (tid == 0):
            ctr[EPOCH] = ctr[EPOCH] + 1                 # this call's epoch (as SeamGatherL)
        sw = Uint32(0x80008000)
        sf = Uint32(0x80000000)
        for c in cutlass.range_constexpr(NG):
            e = tid + THREADS * c                        # chunk e of GOK rows j M + m: j = e // (KG / 8)
            jj = e // (KG // 8)
            st_v4(gok_loc + (Int64(jj) * Int64(M) + Int64(m)) * Int64(KG * 2) + Int64((e - jj * (KG // 8)) * 16),
                  sw, sw, sw, sw)
        # thread tid's columns 8 v .. 8 v + 7 (v = tid + 256 j): FP32 chunks 32 v and 32 v + 16 of each slot
        addrs = []
        for s_ in cutlass.range_constexpr(G):
            sb = rk_loc + (Int64(s_ * self.kmax) + Int64(m)) * Int64(HID * 4)
            for j in cutlass.range_constexpr(VPT):
                for h in cutlass.range_constexpr(2):
                    addrs.append(sb + Int64((tid + THREADS * j) * 32 + 16 * h))
        first = [ld_v4_sys(a) for a in addrs]
        pv = []
        for i in cutlass.range_constexpr(len(addrs)):
            a0, a1, a2, a3 = first[i]
            while has_sentinel_f32x4(a0, a1, a2, a3) != Int32(0):
                a0, a1, a2, a3 = ld_v4_sys(addrs[i])
            pv.append((a0, a1, a2, a3))
        for a in addrs:
            st_v4(a, sf, sf, sf, sf)
        ma = rmid.iterator.toint() + row
        xs = []
        ss = Float32(0.0)
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                h = k // 2
                e0 = 2 * (k % 2)
                lo = bits_f32(pv[2 * j + h][e0])
                hi = bits_f32(pv[2 * j + h][e0 + 1])
                for s_ in cutlass.range_constexpr(1, G):
                    lo = lo + bits_f32(pv[s_ * 2 * VPT + 2 * j + h][e0])
                    hi = hi + bits_f32(pv[s_ * 2 * VPT + 2 * j + h][e0 + 1])
                y = pack_bf16x2(lo, hi)                 # the o_proj output (one BF16 rounding of the FP32 sum)
                xl = bf_lo(y) + bf_lo(rv[j][k])
                xh = bf_hi(y) + bf_hi(rv[j][k])
                ss = ss + xl * xl
                ss = ss + xh * xh
                xs.append(xl)
                xs.append(xh)
                pk.append(pack_bf16x2(xl, xh))
            st_v4(ma + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])
        rr = row_rms(ss, red, self.eps)
        ga = g_mc + (Int64(rank) * Int64(M) + Int64(m)) * Int64(HID * 2)
        xa = xl_addr + Int64(m) * Int64(HID * 2)
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                pk.append(unzero2(pack_bf16x2((xs[8 * j + 2 * k] * rr) * bf_lo(wv[j][k]),
                                              (xs[8 * j + 2 * k + 1] * rr) * bf_hi(wv[j][k]))))
            mc_st_v4(ga + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])
            if cutlass.const_expr(self.xl):
                st_v4(xa + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])
        if cutlass.const_expr(self.xl):
            cute.arch.barrier()                      # every thread's XL stores of the row issued
            if tid == 0:
                red_release_gpu_add(cntx, Int32(1))
        gaddrs = []
        for q in cutlass.range_constexpr(WORLD):
            base = g_loc + (Int64(q) * Int64(M) + Int64(m)) * Int64(HID * 2)
            for j in cutlass.range_constexpr(VPT):
                gaddrs.append(base + Int64((tid + THREADS * j) * 16))
        pend = Int32(1)
        while pend != Int32(0):
            gv = [ld_v4_sys(a) for a in gaddrs]
            pend = Int32(0)
            for v in gv:
                pend = pend | has_sentinel4(v[0], v[1], v[2], v[3])


def _flat(dtype, align=16):
    return cute.runtime.make_fake_compact_tensor(dtype, (cute.sym_int(),), stride_order=(0,), assumed_align=align)


def _compile(obj, *fakes):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(obj, *fakes, stream, options=f"--enable-tvm-ffi --gpu-arch {ARCH}")


class Comm:
    """This rank's symmetric buffers (the gather buffer, the MoE partials, the flags), its local counters and the two
    compiled kernels. Built collectively in prepare (every rank, the same order)."""

    def __init__(self, target, eps: float, lam_sa: bool = False, oin_rel_maxm: int = 0):
        from torch._C._distributed_c10d import _SymmetricMemory

        dev = target.device
        self.rank, self.dev = target.rank, dev
        assert target.world == WORLD
        name = target.group_name
        n = WORLD * MAXM * HID
        self.g = _SymmetricMemory.empty_strided_p2p((n,), (1,), torch.bfloat16, dev, name)
        self.p = _SymmetricMemory.empty_strided_p2p((n,), (1,), torch.bfloat16, dev, name)
        self.r = _SymmetricMemory.empty_strided_p2p((n,), (1,), torch.bfloat16, dev, name)
        self.go = _SymmetricMemory.empty_strided_p2p((WORLD * TP_MAXM * OIN,), (1,), torch.bfloat16, dev, name)
        self.att = _SymmetricMemory.empty_strided_p2p((WORLD * TP_MAXM * HID,), (1,), torch.bfloat16, dev, name)
        self.gres = _SymmetricMemory.empty_strided_p2p((WORLD * TP_MAXM * HID,), (1,), torch.bfloat16, dev, name)
        self.f = _SymmetricMemory.empty_strided_p2p((NFLAGS,), (1,), torch.int32, dev, name)
        # the Lamport gather's buffers GL[2] (every element -0.0 at rest), alternating per call
        self.gln = n
        self.gl = _SymmetricMemory.empty_strided_p2p((2 * n,), (1,), torch.bfloat16, dev, name)
        self.gl.view(torch.int16).fill_(-32768)
        self.lpar = 0
        self.g.zero_()
        self.p.zero_()
        self.r.view(torch.int16).fill_(-32768)          # the Lamport receive slots: every element -0.0 at rest
        self.go.zero_()
        if lam_sa:
            self.att.view(torch.int16).fill_(-32768)    # SeamAllL's Lamport rows: every element -0.0 at rest
        else:
            self.att.zero_()
        self.lam_sa = bool(lam_sa)
        self.gres.zero_()
        self.f.zero_()
        torch.cuda.synchronize(dev)
        self.hg = _SymmetricMemory.rendezvous(self.g, name)
        self.hp = _SymmetricMemory.rendezvous(self.p, name)
        self.hr = _SymmetricMemory.rendezvous(self.r, name)
        self.hgo = _SymmetricMemory.rendezvous(self.go, name)
        self.hatt = _SymmetricMemory.rendezvous(self.att, name)
        self.hgres = _SymmetricMemory.rendezvous(self.gres, name)
        self.hf = _SymmetricMemory.rendezvous(self.f, name)
        self.hgl = _SymmetricMemory.rendezvous(self.gl, name)
        # the K-split o_proj path (mid widths): the gathered o_in slices GOK [G M][16384 / G] (G M x 16384 / G =
        # M x 16384 elements for any G) and the FP32 partials' receive slots RK [4][TPK_MAXM][HID], all -0.0 at rest
        self.gok = _SymmetricMemory.empty_strided_p2p((TPK_MAXM * OIN,), (1,), torch.bfloat16, dev, name)
        self.rk = _SymmetricMemory.empty_strided_p2p((WORLD * TPK_MAXM * HID,), (1,), torch.float32, dev, name)
        self.gok.view(torch.int16).fill_(-32768)
        self.rk.view(torch.int32).fill_(-2147483648)
        torch.cuda.synchronize(dev)
        self.hgok = _SymmetricMemory.rendezvous(self.gok, name)
        self.hrk = _SymmetricMemory.rendezvous(self.rk, name)
        assert self.hg.multicast_ptr and self.hp.multicast_ptr and self.hf.multicast_ptr and self.hgl.multicast_ptr, \
            "NVLS multicast unavailable"
        self.ctr = torch.zeros(NFLAGS, dtype=torch.int32, device=dev)
        self.rmid = torch.empty(MAXM * HID, dtype=torch.bfloat16, device=dev)
        from cutlass import BFloat16
        self.k_ag = _compile(SeamGather(eps), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16),
                             _flat(Int32), Int64(0), Int64(0), Int64(0), Int32(1), Int32(0))
        self.k_rs = _compile(RsSeam(eps), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16),
                             _flat(Int32), Int64(0), Int64(0), Int64(0), Int32(1), Int32(0))
        self.k_rsum = _compile(RsSum(eps), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16),
                               _flat(Int32), _flat(BFloat16), Int64(0), Int64(0), Int64(0), Int32(1), Int32(0))
        self.k_rsum_l = _compile(RsSum(eps, rearm=True), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16),
                                 _flat(BFloat16), _flat(Int32), _flat(BFloat16), Int64(0), Int64(0), Int64(0), Int32(1),
                                 Int32(0))
        # RsSumL variants by (rearm, push_col0): compiled on first use (rsl), the plan's in prepare (precompile)
        self.eps = float(eps)
        self.k_rsl_v = {}
        self.k_rsl = self.rsl(False, -1)
        self.k_rsl_g = self.rsl(True, -1)
        self.k_agl = _compile(SeamGatherL(eps), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16),
                              _flat(Int32), Int64(0), Int64(0), Int32(1), Int32(0), Int64(0), Int64(0))
        self.k_agl_x = _compile(SeamGatherL(eps, xl=True), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16),
                                _flat(BFloat16), _flat(Int32), Int64(0), Int64(0), Int32(1), Int32(0), Int64(0),
                                Int64(0))
        # OinBcast(rel) + GemmTP(cum) up to this many rows per rank (else the release by GemmTP's first CTA); it needs
        # SeamAllL (SeamAll's FD target is TP_EP, which rel calls do not advance)
        self.oin_rel_maxm = int(oin_rel_maxm) if lam_sa else 0
        self.k_obc = _compile(OinBcast(), _flat(BFloat16), _flat(BFloat16), _flat(Int32), Int64(0), Int64(0), Int64(0),
                              Int32(1), Int32(0))
        self.k_obc_rel = _compile(OinBcast(rel=True), _flat(BFloat16), _flat(BFloat16), _flat(Int32), Int64(0),
                                  Int64(0), Int64(0), Int32(1), Int32(0))
        self.k_sall_l = _compile(SeamAllL(eps), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16),
                                 _flat(BFloat16), _flat(Int32), Int32(1), Int32(0))
        self.k_sall = _compile(SeamAll(eps), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16),
                               _flat(BFloat16), _flat(Int32), Int64(0), Int64(0), Int32(1), Int32(0))
        self.k_a2a = {G: _compile(OinA2A(G), _flat(BFloat16), Int64(0), Int64(0), Int64(0), Int64(0), Int32(1),
                                  Int32(0)) for G in (2, 4)}
        self.k_kseam = {(G, x): _compile(KSeamP(eps, G, TPK_MAXM, xl=x), _flat(BFloat16), _flat(BFloat16),
                                         _flat(BFloat16), _flat(Int32), Int64(0), Int64(0), Int64(0), Int64(0), Int32(1),
                                         Int32(0), Int64(0), Int64(0))
                        for G in (2, 4) for x in (False, True)}
        # the MoE's early routing (moe_dp4 MoeKernel(ert)): XL [2][MAXM][HID] (the seam's local copy of this rank's
        # normed rows, by call parity), CNTX (one ready counter per parity, own 128-byte lines, 0 at rest), DEC
        # [2][4 MAXM][8] int32 (symmetric: every token's 8 routing decisions, multicast by its owner; -1 at rest)
        self.xl = torch.empty(2, MAXM * HID, dtype=torch.bfloat16, device=dev)
        self.cntx = torch.zeros(64, dtype=torch.int32, device=dev)
        self.dec = _SymmetricMemory.empty_strided_p2p((2 * WORLD * MAXM * 8,), (1,), torch.int32, dev, name)
        self.dec.fill_(-1)
        self.decn = WORLD * MAXM * 8                    # int32 words of one parity's DEC set
        torch.cuda.synchronize(dev)
        self.hdec = _SymmetricMemory.rendezvous(self.dec, name)
        assert self.hdec.multicast_ptr
        torch.distributed.barrier(group=target.cpu_group)   # every rank's flags are zero before anyone signals

    def gathered(self, M):
        return self.g[: WORLD * M * HID].view(WORLD * M, HID)

    def partial(self, M):
        return self.p[: WORLD * M * HID].view(WORLD * M, HID)

    def seam_gather(self, attn, residual, w_post, M):
        self.k_ag(attn.view(-1), residual.view(-1), w_post, self.rmid, self.ctr, self.hg.multicast_ptr,
                  self.hf.multicast_ptr, self.hf.buffer_ptrs[self.rank], M, self.rank)

    # ---- the Lamport gather (SeamGatherL; the gather rows re-armed by rs_sum(..., lamport=True))
    def seam_gather_l(self, attn, residual, w_post, M, xl=False):
        """Advances the call parity: gathered_l / rs_sum(lamport=True) of this call use GL[parity]. xl: also the
        MoE's early-routing input (XL + CNTX of this parity)."""
        self.cpar = self.lpar
        self.lpar ^= 1
        off = 2 * self.cpar * self.gln
        k = self.k_agl_x if xl else self.k_agl
        k(attn.view(-1), residual.view(-1), w_post, self.rmid, self.ctr, self.hgl.multicast_ptr + off,
          self.gl.data_ptr() + off, M, self.rank, self.xl[self.cpar].data_ptr() if xl else 0,
          self.cntx.data_ptr() + 128 * self.cpar if xl else 0)

    # ---- the K-split o_proj path (OinA2A -> attn.o_ks (GemmKS) -> KSeamP; the gather rows re-armed by RsSumL)
    def oin_a2a(self, oin, M, G):
        self.k_a2a[G](oin.view(-1), *self.hgok.buffer_ptrs, M, self.rank)

    def kseam(self, residual, w_post, M, G, xl=False):
        """Advances the call parity like seam_gather_l: gathered_l / rs_sum_l of this call use GL[parity]."""
        self.cpar = self.lpar
        self.lpar ^= 1
        off = 2 * self.cpar * self.gln
        self.k_kseam[G, bool(xl)](residual.view(-1), w_post, self.rmid, self.ctr, self.rk.data_ptr(),
                                  self.gok.data_ptr(), self.hgl.multicast_ptr + off, self.gl.data_ptr() + off, M,
                                  self.rank, self.xl[self.cpar].data_ptr() if xl else 0,
                                  self.cntx.data_ptr() + 128 * self.cpar if xl else 0)

    def gathered_l(self, M):
        return self.gl[self.cpar * self.gln: self.cpar * self.gln + WORLD * M * HID].view(WORLD * M, HID)

    # ---- the tensor-parallel o_proj path (M <= TP_MAXM)
    def oin_rel(self, M):
        """Whether this call's o_in hand-off is OinBcast(rel) + GemmTP(cum) (the same on every rank: M is)."""
        return M <= self.oin_rel_maxm

    def oin_bcast(self, oin, residual, M):
        k = self.k_obc_rel if self.oin_rel(M) else self.k_obc
        k(oin.view(-1), residual.view(-1), self.ctr, self.hgo.multicast_ptr, self.hgres.multicast_ptr,
          self.hf.multicast_ptr, M, self.rank)

    def gathered_oin(self, M):
        return self.go[: WORLD * M * OIN]

    def tp_args(self, M):
        """GemmTP's handshake / output addresses: (ctr_addr, f_rel, f_wait, attended multicast address); oin_rel:
        (the cumulative target, -, this rank's copy of the arrival counter FE, ...) for GemmTP(cum)."""
        if self.oin_rel(M):
            return (self.ctr.data_ptr() + 4 * TP_T, 0, self.hf.buffer_ptrs[self.rank] + 4 * FE,
                    self.hatt.multicast_ptr)
        return (self.ctr.data_ptr() + 4 * TP_EP, self.hf.multicast_ptr + 4 * (FC + self.rank),
                self.hf.buffer_ptrs[self.rank] + 4 * FC, self.hatt.multicast_ptr)

    def seam_all(self, w_post, M):
        if self.lam_sa:
            self.k_sall_l(self.att[: WORLD * M * HID], self.gres[: WORLD * M * HID], w_post, self.rmid, self.g,
                          self.ctr, M, self.rank)
            return
        self.k_sall(self.att[: WORLD * M * HID], self.gres[: WORLD * M * HID], w_post, self.rmid, self.g, self.ctr,
                    self.hf.multicast_ptr, self.hf.buffer_ptrs[self.rank], M, self.rank)

    def push_targets(self):
        """(the four ranks' receive-buffer addresses in rank order, this rank): moe_dp4.run(push=...)."""
        return tuple(self.hr.buffer_ptrs), self.rank

    def rs_sum(self, w_next, pre_next, res_next, M, lamport=False):
        if lamport:
            self.k_rsum_l(self.rmid, w_next, pre_next.view(-1), res_next.view(-1), self.ctr, self.r,
                          self.hf.multicast_ptr, self.hf.buffer_ptrs[self.rank],
                          self.gl.data_ptr() + 2 * self.cpar * self.gln, M, self.rank)
        else:
            self.k_rsum(self.rmid, w_next, pre_next.view(-1), res_next.view(-1), self.ctr, self.r,
                        self.hf.multicast_ptr, self.hf.buffer_ptrs[self.rank], 0, M, self.rank)

    def rsl(self, rearm, push_col0, dec=False):
        key = (bool(rearm), int(push_col0), bool(dec))
        k = self.k_rsl_v.get(key)
        if k is None:
            from cutlass import BFloat16
            k = self.k_rsl_v[key] = _compile(RsSumL(self.eps, rearm=key[0], push_col0=key[1], dec=key[2]),
                                             _flat(BFloat16), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16),
                                             _flat(BFloat16), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
                                             Int64(0), Int32(1), Int32(0), Int64(0), Int64(0))
        return k

    def rs_sum_l(self, w_next, pre_next, res_next, M, lamport_gather=False, push_col0=-1, acc=0, ert=False):
        """The Lamport reduce-scatter (the MoE pushed with moe_dp4.run(push=..., lamport=True)); push_col0 >= 0: the
        MoE ran with no_fin (its partial in the FP16 accumulator at acc) and pushed columns [0, push_col0) itself.
        ert: the MoE routed early (early_args): re-arm this call's DEC slots and CNTX."""
        k = self.rsl(lamport_gather, push_col0, ert)
        g = self.gl.data_ptr() + 2 * self.cpar * self.gln if lamport_gather else 0
        d, c = (self.dec.data_ptr() + self.cpar * self.decn * 4, self.cntx.data_ptr() + 128 * self.cpar) if ert else (0, 0)
        k(self.rmid, w_next, pre_next.view(-1), res_next.view(-1), self.r, g, acc, *self.hr.buffer_ptrs, M,
          self.rank, d, c)

    def early_args(self):
        """moe_dp4.run(early=...) of this call (the parity of its seam): (XL, CNTX address, DEC multicast / local)."""
        off = self.cpar * self.decn * 4
        return (self.xl[self.cpar], self.cntx.data_ptr() + 128 * self.cpar, self.hdec.multicast_ptr + off,
                self.dec.data_ptr() + off)

    def rs_seam(self, w_next, pre_next, res_next, M):
        self.k_rs(self.rmid, w_next, pre_next.view(-1), res_next.view(-1), self.ctr, self.hp.multicast_ptr,
                  self.hf.multicast_ptr, self.hf.buffer_ptrs[self.rank], M, self.rank)
