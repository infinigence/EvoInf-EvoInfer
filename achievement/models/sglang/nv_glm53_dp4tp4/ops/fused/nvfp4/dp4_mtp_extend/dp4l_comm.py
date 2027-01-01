"""The draft extend's two collectives and their seams (DP4 TP4, four ranks on one NVSwitch), as CuTe-DSL kernels over
torch symmetric memory (peer / NVLS multicast mappings set up in prepare).

  SeamGatherL  post-attention seam + Lamport all-gather, one CTA per row m of this rank: x = attn + residual (FP32),
               rmid = BF16(x), y = BF16(x rsqrt(mean(x^2) + eps) w_post) (sgl_kernel.fused_add_rmsnorm: the norm of the
               unrounded FP32 sum), multimem.st'ed into row rank M + m of every rank's gather buffer GL (all -0.0 at
               rest, every -0.0 of y sent as +0.0); then the CTA polls its four local rows until no -0.0 is left
  RsSumF       Lamport reduce-scatter + shared_head.norm: pushes its rows of the FP32 accumulator (BF16) to their owners,
               re-zeroes them, re-arms the call's GL rows, polls / sums its four receive slots in rank order,
               hidden = RMSNorm(rmid + y) w_head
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
FH = FE + 4 * 32               # EhNormMC's cumulative arrival counters (TP eh_proj): slot FH + 32 q counts rank q's CTAs
NFLAGS = FH + 4 * 32 + 32
EPOCH = NFLAGS - 1             # (local counter) the call epoch: advanced by SeamGather's CTA 0, read by RsSum
TP_EP = NFLAGS - 2             # (local counter) the TP hops' epoch: advanced by OinBcast's CTA 0 (calls without rel:
                               # GemmTP's FC flags count exactly those calls)
TP_T = NFLAGS - 3              # (local counter) OinBcast(rel)'s cumulative target per source rank: + M per rel call
TP_TE = NFLAGS - 4             # (local counter) EhNormMC's cumulative target per source rank: + 2 M per call
OWN_T = NFLAGS - 5             # (local counter) the own-row routing's exchange target: + 1 per call (RouteTable4)
# the own-row routing's exchange buffer XR (int32, symmetric): rank q's records [MAXM x 8 x (expert | rank << 9,
# weight)] at XR_REC + q XR_RECW, its per-expert counts at XR_CNT + q XR_CNTW, its cumulative arrival flag at
# XR_FLAG + 32 q (own 128-byte line)
XR_RECW = MAXM * 8 * 2
XR_REC = 0
XR_CNTW = 264
XR_CNT = WORLD * XR_RECW
XR_FLAG = XR_CNT + WORLD * XR_CNTW
XR_WORDS = XR_FLAG + WORLD * 32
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


class SeamGatherL:
    """Lamport (data-as-flag) post-attention seam + all-gather, one CTA per row m of this rank: the seam as
    SeamGather's, every -0.0 of the normed row sent as +0.0, multimem.st'ed into row rank M + m of every rank's gather
    buffer GL (every element -0.0 at rest); then the CTA polls its four local rows q M + m (q = 0 .. 3) -- a thread's
    4 x 3 chunks as one batch of independent loads per round -- until no -0.0 is left: no release, no flag round trip.
    The grid completes once the whole [4 M, 6144] gather is local. RsSum(rearm) re-fills the rows with -0.0 after this
    rank's MoE (their reader) completed; two GL buffers alternate by call parity, so a peer's next store into a buffer
    (two calls later) follows the re-fill by a kernel boundary on this rank (its seam of the call in between)."""

    def __init__(self, eps: float):
        self.eps = float(eps)

    @cute.jit
    def __call__(self, attn: cute.Tensor, res: cute.Tensor, w: cute.Tensor, rmid: cute.Tensor, ctr: cute.Tensor,
                 g_mc: Int64, g_loc: Int64, M: Int32, rank: Int32, stream):
        self.kernel(attn, res, w, rmid, ctr, g_mc, g_loc, M, rank).launch(
            grid=[M, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, attn: cute.Tensor, res: cute.Tensor, w: cute.Tensor, rmid: cute.Tensor, ctr: cute.Tensor,
               g_mc: Int64, g_loc: Int64, M: Int32, rank: Int32):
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
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                pk.append(unzero2(pack_bf16x2((xs[8 * j + 2 * k] * rr) * bf_lo(wv[j][k]),
                                              (xs[8 * j + 2 * k + 1] * rr) * bf_hi(wv[j][k]))))
            mc_st_v4(ga + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])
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


class SeamGatherOwn(SeamGatherL):
    """SeamGatherL for the own-row routing (OWNR): the same seam and multicast of the normed row, which is also stored
    plainly into xown[m] (the router of this rank's own rows reads it after this grid), and no poll -- GatherPoll
    waits for the peers' rows while the own rows are routed."""

    @cute.jit
    def __call__(self, attn: cute.Tensor, res: cute.Tensor, w: cute.Tensor, rmid: cute.Tensor, ctr: cute.Tensor,
                 xown: cute.Tensor, g_mc: Int64, M: Int32, rank: Int32, stream):
        self.kown(attn, res, w, rmid, ctr, xown, g_mc, M, rank).launch(
            grid=[M, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kown(self, attn: cute.Tensor, res: cute.Tensor, w: cute.Tensor, rmid: cute.Tensor, ctr: cute.Tensor,
             xown: cute.Tensor, g_mc: Int64, M: Int32, rank: Int32):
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
        xa = xown.iterator.toint() + row
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                pk.append(unzero2(pack_bf16x2((xs[8 * j + 2 * k] * rr) * bf_lo(wv[j][k]),
                                              (xs[8 * j + 2 * k + 1] * rr) * bf_hi(wv[j][k]))))
            mc_st_v4(ga + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])
            st_v4(xa + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])


class GatherPoll:
    """The Lamport gather's arrival check of the own-row routing path: CTA m polls the four local rows q M + m of the
    gather buffer (SeamGatherOwn's multicasts) until no -0.0 is left; the grid completes once the whole [4 M, 6144]
    gather is local (the experts' first reader comes after it)."""

    @cute.jit
    def __call__(self, dummy: cute.Tensor, g_loc: Int64, M: Int32, stream):
        self.kernel(dummy, g_loc, M).launch(grid=[M, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, dummy: cute.Tensor, g_loc: Int64, M: Int32):
        tid, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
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

    def __init__(self, eps: float, rearm: bool = False, push_col0: int = -1):
        self.eps = float(eps)
        self.rearm = bool(rearm)
        self.push_col0 = int(push_col0)
        assert self.push_col0 < 0 or (self.push_col0 % 512 == 0 and self.push_col0 <= HID)

    @cute.jit
    def __call__(self, rmid: cute.Tensor, w: cute.Tensor, pre_next: cute.Tensor, res_next: cute.Tensor,
                 recv: cute.Tensor, g_loc: Int64, acc: Int64, r0: Int64, r1: Int64, r2: Int64, r3: Int64, M: Int32,
                 rank: Int32, stream):
        self.kernel(rmid, w, pre_next, res_next, recv, g_loc, acc, r0, r1, r2, r3, M, rank).launch(
            grid=[M, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, rmid: cute.Tensor, w: cute.Tensor, pre_next: cute.Tensor, res_next: cute.Tensor,
               recv: cute.Tensor, g_loc: Int64, acc: Int64, r0: Int64, r1: Int64, r2: Int64, r3: Int64, M: Int32,
               rank: Int32):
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

    def __init__(self, rel: bool = False, res: bool = True):
        self.rel = bool(rel)
        self.res = bool(res)    # multicast the residual rows too (False: the TP eh_proj already put them in gres)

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
        if cutlass.const_expr(self.res):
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


class SeamAllL:
    """SeamAll with a Lamport hand-off from GemmTP: the attended buffer is all -0.0 at rest and GemmTP(lam_out) stores
    every -0.0 of its row slices as +0.0, so CTA t (after the PDL wait: this rank's GemmTP has completed) polls row t
    until none of its BF16 is -0.0 -- no fence, no release, no flag round trip --, re-fills it with -0.0 and computes the
    seam as SeamAll. The gathered residual rows are visible by then (OinBcast stores them before the peers' GemmTP
    handshake releases, which this rank's GemmTP acquired). A peer's GemmTP stores into the row again only after the
    next call's o_in handshake, which needs this rank's next OinBcast: the re-fill is ordered by kernel boundaries."""

    def __init__(self, eps: float, lam_res: bool = False):
        self.eps = float(eps)
        # lam_res: the gathered residual rows are Lamport too (the TP eh_proj's multicast slices, -0.0 at rest):
        # polled like the attended rows and re-filled with -0.0 after the read (this rank's last reader of them)
        self.lam_res = bool(lam_res)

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
        sw = Uint32(0x80008000)
        rv = []
        if cutlass.const_expr(self.lam_res):
            raddrs = [ra + Int64((tid + THREADS * j) * 16) for j in range(VPT)]
            rfirst = [ld_v4_sys(a) for a in raddrs]
            for j in cutlass.range_constexpr(VPT):
                b0, b1, b2, b3 = rfirst[j]
                while has_sentinel4(b0, b1, b2, b3) != Int32(0):
                    b0, b1, b2, b3 = ld_v4_sys(raddrs[j])
                rv.append((b0, b1, b2, b3))
            for j in cutlass.range_constexpr(VPT):
                st_v4(raddrs[j], sw, sw, sw, sw)
        else:
            rv = [ld_v4(ra + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        addrs = [aa + Int64((tid + THREADS * j) * 16) for j in range(VPT)]
        first = [ld_v4_sys(a) for a in addrs]
        av = []
        for j in cutlass.range_constexpr(VPT):
            a0, a1, a2, a3 = first[j]
            while has_sentinel4(a0, a1, a2, a3) != Int32(0):
                a0, a1, a2, a3 = ld_v4_sys(addrs[j])
            av.append((a0, a1, a2, a3))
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


class PollCopy:
    """The TP eh_proj's hand-off to this rank's input RMSNorm: CTA m polls row rank M + m of the gathered residual
    (Lamport: the four ranks' 1536-column slices, multicast by their GemmTP, every element -0.0 at rest) until no -0.0
    is left, then copies it into the local residual row m (the RMSNorm's input). SeamAllL re-fills the rows later."""

    @cute.jit
    def __call__(self, gres: cute.Tensor, out: cute.Tensor, M: Int32, rank: Int32, stream):
        self.kernel(gres, out, M, rank).launch(grid=[M, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, gres: cute.Tensor, out: cute.Tensor, M: Int32, rank: Int32):
        tid, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        ra = gres.iterator.toint() + (Int64(rank) * Int64(M) + Int64(m)) * Int64(HID * 2)
        oa = out.iterator.toint() + Int64(m) * Int64(HID * 2)
        addrs = [ra + Int64((tid + THREADS * j) * 16) for j in range(VPT)]
        first = [ld_v4_sys(a) for a in addrs]
        for j in cutlass.range_constexpr(VPT):
            a0, a1, a2, a3 = first[j]
            while has_sentinel4(a0, a1, a2, a3) != Int32(0):
                a0, a1, a2, a3 = ld_v4_sys(addrs[j])
            st_v4(oa + Int64((tid + THREADS * j) * 16), a0, a1, a2, a3)


def _flat(dtype, align=16):
    return cute.runtime.make_fake_compact_tensor(dtype, (cute.sym_int(),), stride_order=(0,), assumed_align=align)


def _compile(obj, *fakes):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(obj, *fakes, stream, options=f"--enable-tvm-ffi --gpu-arch {ARCH}")


@dsl_user_op
def ld_v4_f32_cg(addr: Int64, *, loc=None, ip=None):
    """16 bytes (4 fp32) through L2 only (ld.global.cg)."""
    res = _asm(llvm.StructType.get_literal([T.f32()] * 4), [_v(Int64(addr), loc, ip)],
               "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", loc, ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


class RsSumF:
    """Lamport reduce-scatter + shared_head.norm, the partial in the MoE's FP32 accumulator acc [4 M, 6144] (moe_bf16
    g2: every routed pair's w * bf16(y) and the shared expert's rows red.add'ed into it). One CTA per row m of this
    rank, after the PDL wait (this rank's MoE has completed):
      1. push: rows q M + m (q = 0 .. 3) of acc, rounded to BF16 (the partial's BF16 rounding, every -0.0 sent as
         +0.0), into slot [rank][m] of owner q's receive buffer (all -0.0 at rest), and acc's rows back to zero (the
         next call's MoE accumulates from zero);
      2. re-fill the call's Lamport gather rows q M + m (SeamGatherL's GL) with -0.0 (their reader, the MoE, is done);
      3. RsSumL's tail: poll the four slots [q][m] until no -0.0 is left, sum them in rank order (FP32, one BF16
         rounding: the reduce-scatter's output), re-fill them with -0.0; x = y + rmid, hidden = RMSNorm(x) w.
    A peer pushes into these slots again in its next MoE's reduce-scatter, after its gather of the next call, which
    needs this rank's next seam -- launched after this kernel: the re-fills are ordered by kernel boundaries (the
    gather rows alternate by call parity, as SeamGatherL's)."""

    def __init__(self, eps: float, rearm: bool = True):
        self.eps = float(eps)
        self.rearm = bool(rearm)     # 2. (the Lamport gather path); the TP o_proj path's MoE input is SeamAllL's plain g

    @cute.jit
    def __call__(self, rmid: cute.Tensor, w: cute.Tensor, out: cute.Tensor, recv: cute.Tensor, g_loc: Int64,
                 acc: Int64, r0: Int64, r1: Int64, r2: Int64, r3: Int64, M: Int32, rank: Int32, stream):
        self.kernel(rmid, w, out, recv, g_loc, acc, r0, r1, r2, r3, M, rank).launch(
            grid=[M, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, rmid: cute.Tensor, w: cute.Tensor, out: cute.Tensor, recv: cute.Tensor, g_loc: Int64,
               acc: Int64, r0: Int64, r1: Int64, r2: Int64, r3: Int64, M: Int32, rank: Int32):
        tid, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        wa = w.iterator.toint()
        wv = [ld_v4(wa + Int64((tid + THREADS * j) * 16)) for j in range(VPT)]
        cute.arch.griddepcontrol_wait()                 # this rank's MoE has completed
        cute.arch.griddepcontrol_launch_dependents()
        # 1. the pushes first (the peers' critical path): thread tid's 16-byte chunks c = tid + 256 j (8 columns) of
        # the four rows q M + m
        # every row's loads first (4 x VPT x 2 independent 16-byte loads in flight per thread), then the stores
        arows = []
        drows = []
        vals = []
        for q in cutlass.range_constexpr(WORLD):
            base = r3
            base = r2 if q == 2 else base
            base = r1 if q == 1 else base
            base = r0 if q == 0 else base
            arow = acc + (Int64(q) * Int64(M) + Int64(m)) * Int64(HID * 4)
            arows.append(arow)
            drows.append(base + (Int64(rank) * Int64(M) + Int64(m)) * Int64(HID * 2))
            vq = []
            for j in cutlass.range_constexpr(VPT):
                c = (tid + THREADS * j) * 8
                vq.append((ld_v4_f32_cg(arow + Int64(c * 4)), ld_v4_f32_cg(arow + Int64(c * 4 + 16))))
            vals.append(vq)
        zw = Uint32(0)
        sw = Uint32(0x80008000)
        # 1. re-arm this call's gather rows back to -0.0 and fence at .sys scope BEFORE pushing R to peers,
        # so even when 1-layer CUDA Graph capture freezes host self.lpar onto one GL buffer, a fast peer that
        # observes our R push and enters the next SeamGatherL can never race with our local GL re-arm stores.
        if cutlass.const_expr(self.rearm):
            for q in cutlass.range_constexpr(WORLD):
                gb = g_loc + (Int64(q) * Int64(M) + Int64(m)) * Int64(HID * 2)
                for j in cutlass.range_constexpr(VPT):
                    st_v4(gb + Int64((tid + THREADS * j) * 16), sw, sw, sw, sw)
            fence_sys()
        # 2. push partials to peers and re-zero acc
        for q in cutlass.range_constexpr(WORLD):
            for j in cutlass.range_constexpr(VPT):
                c = (tid + THREADS * j) * 8
                (a0, a1, a2, a3), (a4, a5, a6, a7) = vals[q][j]
                st_v4(drows[q] + Int64(c * 2), unzero2(pack_bf16x2(a0, a1)), unzero2(pack_bf16x2(a2, a3)),
                      unzero2(pack_bf16x2(a4, a5)), unzero2(pack_bf16x2(a6, a7)))
        for q in cutlass.range_constexpr(WORLD):
            for j in cutlass.range_constexpr(VPT):
                c = (tid + THREADS * j) * 8
                st_v4(arows[q] + Int64(c * 4), zw, zw, zw, zw)
                st_v4(arows[q] + Int64(c * 4 + 16), zw, zw, zw, zw)
        # 3. poll this rank's four slots, sum, seam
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
        xs = []
        ss = Float32(0.0)
        for j in cutlass.range_constexpr(VPT):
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
        rr = row_rms(ss, red, self.eps)
        oa = out.iterator.toint() + row
        for j in cutlass.range_constexpr(VPT):
            pk = []
            for k in cutlass.range_constexpr(4):
                pk.append(pack_bf16x2((xs[8 * j + 2 * k] * rr) * bf_lo(wv[j][k]),
                                      (xs[8 * j + 2 * k + 1] * rr) * bf_hi(wv[j][k])))
            st_v4(oa + Int64((tid + THREADS * j) * 16), pk[0], pk[1], pk[2], pk[3])


class Comm:
    """This rank's symmetric buffers -- the Lamport gather buffers GL[2] (alternating per call, every element -0.0 at
    rest), the Lamport receive slots R [4][MAXM][HID] (-0.0 at rest) and the tensor-parallel o_proj path's buffers
    (the gathered o_in / residual rows, the attended slices (Lamport), the flags) -- and the collective kernels. Built
    collectively in prepare (every rank, the same order).
    """

    def __init__(self, target, eps: float, oin_rel_maxm: int = 12):
        from torch._C._distributed_c10d import _SymmetricMemory

        dev = target.device
        self.rank, self.dev = target.rank, dev
        assert target.world == WORLD
        name = target.group_name
        n = WORLD * MAXM * HID
        self.gln = n
        self.gl = _SymmetricMemory.empty_strided_p2p((2 * n,), (1,), torch.bfloat16, dev, name)
        self.gl.view(torch.int16).fill_(-32768)
        self.r = _SymmetricMemory.empty_strided_p2p((n,), (1,), torch.bfloat16, dev, name)
        self.r.view(torch.int16).fill_(-32768)
        self.lpar = 0
        self.cpar = 0
        # the TP o_proj path
        self.g = torch.zeros(n, dtype=torch.bfloat16, device=dev)            # SeamAllL's output: the MoE input
        self.go = _SymmetricMemory.empty_strided_p2p((WORLD * TP_MAXM * OIN,), (1,), torch.bfloat16, dev, name)
        self.att = _SymmetricMemory.empty_strided_p2p((WORLD * TP_MAXM * HID,), (1,), torch.bfloat16, dev, name)
        self.gres = _SymmetricMemory.empty_strided_p2p((WORLD * TP_MAXM * HID,), (1,), torch.bfloat16, dev, name)
        self.f = _SymmetricMemory.empty_strided_p2p((NFLAGS,), (1,), torch.int32, dev, name)
        # the TP eh_proj path: every rank's combined rows (EhNormMC's multicast), the residual slices (GemmTP's
        # multicast, Lamport: every element -0.0 at rest, re-filled by SeamAllL(lam_res))
        self.gc = _SymmetricMemory.empty_strided_p2p((WORLD * TP_MAXM * 2 * HID,), (1,), torch.bfloat16, dev, name)
        self.gc.zero_()
        self.go.zero_()
        self.att.view(torch.int16).fill_(-32768)        # SeamAllL's Lamport rows: every element -0.0 at rest
        self.gres.view(torch.int16).fill_(-32768)
        self.f.zero_()
        torch.cuda.synchronize(dev)
        self.hgl = _SymmetricMemory.rendezvous(self.gl, name)
        self.hr = _SymmetricMemory.rendezvous(self.r, name)
        self.hgo = _SymmetricMemory.rendezvous(self.go, name)
        self.hatt = _SymmetricMemory.rendezvous(self.att, name)
        self.hgres = _SymmetricMemory.rendezvous(self.gres, name)
        self.hf = _SymmetricMemory.rendezvous(self.f, name)
        self.hgc = _SymmetricMemory.rendezvous(self.gc, name)
        # the own-row routing (OWNR): the records / counts exchange and this rank's normed rows for its router
        self.xr = _SymmetricMemory.empty_strided_p2p((XR_WORDS,), (1,), torch.int32, dev, name)
        self.xr.zero_()
        torch.cuda.synchronize(dev)
        self.hxr = _SymmetricMemory.rendezvous(self.xr, name)
        self.xown = torch.zeros(MAXM * HID, dtype=torch.bfloat16, device=dev)
        assert self.hgl.multicast_ptr and self.hgo.multicast_ptr and self.hf.multicast_ptr, "NVLS multicast unavailable"
        self.oin_rel_maxm = int(oin_rel_maxm)
        self.ctr = torch.zeros(NFLAGS, dtype=torch.int32, device=dev)
        self.rmid = torch.empty(MAXM * HID, dtype=torch.bfloat16, device=dev)
        from cutlass import BFloat16
        self.eps = float(eps)
        self.k_agl = _compile(SeamGatherL(eps), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16),
                              _flat(Int32), Int64(0), Int64(0), Int32(1), Int32(0))
        self.k_rsf = {rearm: _compile(RsSumF(eps, rearm), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16),
                                      _flat(BFloat16), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
                                      Int32(1), Int32(0)) for rearm in (False, True)}
        self.k_obc = _compile(OinBcast(), _flat(BFloat16), _flat(BFloat16), _flat(Int32), Int64(0), Int64(0), Int64(0),
                              Int32(1), Int32(0))
        self.k_obc_rel = _compile(OinBcast(rel=True), _flat(BFloat16), _flat(BFloat16), _flat(Int32), Int64(0),
                                  Int64(0), Int64(0), Int32(1), Int32(0))
        self.k_sall_l = {lr: _compile(SeamAllL(eps, lam_res=lr), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16),
                                      _flat(BFloat16), _flat(BFloat16), _flat(Int32), Int32(1), Int32(0))
                         for lr in (False, True)}
        self.k_obc_nr = {rel: _compile(OinBcast(rel=rel, res=False), _flat(BFloat16), _flat(BFloat16), _flat(Int32),
                                       Int64(0), Int64(0), Int64(0), Int32(1), Int32(0)) for rel in (False, True)}
        self.k_pollcp = _compile(PollCopy(), _flat(BFloat16), _flat(BFloat16), Int32(1), Int32(0))
        self.k_agl_own = _compile(SeamGatherOwn(eps), _flat(BFloat16), _flat(BFloat16), _flat(BFloat16),
                                  _flat(BFloat16), _flat(Int32), _flat(BFloat16), Int64(0), Int32(1), Int32(0))
        self.k_gpoll = _compile(GatherPoll(), _flat(Int32), Int64(0), Int32(1))
        torch.distributed.barrier(group=target.cpu_group)   # every rank's buffers are armed before anyone pushes

    def seam_gather_l(self, attn, residual, w_post, M):
        """Advances the call parity: gathered_l / rs_sum_f of this call use GL[parity]."""
        self.cpar = self.lpar
        self.lpar ^= 1
        off = 2 * self.cpar * self.gln
        self.k_agl(attn.view(-1), residual.view(-1), w_post, self.rmid, self.ctr, self.hgl.multicast_ptr + off,
                   self.gl.data_ptr() + off, M, self.rank)

    def seam_gather_own(self, attn, residual, w_post, M):
        """SeamGatherOwn (no poll; the normed own rows also into xown); advances the call parity as seam_gather_l."""
        self.cpar = self.lpar
        self.lpar ^= 1
        off = 2 * self.cpar * self.gln
        self.k_agl_own(attn.view(-1), residual.view(-1), w_post, self.rmid, self.ctr, self.xown,
                       self.hgl.multicast_ptr + off, M, self.rank)

    def gather_poll(self, M):
        self.k_gpoll(self.ctr, self.gl.data_ptr() + 2 * self.cpar * self.gln, M)

    def own_rows(self, M):
        return self.xown[: M * HID].view(M, HID)

    def xr_args(self):
        """(the exchange buffer's multicast address, this rank's copy) of the own-row routing."""
        return self.hxr.multicast_ptr, self.xr.data_ptr()

    def gathered_l(self, M):
        return self.gl[self.cpar * self.gln: self.cpar * self.gln + WORLD * M * HID].view(WORLD * M, HID)

    def rs_sum_f(self, w_head, out, acc, M, lamport_gather=True):
        """lamport_gather: this call's MoE input was the Lamport gather (re-armed here); else the TP path's g."""
        g = self.gl.data_ptr() + 2 * self.cpar * self.gln
        self.k_rsf[bool(lamport_gather)](self.rmid, w_head, out.view(-1), self.r, g, acc.data_ptr(),
                                         *self.hr.buffer_ptrs, M, self.rank)

    # ---- the tensor-parallel o_proj path (M <= TP_MAXM)
    def oin_rel(self, M):
        """Whether this call's o_in hand-off is OinBcast(rel) + GemmTP(cum) (the same on every rank: M is)."""
        return M <= self.oin_rel_maxm

    def oin_bcast(self, oin, residual, M, res=True):
        """res=False: the residual rows are already in every rank's gres (the TP eh_proj path)."""
        if res:
            k = self.k_obc_rel if self.oin_rel(M) else self.k_obc
        else:
            k = self.k_obc_nr[self.oin_rel(M)]
        k(oin.view(-1), residual.view(-1), self.ctr, self.hgo.multicast_ptr, self.hgres.multicast_ptr,
          self.hf.multicast_ptr, M, self.rank)

    # ---- the tensor-parallel eh_proj path (M <= TP_MAXM)
    def eh_mc_args(self, M):
        """EhNormMC's (this rank's block of the gathered combined rows' multicast address, this rank's arrival
        counter's multicast address, the local target's address)."""
        return (self.hgc.multicast_ptr + self.rank * M * 2 * HID * 2, self.hf.multicast_ptr + 4 * (FH + 32 * self.rank),
                self.ctr.data_ptr() + 4 * TP_TE)

    def gathered_comb(self, M):
        return self.gc[: WORLD * M * 2 * HID]

    def eh_tp_args(self, M):
        """GemmTP(cum)'s handshake / output for the eh_proj: (the target, -, this rank's copy of the counters FH,
        the gathered residual's multicast address)."""
        return (self.ctr.data_ptr() + 4 * TP_TE, 0, self.hf.buffer_ptrs[self.rank] + 4 * FH, self.hgres.multicast_ptr)

    def poll_res(self, out, M):
        self.k_pollcp(self.gres[: WORLD * M * HID], out.view(-1), M, self.rank)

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

    def seam_all(self, w_post, M, lam_res=False):
        self.k_sall_l[bool(lam_res)](self.att[: WORLD * M * HID], self.gres[: WORLD * M * HID], w_post, self.rmid,
                                     self.g, self.ctr, M, self.rank)

    def gathered(self, M):
        return self.g[: WORLD * M * HID].view(WORLD * M, HID)
