"""The TP seams in CuTe-DSL: all-reduce of the eight ranks' partials + residual add + RMSNorm, one kernel each.

    normed, residual_out = seam(partial_r for every rank r, residual, gamma, eps)
        s            = bf16(p_0 + p_1 + ... + p_7)          (f32, rank order, one rounding: the reference's FlashInfer
                                                            MNNVL two-shot reduction, bit for bit)
        residual_out = bf16(s + residual)
        normed       = bf16((gamma * residual_out) * rsqrt(sum(residual_out^2) / HID + eps))   (rmsNormLamport, M > 10;
                       M <= 10: the one-shot kernel's bf16((residual_out * rsqrt(sum(bf16(residual_out^2)) / HID + eps))
                       * gamma))
"""
from __future__ import annotations

import operator
import os

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
from cutlass import Float32, Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr

HID = 6144
VEC = 8                                   # bf16 per 16-byte chunk
THREADS = HID // VEC                      # 768: one chunk per thread
MAXR = 128                                # rows a slot buffer holds (M <= 120 in the verify batches)
SENT32 = 0x80008000                       # two BF16 -0.0: the "not written" pattern
ONESHOT_NORM_MAXM = 10                    # the reference's one-shot / two-shot boundary (see Seams.__call__)
RESID_EARLY = os.environ.get('NXL_RESID_EARLY', '1') == '1'   # SeamKernel3 resid_early for the first (attention) seam


# ----------------------------------------------------------------------------- PTX helpers
def _p(ptr, loc, ip):
    return ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr


@dsl_user_op
def nanosleep(ns: int, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [], f"nanosleep.u32 {ns};", "", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def ld_v4_u32(ptr, *, loc=None, ip=None):
    """Plain 16-byte global load."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]), [_p(ptr, loc, ip)],
                          "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_v4_u32_cg(ptr, *, loc=None, ip=None):
    """ld.global.cg.v4.u32: a 16-byte load cached in L2 only (data another grid of this rank just wrote)."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]), [_p(ptr, loc, ip)],
                          "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_v4_u32_relaxed(ptr, *, loc=None, ip=None):
    """ld.relaxed.sys.global.v4.u32: coherent 16-byte poll of words a remote rank writes."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]), [_p(ptr, loc, ip)],
                          "ld.relaxed.sys.global.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_v4_u32_relaxed_addr(addr: Int64, *, loc=None, ip=None):
    """ld.relaxed.sys.global.v4.u32 at a raw (peer) byte address."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
                          [Int64(addr).ir_value(loc=loc, ip=ip)],
                          "ld.relaxed.sys.global.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def st_v4_u32_relaxed_addr(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    """st.relaxed.sys.global.v4.u32 at a raw (peer) byte address."""
    llvm.inline_asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), Int32(a).ir_value(loc=loc, ip=ip),
                           Int32(b).ir_value(loc=loc, ip=ip), Int32(c).ir_value(loc=loc, ip=ip),
                           Int32(d).ir_value(loc=loc, ip=ip)],
                    "st.relaxed.sys.global.v4.u32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def st_v4_u32(ptr, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [_p(ptr, loc, ip), Int32(a).ir_value(loc=loc, ip=ip), Int32(b).ir_value(loc=loc, ip=ip),
                           Int32(c).ir_value(loc=loc, ip=ip), Int32(d).ir_value(loc=loc, ip=ip)],
                    "st.global.v4.u32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def st_v4_u32_relaxed(ptr, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    """st.relaxed.sys.global.v4.u32: the sentinel refill of words a remote rank overwrites later."""
    llvm.inline_asm(None, [_p(ptr, loc, ip), Int32(a).ir_value(loc=loc, ip=ip), Int32(b).ir_value(loc=loc, ip=ip),
                           Int32(c).ir_value(loc=loc, ip=ip), Int32(d).ir_value(loc=loc, ip=ip)],
                    "st.relaxed.sys.global.v4.u32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def multimem_st_v4(mc_ptr, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    """multimem.st.relaxed.sys.global.v4.f32 on a MULTICAST address: one 16-byte store landing on every rank."""
    llvm.inline_asm(None, [_p(mc_ptr, loc, ip), Int32(a).ir_value(loc=loc, ip=ip), Int32(b).ir_value(loc=loc, ip=ip),
                           Int32(c).ir_value(loc=loc, ip=ip), Int32(d).ir_value(loc=loc, ip=ip)],
                    "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def sanitize_bf16x2(w: Int32, *, loc=None, ip=None) -> Int32:
    """Both BF16 halves: -0.0 (0x8000) -> +0.0, so a stored word can never equal the sentinel."""
    return Int32(llvm.inline_asm(
        T.i32(), [Int32(w).ir_value(loc=loc, ip=ip)],
        "{\n.reg .pred p, q;\n.reg .b32 lo, hi, r;\nand.b32 lo, $1, 0xffff;\nand.b32 hi, $1, 0xffff0000;\n"
        "setp.eq.u32 p, lo, 0x8000;\nsetp.eq.u32 q, hi, 0x80000000;\nmov.b32 r, $1;\n"
        "@p and.b32 r, r, 0xffff0000;\n@q and.b32 r, r, 0x0000ffff;\nmov.b32 $0, r;\n}",
        "=r,r", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def word_has_sentinel(w: Int32, *, loc=None, ip=None) -> Int32:
    """1 if either BF16 half of the word is the sentinel 0x8000, else 0."""
    return Int32(llvm.inline_asm(
        T.i32(), [Int32(w).ir_value(loc=loc, ip=ip)],
        "{\n.reg .pred p, q;\n.reg .b32 lo, hi;\nand.b32 lo, $1, 0xffff;\nand.b32 hi, $1, 0xffff0000;\n"
        "setp.eq.u32 p, lo, 0x8000;\nsetp.eq.u32 q, hi, 0x80000000;\nor.pred p, p, q;\nselp.u32 $0, 1, 0, p;\n}",
        "=r,r", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def unpack_bf16x2(u: Int32, *, loc=None, ip=None):
    """(lo, hi) f32 of a packed bf16x2 word."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.f32(), T.f32()]), [Int32(u).ir_value(loc=loc, ip=ip)],
                          "{\n.reg .b32 t;\nshl.b32 t, $2, 16;\nmov.b32 $0, t;\nand.b32 t, $2, 0xffff0000;\nmov.b32 $1, t;\n}",
                          "=f,=f,r", has_side_effects=False, is_align_stack=False,
                          asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return (Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)))


@dsl_user_op
def pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    """word = bf16(hi) << 16 | bf16(lo)   (round to nearest even)."""
    return Int32(llvm.inline_asm(T.i32(), [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
                                 "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", has_side_effects=False,
                                 is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def multimem_ld_reduce_bf16x8(mc_ptr, *, loc=None, ip=None):
    """multimem.ld_reduce .add.acc::f32 of 8 BF16 (16 bytes) over every rank's copy (NVLS switch reduction, f32
    accumulation, one rounding to BF16)."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]), [_p(mc_ptr, loc, ip)],
                          "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0, $1, $2, $3}, [$4];",
                          "=r,=r,=r,=r,l", has_side_effects=True, is_align_stack=False,
                          asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def multimem_st_release_u32(mc_ptr, v: Int32, *, loc=None, ip=None) -> None:
    """multimem.st.release.sys.global.u32: a flag word landing on every rank, ordered after this thread's prior writes."""
    llvm.inline_asm(None, [_p(mc_ptr, loc, ip), Int32(v).ir_value(loc=loc, ip=ip)],
                    "multimem.st.release.sys.global.u32 [$0], $1;", "l,r", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def ld_acquire_sys_u32(ptr, *, loc=None, ip=None) -> Int32:
    return Int32(llvm.inline_asm(T.i32(), [_p(ptr, loc, ip)], "ld.acquire.sys.global.u32 $0, [$1];", "=r,l",
                                 has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                                 loc=loc, ip=ip))


@dsl_user_op
def fence_sys(*, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [], "fence.acq_rel.sys;", "", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def ld_u32(ptr, *, loc=None, ip=None) -> Int32:
    return Int32(llvm.inline_asm(T.i32(), [_p(ptr, loc, ip)], "ld.global.u32 $0, [$1];", "=r,l",
                                 has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                                 loc=loc, ip=ip))


@dsl_user_op
def st_u32(ptr, v: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [_p(ptr, loc, ip), Int32(v).ir_value(loc=loc, ip=ip)], "st.global.u32 [$0], $1;", "l,r",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@cute.jit
def block_sum(val: Float32, buf: cute.Tensor, warps: cutlass.Constexpr) -> Float32:
    """Sum over the CTA's threads; every thread gets the same bits. `buf`: >= warps f32 smem slots."""
    lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
    wsum = cute.arch.warp_reduction(val, operator.add)
    if lane == 0:
        buf[warp] = wsum
    cute.arch.barrier()
    part = Float32(0.0)
    if lane < warps:
        part = buf[lane]
    return cute.arch.warp_reduction(part, operator.add)


# ----------------------------------------------------------------------------- the kernel
class SeamKernel:
    """One CTA per row: push this rank's partial row to every rank's slot, poll the other W - 1 slots, reduce in rank
    order, residual add, RMSNorm, refill. `oneshot_norm`: the norm arithmetic of the reference's MNNVL one-shot kernel
    (M <= 10: BF16 squares, (x * rcp) * gamma) instead of its two-shot rmsNormLamport (f32 squares, (gamma * x) * rcp)."""

    def __init__(self, world: int, rank: int, sleep_ns: int = 32, oneshot_norm: bool = False, pushed: bool = False,
                 resid_early: bool = False):
        self.world, self.rank, self.sleep_ns = world, rank, sleep_ns
        self.oneshot_norm = bool(oneshot_norm)
        # pushed: the producer's epilogue multicast its sanitized partial into slot `rank` of every rank's buffer
        # (noidx_gemm push_mc), so there is no griddepcontrol.wait and no push here: all W slots, this rank's own
        # included, are polled and refilled. resid_early: the residual is a graph input (the first seam), loaded at
        # the start; else (the second seam) only after this rank's own slot arrived -- its producer pushed only after
        # its wait on the first seam, the residual's writer
        self.pushed = bool(pushed)
        self.resid_early = bool(resid_early) and self.pushed
        self.threads = THREADS
        self.warps = THREADS // 32

    @cute.jit
    def __call__(self, part: cute.Pointer, slots_mc: cute.Pointer, slots: cute.Pointer, resid: cute.Pointer,
                 gamma: cute.Pointer, out_res: cute.Pointer, out_norm: cute.Pointer, eps: Float32, M: Int32,
                 stream: cuda.CUstream):
        self.kernel(part, slots_mc, slots, resid, gamma, out_res, out_norm, eps).launch(
            grid=[M, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, part: cute.Pointer, slots_mc: cute.Pointer, slots: cute.Pointer, resid: cute.Pointer,
               gamma: cute.Pointer, out_res: cute.Pointer, out_norm: cute.Pointer, eps: Float32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red_buf = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), byte_alignment=16)
        W = cutlass.const_expr(self.world)
        SLOT = cutlass.const_expr(MAXR * HID)              # elements between two ranks' slots
        off = bidx * HID + tidx * VEC

        # gamma: no producer in this chain -- load it before the PDL wait
        g = ld_v4_u32(gamma + tidx * VEC)
        if cutlass.const_expr(self.pushed):
            cute.arch.griddepcontrol_launch_dependents()
            r = [Int32(0)] * 4
            if cutlass.const_expr(self.resid_early):
                r = ld_v4_u32(resid + off)
            polled = list(range(W))
        else:
            # the producer's partial (and the residual, written two kernels back) are complete after the wait
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            pw = ld_v4_u32(part + off)
            p = [sanitize_bf16x2(pw[j]) for j in range(4)]
            multimem_st_v4(slots_mc + (self.rank * SLOT + off), p[0], p[1], p[2], p[3])
            r = ld_v4_u32(resid + off)
            polled = [s for s in range(W) if s != self.rank]
        NP = cutlass.const_expr(len(polled))
        vals = cute.make_rmem_tensor((NP * 4,), Int32)
        pend = Int32(0)
        for i in cutlass.range_constexpr(NP):
            v = ld_v4_u32_relaxed(slots + (polled[i] * SLOT + off))
            cb = Int32(0)
            for j in cutlass.range_constexpr(4):
                vals[i * 4 + j] = v[j]
                cb = cb | word_has_sentinel(v[j])
            pend = pend | (cb << i)
        while pend != 0:
            nanosleep(self.sleep_ns)
            for i in cutlass.range_constexpr(NP):
                if (pend >> i) & 1:
                    v = ld_v4_u32_relaxed(slots + (polled[i] * SLOT + off))
                    cb = Int32(0)
                    for j in cutlass.range_constexpr(4):
                        vals[i * 4 + j] = v[j]
                        cb = cb | word_has_sentinel(v[j])
                    if cb == 0:
                        pend = pend & ~Int32(1 << i)

        if cutlass.const_expr(self.pushed and not self.resid_early):
            r = ld_v4_u32_cg(resid + off)
        acc = [Float32(0.0)] * VEC
        sumsq = Float32(0.0)
        words = []
        for j in cutlass.range_constexpr(4):
            # the reference's reduction: acc = p_0, acc = bf16(acc + p_r) for r = 1 .. W - 1, then bf16(acc + residual)
            # the reference's reduction (FlashInfer MNNVL two-shot): f32 sum in rank order 0..7, one BF16 rounding
            xws = [vals[polled.index(s) * 4 + j] if (self.pushed or s != self.rank) else p[j] for s in range(self.world)]
            al, ah = unpack_bf16x2(xws[0])
            for s in cutlass.range_constexpr(1, W):
                xl, xh = unpack_bf16x2(xws[s])
                al = al + xl
                ah = ah + xh
            sw = pack_bf16x2(al, ah)
            rl, rh = unpack_bf16x2(r[j])
            sl, sh = unpack_bf16x2(sw)
            words.append(pack_bf16x2(sl + rl, sh + rh))
        st_v4_u32(out_res + off, words[0], words[1], words[2], words[3])
        # the norm is over the rounded residual stream, as the reference's fused kernel normalizes residual_out
        for j in cutlass.range_constexpr(4):
            ql, qh = unpack_bf16x2(words[j])
            acc[2 * j] = ql
            acc[2 * j + 1] = qh
            if cutlass.const_expr(self.oneshot_norm):
                # the one-shot kernel squares in BF16 (bf16 x bf16 -> bf16; x^2 of a bf16 x is exact in f32)
                sumsq = sumsq + (ql * ql).to(cutlass.BFloat16).to(Float32) + (qh * qh).to(cutlass.BFloat16).to(Float32)
            else:
                sumsq = sumsq + ql * ql + qh * qh
        for i in cutlass.range_constexpr(NP):
            st_v4_u32_relaxed(slots + (polled[i] * SLOT + off), Int32(SENT32), Int32(SENT32), Int32(SENT32),
                              Int32(SENT32))
        total = block_sum(sumsq, red_buf, self.warps)
        rstd = cute.math.rsqrt(total / Float32(HID) + eps)
        nw = []
        for j in cutlass.range_constexpr(4):
            gl, gh = unpack_bf16x2(g[j])
            if cutlass.const_expr(self.oneshot_norm):
                nw.append(pack_bf16x2((acc[2 * j] * rstd) * gl, (acc[2 * j + 1] * rstd) * gh))
            else:
                nw.append(pack_bf16x2((gl * acc[2 * j]) * rstd, (gh * acc[2 * j + 1]) * rstd))
        st_v4_u32(out_norm + off, nw[0], nw[1], nw[2], nw[3])


class SeamKernel3:
    """Two-shot Lamport seam for larger M (no flags), one CTA per row m (768 threads, one 16-byte chunk each):

      1. push: thread t loads chunk t of this rank's partial row m, sanitizes it (-0.0 -> +0.0) and stores it into the
         scatter buffer of the chunk's COLUMN-SLICE OWNER j = t // 96 (HID / W columns per rank), at slot [rank][m]
         (a peer store over NVLink; j == rank: a local store)
      2. reduce: threads t < 96 own this rank's slice: they poll slots [0..W-1][m] of the local scatter buffer until no
         word holds the sentinel, sum them in f32 in rank order (one rounding: the reference's MNNVL two-shot), refill
         the slots, sanitize the sum and multicast it into every rank's sentinel-filled gather buffer row m
      3. gather: every thread polls its chunk of the local gather row m, refills it, adds the residual and normalizes.
    Two NVLink hops. Buffer reuse follows the one-shot kernel's argument: a rank writes a peer's scatter / gather words
    of seam A in call k + 1 only after its own seam B of call k, which needs every rank's seam B data, which every
    rank sends only after its seam A kernel of call k -- the one that read and refilled those words -- completed."""

    def __init__(self, world: int, rank: int, sleep_ns: int = 32, oneshot_norm: bool = False, pushed: bool = False,
                 resid_early: bool = False):
        assert HID % (world * VEC) == 0
        self.world, self.rank, self.sleep_ns = world, rank, sleep_ns
        self.oneshot_norm = bool(oneshot_norm)
        # pushed: the producer's epilogue already stored its sanitized partial into the slice owners' scatter buffers
        # (Seams.push_table), so there is no phase 1 and no griddepcontrol.wait at all: every input is a graph input, a
        # weight, or self-validating -- except the residual of the second seam (the first seam's output), read only
        # after this row's reduced sum arrived (that proves this rank's producer passed its own wait on it)
        self.pushed = bool(pushed)
        # resid_early (pushed, the first seam): the residual is the layer's input -- a graph input, valid for the
        # whole call -- so its load goes out at the start instead of after the gather poll (off the critical path)
        self.resid_early = bool(resid_early) and self.pushed
        self.threads = THREADS
        self.warps = THREADS // 32
        self.slice = HID // world                       # 768 columns per rank's slice
        self.slice_chunks = self.slice // VEC           # 96 chunks of 16 bytes

    @cute.jit
    def __call__(self, part: cute.Pointer, peers: cute.Pointer, scat: cute.Pointer, gath_mc: cute.Pointer,
                 gath: cute.Pointer, resid: cute.Pointer, gamma: cute.Pointer, out_res: cute.Pointer,
                 out_norm: cute.Pointer, eps: Float32, M: Int32, stream: cuda.CUstream):
        self.kernel(part, peers, scat, gath_mc, gath, resid, gamma, out_res, out_norm, eps).launch(
            grid=[M, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, part: cute.Pointer, peers_p: cute.Pointer, scat: cute.Pointer, gath_mc: cute.Pointer,
               gath: cute.Pointer, resid: cute.Pointer, gamma: cute.Pointer, out_res: cute.Pointer,
               out_norm: cute.Pointer, eps: Float32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red_buf = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), byte_alignment=16)
        W = cutlass.const_expr(self.world)
        SL = cutlass.const_expr(self.slice)
        SC = cutlass.const_expr(self.slice_chunks)
        ROWS = cutlass.const_expr(MAXR * self.slice)       # elements between two source ranks' scatter slots
        off = bidx * HID + tidx * VEC

        g = ld_v4_u32(gamma + tidx * VEC)
        r = [Int32(0)] * 4
        if cutlass.const_expr(not self.pushed):
            owner = tidx // SC
            peers_t = cute.make_tensor(peers_p, cute.make_layout((W,)))
            dst_base = peers_t[owner]                       # the owner's scatter buffer (byte address)
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            # ---- 1. push this rank's chunk to its slice owner
            pw = ld_v4_u32(part + off)
            p = [sanitize_bf16x2(pw[j]) for j in range(4)]
            so = (self.rank * ROWS + bidx * SL + (tidx - owner * SC) * VEC)
            st_v4_u32_relaxed_addr(dst_base + Int64(so) * Int64(2), p[0], p[1], p[2], p[3])
            r = ld_v4_u32(resid + off)
        else:
            cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(self.resid_early):
                r = ld_v4_u32(resid + off)
        # ---- 2. this rank's slice: the W slots of row m, reduced in rank order, multicast
        if tidx < SC:
            vals = cute.make_rmem_tensor((W * 4,), Int32)
            pend = Int32(0)
            for q in cutlass.range_constexpr(W):
                v = ld_v4_u32_relaxed(scat + (q * ROWS + bidx * SL + tidx * VEC))
                cb = Int32(0)
                for j in cutlass.range_constexpr(4):
                    vals[q * 4 + j] = v[j]
                    cb = cb | word_has_sentinel(v[j])
                pend = pend | (cb << q)
            while pend != 0:
                nanosleep(self.sleep_ns)
                for q in cutlass.range_constexpr(W):
                    if (pend >> q) & 1:
                        v = ld_v4_u32_relaxed(scat + (q * ROWS + bidx * SL + tidx * VEC))
                        cb = Int32(0)
                        for j in cutlass.range_constexpr(4):
                            vals[q * 4 + j] = v[j]
                            cb = cb | word_has_sentinel(v[j])
                        if cb == 0:
                            pend = pend & ~Int32(1 << q)
            for q in cutlass.range_constexpr(W):
                st_v4_u32_relaxed(scat + (q * ROWS + bidx * SL + tidx * VEC), Int32(SENT32), Int32(SENT32),
                                  Int32(SENT32), Int32(SENT32))
            w = []
            for j in cutlass.range_constexpr(4):
                al, ah = unpack_bf16x2(vals[j])
                for q in cutlass.range_constexpr(1, W):
                    xl, xh = unpack_bf16x2(vals[q * 4 + j])
                    al = al + xl
                    ah = ah + xh
                w.append(sanitize_bf16x2(pack_bf16x2(al, ah)))
            multimem_st_v4(gath_mc + (bidx * HID + (self.rank * SC + tidx) * VEC), w[0], w[1], w[2], w[3])
        # ---- 3. the reduced row (every slice owner's multicast), refill, residual add, RMSNorm
        sv = ld_v4_u32_relaxed(gath + off)
        bad = word_has_sentinel(sv[0]) | word_has_sentinel(sv[1]) | word_has_sentinel(sv[2]) | word_has_sentinel(sv[3])
        while bad != 0:
            nanosleep(self.sleep_ns)
            sv = ld_v4_u32_relaxed(gath + off)
            bad = (word_has_sentinel(sv[0]) | word_has_sentinel(sv[1]) | word_has_sentinel(sv[2])
                   | word_has_sentinel(sv[3]))
        st_v4_u32_relaxed(gath + off, Int32(SENT32), Int32(SENT32), Int32(SENT32), Int32(SENT32))
        if cutlass.const_expr(self.pushed and not self.resid_early):
            r = ld_v4_u32_cg(resid + off)
        acc = [Float32(0.0)] * VEC
        sumsq = Float32(0.0)
        words = []
        for j in cutlass.range_constexpr(4):
            rl, rh = unpack_bf16x2(r[j])
            xl, xh = unpack_bf16x2(sv[j])
            words.append(pack_bf16x2(xl + rl, xh + rh))
        st_v4_u32(out_res + off, words[0], words[1], words[2], words[3])
        for j in cutlass.range_constexpr(4):
            ql, qh = unpack_bf16x2(words[j])
            acc[2 * j] = ql
            acc[2 * j + 1] = qh
            if cutlass.const_expr(self.oneshot_norm):
                # the one-shot kernel squares in BF16 (bf16 x bf16 -> bf16; x^2 of a bf16 x is exact in f32)
                sumsq = sumsq + (ql * ql).to(cutlass.BFloat16).to(Float32) + (qh * qh).to(cutlass.BFloat16).to(Float32)
            else:
                sumsq = sumsq + ql * ql + qh * qh
        total = block_sum(sumsq, red_buf, self.warps)
        rstd = cute.math.rsqrt(total / Float32(HID) + eps)
        nw = []
        for j in cutlass.range_constexpr(4):
            gl, gh = unpack_bf16x2(g[j])
            if cutlass.const_expr(self.oneshot_norm):
                nw.append(pack_bf16x2((acc[2 * j] * rstd) * gl, (acc[2 * j + 1] * rstd) * gh))
            else:
                nw.append(pack_bf16x2((gl * acc[2 * j]) * rstd, (gh * acc[2 * j + 1]) * rstd))
        st_v4_u32(out_norm + off, nw[0], nw[1], nw[2], nw[3])


# ----------------------------------------------------------------------------- host side
def _ptr(dtype, t_or_int, align=16):
    addr = t_or_int if isinstance(t_or_int, int) else t_or_int.data_ptr()
    return make_ptr(dtype, addr, cute.AddressSpace.gmem, assumed_align=align)


class Seams:
    """The symmetric buffers of one rank, per seam name (multicast-mapped where a kernel multicasts into them):
         slots  [W, MAXR, HID] BF16, sentinel-filled     one-shot: slot r written by rank r (multicast)
         scat   [W, MAXR, HID / W] BF16, sentinel-filled two-shot: rank r's row-m chunk of this rank's column slice
         gath   [MAXR, HID] BF16, sentinel-filled        two-shot: the reduced rows, multicast by the slice owners
    One-shot transport below `two_shot_min` rows, two-shot from there; the norm arithmetic follows the reference's
    one-shot (M <= 10) / two-shot kernels. Each kernel variant is compiled once per rank (the rank is a compile-time
    constant, M a runtime argument)."""

    def __init__(self, group, device, names=("attn", "moe"), two_shot_min: int = 16):
        self.group, self.device, self.names = group, device, names
        self.rank, self.world = dist.get_rank(group), dist.get_world_size(group)
        self.two_shot_min = int(two_shot_min)
        self.bufs, self.handles = {}, {}
        for name in names:
            for kind, n in (("slots", self.world * MAXR * HID), ("scat", MAXR * HID), ("gath", MAXR * HID)):
                t = symm_mem.empty(n, dtype=torch.bfloat16, device=device)
                t.view(torch.int32).fill_(SENT32 - (1 << 32))      # 0x80008000 as a signed int32
                h = symm_mem.rendezvous(t, group)
                if h.multicast_ptr == 0:
                    raise RuntimeError("symmetric memory without NVLS multicast support")
                self.bufs[name, kind], self.handles[name, kind] = t, h
        # every rank's scatter buffer (byte addresses): the two-shot push targets
        self.peers = {name: torch.tensor([int(p) for p in self.handles[name, "scat"].buffer_ptrs], dtype=torch.int64,
                                         device=device) for name in names}
        self.mc = {name: torch.tensor([int(self.handles[name, "slots"].multicast_ptr)], dtype=torch.int64,
                                      device=device) for name in names}
        torch.cuda.synchronize(device)
        dist.barrier(group=group)           # every rank's buffers exist and hold the sentinel before any push
        self.fn = {}

    def _args1(self, name, M, partial, residual, gamma, eps, out_res, out_norm, stream):
        return (_ptr(cutlass.BFloat16, partial), _ptr(cutlass.BFloat16, self.handles[name, "slots"].multicast_ptr),
                _ptr(cutlass.BFloat16, self.bufs[name, "slots"]), _ptr(cutlass.BFloat16, residual),
                _ptr(cutlass.BFloat16, gamma), _ptr(cutlass.BFloat16, out_res), _ptr(cutlass.BFloat16, out_norm),
                Float32(eps), Int32(M), stream)

    def _args3(self, name, M, partial, residual, gamma, eps, out_res, out_norm, stream):
        return (_ptr(cutlass.BFloat16, partial), _ptr(Int64, self.peers[name], 8),
                _ptr(cutlass.BFloat16, self.bufs[name, "scat"]),
                _ptr(cutlass.BFloat16, self.handles[name, "gath"].multicast_ptr),
                _ptr(cutlass.BFloat16, self.bufs[name, "gath"]), _ptr(cutlass.BFloat16, residual),
                _ptr(cutlass.BFloat16, gamma), _ptr(cutlass.BFloat16, out_res), _ptr(cutlass.BFloat16, out_norm),
                Float32(eps), Int32(M), stream)

    def compile(self, gamma, eps):
        """The one-shot and two-shot transports, each with either norm arithmetic."""
        if self.fn:
            return
        dummy = torch.zeros(HID, dtype=torch.bfloat16, device=self.device)
        stream = cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        for osn in (True, False):
            for pushed, early in ((False, False), (True, False), (True, True)):
                self.fn[1, osn, pushed, early] = cute.compile(
                    SeamKernel(self.world, self.rank, oneshot_norm=osn, pushed=pushed, resid_early=early),
                    *self._args1(self.names[0], 1, dummy, dummy, gamma, eps, dummy, dummy, stream))
            for pushed, early in ((False, False), (True, False), (True, True)):
                self.fn[3, osn, pushed, early] = cute.compile(
                    SeamKernel3(self.world, self.rank, oneshot_norm=osn, pushed=pushed, resid_early=early),
                    *self._args3(self.names[0], 1, dummy, dummy, gamma, eps, dummy, dummy, stream))

    def push_table(self, name):
        """Int64 [W] -- every rank's scatter buffer of seam `name` (byte addresses): a producer pushing its partial
        stores row m, column n at table[n // (HID / W)] + 2 * ((rank * MAXR + m) * (HID / W) + n % (HID / W))."""
        return self.peers[name]

    def slot_mc_addr(self, name):
        """The multicast byte address of this rank's one-shot slot of seam `name` (row m at + 2 * m * HID)."""
        return int(self.handles[name, "slots"].multicast_ptr) + 2 * self.rank * MAXR * HID

    def push_table_mc(self, name):
        """Int64 [1] -- the multicast base of seam `name`'s one-shot slots [W, MAXR, HID]: a producer pushing its
        partial multicasts row m, column n to table[0] + 2 * ((rank * MAXR + m) * HID + n)."""
        return self.mc[name]

    def __call__(self, name, partial, residual, gamma, eps, out_res=None, out_norm=None, pushed=False):
        M = partial.shape[0]
        assert 1 <= M <= MAXR and partial.is_contiguous() and residual.is_contiguous()
        dev = residual.device
        if out_res is None:
            out_res = torch.empty(M, HID, dtype=torch.bfloat16, device=dev)
        if out_norm is None:
            out_norm = torch.empty(M, HID, dtype=torch.bfloat16, device=dev)
        stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        self.compile(gamma, eps)
        # the reference (FlashInfer MNNVL fused allreduce, auto strategy) runs its one-shot kernel up to
        # MNNVL_ONE_SHOT_THRESHOLD = M * 6144 * 8 * 2 <= 1 MiB, i.e. M <= 10, and its two-shot kernel beyond
        osn = M <= ONESHOT_NORM_MAXM
        if M >= self.two_shot_min:
            # the first seam's residual is the layer input (a graph input): its pushed kernel loads it up front
            early = bool(pushed) and RESID_EARLY and name == self.names[0]
            self.fn[3, osn, bool(pushed), early](*self._args3(name, M, partial, residual, gamma, eps, out_res, out_norm,
                                                              stream))
        else:
            early = bool(pushed) and name == self.names[0]
            self.fn[1, osn, bool(pushed), early](*self._args1(name, M, partial, residual, gamma, eps, out_res, out_norm,
                                                              stream))
        return out_norm, out_res
