"""The TP8 seam as one CuTe-DSL kernel: all-reduce (NVLS multimem push, Lamport slots) + residual add + RMSNorm.

    normed, residual_out = seam(partial_r for every rank r, residual, gamma, eps)
        s            = sum_r partial_r                     (f32, fixed rank order: bitwise identical on every rank)
        residual_out = bf16(s + residual)
        normed       = bf16((s + residual) * rsqrt(mean((s + residual)^2) + eps) * gamma)

Protocol (one-shot, the Lamport scheme of FlashInfer's one-shot all-reduce with the fan-out done by NVLS multicast):
  * every rank owns a symmetric buffer of W slots [W, MAXR, HID] per seam; slot r on every rank is written only by
    rank r. A word holding the BF16 pattern 0x8000 (-0.0) means "not written yet": the buffer is filled with it once
    at setup and every consumed row is refilled right after it is read;
  * one CTA per row m. Phase 1: the CTA reads row m of this rank's partial, replaces any -0.0 by +0.0 (so real data
    can never look like the sentinel) and pushes its 16-byte chunks with ONE multimem.st each into slot `rank` of
    every rank's buffer;
  * phase 2: the CTA polls the other ranks' slots of row m in its own buffer (relaxed loads) until no element is the
    sentinel, sums the W partials in f32 in rank order (its own from registers), adds the residual in f32, writes
    residual_out, block-reduces the sum of squares and writes the normed row; phase 3 refills the consumed words.

One buffer per seam is enough: rank j writes my slot j of seam A at call k+1 only after it passed seam B of call k,
which needs MY seam-B push of call k, which this rank issues (stream order) only after its seam-A kernel of call k
-- the kernel that read AND refilled the row -- has completed. Seams A and B alternate in every layer call.
"""
from __future__ import annotations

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

from ..gip_attn.common import req_owner_mask, req_split_mask

HID = 6144
VEC = 8                                   # bf16 per 16-byte chunk
MAXR = 128                                # rows a slot buffer holds (M <= 120 in the paged batches)
# the two-shot seam multicasts the row sums + rstd instead of both result planes (SeamTwoShotKernel splane)
# (bitwise the two-plane results; seam_ab: M=48 / 64 / 100 / 120: 10.13 / 10.75 / 12.35 / 13.34 -> 9.36 / 9.73 / 10.70 /
# 11.29 us per seam)
SPLANE = int(os.environ.get("GIP_SEAM_SPLANE", "1"))
SENT32 = 0x80008000                       # two BF16 -0.0: the "not written" pattern
ONESHOT_MAX_ROWS = (64 * 1024 * 8 * 2) // (HID * 8 * 2)   # 85: the MNNVL one-shot threshold (bf16 squares up to it)


def _p(ptr, loc, ip):
    return ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr


@dsl_user_op
def nanosleep(ns: int, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [], f"nanosleep.u32 {ns};", "", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def ld_v4_u32(ptr, *, loc=None, ip=None):
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]), [_p(ptr, loc, ip)],
                          "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_v4_u32_relaxed(ptr, *, loc=None, ip=None):
    """ld.relaxed.gpu.global.v4.u32: L2-coherent 16-byte poll of a word a remote rank writes."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]), [_p(ptr, loc, ip)],
                          "ld.relaxed.gpu.global.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_v4_u32_relaxed_pred(ptr, pred: Int32, *, loc=None, ip=None):
    """Predicated relaxed 16-byte load (zeros when pred == 0): a re-poll issues every pending chunk back to back."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
                          [_p(ptr, loc, ip), Int32(pred).ir_value(loc=loc, ip=ip)],
                          "{\n.reg .pred p;\nsetp.ne.s32 p, $5, 0;\nmov.u32 $0, 0; mov.u32 $1, 0; mov.u32 $2, 0; mov.u32 $3, 0;\n"
                          "@p ld.relaxed.gpu.global.v4.u32 {$0, $1, $2, $3}, [$4];\n}",
                          "=r,=r,=r,=r,l,r", has_side_effects=True, is_align_stack=False,
                          asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def st_v4_u32(ptr, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [_p(ptr, loc, ip), Int32(a).ir_value(loc=loc, ip=ip), Int32(b).ir_value(loc=loc, ip=ip),
                           Int32(c).ir_value(loc=loc, ip=ip), Int32(d).ir_value(loc=loc, ip=ip)],
                    "st.global.v4.u32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def st_v4_u32_relaxed(ptr, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    """st.relaxed.gpu.global.v4.u32: the sentinel refill of a word a remote rank will overwrite later."""
    llvm.inline_asm(None, [_p(ptr, loc, ip), Int32(a).ir_value(loc=loc, ip=ip), Int32(b).ir_value(loc=loc, ip=ip),
                           Int32(c).ir_value(loc=loc, ip=ip), Int32(d).ir_value(loc=loc, ip=ip)],
                    "st.relaxed.gpu.global.v4.u32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", has_side_effects=True,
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
def add_bf16x2(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    """Packed bf16x2 add, rounded to bf16 (the reference's PackedVec += on __nv_bfloat16)."""
    return Int32(llvm.inline_asm(T.i32(), [Int32(a).ir_value(loc=loc, ip=ip), Int32(b).ir_value(loc=loc, ip=ip)],
                                 "add.rn.bf16x2 $0, $1, $2;", "=r,r,r", has_side_effects=False,
                                 is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def mul_bf16x2(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    """Packed bf16x2 multiply, rounded to bf16 (the one-shot kernel's squares)."""
    return Int32(llvm.inline_asm(T.i32(), [Int32(a).ir_value(loc=loc, ip=ip), Int32(b).ir_value(loc=loc, ip=ip)],
                                 "mul.rn.bf16x2 $0, $1, $2;", "=r,r,r", has_side_effects=False,
                                 is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def div_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
                                   "div.rn.f32 $0, $1, $2;", "=f,f,f", has_side_effects=False,
                                   is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def rsqrt_f32(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip)], "rsqrt.approx.f32 $0, $1;", "=f,f",
                                   has_side_effects=False, is_align_stack=False,
                                   asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def f32_bits(a: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(llvm.inline_asm(T.i32(), [Float32(a).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=r,f",
                                 has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                                 loc=loc, ip=ip))


@dsl_user_op
def bits_f32(a: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(T.f32(), [Int32(a).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=f,r",
                                   has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                                   loc=loc, ip=ip))


@cute.jit
def block_sum(val: Float32, buf: cute.Tensor, warps: cutlass.Constexpr) -> Float32:
    """Sum over the CTA's threads; every thread gets the same bits. `buf`: >= warps f32 smem slots."""
    import operator
    lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
    wsum = cute.arch.warp_reduction(val, operator.add)
    if lane == 0:
        buf[warp] = wsum
    cute.arch.barrier()
    part = Float32(0.0)
    if lane < warps:
        part = buf[lane]
    return cute.arch.warp_reduction(part, operator.add)


class SeamKernel:
    """One CTA per row: push this rank's partial row into every rank's slot, poll the W slots, reduce, norm, refill."""

    def __init__(self, world: int, rank: int, threads: int = 768, sleep_ns: int = 32, bf16_sq: bool = True,
                 pushed: bool = False):
        self.world, self.rank = world, rank
        # pushed: the producer multicast its partial into slot `rank` of every rank (gemm.GemmSwapAB mc_push): no phase
        # 1, all W slots polled with no PDL wait in front (the own data proves the producer passed its own wait, so
        # the residual -- the previous seam's output -- is loaded after the polls); a griddepcontrol.wait at the END
        # keeps this grid's completion behind the producer's (the PDL chain stays transitive)
        self.pushed = bool(pushed)
        self.bf16_sq = bool(bf16_sq)              # the one-shot reference's bf16 squares (else fp32: two-shot)
        self.threads = int(threads)
        self.chunks = HID // VEC // self.threads
        assert self.chunks * VEC * self.threads == HID, threads
        self.warps = self.threads // 32
        self.sleep_ns = int(sleep_ns)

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
        TH = cutlass.const_expr(self.threads)
        CH = cutlass.const_expr(self.chunks)
        row = bidx * HID
        # gamma: an input -- its latency hides under the wait
        g_regs = [ld_v4_u32(gamma + (c * TH + tidx) * VEC) for c in range(CH)]
        if cutlass.const_expr(self.pushed):
            cute.arch.griddepcontrol_launch_dependents()
            polled = list(range(self.world))
        else:
            # the producer's partial (and the residual, written by the previous seam) must be complete
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            polled = [s for s in range(self.world) if s != self.rank]
        NP = cutlass.const_expr(len(polled))
        r_regs = []
        p_regs = []
        if cutlass.const_expr(not self.pushed):
            r_regs = [ld_v4_u32(resid + row + (c * TH + tidx) * VEC) for c in range(CH)]
            # ---- phase 1: push this rank's row into slot `rank` of every rank (one multicast store per 16 bytes)
            p_regs = [ld_v4_u32(part + row + (c * TH + tidx) * VEC) for c in range(CH)]
            my_slot = cutlass.const_expr(self.rank * MAXR * HID)
            for c in cutlass.range_constexpr(CH):
                off = row + (c * TH + tidx) * VEC
                w = [sanitize_bf16x2(p_regs[c][j]) for j in range(4)]
                multimem_st_v4(slots_mc + my_slot + off, w[0], w[1], w[2], w[3])
        # ---- phase 2: poll the other slots (re-poll only the pending (slot, chunk) pairs), sum in rank order
        vals = cute.make_rmem_tensor((NP * CH * 4,), Int32)
        for i in cutlass.range_constexpr(NP):
            for q in cutlass.range_constexpr(CH):
                v = ld_v4_u32_relaxed(slots + polled[i] * SLOT + row + (q * TH + tidx) * VEC)
                for j in cutlass.range_constexpr(4):
                    vals[(i * CH + q) * 4 + j] = v[j]
        pend = Int32(0)
        for i in cutlass.range_constexpr(NP):
            for q in cutlass.range_constexpr(CH):
                cb = Int32(0)
                for j in cutlass.range_constexpr(4):
                    cb = cb | word_has_sentinel(vals[(i * CH + q) * 4 + j])
                pend = pend | (cb << (i * CH + q))
        while pend != 0:
            nanosleep(self.sleep_ns)
            nv = []
            for i in cutlass.range_constexpr(NP):
                for q in cutlass.range_constexpr(CH):
                    nv.append(ld_v4_u32_relaxed_pred(slots + polled[i] * SLOT + row + (q * TH + tidx) * VEC,
                                                     (pend >> (i * CH + q)) & 1))
            for i in cutlass.range_constexpr(NP):
                for q in cutlass.range_constexpr(CH):
                    k = i * CH + q
                    if (pend >> k) & 1:
                        cb = Int32(0)
                        for j in cutlass.range_constexpr(4):
                            vals[k * 4 + j] = nv[k][j]
                            cb = cb | word_has_sentinel(nv[k][j])
                        if cb == 0:
                            pend = pend & ~Int32(1 << k)
        if cutlass.const_expr(self.pushed):
            r_regs = [ld_v4_u32(resid + row + (c * TH + tidx) * VEC) for c in range(CH)]
        resw = []                                          # residual_out words (bf16x2), per chunk
        sumsq = Float32(0.0)
        for q in cutlass.range_constexpr(CH):
            off = row + (q * TH + tidx) * VEC
            words = []
            for j in cutlass.range_constexpr(4):
                al = Float32(0.0)
                ah = Float32(0.0)
                for sl in cutlass.range_constexpr(W):
                    if cutlass.const_expr(sl == self.rank and not self.pushed):
                        xl, xh = unpack_bf16x2(sanitize_bf16x2(p_regs[q][j]))
                    else:
                        xl, xh = unpack_bf16x2(vals[(polled.index(sl) * CH + q) * 4 + j])
                    al = al + xl
                    ah = ah + xh
                w = add_bf16x2(pack_bf16x2(al, ah), r_regs[q][j])
                words.append(w)
                if cutlass.const_expr(self.bf16_sq):
                    sl_, sh_ = unpack_bf16x2(mul_bf16x2(w, w))
                    sumsq = sumsq + sl_
                    sumsq = sumsq + sh_
                else:
                    vl, vh = unpack_bf16x2(w)
                    sumsq = sumsq + vl * vl
                    sumsq = sumsq + vh * vh
            resw.append(words)
            st_v4_u32(out_res + off, words[0], words[1], words[2], words[3])
            # ---- phase 3: refill the consumed words with the sentinel (this thread read them)
            for i in cutlass.range_constexpr(NP):
                st_v4_u32_relaxed(slots + polled[i] * SLOT + off,
                                  Int32(SENT32), Int32(SENT32), Int32(SENT32), Int32(SENT32))
        total = block_sum(sumsq, red_buf, self.warps)
        rstd = rsqrt_f32(div_rn_f32(total, Float32(float(HID))) + eps)
        for c in cutlass.range_constexpr(CH):
            off = row + (c * TH + tidx) * VEC
            words = []
            for j in cutlass.range_constexpr(4):
                gl, gh = unpack_bf16x2(g_regs[c][j])
                xl, xh = unpack_bf16x2(resw[c][j])
                words.append(pack_bf16x2((xl * rstd) * gl, (xh * rstd) * gh))
            st_v4_u32(out_norm + off, words[0], words[1], words[2], words[3])
        if cutlass.const_expr(self.pushed):
            cute.arch.griddepcontrol_wait()


@dsl_user_op
def st_v4_u32_addr(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    """st.global.v4.u32 at a raw (peer) byte address."""
    llvm.inline_asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), Int32(a).ir_value(loc=loc, ip=ip),
                           Int32(b).ir_value(loc=loc, ip=ip), Int32(c).ir_value(loc=loc, ip=ip),
                           Int32(d).ir_value(loc=loc, ip=ip)],
                    "st.global.v4.u32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def multimem_st_v4_addr(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), Int32(a).ir_value(loc=loc, ip=ip),
                           Int32(b).ir_value(loc=loc, ip=ip), Int32(c).ir_value(loc=loc, ip=ip),
                           Int32(d).ir_value(loc=loc, ip=ip)],
                    "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


OWN_ROWS = MAXR // 8                      # rows a rank owns in the two-shot seam (row r -> owner r % 8)


class SeamTwoShotKernel:
    """The seam as a two-shot all-reduce with the one-shot form's exact arithmetic (rank-order fp32 sum, bf16 residual
    add, the norm): row r is OWNED by rank r % W.
      phase A  every CTA r stores its partial row r (sanitized) into slot `rank` of the owner's A buffer [W, OWN_ROWS,
               HID] with plain peer stores (NVLink unicast; the owner's own partial stays in registers);
      phase B  the owner CTA polls the other W - 1 slots of its row, sums the W partials in rank order + the residual,
               block-reduces the squares, and multicasts residual_out and the normed row into every rank's B buffer
               [2, MAXR, HID]; then refills its A slots;
      phase C  every CTA r polls row r of both B planes in its own buffer, copies them out, refills.
    Per rank NVLink ingress ~ (1 + 2) (W - 1) M / W rows instead of the one-shot's (W - 1) M rows. Buffer reuse is
    safe for the one-shot form's reason (the attn / moe seams alternate, each with its own A / B buffers).
    """

    def __init__(self, world: int, rank: int, threads: int = 768, sleep_ns: int = 32, bf16_sq: bool = True,
                 splane: bool = False):
        self.world, self.rank = world, rank
        self.splane = bool(splane)
        self.bf16_sq = bool(bf16_sq)
        self.threads = int(threads)
        self.chunks = HID // VEC // self.threads
        assert self.chunks * VEC * self.threads == HID and world == 8
        self.warps = self.threads // 32
        self.sleep_ns = int(sleep_ns)

    @cute.jit
    def __call__(self, part: cute.Pointer, abuf: cute.Pointer, peers: cute.Pointer, bbuf: cute.Pointer,
                 bmc: cute.Pointer, resid: cute.Pointer, gamma: cute.Pointer, out_res: cute.Pointer,
                 out_norm: cute.Pointer, eps: Float32, M: Int32, stream: cuda.CUstream):
        self.kernel(part, abuf, peers, bbuf, bmc, resid, gamma, out_res, out_norm, eps).launch(
            grid=[M, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, part: cute.Pointer, abuf: cute.Pointer, peers: cute.Pointer, bbuf: cute.Pointer,
               bmc: cute.Pointer, resid: cute.Pointer, gamma: cute.Pointer, out_res: cute.Pointer,
               out_norm: cute.Pointer, eps: Float32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red_buf = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), byte_alignment=16)
        rstd_buf = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
        W = cutlass.const_expr(self.world)
        TH = cutlass.const_expr(self.threads)
        CH = cutlass.const_expr(self.chunks)
        ASLOT = cutlass.const_expr(OWN_ROWS * HID)          # elements between two senders' slots of an A buffer
        row = bidx * HID
        owner = bidx % W
        lrow = bidx // W                                     # the row's index among its owner's rows
        g_regs = [ld_v4_u32(gamma + (c * TH + tidx) * VEC) for c in range(CH)]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        # ---- phase A: this rank's partial row into its slot of the owner's A buffer (peer stores)
        p_regs = [ld_v4_u32(part + row + (c * TH + tidx) * VEC) for c in range(CH)]
        pw = []
        for c in cutlass.range_constexpr(CH):
            pw.append([sanitize_bf16x2(p_regs[c][j]) for j in range(4)])
        is_owner = owner == Int32(self.rank)
        if not is_owner:
            pbase = cute.make_tensor(peers, cute.make_layout((W,)))[owner]
            for c in cutlass.range_constexpr(CH):
                off = (Int32(self.rank) * ASLOT + lrow * HID + (c * TH + tidx) * VEC).to(Int64)
                st_v4_u32_addr(pbase + Int64(2) * off, pw[c][0], pw[c][1], pw[c][2], pw[c][3])
        # ---- phase B: the owner reduces its row and multicasts residual_out | normed
        if is_owner:
            polled = [sl for sl in range(W) if sl != self.rank]
            NP = len(polled)
            vals = cute.make_rmem_tensor((NP * CH * 4,), Int32)
            for i in cutlass.range_constexpr(NP):
                for q in cutlass.range_constexpr(CH):
                    v = ld_v4_u32_relaxed(abuf + (polled[i] * ASLOT + lrow * HID + (q * TH + tidx) * VEC))
                    for j in cutlass.range_constexpr(4):
                        vals[(i * CH + q) * 4 + j] = v[j]
            pend = Int32(0)
            for i in cutlass.range_constexpr(NP):
                for q in cutlass.range_constexpr(CH):
                    cb = Int32(0)
                    for j in cutlass.range_constexpr(4):
                        cb = cb | word_has_sentinel(vals[(i * CH + q) * 4 + j])
                    pend = pend | (cb << (i * CH + q))
            while pend != 0:
                nanosleep(self.sleep_ns)
                nv = []
                for i in cutlass.range_constexpr(NP):
                    for q in cutlass.range_constexpr(CH):
                        nv.append(ld_v4_u32_relaxed_pred(abuf + (polled[i] * ASLOT + lrow * HID + (q * TH + tidx) * VEC),
                                                         (pend >> (i * CH + q)) & 1))
                for i in cutlass.range_constexpr(NP):
                    for q in cutlass.range_constexpr(CH):
                        k = i * CH + q
                        if (pend >> k) & 1:
                            cb = Int32(0)
                            for j in cutlass.range_constexpr(4):
                                vals[k * 4 + j] = nv[k][j]
                                cb = cb | word_has_sentinel(nv[k][j])
                            if cb == 0:
                                pend = pend & ~Int32(1 << k)
            r_regs = [ld_v4_u32(resid + row + (c * TH + tidx) * VEC) for c in range(CH)]
            resw = []
            sumw = []
            sumsq = Float32(0.0)
            for q in cutlass.range_constexpr(CH):
                words = []
                swords = []
                for j in cutlass.range_constexpr(4):
                    al = Float32(0.0)
                    ah = Float32(0.0)
                    for sl in cutlass.range_constexpr(W):
                        if cutlass.const_expr(sl == self.rank):
                            xl, xh = unpack_bf16x2(pw[q][j])
                        else:
                            xl, xh = unpack_bf16x2(vals[(polled.index(sl) * CH + q) * 4 + j])
                        al = al + xl
                        ah = ah + xh
                    if cutlass.const_expr(self.splane):
                        # the sum as the receivers see it (sanitized): every rank adds the same residual to it
                        sv = sanitize_bf16x2(pack_bf16x2(al, ah))
                        swords.append(sv)
                        w = add_bf16x2(sv, r_regs[q][j])
                    else:
                        w = add_bf16x2(pack_bf16x2(al, ah), r_regs[q][j])
                    words.append(w)
                    if cutlass.const_expr(self.bf16_sq):
                        sl_, sh_ = unpack_bf16x2(mul_bf16x2(w, w))
                        sumsq = sumsq + sl_
                        sumsq = sumsq + sh_
                    else:
                        vl, vh = unpack_bf16x2(w)
                        sumsq = sumsq + vl * vl
                        sumsq = sumsq + vh * vh
                resw.append(words)
                sumw.append(swords)
                # refill the consumed A words
                for i in cutlass.range_constexpr(NP):
                    st_v4_u32_relaxed(abuf + (polled[i] * ASLOT + lrow * HID + (q * TH + tidx) * VEC),
                                      Int32(SENT32), Int32(SENT32), Int32(SENT32), Int32(SENT32))
            total = block_sum(sumsq, red_buf, self.warps)
            rstd = rsqrt_f32(div_rn_f32(total, Float32(float(HID))) + eps)
            if cutlass.const_expr(self.splane):
                for c in cutlass.range_constexpr(CH):
                    off = (row + (c * TH + tidx) * VEC).to(Int64)
                    sw = sumw[c]
                    multimem_st_v4_addr(bmc.toint() + Int64(2) * off, sw[0], sw[1], sw[2], sw[3])
                if tidx == 0:
                    rb = f32_bits(rstd)                         # > 0: never the 0x80008000 sentinel word
                    multimem_st_v4_addr(bmc.toint() + Int64(2) * (Int64(MAXR * HID) + row.to(Int64)), rb, rb, rb, rb)
            else:
                for c in cutlass.range_constexpr(CH):
                    off = (row + (c * TH + tidx) * VEC).to(Int64)
                    rw = [sanitize_bf16x2(resw[c][j]) for j in range(4)]
                    multimem_st_v4_addr(bmc.toint() + Int64(2) * off, rw[0], rw[1], rw[2], rw[3])
                    nw = []
                    for j in cutlass.range_constexpr(4):
                        gl, gh = unpack_bf16x2(g_regs[c][j])
                        xl, xh = unpack_bf16x2(resw[c][j])
                        nw.append(sanitize_bf16x2(pack_bf16x2((xl * rstd) * gl, (xh * rstd) * gh)))
                    multimem_st_v4_addr(bmc.toint() + Int64(2) * (off + Int64(MAXR * HID)), nw[0], nw[1], nw[2],
                                        nw[3])
        if cutlass.const_expr(self.splane):
            # ---- phase C: row r's sum s and rstd from this rank's B buffer; residual_out and normed recomputed with
            # the owner's operations (bitwise its results: same s, same replicated residual, same rstd)
            if tidx == 0:
                ra = bbuf + (MAXR * HID + row)
                rv = ld_v4_u32_relaxed(ra)
                while rv[0] == Int32(SENT32 - (1 << 32)):
                    nanosleep(self.sleep_ns)
                    rv = ld_v4_u32_relaxed(ra)
                rstd_buf[0] = bits_f32(rv[0])
            c_regs = [ld_v4_u32(resid + row + (c * TH + tidx) * VEC) for c in range(CH)]
            svals = []
            for c in cutlass.range_constexpr(CH):
                off = row + (c * TH + tidx) * VEC
                a = bbuf + off
                v = ld_v4_u32_relaxed(a)
                bad = word_has_sentinel(v[0]) | word_has_sentinel(v[1]) | word_has_sentinel(v[2]) | word_has_sentinel(v[3])
                while bad != 0:
                    nanosleep(self.sleep_ns)
                    v = ld_v4_u32_relaxed(a)
                    bad = word_has_sentinel(v[0]) | word_has_sentinel(v[1]) | word_has_sentinel(v[2]) | word_has_sentinel(v[3])
                svals.append(v)
                st_v4_u32_relaxed(a, Int32(SENT32), Int32(SENT32), Int32(SENT32), Int32(SENT32))
            cute.arch.barrier()
            rs = rstd_buf[0]
            if tidx == 0:
                st_v4_u32_relaxed(bbuf + (MAXR * HID + row), Int32(SENT32), Int32(SENT32), Int32(SENT32), Int32(SENT32))
            for c in cutlass.range_constexpr(CH):
                off = row + (c * TH + tidx) * VEC
                ws = [add_bf16x2(svals[c][j], c_regs[c][j]) for j in range(4)]
                rw = [sanitize_bf16x2(ws[j]) for j in range(4)]
                st_v4_u32(out_res + off, rw[0], rw[1], rw[2], rw[3])
                nw = []
                for j in cutlass.range_constexpr(4):
                    gl, gh = unpack_bf16x2(g_regs[c][j])
                    xl, xh = unpack_bf16x2(ws[j])
                    nw.append(sanitize_bf16x2(pack_bf16x2((xl * rs) * gl, (xh * rs) * gh)))
                st_v4_u32(out_norm + off, nw[0], nw[1], nw[2], nw[3])
        else:
            # ---- phase C: both result planes of row r from this rank's B buffer
            for c in cutlass.range_constexpr(CH):
                off = row + (c * TH + tidx) * VEC
                for plane in cutlass.range_constexpr(2):
                    a = bbuf + (plane * MAXR * HID + off)
                    v = ld_v4_u32_relaxed(a)
                    bad = (word_has_sentinel(v[0]) | word_has_sentinel(v[1]) | word_has_sentinel(v[2]) |
                           word_has_sentinel(v[3]))
                    while bad != 0:
                        nanosleep(self.sleep_ns)
                        v = ld_v4_u32_relaxed(a)
                        bad = (word_has_sentinel(v[0]) | word_has_sentinel(v[1]) | word_has_sentinel(v[2]) |
                               word_has_sentinel(v[3]))
                    dst = out_res if cutlass.const_expr(plane == 0) else out_norm
                    st_v4_u32(dst + off, v[0], v[1], v[2], v[3])
                    st_v4_u32_relaxed(a, Int32(SENT32), Int32(SENT32), Int32(SENT32), Int32(SENT32))


SEL_W = 2048                              # selection entries per row
SEL_SENT = -(1 << 31)                     # "not written" (a selection holds slots >= 0 and -1 padding only)


@dsl_user_op
def any_sent32(a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> Int32:
    """1 if any of the four words is SEL_SENT (0x80000000), else 0."""
    return Int32(llvm.inline_asm(
        T.i32(), [Int32(a).ir_value(loc=loc, ip=ip), Int32(b).ir_value(loc=loc, ip=ip),
                  Int32(c).ir_value(loc=loc, ip=ip), Int32(d).ir_value(loc=loc, ip=ip)],
        "{\n.reg .pred p, q, r, s;\nsetp.eq.u32 p, $1, 0x80000000;\nsetp.eq.u32 q, $2, 0x80000000;\n"
        "setp.eq.u32 r, $3, 0x80000000;\nsetp.eq.u32 s, $4, 0x80000000;\nor.pred p, p, q;\nor.pred r, r, s;\n"
        "or.pred p, p, r;\nselp.u32 $0, 1, 0, p;\n}",
        "=r,r,r,r,r", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


class SelGather:
    THREADS = 256
    CH = SEL_W // 4 // THREADS            # 16-byte chunks per thread

    def __init__(self, n: int, rank: int, sleep_ns: int = 32, split: bool = False, use_plan: bool = False):
        self.n, self.rank, self.sleep_ns = int(n), int(rank), int(sleep_ns)
        self.use_plan = bool(use_plan)            # the masks from the call's plan (gip_attn.common.PlanRole)
        # split: the rows of split requests (gip_attn.common.req_split_mask) were finished on every rank: skipped
        self.split = bool(split)

    @cute.jit
    def __call__(self, sel: cute.Pointer, buf: cute.Pointer, mc: cute.Pointer, seq_lens: cute.Pointer, plan: cute.Pointer,
                 M: Int32, stream: cuda.CUstream):
        self.kernel(sel, buf, mc, seq_lens, plan, M).launch(grid=[M, 1, 1], block=[self.THREADS, 1, 1], stream=stream,
                                                            use_pdl=True)

    @cute.kernel
    def kernel(self, sel: cute.Pointer, buf: cute.Pointer, mc: cute.Pointer, seq_lens: cute.Pointer, plan: cute.Pointer,
               M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        r, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        n = self.n
        TH = self.THREADS
        sl = cute.make_tensor(seq_lens, cute.make_layout((128,)))
        b = r // n
        L = sl[b] + (r - b * n) + 1
        sp = Int32(0)
        own = Int32(0)
        if cutlass.const_expr(self.use_plan):
            pl = cute.make_tensor(plan, cute.make_layout((8,)))
            own = pl[0]
            if cutlass.const_expr(self.split):
                sp = pl[2]
        else:
            if cutlass.const_expr(self.split):
                sp = req_split_mask(sl, M // n, n, lane)
            own = req_owner_mask(sl, M // n, n, self.rank, lane, sp)            # inputs: before the PDL wait
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if (L > Int32(SEL_W)) & (((sp >> b) & 1) == 0):
            mine = (own >> b) & 1
            row = r * SEL_W
            if mine != 0:
                for c in cutlass.range_constexpr(self.CH):
                    off = row + (c * TH + tidx) * 4
                    v = ld_v4_u32(sel + off)
                    multimem_st_v4(mc + off, v[0], v[1], v[2], v[3])
            for c in cutlass.range_constexpr(self.CH):
                off = row + (c * TH + tidx) * 4
                v = ld_v4_u32_relaxed(buf + off)
                bad = any_sent32(v[0], v[1], v[2], v[3])
                while bad != 0:
                    nanosleep(self.sleep_ns)
                    v = ld_v4_u32_relaxed(buf + off)
                    bad = any_sent32(v[0], v[1], v[2], v[3])
                if mine == 0:
                    st_v4_u32(sel + off, v[0], v[1], v[2], v[3])
                st_v4_u32_relaxed(buf + off, Int32(SEL_SENT), Int32(SEL_SENT), Int32(SEL_SENT), Int32(SEL_SENT))


def _ptr(dtype, t_or_int, align=16):
    addr = t_or_int if isinstance(t_or_int, int) else t_or_int.data_ptr()
    return make_ptr(dtype, addr, cute.AddressSpace.gmem, assumed_align=align)


class SeamBuffers:
    """The symmetric slot buffers of one rank, one per seam, multicast-mapped and sentinel-filled."""

    def __init__(self, group, device, names=("attn", "moe")):
        self.group, self.device = group, device
        self.rank, self.world = dist.get_rank(group), dist.get_world_size(group)
        self.slots, self.slots_h = {}, {}
        for name in names:
            t = symm_mem.empty(self.world * MAXR * HID, dtype=torch.bfloat16, device=device)
            t.view(torch.int32).fill_(SENT32 - (1 << 32))      # 0x80008000 as a signed int32
            h = symm_mem.rendezvous(t, group)
            if h.multicast_ptr == 0:
                raise RuntimeError("symmetric memory without NVLS multicast support")
            self.slots[name], self.slots_h[name] = t, h
        # the two-shot seam's buffers per seam: A [W, OWN_ROWS, HID] (peer stores), B [2, MAXR, HID] (multicast)
        self.a, self.a_h, self.bb, self.bb_h, self.peers = {}, {}, {}, {}, {}
        for name in names:
            a = symm_mem.empty(self.world * OWN_ROWS * HID, dtype=torch.bfloat16, device=device)
            a.view(torch.int32).fill_(SENT32 - (1 << 32))
            ah = symm_mem.rendezvous(a, group)
            bb = symm_mem.empty(2 * MAXR * HID, dtype=torch.bfloat16, device=device)
            bb.view(torch.int32).fill_(SENT32 - (1 << 32))
            bh = symm_mem.rendezvous(bb, group)
            if bh.multicast_ptr == 0:
                raise RuntimeError("symmetric memory without NVLS multicast support")
            self.a[name], self.a_h[name], self.bb[name], self.bb_h[name] = a, ah, bb, bh
            self.peers[name] = torch.tensor(list(ah.buffer_ptrs), dtype=torch.int64, device=device)
        # the request-partitioned indexer's selection all-gather buffer (SelGather; the span-split indexer's emits)
        self.sel = symm_mem.empty(MAXR * SEL_W, dtype=torch.int32, device=device)
        self.sel.fill_(SEL_SENT)
        self.sel_h = symm_mem.rendezvous(self.sel, group)
        if self.sel_h.multicast_ptr == 0:
            raise RuntimeError("symmetric memory without NVLS multicast support")
        # the span-split indexer's exchanges (gip_attn.topk CollectKernel / FinishKernel split_rank): the 8 ranks'
        # partial coarse | level-0 histograms of split rows, HG [8, MAXR, 64 + 4096] Int32, and the rows' kept candidates
        # XC [MAXR, SEL_W] (key, position) pairs; -1 = not written
        self.hg = symm_mem.empty(self.world * MAXR * (64 + 4096), dtype=torch.int32, device=device)
        self.hg.fill_(-1)
        self.hg_h = symm_mem.rendezvous(self.hg, group)
        self.xc = symm_mem.empty(MAXR * SEL_W * 2, dtype=torch.int32, device=device)
        self.xc.fill_(-1)
        self.xc_h = symm_mem.rendezvous(self.xc, group)
        # ... and the chunks' (emits, candidates) counts CNT [MAXR, W, 2]
        self.cnt = symm_mem.empty(MAXR * self.world * 2, dtype=torch.int32, device=device)
        self.cnt.fill_(-1)
        self.cnt_h = symm_mem.rendezvous(self.cnt, group)
        if self.hg_h.multicast_ptr == 0 or self.xc_h.multicast_ptr == 0 or self.cnt_h.multicast_ptr == 0:
            raise RuntimeError("symmetric memory without NVLS multicast support")
        torch.cuda.synchronize(device)
        dist.barrier(group=group)           # every rank's buffers exist and hold the sentinel before any push


class SeamOp:
    """One compiled seam kernel per thread count; M is a runtime grid size."""

    def __init__(self, buffers: SeamBuffers, threads: int = 768):
        self.b = buffers
        self.threads = int(threads)
        self.compiled = {}

    def gather_sel(self, sel: torch.Tensor, seq_lens: torch.Tensor, M: int, n: int, split: bool = False, plan=None):
        """SelGather of the selection [M, 2048] (in place): the long rows of other ranks' requests from their owners
        (split: not the rows of split requests, which every rank finished itself; plan: the call's Int32 plan tensor,
        gip_attn.common.PlanRole, else the masks are recomputed)."""
        b = self.b
        assert M <= MAXR and sel.is_contiguous() and seq_lens.dtype == torch.int32
        stream = cuda.CUstream(torch.cuda.current_stream(sel.device).cuda_stream)
        args = (_ptr(Int32, sel), _ptr(Int32, b.sel), _ptr(Int32, b.sel_h.multicast_ptr), _ptr(Int32, seq_lens, 4),
                _ptr(Int32, plan if plan is not None else seq_lens, 4), Int32(M), stream)
        key = ("sel", n, bool(split), plan is not None)
        fn = self.compiled.get(key)
        if fn is None:
            fn = cute.compile(SelGather(n, b.rank, split=bool(split), use_plan=plan is not None), *args)
            self.compiled[key] = fn
        fn(*args)

    def push_addr(self, name: str) -> int:
        """The MULTICAST byte address of this rank's slot of seam `name` (a producer pushes element (m, h) of its
        partial at + 2 (m HID + h))."""
        return self.b.slots_h[name].multicast_ptr + 2 * self.b.rank * MAXR * HID

    def __call__(self, name: str, partial: torch.Tensor, residual: torch.Tensor, gamma: torch.Tensor, eps: float,
                 out_res: torch.Tensor, out_norm: torch.Tensor, pushed: bool = False, twoshot: bool = False):
        b = self.b
        M = partial.shape[0]
        if twoshot:
            assert not pushed and M <= MAXR
            stream = cuda.CUstream(torch.cuda.current_stream(residual.device).cuda_stream)
            args = (_ptr(cutlass.BFloat16, partial), _ptr(cutlass.BFloat16, b.a[name]), _ptr(Int64, b.peers[name], 8),
                    _ptr(cutlass.BFloat16, b.bb[name]), _ptr(cutlass.BFloat16, b.bb_h[name].multicast_ptr),
                    _ptr(cutlass.BFloat16, residual), _ptr(cutlass.BFloat16, gamma), _ptr(cutlass.BFloat16, out_res),
                    _ptr(cutlass.BFloat16, out_norm), Float32(eps), Int32(M), stream)
            key = ("two", self.threads, M <= ONESHOT_MAX_ROWS, SPLANE)
            fn = self.compiled.get(key)
            if fn is None:
                fn = cute.compile(SeamTwoShotKernel(b.world, b.rank, threads=self.threads, bf16_sq=key[2],
                                                    splane=bool(SPLANE)), *args)
                self.compiled[key] = fn
            fn(*args)
            return out_norm, out_res
        assert M <= MAXR and partial.is_contiguous() and residual.is_contiguous()
        stream = cuda.CUstream(torch.cuda.current_stream(residual.device).cuda_stream)
        args = (_ptr(cutlass.BFloat16, partial), _ptr(cutlass.BFloat16, b.slots_h[name].multicast_ptr),
                _ptr(cutlass.BFloat16, b.slots[name]), _ptr(cutlass.BFloat16, residual), _ptr(cutlass.BFloat16, gamma),
                _ptr(cutlass.BFloat16, out_res), _ptr(cutlass.BFloat16, out_norm), Float32(eps), Int32(M), stream)
        key = (self.threads, M <= ONESHOT_MAX_ROWS, bool(pushed))
        fn = self.compiled.get(key)
        if fn is None:
            fn = cute.compile(SeamKernel(b.world, b.rank, threads=self.threads, bf16_sq=key[1], pushed=key[2]), *args)
            self.compiled[key] = fn
        fn(*args)
        return out_norm, out_res


def split_buffers(b: SeamBuffers) -> dict:
    """The span-split indexer's symmetric buffer addresses (local, multicast) for gip_attn.kernel.SPLIT_BUFS."""
    return dict(hg=b.hg.data_ptr(), hg_mc=b.hg_h.multicast_ptr, xc=b.xc.data_ptr(), xc_mc=b.xc_h.multicast_ptr,
                sel=b.sel.data_ptr(), sel_mc=b.sel_h.multicast_ptr, cnt=b.cnt.data_ptr(), cnt_mc=b.cnt_h.multicast_ptr)
