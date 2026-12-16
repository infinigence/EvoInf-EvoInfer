"""The TP seam as one CuTe-DSL kernel: all-reduce (NVLS multimem push, Lamport slots) + residual add + RMSNorm.

    normed, residual_out = seam(partial_r for every rank r, residual, gamma, eps)
        s            = sum_r partial_r                     (f32, fixed rank order: bitwise identical on every rank)
        residual_out = bf16(s + residual)
        normed       = bf16((s + residual) * rsqrt(mean((s + residual)^2) + eps) * gamma)

Protocol (one-shot, latency-bound regime: M <= 16 rows of 6144 BF16), the Lamport scheme of FlashInfer's
one-shot all-reduce with the fan-out done by NVLS multicast stores:
  * every rank owns a symmetric buffer of W slots [W, MAXR, HID] per seam; slot r on every rank is written only by
    rank r. A slot word holding the BF16 pattern 0x8000 (-0.0) means "not written yet": the buffer is filled with it
    once at setup and every consumed row is refilled right after it is read;
  * one CTA per row m. Phase 1: the CTA reads row m of this rank's partial, replaces any -0.0 by +0.0 (so real
    data can never look like the sentinel) and pushes the 16-byte chunks with ONE multimem.st each into slot
    `rank` of every rank's buffer (the switch fans the store out: 1x NVLink traffic, no per-peer stores);
  * phase 2: the CTA polls the other ranks' slots of row m in its own buffer (L2-coherent relaxed loads) until no
    element is the sentinel, sums the W partials in f32 in rank order (its own from registers), adds the residual
    in f32, writes residual_out, block-reduces the sum of squares and writes the normed row;
  * phase 3: the CTA refills the words it consumed with the sentinel.
  No flag, no fence, no barrier round trip: the data is its own flag, and visibility is one one-way NVLink hop.

Why one buffer per seam is enough: rank j writes my slot j of seam A at call k+1 only after it passed seam B of
call k, which needs MY seam-B push of call k, which this rank issues (stream order) only after its seam-A kernel
of call k -- the kernel that read AND refilled the row -- has completed. The same argument with A and B swapped
protects seam B's buffer. (It needs the two seams to alternate, which one layer iteration does.)

Extras riding on the launch: PDL (the gamma loads before griddepcontrol.wait, dependents released right after it);
`npf` appended CTAs that only bulk-prefetch the next kernel's input-independent weights into L2 while the row CTAs
wait on NVLink; and the bump of the MoE kernel's device epoch word (CTA 0, thread 0).
"""
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
from cutlass import Boolean, Float32, Int32, Int64, Int8
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr

HID = 6144
THREADS = 384                             # default row-CTA size (SeamKernel.threads: 384 -> 2 chunks per thread, 256 -> 3)
VEC = 8                                   # bf16 per 16-byte chunk
MAXR = 16                                 # rows a slot buffer holds (M <= 9 in the engine)
SENT32 = 0x80008000                       # two BF16 -0.0: the "not written" pattern
PF_BYTES = 2048                           # bytes per cp.async.bulk.prefetch.L2
NPF_REGIONS = 3                           # weight regions a launch may prefetch


# ----------------------------------------------------------------------------- PTX helpers
def _p(ptr, loc, ip):
    return ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr


@dsl_user_op
def nanosleep(ns: int, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [], f"nanosleep.u32 {ns};", "", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def ld_v4_u32(ptr, *, loc=None, ip=None):
    """Plain 16-byte global load (data no other agent writes during this kernel)."""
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
def red_release_gpu_add(ptr, v: Int32, *, loc=None, ip=None) -> None:
    """red.release.gpu.global.add.s32: publishes this CTA's prior stores (after a CTA barrier) to acquirers of the word."""
    llvm.inline_asm(None, [_p(ptr, loc, ip), Int32(v).ir_value(loc=loc, ip=ip)],
                    "red.release.gpu.global.add.s32 [$0], $1;", "l,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def bulk_prefetch_l2(ptr, nbytes: int, *, loc=None, ip=None) -> None:
    """cp.async.bulk.prefetch.L2 [ptr], nbytes: fire-and-forget L2 fill (no smem)."""
    llvm.inline_asm(None, [_p(ptr, loc, ip)], f"cp.async.bulk.prefetch.L2.global [$0], {nbytes};", "l",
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
def rsqrt_f32(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip)], "rsqrt.approx.f32 $0, $1;", "=f,f",
                                   has_side_effects=False, is_align_stack=False,
                                   asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def globaltimer(*, loc=None, ip=None) -> Int64:
    return Int64(llvm.inline_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", has_side_effects=True,
                                 is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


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


@dsl_user_op
def exp_approx(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip)],
                                   "{\n.reg .f32 t;\nmul.f32 t, $1, 0f3FB8AA3B;\nex2.approx.ftz.f32 $0, t;\n}", "=f,f",
                                   has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def bulk_prefetch_l2_addr(addr: Int64, nbytes: int, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [Int64(addr).ir_value(loc=loc, ip=ip)], f"cp.async.bulk.prefetch.L2.global [$0], {nbytes};", "l",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def bulk_prefetch_l2_hint(addr: Int64, nbytes: int, pol: Int64, *, loc=None, ip=None) -> None:
    """cp.async.bulk.prefetch.L2 with an L2 cache policy (createpolicy): evict_first for lines read once."""
    llvm.inline_asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), Int64(pol).ir_value(loc=loc, ip=ip)],
                    f"cp.async.bulk.prefetch.L2.global.L2::cache_hint [$0], {nbytes}, $1;", "l,l",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def policy_evict_first(*, loc=None, ip=None) -> Int64:
    return Int64(llvm.inline_asm(T.i64(), [], "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;", "=l",
                                 has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                                 loc=loc, ip=ip))


@dsl_user_op
def ld_v4_u32_hint(addr: Int64, pol: Int64, *, loc=None, ip=None):
    """ld.global.L2::cache_hint.v4.u32 at a raw address with an L2 policy: a DEMAND read (never dropped, unlike a
    prefetch) that installs the line with the policy's eviction priority."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
                          [Int64(addr).ir_value(loc=loc, ip=ip), Int64(pol).ir_value(loc=loc, ip=ip)],
                          "ld.global.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], $5;", "=r,=r,=r,=r,l,l",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def policy_evict_last(*, loc=None, ip=None) -> Int64:
    return Int64(llvm.inline_asm(T.i64(), [], "createpolicy.fractional.L2::evict_last.b64 $0, 1.0;", "=l",
                                 has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                                 loc=loc, ip=ip))


@dsl_user_op
def ld_acquire_gpu_i32(ptr, *, loc=None, ip=None) -> Int32:
    return Int32(llvm.inline_asm(T.i32(), [_p(ptr, loc, ip)], "ld.acquire.gpu.global.s32 $0, [$1];", "=r,l",
                                 has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                                 loc=loc, ip=ip))


@dsl_user_op
def ld_relaxed_gpu_f32s(ptr, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(T.f32(), [_p(ptr, loc, ip)], "ld.relaxed.gpu.global.f32 $0, [$1];", "=f,l",
                                   has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                                   loc=loc, ip=ip))


@dsl_user_op
def mma_bf16_16816(a0, a1, a2, a3, b0, b1, c0: Float32, c1: Float32, c2: Float32, c3: Float32, *, loc=None, ip=None):
    """Warp-level mma.sync m16n8k16 (row.col) bf16 x bf16 -> fp32: D[16x8] = A[16x16] B[16x8] + C (fragments as in
    moe_nvfp4.mma_bf16_16816: lane l, r = l // 4, q = l % 4: a0 = A[r][2q..], a1 = A[r+8][2q..], a2 = A[r][2q+8..],
    a3 = A[r+8][2q+8..]; b0 = B[2q..][r], b1 = B[2q+8..][r]; d0 = D[r][2q], d1 = D[r][2q+1], d2 = D[r+8][2q],
    d3 = D[r+8][2q+1])."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
                          [Int32(a0).ir_value(loc=loc, ip=ip), Int32(a1).ir_value(loc=loc, ip=ip),
                           Int32(a2).ir_value(loc=loc, ip=ip), Int32(a3).ir_value(loc=loc, ip=ip),
                           Int32(b0).ir_value(loc=loc, ip=ip), Int32(b1).ir_value(loc=loc, ip=ip),
                           Float32(c0).ir_value(loc=loc, ip=ip), Float32(c1).ir_value(loc=loc, ip=ip),
                           Float32(c2).ir_value(loc=loc, ip=ip), Float32(c3).ir_value(loc=loc, ip=ip)],
                          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
                          "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f", has_side_effects=False, is_align_stack=False,
                          asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


NE = 256                                  # routed experts
TOPK = 8
SPEC_PF_BYTES = 4096                      # bytes per cp.async.bulk.prefetch.L2 of the speculative prefetch


class SpecCfg:
    """Compile-time configuration of the seam kernel's speculative-prefetch CTAs (see SeamKernel): `nspec` CTAs,
    `chunks` = 4 KB chunks per expert of (w13, w13_scale, w2, w2_scale), `static_chunks` = 4 KB chunks of the
    input-independent regions (router_w, shared gate_up), `budget` = the cap on prefetched 4 KB chunks per call."""

    def __init__(self, nspec: int, chunks: tuple, static_chunks: tuple, budget: int, eps: float, nexp: int = TOPK,
                 evict_first: bool = True):
        self.nspec, self.chunks, self.static_chunks = int(nspec), tuple(int(c) for c in chunks), tuple(int(c) for c in static_chunks)
        self.budget, self.eps, self.nexp = int(budget), float(eps), int(nexp)
        self.evict_first = bool(evict_first)              # the expert prefetches' L2 policy (the static regions: normal)
        assert self.nspec * 8 == NE and 1 <= self.nexp <= TOPK
        self.per_expert = sum(self.chunks)

    def key(self):
        return (self.nspec, self.chunks, self.static_chunks, self.budget, self.eps, self.nexp, self.evict_first)


# ----------------------------------------------------------------------------- the kernel
class SeamKernel:
    """One CTA per row: push this rank's partial row to every rank's slot, poll the W slots, reduce, norm, refill;
    `npf` further CTAs prefetch the three weight regions into L2.

    `timing`: thread 0 of every row CTA stores four %globaltimer stamps (start, push issued, slots complete, end) at
    dbg[4 * bidx ..] -- a diagnostic build only (the default passes a never-dereferenced dummy)."""

    def __init__(self, M: int, world: int, rank: int, *, pdl: bool = True, npf: int = 0, bump_epoch: bool = False,
                 pushed: bool = False, trig_late: bool = True, nowait: bool = False, min_blocks: int = 0,
                 threads: int = THREADS, seq: bool = False, light: int = 0, sleep_ns: int = 32, ready: bool = False,
                 reset_ready: bool = False, own_local: bool = False, timing: bool = False, spec: SpecCfg | None = None,
                 own_buf: bool = False, resid_late: bool = False, pin: bool = False, pin_wait: bool = False,
                 refill: tuple = ()):
        self.M, self.world, self.rank = M, world, rank
        self.pdl, self.npf, self.bump_epoch, self.timing = pdl, npf, bump_epoch, timing
        self.pin = int(pin)                       # 0 = off, 1 = bulk prefetch (evict_last), 2 = demand loads (evict_last)
        # pin_wait: the pin CTAs griddepcontrol.wait first (the producer grid -- the MoE -- is complete), so their
        # re-read runs in the seam's poll window instead of competing with the producer's streams (the grid launches
        # at the producer's PDL trigger, i.e. at its top)
        self.pin_wait = bool(pin_wait)
        assert not self.pin or npf > 0
        # refill (solution, qkv N-split v3): (rows, width) -- at its end, row CTA m refills row m of the gather buffer
        # (`gbuf`, row pitch `width`) with the sentinel, and CTA 0 also rows M .. rows-1 (the padded single-row plan
        # pushes 2 rows). Safe here: this CTA's own-partial poll succeeded, so this rank's gemm_o epilogue -- and by the
        # PDL chain every earlier kernel of the call, gemm_q2 included -- is complete; the next call's remote pushes
        # follow this rank's MoE push, which follows this kernel.
        self.refill_rows, self.refill_width = (int(refill[0]), int(refill[1])) if refill else (0, 0)
        assert not self.refill_rows or (own_buf and self.refill_width % VEC == 0 and self.refill_rows >= M)
        self.own_buf, self.resid_late = bool(own_buf), bool(resid_late)
        assert not self.own_buf or own_local
        self.spec = spec
        assert spec is None or (npf == 0 and M <= 24)
        self.own_local = bool(own_local)
        assert not self.own_local or pushed
        self.ready = bool(ready)
        # reset_ready: CTA 0 stores 0 to the `epoch` word at its END (after its slots completed: every CTA of the kernel
        # that polled the counter has passed its poll by then) -- the seam after the counter's consumer
        self.reset_ready = bool(reset_ready)
        assert not (self.ready and self.bump_epoch) and not (self.ready and self.reset_ready)
        self.light, self.sleep_ns = int(light), int(sleep_ns)
        # threads per row CTA and chunks per thread; seq: the chunks are polled + reduced one at a time (fewer live
        # registers, so a 256-thread CTA can co-reside with a 224-thread x 136-register MoE CTA on one SM:
        # 30.5K + <= 34K registers < 64K) instead of all chunks' slot values held at once
        self.threads = int(threads)
        self.chunks = HID // VEC // self.threads
        assert self.chunks * VEC * self.threads == HID, threads
        self.warps = self.threads // 32
        self.seq = bool(seq)
        # min_blocks: launch bound (min CTAs per SM) -> the compiler caps the registers so a row CTA can co-reside
        # with a producer CTA that fills most of an SM (the MoE kernel: 224 threads x 136 registers, ~205 KB smem):
        # 2 at 384 threads = <= 85 registers. 0 = no bound.
        self.min_blocks = int(min_blocks)
        # nowait: no griddepcontrol.wait at all -- every input of a `pushed` seam is either a graph input, a tensor two
        # kernels back (complete by the predecessor's own wait) or the self-validating slots, so the row CTAs may poll
        # as soon as they are resident (launched early by PDL)
        self.nowait = nowait
        # pushed: the producer kernel already multicast its partial into slot `rank` of every rank (gemm_o's / the MoE
        # finalize's epilogue), so there is no phase 1 and all W slots are polled; trig_late: fire launch_dependents
        # after the stores (the dependent's CTAs do not take the SMs the row CTAs still hold)
        self.pushed, self.trig_late = pushed, trig_late

    @cute.jit
    def __call__(self, part: cute.Pointer, slots_mc: cute.Pointer, slots: cute.Pointer,
                 resid: cute.Pointer, gamma: cute.Pointer, out_res: cute.Pointer, out_norm: cute.Pointer,
                 eps: Float32, epoch: cute.Pointer,
                 pf0: cute.Pointer, pf1: cute.Pointer, pf2: cute.Pointer, n0: Int32, n1: Int32, n2: Int32,
                 dbg: cute.Pointer, rw: cute.Pointer, bias: cute.Pointer, scores: cute.Pointer, scnt: cute.Pointer,
                 regions: cute.Pointer, gbuf: cute.Pointer, stream: cuda.CUstream):
        nextra = self.npf if self.spec is None else self.spec.nspec
        if cutlass.const_expr(self.min_blocks > 0):
            self.kernel(part, slots_mc, slots, resid, gamma, out_res, out_norm, eps, epoch,
                        pf0, pf1, pf2, n0, n1, n2, dbg, rw, bias, scores, scnt, regions, gbuf).launch(
                grid=[self.M + nextra, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=self.pdl,
                min_blocks_per_mp=self.min_blocks)
        else:
            self.kernel(part, slots_mc, slots, resid, gamma, out_res, out_norm, eps, epoch,
                        pf0, pf1, pf2, n0, n1, n2, dbg, rw, bias, scores, scnt, regions, gbuf).launch(
                grid=[self.M + nextra, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=self.pdl)

    @cute.kernel
    def kernel(self, part: cute.Pointer, slots_mc: cute.Pointer, slots: cute.Pointer,
               resid: cute.Pointer, gamma: cute.Pointer, out_res: cute.Pointer, out_norm: cute.Pointer,
               eps: Float32, epoch: cute.Pointer,
               pf0: cute.Pointer, pf1: cute.Pointer, pf2: cute.Pointer, n0: Int32, n1: Int32, n2: Int32,
               dbg: cute.Pointer, rw: cute.Pointer, bias: cute.Pointer, scores: cute.Pointer, scnt: cute.Pointer,
               regions: cute.Pointer, gbuf: cute.Pointer):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red_buf = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), byte_alignment=16)
        W = cutlass.const_expr(self.world)
        SLOT = cutlass.const_expr(MAXR * HID)              # elements between two ranks' slots
        M = cutlass.const_expr(self.M)
        TH = cutlass.const_expr(self.threads)
        CH = cutlass.const_expr(self.chunks)
        SPEC = cutlass.const_expr(self.spec is not None)
        if cutlass.const_expr(SPEC):
            sx = smem.allocate_tensor(Int32, cute.make_layout((M * HID // 2,)), byte_alignment=16)   # normed rows, bf16x2
            ssel = smem.allocate_tensor(Int32, cute.make_layout((M * TOPK,)), byte_alignment=16)
            sflag = smem.allocate_tensor(Float32, cute.make_layout((self.warps * 128,)), byte_alignment=16)  # per-warp partial logits

        if bidx >= M:
            if cutlass.const_expr(SPEC):
                self.spec_body(bidx - M, tidx, resid, gamma, rw, bias, scores, scnt, regions, sx, ssel, sflag, red_buf)
            else:
                # ---- prefetch CTA: bulk prefetches over its share of each region (weights nobody writes: no wait);
                #      pin: 4 KB chunks with the evict_last policy (a bulk prefetch costs the issuing SM's TMA unit
                #      ~15 ns per instruction whatever its size -- spread over npf CTAs, never a few)
                j = bidx - M
                ptrs = (pf0, pf1, pf2)
                sizes = (n0, n1, n2)
                PFB = cutlass.const_expr(SPEC_PF_BYTES if self.pin else PF_BYTES)
                pin_pol = policy_evict_last()
                sink = Int32(0)
                if cutlass.const_expr(self.pin and self.pin_wait and self.pdl):
                    cute.arch.griddepcontrol_wait()
                for r in cutlass.range_constexpr(NPF_REGIONS):
                    if cutlass.const_expr(self.pin == 2):
                        # demand loads: 16 B per thread per step, 8 independent loads in flight per thread, the
                        # values folded into `sink` (a never-taken store keeps them live)
                        n16 = sizes[r] // 16
                        per = (n16 + max(self.npf, 1) - 1) // max(self.npf, 1)
                        lo = j * per
                        hi = lo + per
                        if hi > n16:
                            hi = n16
                        pbase = ptrs[r].toint()
                        c = lo + tidx
                        while c < hi:
                            vs = []
                            for u in cutlass.range_constexpr(8):
                                cc = c + u * TH
                                ccl = sel_i32(cc < hi, cc, c)
                                vs.append(ld_v4_u32_hint(pbase + Int64(16) * Int64(ccl), pin_pol))
                            for u in cutlass.range_constexpr(8):
                                sink = sink ^ vs[u][0] ^ vs[u][1] ^ vs[u][2] ^ vs[u][3]
                            c = c + 8 * TH
                    else:
                        nchunks = sizes[r] // PFB
                        per = (nchunks + max(self.npf, 1) - 1) // max(self.npf, 1)
                        lo = j * per
                        hi = lo + per
                        if hi > nchunks:
                            hi = nchunks
                        c = lo + tidx
                        pbase = ptrs[r].toint()
                        while c < hi:
                            if cutlass.const_expr(self.pin):
                                bulk_prefetch_l2_hint(pbase + Int64(PFB) * Int64(c), PFB, pin_pol)
                            else:
                                bulk_prefetch_l2(ptrs[r] + c * PFB, PFB)
                            c = c + TH
                if cutlass.const_expr(self.pin == 2):
                    if sink == Int32(0x7fffffff):
                        epoch[0] = sink                   # never taken (keeps the loads alive)
                if cutlass.const_expr(self.pdl):
                    if cutlass.const_expr(not self.nowait):
                        cute.arch.griddepcontrol_wait()
                    cute.arch.griddepcontrol_launch_dependents()
        else:
            row = bidx * HID
            t0 = Int64(0)
            if cutlass.const_expr(self.timing):
                t0 = globaltimer()

            # gamma: independent of every other rank -- load it first so its latency hides under the wait / push
            g_regs = [ld_v4_u32(gamma + (c * TH + tidx) * VEC) for c in range(CH)]

            if cutlass.const_expr(self.pdl):
                # the producer's partial (and the residual, written by the previous seam) must be complete
                if cutlass.const_expr(not self.nowait):
                    cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(not self.trig_late):
                    cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(self.bump_epoch):
                # the MoE kernel that follows reads this word at its top (behind its own griddepcontrol.wait)
                if bidx == 0 and tidx == 0:
                    epoch[0] = epoch[0] + 1

            # the slots this CTA polls: every rank's when the producer pushed, the other ranks' otherwise (its own
            # partial is then in registers and its slot is never written)
            polled = (list(range(self.world)) if (self.pushed and not self.own_local)
                      else [s for s in range(self.world) if s != self.rank])
            NP = cutlass.const_expr(len(polled))
            r_regs = []
            if cutlass.const_expr(not (self.own_buf and self.resid_late)):
                r_regs = [ld_v4_u32(resid + row + (c * TH + tidx) * VEC) for c in range(CH)]
            p_regs = []
            if cutlass.const_expr(self.own_buf):
                # ---- the own row first (local, lands ~0.5 us after the producer's plain store): poll each chunk
                for c in cutlass.range_constexpr(CH):
                    oaddr = part + row + (c * TH + tidx) * VEC
                    ov = ld_v4_u32_relaxed(oaddr)
                    obad = word_has_sentinel(ov[0]) | word_has_sentinel(ov[1]) | word_has_sentinel(ov[2]) | word_has_sentinel(ov[3])
                    while obad != 0:
                        nanosleep(self.sleep_ns)
                        ov = ld_v4_u32_relaxed(oaddr)
                        obad = word_has_sentinel(ov[0]) | word_has_sentinel(ov[1]) | word_has_sentinel(ov[2]) | word_has_sentinel(ov[3])
                    p_regs.append((ov[0], ov[1], ov[2], ov[3]))           # already sanitized by the producer
                if cutlass.const_expr(self.resid_late):
                    r_regs = [ld_v4_u32(resid + row + (c * TH + tidx) * VEC) for c in range(CH)]
            if cutlass.const_expr(not self.pushed):
                # ---- phase 1: push this rank's row into slot `rank` of every rank (one multicast store per 16 bytes)
                p_regs = [ld_v4_u32(part + row + (c * TH + tidx) * VEC) for c in range(CH)]
                my_slot = cutlass.const_expr(self.rank * MAXR * HID)
                for c in cutlass.range_constexpr(CH):
                    off = row + (c * TH + tidx) * VEC
                    w = [sanitize_bf16x2(p_regs[c][j]) for j in range(4)]
                    multimem_st_v4(slots_mc + my_slot + off, w[0], w[1], w[2], w[3])
            t1 = Int64(0)
            if cutlass.const_expr(self.timing):
                t1 = globaltimer()

            # ---- phase 2 + reduce: the chunks all at once (seq=False) or one at a time (seq=True); per chunk group:
            # load the slots' words, re-poll ONLY the (slot, chunk) pairs still holding the sentinel -- every pending
            # load issued back to back (predicated), then checked -- and sum in f32 in rank order (own partial from
            # registers unless pushed) + residual
            groups = [list(range(CH))] if not self.seq else [[c] for c in range(CH)]
            acc = [Float32(0.0)] * (CH * VEC)
            sumsq = Float32(0.0)
            arrive = cute.make_rmem_tensor((NP,), Int64)          # timing: first time slot i's chunk read valid
            if cutlass.const_expr(self.timing):
                for i in cutlass.range_constexpr(NP):
                    arrive[i] = Int64(0)
            if cutlass.const_expr(self.light > 0):
                # thread i spins on chunk (i // NP) of slot polled[i % NP] (its own chunk address); 8 x light loads per pass
                if tidx < Int32(NP * self.light):
                    li = tidx % NP
                    lc = tidx // NP
                    la = slots + row + (lc * TH + tidx) * VEC
                    if cutlass.const_expr(self.pushed):
                        la = la + li * SLOT
                    else:
                        # the own slot is not written: map i -> polled[i] by a small select chain
                        lofs = Int32(0)
                        for i in cutlass.range_constexpr(NP):
                            if li == i:
                                lofs = Int32(polled[i] * SLOT)
                        la = la + lofs
                    ldone = Int32(0)
                    while ldone == 0:
                        lv = ld_v4_u32_relaxed(la)
                        lbad = word_has_sentinel(lv[0]) | word_has_sentinel(lv[1]) | word_has_sentinel(lv[2]) | word_has_sentinel(lv[3])
                        if lbad == 0:
                            ldone = Int32(1)
                        else:
                            nanosleep(64)
                cute.arch.barrier()
            if cutlass.const_expr(self.own_local):
                assert not self.seq, 'own_local: the remote polls precede the own load (one chunk group)'
            for g in cutlass.range_constexpr(len(groups)):
                cs = groups[g]
                NG = len(cs)
                vals = cute.make_rmem_tensor((NP * NG * 4,), Int32)
                for i in cutlass.range_constexpr(NP):
                    sbad = Int32(0)
                    for q in cutlass.range_constexpr(NG):
                        c = cs[q]
                        v = ld_v4_u32_relaxed(slots + polled[i] * SLOT + row + (c * TH + tidx) * VEC)
                        for j in cutlass.range_constexpr(4):
                            vals[(i * NG + q) * 4 + j] = v[j]
                            sbad = sbad | word_has_sentinel(v[j])
                    if cutlass.const_expr(self.timing):
                        if sbad == 0:
                            arrive[i] = globaltimer()
                pend = Int32(0)
                for i in cutlass.range_constexpr(NP):
                    for q in cutlass.range_constexpr(NG):
                        cb = Int32(0)
                        for j in cutlass.range_constexpr(4):
                            cb = cb | word_has_sentinel(vals[(i * NG + q) * 4 + j])
                        pend = pend | (cb << (i * NG + q))
                while pend != 0:
                    nanosleep(self.sleep_ns)
                    nv = []
                    for i in cutlass.range_constexpr(NP):
                        for q in cutlass.range_constexpr(NG):
                            c = cs[q]
                            nv.append(ld_v4_u32_relaxed_pred(slots + polled[i] * SLOT + row + (c * TH + tidx) * VEC,
                                                             (pend >> (i * NG + q)) & 1))
                    for i in cutlass.range_constexpr(NP):
                        for q in cutlass.range_constexpr(NG):
                            k = i * NG + q
                            if (pend >> k) & 1:
                                cb = Int32(0)
                                for j in cutlass.range_constexpr(4):
                                    vals[k * 4 + j] = nv[k][j]
                                    cb = cb | word_has_sentinel(nv[k][j])
                                if cb == 0:
                                    pend = pend & ~Int32(1 << k)
                        if cutlass.const_expr(self.timing):
                            if ((pend >> (i * NG)) & Int32((1 << NG) - 1)) == 0:
                                if arrive[i] == Int64(0):
                                    arrive[i] = globaltimer()
                if cutlass.const_expr(self.own_local and not self.own_buf):
                    # the remote slots are complete: now the producer's own output (its grid is complete after the wait)
                    if cutlass.const_expr(self.pdl):
                        cute.arch.griddepcontrol_wait()
                    for c in cutlass.range_constexpr(CH):
                        pw = ld_v4_u32(part + row + (c * TH + tidx) * VEC)
                        p_regs.append(tuple(sanitize_bf16x2(pw[j]) for j in range(4)))   # bit-identical to the slot
                for q in cutlass.range_constexpr(NG):
                    c = cs[q]
                    off = row + (c * TH + tidx) * VEC
                    words = []
                    for j in cutlass.range_constexpr(4):
                        rl, rh = unpack_bf16x2(r_regs[c][j])
                        al = rl
                        ah = rh
                        for sl in cutlass.range_constexpr(W):
                            if cutlass.const_expr(sl == self.rank and (not self.pushed or self.own_local)):
                                xl, xh = unpack_bf16x2(p_regs[c][j])
                            else:
                                xl, xh = unpack_bf16x2(vals[(polled.index(sl) * NG + q) * 4 + j])
                            al = al + xl
                            ah = ah + xh
                        acc[c * VEC + 2 * j] = al
                        acc[c * VEC + 2 * j + 1] = ah
                        sumsq = sumsq + al * al + ah * ah
                        words.append(pack_bf16x2(al, ah))
                    st_v4_u32(out_res + off, words[0], words[1], words[2], words[3])
                    # ---- phase 3: refill the consumed words with the sentinel (this thread read them)
                    for i in cutlass.range_constexpr(NP):
                        st_v4_u32_relaxed(slots + polled[i] * SLOT + off,
                                          Int32(SENT32), Int32(SENT32), Int32(SENT32), Int32(SENT32))
                    if cutlass.const_expr(self.own_buf):
                        st_v4_u32_relaxed(part + off, Int32(SENT32), Int32(SENT32), Int32(SENT32), Int32(SENT32))
            t2 = Int64(0)
            if cutlass.const_expr(self.timing):
                t2 = globaltimer()

            total = block_sum(sumsq, red_buf, self.warps)
            rstd = rsqrt_f32(total * Float32(1.0 / HID) + eps)
            for c in cutlass.range_constexpr(CH):
                off = row + (c * TH + tidx) * VEC
                words = []
                for j in cutlass.range_constexpr(4):
                    gl, gh = unpack_bf16x2(g_regs[c][j])
                    words.append(pack_bf16x2(acc[c * VEC + 2 * j] * rstd * gl, acc[c * VEC + 2 * j + 1] * rstd * gh))
                st_v4_u32(out_norm + off, words[0], words[1], words[2], words[3])
            if cutlass.const_expr(self.ready):
                cute.arch.barrier()                           # every thread's out_res / out_norm stores precede the release
                if tidx == 0:
                    red_release_gpu_add(epoch, Int32(1))
            if cutlass.const_expr(self.reset_ready):
                if bidx == 0 and tidx == 0:
                    epoch[0] = Int32(0)
            if cutlass.const_expr(self.refill_rows > 0):
                # qkv N-split v3: this row's gather-buffer chunks back to the sentinel (and CTA 0: the padded rows)
                RW = cutlass.const_expr(self.refill_width)
                RCH = cutlass.const_expr(RW // VEC)
                if tidx < Int32(RCH):
                    st_v4_u32_relaxed(gbuf + (bidx * RW + tidx * VEC), Int32(SENT32), Int32(SENT32), Int32(SENT32), Int32(SENT32))
                    if cutlass.const_expr(self.refill_rows > M):
                        if bidx == Int32(0):
                            for rr in cutlass.range_constexpr(M, self.refill_rows):
                                st_v4_u32_relaxed(gbuf + (rr * RW + tidx * VEC), Int32(SENT32), Int32(SENT32), Int32(SENT32), Int32(SENT32))
            if cutlass.const_expr(self.pdl and self.trig_late):
                cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(self.timing):
                if tidx == 0:
                    t3 = globaltimer()
                    dbg[16 * bidx] = t0
                    dbg[16 * bidx + 1] = t1
                    dbg[16 * bidx + 2] = t2
                    dbg[16 * bidx + 3] = t3
                    for i in cutlass.range_constexpr(NP):
                        dbg[16 * bidx + 8 + polled[i]] = arrive[i]

    @cute.jit
    def spec_body(self, j: Int32, tidx: Int32, resid: cute.Pointer, gamma: cute.Pointer, rw: cute.Pointer,
                  bias: cute.Pointer, scores: cute.Pointer, scnt: cute.Pointer, regions: cute.Pointer,
                  sx: cute.Tensor, ssel: cute.Tensor, sflag: cute.Tensor, red_buf: cute.Tensor):
        """Speculative-prefetch CTA j (of nspec): experts [8 j, 8 j + 8) of the router on x = bf16(RMSNorm(residual) *
        gamma) -- the MoE input WITHOUT this layer's attention -- then, once every spec CTA has published its scores,
        the top-`nexp` of every row and this CTA's share of the L2 prefetches (static regions first, then the predicted
        experts' w13 / w13_scale / w2 / w2_scale, 4 KB per instruction, capped at `budget` chunks per call).
        regions: Int64 [w13 ptr, stride, w13s ptr, stride, w2 ptr, stride, w2s ptr, stride, static0 ptr, static1 ptr]."""
        import operator
        sp = self.spec
        M = cutlass.const_expr(self.M)
        TH = cutlass.const_expr(self.threads)
        NSPEC = cutlass.const_expr(sp.nspec)
        WARPS = cutlass.const_expr(self.warps)
        lane = tidx % 32
        warp = tidx // 32
        # the dependent (the MoE kernel) may launch right away: it waits for this grid at its own top
        if cutlass.const_expr(self.pdl and not self.trig_late):
            cute.arch.griddepcontrol_launch_dependents()
        xep = scnt[j] + Int32(1)                           # this CTA's own call number (its word: no race)
        gv = ld_v4_u32(gamma + tidx * VEC)
        # the attention's output GEMM (this grid's PDL primary) must have completed: HBM is idle from here on, and
        # the dependent's CTAs (the MoE) are landing -- nothing below competes with a weight stream of this rank
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
        # ---- 1. x rows into smem (768 threads: one 16-byte chunk each per row)
        for m in cutlass.range_constexpr(M):
            rv = ld_v4_u32(resid + (m * HID + tidx * VEC))
            ss = Float32(0.0)
            for q in cutlass.range_constexpr(4):
                lo, hi = unpack_bf16x2(rv[q])
                ss = ss + lo * lo + hi * hi
            total = block_sum(ss, red_buf, WARPS)
            rstd = rsqrt_f32(total * Float32(1.0 / HID) + Float32(sp.eps))
            for q in cutlass.range_constexpr(4):
                lo, hi = unpack_bf16x2(rv[q])
                gl, gh = unpack_bf16x2(gv[q])
                sx[m * (HID // 2) + tidx * 4 + q] = pack_bf16x2(lo * rstd * gl, hi * rstd * gh)
            cute.arch.barrier()                            # red_buf reuse by the next row's block_sum / sx complete
        # ---- 2. logits by mma.sync m16n8k16 (bf16 -> f32): A = x rows (tokens; rows >= M are padding, clamped loads),
        #         B = the CTA's 8 experts' weight rows, D[token][expert]; warp w owns the K slice [256 w, +256) as 8
        #         chunks of 32 k; lane (rr, rq) loads 16 B at k = 256 w + 32 c + 8 rq of token rr (and rr + 8) and of
        #         expert e0 + rr -- the same k permutation on both operands, so the dot is exact (moe_nvfp4's
        #         ROUTER_MMA scheme); the 24 warps' partials are summed through smem
        rr = lane >> 2
        rq = lane & 3
        ta = sel_i32(rr < Int32(M), rr, Int32(M - 1))
        tb = sel_i32(rr + 8 < Int32(M), rr + 8, Int32(M - 1))
        e0 = j * 8
        acc = [[Float32(0.0)] * 4 for _ in range(2)]
        for half in cutlass.range_constexpr(2):
            fa, fb, fw = [], [], []
            for c in cutlass.range_constexpr(4):
                kk = warp * 256 + (half * 4 + c) * 32 + rq * 8
                fw.append(ld_v4_u32(rw + ((e0 + rr) * HID + kk)))
                xa = ta * (HID // 2) + kk // 2
                fa.append((sx[xa], sx[xa + 1], sx[xa + 2], sx[xa + 3]))
                if cutlass.const_expr(M > 8):
                    xb = tb * (HID // 2) + kk // 2
                    fb.append((sx[xb], sx[xb + 1], sx[xb + 2], sx[xb + 3]))
                else:
                    fb.append((Int32(0), Int32(0), Int32(0), Int32(0)))
            for c in cutlass.range_constexpr(4):
                si = c % 2
                xa_, xb_, wv = fa[c], fb[c], fw[c]
                # words 0, 1 of the 16 B hold k + 0..3 -> k-step 0 (slots 2q, 2q+1 | 2q+8, 2q+9); words 2, 3 -> k-step 1
                acc[si] = list(mma_bf16_16816(xa_[0], xb_[0], xa_[1], xb_[1], wv[0], wv[1], acc[si][0], acc[si][1], acc[si][2], acc[si][3]))
                acc[si] = list(mma_bf16_16816(xa_[2], xb_[2], xa_[3], xb_[3], wv[2], wv[3], acc[si][0], acc[si][1], acc[si][2], acc[si][3]))
        # lane (rr, rq): d0 = D[token rr][expert 2 rq], d1 = D[rr][2 rq + 1], d2 = D[rr + 8][2 rq], d3 = D[rr + 8][2 rq + 1]
        sflag[warp * 128 + rr * 8 + rq * 2] = acc[0][0] + acc[1][0]
        sflag[warp * 128 + rr * 8 + rq * 2 + 1] = acc[0][1] + acc[1][1]
        sflag[warp * 128 + (rr + 8) * 8 + rq * 2] = acc[0][2] + acc[1][2]
        sflag[warp * 128 + (rr + 8) * 8 + rq * 2 + 1] = acc[0][3] + acc[1][3]
        cute.arch.barrier()
        if tidx < Int32(M * 8):
            m = tidx // 8
            e = tidx - m * 8
            tot_e = Float32(0.0)
            for ww in cutlass.range_constexpr(WARPS):
                tot_e = tot_e + sflag[ww * 128 + m * 8 + e]
            sig = Float32(1.0) / (Float32(1.0) + exp_approx(-tot_e))
            scores[m * NE + e0 + e] = sig + bias[e0 + e]
        # ---- 3. publish (release after the CTA barrier: cumulative over every warp's score stores) and wait for all
        cute.arch.barrier()
        if tidx == 0:
            red_release_gpu_add(scnt + NSPEC, Int32(1))
            sdone = Int32(0)
            while sdone == 0:
                if ld_acquire_gpu_i32(scnt + NSPEC) >= xep * NSPEC:
                    sdone = Int32(1)
                else:
                    nanosleep(64)
        cute.arch.barrier()
        # ---- 4. top-nexp per row: warp m takes row m (lane l holds experts l + 32 q)
        if warp < M:
            vals = cute.make_rmem_tensor((NE // 32,), Float32)
            for q in cutlass.range_constexpr(NE // 32):
                vals[q] = ld_relaxed_gpu_f32s(scores + (warp * NE + lane + 32 * q))
            for kk in cutlass.range_constexpr(sp.nexp):
                best = Float32(-1.0e30)
                besti = Int32(0)
                for q in cutlass.range_constexpr(NE // 32):
                    if vals[q] > best:
                        best = vals[q]
                        besti = Int32(lane + 32 * q)
                gmax = cute.arch.warp_reduction(best, lambda a, b: cutlass.max(a, b))
                cand = Int32(NE) if best != gmax else besti
                gidx = cute.arch.warp_reduction(cand, lambda a, b: cutlass.min(a, b))
                if lane == 0:
                    ssel[warp * TOPK + kk] = gidx
                for q in cutlass.range_constexpr(NE // 32):
                    if Int32(lane + 32 * q) == gidx:
                        vals[q] = Float32(-1.0e30)
        cute.arch.barrier()
        # ---- 5. the prefetches: static regions first (certain), then the predicted experts (slot s = m * nexp + k),
        #         chunk c of slot s; global index g = s * per_expert + c, spread over the NSPEC x TH threads
        STRIDE = cutlass.const_expr(NSPEC * TH)
        sc0, sc1 = sp.static_chunks
        NSTAT = sc0 + sc1
        for it in cutlass.range_constexpr((NSTAT + STRIDE - 1) // STRIDE):
            g = j * TH + tidx + it * STRIDE
            if g < Int32(NSTAT):
                if g < Int32(sc0):
                    bulk_prefetch_l2_addr(regions[8] + Int64(SPEC_PF_BYTES) * Int64(g), SPEC_PF_BYTES)
                else:
                    bulk_prefetch_l2_addr(regions[9] + Int64(SPEC_PF_BYTES) * Int64(g - sc0), SPEC_PF_BYTES)
        c0, c1, c2 = sp.chunks[0], sp.chunks[0] + sp.chunks[1], sp.chunks[0] + sp.chunks[1] + sp.chunks[2]
        PE = sp.per_expert
        TOTAL = min(M * sp.nexp * PE, sp.budget)
        pol = policy_evict_first()
        for it in cutlass.range_constexpr((TOTAL + STRIDE - 1) // STRIDE):
            g = j * TH + tidx + it * STRIDE
            if g < Int32(TOTAL):
                s = g // PE
                c = g - s * PE
                m = s // sp.nexp
                k = s - m * sp.nexp
                e64 = Int64(ssel[m * TOPK + k])
                a = regions[0] + e64 * regions[1] + Int64(SPEC_PF_BYTES) * Int64(c)
                if c >= Int32(c0):
                    a = regions[2] + e64 * regions[3] + Int64(SPEC_PF_BYTES) * Int64(c - c0)
                if c >= Int32(c1):
                    a = regions[4] + e64 * regions[5] + Int64(SPEC_PF_BYTES) * Int64(c - c1)
                if c >= Int32(c2):
                    a = regions[6] + e64 * regions[7] + Int64(SPEC_PF_BYTES) * Int64(c - c2)
                if cutlass.const_expr(sp.evict_first):
                    bulk_prefetch_l2_hint(a, SPEC_PF_BYTES, pol)
                else:
                    bulk_prefetch_l2_addr(a, SPEC_PF_BYTES)
        if tidx == 0:
            scnt[j] = xep                                  # this call counted (every spec CTA has passed the spin)


@dsl_user_op
def st_shared_cluster_f32(addr: Int32, v: Float32, *, loc=None, ip=None) -> None:
    """st.shared::cluster.f32 [addr], v: a store into a peer CTA's shared memory (addr: the mapped DSMEM address)."""
    llvm.inline_asm(None, [Int32(addr).ir_value(loc=loc, ip=ip), Float32(v).ir_value(loc=loc, ip=ip)],
                    "st.shared::cluster.f32 [$0], $1;", "r,f", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def ld_acquire_gpu_s32(ptr, *, loc=None, ip=None) -> Int32:
    return Int32(llvm.inline_asm(T.i32(), [_p(ptr, loc, ip)], "ld.acquire.gpu.global.s32 $0, [$1];", "=r,l",
                                 has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                                 loc=loc, ip=ip))


@dsl_user_op
def ld_relaxed_gpu_f32(ptr, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(T.f32(), [_p(ptr, loc, ip)], "ld.relaxed.gpu.global.f32 $0, [$1];", "=f,l",
                                   has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                                   loc=loc, ip=ip))


def sel_i32(c, a, b):
    return Int32(cutlass.select_(c, a, b))


def sel_f32(c, a, b):
    return Float32(cutlass.select_(c, a, b))


class SeamSplitKernel:
    """The `pushed` seam with a row split over C CTAs (a cluster when C > 1), 768 threads each.

    One 768-thread CTA per row polls 8 slots x 12 KB per pass (96 KB: bandwidth-bound at one SM's L2 rate, ~0.5 us
    per pass) and refills 96 KB of sentinels afterwards; here CTA c of row m covers columns [c * HID / C, (c + 1) *
    HID / C): thread t owns 16-byte chunk q = t // C of them and the slots [g * SPT, (g + 1) * SPT) of that chunk
    (g = t % C, SPT = W / C -- one slot per thread at C = 8), so a poll pass is 12 KB and every chunk's C lanes are
    consecutive lanes of one warp. Reduction: each lane sums its slots in slot order (f32), the C lanes of a chunk
    combine with xor shuffles (commutative at every level: every lane -- and every rank -- gets the same bits), lane
    g == 0 adds the residual, stores residual_out and later the normed chunk; the RMSNorm's sum of squares crosses
    the cluster through DSMEM (each CTA's partial into every peer's smem slot, barrier.cluster, fixed-order sum).
    own_local: the own partial comes from the producer's output after a griddepcontrol.wait placed behind the remote
    polls; resid_late additionally loads the residual there (seam B's residual is the previous seam's output, and a
    co-resident seam CTA could otherwise read it before that grid completed)."""

    def __init__(self, M: int, world: int, rank: int, split: int, *, pdl: bool = True, trig_late: bool = False,
                 nowait: bool = True, own_local: bool = True, resid_late: bool = False, sleep_ns: int = 32,
                 timing: bool = False, xmode: str = 'dsmem'):
        assert split in (1, 2, 4, 8) and world % split == 0
        # xmode: how the C CTAs of a row exchange their partial sums of squares -- 'dsmem' (a cluster launch, DSMEM
        # stores + barrier.cluster) or 'global' (no cluster: partials to a global scratch, a release-add on the row's
        # monotonic arrival counter whose target is C x this CTA's own call count, an acquire spin by thread 0)
        assert xmode in ('dsmem', 'global')
        self.xmode = xmode
        self.M, self.world, self.rank, self.C = M, world, rank, int(split)
        self.SPT = world // self.C
        self.threads = HID // VEC                    # 768: one (chunk, slot group) per thread
        self.NCH = self.threads // self.C            # chunks per CTA
        self.warps = self.threads // 32
        self.log2c = {1: 0, 2: 1, 4: 2, 8: 3}[self.C]
        self.pdl, self.trig_late, self.nowait = pdl, trig_late, nowait
        self.own_local, self.resid_late = bool(own_local), bool(resid_late)
        self.sleep_ns, self.timing = int(sleep_ns), timing

    @cute.jit
    def __call__(self, part: cute.Pointer, slots: cute.Pointer, resid: cute.Pointer, gamma: cute.Pointer,
                 out_res: cute.Pointer, out_norm: cute.Pointer, eps: Float32, dbg: cute.Pointer,
                 xcnt: cute.Pointer, xarr: cute.Pointer, xpart: cute.Pointer, stream: cuda.CUstream):
        if cutlass.const_expr(self.C > 1 and self.xmode == 'dsmem'):
            self.kernel(part, slots, resid, gamma, out_res, out_norm, eps, dbg, xcnt, xarr, xpart).launch(
                grid=[self.M * self.C, 1, 1], block=[self.threads, 1, 1], cluster=[self.C, 1, 1], stream=stream,
                use_pdl=self.pdl)
        else:
            self.kernel(part, slots, resid, gamma, out_res, out_norm, eps, dbg, xcnt, xarr, xpart).launch(
                grid=[self.M * self.C, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=self.pdl)

    @cute.kernel
    def kernel(self, part: cute.Pointer, slots: cute.Pointer, resid: cute.Pointer, gamma: cute.Pointer,
               out_res: cute.Pointer, out_norm: cute.Pointer, eps: Float32, dbg: cute.Pointer,
               xcnt: cute.Pointer, xarr: cute.Pointer, xpart: cute.Pointer):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red_buf = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), byte_alignment=16)
        part_buf = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        C = cutlass.const_expr(self.C)
        SPT = cutlass.const_expr(self.SPT)
        NCH = cutlass.const_expr(self.NCH)
        SLOT = cutlass.const_expr(MAXR * HID)
        DSMEM = cutlass.const_expr(C > 1 and self.xmode == 'dsmem')
        XGLOBAL = cutlass.const_expr(C > 1 and self.xmode == 'global')
        row = bidx >> self.log2c
        c = bidx & Int32(C - 1)
        xep = Int32(0)
        if cutlass.const_expr(XGLOBAL):
            xep = xcnt[bidx] + Int32(1)                # this call's number for this CTA (its own word, loaded early)
        if cutlass.const_expr(DSMEM):
            cute.arch.cluster_arrive_relaxed()        # (waited on before the first DSMEM store: every peer is running)
        q = tidx >> self.log2c
        g = tidx & Int32(C - 1)
        col = (c * NCH + q) * VEC
        off = row * HID + col
        owner = g == Int32(0)
        t0 = Int64(0)
        if cutlass.const_expr(self.timing):
            t0 = globaltimer()
        gw = ld_v4_u32(gamma + col)
        if cutlass.const_expr(self.pdl):
            if cutlass.const_expr(not self.nowait):
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(not self.trig_late):
                cute.arch.griddepcontrol_launch_dependents()
        rw = (Int32(0), Int32(0), Int32(0), Int32(0))
        if cutlass.const_expr(not self.resid_late):
            rw = ld_v4_u32(resid + off)
        # ---- poll this thread's slots of its chunk (the own slot is skipped in own_local mode)
        vals = cute.make_rmem_tensor((SPT * 4,), Int32)
        own_k = Int32(self.rank) - g * SPT
        pend = Int32(0)
        for k in cutlass.range_constexpr(SPT):
            live = Int32(1)
            if cutlass.const_expr(self.own_local):
                live = sel_i32(own_k == Int32(k), Int32(0), Int32(1))
            v = ld_v4_u32_relaxed_pred(slots + (g * SPT + k) * SLOT + off, live)
            bad = Int32(0)
            for j in cutlass.range_constexpr(4):
                vals[k * 4 + j] = v[j]
                bad = bad | word_has_sentinel(v[j])
            pend = pend | ((bad & live) << k)
        while pend != 0:
            nanosleep(self.sleep_ns)
            nv = []
            for k in cutlass.range_constexpr(SPT):
                nv.append(ld_v4_u32_relaxed_pred(slots + (g * SPT + k) * SLOT + off, (pend >> k) & 1))
            for k in cutlass.range_constexpr(SPT):
                pk = ((pend >> k) & 1) != Int32(0)
                cb = Int32(0)
                for j in cutlass.range_constexpr(4):
                    w = sel_i32(pk, nv[k][j], vals[k * 4 + j])
                    vals[k * 4 + j] = w
                    cb = cb | word_has_sentinel(w)
                pend = (pend & ~Int32(1 << k)) | (cb << k)
        t1 = Int64(0)
        if cutlass.const_expr(self.timing):
            t1 = globaltimer()
        if cutlass.const_expr(self.own_local):
            # the remote slots are complete: the producer grid's own output (and seam B's residual) behind the wait
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            pw = ld_v4_u32(part + off)
            if cutlass.const_expr(self.resid_late):
                rw = ld_v4_u32(resid + off)
            for k in cutlass.range_constexpr(SPT):
                mine = own_k == Int32(k)
                for j in cutlass.range_constexpr(4):
                    vals[k * 4 + j] = sel_i32(mine, sanitize_bf16x2(pw[j]), vals[k * 4 + j])
        elif cutlass.const_expr(self.resid_late):
            rw = ld_v4_u32(resid + off)
        # ---- this thread's slots in slot order, then the chunk's C lanes (xor butterfly)
        a = [Float32(0.0)] * VEC
        for k in cutlass.range_constexpr(SPT):
            for j in cutlass.range_constexpr(4):
                lo, hi = unpack_bf16x2(vals[k * 4 + j])
                a[2 * j] = a[2 * j] + lo
                a[2 * j + 1] = a[2 * j + 1] + hi
        for sh in (1, 2, 4):
            if cutlass.const_expr(sh < C):
                for j in cutlass.range_constexpr(VEC):
                    a[j] = a[j] + cute.arch.shuffle_sync_bfly(a[j], sh)
        acc = []
        words = []
        sumsq = Float32(0.0)
        for j in cutlass.range_constexpr(4):
            rl, rh = unpack_bf16x2(rw[j])
            al = a[2 * j] + rl
            ah = a[2 * j + 1] + rh
            acc.append(al)
            acc.append(ah)
            sumsq = sumsq + al * al + ah * ah
            words.append(pack_bf16x2(al, ah))
        if owner:
            st_v4_u32(out_res + off, words[0], words[1], words[2], words[3])
        sumsq = sel_f32(owner, sumsq, Float32(0.0))
        # ---- refill the slots this thread consumed (the own slot is never polled in own_local mode)
        for k in cutlass.range_constexpr(SPT):
            if cutlass.const_expr(self.own_local):
                if own_k != Int32(k):
                    st_v4_u32_relaxed(slots + (g * SPT + k) * SLOT + off,
                                      Int32(SENT32), Int32(SENT32), Int32(SENT32), Int32(SENT32))
            else:
                st_v4_u32_relaxed(slots + (g * SPT + k) * SLOT + off,
                                  Int32(SENT32), Int32(SENT32), Int32(SENT32), Int32(SENT32))
        t2 = Int64(0)
        if cutlass.const_expr(self.timing):
            t2 = globaltimer()
        total = block_sum(sumsq, red_buf, self.warps)
        if cutlass.const_expr(DSMEM):
            cute.arch.cluster_wait()                  # every peer CTA is running (the relaxed arrive at the top)
            if tidx == Int32(0):
                for p in cutlass.range_constexpr(C):
                    dsp = cute.arch.map_dsmem_ptr(part_buf.iterator + c, Int32(p))
                    st_shared_cluster_f32(Int32(dsp.toint()), total)
            cute.arch.cluster_arrive()                # release: the partial stores precede the arrive
            cute.arch.cluster_wait()                  # acquire: every CTA's partial has landed
            tot = Float32(0.0)
            for p in cutlass.range_constexpr(C):
                tot = tot + part_buf[p]
            total = tot
        if cutlass.const_expr(XGLOBAL):
            if tidx == Int32(0):
                xpart[row * C + c] = total
                red_release_gpu_add(xarr + row, Int32(1))     # the partial store precedes the release
                xdone = Int32(0)
                while xdone == 0:
                    if ld_acquire_gpu_s32(xarr + row) >= xep * C:
                        xdone = Int32(1)
                    else:
                        nanosleep(32)
            cute.arch.barrier()                       # thread 0's acquire orders every thread's loads below
            tot = Float32(0.0)
            for p in cutlass.range_constexpr(C):
                tot = tot + ld_relaxed_gpu_f32(xpart + (row * C + p))
            total = tot
        rstd = rsqrt_f32(total * Float32(1.0 / HID) + eps)
        if owner:
            nw = []
            for j in cutlass.range_constexpr(4):
                gl, gh = unpack_bf16x2(gw[j])
                nw.append(pack_bf16x2(acc[2 * j] * rstd * gl, acc[2 * j + 1] * rstd * gh))
            st_v4_u32(out_norm + off, nw[0], nw[1], nw[2], nw[3])
        if cutlass.const_expr(self.pdl and self.trig_late):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(XGLOBAL):
            if tidx == Int32(0):
                xcnt[bidx] = xep                      # this call counted (every CTA of the row has passed the spin)
        if cutlass.const_expr(self.timing):
            if c == Int32(0) and tidx == Int32(0):
                t3 = globaltimer()
                dbg[16 * row] = t0
                dbg[16 * row + 1] = t1
                dbg[16 * row + 2] = t2
                dbg[16 * row + 3] = t3


class GatherKernel:

    def __init__(self, M: int, width: int, c0: int, n_local: int, pdl: bool = True, pushed: bool = False):
        assert width % VEC == 0 and c0 % VEC == 0 and n_local % VEC == 0
        self.M, self.width, self.c0, self.n_local, self.pdl = M, width, c0, n_local, pdl
        # pushed (v2): the root GEMM's epilogue already multicast this rank's chunks (and wrote them sanitized into the
        # local `u`): only the remote chunks are polled; a griddepcontrol.wait at the END keeps this grid's completion
        # behind the root GEMM's (gemm_q2's wait then still implies the whole `u`)
        self.pushed = bool(pushed)
        self.chunks = width // VEC
        self.threads = ((self.chunks + 31) // 32) * 32

    @cute.jit
    def __call__(self, u: cute.Pointer, slots_mc: cute.Pointer, slots: cute.Pointer, stream: cuda.CUstream):
        self.kernel(u, slots_mc, slots).launch(grid=[self.M, 1, 1], block=[self.threads, 1, 1], stream=stream,
                                               use_pdl=self.pdl)

    @cute.kernel
    def kernel(self, u: cute.Pointer, slots_mc: cute.Pointer, slots: cute.Pointer):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
        CH0 = cutlass.const_expr(self.c0 // VEC)
        CH1 = cutlass.const_expr((self.c0 + self.n_local) // VEC)
        if tidx < Int32(self.chunks):
            off = bidx * self.width + tidx * VEC
            if (tidx >= Int32(CH0)) & (tidx < Int32(CH1)):
                if cutlass.const_expr(not self.pushed):
                    # this rank's chunk: the root GEMM's output must be complete
                    if cutlass.const_expr(self.pdl):
                        cute.arch.griddepcontrol_wait()
                    v = ld_v4_u32(u + off)
                    w0, w1, w2, w3 = (sanitize_bf16x2(v[0]), sanitize_bf16x2(v[1]), sanitize_bf16x2(v[2]), sanitize_bf16x2(v[3]))
                    multimem_st_v4(slots_mc + off, w0, w1, w2, w3)
                    st_v4_u32(u + off, w0, w1, w2, w3)
            else:
                v = ld_v4_u32_relaxed(slots + off)
                bad = word_has_sentinel(v[0]) | word_has_sentinel(v[1]) | word_has_sentinel(v[2]) | word_has_sentinel(v[3])
                while bad != 0:
                    nanosleep(32)
                    v = ld_v4_u32_relaxed(slots + off)
                    bad = word_has_sentinel(v[0]) | word_has_sentinel(v[1]) | word_has_sentinel(v[2]) | word_has_sentinel(v[3])
                st_v4_u32(u + off, v[0], v[1], v[2], v[3])
                st_v4_u32_relaxed(slots + off, Int32(SENT32), Int32(SENT32), Int32(SENT32), Int32(SENT32))
        if cutlass.const_expr(self.pushed and self.pdl):
            cute.arch.griddepcontrol_wait()


class GatherOp:
    """Host side of GatherKernel: one symmetric [MAXR, width] BF16 buffer (sentinel-filled, multicast-mapped)."""

    def __init__(self, group, device, width: int, c0: int, n_local: int, pushed: bool = False):
        self.width, self.c0, self.n_local, self.pushed = int(width), int(c0), int(n_local), bool(pushed)
        self.device = device
        self.buf = symm_mem.empty(MAXR * self.width, dtype=torch.bfloat16, device=device)
        self.buf.view(torch.int32).fill_(SENT32 - (1 << 32))
        self.h = symm_mem.rendezvous(self.buf, group)
        if self.h.multicast_ptr == 0:
            raise RuntimeError("symmetric memory without NVLS multicast support")
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        self.compiled = {}

    def __call__(self, u: torch.Tensor, M: int):
        assert M <= MAXR
        stream = cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        args = (_ptr(cutlass.BFloat16, u), _ptr(cutlass.BFloat16, self.h.multicast_ptr), _ptr(cutlass.BFloat16, self.buf), stream)
        fn = self.compiled.get(M)
        if fn is None:
            fn = cute.compile(GatherKernel(M, self.width, self.c0, self.n_local, pushed=self.pushed), *args)
            self.compiled[M] = fn
        fn(*args)

    @property
    def mc_base(self) -> int:
        """The multicast byte base of the gather buffer (row m, column c at mc_base + 2 * (m * width + c))."""
        return self.h.multicast_ptr

    @property
    def local_base(self) -> int:
        return self.buf.data_ptr()

    def view(self, M: int) -> torch.Tensor:
        """The first M rows of the local gather buffer as a flat [M * width] BF16 tensor (gemm_q2's `u` in v3)."""
        return self.buf[: M * self.width]


# ----------------------------------------------------------------------------- host side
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
        # the LOCAL own copies (own_buf mode): [MAXR, HID] per seam, sentinel-filled, written by this rank's producer
        # with plain stores beside its multicast push
        self.own = {}
        for name in names:
            o = torch.empty(MAXR * HID, dtype=torch.bfloat16, device=device)
            o.view(torch.int32).fill_(SENT32 - (1 << 32))
            self.own[name] = o
        torch.cuda.synchronize(device)
        dist.barrier(group=group)           # every rank's buffers exist and hold the sentinel before any push

    def push_base(self, name: str) -> int:
        """The MULTICAST byte address of this rank's slot in the `name` buffer: a producer kernel pushes element
        (row m, column h) of its partial with a multimem store at push_base + 2 * (m * HID + h)."""
        return self.slots_h[name].multicast_ptr + 2 * self.rank * MAXR * HID

    def push_local_base(self, name: str) -> int:
        """The LOCAL byte address of this rank's own-copy buffer of seam `name` (same element offsets as push_base)."""
        return self.own[name].data_ptr()


class SeamOp:
    """One compiled seam kernel per (buffer, M, options)."""

    def __init__(self, buffers: SeamBuffers, pdl: bool = True, trig_late: bool = True, timing: bool = False):
        self.b = buffers
        self.pdl, self.trig_late, self.timing = pdl, trig_late, timing
        self.min_blocks = 0                       # per-call default for the register cap (see SeamKernel)
        self.compiled = {}
        # the timing stamps (diagnostic builds) or a never-dereferenced dummy; the same for the optional pointers
        self.dbg = torch.zeros(16 * MAXR, dtype=torch.int64, device=buffers.device)
        self.dbgs = {}                            # timing builds: one stamp buffer per seam name (else both share dbg)
        self.dummy = torch.zeros(16, dtype=torch.int32, device=buffers.device)
        self.xscratch = {}                        # SeamSplitKernel 'global' exchange scratch per seam name
        self.spec_bufs = {}                       # speculative prefetch: (scores [MAXR, NE] f32, counters) per seam name

    def stamps(self, name: str) -> torch.Tensor:
        """Timing builds: seam `name`'s own stamp buffer [16 * MAXR] Int64 (see SeamKernel `timing`)."""
        if name not in self.dbgs:
            self.dbgs[name] = torch.zeros(16 * MAXR, dtype=torch.int64, device=self.b.device)
        return self.dbgs[name]

    def __call__(self, name: str, M: int, partial: torch.Tensor, residual: torch.Tensor, gamma: torch.Tensor,
                 eps: float, out_res: torch.Tensor | None = None, out_norm: torch.Tensor | None = None,
                 epoch: torch.Tensor | None = None, prefetch: tuple = (), npf: int = 0, pushed: bool = False,
                 trig_late: bool | None = None, nowait: bool = False, min_blocks: int | None = None,
                 threads: int = THREADS, seq: bool = False, light: int = 0, sleep_ns: int = 32,
                 ready: torch.Tensor | None = None, reset_ready: torch.Tensor | None = None, own_local: bool = False,
                 split: int = 0, resid_late: bool = False, xmode: str = 'dsmem', spec=None, own_buf: bool = False,
                 pin: tuple = (), pin_mode: int = 1, pin_wait: bool = False, refill: tuple = ()):
        b = self.b
        if split > 0:
            assert pushed and not prefetch and epoch is None and ready is None and reset_ready is None
            dev = residual.device
            if out_res is None:
                out_res = torch.empty(M, HID, dtype=torch.bfloat16, device=dev)
            if out_norm is None:
                out_norm = torch.empty(M, HID, dtype=torch.bfloat16, device=dev)
            tl = self.trig_late if trig_late is None else bool(trig_late)
            stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
            if name not in self.xscratch:
                # the 'global' exchange's scratch of this seam: per-CTA call counters, per-row arrival counters, partials
                self.xscratch[name] = (torch.zeros(MAXR * 8, dtype=torch.int32, device=dev),
                                       torch.zeros(MAXR, dtype=torch.int32, device=dev),
                                       torch.zeros(MAXR * 8, dtype=torch.float32, device=dev))
            xcnt, xarr, xpart = self.xscratch[name]
            args = (_ptr(cutlass.BFloat16, partial if own_local else self.dummy), _ptr(cutlass.BFloat16, b.slots[name]),
                    _ptr(cutlass.BFloat16, residual), _ptr(cutlass.BFloat16, gamma),
                    _ptr(cutlass.BFloat16, out_res), _ptr(cutlass.BFloat16, out_norm), Float32(eps),
                    _ptr(Int64, self.dbg, 8), _ptr(Int32, xcnt, 4), _ptr(Int32, xarr, 4), _ptr(Float32, xpart, 4), stream)
            key = ('split', name, M, int(split), tl, nowait, sleep_ns, own_local, resid_late, xmode)
            fn = self.compiled.get(key)
            if fn is None:
                fn = cute.compile(SeamSplitKernel(M, b.world, b.rank, int(split), pdl=self.pdl, trig_late=tl, nowait=nowait,
                                                  own_local=own_local, resid_late=resid_late, sleep_ns=sleep_ns,
                                                  timing=self.timing, xmode=xmode), *args)
                self.compiled[key] = fn
            fn(*args)
            return out_norm, out_res
        assert sum(x is not None for x in (epoch, ready, reset_ready)) <= 1
        if ready is not None:
            epoch = ready
        if reset_ready is not None:
            epoch = reset_ready
        if own_buf:
            assert pushed and own_local
            partial = b.own[name]                      # the own row is polled from the local own-copy buffer
        if own_local:
            assert pushed and partial is not None
        if pushed and not own_local:
            partial = self.dummy
        dev = residual.device
        if out_res is None:
            out_res = torch.empty(M, HID, dtype=torch.bfloat16, device=dev)
        if out_norm is None:
            out_norm = torch.empty(M, HID, dtype=torch.bfloat16, device=dev)
        assert len(prefetch) <= NPF_REGIONS and len(pin) <= NPF_REGIONS and not (prefetch and pin)
        if pin:
            prefetch = tuple(pin)                              # the npf CTAs pin these regions (evict_last)
        regions = list(prefetch) + [None] * (NPF_REGIONS - len(prefetch))
        pf_ptrs = [_ptr(Int8, t if t is not None else self.dummy) for t in regions]
        pf_sizes = [Int32(t.numel() * t.element_size() if t is not None else 0) for t in regions]
        stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        # spec: (SpecCfg, router_w, router_bias, regions Int64[10]) -- the speculative-prefetch CTAs' inputs
        if spec is not None:
            cfg, rw_t, bias_t, regions_t = spec
            if name not in self.spec_bufs:
                self.spec_bufs[name] = (torch.zeros(MAXR * NE, dtype=torch.float32, device=dev),
                                        torch.zeros(cfg.nspec + 16, dtype=torch.int32, device=dev))
            scores_t, scnt_t = self.spec_bufs[name]
            spec_args = (_ptr(cutlass.BFloat16, rw_t), _ptr(Float32, bias_t, 4), _ptr(Float32, scores_t, 4),
                         _ptr(Int32, scnt_t, 4), _ptr(Int64, regions_t, 8))
            cfg_key = cfg.key()
        else:
            cfg = None
            spec_args = (_ptr(cutlass.BFloat16, self.dummy), _ptr(Float32, self.dummy, 4), _ptr(Float32, self.dummy, 4),
                         _ptr(Int32, self.dummy, 4), _ptr(Int64, self.dummy, 8))
            cfg_key = None
        args = (
            _ptr(cutlass.BFloat16, partial),
            _ptr(cutlass.BFloat16, b.slots_h[name].multicast_ptr),
            _ptr(cutlass.BFloat16, b.slots[name]),
            _ptr(cutlass.BFloat16, residual), _ptr(cutlass.BFloat16, gamma),
            _ptr(cutlass.BFloat16, out_res), _ptr(cutlass.BFloat16, out_norm),
            Float32(eps), _ptr(Int32, epoch if epoch is not None else self.dummy, 4),
            *pf_ptrs, *pf_sizes,
            _ptr(Int64, self.stamps(name) if self.timing else self.dbg, 8), *spec_args,
            _ptr(cutlass.BFloat16, refill[0] if refill else self.dummy), stream,
        )
        refill_cfg = (int(refill[2]), int(refill[1])) if refill else ()     # (rows, width)
        tl = self.trig_late if trig_late is None else bool(trig_late)
        mb = self.min_blocks if min_blocks is None else int(min_blocks)
        assert not nowait or pushed, 'nowait: only a pushed seam has no producer output to wait for'
        key = (name, M, npf if prefetch else 0, epoch is not None, pushed, tl, nowait, mb, threads, seq, light, sleep_ns,
               ready is not None, reset_ready is not None, own_local, cfg_key, own_buf, resid_late and own_buf,
               int(pin_mode) if pin else 0, bool(pin_wait), refill_cfg)
        fn = self.compiled.get(key)
        if fn is None:
            fn = cute.compile(SeamKernel(M, b.world, b.rank, pdl=self.pdl, npf=npf if prefetch else 0,
                                         bump_epoch=epoch is not None and ready is None and reset_ready is None,
                                         pushed=pushed, trig_late=tl, nowait=nowait, min_blocks=mb, threads=threads,
                                         seq=seq, light=light, sleep_ns=sleep_ns, ready=ready is not None,
                                         reset_ready=reset_ready is not None, own_local=own_local,
                                         timing=self.timing, spec=cfg, own_buf=own_buf,
                                         resid_late=resid_late and own_buf, pin=int(pin_mode) if pin else 0,
                                         pin_wait=pin_wait, refill=refill_cfg), *args)
            self.compiled[key] = fn
        fn(*args)
        return out_norm, out_res
