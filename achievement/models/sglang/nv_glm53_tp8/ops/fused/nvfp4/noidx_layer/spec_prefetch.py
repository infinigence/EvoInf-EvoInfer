"""Speculative expert prefetch: predict the MoE's routed experts from the residual stream and pull their NVFP4
weights into L2 while the attention block runs.

    SpecRouter(M, world...)  one launch of M x 8 CTAs on a side stream, forked at the top of the layer iteration:
      CTA (m, g): x = bf16(RMSNorm(residual[m]) * norm_post)  (the MoE input WITHOUT this layer's attention: the
                  attention's contribution to the residual stream is small at layer 40, so the router's top-8 on it
                  mostly matches the real one -- a prefetch hint, never a result);
                  logits of experts 32 g .. 32 g + 31 (one warp per 4 experts, 16-byte weight loads, warp reduce),
                  score = sigmoid(logit) + bias -> scores[m, e]; release-increment the row's counter;
      the CTA that completes the row (counter == 8) takes the top-8 of the 256 scores, re-arms the counter and issues
      cp.async.bulk.prefetch.L2 over the 8 experts' w13 / w13_scale / w2 / w2_scale (2.6 MB per expert, 4 KB per
      instruction, spread over its 256 threads).
The MoE kernel's TMA loads of those experts then hit L2 instead of HBM. Outputs are unaffected by the prediction.
"""
from __future__ import annotations

import torch

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
from cutlass import Boolean, Float32, Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr

HID = 6144
NE = 256
TOPK = 8
GROUPS = 8                                # CTAs per row: 32 experts each
EPG = NE // GROUPS                        # experts per CTA
THREADS = 256
WARPS = THREADS // 32
EPW = EPG // WARPS                        # experts per warp (4)
PF_BYTES = 4096


def _p(ptr, loc, ip):
    return ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr


@dsl_user_op
def ld_v4_u32(ptr, *, loc=None, ip=None):
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]), [_p(ptr, loc, ip)],
                          "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_v4_u32_relaxed(ptr, *, loc=None, ip=None):
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]), [_p(ptr, loc, ip)],
                          "ld.relaxed.gpu.global.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def unpack_bf16x2(u: Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(llvm.StructType.get_literal([T.f32(), T.f32()]), [Int32(u).ir_value(loc=loc, ip=ip)],
                          "{\n.reg .b32 t;\nshl.b32 t, $2, 16;\nmov.b32 $0, t;\nand.b32 t, $2, 0xffff0000;\nmov.b32 $1, t;\n}",
                          "=f,=f,r", has_side_effects=False, is_align_stack=False,
                          asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return (Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)))


@dsl_user_op
def pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(llvm.inline_asm(T.i32(), [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
                                 "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", has_side_effects=False,
                                 is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def bulk_prefetch_l2(addr: Int64, nbytes: int, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [Int64(addr).ir_value(loc=loc, ip=ip)], f"cp.async.bulk.prefetch.L2.global [$0], {nbytes};", "l",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def fence_acq_rel_gpu(*, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [], "fence.acq_rel.gpu;", "", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def atom_add_acq_rel(ptr, v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(llvm.inline_asm(T.i32(), [_p(ptr, loc, ip), Int32(v).ir_value(loc=loc, ip=ip)],
                                 "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;", "=r,l,r", has_side_effects=True,
                                 is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def ld_f32_relaxed(ptr, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(T.f32(), [_p(ptr, loc, ip)], "ld.relaxed.gpu.global.f32 $0, [$1];", "=f,l",
                                   has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def exp_approx(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip)],
                                   "{\n.reg .f32 t;\nmul.f32 t, $1, 0f3FB8AA3B;\nex2.approx.ftz.f32 $0, t;\n}", "=f,f",
                                   has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def rsqrt_f32(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip)], "rsqrt.approx.f32 $0, $1;", "=f,f",
                                   has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


class SpecRouter:
    """See the module docstring. regions: (w13, w13_scale, w2, w2_scale) byte addresses + per-expert byte strides."""

    def __init__(self, M: int, eps: float, nexp_cap: int):
        self.M, self.eps = M, float(eps)
        self.nexp_cap = int(nexp_cap)                      # at most this many experts prefetched per row (<= TOPK)
        assert 1 <= self.nexp_cap <= TOPK

    @cute.jit
    def __call__(self, resid: cute.Pointer, gamma: cute.Pointer, rw: cute.Pointer, bias: cute.Pointer,
                 scores: cute.Pointer, counter: cute.Pointer, sel_out: cute.Pointer, stream: cuda.CUstream):
        self.kernel(resid, gamma, rw, bias, scores, counter, sel_out).launch(
            grid=[self.M * GROUPS, 1, 1], block=[THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, resid: cute.Pointer, gamma: cute.Pointer, rw: cute.Pointer, bias: cute.Pointer,
               scores: cute.Pointer, counter: cute.Pointer, sel_out: cute.Pointer):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        m = bidx // GROUPS
        g = bidx - m * GROUPS
        smem = cutlass.utils.SmemAllocator()
        sx = smem.allocate_tensor(Int32, cute.make_layout((HID // 2,)), byte_alignment=16)     # x as bf16x2 words
        sred = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), byte_alignment=16)
        ssc = smem.allocate_tensor(Float32, cute.make_layout((NE,)), byte_alignment=16)
        # ---- x = bf16(residual * rsqrt(mean(residual^2) + eps) * gamma): thread t owns chunks t, t + 256, t + 512
        CH = HID // 8 // THREADS                            # 3 chunks of 8 per thread
        rv = [ld_v4_u32(resid + (m * HID + (c * THREADS + tidx) * 8)) for c in range(CH)]
        gv = [ld_v4_u32(gamma + ((c * THREADS + tidx) * 8)) for c in range(CH)]
        ss = Float32(0.0)
        for c in cutlass.range_constexpr(CH):
            for j in cutlass.range_constexpr(4):
                lo, hi = unpack_bf16x2(rv[c][j])
                ss = ss + lo * lo + hi * hi
        import operator
        wsum = cute.arch.warp_reduction(ss, operator.add)
        if lane == 0:
            sred[warp] = wsum
        cute.arch.barrier()
        tot = Float32(0.0)
        for w in cutlass.range_constexpr(WARPS):
            tot = tot + sred[w]
        rstd = rsqrt_f32(tot * Float32(1.0 / HID) + Float32(self.eps))
        for c in cutlass.range_constexpr(CH):
            for j in cutlass.range_constexpr(4):
                lo, hi = unpack_bf16x2(rv[c][j])
                gl, gh = unpack_bf16x2(gv[c][j])
                sx[(c * THREADS + tidx) * 4 + j] = pack_bf16x2(lo * rstd * gl, hi * rstd * gh)
        cute.arch.barrier()
        # ---- logits of this warp's experts: lane l covers elements l * 8 + 256 i (i < 24): 16-byte loads, coalesced
        NI = HID // 256                                     # 24 sixteen-byte loads per lane per expert
        for k in cutlass.range_constexpr(EPW):
            e = g * EPG + warp * EPW + k
            wvs = [ld_v4_u32(rw + (e * HID + i * 256 + lane * 8)) for i in range(NI)]
            acc = Float32(0.0)
            for i in cutlass.range_constexpr(NI):
                for j in cutlass.range_constexpr(4):
                    xw = sx[(i * 256 + lane * 8) // 2 + j]
                    xl, xh = unpack_bf16x2(xw)
                    wl, wh = unpack_bf16x2(wvs[i][j])
                    acc = acc + xl * wl + xh * wh
            tot_e = cute.arch.warp_reduction(acc, operator.add)
            if lane == 0:
                sig = Float32(1.0) / (Float32(1.0) + exp_approx(-tot_e))
                scores[m * NE + e] = sig + bias[e]
        # ---- publish; the CTA completing the row does the top-k and the prefetches
        cute.arch.barrier()
        last = Int32(0)
        if tidx == 0:
            fence_acq_rel_gpu()
            old = atom_add_acq_rel(counter + m, Int32(1))
            if old == Int32(GROUPS - 1):
                last = Int32(1)
                counter[m] = Int32(0)                       # re-armed for the next call (every CTA of the row has arrived)
        cute.arch.barrier()
        if tidx == 0:
            sred[0] = Float32(last)
        cute.arch.barrier()
        if sred[0] != Float32(0.0):
            if tidx < NE:
                ssc[tidx] = ld_f32_relaxed(scores + (m * NE + tidx))
            cute.arch.barrier()
            # top-k by warp 0: lane l holds experts l + 32 j; k rounds of (max, lowest index among equals)
            sel = cute.make_rmem_tensor((TOPK,), Int32)
            for kk in cutlass.range_constexpr(TOPK):
                sel[kk] = Int32(-1)
            if warp == 0:
                vals = cute.make_rmem_tensor((NE // 32,), Float32)
                for j in cutlass.range_constexpr(NE // 32):
                    vals[j] = ssc[lane + 32 * j]
                for kk in cutlass.range_constexpr(self.nexp_cap):
                    best = Float32(-1.0e30)
                    besti = Int32(0)
                    for j in cutlass.range_constexpr(NE // 32):
                        if vals[j] > best:
                            best = vals[j]
                            besti = Int32(lane + 32 * j)
                    gmax = cute.arch.warp_reduction(best, lambda a, b: cutlass.max(a, b))
                    cand = Int32(NE) if best != gmax else besti
                    gidx = cute.arch.warp_reduction(cand, lambda a, b: cutlass.min(a, b))
                    sel[kk] = gidx
                    for j in cutlass.range_constexpr(NE // 32):
                        if Int32(lane + 32 * j) == gidx:
                            vals[j] = Float32(-1.0e30)
                if lane < Int32(self.nexp_cap):
                    ssc[lane] = Float32(0.0)
                    for kk in cutlass.range_constexpr(self.nexp_cap):
                        if lane == kk:
                            ssc[lane] = Float32(sel[kk])
            cute.arch.barrier()
            # publish the row's experts for the fetch kernel (SpecFetch, next on the side stream): sel[m, kk]
            if tidx < Int32(self.nexp_cap):
                sel_out[m * TOPK + tidx] = Int32(ssc[tidx])


FETCH_CTAS = 16
CHUNKS_PER_EXPERT = None                  # set from the region strides at construction (SpecPrefetch)


class SpecFetch:
    """The prefetch itself, spread over FETCH_CTAS CTAs (one SM's TMA unit streams bulk prefetches at only a few hundred
    GB/s: a single CTA prefetching 21 MB took 65 us). Global chunk id gid = b * 256 + t + i * FETCH_CTAS * 256 maps to
    (row, expert slot, region, 4 KB chunk) through the per-expert chunk counts of the 4 regions."""

    def __init__(self, M: int, nexp: int, chunks: tuple):
        self.M, self.nexp = M, int(nexp)
        self.chunks = tuple(int(c) for c in chunks)       # 4 KB chunks per expert of w13, w13_scale, w2, w2_scale
        self.per_expert = sum(self.chunks)
        self.total = self.M * self.nexp * self.per_expert

    @cute.jit
    def __call__(self, sel: cute.Pointer, regions: cute.Pointer, stream: cuda.CUstream):
        self.kernel(sel, regions).launch(grid=[FETCH_CTAS, 1, 1], block=[THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, sel: cute.Pointer, regions: cute.Pointer):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        STRIDE = FETCH_CTAS * THREADS
        NIT = (self.total + STRIDE - 1) // STRIDE
        c0, c1, c2 = self.chunks[0], self.chunks[0] + self.chunks[1], self.chunks[0] + self.chunks[1] + self.chunks[2]
        for i in cutlass.range_constexpr(NIT):
            gid = bidx * THREADS + tidx + i * STRIDE
            if gid < Int32(self.total):
                slot = gid // self.per_expert                  # (row, expert slot) flattened: m * nexp + k
                c = gid - slot * self.per_expert
                m = slot // self.nexp
                k = slot - m * self.nexp
                e = sel[m * TOPK + k]
                if e >= 0:
                    e64 = Int64(e)
                    if c < Int32(c0):
                        bulk_prefetch_l2(regions[0] + e64 * regions[1] + Int64(PF_BYTES) * Int64(c), PF_BYTES)
                    elif c < Int32(c1):
                        bulk_prefetch_l2(regions[2] + e64 * regions[3] + Int64(PF_BYTES) * Int64(c - c0), PF_BYTES)
                    elif c < Int32(c2):
                        bulk_prefetch_l2(regions[4] + e64 * regions[5] + Int64(PF_BYTES) * Int64(c - c1), PF_BYTES)
                    else:
                        bulk_prefetch_l2(regions[6] + e64 * regions[7] + Int64(PF_BYTES) * Int64(c - c2), PF_BYTES)


class SpecPrefetch:
    """Host side: the side stream, its fork / join events and the per-M compiled kernels."""

    def __init__(self, mlp, norm_post, eps, device, nexp_cap=TOPK, max_m=16):
        self.mlp, self.gamma, self.eps, self.device = mlp, norm_post, float(eps), device
        self.nexp_cap = int(nexp_cap)
        self.scores = torch.zeros(max_m * NE, dtype=torch.float32, device=device)
        self.counter = torch.zeros(max_m, dtype=torch.int32, device=device)
        self.sel = torch.full((max_m * TOPK,), -1, dtype=torch.int32, device=device)
        regs, chunks = [], []
        for t in (mlp.w13, mlp.w13_scale, mlp.w2, mlp.w2_scale):
            assert t.is_contiguous() and t.shape[0] == NE
            stride = t.numel() * t.element_size() // NE
            assert stride % PF_BYTES == 0, stride
            regs += [t.data_ptr(), stride]
            chunks.append(stride // PF_BYTES)
        self.regions = torch.tensor(regs, dtype=torch.int64, device=device)
        self.chunks = tuple(chunks)
        # the lowest priority (a large positive number maps to the lowest allowed): the attention chain's CTAs win every
        # SM both kernels are pending for
        self.stream = torch.cuda.Stream(device=device, priority=1000)
        self.fork = torch.cuda.Event()
        self.join = torch.cuda.Event()
        self.compiled = {}

    def launch(self, residual: torch.Tensor):
        """Fork the side stream off the current stream and launch the router + prefetch there; returns the join event
        the caller waits on before the end of the iteration (graph edges, not launches)."""
        M = residual.shape[0]
        cur = torch.cuda.current_stream(self.device)
        self.fork.record(cur)
        self.stream.wait_event(self.fork)
        with torch.cuda.stream(self.stream):
            stream = cuda.CUstream(self.stream.cuda_stream)
            args = (make_ptr(cutlass.BFloat16, residual.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(cutlass.BFloat16, self.gamma.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(cutlass.BFloat16, self.mlp.router_w.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(Float32, self.mlp.router_bias.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Float32, self.scores.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(Int32, self.counter.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Int32, self.sel.data_ptr(), cute.AddressSpace.gmem, assumed_align=4), stream)
            fargs = (make_ptr(Int32, self.sel.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                     make_ptr(Int64, self.regions.data_ptr(), cute.AddressSpace.gmem, assumed_align=8), stream)
            fns = self.compiled.get(M)
            if fns is None:
                fns = (cute.compile(SpecRouter(M, self.eps, self.nexp_cap), *args),
                       cute.compile(SpecFetch(M, self.nexp_cap, self.chunks), *fargs))
                self.compiled[M] = fns
            fns[0](*args)
            fns[1](*fargs)
            self.join.record(self.stream)
        return self.join
