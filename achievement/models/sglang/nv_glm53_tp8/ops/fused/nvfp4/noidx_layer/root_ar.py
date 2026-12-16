"""The attention's replicated q_a | kv_a root projection as ONE kernel: a K split over the ranks fused with its
all-reduce (solution, v2).

    u[m, :] = sum_r  pre[m, K_r] @ W[:, K_r]^T          K_r = this rank's 768-wide slice of the 6144 hidden columns

Every rank multiplies only its K slice (4 MB of the 32 MB weight, re-laid out fragment-major at setup) for all 2624
output columns, multicasts its FP32 partial tile into slot `rank` of every rank's symmetric slot buffer straight from
the epilogue, polls the other ranks' slots of the same tile, sums the eight partials in rank order (bitwise identical
on every rank) and writes the BF16 tile of `u`. Replaces the qkv N-split's UMMA split-K GEMM (whose combine is an L2
round trip at its very end) + the gather kernel's grid-completion wait, push and poll: one dependent hop instead of
three.

Kernel (n_out / (8 NT) CTAs x 128 NT threads; CTA j = output columns 8 NT j .. + 8 NT - 1; NT = 2: 164 CTAs x 256,
NT = 4: 82 x 512): warp w takes n-tile w % NT (8 columns) over K quarter w // NT (192 k = 6 chunks of 32) with mma.sync
m16n8k16 (BF16 in, FP32 accumulate; rows = the M <= 16 decode rows, columns = output columns), the moe_nvfp4 router's
16-byte k permutation on both operands. The weight fragments are loaded BEFORE the PDL wait (they depend on nothing),
optionally with an L2 evict_last hint (`evl`: the 4 MB per layer then stay L2-resident across calls, so the loads are
L2 hits even when the CTAs land late -- e.g. behind the M >= 5 MoE's register file), the `pre` fragments after it.
The four K quarters are summed through shared memory in a fixed order; thread (row, 4-column group) pushes, polls,
sums and stores.
Slot protocol: FP32 words 0xFFFFFFFF ("not written": a NaN finite sums never produce) fill the buffer once at setup;
every consumed remote word is refilled. Reuse across calls is safe for the seams' reason: rank s writes my slot s at
call k+1 only after its seam B of call k, which needs my MoE push of call k, issued after this kernel of call k
completed (the stream's PDL chain: every later kernel of the call waits on its predecessor's completion).
"""
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
from cutlass import Float32, Int32
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from .allreduce_norm import (_ptr, bulk_prefetch_l2_addr, globaltimer, ld_v4_u32, ld_v4_u32_hint, ld_v4_u32_relaxed,
                            ld_v4_u32_relaxed_pred, multimem_st_v4, nanosleep, pack_bf16x2, policy_evict_last,
                            st_v4_u32_relaxed)

MAXR = 16                                  # rows a slot holds (M <= 9 in the engine; the mma tile is 16 rows)
KQ = 4                                     # K quarters per CTA (warp // NT)
CHUNK = 32                                 # k per chunk (two k16 mma steps)
SENT = -1                                  # 0xFFFFFFFF as a signed Int32


def _p(ptr, loc, ip):
    return ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr


@dsl_user_op
def mma_bf16_16816(a0: Int32, a1: Int32, a2: Int32, a3: Int32, b0: Int32, b1: Int32,
                   c0: Float32, c1: Float32, c2: Float32, c3: Float32, *, loc=None, ip=None):
    """mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (fragments as moe_nvfp4.mma_bf16_16816)."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
                          [Int32(a0).ir_value(loc=loc, ip=ip), Int32(a1).ir_value(loc=loc, ip=ip),
                           Int32(a2).ir_value(loc=loc, ip=ip), Int32(a3).ir_value(loc=loc, ip=ip),
                           Int32(b0).ir_value(loc=loc, ip=ip), Int32(b1).ir_value(loc=loc, ip=ip),
                           Float32(c0).ir_value(loc=loc, ip=ip), Float32(c1).ir_value(loc=loc, ip=ip),
                           Float32(c2).ir_value(loc=loc, ip=ip), Float32(c3).ir_value(loc=loc, ip=ip)],
                          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, "
                          "{$8, $9}, {$10, $11, $12, $13};",
                          "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f", has_side_effects=False, is_align_stack=False,
                          asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return [Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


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


@dsl_user_op
def st_v2_u32(ptr, a: Int32, b: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [_p(ptr, loc, ip), Int32(a).ir_value(loc=loc, ip=ip), Int32(b).ir_value(loc=loc, ip=ip)],
                    "st.global.v2.u32 [$0], {$1, $2};", "l,r,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def unsentinel(w: Int32, *, loc=None, ip=None) -> Int32:
    """0xFFFFFFFF -> 0x7FFFFFFF (a pushed word never equals the sentinel; finite sums never hit this)."""
    return Int32(llvm.inline_asm(T.i32(), [Int32(w).ir_value(loc=loc, ip=ip)],
                                 "{\n.reg .pred p;\nsetp.eq.u32 p, $1, 0xffffffff;\nselp.b32 $0, 0x7fffffff, $1, p;\n}",
                                 "=r,r", has_side_effects=False, is_align_stack=False,
                                 asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def has_sent4(a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> Int32:
    """1 if any of the four words is the sentinel 0xFFFFFFFF."""
    return Int32(llvm.inline_asm(
        T.i32(), [Int32(a).ir_value(loc=loc, ip=ip), Int32(b).ir_value(loc=loc, ip=ip),
                  Int32(c).ir_value(loc=loc, ip=ip), Int32(d).ir_value(loc=loc, ip=ip)],
        "{\n.reg .b32 t;\nand.b32 t, $1, $2;\nand.b32 t, t, $3;\nand.b32 t, t, $4;\n"
        ".reg .pred p, q, r, s;\nsetp.eq.u32 p, $1, 0xffffffff;\nsetp.eq.u32 q, $2, 0xffffffff;\n"
        "setp.eq.u32 r, $3, 0xffffffff;\nsetp.eq.u32 s, $4, 0xffffffff;\nor.pred p, p, q;\nor.pred r, r, s;\n"
        "or.pred p, p, r;\nselp.u32 $0, 1, 0, p;\n}",
        "=r,r,r,r,r", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


class RootARKernel:
    """See the module docstring. R: the real rows of `pre`; MP: the rows of `u` (the padded single-row attention plan
    wants MP > R rows, the padding rows zero); hid / n_out: 6144 / 2624; world / rank."""

    def __init__(self, R: int, MP: int, hid: int, n_out: int, world: int, rank: int, sleep_ns: int = 32,
                 nt: int = 2, evl: bool = False, timing: bool = False, npf: int = 0, pf_chunk: int = 32768):
        self.timing = bool(timing)                  # diagnostic: per-CTA %globaltimer stamps into `dbg` [ncta, 8]
        # npf: L2 bulk prefetch regions (byte address, bytes: a multiple of pf_chunk) in `pf` -- the call's later
        # weights (the attention's q_b / o_proj blobs), issued by lane 0 of every warp right after its weight loads
        self.npf, self.pf_chunk = int(npf), int(pf_chunk)
        self.nt = int(nt)
        self.cn = 8 * self.nt                       # output columns per CTA
        assert 1 <= R <= MP <= MAXR and n_out % self.cn == 0 and hid % world == 0
        self.R, self.MP, self.hid, self.n_out, self.world, self.rank = R, MP, hid, n_out, world, rank
        self.ks = hid // world
        assert self.ks % (KQ * CHUNK) == 0
        self.nch = self.ks // (KQ * CHUNK)          # chunks per warp (6 at TP8)
        self.ncta = n_out // self.cn
        self.warps = KQ * self.nt
        self.sleep_ns = int(sleep_ns)
        self.evl = bool(evl)

    @cute.jit
    def __call__(self, x: cute.Pointer, wf: cute.Pointer, slots_mc: cute.Pointer, slots: cute.Pointer,
                 u: cute.Pointer, dbg: cute.Pointer, pf: cute.Pointer, stream: cuda.CUstream):
        self.kernel(x, wf, slots_mc, slots, u, dbg, pf).launch(grid=[self.ncta, 1, 1], block=[self.warps * 32, 1, 1],
                                                               stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, x: cute.Pointer, wf: cute.Pointer, slots_mc: cute.Pointer, slots: cute.Pointer, u: cute.Pointer,
               dbg: cute.Pointer, pf: cute.Pointer):
        R = cutlass.const_expr(self.R)
        MP = cutlass.const_expr(self.MP)
        NCH = cutlass.const_expr(self.nch)
        NOUT = cutlass.const_expr(self.n_out)
        HID = cutlass.const_expr(self.hid)
        W = cutlass.const_expr(self.world)
        RANK = cutlass.const_expr(self.rank)
        SLOT = cutlass.const_expr(MAXR * self.n_out)        # words between two ranks' slots
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        rr = lane >> 2
        rq = lane & 3
        NT = cutlass.const_expr(self.nt)
        WARPS = cutlass.const_expr(self.warps)
        TIM = cutlass.const_expr(self.timing)
        t0 = cutlass.Int64(0)
        if cutlass.const_expr(TIM):
            t0 = globaltimer()
        smem = cutlass.utils.SmemAllocator()
        s_red = smem.allocate_tensor(Float32, cute.make_layout((WARPS * MAXR * 8,)), byte_alignment=16)
        # the dependent (the attention's next kernel) may launch once every CTA of this grid is resident
        cute.arch.griddepcontrol_launch_dependents()
        # ---- weight fragments (fragment-major at setup: one coalesced 512 B run per warp and chunk), before the wait
        wbase = ((bidx * WARPS + warp) * NCH * 32 + lane) * 8
        if cutlass.const_expr(self.evl):
            pol = policy_evict_last()
            wb = wf.toint()
            fw = [ld_v4_u32_hint(wb + cutlass.Int64(2) * cutlass.Int64(wbase + c * 256), pol) for c in range(NCH)]
        else:
            fw = [ld_v4_u32(wf + (wbase + c * 256)) for c in range(NCH)]
        if cutlass.const_expr(self.npf > 0):
            # the call's later weights into L2 while the DRAM idles (lane 0 of each warp: chunk c = the warp's global
            # index, strided over the grid's warps); fire-and-forget, nothing read back
            if lane == 0:
                PFC = cutlass.const_expr(self.pf_chunk)
                NW = cutlass.const_expr(self.ncta * self.warps)
                gw = bidx * WARPS + warp
                for r in cutlass.range_constexpr(self.npf):
                    base_r = pf[2 * r]
                    n_r = Int32(pf[2 * r + 1] // PFC)
                    c = gw
                    while c < n_r:
                        bulk_prefetch_l2_addr(base_r + cutlass.Int64(PFC) * cutlass.Int64(c), PFC)
                        c = c + Int32(NW)
        # ---- `pre` is the previous kernel's output (the seam / the caller): wait for it
        cute.arch.griddepcontrol_wait()
        t1 = cutlass.Int64(0)
        if cutlass.const_expr(TIM):
            t1 = globaltimer()
        kq = warp // NT
        nt = warp % NT
        kb = RANK * self.ks + kq * (NCH * CHUNK) + rq * 8
        ta = cutlass.min(rr, Int32(R - 1))
        fa = [ld_v4_u32(x + (ta * HID + kb + c * CHUNK)) for c in range(NCH)]
        fb = []
        if cutlass.const_expr(R > 8):
            tb = cutlass.min(rr + 8, Int32(R - 1))
            fb = [ld_v4_u32(x + (tb * HID + kb + c * CHUNK)) for c in range(NCH)]
        zero = Int32(0)
        acc = [[Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)] for _ in range(2)]
        for c in cutlass.range_constexpr(NCH):
            a = fa[c]
            b = fb[c] if cutlass.const_expr(R > 8) else (zero, zero, zero, zero)
            w = fw[c]
            s = c % 2
            # words 0, 1 of the 16 B hold k + 0..3 -> k-step 0 (slots 2q, 2q+1 | 2q+8, 2q+9); words 2, 3 -> k-step 1
            acc[s] = mma_bf16_16816(a[0], b[0], a[1], b[1], w[0], w[1], acc[s][0], acc[s][1], acc[s][2], acc[s][3])
            acc[s] = mma_bf16_16816(a[2], b[2], a[3], b[3], w[2], w[3], acc[s][0], acc[s][1], acc[s][2], acc[s][3])
        # lane (rr, rq): rows rr / rr + 8 x columns 2 rq, 2 rq + 1 of this warp's n-tile
        base = warp * (MAXR * 8)
        s_red[base + rr * 8 + rq * 2] = acc[0][0] + acc[1][0]
        s_red[base + rr * 8 + rq * 2 + 1] = acc[0][1] + acc[1][1]
        s_red[base + (rr + 8) * 8 + rq * 2] = acc[0][2] + acc[1][2]
        s_red[base + (rr + 8) * 8 + rq * 2 + 1] = acc[0][3] + acc[1][3]
        t2 = cutlass.Int64(0)
        if cutlass.const_expr(TIM):
            t2 = globaltimer()                       # this thread's MMAs done (its weights + `pre` fragments arrived)
        cute.arch.barrier()
        # ---- thread (row, 4-column group): the K quarters in fixed order -> push -> poll the others -> sum -> store
        CG = cutlass.const_expr(2 * NT)                  # 4-column groups per CTA
        col0 = bidx * (8 * NT)
        if tidx < Int32(R * CG):
            row = tidx // CG
            cg = tidx % CG
            nt_c = cg >> 1
            c8 = (cg & 1) * 4
            own = []
            for j in cutlass.range_constexpr(4):
                v = s_red[(0 * NT + nt_c) * (MAXR * 8) + row * 8 + c8 + j]
                for q in cutlass.range_constexpr(1, KQ):
                    v = v + s_red[(q * NT + nt_c) * (MAXR * 8) + row * 8 + c8 + j]
                own.append(unsentinel(f32_bits(v)))
            off = row * NOUT + col0 + cg * 4
            multimem_st_v4(slots_mc + (RANK * SLOT + off), own[0], own[1], own[2], own[3])
            t3 = cutlass.Int64(0)
            if cutlass.const_expr(TIM):
                t3 = globaltimer()
            remote = [s for s in range(W) if s != RANK]
            NP = cutlass.const_expr(len(remote))
            vals = cute.make_rmem_tensor((NP * 4,), Int32)
            pend = Int32(0)
            for i in cutlass.range_constexpr(NP):
                v = ld_v4_u32_relaxed(slots + (remote[i] * SLOT + off))
                for j in cutlass.range_constexpr(4):
                    vals[i * 4 + j] = v[j]
                pend = pend | (has_sent4(v[0], v[1], v[2], v[3]) << i)
            while pend != 0:
                nanosleep(self.sleep_ns)
                nv = []
                for i in cutlass.range_constexpr(NP):
                    nv.append(ld_v4_u32_relaxed_pred(slots + (remote[i] * SLOT + off), (pend >> i) & 1))
                for i in cutlass.range_constexpr(NP):
                    if (pend >> i) & 1:
                        for j in cutlass.range_constexpr(4):
                            vals[i * 4 + j] = nv[i][j]
                        if has_sent4(nv[i][0], nv[i][1], nv[i][2], nv[i][3]) == 0:
                            pend = pend & ~Int32(1 << i)
            if cutlass.const_expr(TIM):
                if tidx == 0:
                    t4 = globaltimer()
                    dbg[bidx * 8 + 0] = t0
                    dbg[bidx * 8 + 1] = t1
                    dbg[bidx * 8 + 2] = t2
                    dbg[bidx * 8 + 3] = t3
                    dbg[bidx * 8 + 4] = t4
            tot = []
            for j in cutlass.range_constexpr(4):
                t = Float32(0.0)
                for s in cutlass.range_constexpr(W):
                    if cutlass.const_expr(s == RANK):
                        t = t + bits_f32(own[j])
                    else:
                        t = t + bits_f32(vals[remote.index(s) * 4 + j])
                tot.append(t)
            st_v2_u32(u + (row * NOUT + col0 + cg * 4), pack_bf16x2(tot[0], tot[1]), pack_bf16x2(tot[2], tot[3]))
            for i in cutlass.range_constexpr(NP):
                st_v4_u32_relaxed(slots + (remote[i] * SLOT + off), Int32(SENT), Int32(SENT), Int32(SENT), Int32(SENT))
            if cutlass.const_expr(TIM):
                if tidx == 0:
                    dbg[bidx * 8 + 5] = globaltimer()
        if cutlass.const_expr(MP > R):
            # the padded single-row plan's rows R .. MP - 1: zero (as the zero-filled B rows of its own root GEMM)
            if (tidx >= Int32(R * CG)) & (tidx < Int32(MP * CG)):
                row = tidx // CG
                cg = tidx % CG
                st_v2_u32(u + (row * NOUT + col0 + cg * 4), Int32(0), Int32(0))


class RootAR:
    """Host side: the symmetric FP32 slot buffer, the per-layer fragment-major K-slice weights, compiled kernels."""

    def __init__(self, group, device, hid: int, n_out: int, nts=(2,)):
        self.group, self.device = group, device
        self.nts = tuple(int(n) for n in nts)       # the CTA widths a layer's weights are laid out for
        self.rank, self.world = dist.get_rank(group), dist.get_world_size(group)
        self.hid, self.n_out = int(hid), int(n_out)
        self.ks = self.hid // self.world
        self.buf = symm_mem.empty(self.world * MAXR * self.n_out, dtype=torch.float32, device=device)
        self.buf.view(torch.int32).fill_(SENT)
        self.h = symm_mem.rendezvous(self.buf, group)
        if self.h.multicast_ptr == 0:
            raise RuntimeError("symmetric memory without NVLS multicast support")
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        self.w = {}
        self.compiled = {}
        self.timing = False
        self.dbg = torch.zeros(400 * 8, dtype=torch.int64, device=device)
        self.dummy = torch.zeros(2, dtype=torch.int64, device=device)

    def add_layer(self, key, weight: torch.Tensor) -> None:
        """weight: the layer's q_a | kv_a BF16 [n_out, hid]; keeps this rank's K slice, fragment-major:
        [cta][warp = kq * NT + nt][chunk][lane = rr * 4 + rq][8] <- W[8 NT cta + 8 nt + rr, ks * rank + 192 kq + 32 c + 8 rq + j]."""
        n_out, hid = weight.shape
        assert (n_out, hid) == (self.n_out, self.hid) and weight.dtype == torch.bfloat16
        ks = self.ks
        nch = ks // (KQ * CHUNK)
        wr = weight[:, ks * self.rank: ks * (self.rank + 1)]
        for nt in self.nts:
            wf = wr.reshape(n_out // (8 * nt), nt, 8, KQ, nch, 4, 8).permute(0, 3, 1, 4, 2, 5, 6).contiguous().view(-1)
            self.w[key, nt] = wf

    def __call__(self, key, x: torch.Tensor, u: torch.Tensor, MP: int, nt: int = 2, evl: bool = False,
                 pf: torch.Tensor | None = None, pf_chunk: int = 32768) -> None:
        """x: `pre` BF16 [R, hid] (contiguous); u: BF16 [MP * n_out] (written in full); pf: Int64 [2 n] L2 prefetch
        regions (byte address, bytes)."""
        R = x.numel() // self.hid
        assert x.is_contiguous() and u.numel() >= MP * self.n_out
        npf = 0 if pf is None else pf.numel() // 2
        stream = cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        args = (_ptr(cutlass.BFloat16, x), _ptr(cutlass.BFloat16, self.w[key, nt]),
                _ptr(cutlass.Int32, self.h.multicast_ptr), _ptr(cutlass.Int32, self.buf), _ptr(cutlass.BFloat16, u),
                _ptr(cutlass.Int64, self.dbg, 8), _ptr(cutlass.Int64, self.dummy if pf is None else pf, 8), stream)
        ck = (R, MP, nt, evl, self.timing, npf, pf_chunk)
        fn = self.compiled.get(ck)
        if fn is None:
            fn = cute.compile(RootARKernel(R, MP, self.hid, self.n_out, self.world, self.rank, nt=nt, evl=evl,
                                           timing=self.timing, npf=npf, pf_chunk=pf_chunk), *args)
            self.compiled[ck] = fn
        fn(*args)
