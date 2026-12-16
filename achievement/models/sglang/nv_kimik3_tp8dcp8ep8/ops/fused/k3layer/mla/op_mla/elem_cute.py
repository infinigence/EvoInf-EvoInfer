"""Row-wise kernels around the MLA layer's GEMMs and attention (CuTe DSL).

All are one CTA per token row (grid x) and use programmatic dependent launch: they wait on the previous grid
before touching its outputs and release their dependents right away (they are short).

- ``NormKV``   the qkv_a split-K sum (FP32, re-zeroed here) -> BF16 latent (SGLang's rounding point) ->
               RMSNorm(q_a) * w (BF16), RMSNorm(kv_a) * w and k_rope -> FP8 -> this rank's KV row
               (loc % 8 == cp_rank, loc != 0, at row loc // 8)
- ``QuantPE``  q_pe (BF16, the q_b output) -> FP8 into the attention's Q [rows, 96, 576] columns 512..575
- ``Combine``  recv [8, rows, 12, 514] -> LSE-weighted combine of the 8 partials -> BF16 [rows, 12, 512]
- ``Gate``     g_proj and W_UV split-K sums (FP32, re-zeroed) -> BF16 -> x = bf16(o_v * bf16(sigmoid(g)))
"""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.nvgpu import cpasync

from . import trace_cute
from cutlass import Float32, Int32, Int64, BFloat16

LOG2_E = 1.4426950408889634
REC_BF16 = 528
REC_WORDS = REC_BF16 // 2
F8 = cutlass.Float8E4M3FN


PF_CHUNK = 16384     # bytes per cp.async.bulk.prefetch.L2


@cute.jit
def l2_prefetch(mB: cute.Tensor, cta, n_ctas, lane):
    """Lane ``lane`` (< 32) of CTA ``cta`` of ``n_ctas`` issues its share of 16 KB L2 prefetches covering the flat
    byte tensor ``mB`` (a weight the next kernel streams: fetched within this call, default eviction policy)."""
    from cutlass._mlir.dialects import nvvm
    total = mB.shape[0]
    n_chunks = (total + PF_CHUNK - 1) // PF_CHUNK
    c = cta * 32 + lane
    while c < n_chunks:
        off = c * PF_CHUNK
        size = cutlass.min(Int32(PF_CHUNK), total - off)
        nvvm.cp_async_bulk_prefetch((mB.iterator + off).to_llvm_ptr(), size.ir_value())
        c = c + n_ctas * 32


def _vec(ptr, n, align):
    """A register-copyable view of n contiguous elements at ptr (asserted ``align`` bytes aligned)."""
    return cute.make_tensor(ptr.align(align), cute.make_layout(n))


def _atom(dtype, bits):
    return cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=bits)


@cute.jit
def _ld(dtype, ptr, n: cutlass.Constexpr, bits: cutlass.Constexpr):
    per = bits // dtype.width
    r = cute.make_rmem_tensor(cute.make_layout((per, n // per), stride=(1, per)), dtype)
    src = cute.make_tensor(ptr.align(bits // 8), cute.make_layout((per, n // per), stride=(1, per)))
    cute.copy(_atom(dtype, bits), src, r)
    return r


@cute.jit
def _st(r, ptr, n: cutlass.Constexpr, bits: cutlass.Constexpr):
    dtype = r.element_type
    per = bits // dtype.width
    dst = cute.make_tensor(ptr.align(bits // 8), cute.make_layout((per, n // per), stride=(1, per)))
    src = cute.make_tensor(r.iterator, cute.make_layout((per, n // per), stride=(1, per)))
    cute.copy(_atom(dtype, bits), src, dst)


class _Traced:
    trace = (0, 0)      # (buffer address, slot): trace_cute events; 0 = off

    @cute.jit
    def _ev(self, ev: cutlass.Constexpr):
        if cutlass.const_expr(self.trace[0] != 0):
            tid, _, _ = cute.arch.thread_idx()
            if tid == 0:
                bx, by, bz = cute.arch.block_idx()
                gx, gy, _ = cute.arch.grid_dim()
                trace_cute.event(self.trace[0], self.trace[1], ev, bx + gx * (by + gy * bz))


class NormKV(_Traced):
    """CTA t < rows: row t (see the module docstring).  CTA ``rows`` (when ``sched`` is given) builds the
    attention's schedule tables (``sched.build_schedule``: they depend only on the lengths), so the attention
    needs no setup launch of its own on its critical path."""
    threads = 128
    Q, KV, R = 1536, 512, 64
    W = Q + KV + R

    def __init__(self, sched=None, iket=False, smem_kb=8, prefetch=False, sched_first=True, early_trigger=False,
                 rows_per_cta=1, threads=128, cp_rank=0):
        # cp_rank: this DCP rank (compile-time): it writes the rows with loc % 8 == cp_rank and builds the
        # attention's schedule for its slice (rank-local bounds from the global causal lengths)
        self.cp_rank = cp_rank
        # threads T (a multiple of 32, >= 128): thread t owns the 4-element vectors t, t + T, .. of the row's 528
        # (q_a 0 .. 383, kv_a 384 .. 511, k_rope 512 .. 527); T = 128 is the classic layout.  Wide CTAs cap how
        # many land on one SM by thread count: the PDL-early CTAs otherwise pile up 8 per SM (registers) on the
        # few SMs the previous GEMM leaves idle and finish last.
        self.threads = threads
        # early_trigger: every CTA releases the dependent grid (q_b) at its start, so q_b's CTAs become resident
        # and prefetch their weights while the rows are normalized (q_b's PDL wait still waits for this grid)
        self.early_trigger = early_trigger
        # rows_per_cta R > 1: G = ceil(rows / R) row CTAs, CTA c normalizes rows c + j G (j < R) -- fewer CTAs, so
        # all of them can be resident beside qkv_a's (the early trigger only releases q_b once every CTA started)
        self.rows_per_cta = rows_per_cta
        self.sched_first = sched_first
        self.prefetch = prefetch
        self.sched = sched
        self.iket = iket
        # the dynamic smem request caps CTAs per SM: early-launched (PDL) CTAs otherwise pile up on the few
        # SMs the previous kernel leaves free and finish last
        self.smem_kb = smem_kb

    def _push(self, name):
        if cutlass.const_expr(self.iket):
            from cutlass.cute.experimental import iket
            iket.range_push(name)

    def _pop(self):
        if cutlass.const_expr(self.iket):
            from cutlass.cute.experimental import iket
            iket.range_pop()

    @cute.jit
    def __call__(self, mLat: cute.Tensor, mQa: cute.Tensor, mWq: cute.Tensor, mWkv: cute.Tensor,
                 mLoc: cute.Tensor, mPool: cute.Tensor, eps: Float32, mSeqLens: cute.Tensor,
                 mCausal: cute.Tensor, mKb: cute.Tensor, mNpg: cute.Tensor, mReqCum: cute.Tensor,
                 mReqI0: cute.Tensor, mReqNsp: cute.Tensor, mReqSlot: cute.Tensor, mBounds: cute.Tensor,
                 mFirstReq: cute.Tensor, mRedList: cute.Tensor, mFirstPage: cute.Tensor, mPf0: cute.Tensor,
                 mPf1: cute.Tensor, mPT: cute.Tensor, stream: cuda.CUstream):
        extra = 1 if cutlass.const_expr(self.sched is not None) else 0
        row_ctas = (mLat.shape[0] + self.rows_per_cta - 1) // self.rows_per_cta
        self.kernel(mLat, mQa, mWq, mWkv, mLoc, mPool, eps, mSeqLens, mCausal, mKb, mNpg, mReqCum, mReqI0,
                    mReqNsp, mReqSlot, mBounds, mFirstReq, mRedList, mFirstPage, mPf0, mPf1, mPT).launch(
            grid=(row_ctas + extra, 1, 1), block=(self.threads, 1, 1), smem=self.smem_kb * 1024,
            stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, mLat: cute.Tensor, mQa: cute.Tensor, mWq: cute.Tensor, mWkv: cute.Tensor,
               mLoc: cute.Tensor, mPool: cute.Tensor, eps: Float32, mSeqLens: cute.Tensor, mCausal: cute.Tensor,
               mKb: cute.Tensor, mNpg: cute.Tensor, mReqCum: cute.Tensor, mReqI0: cute.Tensor,
               mReqNsp: cute.Tensor, mReqSlot: cute.Tensor, mBounds: cute.Tensor, mFirstReq: cute.Tensor,
               mRedList: cute.Tensor, mFirstPage: cute.Tensor, mPf0: cute.Tensor, mPf1: cute.Tensor,
               mPT: cute.Tensor):
        bx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        rows = mLat.shape[0]
        self._ev(0)
        if cutlass.const_expr(self.early_trigger):
            cute.arch.griddepcontrol_launch_dependents()
        # the schedule is block 0: dispatched first (while qkv_a still runs), so its build is off the critical
        # path; block t + 1 normalizes row t
        t = bx
        sched_cta = bx == rows
        if cutlass.const_expr(self.sched is not None and self.sched_first):
            t = bx - 1
            sched_cta = bx == 0
        if sched_cta:
            if cutlass.const_expr(self.sched is not None):
                # The tables' previous readers (the last call's attention) completed before this grid could
                # launch: every kernel in between waited on its predecessor.
                cute.arch.griddepcontrol_launch_dependents()
                if cutlass.const_expr(self.threads == 128):
                    self.sched.build_schedule(tid, mSeqLens, mCausal, mKb, mNpg, mReqCum, mReqI0, mReqNsp,
                                              mReqSlot, mBounds, mFirstReq, Int32(self.cp_rank), mSeqLens.shape[0], mRedList,
                                              mPT=mPT, mFirstPage=mFirstPage)
                else:
                    if tid < 128:
                        self.sched.build_schedule(tid, mSeqLens, mCausal, mKb, mNpg, mReqCum, mReqI0, mReqNsp,
                                                  mReqSlot, mBounds, mFirstReq, Int32(self.cp_rank), mSeqLens.shape[0],
                                                  mRedList, sync_bar=1, mPT=mPT, mFirstPage=mFirstPage)
                self._ev(2)
                cute.arch.griddepcontrol_wait()
        elif cutlass.const_expr(self.threads != 128):
            self._row_wide(t, tid, mLat, mQa, mWq, mWkv, mLoc, mPool, eps)
        elif cutlass.const_expr(self.rows_per_cta > 1):
            self._rows_multi(t, tid, mLat, mQa, mWq, mWkv, mLoc, mPool, eps)
        else:
            smem = utils.SmemAllocator()
            red = smem.allocate_tensor(Float32, cute.make_layout(8), byte_alignment=16)
            # inputs that no earlier kernel writes: before the PDL wait
            wq = cute.make_rmem_tensor(cute.make_layout((4, 3), stride=(1, 4)), BFloat16)
            for c in cutlass.range_constexpr(3):
                src = _vec(mWq.iterator + tid * 4 + c * 512, 4, 8)
                cute.copy(_atom(BFloat16, 64), src, wq[None, c])
            wk = _ld(BFloat16, mWkv.iterator + tid * 4, 4, 64)
            loc = mLoc[t]
            self._push("nk_wait")
            cute.arch.griddepcontrol_wait()
            self._pop()
            self._ev(1)
            if cutlass.const_expr(self.prefetch):
                # DRAM is idle while the rows are normalized: start streaming the next kernels' weights
                # (q_b, then w_kc) into L2
                if tid < 32:
                    l2_prefetch(mPf0, t, rows, tid)
                    l2_prefetch(mPf1, t, rows, tid)
            if cutlass.const_expr(self.trace[0] != 0):
                if tid == 0:
                    trace_cute.value(self.trace[0], self.trace[1], 2, bx, cute.arch.smid())
            cute.arch.griddepcontrol_launch_dependents()
            self._push("nk_load")

            base = mLat.iterator + t * self.W
            # q_a: three coalesced 4-value stripes per thread; kv_a: 4 per thread; k_rope: first 16 threads
            rq = cute.make_rmem_tensor(cute.make_layout((4, 3), stride=(1, 4)), Float32)
            for c in cutlass.range_constexpr(3):
                src = _vec(base + tid * 4 + c * 512, 4, 16)
                cute.copy(_atom(Float32, 128), src, rq[None, c])
            rk = _ld(Float32, base + self.Q + tid * 4, 4, 128)
            rr = _ld(Float32, base + self.Q + self.KV + (tid % 16) * 4, 4, 128)
            zero = cute.make_rmem_tensor(cute.make_layout((4, 3), stride=(1, 4)), Float32)
            zero.fill(0.0)
            for c in cutlass.range_constexpr(3):
                _st(zero, base + tid * 4 + c * 512, 4, 128)
            _st(zero, base + self.Q + tid * 4, 4, 128)
            if tid < 16:
                _st(zero, base + self.Q + self.KV + tid * 4, 4, 128)

            self._pop()
            self._push("nk_red")
            sq = Float32(0.0)
            for i in cutlass.range_constexpr(12):
                v = rq[i].to(BFloat16).to(Float32)
                rq[i] = v
                sq = sq + v * v
            sk = Float32(0.0)
            for i in cutlass.range_constexpr(4):
                v = rk[i].to(BFloat16).to(Float32)
                rk[i] = v
                sk = sk + v * v
            sq = cute.arch.warp_reduction(sq, lambda a, b: a + b)
            sk = cute.arch.warp_reduction(sk, lambda a, b: a + b)
            warp = tid // 32
            if tid % 32 == 0:
                red[warp] = sq
                red[4 + warp] = sk
            cute.arch.barrier()
            sq = red[0] + red[1] + red[2] + red[3]
            sk = red[4] + red[5] + red[6] + red[7]
            rstd_q = cute.math.rsqrt(sq / Float32(self.Q) + eps)
            rstd_k = cute.math.rsqrt(sk / Float32(self.KV) + eps)
            self._pop()
            self._push("nk_store")

            oq = cute.make_rmem_tensor(cute.make_layout((4, 3), stride=(1, 4)), BFloat16)
            for i in cutlass.range_constexpr(12):
                oq[i] = (rq[i] * rstd_q * wq[i].to(Float32)).to(BFloat16)
            for c in cutlass.range_constexpr(3):
                _st(oq[None, c], mQa.iterator + t * self.Q + tid * 4 + c * 512, 4, 64)

            if loc % 8 == self.cp_rank and loc != 0:
                row = loc // 8
                ok = cute.make_rmem_tensor(cute.make_layout((4, 1), stride=(1, 4)), F8)
                for i in cutlass.range_constexpr(4):
                    ok[i] = (rk[i] * rstd_k * wk[i].to(Float32)).to(BFloat16).to(F8)
                prow = mPool.iterator + row * 576
                _st(ok, prow + tid * 4, 4, 32)
                if tid < 16:
                    orr = cute.make_rmem_tensor(cute.make_layout((4, 1), stride=(1, 4)), F8)
                    for i in cutlass.range_constexpr(4):
                        orr[i] = rr[i].to(BFloat16).to(F8)
                    _st(orr, prow + 512 + tid * 4, 4, 32)
            self._pop()
        self._ev(3)

    @cute.jit
    def _row_wide(self, t, tid, mLat, mQa, mWq, mWkv, mLoc, mPool, eps):
        """Row t with ``threads`` T threads: thread tid owns the 4-element vectors v = tid + k T (k < ceil(528 / T))
        of the row (q_a 0 .. 383, kv_a 384 .. 511, k_rope 512 .. 527) -- the T = 128 layout of the classic path
        generalized; same rounding points, FP32 sums of squares per thread, then per warp, then over the warps."""
        T = self.threads
        NV = (528 + T - 1) // T
        NW = T // 32
        smem = utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout(2 * NW), byte_alignment=16)
        # norm weights of this thread's q_a / kv_a vectors (inputs no earlier kernel writes): before the PDL wait
        wv = cute.make_rmem_tensor(cute.make_layout((4, NV), stride=(1, 4)), BFloat16)
        for k in cutlass.range_constexpr(NV):
            v = tid + k * T
            if v < 384:
                cute.copy(_atom(BFloat16, 64), _vec(mWq.iterator + 4 * v, 4, 8), wv[None, k])
            elif v < 512:
                cute.copy(_atom(BFloat16, 64), _vec(mWkv.iterator + 4 * (v - 384), 4, 8), wv[None, k])
        loc = mLoc[t]
        cute.arch.griddepcontrol_wait()
        self._ev(1)
        cute.arch.griddepcontrol_launch_dependents()
        base = mLat.iterator + t * self.W
        rv = cute.make_rmem_tensor(cute.make_layout((4, NV), stride=(1, 4)), Float32)
        for k in cutlass.range_constexpr(NV):
            v = tid + k * T
            if v < 528:
                cute.copy(_atom(Float32, 128), _vec(base + 4 * v, 4, 16), rv[None, k])
        zero = cute.make_rmem_tensor(cute.make_layout((4, 1), stride=(1, 4)), Float32)
        zero.fill(0.0)
        for k in cutlass.range_constexpr(NV):
            v = tid + k * T
            if v < 528:
                _st(zero, base + 4 * v, 4, 128)
        sq = Float32(0.0)
        sk = Float32(0.0)
        for k in cutlass.range_constexpr(NV):
            v = tid + k * T
            for i in cutlass.range_constexpr(4):
                x = rv[i, k].to(BFloat16).to(Float32)
                rv[i, k] = x
                if v < 384:
                    sq = sq + x * x
                elif v < 512:
                    sk = sk + x * x
        sq = cute.arch.warp_reduction(sq, lambda a, b: a + b)
        sk = cute.arch.warp_reduction(sk, lambda a, b: a + b)
        warp = tid // 32
        if tid % 32 == 0:
            red[warp] = sq
            red[NW + warp] = sk
        cute.arch.barrier()
        sq = Float32(0.0)
        sk = Float32(0.0)
        for w in cutlass.range_constexpr(NW):
            sq = sq + red[w]
            sk = sk + red[NW + w]
        rstd_q = cute.math.rsqrt(sq / Float32(self.Q) + eps)
        rstd_k = cute.math.rsqrt(sk / Float32(self.KV) + eps)
        own = loc % 8 == self.cp_rank and loc != 0
        prow = mPool.iterator + (loc // 8) * 576
        for k in cutlass.range_constexpr(NV):
            v = tid + k * T
            if v < 384:
                oq = cute.make_rmem_tensor(cute.make_layout((4, 1), stride=(1, 4)), BFloat16)
                for i in cutlass.range_constexpr(4):
                    oq[i] = (rv[i, k] * rstd_q * wv[i, k].to(Float32)).to(BFloat16)
                _st(oq, mQa.iterator + t * self.Q + 4 * v, 4, 64)
            elif v < 512:
                if own:
                    ok = cute.make_rmem_tensor(cute.make_layout((4, 1), stride=(1, 4)), F8)
                    for i in cutlass.range_constexpr(4):
                        ok[i] = (rv[i, k] * rstd_k * wv[i, k].to(Float32)).to(BFloat16).to(F8)
                    _st(ok, prow + 4 * (v - 384), 4, 32)
            elif v < 528:
                if own:
                    orr = cute.make_rmem_tensor(cute.make_layout((4, 1), stride=(1, 4)), F8)
                    for i in cutlass.range_constexpr(4):
                        orr[i] = rv[i, k].to(BFloat16).to(F8)
                    _st(orr, prow + 512 + 4 * (v - 512), 4, 32)

    @cute.jit
    def _rows_multi(self, c, tid, mLat, mQa, mWq, mWkv, mLoc, mPool, eps):
        """NormKV's row work for rows c + j G (j < R, G = ceil(rows / R)): every row's loads in flight first, one
        barrier for all the row sums; same element ownership, reduction order and rounding as the one-row path."""
        R = self.rows_per_cta
        rows = mLat.shape[0]
        G = (rows + R - 1) // R
        smem = utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout(8 * R), byte_alignment=16)
        wq = cute.make_rmem_tensor(cute.make_layout((4, 3), stride=(1, 4)), BFloat16)
        for k in cutlass.range_constexpr(3):
            cute.copy(_atom(BFloat16, 64), _vec(mWq.iterator + tid * 4 + k * 512, 4, 8), wq[None, k])
        wk = _ld(BFloat16, mWkv.iterator + tid * 4, 4, 64)
        cute.arch.griddepcontrol_wait()
        self._ev(1)
        cute.arch.griddepcontrol_launch_dependents()
        rq = cute.make_rmem_tensor(cute.make_layout((4, 3, R), stride=(1, 4, 12)), Float32)
        rk = cute.make_rmem_tensor(cute.make_layout((4, R), stride=(1, 4)), Float32)
        rr = cute.make_rmem_tensor(cute.make_layout((4, R), stride=(1, 4)), Float32)
        for j in cutlass.range_constexpr(R):
            t = c + j * G
            if t < rows:
                base = mLat.iterator + t * self.W
                for k in cutlass.range_constexpr(3):
                    cute.copy(_atom(Float32, 128), _vec(base + tid * 4 + k * 512, 4, 16), rq[None, k, j])
                cute.copy(_atom(Float32, 128), _vec(base + self.Q + tid * 4, 4, 16), rk[None, j])
                cute.copy(_atom(Float32, 128), _vec(base + self.Q + self.KV + (tid % 16) * 4, 4, 16), rr[None, j])
        zero = cute.make_rmem_tensor(cute.make_layout((4, 1), stride=(1, 4)), Float32)
        zero.fill(0.0)
        warp = tid // 32
        for j in cutlass.range_constexpr(R):
            t = c + j * G
            if t < rows:
                base = mLat.iterator + t * self.W
                for k in cutlass.range_constexpr(3):
                    _st(zero, base + tid * 4 + k * 512, 4, 128)
                _st(zero, base + self.Q + tid * 4, 4, 128)
                if tid < 16:
                    _st(zero, base + self.Q + self.KV + tid * 4, 4, 128)
                sq = Float32(0.0)
                for i in cutlass.range_constexpr(12):
                    v = rq[i % 4, i // 4, j].to(BFloat16).to(Float32)
                    rq[i % 4, i // 4, j] = v
                    sq = sq + v * v
                sk = Float32(0.0)
                for i in cutlass.range_constexpr(4):
                    v = rk[i, j].to(BFloat16).to(Float32)
                    rk[i, j] = v
                    sk = sk + v * v
                sq = cute.arch.warp_reduction(sq, lambda a, b: a + b)
                sk = cute.arch.warp_reduction(sk, lambda a, b: a + b)
                if tid % 32 == 0:
                    red[8 * j + warp] = sq
                    red[8 * j + 4 + warp] = sk
        cute.arch.barrier()
        for j in cutlass.range_constexpr(R):
            t = c + j * G
            if t < rows:
                sq = red[8 * j + 0] + red[8 * j + 1] + red[8 * j + 2] + red[8 * j + 3]
                sk = red[8 * j + 4] + red[8 * j + 5] + red[8 * j + 6] + red[8 * j + 7]
                rstd_q = cute.math.rsqrt(sq / Float32(self.Q) + eps)
                rstd_k = cute.math.rsqrt(sk / Float32(self.KV) + eps)
                oq = cute.make_rmem_tensor(cute.make_layout((4, 3), stride=(1, 4)), BFloat16)
                for i in cutlass.range_constexpr(12):
                    oq[i] = (rq[i % 4, i // 4, j] * rstd_q * wq[i].to(Float32)).to(BFloat16)
                for k in cutlass.range_constexpr(3):
                    _st(oq[None, k], mQa.iterator + t * self.Q + tid * 4 + k * 512, 4, 64)
                loc = mLoc[t]
                if loc % 8 == self.cp_rank and loc != 0:
                    ok = cute.make_rmem_tensor(cute.make_layout((4, 1), stride=(1, 4)), F8)
                    for i in cutlass.range_constexpr(4):
                        ok[i] = (rk[i, j] * rstd_k * wk[i].to(Float32)).to(BFloat16).to(F8)
                    prow = mPool.iterator + (loc // 8) * 576
                    _st(ok, prow + tid * 4, 4, 32)
                    if tid < 16:
                        orr = cute.make_rmem_tensor(cute.make_layout((4, 1), stride=(1, 4)), F8)
                        for i in cutlass.range_constexpr(4):
                            orr[i] = rr[i, j].to(BFloat16).to(F8)
                        _st(orr, prow + 512 + tid * 4, 4, 32)


class QuantPE(_Traced):
    """q [rows, 96 * 192] BF16 -> Q[rows, 96, 512:576] FP8; 8 values per thread, 768 per row."""
    threads = 256

    @cute.jit
    def __call__(self, mQ: cute.Tensor, mQf: cute.Tensor, stream: cuda.CUstream):
        self.kernel(mQ, mQf).launch(grid=(mQ.shape[0], 1, 1), block=(self.threads, 1, 1), stream=stream,
                                    use_pdl=True)

    @cute.kernel
    def kernel(self, mQ: cute.Tensor, mQf: cute.Tensor):
        t, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        self._ev(0)
        cute.arch.griddepcontrol_wait()
        self._ev(1)
        cute.arch.griddepcontrol_launch_dependents()
        for k in cutlass.range_constexpr(3):
            v = tid + k * self.threads           # 0 .. 767: head v // 8, chunk v % 8
            h = v // 8
            c = v % 8
            r = _ld(BFloat16, mQ.iterator + t * 18432 + h * 192 + 128 + c * 8, 8, 128)
            o = cute.make_rmem_tensor(cute.make_layout((8, 1), stride=(1, 8)), F8)
            for i in cutlass.range_constexpr(8):
                o[i] = r[i].to(F8)
            _st(o, mQf.iterator + (t * 96 + h) * 576 + 512 + c * 8, 8, 64)
        self._ev(3)


class Combine(_Traced):
    """recv [8, rows, 12, 514] (peer stride ``pstride`` records: 12 rows packed) -> combined [rows, 12, 512] BF16 (SGLang's _dcp_lse_combine_kernel: NaN / +inf LSE
    -> -inf, weights exp(lse - max), acc / sum).  ``mRecvF`` is recv as flat FP32 words (a record is 257 words,
    the LSE word 256), ``mRecvB`` the same memory as flat BF16.  CTA (t, g) takes row t, heads 4 g .. 4 g + 3,
    warp h of it one head: lane j owns BF16 pairs j + 32 k (k < 8) of each of the 8 partials, all 64 word loads in
    flight at once.  (Small CTAs: one 12-warp CTA per row needs ~100 registers a thread and ran in two waves.)"""
    threads = 4 * 32

    prefetch = False     # L2-prefetch a weight the layer streams later (o_proj's): Combine itself is latency bound
    passes = 2           # word-column passes (1: every load in flight at once)

    @cute.jit
    def __call__(self, mRecvF: cute.Tensor, mRecvB: cute.Tensor, mOut: cute.Tensor, rows: Int32, pstride: Int32,
                 mPf: cute.Tensor, stream: cuda.CUstream):
        self.kernel(mRecvF, mRecvB, mOut, rows, pstride, mPf).launch(grid=(rows, 3, 1), block=(self.threads, 1, 1),
                                                                     stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, mRecvF: cute.Tensor, mRecvB: cute.Tensor, mOut: cute.Tensor, rows: Int32, pstride: Int32,
               mPf: cute.Tensor):
        t, g, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        if cutlass.const_expr(self.prefetch):
            if tid < 32:
                l2_prefetch(mPf, t * 3 + g, rows * 3, tid)
        h = g * 4 + tid // 32
        j = tid % 32
        self._ev(0)
        cute.arch.griddepcontrol_wait()
        self._ev(1)
        cute.arch.griddepcontrol_launch_dependents()
        neg_inf = Float32(-math.inf)
        lse = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        w32 = _atom(BFloat16, 32)
        for p in cutlass.range_constexpr(8):
            rec = p * pstride + t * 12 + h
            lse[p] = mRecvF[rec * REC_WORDS + 256]
        m = neg_inf
        for p in cutlass.range_constexpr(8):
            x = lse[p]
            if cute.math.isnan(x) or x == Float32(math.inf):
                x = neg_inf
            lse[p] = x
            m = cute.arch.fmax(m, x)
        if m == neg_inf:
            m = Float32(0.0)
        wsum = Float32(0.0)
        for p in cutlass.range_constexpr(8):
            lse[p] = cute.math.exp2((lse[p] - m) * Float32(LOG2_E), fastmath=True)
            wsum = wsum + lse[p]
        # NP passes of 8 / NP word columns each (2 passes: 32 buffered words a thread, fewer registers -> the
        # CTAs leave room on the SM for a concurrently running GEMM; 1 pass: all 64 loads in flight)
        NC = 8 // self.passes
        for half in cutlass.range_constexpr(self.passes):
            buf = cute.make_rmem_tensor(cute.make_layout((2, NC, 8), stride=(1, 2, 2 * NC)), BFloat16)
            for p in cutlass.range_constexpr(8):
                rec = p * pstride + t * 12 + h
                for k in cutlass.range_constexpr(NC):
                    kk = half * NC + k
                    src = cute.make_tensor((mRecvB.iterator + (rec * REC_BF16 + 2 * (j + 32 * kk))).align(4),
                                           cute.make_layout(2))
                    cute.copy(w32, src, buf[None, k, p])
            res = cute.make_rmem_tensor(cute.make_layout((2, NC), stride=(1, 2)), BFloat16)
            for k in cutlass.range_constexpr(NC):
                a0 = Float32(0.0)
                a1 = Float32(0.0)
                for p in cutlass.range_constexpr(8):
                    a0 = a0 + lse[p] * buf[0, k, p].to(Float32)
                    a1 = a1 + lse[p] * buf[1, k, p].to(Float32)
                res[0, k] = (a0 / wsum).to(BFloat16)
                res[1, k] = (a1 / wsum).to(BFloat16)
            for k in cutlass.range_constexpr(NC):
                kk = half * NC + k
                dst = cute.make_tensor((mOut.iterator + ((t * 12 + h) * 512 + 2 * (j + 32 * kk))).align(4),
                                       cute.make_layout(2))
                cute.copy(w32, res[None, k], dst)
        self._ev(3)


@cute.jit
def _sel4(v, m):
    """[v[m + k] for k < 4] of a 7-word list, m in 0 .. 3 (two select levels; m warp-uniform)."""
    b0 = (m & 1) != 0
    b1 = (m & 2) != 0
    t = [v[k + 1] if b0 else v[k] for k in range(6)]
    return [t[k + 2] if b1 else t[k] for k in range(4)]


class Combine2(_Traced):
    threads = 4 * 32

    @cute.jit
    def __call__(self, mRecvF: cute.Tensor, mRecvW: cute.Tensor, mOut: cute.Tensor, rows: Int32,
                 stream: cuda.CUstream):
        self.kernel(mRecvF, mRecvW, mOut, rows).launch(grid=(rows, 3, 1), block=(self.threads, 1, 1),
                                                       stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, mRecvF: cute.Tensor, mRecvW: cute.Tensor, mOut: cute.Tensor, rows: Int32):
        t, g, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        h = g * 4 + tid // 32
        j = tid % 32
        self._ev(0)
        cute.arch.griddepcontrol_wait()
        self._ev(1)
        cute.arch.griddepcontrol_launch_dependents()
        neg_inf = Float32(-math.inf)
        # the buffer's word offset in its 16-byte chunk
        bmis = Int32((mRecvW.iterator.toint() // 4) & 3)
        a128 = _atom(Int32, 128)
        lse = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        for p in cutlass.range_constexpr(8):
            rec = (p * rows + t) * 12 + h
            lse[p] = mRecvF[rec * REC_WORDS + 256]
        # every partial's chunks in flight before the weights are formed
        c0 = cute.make_rmem_tensor(cute.make_layout((4, 8), stride=(1, 4)), Int32)
        c1 = cute.make_rmem_tensor(cute.make_layout((4, 8), stride=(1, 4)), Int32)
        c2 = cute.make_rmem_tensor(cute.make_layout((4, 8), stride=(1, 4)), Int32)
        for p in cutlass.range_constexpr(8):
            rec = (p * rows + t) * 12 + h
            m = (bmis + rec * REC_WORDS) & 3
            base = rec * REC_WORDS - m          # 16-byte aligned (absolute word address bmis + base = 0 mod 4)
            cute.copy(a128, _vec(mRecvW.iterator + (base + 4 * j), 4, 16), c0[None, p])
            cute.copy(a128, _vec(mRecvW.iterator + (base + 128 + 4 * j), 4, 16), c1[None, p])
            if j == 31:
                cute.copy(a128, _vec(mRecvW.iterator + (base + 256), 4, 16), c2[None, p])
        m_ = neg_inf
        for p in cutlass.range_constexpr(8):
            x = lse[p]
            if cute.math.isnan(x) or x == Float32(math.inf):
                x = neg_inf
            lse[p] = x
            m_ = cute.arch.fmax(m_, x)
        if m_ == neg_inf:
            m_ = Float32(0.0)
        wsum = Float32(0.0)
        for p in cutlass.range_constexpr(8):
            lse[p] = cute.math.exp2((lse[p] - m_) * Float32(LOG2_E), fastmath=True)
            wsum = wsum + lse[p]
        # lane j's output words: half 0 = latent words 4 j .. 4 j + 3, half 1 = 128 + 4 j .. 131 + 4 j
        acc = cute.make_rmem_tensor(cute.make_layout((2, 4, 2), stride=(1, 2, 8)), Float32)
        for e in cutlass.range_constexpr(16):
            acc[e] = Float32(0.0)
        src = (j + 1) % 32
        for p in cutlass.range_constexpr(8):
            rec = (p * rows + t) * 12 + h
            m = (bmis + rec * REC_WORDS) & 3
            # half 0 needs chunk j + 1 (lane j + 1's c0; lane 31: chunk 32 = lane 0's c1), half 1 chunk j + 33
            # (lane j + 1's c1; lane 31: chunk 64 = its own c2)
            nb0 = [cute.arch.shuffle_sync(c1[k, p] if j == 0 else c0[k, p], src) for k in range(3)]
            nb1 = [cute.arch.shuffle_sync(c1[k, p], src) for k in range(3)]
            nb1 = [c2[k, p] if j == 31 else nb1[k] for k in range(3)]
            w0 = _sel4([c0[0, p], c0[1, p], c0[2, p], c0[3, p], nb0[0], nb0[1], nb0[2]], m)
            w1 = _sel4([c1[0, p], c1[1, p], c1[2, p], c1[3, p], nb1[0], nb1[1], nb1[2]], m)
            for hf in cutlass.range_constexpr(2):
                wv = w0 if hf == 0 else w1
                for k in cutlass.range_constexpr(4):
                    lo = cute.arch.inline_ptx("shl.b32 {$w0}, {$r0}, 16;", write_only_types=[Float32],
                                              read_only_args=[wv[k]])
                    hi = cute.arch.inline_ptx("and.b32 {$w0}, {$r0}, 0xffff0000;", write_only_types=[Float32],
                                              read_only_args=[wv[k]])
                    acc[0, k, hf] = acc[0, k, hf] + lse[p] * lo
                    acc[1, k, hf] = acc[1, k, hf] + lse[p] * hi
        res = cute.make_rmem_tensor(cute.make_layout((4, 2), stride=(1, 4)), Int32)
        for hf in cutlass.range_constexpr(2):
            for k in cutlass.range_constexpr(4):
                res[k, hf] = cute.arch.inline_ptx("cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};", write_only_types=[Int32],
                                                  read_only_args=[acc[0, k, hf] / wsum, acc[1, k, hf] / wsum])
        obase = (t * 12 + h) * 256
        for hf in cutlass.range_constexpr(2):
            _st(res[None, hf], mOut.iterator + (obase + 128 * hf + 4 * j), 4, 128)
        self._ev(3)


class Combine3(_Traced):
    """``Combine`` (same CTA / warp / head assignment, same arithmetic in the same order: bitwise identical) with
    the partials staged in shared memory by 16-byte cp.async: warp w copies the 65 aligned 16-byte chunks that
    hold each of its head's 8 records (chunks j, j + 32 by lane j, chunk 64 by lane 0) -- all 8 records in
    flight at once, no registers held -- then reads word m + j + 32 k of record p (m = the record's offset in its
    first chunk) like Combine reads global memory (conflict-free)."""
    threads = 4 * 32
    CH = 65                      # 16-byte chunks staged per record

    @cute.jit
    def __call__(self, mRecvF: cute.Tensor, mRecvW: cute.Tensor, mOut: cute.Tensor, rows: Int32,
                 stream: cuda.CUstream):
        self.kernel(mRecvF, mRecvW, mOut, rows).launch(grid=(rows, 3, 1), block=(self.threads, 1, 1),
                                                       stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, mRecvF: cute.Tensor, mRecvW: cute.Tensor, mOut: cute.Tensor, rows: Int32):
        t, g, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid // 32
        h = g * 4 + warp
        j = tid % 32
        smem = utils.SmemAllocator()
        # [warp][record p][4 * CH words]
        sW = smem.allocate_tensor(Int32, cute.make_layout(4 * 8 * 4 * self.CH), byte_alignment=16)
        sF = cute.make_tensor(cute.recast_ptr(sW.iterator, dtype=Float32), sW.layout)
        g2s = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), Int32,
                                  num_bits_per_copy=128)
        self._ev(0)
        cute.arch.griddepcontrol_wait()
        self._ev(1)
        cute.arch.griddepcontrol_launch_dependents()
        bmis = Int32((mRecvW.iterator.toint() // 4) & 3)
        wbase = warp * (8 * 4 * self.CH)
        for p in cutlass.range_constexpr(8):
            rec = (p * rows + t) * 12 + h
            m = (bmis + rec * REC_WORDS) & 3
            base = rec * REC_WORDS - m          # 16-byte aligned (absolute word bmis + base = 0 mod 4)
            sb = wbase + p * (4 * self.CH)
            for c in cutlass.range_constexpr(2):
                cute.copy(g2s, _vec(mRecvW.iterator + (base + 4 * (j + 32 * c)), 4, 16),
                          _vec(sW.iterator + (sb + 4 * (j + 32 * c)), 4, 16))
            if j == 0:
                cute.copy(g2s, _vec(mRecvW.iterator + (base + 256), 4, 16), _vec(sW.iterator + (sb + 256), 4, 16))
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_warp()
        neg_inf = Float32(-math.inf)
        lse = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        for p in cutlass.range_constexpr(8):
            rec = (p * rows + t) * 12 + h
            m = (bmis + rec * REC_WORDS) & 3
            lse[p] = sF[wbase + p * (4 * self.CH) + m + 256]
        mx = neg_inf
        for p in cutlass.range_constexpr(8):
            x = lse[p]
            if cute.math.isnan(x) or x == Float32(math.inf):
                x = neg_inf
            lse[p] = x
            mx = cute.arch.fmax(mx, x)
        if mx == neg_inf:
            mx = Float32(0.0)
        wsum = Float32(0.0)
        for p in cutlass.range_constexpr(8):
            lse[p] = cute.math.exp2((lse[p] - mx) * Float32(LOG2_E), fastmath=True)
            wsum = wsum + lse[p]
        obase = (t * 12 + h) * 256
        for k in cutlass.range_constexpr(8):
            a0 = Float32(0.0)
            a1 = Float32(0.0)
            for p in cutlass.range_constexpr(8):
                rec = (p * rows + t) * 12 + h
                m = (bmis + rec * REC_WORDS) & 3
                w = sW[wbase + p * (4 * self.CH) + m + j + 32 * k]
                lo = cute.arch.inline_ptx("shl.b32 {$w0}, {$r0}, 16;", write_only_types=[Float32], read_only_args=[w])
                hi = cute.arch.inline_ptx("and.b32 {$w0}, {$r0}, 0xffff0000;", write_only_types=[Float32],
                                          read_only_args=[w])
                a0 = a0 + lse[p] * lo
                a1 = a1 + lse[p] * hi
            mOut[obase + j + 32 * k] = cute.arch.inline_ptx("cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                                                            write_only_types=[Int32],
                                                            read_only_args=[a0 / wsum, a1 / wsum])
        self._ev(3)


class L2Prefetch(_Traced):
    """cp.async.bulk.prefetch.L2 of up to two flat byte tensors (16 KB chunks, default eviction policy: the
    data is read within the call that issues it).  ``ctas`` CTAs of one warp issue the chunks round-robin."""
    threads = 32

    def __init__(self, ctas: int = 4):
        self.ctas = ctas

    @cute.jit
    def __call__(self, mB0: cute.Tensor, mB1: cute.Tensor, stream: cuda.CUstream):
        self.kernel(mB0, mB1).launch(grid=(self.ctas, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, mB0: cute.Tensor, mB1: cute.Tensor):
        bx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        self._ev(0)
        l2_prefetch(mB1, bx, self.ctas, tid)
        l2_prefetch(mB0, bx, self.ctas, tid)
        self._ev(3)


class Gate(_Traced):
    """gsum [rows, 1536] FP32 (g_proj split-K sum) and vsum [rows, 1536] FP32 (W_UV split-K sum), both re-zeroed
    here -> x [rows, 1536] BF16 = bf16(bf16(vsum) * bf16(sigmoid(bf16(gsum)))) (SGLang's bmm / g_proj outputs are
    BF16, kimi_k3_mla_output_gate rounds the sigmoid); 8 per thread."""
    threads = 192

    @cute.jit
    def __call__(self, mG: cute.Tensor, mV: cute.Tensor, mX: cute.Tensor, stream: cuda.CUstream):
        self.kernel(mG, mV, mX).launch(grid=(mG.shape[0], 1, 1), block=(self.threads, 1, 1), stream=stream,
                                       use_pdl=True)

    @cute.kernel
    def kernel(self, mG: cute.Tensor, mV: cute.Tensor, mX: cute.Tensor):
        t, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        self._ev(0)
        cute.arch.griddepcontrol_wait()
        self._ev(1)
        cute.arch.griddepcontrol_launch_dependents()
        off = t * 1536 + tid * 8
        # Blackwell's 256-bit copies cover a full sector per lane (two 128-bit copies leave half of each idle).
        g = _ld(Float32, mG.iterator + off, 8, 256)
        v = _ld(Float32, mV.iterator + off, 8, 256)
        zero = cute.make_rmem_tensor(cute.make_layout((8, 1), stride=(1, 8)), Float32)
        zero.fill(0.0)
        _st(zero, mG.iterator + off, 8, 256)
        _st(zero, mV.iterator + off, 8, 256)
        x = cute.make_rmem_tensor(cute.make_layout((8, 1), stride=(1, 8)), BFloat16)
        for i in cutlass.range_constexpr(8):
            gb = g[i].to(BFloat16).to(Float32)
            sg = Float32(1.0) / (Float32(1.0) + cute.math.exp2(-gb * Float32(LOG2_E), fastmath=True))
            sg = sg.to(BFloat16).to(Float32)
            x[i] = (v[i].to(BFloat16).to(Float32) * sg).to(BFloat16)
        _st(x, mX.iterator + off, 8, 128)
        self._ev(3)

