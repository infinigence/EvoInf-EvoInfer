"""Kernels specific to the shared-layer (no-indexer) boundary.

`kernels.py` is the sibling full-layer task's kernel file, verbatim (same machine, same engine
kernels; its indexer classes are simply never compiled here). This file adds the two pieces the
shared layer needs instead:
"""
from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Float8E4M3FN, Int32
from cutlass.cute.experimental import iket as _iket

IKET = False

from . import kernels as K
from .kernels import (WARP, MlaQuery, Bf16Gemm, block_sum, packed_act_index, pdl_start, pdl_start_tf,
                      _bf16_mma_op, _fp8_mma_op, _lane_rows,
                      LDSM_T_B8, FP8_MAX, MMA_ROWS_A, MMA_ROWS_B, MMA_K, fp8x4_word)


class PadSingleRow:

    def __init__(self, hidden: int, topk: int, rows: int = 2):
        assert rows >= 2
        self.hidden, self.topk, self.rows = hidden, topk, rows
        self.block = 256

    @cute.jit
    def __call__(self, hidden: cute.Tensor, positions: cute.Tensor, selection: cute.Tensor,
                 hidden_pad: cute.Tensor, positions_pad: cute.Tensor, selection_pad: cute.Tensor, stream):
        self.kernel(hidden, positions, selection, hidden_pad, positions_pad, selection_pad).launch(
            grid=[cute.ceil_div(self.hidden + self.topk, self.block), 1, 1],
            block=[self.block, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, hidden: cute.Tensor, positions: cute.Tensor, selection: cute.Tensor,
               hidden_pad: cute.Tensor, positions_pad: cute.Tensor, selection_pad: cute.Tensor):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        offset = block * self.block + thread
        if offset < self.hidden:
            value = hidden[offset]
            for r in cutlass.range_constexpr(self.rows):
                hidden_pad[r * self.hidden + offset] = value
        elif offset < self.hidden + self.topk:
            slot = offset - self.hidden
            token = selection[slot]
            for r in cutlass.range_constexpr(self.rows):
                selection_pad[r * self.topk + slot] = token
        if offset == 0:
            position = positions[0]
            for r in cutlass.range_constexpr(self.rows):
                positions_pad[r] = position


class RmsNorm:
    """pre = bf16(rmsnorm(hidden, norm_in, eps)), written row-major [M, K]; gemm_qkv reads it directly.

    One `block`-thread block per row; thread t owns columns t + j * block (PER = K / block elements).
    The row's sum of squares is one block reduction. Norm weight `nw` is float32 (the reference's
    P['norm_in']). `block` < 1024 changes the float32 association of the row's sum of squares (more
    serial squares per thread, fewer warp partials) -- same deviation class, NOT bit-equal across
    block sizes.
    """

    def __init__(self, M: int, K: int, eps: float, block: int = 1024):
        assert K % block == 0 and K % 128 == 0 and block % 128 == 0 and 128 <= block <= 1024
        self.M, self.K, self.eps, self.BLOCK = M, K, eps, block
        self.WARPS = block // 32
        self.PER = K // block
        self.G = K // 128

    @cute.jit
    def __call__(self, x: cute.Tensor, nw: cute.Tensor, y: cute.Tensor, stream):
        self.kernel(x, nw, y).launch(grid=[self.M, 1, 1], block=[self.BLOCK, 1, 1], stream=stream,
                                     use_pdl=K.PDL)

    @cute.kernel
    def kernel(self, x: cute.Tensor, nw: cute.Tensor, y: cute.Tensor):
        pdl_start()
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        buf_ss = smem.allocate_tensor(Float32, cute.make_layout((self.WARPS,)), byte_alignment=8)
        xs = []
        sq = Float32(0.0)
        for j in cutlass.range_constexpr(self.PER):
            v = x[m * self.K + t + j * self.BLOCK].to(Float32)
            xs.append(v)
            sq = sq + v * v
        tot = block_sum(sq, buf_ss, self.WARPS)
        r = cute.math.rsqrt(tot / Float32(float(self.K)) + Float32(self.eps))
        for j in cutlass.range_constexpr(self.PER):
            c = t + j * self.BLOCK
            y[m * self.K + c] = ((xs[j] * r) * nw[c]).to(BFloat16)


class RmsInv:
    """    The per-column weight `norm_in` commutes into the qkv contraction and is folded into the
    UMMA gemm's weight at setup (candidate/__init__.py); what cannot commute is this per-row
    scalar, which Bf16GemmUN multiplies into its FP32 accumulator before the BF16 cast. Same
    float32 sum-of-squares association as RmsNorm at the same block size.
    """

    def __init__(self, M: int, K: int, eps: float, block: int = 1024):
        assert K % block == 0 and 128 <= block <= 1024
        self.M, self.K, self.eps, self.BLOCK = M, K, eps, block
        self.WARPS = block // 32
        self.PER = K // block

    @cute.jit
    def __call__(self, x: cute.Tensor, inv: cute.Tensor, stream):
        self.kernel(x, inv).launch(grid=[self.M, 1, 1], block=[self.BLOCK, 1, 1], stream=stream,
                                   use_pdl=K.PDL)

    @cute.kernel
    def kernel(self, x: cute.Tensor, inv: cute.Tensor):
        pdl_start()
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        buf_ss = smem.allocate_tensor(Float32, cute.make_layout((self.WARPS,)), byte_alignment=8)
        sq = Float32(0.0)
        for j in cutlass.range_constexpr(self.PER):
            v = x[m * self.K + t + j * self.BLOCK].to(Float32)
            sq = sq + v * v
        tot = block_sum(sq, buf_ss, self.WARPS)
        if t == 0:
            inv[m] = cute.math.rsqrt(tot / Float32(float(self.K)) + Float32(self.eps))


class RmsInvP(RmsInv):

    @cute.kernel
    def kernel(self, x: cute.Tensor, inv: cute.Tensor):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        buf_ss = smem.allocate_tensor(Float32, cute.make_layout((self.WARPS,)), byte_alignment=8)
        xs = []
        for j in cutlass.range_constexpr(self.PER):
            xs.append(x[m * self.K + t + j * self.BLOCK].to(Float32))
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()              # only the inv store below touches this call's buffers
        sq = Float32(0.0)
        for j in cutlass.range_constexpr(self.PER):
            sq = sq + xs[j] * xs[j]
        tot = block_sum(sq, buf_ss, self.WARPS)
        if t == 0:
            inv[m] = cute.math.rsqrt(tot / Float32(float(self.K)) + Float32(self.eps))


class RmsNormW:

    def __init__(self, M: int, K: int, eps: float, block: int = 768):
        assert block % 32 == 0 and K % 128 == 0
        warps = block // 32
        assert (K // 128) % warps == 0
        self.M, self.K, self.eps, self.BLOCK, self.WARPS = M, K, eps, block, warps
        self.G = K // 128
        self.GPW = self.G // warps
        self.tf = False                                          # per-kernel trigger-first (build.py, TUNE tf bit 1)

    @cute.jit
    def __call__(self, x: cute.Tensor, nw: cute.Tensor, y: cute.Tensor, stream):
        self.kernel(x, nw, y).launch(grid=[self.M, 1, 1], block=[self.BLOCK, 1, 1], stream=stream,
                                     use_pdl=K.PDL)

    @cute.kernel
    def kernel(self, x: cute.Tensor, nw: cute.Tensor, y: cute.Tensor):
        pdl_start_tf(self.tf)
        m, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        buf_ss = smem.allocate_tensor(Float32, cute.make_layout((self.WARPS,)), byte_alignment=8)
        xvs = []
        sq = Float32(0.0)
        for j in cutlass.range_constexpr(self.GPW):
            k0 = (warp * self.GPW + j) * 128 + lane * 4
            xv = cute.make_rmem_tensor((4,), BFloat16)
            cute.autovec_copy(cute.make_tensor((x.iterator + m * self.K + k0).align(8), cute.make_layout((4,))), xv)
            for c in cutlass.range_constexpr(4):
                v = xv[c].to(Float32)
                xvs.append(v)
                sq = sq + v * v
        tot = block_sum(sq, buf_ss, self.WARPS)
        r = cute.math.rsqrt(tot / Float32(float(self.K)) + Float32(self.eps))
        for j in cutlass.range_constexpr(self.GPW):
            g = warp * self.GPW + j
            k0 = g * 128 + lane * 4
            nv = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((nw.iterator + k0).align(16), cute.make_layout((4,))), nv)
            base = m * self.K + k0                               # four consecutive columns of the row-major output
            for c in cutlass.range_constexpr(4):
                y[base + c] = ((xvs[j * 4 + c] * r) * nv[c]).to(BFloat16)


class RmsNormWP(RmsNormW):
    """    `level` (TUNE rmsw_pf) says HOW MUCH of the body is hoisted ahead of the wait. Every level
    executes exactly the same instructions in the same order on the same values; only the
    position of `griddepcontrol.wait` inside that sequence moves, so all of them are
    bit-identical to RmsNormW.
    """

    level = 1
    vst = False

    @cute.kernel
    def kernel(self, x: cute.Tensor, nw: cute.Tensor, y: cute.Tensor):
        if cutlass.const_expr(IKET):
            _iket.range_push("rn_life")
            _iket.range_push("rn_load")
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        m, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        buf_ss = smem.allocate_tensor(Float32, cute.make_layout((self.WARPS,)), byte_alignment=8)
        xrs = []
        nrs = []
        for j in cutlass.range_constexpr(self.GPW):
            k0 = (warp * self.GPW + j) * 128 + lane * 4
            xv = cute.make_rmem_tensor((4,), BFloat16)
            cute.autovec_copy(cute.make_tensor((x.iterator + m * self.K + k0).align(8), cute.make_layout((4,))), xv)
            xrs.append(xv)
            nv = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((nw.iterator + k0).align(16), cute.make_layout((4,))), nv)
            nrs.append(nv)
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("rn_wait")
        if cutlass.const_expr(K.PDL and self.level < 2):
            cute.arch.griddepcontrol_wait()             # only the stores below touch buffers of this call
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("rn_reduce")
        xvs = []
        sq = Float32(0.0)
        for j in cutlass.range_constexpr(self.GPW):
            for c in cutlass.range_constexpr(4):
                v = xrs[j][c].to(Float32)
                xvs.append(v)
                sq = sq + v * v
        tot = block_sum(sq, buf_ss, self.WARPS)
        r = cute.math.rsqrt(tot / Float32(float(self.K)) + Float32(self.eps))
        if cutlass.const_expr(K.PDL and self.level == 2):
            cute.arch.griddepcontrol_wait()             # reduction hoisted; only the stores stay behind the wait
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("rn_store")
        for j in cutlass.range_constexpr(self.GPW):
            g = warp * self.GPW + j
            k0 = g * 128 + lane * 4
            base = m * self.K + k0                               # four consecutive columns of the row-major output
            if cutlass.const_expr(self.vst):
                yv = cute.make_rmem_tensor((4,), BFloat16)
                for c in cutlass.range_constexpr(4):
                    yv[c] = ((xvs[j * 4 + c] * r) * nrs[j][c]).to(BFloat16)
                cute.autovec_copy(yv, cute.make_tensor((y.iterator + base).align(8), cute.make_layout((4,))))
            else:
                for c in cutlass.range_constexpr(4):
                    y[base + c] = ((xvs[j * 4 + c] * r) * nrs[j][c]).to(BFloat16)
        if cutlass.const_expr(K.PDL and self.level == 3):
            # whole body hoisted: the wait now only holds the grid's RETIREMENT, so the
            # downstream gemm_qkv starts exactly when it does today while this kernel's work
            # has already run alongside the previous call's gemm_o.
            cute.arch.griddepcontrol_wait()
        # level 4 emits NO wait: the grid retires on its own body, so gemm_qkv's DMA_B stops
        # inheriting a whole grid's dispatch-and-retire latency behind the previous call's gemm_o.
        # See the class docstring for the dependency argument that makes this legal.
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_pop()


class RmsNormWF(RmsNormWP):
    """      - NO wait at the top. `x` (`hidden`) and `nw` are graph inputs and `pre` is this call's scratch whose only
        earlier reader, the previous call's gemm_qkv, completed before this graph replay began (RmsNormWP's level-3
        argument); a top wait would in any case DEADLOCK, because the primary is the very GEMM waiting on us.
      - After the stores: a CTA barrier, then thread 0 fences at gpu scope and acq_rel-increments the arrival
        counter `sem[flag_off]` (one Int32 on its own 128-byte line at the tail of the qkv split-K scratch, zeroed
        at setup and re-armed by the GEMM's last CTA every call); the LAST block to arrive fences again and stores
        the ready word on eight separate lines, which the GEMM's DMA_B warps poll (Bf16GemmU, flag_wait) before
        their B TMA loads read the `pre` rows.
      - A TRAILING griddepcontrol.wait: the grid retires only after gemm_qkv (its primary) completes, so gemm_q2's
        wait on THIS grid's completion transitively implies gemm_qkv's completion and the visibility of `u`.
        Deadlock-free: the flag is released before the wait, and the GEMM fires launch_dependents at its top.

    `src_rows` (the padded M = 1 plan: 1): block m reads row min(m, src_rows - 1) of `x` -- the UNPADDED single row
    -- so the flag chain has no dependency on pad_single_row's copy of `hidden`; 0 = row m (the plain M).
    """

    src_rows = 0
    flag_off = 0                                             # set by build.py: the flag word's index in `sem`

    def __init__(self, M: int, K: int, eps: float, block: int = 768, src_rows: int = 0):
        super().__init__(M, K, eps, block)
        assert src_rows == 0 or 1 <= src_rows <= M
        self.src_rows = int(src_rows)

    @cute.jit
    def __call__(self, x: cute.Tensor, nw: cute.Tensor, y: cute.Tensor, sem: cute.Tensor, stream):
        self.kernel(x, nw, y, sem).launch(grid=[self.M, 1, 1], block=[self.BLOCK, 1, 1], stream=stream,
                                          use_pdl=K.PDL)

    @cute.kernel
    def kernel(self, x: cute.Tensor, nw: cute.Tensor, y: cute.Tensor, sem: cute.Tensor):
        if cutlass.const_expr(IKET):
            _iket.range_push("rn_life")
            _iket.range_push("rn_load")
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()     # as RmsNormWP: gemm_q2 may launch and prefetch
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        if cutlass.const_expr(self.src_rows > 0):
            ms = m if m < self.src_rows else Int32(self.src_rows - 1)
        else:
            ms = m
        smem = cutlass.utils.SmemAllocator()
        buf_ss = smem.allocate_tensor(Float32, cute.make_layout((self.WARPS,)), byte_alignment=8)
        xrs = []
        nrs = []
        for j in cutlass.range_constexpr(self.GPW):
            k0 = (warp * self.GPW + j) * 128 + lane * 4
            xv = cute.make_rmem_tensor((4,), BFloat16)
            cute.autovec_copy(cute.make_tensor((x.iterator + ms * self.K + k0).align(8), cute.make_layout((4,))), xv)
            xrs.append(xv)
            nv = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((nw.iterator + k0).align(16), cute.make_layout((4,))), nv)
            nrs.append(nv)
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("rn_reduce")
        xvs = []
        sq = Float32(0.0)
        for j in cutlass.range_constexpr(self.GPW):
            for c in cutlass.range_constexpr(4):
                v = xrs[j][c].to(Float32)
                xvs.append(v)
                sq = sq + v * v
        tot = block_sum(sq, buf_ss, self.WARPS)
        r = cute.math.rsqrt(tot / Float32(float(self.K)) + Float32(self.eps))
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("rn_store")
        for j in cutlass.range_constexpr(self.GPW):
            g = warp * self.GPW + j
            k0 = g * 128 + lane * 4
            base = m * self.K + k0                               # four consecutive columns of the row-major output
            for c in cutlass.range_constexpr(4):
                y[base + c] = ((xvs[j * 4 + c] * r) * nrs[j][c]).to(BFloat16)
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("rn_flag")
        cute.arch.barrier()                                  # every thread's `pre` stores of this block are issued
        if t == 0:
            cute.arch.fence_acq_rel_gpu()                    # release the block's stores at gpu scope (cumulative)
            arrived = cute.arch.atomic_add(sem.iterator + self.flag_off, Int32(1), sem="acq_rel", scope="gpu")
            if arrived == Int32(self.M - 1):
                # v2: the LAST block publishes the ready word on eight lines (Bf16GemmU.flag_copies); its acq_rel
                # increment acquired every earlier block's release, and the fence orders that before the stores
                cute.arch.fence_acq_rel_gpu()
                for i in cutlass.range_constexpr(K.Bf16GemmU.flag_copies):
                    sem[self.flag_off + 96 + i * 32] = Int32(1)
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("rn_tail_wait")
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                  # retire only after gemm_qkv completes (docstring)
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_pop()


class LatentNorms2W:
    """LatentNorms2 with RmsNormW's warp-owned-group idiom. Same launch shape (two blocks per
    row, even block = q, odd block = k | rope) but `block` threads instead of 1024:

    The float32 association of both sums of squares differs from LatentNorms2 (4 serial squares
    per thread, fewer warp partials) -- RmsNormW's deviation class, judged by the precision
    report; every cast / store formula is LatentNorms2's. Every shared slot is written once
    (SHARED-SLOT RULE).
    """

    def __init__(self, M: int, q_lora: int, kv_lora: int, rope: int, eps: float, kv_row: int, block: int = 512,
                 qfold: bool = False, cache_rows: int = None):
        self.qfold = bool(qfold)
        self.cache_rows = M if cache_rows is None else cache_rows
        assert 1 <= self.cache_rows <= M
        warps = block // 32
        assert block % 32 == 0 and q_lora % 128 == 0 and (q_lora // 128) % warps == 0
        assert kv_lora % 128 == 0 and kv_lora // 4 + rope <= block and rope % 2 == 0
        assert (q_lora + kv_lora) % 2 == 0
        self.M, self.q_lora, self.kv_lora, self.rope, self.eps, self.kv_row = M, q_lora, kv_lora, rope, eps, kv_row
        self.width = q_lora + kv_lora + rope
        self.qb = q_lora // 128
        self.BLOCK, self.WARPS = block, warps
        self.GPW = self.qb // warps
        self.KT = kv_lora // 4
        self.tf = False                                          # per-kernel trigger-first (build.py, TUNE tf bit 2)

    @cute.jit
    def __call__(self, u: cute.Tensor, nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
                 ql: cute.Tensor, kv8: cute.Tensor, stream):
        self.kernel(u, nw, cos_sin, pos, ql, kv8).launch(
            grid=[self.M * 2, 1, 1], block=[self.BLOCK, 1, 1], stream=stream, use_pdl=K.PDL)

    @cute.kernel
    def kernel(self, u: cute.Tensor, nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
               ql: cute.Tensor, kv8: cute.Tensor):
        pdl_start_tf(self.tf)
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        buf_ss = smem.allocate_tensor(Float32, cute.make_layout((self.WARPS,)), byte_alignment=8)
        m = bidx // 2
        is_q = (bidx - m * 2) == 0
        if is_q:                                            # block-uniform branch: barriers stay collective
            self.q_body(m, lane, warp, u, nw, ql, buf_ss)
        else:
            if cutlass.const_expr(self.cache_rows == self.M):
                self.k_body(m, t, u, nw, cos_sin, pos, kv8, buf_ss)
            elif m < self.cache_rows:
                self.k_body(m, t, u, nw, cos_sin, pos, kv8, buf_ss)

    @cute.jit
    def q_body(self, m: Int32, lane: Int32, warp: Int32, u: cute.Tensor, nw: cute.Tensor,
               ql: cute.Tensor, buf_ss: cute.Tensor):
        xvs = []
        sq = Float32(0.0)
        for j in cutlass.range_constexpr(self.GPW):
            k0 = (warp * self.GPW + j) * 128 + lane * 4
            xv = cute.make_rmem_tensor((4,), BFloat16)
            cute.autovec_copy(cute.make_tensor((u.iterator + m * self.width + k0).align(8), cute.make_layout((4,))), xv)
            for c in cutlass.range_constexpr(4):
                v = xv[c].to(Float32)
                xvs.append(v)
                sq = sq + v * v
        tot = block_sum(sq, buf_ss, self.WARPS)
        r = cute.math.rsqrt(tot / Float32(float(self.q_lora)) + Float32(self.eps))
        if cutlass.const_expr(self.qfold):
            if warp == 0 and lane == 0:                     # ql is the [M] float32 1/rms buffer
                ql[m] = r
        else:
            for j in cutlass.range_constexpr(self.GPW):
                g = warp * self.GPW + j
                k0 = g * 128 + lane * 4
                nv = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((nw.iterator + k0).align(16), cute.make_layout((4,))), nv)
                ys = []
                for c in cutlass.range_constexpr(4):
                    ys.append(((xvs[j * 4 + c] * r) * nv[c]).to(BFloat16).to(Float32))
                base = m * self.q_lora + k0                 # four consecutive columns of the row-major q latent
                for c in cutlass.range_constexpr(4):
                    ql[base + c] = ys[c].to(BFloat16)

    @cute.jit
    def k_body(self, m: Int32, t: Int32, u: cute.Tensor, nw: cute.Tensor, cos_sin: cute.Tensor,
               pos: cute.Tensor, kv8: cute.Tensor, buf_ss: cute.Tensor):
        is_kv = t < self.KT
        kt = t if is_kv else 0
        c0 = self.q_lora + kt * 4
        xv = cute.make_rmem_tensor((4,), BFloat16)
        cute.autovec_copy(cute.make_tensor((u.iterator + m * self.width + c0).align(8), cute.make_layout((4,))), xv)
        sq = Float32(0.0)
        for c in cutlass.range_constexpr(4):
            v = xv[c].to(Float32)
            sq = sq + v * v
        sq = sq if is_kv else Float32(0.0)
        tot = block_sum(sq, buf_ss, self.WARPS)
        r = cute.math.rsqrt(tot / Float32(float(self.kv_lora)) + Float32(self.eps))
        p = pos[m].to(Int32)
        # rope: pair (2j, 2j+1); the row base and the region base are even, so partner = i ^ 1
        is_r = (t >= self.KT) & (t < self.KT + self.rope)
        rc = (t - self.KT) if is_r else 0
        i0 = m * self.width + self.q_lora + self.kv_lora + rc
        x0 = u[i0].to(Float32)
        other = u[i0 ^ 1].to(Float32)
        j = rc >> 1
        cosv = cos_sin[p * self.rope + j]
        sinv = cos_sin[p * self.rope + self.rope // 2 + j]
        rot = (x0 * cosv - other * sinv) if (rc & 1) == 0 else (other * sinv + x0 * cosv)
        if is_kv:
            nv = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((nw.iterator + c0).align(16), cute.make_layout((4,))), nv)
            for c in cutlass.range_constexpr(4):
                y = ((xv[c].to(Float32) * r) * nv[c]).to(BFloat16).to(Float32)
                kv8[p * self.kv_row + kt * 4 + c] = y.to(Float8E4M3FN)
        if is_r:
            kv8[p * self.kv_row + self.kv_lora + rc] = rot.to(Float8E4M3FN)


class FusedKcMla:
    """The w_kc GEMM writing the attention query's absorbed columns as FP8 directly into the lane-packed
    query operand (Bf16Gemm with fp8_row, reading the per-head query `v` in place through a strided view)
    + the query's rotary columns (MlaQuery.rope_body). 128-thread blocks; roles by block index:
    [kc tiles | rope]. FusedIndexKcMla without the indexer and without the forced selection."""

    def __init__(self, gem: Bf16Gemm, mla: MlaQuery):
        assert WARP * gem.segs == 128 and gem.fp8_row == mla.row and gem.batch == mla.H
        self.gem, self.mla = gem, mla
        self.n_kc = gem.blocks
        self.rope_threads = mla.M * mla.H * mla.rope
        self.n_rope = (self.rope_threads + 127) // 128
        self.tf = False                                          # per-kernel trigger-first (build.py, TUNE tf bit 4; gem.tf is set to the same bit)

    @cute.jit
    def __call__(self, Wb: cute.Tensor, v: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
                 mq8: cute.Tensor, stream):
        tmb = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(Wb, v, cos_sin, pos, mq8, tmb).launch(
            grid=[self.n_kc + self.n_rope, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=K.PDL)

    @cute.kernel
    def kernel(self, Wb: cute.Tensor, v: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
               mq8: cute.Tensor, tmb: cute.TiledMma):
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if bidx < self.n_kc:
            if cutlass.const_expr(self.gem.tin):
                self.gem.body_tin(bidx, Wb, v, mq8, tmb)         # in-block tail rows (TUNE tin bit 16)
            elif cutlass.const_expr(self.gem.tail):
                if bidx >= self.gem.main_blocks:                 # appended tail-row GEMV blocks (TUNE tail bit 16)
                    pdl_start_tf(self.tf)
                    self.gem.body_tail(bidx - self.gem.main_blocks, Wb, v, mq8, tmb)
                elif cutlass.const_expr(K.PDL and K.PDL_GEMM_PF):
                    self.gem.body_pf(bidx, Wb, v, mq8, tmb)
                else:
                    pdl_start_tf(self.tf)
                    self.gem.body(bidx, Wb, v, mq8, tmb)
            elif cutlass.const_expr(self.gem.rgfuse):
                if cutlass.const_expr(K.PDL and K.PDL_GEMM_PF):
                    self.gem.body_pf_fused(bidx, Wb, v, mq8, tmb)
                else:
                    pdl_start_tf(self.tf)
                    self.gem.body_fused(bidx, Wb, v, mq8, tmb)
            elif cutlass.const_expr(K.PDL and K.PDL_GEMM_PF):
                self.gem.body_pf(bidx, Wb, v, mq8, tmb)          # w_kc fragments before the PDL wait
            else:
                pdl_start_tf(self.tf)
                self.gem.body(bidx, Wb, v, mq8, tmb)
        else:
            pdl_start_tf(self.tf)
            flat = (bidx - self.n_kc) * 128 + t
            if flat < self.rope_threads:
                self.mla.rope_body(flat, v, cos_sin, pos, mq8)


class FusedKcMlaSwap:
    """Swapped-operand kc tiles plus the existing RoPE blocks, one launch."""

    def __init__(self, gem: K.Bf16GemmKcSwap, mla: MlaQuery):
        assert WARP * gem.segs == 128 and gem.fp8_row == mla.row and gem.batch == mla.H
        self.gem, self.mla = gem, mla
        self.n_kc = gem.blocks
        self.rope_threads = mla.M * mla.H * mla.rope
        self.n_rope = (self.rope_threads + 127) // 128

    @cute.jit
    def __call__(self, Wb: cute.Tensor, v: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
                 mq8: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(Wb, v, cos_sin, pos, mq8, tm).launch(
            grid=[self.n_kc + self.n_rope, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=K.PDL)

    @cute.kernel
    def kernel(self, Wb: cute.Tensor, v: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
               mq8: cute.Tensor, tm: cute.TiledMma):
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if bidx < self.n_kc:
            self.gem.body(bidx, Wb, v, mq8, tm)
        else:
            pdl_start_tf(False)
            flat = (bidx - self.n_kc) * 128 + t
            if flat < self.rope_threads:
                self.mla.rope_body(flat, v, cos_sin, pos, mq8)


class AttnValuesTP(K.AttnValuesT):

    @cute.kernel
    def kernel(self, D: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        row = bidx // self.tiles
        dt = bidx - row * self.tiles
        m = row
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        d0 = dt * MMA_ROWS_A + row0
        d1 = dt * MMA_ROWS_A + row1
        smem = cutlass.utils.SmemAllocator()
        # stage: per warp seg_kb chunks x 32 tokens x 16 bytes, every word written once per launch (SHARED-SLOT RULE)
        stage = smem.allocate_tensor(Int32, cute.make_layout((self.segs * self.seg_kb * 128,)), byte_alignment=16)
        r32 = cute.make_rmem_tensor((4,), Int32)
        rA = cute.make_tensor(cute.recast_ptr(r32.iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(D.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
        dummy = cute.make_tensor(D.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
        rCs = []
        for dg in cutlass.range_constexpr(self.digits):
            rc = tm.make_fragment_C(thr.partition_C(dummy))
            rc.fill(0.0)
            rCs.append(rc)
        p = pos[m].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        chunks = (count + (MMA_K - 1)) // MMA_K
        first = seg * self.seg_kb
        n = chunks - first
        n = n if n > 0 else Int32(0)
        n = n if n < self.seg_kb else Int32(self.seg_kb)
        # 1. the token index of every (chunk, lane); 2. the 16 latent bytes of that token; 3. the warp's
        # stage -- all BEFORE the wait (inputs + rows four grids back). Invalid slots (sel < 0) read row 0.
        svs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            svs.append(sel[m * self.topk + (first + jj) * MMA_K + lane])
        wvs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            sv = svs[jj]
            src = cute.make_tensor((kv32.iterator + ((sv if sv > 0 else 0) * (self.row // 4) + dt * (MMA_ROWS_A // 4))).align(16),
                                   cute.make_layout((4,)))
            wv = cute.make_rmem_tensor((4,), Int32)
            cute.autovec_copy(src, wv)
            wvs.append(wv)
        wbase = seg * (self.seg_kb * 128)
        for jj in cutlass.range_constexpr(self.seg_kb):
            dst = cute.make_tensor((stage.iterator + (wbase + jj * 128 + lane * 4)).align(16), cute.make_layout((4,)))
            cute.autovec_copy(wvs[jj], dst)
        cute.arch.sync_warp()
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                     # only the digit planes are the producer's data
        for jj in cutlass.range_constexpr(self.seg_kb):
            if jj < n:                                  # warp-uniform (seg and pos[m] only): ldmatrix / mma stay collective
                addr = (stage.iterator + (wbase + jj * 128 + lane * 4)).toint()
                w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[addr])
                r32[0] = w0
                r32[1] = w1
                r32[2] = w2
                r32[3] = w3
                kb = first + jj
                for dg in cutlass.range_constexpr(self.digits):
                    srcB = cute.make_tensor((D.iterator + (m * self.digits + dg) * self.packed + (kb * WARP + lane) * 8).align(8),
                                            cute.make_layout(((4, 2), 1, 1)))
                    cute.autovec_copy(srcB, rB)
                    cute.gemm(tm, rCs[dg], rA, rB, rCs[dg])
        vals = []
        for a in cutlass.range_constexpr(2):
            for bb in cutlass.range_constexpr(2):
                val = rCs[0][((a, bb), 0, 0)]
                for dg in cutlass.range_constexpr(1, self.digits):
                    val = val + rCs[dg][((a, bb), 0, 0)] * Float32(1.0 / 16.0 ** dg)
                vals.append(val)
        if cutlass.const_expr(self.segs > 1):
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base4 = (seg * WARP + lane) * 4
            for i in cutlass.range_constexpr(4):
                part[base4 + i] = vals[i]
            cute.arch.barrier()
        inv = Float32(1.0 / FP8_MAX)
        if seg == 0:                                    # only warp 0 combines and writes; the others are done
            for a in cutlass.range_constexpr(2):
                for bb in cutlass.range_constexpr(2):
                    acc = vals[a * 2 + bb]
                    if cutlass.const_expr(self.segs > 1):
                        acc = Float32(0.0)
                        for sg in cutlass.range_constexpr(self.segs):
                            acc = acc + part[(sg * WARP + lane) * 4 + a * 2 + bb]
                    hh = h0 if a == 0 else h1
                    dd = d0 if bb == 0 else d1
                    compp[row * (self.H * self.latent) + hh * self.latent + dd] = (acc * inv).to(BFloat16)


class AttnValuesTPH(AttnValuesTP):
    """AttnValuesTP with EVERY post-wait load hoisted ahead of the MMA chain (sibling notes rule 6:
    a branch between a load and the MMA that consumes it stops ptxas from hoisting the next
    iteration's loads). After `griddepcontrol.wait` all seg_kb x digits probability-digit fragments
    are loaded from global memory at once (unconditional -- indices stay inside the topk-sized
    planes; garbage beyond `count` feeds only MMAs that the warp-uniform guard skips) and all
    seg_kb ldmatrix transposes run back to back; only the MMAs keep the `jj < n` guard. Same
    products, same accumulation order as AttnValuesTP (bit-identical): the guard still skips
    exactly the same MMAs, and skipped accumulators stay zero.
    LDSM_PRE (AttnValuesTPH2, values_kind = 7): the ldmatrix transposes read only this warp's own
    staged smem (written above, ordered by sync_warp), so they do not need the producer's data at
    all and run BEFORE `griddepcontrol.wait`; only the digit loads remain behind it."""

    LDSM_PRE = False

    @cute.kernel
    def kernel(self, D: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        row = bidx // self.tiles
        dt = bidx - row * self.tiles
        m = row
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        d0 = dt * MMA_ROWS_A + row0
        d1 = dt * MMA_ROWS_A + row1
        smem = cutlass.utils.SmemAllocator()
        stage = smem.allocate_tensor(Int32, cute.make_layout((self.segs * self.seg_kb * 128,)), byte_alignment=16)
        dummy = cute.make_tensor(D.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
        rCs = []
        for dg in cutlass.range_constexpr(self.digits):
            rc = tm.make_fragment_C(thr.partition_C(dummy))
            rc.fill(0.0)
            rCs.append(rc)
        p = pos[m].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        chunks = (count + (MMA_K - 1)) // MMA_K
        first = seg * self.seg_kb
        n = chunks - first
        n = n if n > 0 else Int32(0)
        n = n if n < self.seg_kb else Int32(self.seg_kb)
        # gather before the wait: token indices, row words, warp stage (inputs + rows four grids back)
        svs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            svs.append(sel[m * self.topk + (first + jj) * MMA_K + lane])
        wvs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            sv = svs[jj]
            src = cute.make_tensor((kv32.iterator + ((sv if sv > 0 else 0) * (self.row // 4) + dt * (MMA_ROWS_A // 4))).align(16),
                                   cute.make_layout((4,)))
            wv = cute.make_rmem_tensor((4,), Int32)
            cute.autovec_copy(src, wv)
            wvs.append(wv)
        wbase = seg * (self.seg_kb * 128)
        for jj in cutlass.range_constexpr(self.seg_kb):
            dst = cute.make_tensor((stage.iterator + (wbase + jj * 128 + lane * 4)).align(16), cute.make_layout((4,)))
            cute.autovec_copy(wvs[jj], dst)
        cute.arch.sync_warp()
        r32s = []
        if cutlass.const_expr(self.LDSM_PRE):                   # own smem only -- no producer data needed
            for jj in cutlass.range_constexpr(self.seg_kb):
                addr = (stage.iterator + (wbase + jj * 128 + lane * 4)).toint()
                w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[addr])
                r32 = cute.make_rmem_tensor((4,), Int32)
                r32[0] = w0
                r32[1] = w1
                r32[2] = w2
                r32[3] = w3
                r32s.append(r32)
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                     # only the digit planes are the producer's data
        # 1. ALL digit fragments of this warp's chunks, one burst of independent global loads
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = first + jj
            for dg in cutlass.range_constexpr(self.digits):
                rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(D.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
                srcB = cute.make_tensor((D.iterator + (m * self.digits + dg) * self.packed + (kb * WARP + lane) * 8).align(8),
                                        cute.make_layout(((4, 2), 1, 1)))
                cute.autovec_copy(srcB, rb)
                rBs.append(rb)
        # 2. all ldmatrix transposes of the staged value bytes (pre-wait under LDSM_PRE)
        if cutlass.const_expr(not self.LDSM_PRE):
            for jj in cutlass.range_constexpr(self.seg_kb):
                addr = (stage.iterator + (wbase + jj * 128 + lane * 4)).toint()
                w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[addr])
                r32 = cute.make_rmem_tensor((4,), Int32)
                r32[0] = w0
                r32[1] = w1
                r32[2] = w2
                r32[3] = w3
                r32s.append(r32)
        # 3. the MMA chain; only it keeps the warp-uniform validity guard
        for jj in cutlass.range_constexpr(self.seg_kb):
            if jj < n:
                rA = cute.make_tensor(cute.recast_ptr(r32s[jj].iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
                for dg in cutlass.range_constexpr(self.digits):
                    cute.gemm(tm, rCs[dg], rA, rBs[jj * self.digits + dg], rCs[dg])
        vals = []
        for a in cutlass.range_constexpr(2):
            for bb in cutlass.range_constexpr(2):
                val = rCs[0][((a, bb), 0, 0)]
                for dg in cutlass.range_constexpr(1, self.digits):
                    val = val + rCs[dg][((a, bb), 0, 0)] * Float32(1.0 / 16.0 ** dg)
                vals.append(val)
        if cutlass.const_expr(self.segs > 1):
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base4 = (seg * WARP + lane) * 4
            for i in cutlass.range_constexpr(4):
                part[base4 + i] = vals[i]
            cute.arch.barrier()
        inv = Float32(1.0 / FP8_MAX)
        if seg == 0:                                    # only warp 0 combines and writes; the others are done
            for a in cutlass.range_constexpr(2):
                for bb in cutlass.range_constexpr(2):
                    acc = vals[a * 2 + bb]
                    if cutlass.const_expr(self.segs > 1):
                        acc = Float32(0.0)
                        for sg in cutlass.range_constexpr(self.segs):
                            acc = acc + part[(sg * WARP + lane) * 4 + a * 2 + bb]
                    hh = h0 if a == 0 else h1
                    dd = d0 if bb == 0 else d1
                    compp[row * (self.H * self.latent) + hh * self.latent + dd] = (acc * inv).to(BFloat16)


class AttnLogitsP(K.AttnLogits):

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, L: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // self.tiles
        tile = bidx - m * self.tiles
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        j0 = tile * MMA_ROWS_A + row0
        j1 = tile * MMA_ROWS_A + row1
        s0 = sel[m * self.topk + j0]
        s1 = sel[m * self.topk + j1]
        w0 = (s0 if s0 > 0 else 0) * (self.row // 4)
        w1 = (s1 if s1 > 0 else 0) * (self.row // 4)
        r32s = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            r32 = cute.make_rmem_tensor((4,), Int32)
            r32[0] = kv32[w0 + kb * 8 + (k0 >> 2)]
            r32[1] = kv32[w1 + kb * 8 + (k0 >> 2)]
            r32[2] = kv32[w0 + kb * 8 + (k1 >> 2)]
            r32[3] = kv32[w1 + kb * 8 + (k1 >> 2)]
            r32s.append(r32)
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                      # the FP8 query below comes from the producer grid
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(L.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            rA = cute.make_tensor(cute.recast_ptr(r32s[jj].iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
            srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8), cute.make_layout(((4, 2), 1, 1)))
            cute.autovec_copy(srcB, rB)
            cute.gemm(tm, rC, rA, rB, rC)
        self.combine_store(m, j0, j1, h0, h1, lane, seg, rC, L)


class AttnLogitsPH(AttnLogitsP):
    """AttnLogitsP with the post-wait FP8 query loads hoisted: the single reused rB fragment
    forced load->MMA->load serialization; here every chunk gets its own fragment and all seg_kb
    8-byte q8p loads issue in one burst right after `griddepcontrol.wait`, then the MMAs run back
    to back (vk6's recipe). Same products, same accumulation order (bit-identical)."""

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, L: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // self.tiles
        tile = bidx - m * self.tiles
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        j0 = tile * MMA_ROWS_A + row0
        j1 = tile * MMA_ROWS_A + row1
        s0 = sel[m * self.topk + j0]
        s1 = sel[m * self.topk + j1]
        w0 = (s0 if s0 > 0 else 0) * (self.row // 4)
        w1 = (s1 if s1 > 0 else 0) * (self.row // 4)
        r32s = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            r32 = cute.make_rmem_tensor((4,), Int32)
            r32[0] = kv32[w0 + kb * 8 + (k0 >> 2)]
            r32[1] = kv32[w1 + kb * 8 + (k0 >> 2)]
            r32[2] = kv32[w0 + kb * 8 + (k1 >> 2)]
            r32[3] = kv32[w1 + kb * 8 + (k1 >> 2)]
            r32s.append(r32)
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                      # the FP8 query below comes from the producer grid
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
            srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8), cute.make_layout(((4, 2), 1, 1)))
            cute.autovec_copy(srcB, rb)
            rBs.append(rb)
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(L.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        for jj in cutlass.range_constexpr(self.seg_kb):
            rA = cute.make_tensor(cute.recast_ptr(r32s[jj].iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
            cute.gemm(tm, rC, rA, rBs[jj], rC)
        self.combine_store(m, j0, j1, h0, h1, lane, seg, rC, L)


class AttnLogitsPHK(AttnLogitsP):
    """AttnLogitsPH for the kcu chain (TUNE kcu = 1, iteration 18): the lane-packed FP8 query
    operand does not exist -- gemm_kc is Bf16GemmUKc (one tcgen05 pass, no row groups), which
    writes the absorbed columns as row-major BF16 `absorbed` [M, H, kv_lora], and nothing
    computes the rope columns. Each lane rebuilds its own B fragments AFTER the wait from the
    packed layout's inverse (packed_act_index: fragment element (b, hf) of chunk kb = one head
    and column runs kA + b / kB + b -- read off thr.partition_B of an identity tensor, the
    _lane_rows idiom): columns < kv_lora convert the absorbed BF16 (4-wide vector loads),
    the rope columns recompute MlaQuery.rope_body's FP32 rotation from `v` / cos_sin / pos
    (identical arithmetic per (m, h, rc) in every tile block -- deterministic). Same pre-wait
    key gather, same MMA count and accumulation order as AttnLogitsPH. NOT bit-identical to
    the fused kc_mla chain: the absorbed path rounds the FP32 accumulator to BF16 before the
    FP8 cast (the reference's own intermediate) where fp8_row casts FP32 -> FP8 directly --
    the nfold/qfold deviation class, judged by the gates."""

    def __init__(self, M: int, H: int, row_bytes: int, topk: int, softmax_scale: float, segs: int,
                 valid_max: int, kv_lora: int, nope: int, rope: int, v_width: int):
        super().__init__(M, H, row_bytes, topk, softmax_scale, segs, valid_max, False)
        assert kv_lora % MMA_K == 0 and rope % 4 == 0 and kv_lora + rope == row_bytes
        self.kv_lora, self.nope, self.rope_n, self.v_width = kv_lora, nope, rope, v_width

    @cute.jit
    def __call__(self, absorbed: cute.Tensor, v: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
                 kv32: cute.Tensor, sel: cute.Tensor, L: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(absorbed, v, cos_sin, pos, kv32, sel, L, tm).launch(
            grid=[self.M * self.tiles, 1, 1], block=[WARP * self.segs, 1, 1], stream=stream,
            use_pdl=K.PDL and K.PDL_LOGITS)

    @cute.kernel
    def kernel(self, absorbed: cute.Tensor, v: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
               kv32: cute.Tensor, sel: cute.Tensor, L: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // self.tiles
        tile = bidx - m * self.tiles
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        j0 = tile * MMA_ROWS_A + row0
        j1 = tile * MMA_ROWS_A + row1
        s0 = sel[m * self.topk + j0]
        s1 = sel[m * self.topk + j1]
        w0 = (s0 if s0 > 0 else 0) * (self.row // 4)
        w1 = (s1 if s1 > 0 else 0) * (self.row // 4)
        r32s = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            r32 = cute.make_rmem_tensor((4,), Int32)
            r32[0] = kv32[w0 + kb * 8 + (k0 >> 2)]
            r32[1] = kv32[w1 + kb * 8 + (k0 >> 2)]
            r32[2] = kv32[w0 + kb * 8 + (k1 >> 2)]
            r32[3] = kv32[w1 + kb * 8 + (k1 >> 2)]
            r32s.append(r32)
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                      # `absorbed` comes from the producer grid
        # this lane's B-fragment coordinates: one head hq, column runs kA + b and kB + b (b < 4)
        idb = thr.partition_B(cute.make_identity_tensor((MMA_ROWS_B, MMA_K)))
        cb0 = idb[((0, 0), 0, 0)]
        cb1 = idb[((0, 1), 0, 0)]
        hq, kA, kB = cb0[0], cb0[1], cb1[1]
        frag_src = thr.partition_B(cute.make_tensor(cute.recast_ptr(kv32.iterator, dtype=Float8E4M3FN),
                                                    cute.make_layout((MMA_ROWS_B, MMA_K))))
        p = pos[m].to(Int32)
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            rb = tm.make_fragment_B(frag_src)
            if kb * MMA_K < self.kv_lora:                        # absorbed columns: BF16 -> FP8
                for hf in cutlass.range_constexpr(2):
                    ks = kb * MMA_K + (kA if hf == 0 else kB)
                    xv = cute.make_rmem_tensor((4,), BFloat16)
                    cute.autovec_copy(
                        cute.make_tensor(
                            (absorbed.iterator + ((m * self.H + hq) * self.kv_lora + ks)).align(8),
                            cute.make_layout((4,))), xv)
                    for b in cutlass.range_constexpr(4):
                        rb[((b, hf), 0, 0)] = xv[b].to(Float32).to(Float8E4M3FN)
            else:                                                # rope columns: MlaQuery.rope_body
                for hf in cutlass.range_constexpr(2):
                    rc = kb * MMA_K + (kA if hf == 0 else kB) - self.kv_lora
                    xv = cute.make_rmem_tensor((4,), BFloat16)
                    cute.autovec_copy(
                        cute.make_tensor(
                            (v.iterator + (m * self.v_width + hq * (self.nope + self.rope_n)
                                           + self.nope + rc)).align(8),
                            cute.make_layout((4,))), xv)
                    for pb in cutlass.range_constexpr(2):        # two (even, odd) rotary pairs
                        jr = (rc + pb * 2) >> 1
                        cosv = cos_sin[p * self.rope_n + jr]
                        sinv = cos_sin[p * self.rope_n + self.rope_n // 2 + jr]
                        e = xv[pb * 2].to(Float32)
                        o = xv[pb * 2 + 1].to(Float32)
                        rb[((pb * 2, hf), 0, 0)] = (e * cosv - o * sinv).to(Float8E4M3FN)
                        rb[((pb * 2 + 1, hf), 0, 0)] = (e * sinv + o * cosv).to(Float8E4M3FN)
            rBs.append(rb)
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(L.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        for jj in cutlass.range_constexpr(self.seg_kb):
            rA = cute.make_tensor(cute.recast_ptr(r32s[jj].iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
            cute.gemm(tm, rC, rA, rBs[jj], rC)
        self.combine_store(m, j0, j1, h0, h1, lane, seg, rC, L)


class AttnValuesTPH2(AttnValuesTPH):
    """AttnValuesTPH with LDSM_PRE: the ldmatrix transposes run before `griddepcontrol.wait`
    (they read only this warp's staged smem); after the wait only the digit-fragment burst and
    the MMA chain remain. Bit-identical (same instructions, different schedule)."""

    LDSM_PRE = True


class AttnSoftmaxDigitsP(K.AttnSoftmaxDigits):

    def __init__(self, M: int, H: int, topk: int, digits: int = 3, valid_max: int = 0, block: int = 0):
        super().__init__(M, H, topk, digits, valid_max)
        if block:
            vm = valid_max or topk
            self.per = (vm + block - 1) // block
            self.BLOCK = ((vm + self.per - 1) // self.per + WARP - 1) // WARP * WARP
            assert self.per * self.BLOCK <= topk
            self.warps = self.BLOCK // WARP

    @cute.kernel
    def kernel(self, L: cute.Tensor, sel: cute.Tensor, D: cute.Tensor):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), byte_alignment=8)
        buf2 = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), byte_alignment=8)
        m = bidx // self.H
        h = bidx - m * self.H
        neg = Float32(-3.0e38)
        ok = []
        for c in cutlass.range_constexpr(self.per):
            j = t + c * self.BLOCK
            ok.append(sel[m * self.topk + j] >= 0)
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                      # the logits below come from the producer grid
        xs = []
        xmax = neg
        for c in cutlass.range_constexpr(self.per):
            j = t + c * self.BLOCK
            x = L[bidx * self.topk + j]
            x = x if ok[c] else neg
            xs.append(x)
            xmax = x if x > xmax else xmax
        # block max
        wmax = cute.arch.warp_redux_sync(xmax, "fmax")
        if lane == 0:
            buf[warp] = wmax
        cute.arch.barrier()
        part = buf[lane] if lane < self.warps else neg
        rowmax = cute.arch.warp_redux_sync(part, "fmax")
        # exp and block sum
        es = []
        esum = Float32(0.0)
        for c in cutlass.range_constexpr(self.per):
            e = cute.math.exp(xs[c] - rowmax)
            e = e if ok[c] else Float32(0.0)
            es.append(e)
            esum = esum + e
        wsum = cute.arch.warp_reduction(esum, operator.add)
        if lane == 0:
            buf2[warp] = wsum
        cute.arch.barrier()
        part2 = buf2[lane] if lane < self.warps else Float32(0.0)
        total = cute.arch.warp_reduction(part2, operator.add)
        for c in cutlass.range_constexpr(self.per):
            rem = (es[c] / total) * Float32(FP8_MAX)
            at = packed_act_index(h, t + c * self.BLOCK)
            for dg in cutlass.range_constexpr(self.digits):
                a8 = rem.to(Float8E4M3FN)
                D[(m * self.digits + dg) * self.packed + at] = a8
                rem = (rem - a8.to(Float32)) * Float32(16.0)


class AttnValuesTPHS(AttnValuesTPH):
    """AttnValuesTPH split over TWO CTAs per (row, tile): the `segs` warps are halved (grid 2x,
    block/2), so the 512-thread @10K block becomes two 256-thread CTAs that the scheduler can
    place independently, and the per-CTA barrier syncs 8 warps instead of 16. Each CTA combines
    its own half's partials locally (ascending global-seg order) and warp 0 stores them to a
    global scratch (`partials`, 4 floats per lane per half); a per-lane split-K semaphore
    (`counters`, one Int32 per (pair, lane), acq_rel atomics) elects the LAST-arriving CTA's
    lane, which loads both halves and writes compp[...] = half0 + half1 -- a FIXED summation
    order regardless of arrival, so the output is run-to-run deterministic. vs the base kernel
    this re-associates the segs sum ((s0..s7)+(s8..s15) instead of s0..s15 serial) -- the
    RmsNormW deviation class, judged by gates + precision, NOT bit-equal to the default.
    The winner lane resets its counter slot to 0, so eager calls and graph replays always start
    from a zeroed semaphore (`counters` is zero-initialized once at setup)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        assert self.segs % 2 == 0, self.segs
        self.hsegs = self.segs // 2

    @cute.jit
    def __call__(self, D: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor,
                 compp: cute.Tensor, partials: cute.Tensor, counters: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(D, kv32, sel, pos, compp, partials, counters, tm).launch(
            grid=[self.M * self.tiles * 2, 1, 1], block=[WARP * self.hsegs, 1, 1], stream=stream, use_pdl=K.PDL)

    @cute.kernel
    def kernel(self, D: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor,
               compp: cute.Tensor, partials: cute.Tensor, counters: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        bidx, _, _ = cute.arch.block_idx()
        lane, wseg = cute.arch.lane_idx(), cute.arch.warp_idx()
        pair = bidx // 2
        half = bidx - pair * 2
        seg = half * self.hsegs + wseg                  # global seg index (0..segs)
        row = pair // self.tiles
        dt = pair - row * self.tiles
        m = row
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        d0 = dt * MMA_ROWS_A + row0
        d1 = dt * MMA_ROWS_A + row1
        smem = cutlass.utils.SmemAllocator()
        stage = smem.allocate_tensor(Int32, cute.make_layout((self.hsegs * self.seg_kb * 128,)), byte_alignment=16)
        dummy = cute.make_tensor(D.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
        rCs = []
        for dg in cutlass.range_constexpr(self.digits):
            rc = tm.make_fragment_C(thr.partition_C(dummy))
            rc.fill(0.0)
            rCs.append(rc)
        p = pos[m].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        chunks = (count + (MMA_K - 1)) // MMA_K
        first = seg * self.seg_kb
        n = chunks - first
        n = n if n > 0 else Int32(0)
        n = n if n < self.seg_kb else Int32(self.seg_kb)
        # gather before the wait: token indices, row words, warp stage (inputs + rows four grids back)
        svs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            svs.append(sel[m * self.topk + (first + jj) * MMA_K + lane])
        wvs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            sv = svs[jj]
            src = cute.make_tensor((kv32.iterator + ((sv if sv > 0 else 0) * (self.row // 4) + dt * (MMA_ROWS_A // 4))).align(16),
                                   cute.make_layout((4,)))
            wv = cute.make_rmem_tensor((4,), Int32)
            cute.autovec_copy(src, wv)
            wvs.append(wv)
        wbase = wseg * (self.seg_kb * 128)
        for jj in cutlass.range_constexpr(self.seg_kb):
            dst = cute.make_tensor((stage.iterator + (wbase + jj * 128 + lane * 4)).align(16), cute.make_layout((4,)))
            cute.autovec_copy(wvs[jj], dst)
        cute.arch.sync_warp()
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                     # only the digit planes are the producer's data
        # 1. ALL digit fragments of this warp's chunks, one burst of independent global loads
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = first + jj
            for dg in cutlass.range_constexpr(self.digits):
                rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(D.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
                srcB = cute.make_tensor((D.iterator + (m * self.digits + dg) * self.packed + (kb * WARP + lane) * 8).align(8),
                                        cute.make_layout(((4, 2), 1, 1)))
                cute.autovec_copy(srcB, rb)
                rBs.append(rb)
        # 2. all ldmatrix transposes of the staged value bytes
        r32s = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            addr = (stage.iterator + (wbase + jj * 128 + lane * 4)).toint()
            w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[addr])
            r32 = cute.make_rmem_tensor((4,), Int32)
            r32[0] = w0
            r32[1] = w1
            r32[2] = w2
            r32[3] = w3
            r32s.append(r32)
        # 3. the MMA chain; only it keeps the warp-uniform validity guard
        for jj in cutlass.range_constexpr(self.seg_kb):
            if jj < n:
                rA = cute.make_tensor(cute.recast_ptr(r32s[jj].iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
                for dg in cutlass.range_constexpr(self.digits):
                    cute.gemm(tm, rCs[dg], rA, rBs[jj * self.digits + dg], rCs[dg])
        vals = []
        for a in cutlass.range_constexpr(2):
            for bb in cutlass.range_constexpr(2):
                val = rCs[0][((a, bb), 0, 0)]
                for dg in cutlass.range_constexpr(1, self.digits):
                    val = val + rCs[dg][((a, bb), 0, 0)] * Float32(1.0 / 16.0 ** dg)
                vals.append(val)
        part = smem.allocate_tensor(Float32, cute.make_layout((self.hsegs * WARP * 4,)), byte_alignment=16)
        base4 = (wseg * WARP + lane) * 4
        for i in cutlass.range_constexpr(4):
            part[base4 + i] = vals[i]
        cute.arch.barrier()
        if wseg == 0:                                   # only warp 0 combines; the others are done
            # local half-sum in ascending global-seg order, stored to this half's global partial
            hp = cute.make_rmem_tensor((4,), Float32)
            for i in cutlass.range_constexpr(4):
                acc = Float32(0.0)
                for sg in cutlass.range_constexpr(self.hsegs):
                    acc = acc + part[(sg * WARP + lane) * 4 + i]
                hp[i] = acc
            gdst = cute.make_tensor((partials.iterator + ((pair * 2 + half) * (WARP * 4) + lane * 4)).align(16),
                                    cute.make_layout((4,)))
            cute.autovec_copy(hp, gdst)
            # per-lane split-K semaphore: acq_rel makes this lane's partial visible to the
            # winner and the loser's partial visible to this lane when old == 1
            old = cute.arch.atomic_add(counters.iterator + (pair * WARP + lane), Int32(1), sem="acq_rel", scope="gpu")
            if old == 1:                                # this lane arrived last: combine half0 + half1 (fixed order)
                p0 = cute.make_rmem_tensor((4,), Float32)
                p1 = cute.make_rmem_tensor((4,), Float32)
                src0 = cute.make_tensor((partials.iterator + ((pair * 2 + 0) * (WARP * 4) + lane * 4)).align(16),
                                        cute.make_layout((4,)))
                src1 = cute.make_tensor((partials.iterator + ((pair * 2 + 1) * (WARP * 4) + lane * 4)).align(16),
                                        cute.make_layout((4,)))
                cute.autovec_copy(src0, p0)
                cute.autovec_copy(src1, p1)
                counters[pair * WARP + lane] = Int32(0)          # re-arm for the next call / graph replay
                inv = Float32(1.0 / FP8_MAX)
                for a in cutlass.range_constexpr(2):
                    for bb in cutlass.range_constexpr(2):
                        acc = p0[a * 2 + bb] + p1[a * 2 + bb]
                        hh = h0 if a == 0 else h1
                        dd = d0 if bb == 0 else d1
                        compp[row * (self.H * self.latent) + hh * self.latent + dd] = (acc * inv).to(BFloat16)


class AttnValuesTPHW(AttnValuesTPH):

    def __init__(self, M: int, H: int, row_bytes: int, latent: int, topk: int, segs: int = 1,
                 digits: int = 3, valid_max: int = 0, vt: int = 2):
        super().__init__(M, H, row_bytes, latent, topk, segs, digits, valid_max)
        assert vt >= 1 and self.tiles % vt == 0
        self.vt, self.wtiles = vt, self.tiles // vt

    @cute.jit
    def __call__(self, D: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(D, kv32, sel, pos, compp, tm).launch(grid=[self.M * self.wtiles, 1, 1],
                                                         block=[WARP * self.segs, 1, 1],
                                                         stream=stream, use_pdl=K.PDL)

    @cute.kernel
    def kernel(self, D: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        row = bidx // self.wtiles
        bt = bidx - row * self.wtiles
        dt0 = bt * self.vt
        m = row
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        smem = cutlass.utils.SmemAllocator()
        # stage: per warp seg_kb chunks x vt tiles x 32 tokens x 16 bytes (SHARED-SLOT RULE holds)
        stage = smem.allocate_tensor(Int32, cute.make_layout((self.segs * self.seg_kb * self.vt * 128,)), byte_alignment=16)
        dummy = cute.make_tensor(D.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
        rCs = []
        for t in cutlass.range_constexpr(self.vt):
            for dg in cutlass.range_constexpr(self.digits):
                rc = tm.make_fragment_C(thr.partition_C(dummy))
                rc.fill(0.0)
                rCs.append(rc)
        p = pos[m].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        chunks = (count + (MMA_K - 1)) // MMA_K
        first = seg * self.seg_kb
        n = chunks - first
        n = n if n > 0 else Int32(0)
        n = n if n < self.seg_kb else Int32(self.seg_kb)
        # gather before the wait: token indices ONCE per block, vt*16 contiguous row bytes per token
        svs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            svs.append(sel[m * self.topk + (first + jj) * MMA_K + lane])
        wvs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            sv = svs[jj]
            src = cute.make_tensor((kv32.iterator + ((sv if sv > 0 else 0) * (self.row // 4) + dt0 * (MMA_ROWS_A // 4))).align(16),
                                   cute.make_layout((4 * self.vt,)))
            wv = cute.make_rmem_tensor((4 * self.vt,), Int32)
            cute.autovec_copy(src, wv)
            wvs.append(wv)
        wbase = seg * (self.seg_kb * self.vt * 128)
        for jj in cutlass.range_constexpr(self.seg_kb):
            for t in cutlass.range_constexpr(self.vt):
                srcw = cute.make_tensor(wvs[jj].iterator + t * 4, cute.make_layout((4,)))
                dst = cute.make_tensor((stage.iterator + (wbase + (jj * self.vt + t) * 128 + lane * 4)).align(16),
                                       cute.make_layout((4,)))
                cute.autovec_copy(srcw, dst)
        cute.arch.sync_warp()
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                     # only the digit planes are the producer's data
        # 1. ALL digit fragments of this warp's chunks -- one load per (chunk, digit), shared by the vt tiles
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = first + jj
            for dg in cutlass.range_constexpr(self.digits):
                rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(D.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
                srcB = cute.make_tensor((D.iterator + (m * self.digits + dg) * self.packed + (kb * WARP + lane) * 8).align(8),
                                        cute.make_layout(((4, 2), 1, 1)))
                cute.autovec_copy(srcB, rb)
                rBs.append(rb)
        # 2. all ldmatrix transposes of the staged value bytes
        r32s = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            for t in cutlass.range_constexpr(self.vt):
                addr = (stage.iterator + (wbase + (jj * self.vt + t) * 128 + lane * 4)).toint()
                w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[addr])
                r32 = cute.make_rmem_tensor((4,), Int32)
                r32[0] = w0
                r32[1] = w1
                r32[2] = w2
                r32[3] = w3
                r32s.append(r32)
        # 3. the MMA chain; only it keeps the warp-uniform validity guard
        for jj in cutlass.range_constexpr(self.seg_kb):
            if jj < n:
                for t in cutlass.range_constexpr(self.vt):
                    rA = cute.make_tensor(cute.recast_ptr(r32s[jj * self.vt + t].iterator, dtype=Float8E4M3FN),
                                          cute.make_layout(((4, 2, 2), 1, 1)))
                    for dg in cutlass.range_constexpr(self.digits):
                        cute.gemm(tm, rCs[t * self.digits + dg], rA, rBs[jj * self.digits + dg], rCs[t * self.digits + dg])
        vals = []
        for t in cutlass.range_constexpr(self.vt):
            for a in cutlass.range_constexpr(2):
                for bb in cutlass.range_constexpr(2):
                    val = rCs[t * self.digits][((a, bb), 0, 0)]
                    for dg in cutlass.range_constexpr(1, self.digits):
                        val = val + rCs[t * self.digits + dg][((a, bb), 0, 0)] * Float32(1.0 / 16.0 ** dg)
                    vals.append(val)
        if cutlass.const_expr(self.segs > 1):
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4 * self.vt,)), byte_alignment=16)
            base4 = (seg * WARP + lane) * (4 * self.vt)
            for i in cutlass.range_constexpr(4 * self.vt):
                part[base4 + i] = vals[i]
            cute.arch.barrier()
        inv = Float32(1.0 / FP8_MAX)
        if seg == 0:                                    # only warp 0 combines and writes; the others are done
            for t in cutlass.range_constexpr(self.vt):
                for a in cutlass.range_constexpr(2):
                    for bb in cutlass.range_constexpr(2):
                        acc = vals[t * 4 + a * 2 + bb]
                        if cutlass.const_expr(self.segs > 1):
                            acc = Float32(0.0)
                            for sg in cutlass.range_constexpr(self.segs):
                                acc = acc + part[(sg * WARP + lane) * (4 * self.vt) + t * 4 + a * 2 + bb]
                        hh = h0 if a == 0 else h1
                        dd = ((dt0 + t) * MMA_ROWS_A + row0) if bb == 0 else ((dt0 + t) * MMA_ROWS_A + row1)
                        compp[row * (self.H * self.latent) + hh * self.latent + dd] = (acc * inv).to(BFloat16)


class AttnSoftmaxDigitsPA(AttnSoftmaxDigitsP):
    """AttnSoftmaxDigitsP whose slot validity is `sel[m, j] >= 0 AND j < n[m]`, n[m] = min(pos[m] + 1,
    topk): `reference.mla`'s predicate. `pos` is a graph input like `sel`, so its load and the
    per-slot compares sit before `griddepcontrol.wait` with the sel loads; the logits, the block
    max/sum combine, the digit arithmetic and the stores are AttnSoftmaxDigitsP's, instruction for
    instruction. On-contract the predicate equals `sel >= 0` and the digits are bit-identical; a
    non-negative index in an inactive slot (or the 64 unwritten logits slots the 1088-slot block
    rounding covers) is now excluded whatever `sel` holds there."""

    @cute.jit
    def __call__(self, L: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, D: cute.Tensor, stream):
        self.kernel(L, sel, pos, D).launch(grid=[self.M * self.H, 1, 1], block=[self.BLOCK, 1, 1], stream=stream,
                                           use_pdl=K.PDL)

    @cute.kernel
    def kernel(self, L: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, D: cute.Tensor):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), byte_alignment=8)
        buf2 = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), byte_alignment=8)
        m = bidx // self.H
        h = bidx - m * self.H
        neg = Float32(-3.0e38)
        # the row's active-slot count n[m] = min(len[m], topk) (spec.py step 3); `pos` is a graph input
        p = pos[m].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        ok = []
        for c in cutlass.range_constexpr(self.per):
            j = t + c * self.BLOCK
            ok.append((sel[m * self.topk + j] >= 0) & (j < count))
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                      # the logits below come from the producer grid
        xs = []
        xmax = neg
        for c in cutlass.range_constexpr(self.per):
            j = t + c * self.BLOCK
            x = L[bidx * self.topk + j]
            x = x if ok[c] else neg
            xs.append(x)
            xmax = x if x > xmax else xmax
        # block max
        wmax = cute.arch.warp_redux_sync(xmax, "fmax")
        if lane == 0:
            buf[warp] = wmax
        cute.arch.barrier()
        part = buf[lane] if lane < self.warps else neg
        rowmax = cute.arch.warp_redux_sync(part, "fmax")
        # exp and block sum
        es = []
        esum = Float32(0.0)
        for c in cutlass.range_constexpr(self.per):
            e = cute.math.exp(xs[c] - rowmax)
            e = e if ok[c] else Float32(0.0)
            es.append(e)
            esum = esum + e
        wsum = cute.arch.warp_reduction(esum, operator.add)
        if lane == 0:
            buf2[warp] = wsum
        cute.arch.barrier()
        part2 = buf2[lane] if lane < self.warps else Float32(0.0)
        total = cute.arch.warp_reduction(part2, operator.add)
        for c in cutlass.range_constexpr(self.per):
            rem = (es[c] / total) * Float32(FP8_MAX)
            at = packed_act_index(h, t + c * self.BLOCK)
            for dg in cutlass.range_constexpr(self.digits):
                a8 = rem.to(Float8E4M3FN)
                D[(m * self.digits + dg) * self.packed + at] = a8
                rem = (rem - a8.to(Float32)) * Float32(16.0)


class AttnValuesTPHA(AttnValuesTPH):
    """AttnValuesTPH whose pre-wait value gather reads row 0 for every slot at or beyond n[m] =
    min(pos[m] + 1, topk), not only for `sel <= 0`: the slot-index predicate the spec defines the
    active set by. The MMA chain, its warp-uniform chunk guard (`jj < n`), the digit loads, the
    combine and the stores are AttnValuesTPH's unchanged, so on-contract (-1 tails -> row 0 already)
    the staged bytes and hence the products are bit-identical. Off contract a non-negative index in
    an inactive slot of a partially active chunk no longer brings that token's (possibly poisoned)
    value row into the product -- with AttnSoftmaxDigitsPA its probability digits are zero, and
    row 0 is a written prefix row, so 0 x finite = 0 instead of 0 x NaN."""

    @cute.kernel
    def kernel(self, D: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        row = bidx // self.tiles
        dt = bidx - row * self.tiles
        m = row
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        d0 = dt * MMA_ROWS_A + row0
        d1 = dt * MMA_ROWS_A + row1
        smem = cutlass.utils.SmemAllocator()
        stage = smem.allocate_tensor(Int32, cute.make_layout((self.segs * self.seg_kb * 128,)), byte_alignment=16)
        dummy = cute.make_tensor(D.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
        rCs = []
        for dg in cutlass.range_constexpr(self.digits):
            rc = tm.make_fragment_C(thr.partition_C(dummy))
            rc.fill(0.0)
            rCs.append(rc)
        p = pos[m].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        chunks = (count + (MMA_K - 1)) // MMA_K
        first = seg * self.seg_kb
        n = chunks - first
        n = n if n > 0 else Int32(0)
        n = n if n < self.seg_kb else Int32(self.seg_kb)
        # gather before the wait: token indices, row words, warp stage (inputs + rows four grids back).
        # selmask: a slot at or beyond n[m] reads row 0 whatever `sel` holds there (spec's active set)
        svs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            svs.append(sel[m * self.topk + (first + jj) * MMA_K + lane])
        wvs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            sv = svs[jj]
            active = (sv > 0) & (((first + jj) * MMA_K + lane) < count)
            src = cute.make_tensor((kv32.iterator + ((sv if active else 0) * (self.row // 4) + dt * (MMA_ROWS_A // 4))).align(16),
                                   cute.make_layout((4,)))
            wv = cute.make_rmem_tensor((4,), Int32)
            cute.autovec_copy(src, wv)
            wvs.append(wv)
        wbase = seg * (self.seg_kb * 128)
        for jj in cutlass.range_constexpr(self.seg_kb):
            dst = cute.make_tensor((stage.iterator + (wbase + jj * 128 + lane * 4)).align(16), cute.make_layout((4,)))
            cute.autovec_copy(wvs[jj], dst)
        cute.arch.sync_warp()
        r32s = []
        if cutlass.const_expr(self.LDSM_PRE):                   # own smem only -- no producer data needed
            for jj in cutlass.range_constexpr(self.seg_kb):
                addr = (stage.iterator + (wbase + jj * 128 + lane * 4)).toint()
                w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[addr])
                r32 = cute.make_rmem_tensor((4,), Int32)
                r32[0] = w0
                r32[1] = w1
                r32[2] = w2
                r32[3] = w3
                r32s.append(r32)
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                     # only the digit planes are the producer's data
        # 1. ALL digit fragments of this warp's chunks, one burst of independent global loads
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = first + jj
            for dg in cutlass.range_constexpr(self.digits):
                rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(D.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
                srcB = cute.make_tensor((D.iterator + (m * self.digits + dg) * self.packed + (kb * WARP + lane) * 8).align(8),
                                        cute.make_layout(((4, 2), 1, 1)))
                cute.autovec_copy(srcB, rb)
                rBs.append(rb)
        # 2. all ldmatrix transposes of the staged value bytes (pre-wait under LDSM_PRE)
        if cutlass.const_expr(not self.LDSM_PRE):
            for jj in cutlass.range_constexpr(self.seg_kb):
                addr = (stage.iterator + (wbase + jj * 128 + lane * 4)).toint()
                w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[addr])
                r32 = cute.make_rmem_tensor((4,), Int32)
                r32[0] = w0
                r32[1] = w1
                r32[2] = w2
                r32[3] = w3
                r32s.append(r32)
        # 3. the MMA chain; only it keeps the warp-uniform validity guard
        for jj in cutlass.range_constexpr(self.seg_kb):
            if jj < n:
                rA = cute.make_tensor(cute.recast_ptr(r32s[jj].iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
                for dg in cutlass.range_constexpr(self.digits):
                    cute.gemm(tm, rCs[dg], rA, rBs[jj * self.digits + dg], rCs[dg])
        vals = []
        for a in cutlass.range_constexpr(2):
            for bb in cutlass.range_constexpr(2):
                val = rCs[0][((a, bb), 0, 0)]
                for dg in cutlass.range_constexpr(1, self.digits):
                    val = val + rCs[dg][((a, bb), 0, 0)] * Float32(1.0 / 16.0 ** dg)
                vals.append(val)
        if cutlass.const_expr(self.segs > 1):
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base4 = (seg * WARP + lane) * 4
            for i in cutlass.range_constexpr(4):
                part[base4 + i] = vals[i]
            cute.arch.barrier()
        inv = Float32(1.0 / FP8_MAX)
        if seg == 0:                                    # only warp 0 combines and writes; the others are done
            for a in cutlass.range_constexpr(2):
                for bb in cutlass.range_constexpr(2):
                    acc = vals[a * 2 + bb]
                    if cutlass.const_expr(self.segs > 1):
                        acc = Float32(0.0)
                        for sg in cutlass.range_constexpr(self.segs):
                            acc = acc + part[(sg * WARP + lane) * 4 + a * 2 + bb]
                    hh = h0 if a == 0 else h1
                    dd = d0 if bb == 0 else d1
                    compp[row * (self.H * self.latent) + hh * self.latent + dd] = (acc * inv).to(BFloat16)


class AttnLogitsPHA(AttnLogitsPH):

    @cute.jit
    def __call__(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, L: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(q8p, kv32, sel, pos, L, tm).launch(grid=[self.M * self.tiles, 1, 1], block=[WARP * self.segs, 1, 1],
                                                       stream=stream, use_pdl=K.PDL and K.PDL_LOGITS)

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, L: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // self.tiles
        tile = bidx - m * self.tiles
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        j0 = tile * MMA_ROWS_A + row0
        j1 = tile * MMA_ROWS_A + row1
        # the row's active-slot count n[m] = min(len[m], topk) (spec.py step 3); `pos` is a graph input
        p = pos[m].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        s0 = sel[m * self.topk + j0]
        s1 = sel[m * self.topk + j1]
        a0 = (s0 > 0) & (j0 < count)
        a1 = (s1 > 0) & (j1 < count)
        w0 = (s0 if a0 else 0) * (self.row // 4)
        w1 = (s1 if a1 else 0) * (self.row // 4)
        r32s = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            r32 = cute.make_rmem_tensor((4,), Int32)
            r32[0] = kv32[w0 + kb * 8 + (k0 >> 2)]
            r32[1] = kv32[w1 + kb * 8 + (k0 >> 2)]
            r32[2] = kv32[w0 + kb * 8 + (k1 >> 2)]
            r32[3] = kv32[w1 + kb * 8 + (k1 >> 2)]
            r32s.append(r32)
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                      # the FP8 query below comes from the producer grid
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
            srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8), cute.make_layout(((4, 2), 1, 1)))
            cute.autovec_copy(srcB, rb)
            rBs.append(rb)
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(L.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        for jj in cutlass.range_constexpr(self.seg_kb):
            rA = cute.make_tensor(cute.recast_ptr(r32s[jj].iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
            cute.gemm(tm, rC, rA, rBs[jj], rC)
        self.combine_store(m, j0, j1, h0, h1, lane, seg, rC, L)


class AttnLogitsPHB(AttnLogitsPH):

    def __init__(self, *args, cap: int, **kw):
        super().__init__(*args, **kw)
        assert cap > 0 and cap % 64 == 0, cap                 # metadata: rows in the cache (a multiple of PAGE)
        self.cap = cap                                        # a slot value is an address only if 0 < value < cap

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, L: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // self.tiles
        tile = bidx - m * self.tiles
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        j0 = tile * MMA_ROWS_A + row0
        j1 = tile * MMA_ROWS_A + row1
        s0 = sel[m * self.topk + j0]
        s1 = sel[m * self.topk + j1]
        # bounded gather: only a slot value inside the cache (0 < s < capacity) is an address; anything
        # else -- the -1 sentinel, a stale or garbage index at or beyond capacity -- reads row 0
        b0 = (s0 > 0) & (s0 < self.cap)
        b1 = (s1 > 0) & (s1 < self.cap)
        w0 = (s0 if b0 else 0) * (self.row // 4)
        w1 = (s1 if b1 else 0) * (self.row // 4)
        r32s = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            r32 = cute.make_rmem_tensor((4,), Int32)
            r32[0] = kv32[w0 + kb * 8 + (k0 >> 2)]
            r32[1] = kv32[w1 + kb * 8 + (k0 >> 2)]
            r32[2] = kv32[w0 + kb * 8 + (k1 >> 2)]
            r32[3] = kv32[w1 + kb * 8 + (k1 >> 2)]
            r32s.append(r32)
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                      # the FP8 query below comes from the producer grid
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
            srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8), cute.make_layout(((4, 2), 1, 1)))
            cute.autovec_copy(srcB, rb)
            rBs.append(rb)
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(L.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        for jj in cutlass.range_constexpr(self.seg_kb):
            rA = cute.make_tensor(cute.recast_ptr(r32s[jj].iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
            cute.gemm(tm, rC, rA, rBs[jj], rC)
        self.combine_store(m, j0, j1, h0, h1, lane, seg, rC, L)


class AttnLogitsPHBV(AttnLogitsPHB):
    """Bounded logits with cooperative vector key loads (TUNE lvg).

    Each lane loads one aligned 16-byte key strip. Two butterfly exchanges
    transpose each four-lane register tile into the original FP8 MMA layout.
    Selection order, pre-wait visibility, query loads, MMA and reduction stay
    the same as AttnLogitsPHB. No new launch or shared buffer; floating-point
    arithmetic is unchanged.
    """

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, L: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // self.tiles
        tile = bidx - m * self.tiles
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        j0 = tile * MMA_ROWS_A + row0
        j1 = tile * MMA_ROWS_A + row1
        # Four neighboring lanes own two 32-byte key rows. Give each lane
        # one contiguous half-row, then transpose their 4x4 word register tile.
        # MMA's row0/row1 are lane//4 and lane//4+8; its k words are lane%4
        # and lane%4+4. The two butterfly stages preserve these exact bytes.
        high_row = (lane & 2) != 0
        high_half = (lane & 1) != 0
        gather_j = j1 if high_row else j0
        token = sel[m * self.topk + gather_j]
        bounded = (token > 0) & (token < self.cap)
        word_base = (token if bounded else 0) * (self.row // 4)
        r32s = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            words = cute.make_rmem_tensor((4,), Int32)
            src = cute.make_tensor((kv32.iterator + word_base + kb * 8 + (lane & 1) * 4).align(16),
                                   cute.make_layout((4,)))
            cute.autovec_copy(src, words)
            x0, x1, x2, x3 = words[0], words[1], words[2], words[3]
            swap01 = cute.arch.shuffle_sync_bfly(x0 if high_half else x1, offset=1,
                                                mask=-1, mask_and_clamp=31)
            swap23 = cute.arch.shuffle_sync_bfly(x2 if high_half else x3, offset=1,
                                                mask=-1, mask_and_clamp=31)
            y0 = swap01 if high_half else x0
            y1 = x1 if high_half else swap01
            y2 = swap23 if high_half else x2
            y3 = x3 if high_half else swap23
            swap02 = cute.arch.shuffle_sync_bfly(y0 if high_row else y2, offset=2,
                                                mask=-1, mask_and_clamp=31)
            swap13 = cute.arch.shuffle_sync_bfly(y1 if high_row else y3, offset=2,
                                                mask=-1, mask_and_clamp=31)
            r32 = cute.make_rmem_tensor((4,), Int32)
            r32[0] = swap02 if high_row else y0
            r32[1] = y2 if high_row else swap02
            r32[2] = swap13 if high_row else y1
            r32[3] = y3 if high_row else swap13
            r32s.append(r32)
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                      # the FP8 query below comes from the producer grid
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
            srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8), cute.make_layout(((4, 2), 1, 1)))
            cute.autovec_copy(srcB, rb)
            rBs.append(rb)
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(L.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        for jj in cutlass.range_constexpr(self.seg_kb):
            rA = cute.make_tensor(cute.recast_ptr(r32s[jj].iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
            cute.gemm(tm, rC, rA, rBs[jj], rC)
        self.combine_store(m, j0, j1, h0, h1, lane, seg, rC, L)


class AttnLogitsPHBC(AttnLogitsPHB):
    """Bounded logits with asynchronous key strips and ldmatrix (TUNE lacp).

    Lane t copies row t%16, half t//16 into its own aligned 16-byte shared
    strip. The four groups of eight strips are exactly the four m8n8.b16
    matrices consumed by a non-transposed ldmatrix.x4: low/high row groups
    of the low K half, then low/high row groups of the high K half. Its four
    words per lane match PHB's FP8 A fragment without register shuffles.
    The PDL ordering, query burst, MMA sequence and fixed sum are unchanged.
    """

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, L: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // self.tiles
        tile = bidx - m * self.tiles
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        j0 = tile * MMA_ROWS_A + row0
        j1 = tile * MMA_ROWS_A + row1
        token = sel[m * self.topk + tile * MMA_ROWS_A + lane % 16]
        bounded = (token > 0) & (token < self.cap)
        word_base = (token if bounded else 0) * (self.row // 4)
        smem = cutlass.utils.SmemAllocator()
        stage = smem.allocate_tensor(Int32, cute.make_layout((self.segs * self.seg_kb * 128,)), byte_alignment=16)
        wbase = seg * self.seg_kb * 128
        atom = cute.make_copy_atom(
            K.cpasync.CopyG2SOp(cache_mode=K.cpasync.LoadCacheMode.GLOBAL),
            Int32, num_bits_per_copy=128)
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            src = cute.make_tensor((kv32.iterator + word_base + kb * 8 + (lane // 16) * 4).align(16),
                                   cute.make_layout((4,)))
            dst = cute.make_tensor((stage.iterator + wbase + jj * 128 + lane * 4).align(16),
                                   cute.make_layout((4,)))
            cute.copy(atom, src, dst)
        cute.arch.cp_async_commit_group()
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                      # the FP8 query below comes from the producer grid
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
            srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8), cute.make_layout(((4, 2), 1, 1)))
            cute.autovec_copy(srcB, rb)
            rBs.append(rb)
        # cp.async completion is per thread; the warp barrier publishes every
        # lane's strip before the collective load. Warp regions are disjoint.
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_warp()
        r32s = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            addr = (stage.iterator + wbase + jj * 128 + lane * 4).toint()
            w0, w1, w2, w3 = cute.arch.inline_ptx(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[addr])
            r32 = cute.make_rmem_tensor((4,), Int32)
            r32[0] = w0
            r32[1] = w1
            r32[2] = w2
            r32[3] = w3
            r32s.append(r32)
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(L.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        for jj in cutlass.range_constexpr(self.seg_kb):
            rA = cute.make_tensor(cute.recast_ptr(r32s[jj].iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
            cute.gemm(tm, rC, rA, rBs[jj], rC)
        self.combine_store(m, j0, j1, h0, h1, lane, seg, rC, L)


class AttnValuesTPHAC(AttnValuesTPHA):
    """Count-masked values with asynchronous gmem-to-smem gather (TUNE vacp).

    Issue one 16-byte cp.async per selected row directly into the existing
    warp-owned transpose buffer before the PDL wait. Finish the copies after
    issuing the probability-digit loads, then synchronize the warp before
    ldmatrix. This removes the register round trip without changing any MMA,
    reduction, selection predicate, or store. No additional global scratch.
    """

    @cute.kernel
    def kernel(self, D: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        row = bidx // self.tiles
        dt = bidx - row * self.tiles
        m = row
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        d0 = dt * MMA_ROWS_A + row0
        d1 = dt * MMA_ROWS_A + row1
        smem = cutlass.utils.SmemAllocator()
        stage = smem.allocate_tensor(Int32, cute.make_layout((self.segs * self.seg_kb * 128,)), byte_alignment=16)
        dummy = cute.make_tensor(D.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
        rCs = []
        for dg in cutlass.range_constexpr(self.digits):
            rc = tm.make_fragment_C(thr.partition_C(dummy))
            rc.fill(0.0)
            rCs.append(rc)
        p = pos[m].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        chunks = (count + (MMA_K - 1)) // MMA_K
        first = seg * self.seg_kb
        n = chunks - first
        n = n if n > 0 else Int32(0)
        n = n if n < self.seg_kb else Int32(self.seg_kb)
        # gather before the wait: token indices, row words, warp stage (inputs + rows four grids back).
        # selmask: a slot at or beyond n[m] reads row 0 whatever `sel` holds there (spec's active set)
        svs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            svs.append(sel[m * self.topk + (first + jj) * MMA_K + lane])
        wbase = seg * (self.seg_kb * 128)
        atom = cute.make_copy_atom(
            K.cpasync.CopyG2SOp(cache_mode=K.cpasync.LoadCacheMode.GLOBAL),
            Int32, num_bits_per_copy=128)
        for jj in cutlass.range_constexpr(self.seg_kb):
            sv = svs[jj]
            active = (sv > 0) & (((first + jj) * MMA_K + lane) < count)
            src = cute.make_tensor(
                (kv32.iterator + ((sv if active else 0) * (self.row // 4)
                                  + dt * (MMA_ROWS_A // 4))).align(16),
                cute.make_layout((4,)))
            dst = cute.make_tensor(
                (stage.iterator + wbase + jj * 128 + lane * 4).align(16),
                cute.make_layout((4,)))
            cute.copy(atom, src, dst)
        cute.arch.cp_async_commit_group()
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                     # only the digit planes are the producer's data
        # 1. ALL digit fragments of this warp's chunks, one burst of independent global loads
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = first + jj
            for dg in cutlass.range_constexpr(self.digits):
                rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(D.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
                srcB = cute.make_tensor((D.iterator + (m * self.digits + dg) * self.packed + (kb * WARP + lane) * 8).align(8),
                                        cute.make_layout(((4, 2), 1, 1)))
                cute.autovec_copy(srcB, rb)
                rBs.append(rb)
        # Complete this thread's copies, then make every lane's writes visible to
        # the warp-wide ldmatrix. Each warp owns a disjoint staging region.
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_warp()
        r32s = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            addr = (stage.iterator + (wbase + jj * 128 + lane * 4)).toint()
            w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[addr])
            r32 = cute.make_rmem_tensor((4,), Int32)
            r32[0] = w0
            r32[1] = w1
            r32[2] = w2
            r32[3] = w3
            r32s.append(r32)
        # 3. the MMA chain; only it keeps the warp-uniform validity guard
        for jj in cutlass.range_constexpr(self.seg_kb):
            if jj < n:
                rA = cute.make_tensor(cute.recast_ptr(r32s[jj].iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
                for dg in cutlass.range_constexpr(self.digits):
                    cute.gemm(tm, rCs[dg], rA, rBs[jj * self.digits + dg], rCs[dg])
        vals = []
        for a in cutlass.range_constexpr(2):
            for bb in cutlass.range_constexpr(2):
                val = rCs[0][((a, bb), 0, 0)]
                for dg in cutlass.range_constexpr(1, self.digits):
                    val = val + rCs[dg][((a, bb), 0, 0)] * Float32(1.0 / 16.0 ** dg)
                vals.append(val)
        if cutlass.const_expr(self.segs > 1):
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base4 = (seg * WARP + lane) * 4
            for i in cutlass.range_constexpr(4):
                part[base4 + i] = vals[i]
            cute.arch.barrier()
        inv = Float32(1.0 / FP8_MAX)
        if seg == 0:                                    # only warp 0 combines and writes; the others are done
            for a in cutlass.range_constexpr(2):
                for bb in cutlass.range_constexpr(2):
                    acc = vals[a * 2 + bb]
                    if cutlass.const_expr(self.segs > 1):
                        acc = Float32(0.0)
                        for sg in cutlass.range_constexpr(self.segs):
                            acc = acc + part[(sg * WARP + lane) * 4 + a * 2 + bb]
                    hh = h0 if a == 0 else h1
                    dd = d0 if bb == 0 else d1
                    compp[row * (self.H * self.latent) + hh * self.latent + dd] = (acc * inv).to(BFloat16)


class NoOpNode:
    """    It waits on its PDL primary and fires its dependents — the same handshake every stage does, so
    the chain's PDL topology is unchanged and the inserted nodes sit on the critical path exactly as
    a real stage would. Its launch shape copies `latent_norms2`'s (2 M blocks × 512 threads) so the
    number is a real stage's node rather than a minimal one. It reads and writes NO memory, so the
    call's results stay bit-identical; the dummy tensor argument exists only because the compile
    helper takes one and is never dereferenced.
    """

    def __init__(self, M: int, block: int = 512):
        self.M, self.BLOCK = M, block
        self.tf = False                                          # per-kernel trigger-first, like every stage

    @cute.jit
    def __call__(self, dummy: cute.Tensor, stream):
        self.kernel(dummy).launch(grid=[self.M * 2, 1, 1], block=[self.BLOCK, 1, 1], stream=stream,
                                  use_pdl=K.PDL)

    @cute.kernel
    def kernel(self, dummy: cute.Tensor):
        pdl_start_tf(self.tf)                                    # wait on the primary, then launch dependents


class HolderProbe:

    def __init__(self, blocks: int, smem_kb: int, spin_us: int, threads: int = 128):
        self.blocks, self.smem_bytes, self.spin_us, self.threads = int(blocks), int(smem_kb) * 1024, int(spin_us), int(threads)

    @cute.jit
    def __call__(self, out: cute.Tensor, stream):
        self.kernel(out).launch(grid=[self.blocks, 1, 1], block=[self.threads, 1, 1], smem=self.smem_bytes, stream=stream,
                                use_pdl=False)

    @cute.kernel
    def kernel(self, out: cute.Tensor):
        if cutlass.const_expr(IKET):
            _iket.range_push("hp_life")
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Int32, cute.make_layout((self.smem_bytes // 4,)), byte_alignment=16)
        buf[t] = Int32(b)
        cute.arch.barrier()
        for i in cutlass.range(self.spin_us, unroll=1):
            cute.arch.inline_ptx("nanosleep.u32 1000;")
        cute.arch.barrier()
        if t == 0:
            out[b] = buf[(t + 1) % self.threads] + Int32(1)
        if cutlass.const_expr(IKET):
            _iket.range_pop()
