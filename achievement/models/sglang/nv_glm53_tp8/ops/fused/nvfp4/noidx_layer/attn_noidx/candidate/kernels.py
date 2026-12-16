"""Owned CuTe DSL kernels of the candidate (SIMT stage kernels).

Every kernel is specialized on `metadata` (python ints become compile-time constants); nothing is
specialized on tensor values. All tensors are passed FLAT (1-D, contiguous, base-aligned).
"""
from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32
from cutlass.cute.nvgpu import warp as _warp
from cutlass.cute.experimental import iket as _iket
from .kernels_splitk_cta import cta_arrive, cta_rearm

IKET = False

WARP = 32
LDSM_T_B8 = "ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
LD_RELAXED_GPU_S32 = "ld.relaxed.gpu.global.s32 {$w0}, [{$r0}];"
MULTIMEM_ST_V4 = "multimem.st.relaxed.sys.global.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};"
LD_RELAXED_GPU_V4 = "ld.relaxed.gpu.global.v4.u32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
LD_GLOBAL_V4 = "ld.global.v4.u32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
ST_GLOBAL_V4 = "st.global.v4.u32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};"
ST_RELAXED_GPU_V4 = "st.relaxed.gpu.global.v4.u32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};"
CVT_BF16X2 = "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};"           # word = bf16(hi) << 16 | bf16(lo)
SEAM_SENT32 = 0x80008000                                          # two BF16 -0.0: the slot's "not written" pattern
SEAM_SENT_I32 = SEAM_SENT32 - (1 << 32)
WORD_HAS_SENT = ("{\n.reg .pred p, q;\n.reg .b32 lo, hi;\nand.b32 lo, {$r0}, 0xffff;\nand.b32 hi, {$r0}, 0xffff0000;\n"
                 "setp.eq.u32 p, lo, 0x8000;\nsetp.eq.u32 q, hi, 0x80000000;\nor.pred p, p, q;\nselp.u32 {$w0}, 1, 0, p;\n}")
SANITIZE_BF16X2 = ("{\n.reg .pred p, q;\n.reg .b32 lo, hi, r;\nand.b32 lo, {$r0}, 0xffff;\nand.b32 hi, {$r0}, 0xffff0000;\n"
                   "setp.eq.u32 p, lo, 0x8000;\nsetp.eq.u32 q, hi, 0x80000000;\nmov.b32 r, {$r0};\n"
                   "@p and.b32 r, r, 0xffff0000;\n@q and.b32 r, r, 0x0000ffff;\nmov.b32 {$w0}, r;\n}")
NANOSLEEP_100 = "nanosleep.u32 100;"
NANOSLEEP_200 = "nanosleep.u32 200;"
FP8_MAX = 448.0
MMA_ROWS_A, MMA_ROWS_B, MMA_K = 16, 8, 32          # warp-level FP8 MMA instruction: A rows, B rows, K

PDL = False
PDL_PREFETCH = False
PDL_WK_NOWAIT = False
PDL_GEMM_PF = False
# PDL_TF (this task's TUNE tf=1): pdl_start issues launch_dependents BEFORE griddepcontrol.wait (see pdl_start).
PDL_TF = False
PDL_LOGITS_PF = False
PDL_SCORES = True
PDL_TOPK = True
PDL_LOGITS = True


@cute.jit
def pdl_start():
    if cutlass.const_expr(PDL):
        if cutlass.const_expr(PDL_TF):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
        else:
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def pdl_start_tf(tf: cutlass.Constexpr[bool]):
    if cutlass.const_expr(PDL):
        if cutlass.const_expr(tf):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
        else:
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def block_sum(val: Float32, buf: cute.Tensor, warps: cutlass.Constexpr[int]) -> Float32:
    """Sum of `val` over all threads of the block (every thread gets the same bits).
    buf: shared-memory scratch with >= `warps` Float32 slots, used by no other reduction. All threads must call this."""
    lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
    wsum = cute.arch.warp_reduction(val, operator.add)
    if lane == 0:
        buf[warp] = wsum
    cute.arch.barrier()
    part = Float32(0.0)
    if lane < warps:
        part = buf[lane]
    return cute.arch.warp_reduction(part, operator.add)


@cute.jit
def block_amax(val: Float32, buf: cute.Tensor, warps: cutlass.Constexpr[int]) -> Float32:
    """Max of `val` (already non-negative) over all threads of the block."""
    lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
    wmax = cute.arch.warp_redux_sync(val, "fmax")
    if lane == 0:
        buf[warp] = wmax
    cute.arch.barrier()
    part = Float32(0.0)
    if lane < warps:
        part = buf[lane]
    return cute.arch.warp_redux_sync(part, "fmax")


@cute.jit
def pow2_scale_exp(amax: Float32) -> Int32:
    """Biased exponent e of the smallest power of two >= amax / 448 (fp8.quant_groups_pow2):
    raw = amax * float32(1/448); e = exp(raw) + (mantissa != 0), clamped to [1, 254]."""
    raw = amax * Float32(1.0 / FP8_MAX)
    bits = raw.bitcast(Int32)
    e = ((bits >> 23) & 0xFF) + (1 if (bits & 0x7FFFFF) != 0 else 0)
    return 1 if e < 1 else (254 if e > 254 else e)


@cute.jit
def packed_act_index(row: Int32, k: Int32) -> Int32:
    kk = k & 31
    lane = ((kk & 15) >> 2) + 4 * row
    return ((k >> 5) * WARP + lane) * 8 + (kk & 3) + 4 * (kk >> 4)


# --------------------------------------------------------------------------- group quantizer
class GroupQuant:
    """x BF16 [rows * K] -> q FP8, s FP32 [rows * K/128]  (pow2 group scales), bit-equal to
    attention_task.fp8.quant_groups_pow2. q is written lane-packed for the FP8 MMA (8 operand rows; the rows
    >= `rows` are NOT written: their accumulators are discarded by the consumer), see packed_act_index. With `emit_bf16` the unquantized input is also written
    lane-packed for the BF16 MMA (pb, see packed_bf16_index), so a BF16 GEMM on the same activations needs no
    pack kernel."""

    def __init__(self, rows: int, K: int, emit_bf16: bool = False):
        assert K % 128 == 0 and rows <= 8
        self.rows, self.K, self.G, self.emit_bf16 = rows, K, K // 128, emit_bf16
        self.tf = False                                          # per-kernel trigger-first (build.py, TUNE tf bit 16)

    @cute.jit
    def __call__(self, x: cute.Tensor, q: cute.Tensor, s: cute.Tensor, pb: cute.Tensor, stream):
        self.kernel(x, q, s, pb).launch(grid=[self.rows * self.G, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, x: cute.Tensor, q: cute.Tensor, s: cute.Tensor, pb: cute.Tensor):
        pdl_start_tf(self.tf)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=8)
        r = bidx // self.G
        g = bidx - r * self.G
        xb = x[bidx * 128 + tidx]
        if cutlass.const_expr(self.emit_bf16):
            pb[packed_bf16_index(r, g * 128 + tidx)] = xb
        v = xb.to(Float32)
        amax = block_amax(cute.math.absf(v), buf, 4)
        amax = amax if amax > Float32(1e-10) else Float32(1e-10)
        e = pow2_scale_exp(amax)
        inv = ((254 - e) << 23).bitcast(Float32)
        q[packed_act_index(r, g * 128 + tidx)] = (v * inv).to(Float8E4M3FN)
        if tidx == 0:
            s[bidx] = (e << 23).bitcast(Float32)


class GroupQuant4(GroupQuant):

    def __init__(self, rows: int, K: int, emit_bf16: bool = False):
        super().__init__(rows, K, emit_bf16)
        assert (rows * self.G) % 4 == 0
        self.blocks = rows * self.G // 4

    @cute.jit
    def __call__(self, x: cute.Tensor, q: cute.Tensor, s: cute.Tensor, pb: cute.Tensor, stream):
        self.kernel(x, q, s, pb).launch(grid=[self.blocks, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, x: cute.Tensor, q: cute.Tensor, s: cute.Tensor, pb: cute.Tensor):
        pdl_start_tf(self.tf)
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        gb = bidx * 4 + warp                                     # (row, group) of this warp = GroupQuant's block index
        r = gb // self.G
        g = gb - r * self.G
        k0 = g * 128 + lane * 4
        xv = cute.make_rmem_tensor((4,), BFloat16)
        cute.autovec_copy(cute.make_tensor((x.iterator + gb * 128 + lane * 4).align(8), cute.make_layout((4,))), xv)
        vs = []
        for c in cutlass.range_constexpr(4):
            vs.append(xv[c].to(Float32))
        a = cute.math.max(cute.math.max(cute.math.absf(vs[0]), cute.math.absf(vs[1])),
                          cute.math.max(cute.math.absf(vs[2]), cute.math.absf(vs[3])))
        amax = cute.arch.warp_redux_sync(a, "fmax")
        amax = amax if amax > Float32(1e-10) else Float32(1e-10)
        e = pow2_scale_exp(amax)
        inv = ((254 - e) << 23).bitcast(Float32)
        base = packed_act_index(r, k0)                           # k0 % 4 == 0: the four bytes are consecutive
        for c in cutlass.range_constexpr(4):
            q[base + c] = (vs[c] * inv).to(Float8E4M3FN)
        if cutlass.const_expr(self.emit_bf16):
            for c in cutlass.range_constexpr(4):
                pb[packed_bf16_index(r, k0 + c)] = xv[c]
        if lane == 0:
            s[gb] = (e << 23).bitcast(Float32)


# --------------------------------------------------------------------------- stage 1 tail
class SumSquares:
    """u BF16 [rows * width] -> ss FP32 [rows * blocks]: sum of squares of each 128-column block
    (first `blocks` blocks of every row), accumulated in float32."""

    def __init__(self, rows: int, width: int, blocks: int):
        self.rows, self.width, self.blocks = rows, width, blocks

    @cute.jit
    def __call__(self, u: cute.Tensor, ss: cute.Tensor, stream):
        self.kernel(u, ss).launch(grid=[self.rows * self.blocks, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, u: cute.Tensor, ss: cute.Tensor):
        pdl_start()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=8)
        m = bidx // self.blocks
        b = bidx - m * self.blocks
        v = u[m * self.width + b * 128 + tidx].to(Float32)
        total = block_sum(v * v, buf, 4)
        if tidx == 0:
            ss[bidx] = total


class LatentNorms:
    """Everything that follows the fused q_a|kv_a projection `u` BF16 [M * (q_lora + kv_lora + rope)]:

      q_lat   = rmsnorm(u[:, :q_lora]) rounded to BF16 -> ql BF16 [M, q_lora], row-major. On this NVFP4
                checkpoint q_b is a BF16 linear, so there is no activation quantizer here any more:
                no group amax, no scales, no lane packing.
      key_lat = rmsnorm(u[:, q_lora:q_lora+kv_lora]) rounded to BF16, FP8 cast (scale 1) -> kv row bytes [0, kv_lora)
      k_rope  = rotate(u[:, q_lora+kv_lora:]) FP8 cast (scale 1)                          -> kv row bytes [kv_lora, +rope)

    The KV rows are written at `positions` (the cache side effect of the call).
    ss: per-128-block sums of squares from SumSquares; nw: FP32 [q_lora + kv_lora] = q_norm | k_norm.
    """

    def __init__(self, M: int, q_lora: int, kv_lora: int, rope: int, eps: float, kv_row: int):
        assert q_lora % 128 == 0 and kv_lora % 128 == 0 and rope <= 128 and rope % 2 == 0
        self.M, self.q_lora, self.kv_lora, self.rope, self.eps, self.kv_row = M, q_lora, kv_lora, rope, eps, kv_row
        self.width = q_lora + kv_lora + rope
        self.qb, self.kb = q_lora // 128, kv_lora // 128
        self.blocks = self.qb + self.kb + 1
        assert self.qb <= 32 and self.kb <= 32

    @cute.jit
    def __call__(self, u: cute.Tensor, ss: cute.Tensor, nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
                 ql: cute.Tensor, kv8: cute.Tensor, stream):
        self.kernel(u, ss, nw, cos_sin, pos, ql, kv8).launch(
            grid=[self.M * self.blocks, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, u: cute.Tensor, ss: cute.Tensor, nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
               ql: cute.Tensor, kv8: cute.Tensor):
        pdl_start()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        sbuf = smem.allocate_tensor(Float32, cute.make_layout((1,)), byte_alignment=8)
        qb, kb = self.qb, self.kb
        nss = qb + kb
        row = bidx // self.blocks
        b = bidx - row * self.blocks
        m = row
        is_q = b < qb
        is_k = (b >= qb) & (b < nss)
        is_r = b >= nss
        col = b * 128 + tidx
        valid = col < self.width
        col = col if valid else self.width - 1
        i = m * self.width + col
        x = u[i].to(Float32)

        # row sum of squares of this block's region: thread 0 adds the partial sums, everyone reads it
        if tidx == 0:
            first = m * nss + (0 if is_q else qb)
            count = qb if is_q else kb
            tot = Float32(0.0)
            for j in cutlass.range_constexpr(max(qb, kb)):
                tot = tot + (ss[first + j] if j < count else Float32(0.0))
            sbuf[0] = tot
        cute.arch.barrier()
        n_elems = Float32(float(self.q_lora)) if is_q else Float32(float(self.kv_lora))
        r = cute.math.rsqrt(sbuf[0] / n_elems + Float32(self.eps))
        wcol = col if col < nss * 128 else 0
        y = ((x * r) * nw[wcol]).to(BFloat16).to(Float32)

        # rotary part: pair (2j, 2j+1); the row base and the region base are even, so partner = i ^ 1
        p = pos[m].to(Int32)
        rc = col - nss * 128
        rc = rc if rc > 0 else 0
        j = rc >> 1
        cosv = cos_sin[p * self.rope + j]
        sinv = cos_sin[p * self.rope + self.rope // 2 + j]
        other = u[i ^ 1].to(Float32)
        rot = (x * cosv - other * sinv) if (rc & 1) == 0 else (other * sinv + x * cosv)

        if is_q:
            ql[m * self.q_lora + col] = y.to(BFloat16)
        if is_k:
            kv8[p * self.kv_row + (col - self.q_lora)] = y.to(Float8E4M3FN)
        if is_r & valid:
            kv8[p * self.kv_row + self.kv_lora + rc] = rot.to(Float8E4M3FN)


class LatentNorms2:

    BLOCK = 1024

    def __init__(self, M: int, q_lora: int, kv_lora: int, rope: int, eps: float, kv_row: int):
        assert q_lora == 2 * self.BLOCK and kv_lora + rope <= self.BLOCK and kv_lora % 128 == 0 and rope % 2 == 0
        assert (q_lora + kv_lora) % 2 == 0
        self.M, self.q_lora, self.kv_lora, self.rope, self.eps, self.kv_row = M, q_lora, kv_lora, rope, eps, kv_row
        self.width = q_lora + kv_lora + rope
        self.qb = q_lora // 128

    @cute.jit
    def __call__(self, u: cute.Tensor, nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
                 ql: cute.Tensor, kv8: cute.Tensor, stream):
        self.kernel(u, nw, cos_sin, pos, ql, kv8).launch(grid=[self.M * 2, 1, 1], block=[self.BLOCK, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, u: cute.Tensor, nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
               ql: cute.Tensor, kv8: cute.Tensor):
        pdl_start()
        bidx, _, _ = cute.arch.block_idx()
        self.body(bidx, u, nw, cos_sin, pos, ql, kv8)

    @cute.jit
    def body(self, bidx: Int32, u: cute.Tensor, nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
             ql: cute.Tensor, kv8: cute.Tensor):
        t, _, _ = cute.arch.thread_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        buf_ss = smem.allocate_tensor(Float32, cute.make_layout((WARP,)), byte_alignment=8)
        m = bidx // 2
        is_q = (bidx - m * 2) == 0
        is_kb = (bidx - m * 2) == 1
        is_k = is_kb & (t < self.kv_lora)
        is_r = is_kb & (t >= self.kv_lora) & (t < self.kv_lora + self.rope)
        # element 0: q column t | k column t | rope column; element 1: q column t + 1024 (q block only)
        kcol = self.q_lora + (t if t < self.kv_lora + self.rope else 0)
        c0 = t if is_q else kcol
        c1 = (t + self.BLOCK) if is_q else 0
        i0 = m * self.width + c0
        x0 = u[i0].to(Float32)
        x1 = u[m * self.width + c1].to(Float32)
        normed0 = is_q | is_k
        sq = (x0 * x0 if normed0 else Float32(0.0)) + (x1 * x1 if is_q else Float32(0.0))
        tot = block_sum(sq, buf_ss, WARP)
        n_elems = Float32(float(self.q_lora)) if is_q else Float32(float(self.kv_lora))
        r = cute.math.rsqrt(tot / n_elems + Float32(self.eps))
        y0 = ((x0 * r) * nw[c0 if normed0 else 0]).to(BFloat16).to(Float32)
        y1 = ((x1 * r) * nw[c1]).to(BFloat16).to(Float32)
        # rotary part: pair (2j, 2j+1); row base and region base are even, so partner = i ^ 1
        p = pos[m].to(Int32)
        rc = (t - self.kv_lora) if is_r else 0
        j = rc >> 1
        cosv = cos_sin[p * self.rope + j]
        sinv = cos_sin[p * self.rope + self.rope // 2 + j]
        other = u[i0 ^ 1].to(Float32)
        rot = (x0 * cosv - other * sinv) if (rc & 1) == 0 else (other * sinv + x0 * cosv)
        if is_q:
            ql[m * self.q_lora + c0] = y0.to(BFloat16)
            ql[m * self.q_lora + c1] = y1.to(BFloat16)
        if is_k:
            kv8[p * self.kv_row + t] = y0.to(Float8E4M3FN)
        if is_r:
            kv8[p * self.kv_row + self.kv_lora + rc] = rot.to(Float8E4M3FN)


# --------------------------------------------------------------------------- indexer
class IndexQuery:
    """v BF16 [M * v_width] holds the index query at column `iq_off` as [heads, 128]; kg BF16 [M * kg_width]
    holds the gate weights at column `gate_off`. Rotate the first `rope` dims of every head, one float32
    scale per head (max(1e-4, amax) / 448, true division), FP8 -> iq8 [M * heads * 128], written lane-packed
    per (row, group of 8 heads) as B operands of the index-score MMA (packed_act_index(head % 8, dim));
    gates[m, h] = (gate_w * gate_scale) * scale."""

    def __init__(self, M: int, heads: int, dim: int, rope: int, v_width: int, iq_off: int, kg_width: int, gate_off: int,
                 gate_scale: float):
        assert dim == 128 and iq_off % 2 == 0 and v_width % 2 == 0
        self.M, self.heads, self.dim, self.rope = M, heads, dim, rope
        self.v_width, self.iq_off, self.kg_width, self.gate_off, self.gate_scale = v_width, iq_off, kg_width, gate_off, gate_scale

    @cute.jit
    def __call__(self, v: cute.Tensor, kg: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, fp8_max: cute.Tensor,
                 iq8: cute.Tensor, gates: cute.Tensor, stream):
        self.kernel(v, kg, cos_sin, pos, fp8_max, iq8, gates).launch(
            grid=[self.M * self.heads, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, v: cute.Tensor, kg: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, fp8_max: cute.Tensor,
               iq8: cute.Tensor, gates: cute.Tensor):
        pdl_start()
        d, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=8)
        m = bidx // self.heads
        h = bidx - m * self.heads
        i = m * self.v_width + self.iq_off + h * 128 + d
        x = v[i].to(Float32)
        other = v[i ^ 1].to(Float32)
        p = pos[m].to(Int32)
        j = (d >> 1) if d < self.rope else 0
        cosv = cos_sin[p * self.rope + j]
        sinv = cos_sin[p * self.rope + self.rope // 2 + j]
        rot = (x * cosv - other * sinv) if (d & 1) == 0 else (other * sinv + x * cosv)
        x = rot if d < self.rope else x
        amax = block_amax(cute.math.absf(x), buf, 4)
        amax = amax if amax > Float32(1e-4) else Float32(1e-4)
        scale = amax / fp8_max[0]                       # a loaded divisor: a true float32 division
        inv = Float32(1.0) / scale
        hg = h // MMA_ROWS_B
        iq8[(m * (self.heads // MMA_ROWS_B) + hg) * (MMA_ROWS_B * 128) + packed_act_index(h - hg * MMA_ROWS_B, d)] = (x * inv).to(Float8E4M3FN)
        if d == 0:
            gw = kg[m * self.kg_width + self.gate_off + h].to(Float32)
            gates[bidx] = (gw * Float32(self.gate_scale)) * scale


class IndexKey:
    """kg BF16 [M * kg_width], index key at columns [0, 128): float32 LayerNorm, rotate the first `rope`
    dims, round to BF16, one float32 scale (max(1e-4, amax) / 448), FP8; written into the paged index cache
    at token positions[m]: key bytes at page * page_bytes + slot * 128, scale (float32) at
    page * page_bytes + 64 * 128 + slot * 4. ix8 / ixf are FP8 / FP32 views of the same cache storage."""

    def __init__(self, M: int, dim: int, rope: int, kg_width: int, ln_eps: float, page: int, page_bytes: int):
        assert dim == 128 and page_bytes % 4 == 0
        self.M, self.dim, self.rope, self.kg_width, self.ln_eps = M, dim, rope, kg_width, ln_eps
        self.page, self.page_bytes = page, page_bytes

    @cute.jit
    def __call__(self, kg: cute.Tensor, lw: cute.Tensor, lb: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
                 fp8_max: cute.Tensor, ix8: cute.Tensor, ixf: cute.Tensor, stream):
        self.kernel(kg, lw, lb, cos_sin, pos, fp8_max, ix8, ixf).launch(
            grid=[self.M, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, kg: cute.Tensor, lw: cute.Tensor, lb: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
               fp8_max: cute.Tensor, ix8: cute.Tensor, ixf: cute.Tensor):
        pdl_start()
        d, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=8)
        buf_m = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=8)
        buf_v = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=8)
        x = kg[m * self.kg_width + d].to(Float32)
        mean = block_sum(x, buf_m, 4) / Float32(128.0)
        c = x - mean
        var = block_sum(c * c, buf_v, 4) / Float32(128.0)
        y = (c * cute.math.rsqrt(var + Float32(self.ln_eps))) * lw[d] + lb[d]
        # rotary on the first `rope` dims: the partner (d ^ 1) lives in the neighbouring lane
        other = cute.arch.shuffle_sync_bfly(y, offset=1, mask=-1, mask_and_clamp=31)
        p = pos[m].to(Int32)
        j = (d >> 1) if d < self.rope else 0
        cosv = cos_sin[p * self.rope + j]
        sinv = cos_sin[p * self.rope + self.rope // 2 + j]
        rot = (y * cosv - other * sinv) if (d & 1) == 0 else (other * sinv + y * cosv)
        y = rot if d < self.rope else y
        y = y.to(BFloat16).to(Float32)
        amax = block_amax(cute.math.absf(y), buf, 4)
        amax = amax if amax > Float32(1e-4) else Float32(1e-4)
        scale = amax / fp8_max[0]
        inv = Float32(1.0) / scale
        page = p // self.page
        slot = p - page * self.page
        ix8[page * self.page_bytes + slot * 128 + d] = (y * inv).to(Float8E4M3FN)
        if d == 0:
            ixf[page * (self.page_bytes // 4) + self.page * 32 + slot] = scale


class IndexQueryKey:
    """Fused launch for IndexQuery and IndexKey.

    The two computations share ``kg`` but have no data dependency.  A block
    whose local id is one of the index heads performs the query quantization;
    the extra local block performs the key LayerNorm/rope/cache write.  This
    preserves the old block mapping exactly while removing one dispatch from
    every complete call.
    """

    def __init__(self, M: int, heads: int, dim: int, rope: int, v_width: int, iq_off: int,
                 kg_width: int, gate_off: int, gate_scale: float, ln_eps: float,
                 page: int, page_bytes: int):
        assert dim == 128 and heads % MMA_ROWS_B == 0 and page_bytes % 4 == 0
        self.M, self.heads, self.dim, self.rope = M, heads, dim, rope
        self.v_width, self.iq_off, self.kg_width, self.gate_off = v_width, iq_off, kg_width, gate_off
        self.gate_scale, self.ln_eps, self.page, self.page_bytes = gate_scale, ln_eps, page, page_bytes

    @cute.jit
    def __call__(self, v: cute.Tensor, kg: cute.Tensor, lw: cute.Tensor, lb: cute.Tensor,
                 cos_sin: cute.Tensor, pos: cute.Tensor, fp8_max: cute.Tensor,
                 iq8: cute.Tensor, gates: cute.Tensor, ix8: cute.Tensor, ixf: cute.Tensor, stream):
        self.kernel(v, kg, lw, lb, cos_sin, pos, fp8_max, iq8, gates, ix8, ixf).launch(
            grid=[self.M * (self.heads + 1), 1, 1], block=[128, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, v: cute.Tensor, kg: cute.Tensor, lw: cute.Tensor, lb: cute.Tensor,
               cos_sin: cute.Tensor, pos: cute.Tensor, fp8_max: cute.Tensor,
               iq8: cute.Tensor, gates: cute.Tensor, ix8: cute.Tensor, ixf: cute.Tensor):
        pdl_start()
        bidx, _, _ = cute.arch.block_idx()
        self.body(bidx, v, kg, lw, lb, cos_sin, pos, fp8_max, iq8, gates, ix8, ixf)

    @cute.jit
    def body(self, bidx: Int32, v: cute.Tensor, kg: cute.Tensor, lw: cute.Tensor, lb: cute.Tensor,
             cos_sin: cute.Tensor, pos: cute.Tensor, fp8_max: cute.Tensor,
             iq8: cute.Tensor, gates: cute.Tensor, ix8: cute.Tensor, ixf: cute.Tensor):
        d, _, _ = cute.arch.thread_idx()
        local = bidx % (self.heads + 1)
        m = bidx // (self.heads + 1)
        p = pos[m].to(Int32)
        if local < self.heads:
            h = local
            smem = cutlass.utils.SmemAllocator()
            buf = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=8)
            i = m * self.v_width + self.iq_off + h * 128 + d
            x = v[i].to(Float32)
            other = v[i ^ 1].to(Float32)
            j = (d >> 1) if d < self.rope else 0
            cosv = cos_sin[p * self.rope + j]
            sinv = cos_sin[p * self.rope + self.rope // 2 + j]
            rot = (x * cosv - other * sinv) if (d & 1) == 0 else (other * sinv + x * cosv)
            x = rot if d < self.rope else x
            amax = block_amax(cute.math.absf(x), buf, 4)
            amax = amax if amax > Float32(1e-4) else Float32(1e-4)
            scale = amax / fp8_max[0]
            inv = Float32(1.0) / scale
            hg = h // MMA_ROWS_B
            iq8[(m * (self.heads // MMA_ROWS_B) + hg) * (MMA_ROWS_B * 128)
                + packed_act_index(h - hg * MMA_ROWS_B, d)] = (x * inv).to(Float8E4M3FN)
            if d == 0:
                gw = kg[m * self.kg_width + self.gate_off + h].to(Float32)
                gates[m * self.heads + h] = (gw * Float32(self.gate_scale)) * scale
        else:
            smem = cutlass.utils.SmemAllocator()
            buf = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=8)
            buf_m = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=8)
            buf_v = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=8)
            x = kg[m * self.kg_width + d].to(Float32)
            mean = block_sum(x, buf_m, 4) / Float32(128.0)
            c = x - mean
            var = block_sum(c * c, buf_v, 4) / Float32(128.0)
            y = (c * cute.math.rsqrt(var + Float32(self.ln_eps))) * lw[d] + lb[d]
            other = cute.arch.shuffle_sync_bfly(y, offset=1, mask=-1, mask_and_clamp=31)
            j = d >> 1 if d < self.rope else 0
            cosv = cos_sin[p * self.rope + j]
            sinv = cos_sin[p * self.rope + self.rope // 2 + j]
            rot = (y * cosv - other * sinv) if (d & 1) == 0 else (other * sinv + y * cosv)
            y = rot if d < self.rope else y
            y = y.to(BFloat16).to(Float32)
            amax = block_amax(cute.math.absf(y), buf, 4)
            amax = amax if amax > Float32(1e-4) else Float32(1e-4)
            scale = amax / fp8_max[0]
            inv = Float32(1.0) / scale
            page = p // self.page
            slot = p - page * self.page
            ix8[page * self.page_bytes + slot * 128 + d] = (y * inv).to(Float8E4M3FN)
            if d == 0:
                ixf[page * (self.page_bytes // 4) + self.page * 32 + slot] = scale


# --------------------------------------------------------------------------- attention query
class MlaQuery:
    """q8 FP8 [M * H * (kv_lora + rope)] = FP8(absorbed) | FP8(rotate(q_rope)), scale 1; written per row m
    lane-packed as the 8-row B operand of the attention-logits MMA (packed_act_index(head, column)).
    absorbed BF16 [M * H * kv_lora]; v BF16 [M * v_width] holds the per-head query [H, nope + rope]."""

    def __init__(self, M: int, H: int, kv_lora: int, nope: int, rope: int, v_width: int):
        self.M, self.H, self.kv_lora, self.nope, self.rope, self.v_width = M, H, kv_lora, nope, rope, v_width
        self.row = kv_lora + rope
        assert self.row % WARP == 0 and (nope + rope) % 2 == 0 and v_width % 2 == 0 and nope % 2 == 0

    @cute.jit
    def __call__(self, absorbed: cute.Tensor, v: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, q8: cute.Tensor, stream):
        self.kernel(absorbed, v, cos_sin, pos, q8).launch(
            grid=[self.M * self.H, 1, 1], block=[self.row, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, absorbed: cute.Tensor, v: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, q8: cute.Tensor):
        pdl_start()
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        self.body(bidx * self.row + t, absorbed, v, cos_sin, pos, q8)

    @cute.jit
    def rope_body(self, flat: Int32, v: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, q8: cute.Tensor):
        """Only the rotary columns: flat = (m * H + h) * rope + rope column. The absorbed columns are written by the
        w_kc GEMM itself (Bf16Gemm(fp8_row=...))."""
        bidx = flat // self.rope
        rc = flat - bidx * self.rope
        m = bidx // self.H
        h = bidx - m * self.H
        i = m * self.v_width + h * (self.nope + self.rope) + self.nope + rc
        x = v[i].to(Float32)
        other = v[i ^ 1].to(Float32)
        p = pos[m].to(Int32)
        j = rc >> 1
        cosv = cos_sin[p * self.rope + j]
        sinv = cos_sin[p * self.rope + self.rope // 2 + j]
        rot = (x * cosv - other * sinv) if (rc & 1) == 0 else (other * sinv + x * cosv)
        q8[m * (self.H * self.row) + packed_act_index(h, self.kv_lora + rc)] = rot.to(Float8E4M3FN)

    @cute.jit
    def body(self, flat: Int32, absorbed: cute.Tensor, v: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, q8: cute.Tensor):
        """flat = (m * H + h) * (kv_lora + rope) + column; any launch geometry may call this (no synchronization)."""
        bidx = flat // self.row
        t = flat - bidx * self.row
        m = bidx // self.H
        h = bidx - m * self.H
        is_rope = t >= self.kv_lora
        a_idx = bidx * self.kv_lora + (t if t < self.kv_lora else 0)
        a = absorbed[a_idx].to(Float32)
        rc = (t - self.kv_lora) if is_rope else 0
        i = m * self.v_width + h * (self.nope + self.rope) + self.nope + rc
        x = v[i].to(Float32)
        other = v[i ^ 1].to(Float32)
        p = pos[m].to(Int32)
        j = rc >> 1
        cosv = cos_sin[p * self.rope + j]
        sinv = cos_sin[p * self.rope + self.rope // 2 + j]
        rot = (x * cosv - other * sinv) if (rc & 1) == 0 else (other * sinv + x * cosv)
        out = rot if is_rope else a
        q8[m * (self.H * self.row) + packed_act_index(h, t)] = out.to(Float8E4M3FN)


# --------------------------------------------------------------------------- forced selection
class ForcedSelection:
    """capacity <= index_topk: every earlier token is selected. selection[m, j] = j if j <= positions[m] else -1."""

    def __init__(self, M: int, topk: int):
        assert topk % 128 == 0
        self.M, self.topk = M, topk

    @cute.jit
    def __call__(self, pos: cute.Tensor, sel: cute.Tensor, stream):
        self.kernel(pos, sel).launch(grid=[self.M * self.topk // 128, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, pos: cute.Tensor, sel: cute.Tensor):
        pdl_start()
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        self.body(bidx * 128 + t, pos, sel)

    @cute.jit
    def body(self, i: Int32, pos: cute.Tensor, sel: cute.Tensor):
        m = i // self.topk
        j = i - m * self.topk
        p = pos[m].to(Int32)
        sel[i] = j if j <= p else Int32(-1)


# --------------------------------------------------------------------------- Tensor-Core GEMM (warp-level MMA)
# One warp (32 lanes) owns one 16-row tile of the weight matrix and issues warp-collective FP8 MMA
# instructions `mma.sync.aligned.m16n8k32` (A = 16 weight rows x 32, B = 8 activation rows x 32, FP32
# accumulators in registers). Operands are stored in memory in the instruction's own lane order ("packed"),
# so every lane loads its 16 + 8 bytes with two vector loads. Block scales are powers of two on both sides, so
# each 128-group (4 instructions) is scaled exactly in a register epilogue and summed in float32 -- this is
# bit-equal to attention_task.fp8.fp8_block_linear on all real cases.


def _fp8_mma_op():
    return _warp.MmaFP8Op(Float8E4M3FN, Float32, (MMA_ROWS_A, MMA_ROWS_B, MMA_K))


class PackWeightFp8:
    """SETUP: W FP8 [n_out, K] -> Wp FP8 [n_out/16 * K/32 * 32 lanes * 16 bytes] in MMA lane order."""

    def __init__(self, n_out: int, K: int):
        assert n_out % MMA_ROWS_A == 0 and K % MMA_K == 0
        self.tiles, self.KB = n_out // MMA_ROWS_A, K // MMA_K

    @cute.jit
    def __call__(self, W: cute.Tensor, Wp: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(W, Wp, tm).launch(grid=[self.tiles, self.KB, 1], block=[WARP, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, W: cute.Tensor, Wp: cute.Tensor, tm: cute.TiledMma):
        pdl_start()
        tidx, _, _ = cute.arch.thread_idx()
        tile, kb, _ = cute.arch.block_idx()
        thr = tm.get_slice(tidx)
        src = thr.partition_A(cute.local_tile(W, (MMA_ROWS_A, MMA_K), (tile, kb)))
        dst = cute.make_tensor(Wp.iterator + ((tile * self.KB + kb) * WARP + tidx) * 16, cute.make_layout(((4, 2, 2), 1, 1)))
        cute.basic_copy(src, dst)


class PackActFp8:
    """X FP8 [8, K] (rows >= M are zero padding) -> Xp FP8 [K/32 * 32 lanes * 8 bytes] in MMA lane order."""

    def __init__(self, K: int):
        assert K % MMA_K == 0
        self.KB = K // MMA_K

    @cute.jit
    def __call__(self, X: cute.Tensor, Xp: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(X, Xp, tm).launch(grid=[self.KB, 1, 1], block=[WARP, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, X: cute.Tensor, Xp: cute.Tensor, tm: cute.TiledMma):
        pdl_start()
        tidx, _, _ = cute.arch.thread_idx()
        kb, _, _ = cute.arch.block_idx()
        thr = tm.get_slice(tidx)
        src = thr.partition_B(cute.local_tile(X, (MMA_ROWS_B, MMA_K), (0, kb)))
        dst = cute.make_tensor(Xp.iterator + (kb * WARP + tidx) * 8, cute.make_layout(((4, 2), 1, 1)))
        cute.basic_copy(src, dst)


class BlockFp8Linear:
    """Y BF16 [rows * n_out]:  Y[m, n] = sum_g xs[m, g] * sw[n // 128, g] * sum_{k in g} x8[m, k] * w8[n, k].
    Wp / Xp: lane-packed FP8 operands; swt FP32 [tiles * G]: weight block scale of every (tile, group);
    xs FP32 [rows * G]: activation group scales.

    The instruction chain of one warp is sequential, so the K loop is the latency of the kernel. `segs` warps
    per block (= per 16-row tile) each own G / segs consecutive groups; their scaled partial sums are combined
    through shared memory in a fixed order (one barrier)."""

    def __init__(self, rows: int, n_out: int, K: int, segs: int = 1, wpf: bool = False):
        assert rows <= MMA_ROWS_B and n_out % MMA_ROWS_A == 0 and K % 128 == 0
        self.rows, self.n_out, self.tiles, self.KB, self.G = rows, n_out, n_out // MMA_ROWS_A, K // MMA_K, K // 128
        assert self.G % segs == 0 and 1 <= segs <= WARP
        self.segs, self.seg_g = segs, self.G // segs
        # wpf: the weight fragments of group g + 1 are loaded before the MMAs of group g (depth-1 software pipeline,
        # two alternating register sets, the group loop unrolled by two), see body_wpf
        self.wpf = wpf
        assert not wpf or self.seg_g % 2 == 0

    @cute.jit
    def __call__(self, Wp: cute.Tensor, swt: cute.Tensor, Xp: cute.Tensor, xs: cute.Tensor, Y: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(Wp, swt, Xp, xs, Y, tm).launch(grid=[self.tiles, 1, 1], block=[WARP * self.segs, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, Wp: cute.Tensor, swt: cute.Tensor, Xp: cute.Tensor, xs: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma):
        tile, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.wpf):
            # with PDL the weights of the first group (independent of the producer grid) are loaded BEFORE
            # griddepcontrol.wait, inside body_wpf; the dependents are released first
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_launch_dependents()
            self.body_wpf(tile, Wp, swt, Xp, xs, Y, tm)
        else:
            pdl_start()
            self.body(tile, Wp, swt, Xp, xs, Y, tm)

    @cute.jit
    def group_mma(self, tile: Int32, g: Int32, rAs, rB: cute.Tensor, rC: cute.Tensor, Xp: cute.Tensor, tm: cute.TiledMma):
        """The four MMAs of group g with the weight fragments already in rAs (activation fragments loaded here)."""
        lane = cute.arch.lane_idx()
        rC.fill(0.0)
        for c in cutlass.range_constexpr(4):
            kb = g * 4 + c
            srcB = cute.make_tensor((Xp.iterator + (kb * WARP + lane) * 8).align(8), cute.make_layout(((4, 2), 1, 1)))
            cute.autovec_copy(srcB, rB)
            cute.gemm(tm, rC, rAs[c], rB, rC)

    @cute.jit
    def load_w(self, tile: Int32, g: Int32, rAs, Wp: cute.Tensor):
        lane = cute.arch.lane_idx()
        for c in cutlass.range_constexpr(4):
            kb = g * 4 + c
            srcA = cute.make_tensor((Wp.iterator + ((tile * self.KB + kb) * WARP + lane) * 16).align(16),
                                    cute.make_layout(((4, 2, 2), 1, 1)))
            cute.autovec_copy(srcA, rAs[c])

    @cute.jit
    def body_wpf(self, tile: Int32, Wp: cute.Tensor, swt: cute.Tensor, Xp: cute.Tensor, xs: cute.Tensor, Y: cute.Tensor,
                 tm: cute.TiledMma):
        """`body` with the weight fragments of the NEXT group loaded before the MMAs of the current one (two register
        sets, group loop unrolled by two so no fragment is ever copied)."""
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        thr = tm.get_slice(lane)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        m0, n0 = c00[0], c00[1]
        m1, n1 = c11[0], c11[1]
        rA0 = []
        rA1 = []
        for c in cutlass.range_constexpr(4):
            rA0.append(tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_K))))))
            rA1.append(tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_K))))))
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Y.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        na = n0 if n0 < self.rows else 0
        nb = n1 if n1 < self.rows else 0
        t00 = Float32(0.0)
        t10 = Float32(0.0)
        t01 = Float32(0.0)
        t11 = Float32(0.0)
        first_g = seg * self.seg_g
        self.load_w(tile, first_g, rA0, Wp)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()                     # the activations / scales come from the producer grid
        for gi2 in cutlass.range(self.seg_g // 2):
            g = first_g + 2 * gi2
            self.load_w(tile, g + 1, rA1, Wp)                  # next group's weights, in flight during this group
            self.group_mma(tile, g, rA0, rB, rC, Xp, tm)
            s = swt[tile * self.G + g]
            sa = xs[na * self.G + g] * s
            sb = xs[nb * self.G + g] * s
            t00 = t00 + rC[((0, 0), 0, 0)] * sa
            t10 = t10 + rC[((1, 0), 0, 0)] * sb
            t01 = t01 + rC[((0, 1), 0, 0)] * sa
            t11 = t11 + rC[((1, 1), 0, 0)] * sb
            g2 = g + 2 if (2 * gi2 + 2) < self.seg_g else g + 1
            self.load_w(tile, g2, rA0, Wp)                     # the group after the next (clamped on the last pair)
            self.group_mma(tile, g + 1, rA1, rB, rC, Xp, tm)
            s = swt[tile * self.G + g + 1]
            sa = xs[na * self.G + g + 1] * s
            sb = xs[nb * self.G + g + 1] * s
            t00 = t00 + rC[((0, 0), 0, 0)] * sa
            t10 = t10 + rC[((1, 0), 0, 0)] * sb
            t01 = t01 + rC[((0, 1), 0, 0)] * sa
            t11 = t11 + rC[((1, 1), 0, 0)] * sb
        if cutlass.const_expr(self.segs > 1):
            smem = cutlass.utils.SmemAllocator()
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base = (seg * WARP + lane) * 4
            part[base + 0] = t00
            part[base + 1] = t10
            part[base + 2] = t01
            part[base + 3] = t11
            cute.arch.barrier()
        if seg == 0:
            if cutlass.const_expr(self.segs > 1):
                t00 = Float32(0.0)
                t10 = Float32(0.0)
                t01 = Float32(0.0)
                t11 = Float32(0.0)
                for sg in cutlass.range_constexpr(self.segs):
                    t00 = t00 + part[(sg * WARP + lane) * 4 + 0]
                    t10 = t10 + part[(sg * WARP + lane) * 4 + 1]
                    t01 = t01 + part[(sg * WARP + lane) * 4 + 2]
                    t11 = t11 + part[(sg * WARP + lane) * 4 + 3]
            if n0 < self.rows:
                Y[n0 * self.n_out + tile * MMA_ROWS_A + m0] = t00.to(BFloat16)
                Y[n0 * self.n_out + tile * MMA_ROWS_A + m1] = t01.to(BFloat16)
            if n1 < self.rows:
                Y[n1 * self.n_out + tile * MMA_ROWS_A + m0] = t10.to(BFloat16)
                Y[n1 * self.n_out + tile * MMA_ROWS_A + m1] = t11.to(BFloat16)

    @cute.jit
    def body(self, tile: Int32, Wp: cute.Tensor, swt: cute.Tensor, Xp: cute.Tensor, xs: cute.Tensor, Y: cute.Tensor,
             tm: cute.TiledMma):
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        thr = tm.get_slice(lane)
        # (weight row m, activation row n) of this lane's four accumulators, from the instruction's own layout
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        m0, n0 = c00[0], c00[1]
        m1, n1 = c11[0], c11[1]
        rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_K)))))
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Y.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        na = n0 if n0 < self.rows else 0
        nb = n1 if n1 < self.rows else 0
        t00 = Float32(0.0)
        t10 = Float32(0.0)
        t01 = Float32(0.0)
        t11 = Float32(0.0)
        for gi in cutlass.range(self.seg_g):
            g = seg * self.seg_g + gi
            rC.fill(0.0)
            for c in cutlass.range_constexpr(4):
                kb = g * 4 + c
                srcA = cute.make_tensor((Wp.iterator + ((tile * self.KB + kb) * WARP + lane) * 16).align(16),
                                        cute.make_layout(((4, 2, 2), 1, 1)))
                srcB = cute.make_tensor((Xp.iterator + (kb * WARP + lane) * 8).align(8), cute.make_layout(((4, 2), 1, 1)))
                cute.autovec_copy(srcA, rA)
                cute.autovec_copy(srcB, rB)
                cute.gemm(tm, rC, rA, rB, rC)
            s = swt[tile * self.G + g]
            sa = xs[na * self.G + g] * s
            sb = xs[nb * self.G + g] * s
            t00 = t00 + rC[((0, 0), 0, 0)] * sa
            t10 = t10 + rC[((1, 0), 0, 0)] * sb
            t01 = t01 + rC[((0, 1), 0, 0)] * sa
            t11 = t11 + rC[((1, 1), 0, 0)] * sb
        if cutlass.const_expr(self.segs > 1):
            smem = cutlass.utils.SmemAllocator()
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base = (seg * WARP + lane) * 4
            part[base + 0] = t00
            part[base + 1] = t10
            part[base + 2] = t01
            part[base + 3] = t11
            cute.arch.barrier()
        if seg == 0:                                    # only warp 0 combines and writes; the others are done
            if cutlass.const_expr(self.segs > 1):
                t00 = Float32(0.0)
                t10 = Float32(0.0)
                t01 = Float32(0.0)
                t11 = Float32(0.0)
                for sg in cutlass.range_constexpr(self.segs):
                    t00 = t00 + part[(sg * WARP + lane) * 4 + 0]
                    t10 = t10 + part[(sg * WARP + lane) * 4 + 1]
                    t01 = t01 + part[(sg * WARP + lane) * 4 + 2]
                    t11 = t11 + part[(sg * WARP + lane) * 4 + 3]
            if n0 < self.rows:
                Y[n0 * self.n_out + tile * MMA_ROWS_A + m0] = t00.to(BFloat16)
                Y[n0 * self.n_out + tile * MMA_ROWS_A + m1] = t01.to(BFloat16)
            if n1 < self.rows:
                Y[n1 * self.n_out + tile * MMA_ROWS_A + m0] = t10.to(BFloat16)
                Y[n1 * self.n_out + tile * MMA_ROWS_A + m1] = t11.to(BFloat16)


class BlockFp8LinearQ:
    """BlockFp8Linear with the activation quantizer (GroupQuant) fused into the block prologue: every block reads the
    BF16 activation X [rows, K] (row-major), quantizes all rows x groups into a shared-memory lane-packed operand
    (rows >= `rows` zero) with the group scales, then runs the same MMA loop as BlockFp8Linear from shared memory.
    Redundant across blocks (each block quantizes everything) but saves the quantizer launch."""

    def __init__(self, rows: int, n_out: int, K: int, segs: int = 8):
        assert rows <= MMA_ROWS_B and n_out % MMA_ROWS_A == 0 and K % 128 == 0
        self.rows, self.n_out, self.K, self.tiles, self.KB, self.G = rows, n_out, K, n_out // MMA_ROWS_A, K // MMA_K, K // 128
        assert self.G % segs == 0 and 1 <= segs <= WARP
        self.segs, self.seg_g = segs, self.G // segs
        self.ngroups = rows * self.G
        self.gpw = (self.ngroups + segs - 1) // segs                # groups quantized per warp
        self.packed_words = self.KB * WARP * 2                      # Int32 words of the packed [8, K] operand
        assert self.packed_words % (WARP * segs) == 0

    @cute.jit
    def __call__(self, Wp: cute.Tensor, swt: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(Wp, swt, X, Y, tm).launch(grid=[self.tiles, 1, 1], block=[WARP * self.segs, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, Wp: cute.Tensor, swt: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma):
        pdl_start()
        tile, _, _ = cute.arch.block_idx()
        t, _, _ = cute.arch.thread_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        xq = smem.allocate_tensor(Int32, cute.make_layout((self.packed_words,)), byte_alignment=16)
        xs = smem.allocate_tensor(Float32, cute.make_layout((MMA_ROWS_B * self.G,)), byte_alignment=16)
        part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
        # zero the packed operand (its padding rows must be zero), then quantize `gpw` groups per warp
        for i in cutlass.range_constexpr(self.packed_words // (WARP * self.segs)):
            xq[i * (WARP * self.segs) + t] = Int32(0)
        cute.arch.barrier()
        for gi in cutlass.range_constexpr(self.gpw):
            grp = seg * self.gpw + gi
            ok = grp < self.ngroups
            grp = grp if ok else 0
            row = grp // self.G
            g = grp - row * self.G
            k = g * 128 + lane * 4
            xv = cute.make_rmem_tensor((4,), BFloat16)
            srcx = cute.make_tensor((X.iterator + row * self.K + k).align(8), cute.make_layout((4,)))
            cute.autovec_copy(srcx, xv)
            v0 = xv[0].to(Float32)
            v1 = xv[1].to(Float32)
            v2 = xv[2].to(Float32)
            v3 = xv[3].to(Float32)
            a = cute.math.max(cute.math.max(cute.math.absf(v0), cute.math.absf(v1)), cute.math.max(cute.math.absf(v2), cute.math.absf(v3)))
            amax = cute.arch.warp_redux_sync(a, "fmax")
            amax = amax if amax > Float32(1e-10) else Float32(1e-10)
            e = pow2_scale_exp(amax)
            inv = ((254 - e) << 23).bitcast(Float32)
            b0 = (v0 * inv).to(Float8E4M3FN).bitcast(cutlass.Int8).to(Int32) & 0xFF
            b1 = (v1 * inv).to(Float8E4M3FN).bitcast(cutlass.Int8).to(Int32) & 0xFF
            b2 = (v2 * inv).to(Float8E4M3FN).bitcast(cutlass.Int8).to(Int32) & 0xFF
            b3 = (v3 * inv).to(Float8E4M3FN).bitcast(cutlass.Int8).to(Int32) & 0xFF
            word = (b0 | (b1 << 8)) | ((b2 << 16) | (b3 << 24))
            # packed_act_index(row, k) for k % 4 == 0: byte 0 of word ((k >> 5) * 32 + lane') * 2 + ((k & 31) >> 4)
            lp = ((k & 15) >> 2) + 4 * row
            widx = ((k >> 5) * WARP + lp) * 2 + ((k & 31) >> 4)
            if ok:
                xq[widx] = word
                if lane == 0:
                    xs[row * self.G + g] = (e << 23).bitcast(Float32)
        cute.arch.barrier()
        # ---- BlockFp8Linear.body with shared-memory operands
        thr = tm.get_slice(lane)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        m0, n0 = c00[0], c00[1]
        m1, n1 = c11[0], c11[1]
        xq8 = cute.recast_ptr(xq.iterator, dtype=Float8E4M3FN)
        rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_K)))))
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(xq8, cute.make_layout((MMA_ROWS_B, MMA_K)))))
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Y.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        na = n0 if n0 < self.rows else 0
        nb = n1 if n1 < self.rows else 0
        t00 = Float32(0.0)
        t10 = Float32(0.0)
        t01 = Float32(0.0)
        t11 = Float32(0.0)
        for gi in cutlass.range(self.seg_g):
            g = seg * self.seg_g + gi
            rC.fill(0.0)
            for c in cutlass.range_constexpr(4):
                kb = g * 4 + c
                srcA = cute.make_tensor((Wp.iterator + ((tile * self.KB + kb) * WARP + lane) * 16).align(16),
                                        cute.make_layout(((4, 2, 2), 1, 1)))
                srcB = cute.make_tensor((xq8 + (kb * WARP + lane) * 8).align(8), cute.make_layout(((4, 2), 1, 1)))
                cute.autovec_copy(srcA, rA)
                cute.autovec_copy(srcB, rB)
                cute.gemm(tm, rC, rA, rB, rC)
            sw = swt[tile * self.G + g]
            sa = xs[na * self.G + g] * sw
            sb = xs[nb * self.G + g] * sw
            t00 = t00 + rC[((0, 0), 0, 0)] * sa
            t10 = t10 + rC[((1, 0), 0, 0)] * sb
            t01 = t01 + rC[((0, 1), 0, 0)] * sa
            t11 = t11 + rC[((1, 1), 0, 0)] * sb
        if cutlass.const_expr(self.segs > 1):
            base = (seg * WARP + lane) * 4
            part[base + 0] = t00
            part[base + 1] = t10
            part[base + 2] = t01
            part[base + 3] = t11
            cute.arch.barrier()
        if seg == 0:
            if cutlass.const_expr(self.segs > 1):
                t00 = Float32(0.0)
                t10 = Float32(0.0)
                t01 = Float32(0.0)
                t11 = Float32(0.0)
                for sg in cutlass.range_constexpr(self.segs):
                    t00 = t00 + part[(sg * WARP + lane) * 4 + 0]
                    t10 = t10 + part[(sg * WARP + lane) * 4 + 1]
                    t01 = t01 + part[(sg * WARP + lane) * 4 + 2]
                    t11 = t11 + part[(sg * WARP + lane) * 4 + 3]
            if n0 < self.rows:
                Y[n0 * self.n_out + tile * MMA_ROWS_A + m0] = t00.to(BFloat16)
                Y[n0 * self.n_out + tile * MMA_ROWS_A + m1] = t01.to(BFloat16)
            if n1 < self.rows:
                Y[n1 * self.n_out + tile * MMA_ROWS_A + m0] = t10.to(BFloat16)
                Y[n1 * self.n_out + tile * MMA_ROWS_A + m1] = t11.to(BFloat16)


# four float32 -> one Int32 word of four FP8 (E4M3, round-to-nearest-even, saturating) bytes in order (k, k+1, k+2, k+3):
# cvt.rn.satfinite.e4m3x2.f32 d, a, b stores cvt(a) in d[15:8] and cvt(b) in d[7:0]. Same conversion as .to(Float8E4M3FN).
CVT_E4M3_X4 = ("{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0}; "
               "cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2}; mov.b32 {$w0}, {lo, hi}; }")


@cute.jit
def fp8x4_word(x0: Float32, x1: Float32, x2: Float32, x3: Float32) -> Int32:
    return cute.arch.inline_ptx(CVT_E4M3_X4, write_only_types=[Int32], read_only_args=[x0, x1, x2, x3])


class BlockFp8LinearRQ:
    """BlockFp8Linear with the activation quantizer (GroupQuant) fused INTO THE B FRAGMENT, in registers: every warp
    reads the BF16 activations of its own K segment straight from the row-major input X [rows, K] in the MMA lane
    order (lane 4 * row + i holds k = 4i..4i+3 and 16+4i..16+4i+3 of every 32-block: two 8-byte loads per block), so
    the four lanes of a row hold a whole 128-group: the pow2 group scale is a 32-value max plus two xor-shuffles, the
    FP8 bytes are produced with cvt.rn.satfinite.e4m3x2 pairs, and the same MMA chain follows. No quantizer launch, no
    packed FP8 operand, no scale tensor; the padding rows (>= rows) are zero in registers. Same amax, same rounding,
    same accumulation order as GroupQuant + BlockFp8Linear (bit-equal outputs). The next group's activations are loaded
    one group ahead (depth-1 prefetch, 16 registers).
    With `emit_pb`, blocks 0 .. 4 * seg_g - 1 also write the lane-packed BF16 copy of X that the BF16 GEMM of the norms
    launch reads (block b, warp s writes K-block 4 * s * seg_g + b: four 4-byte stores per lane, rows < rows only)."""

    def __init__(self, rows: int, n_out: int, K: int, segs: int = 1, emit_pb: bool = False):
        assert rows <= MMA_ROWS_B and n_out % MMA_ROWS_A == 0 and K % 128 == 0
        self.rows, self.n_out, self.K = rows, n_out, K
        self.tiles, self.KB, self.G = n_out // MMA_ROWS_A, K // MMA_K, K // 128
        assert self.G % segs == 0 and 1 <= segs <= WARP
        self.segs, self.seg_g = segs, self.G // segs
        self.seg_kb = 4 * self.seg_g
        self.emit_pb = emit_pb
        assert not emit_pb or self.tiles >= self.seg_kb

    @cute.jit
    def __call__(self, Wp: cute.Tensor, swt: cute.Tensor, X32: cute.Tensor, Y: cute.Tensor, pb32: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(Wp, swt, X32, Y, pb32, tm).launch(grid=[self.tiles, 1, 1], block=[WARP * self.segs, 1, 1], stream=stream,
                                                     use_pdl=PDL)

    @cute.jit
    def load_group(self, X32: cute.Tensor, xbase: Int32, g: Int32, dst: cute.Tensor):
        """The 16 Int32 words (32 BF16) of this lane's row in group g: dst[c * 4 + h * 2 + j] = X words of K-block
        4g + c, half h (k 0..15 | 16..31 of the block), pair j (k 4i + 2j, 4i + 2j + 1)."""
        for c in cutlass.range_constexpr(4):
            for h in cutlass.range_constexpr(2):
                src = cute.make_tensor((X32.iterator + (xbase + (g * 4 + c) * 16 + h * 8)).align(8), cute.make_layout((2,)))
                v = cute.make_rmem_tensor((2,), Int32)
                cute.autovec_copy(src, v)
                dst[c * 4 + h * 2] = v[0]
                dst[c * 4 + h * 2 + 1] = v[1]

    @cute.kernel
    def kernel(self, Wp: cute.Tensor, swt: cute.Tensor, X32: cute.Tensor, Y: cute.Tensor, pb32: cute.Tensor, tm: cute.TiledMma):
        pdl_start()
        tile, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        thr = tm.get_slice(lane)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        m0, n0 = c00[0], c00[1]
        m1, n1 = c11[0], c11[1]
        n = lane >> 2                                   # activation row of this lane's B fragment
        ci = lane & 3
        real = n < self.rows
        xbase = (n if real else 0) * (self.K // 2) + 2 * ci      # Int32 word index of (row n, k = 4 ci)
        # the group's four weight fragments are all loaded at the top of the iteration (independent of everything else),
        # the activation quantization of the group runs while they are in flight, then the four MMAs
        rAs = []
        for c in cutlass.range_constexpr(4):
            rAs.append(tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_K))))))
        rb32 = cute.make_rmem_tensor((2,), Int32)
        rB = cute.make_tensor(cute.recast_ptr(rb32.iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2), 1, 1)))
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Y.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        xc = cute.make_rmem_tensor((16,), Int32)
        xn = cute.make_rmem_tensor((16,), Int32)
        first_g = seg * self.seg_g
        self.load_group(X32, xbase, first_g, xc)
        t00 = Float32(0.0)
        t10 = Float32(0.0)
        t01 = Float32(0.0)
        t11 = Float32(0.0)
        for gi in cutlass.range(self.seg_g):
            g = first_g + gi
            if cutlass.const_expr(self.emit_pb):
                # packed BF16 copy of X for the norms launch: block b < 4 seg_g writes K-block b of every warp's segment
                # (kept BEFORE the loads so that no branch separates the loads from the MMAs)
                if (tile < self.seg_kb) & (gi == (tile >> 2)) & real:
                    for c in cutlass.range_constexpr(4):
                        if (tile & 3) == c:
                            kb = g * 4 + c
                            lp = 4 * n + 2 * (ci & 1)
                            hs = ci >> 1
                            b0 = ((2 * kb) * WARP + lp) * 2 + hs
                            b1 = ((2 * kb + 1) * WARP + lp) * 2 + hs
                            pb32[b0] = xc[c * 4 + 0]
                            pb32[b0 + 2] = xc[c * 4 + 1]
                            pb32[b1] = xc[c * 4 + 2]
                            pb32[b1 + 2] = xc[c * 4 + 3]
            for c in cutlass.range_constexpr(4):
                kb = g * 4 + c
                srcA = cute.make_tensor((Wp.iterator + ((tile * self.KB + kb) * WARP + lane) * 16).align(16),
                                        cute.make_layout(((4, 2, 2), 1, 1)))
                cute.autovec_copy(srcA, rAs[c])
            gn = (g + 1) if (gi + 1) < self.seg_g else g
            self.load_group(X32, xbase, gn, xn)         # prefetch the next group (clamped on the last one)
            # pow2 group scale: max |x| over this lane's 32 values (FMNMX.XORSIGN.ABS chain), then over the 4 lanes of the row
            w = xc[0]
            amax = cute.arch.fmax((w << 16).bitcast(Float32), (w & -65536).bitcast(Float32), abs=True)
            for i in cutlass.range_constexpr(1, 16):
                w = xc[i]
                amax = cute.arch.fmax(amax, (w << 16).bitcast(Float32), abs=True)
                amax = cute.arch.fmax(amax, (w & -65536).bitcast(Float32), abs=True)
            amax = cute.math.absf(amax)
            amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=1, mask=-1, mask_and_clamp=31))
            amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=2, mask=-1, mask_and_clamp=31))
            amax = cute.arch.fmax(amax, Float32(1e-10))
            e = pow2_scale_exp(amax)
            inv = ((254 - e) << 23).bitcast(Float32)
            sc = (e << 23).bitcast(Float32)
            s = swt[tile * self.G + g]
            sa = cute.arch.shuffle_sync(sc, offset=n0 * 4) * s        # scale of activation row n0 (held by lanes 4 n0 ..)
            sb = cute.arch.shuffle_sync(sc, offset=n1 * 4) * s
            rC.fill(0.0)
            for c in cutlass.range_constexpr(4):
                for h in cutlass.range_constexpr(2):
                    w0 = xc[c * 4 + h * 2]
                    w1 = xc[c * 4 + h * 2 + 1]
                    q = fp8x4_word((w0 << 16).bitcast(Float32) * inv, (w0 & -65536).bitcast(Float32) * inv,
                                   (w1 << 16).bitcast(Float32) * inv, (w1 & -65536).bitcast(Float32) * inv)
                    rb32[h] = q if real else Int32(0)
                cute.gemm(tm, rC, rAs[c], rB, rC)
            t00 = t00 + rC[((0, 0), 0, 0)] * sa
            t10 = t10 + rC[((1, 0), 0, 0)] * sb
            t01 = t01 + rC[((0, 1), 0, 0)] * sa
            t11 = t11 + rC[((1, 1), 0, 0)] * sb
            for i in cutlass.range_constexpr(16):
                xc[i] = xn[i]
        if cutlass.const_expr(self.segs > 1):
            smem = cutlass.utils.SmemAllocator()
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base = (seg * WARP + lane) * 4
            part[base + 0] = t00
            part[base + 1] = t10
            part[base + 2] = t01
            part[base + 3] = t11
            cute.arch.barrier()
        if seg == 0:                                    # only warp 0 combines and writes; the others are done
            if cutlass.const_expr(self.segs > 1):
                t00 = Float32(0.0)
                t10 = Float32(0.0)
                t01 = Float32(0.0)
                t11 = Float32(0.0)
                for sg in cutlass.range_constexpr(self.segs):
                    t00 = t00 + part[(sg * WARP + lane) * 4 + 0]
                    t10 = t10 + part[(sg * WARP + lane) * 4 + 1]
                    t01 = t01 + part[(sg * WARP + lane) * 4 + 2]
                    t11 = t11 + part[(sg * WARP + lane) * 4 + 3]
            if n0 < self.rows:
                Y[n0 * self.n_out + tile * MMA_ROWS_A + m0] = t00.to(BFloat16)
                Y[n0 * self.n_out + tile * MMA_ROWS_A + m1] = t01.to(BFloat16)
            if n1 < self.rows:
                Y[n1 * self.n_out + tile * MMA_ROWS_A + m0] = t10.to(BFloat16)
                Y[n1 * self.n_out + tile * MMA_ROWS_A + m1] = t11.to(BFloat16)


class BlockFp8LinearS(BlockFp8Linear):

    def __init__(self, rows: int, n_out: int, K: int, segs: int = 1):
        super().__init__(rows, n_out, K, segs)
        self.frags = self.seg_g * 4                              # fragments (= MMAs) per warp
        self.stage_bytes = self.segs * self.frags * WARP * 16

    @cute.jit
    def __call__(self, Wp: cute.Tensor, swt: cute.Tensor, Xp: cute.Tensor, xs: cute.Tensor, Y: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(Wp, swt, Xp, xs, Y, tm).launch(grid=[self.tiles, 1, 1], block=[WARP * self.segs, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, Wp: cute.Tensor, swt: cute.Tensor, Xp: cute.Tensor, xs: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(not (PDL and PDL_PREFETCH)):
            pdl_start()                                          # else: the wait sits after the weight prefetch in body_s
        tile, _, _ = cute.arch.block_idx()
        self.body_s(tile, Wp, swt, Xp, xs, Y, tm)

    @cute.jit
    def body_s(self, tile: Int32, Wp: cute.Tensor, swt: cute.Tensor, Xp: cute.Tensor, xs: cute.Tensor, Y: cute.Tensor,
               tm: cute.TiledMma):
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        thr = tm.get_slice(lane)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        m0, n0 = c00[0], c00[1]
        m1, n1 = c11[0], c11[1]
        smem = cutlass.utils.SmemAllocator()
        stage = smem.allocate_tensor(Float8E4M3FN, cute.make_layout((self.stage_bytes,)), byte_alignment=128)
        atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), Float8E4M3FN, num_bits_per_copy=128)
        kb0 = seg * self.frags                                   # first K-block of this warp's segment
        sbase = kb0 * (WARP * 16)                                # this warp's stage region (bytes)
        # 1. request every fragment of the segment: fragment f of lane l lands at sbase + (f * 32 + l) * 16
        for f in cutlass.range_constexpr(self.frags):
            src = cute.make_tensor((Wp.iterator + ((tile * self.KB + kb0 + f) * WARP + lane) * 16).align(16), cute.make_layout((16,)))
            dst = cute.make_tensor((stage.iterator + (sbase + (f * WARP + lane) * 16)).align(16), cute.make_layout((16,)))
            cute.copy(atom, src, dst)
            if f % 4 == 3:
                cute.arch.cp_async_commit_group()                # one group per 128-group of K
        if cutlass.const_expr(PDL and PDL_PREFETCH):
            cute.arch.griddepcontrol_wait()                      # the activations / scales below come from the producer grid
            cute.arch.griddepcontrol_launch_dependents()
        rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_K)))))
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Y.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        na = n0 if n0 < self.rows else 0
        nb = n1 if n1 < self.rows else 0
        t00 = Float32(0.0)
        t10 = Float32(0.0)
        t01 = Float32(0.0)
        t11 = Float32(0.0)
        # 2. the MMA chain, group by group; the activation fragments and scales of a group are loaded BEFORE the wait
        for gi in cutlass.range_constexpr(self.seg_g):
            g = seg * self.seg_g + gi
            rBs = []
            for c in cutlass.range_constexpr(4):
                rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
                srcB = cute.make_tensor((Xp.iterator + ((g * 4 + c) * WARP + lane) * 8).align(8), cute.make_layout(((4, 2), 1, 1)))
                cute.autovec_copy(srcB, rb)
                rBs.append(rb)
            s = swt[tile * self.G + g]
            sa = xs[na * self.G + g] * s
            sb = xs[nb * self.G + g] * s
            cute.arch.cp_async_wait_group(self.seg_g - 1 - gi)  # this group's fragments have landed (later groups may still fly)
            rC.fill(0.0)
            for c in cutlass.range_constexpr(4):
                srcA = cute.make_tensor((stage.iterator + (sbase + ((gi * 4 + c) * WARP + lane) * 16)).align(16),
                                        cute.make_layout(((4, 2, 2), 1, 1)))
                cute.autovec_copy(srcA, rA)
                cute.gemm(tm, rC, rA, rBs[c], rC)
            t00 = t00 + rC[((0, 0), 0, 0)] * sa
            t10 = t10 + rC[((1, 0), 0, 0)] * sb
            t01 = t01 + rC[((0, 1), 0, 0)] * sa
            t11 = t11 + rC[((1, 1), 0, 0)] * sb
        if cutlass.const_expr(self.segs > 1):
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base = (seg * WARP + lane) * 4
            part[base + 0] = t00
            part[base + 1] = t10
            part[base + 2] = t01
            part[base + 3] = t11
            cute.arch.barrier()
        if seg == 0:                                    # only warp 0 combines and writes; the others are done
            if cutlass.const_expr(self.segs > 1):
                t00 = Float32(0.0)
                t10 = Float32(0.0)
                t01 = Float32(0.0)
                t11 = Float32(0.0)
                for sg in cutlass.range_constexpr(self.segs):
                    t00 = t00 + part[(sg * WARP + lane) * 4 + 0]
                    t10 = t10 + part[(sg * WARP + lane) * 4 + 1]
                    t01 = t01 + part[(sg * WARP + lane) * 4 + 2]
                    t11 = t11 + part[(sg * WARP + lane) * 4 + 3]
            if n0 < self.rows:
                Y[n0 * self.n_out + tile * MMA_ROWS_A + m0] = t00.to(BFloat16)
                Y[n0 * self.n_out + tile * MMA_ROWS_A + m1] = t01.to(BFloat16)
            if n1 < self.rows:
                Y[n1 * self.n_out + tile * MMA_ROWS_A + m0] = t10.to(BFloat16)
                Y[n1 * self.n_out + tile * MMA_ROWS_A + m1] = t11.to(BFloat16)


# --------------------------------------------------------------------------- sparse attention (warp-level FP8 MMA)
# logits : A = 16 selected cache rows (FP8 bytes read in place from the paged KV cache, no gather buffer),
#          B = the 8 heads of one query row (lane-packed by MlaQuery), K = 576 in 18 instructions.
# softmax: one block per (row, head) over all top-k slots; the probabilities are emitted as three FP8 "digits"
#          p * 448 = a1 + a2 / 16 + a3 / 256 (each digit is the FP8 rounding of the exact remainder), which keeps
#          >= 12 significant bits and lets the value sum run as FP8 x FP8 MMA with FP32 accumulators.
# values : A = 16 latent dims x 32 selected tokens (bytes gathered from the cache rows), B = digit rows of the
#          8 heads, K = top-k in 64 instructions; c = (C1 + C2 / 16 + C3 / 256) / 448, rounded to BF16.
@cute.jit
def _lane_rows(thr: cute.ThrMma):
    """(row0, row1, k0, k1) of this lane's A fragment: rows {row0, row1} x columns {k0..k0+3, k1..k1+3}."""
    ida = thr.partition_A(cute.make_identity_tensor((MMA_ROWS_A, MMA_K)))
    c0 = ida[((0, 0, 0), 0, 0)]
    c1 = ida[((0, 1, 0), 0, 0)]
    c2 = ida[((0, 0, 1), 0, 0)]
    return c0[0], c1[0], c0[1], c2[1]


class AttnLogits:
    """L FP32 [M * H * topk]: L[m, h, j] = softmax_scale * <q8[m, h], kv8[sel[m, j]]> (garbage where sel < 0).
    `segs` warps per block each own row_bytes / 32 / segs consecutive instructions of the dot product; the partial
    sums are combined through shared memory in a fixed order (one barrier)."""

    def __init__(self, M: int, H: int, row_bytes: int, topk: int, softmax_scale: float, segs: int = 1, valid_max: int = 0,
                 forced: bool = False):
        assert H == MMA_ROWS_B and row_bytes % MMA_K == 0 and topk % MMA_ROWS_A == 0 and row_bytes % 4 == 0
        self.M, self.H, self.row, self.topk, self.scale = M, H, row_bytes, topk, softmax_scale
        # valid_max = min(capacity, topk) (metadata): slots >= valid_max can never be valid, their tiles are not launched
        valid_max = valid_max or topk
        self.KB, self.tiles = row_bytes // MMA_K, (valid_max + MMA_ROWS_A - 1) // MMA_ROWS_A
        assert self.KB % segs == 0 and 1 <= segs <= WARP
        self.segs, self.seg_kb = segs, self.KB // segs
        # forced = capacity <= topk (metadata, passed by build.py): every slot j < len[m] holds row j (the reference
        # emits the forced selection in ascending order; the candidate's selection is exactly equal), valid_max is
        # then the capacity (a multiple of 64), so the tiles cover exactly the cache rows. Enables body_forced_pf.
        self.forced = bool(forced)

    @cute.jit
    def __call__(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, L: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(q8p, kv32, sel, L, tm).launch(grid=[self.M * self.tiles, 1, 1], block=[WARP * self.segs, 1, 1], stream=stream,
                                                  use_pdl=PDL and PDL_LOGITS)

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, L: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(PDL and PDL_LOGITS_PF and self.forced):
            self.body_forced_pf(q8p, kv32, L, tm)
        else:
            self.body(q8p, kv32, sel, L, tm)

    @cute.jit
    def body_forced_pf(self, q8p: cute.Tensor, kv32: cute.Tensor, L: cute.Tensor, tm: cute.TiledMma):
        """`body` for the forced selection (slot j = row j, PDL_LOGITS_PF): this lane's seg_kb x 4 key words are loaded
        BEFORE griddepcontrol.wait (the rows were written three grids back), the FP8 query fragments after it. Same
        products, same accumulation order; `sel` is not read (slots past p[m] get garbage logits, masked by the softmax)."""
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
        w0 = j0 * (self.row // 4)
        w1 = j1 * (self.row // 4)
        r32s = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            r32 = cute.make_rmem_tensor((4,), Int32)
            r32[0] = kv32[w0 + kb * 8 + (k0 >> 2)]
            r32[1] = kv32[w1 + kb * 8 + (k0 >> 2)]
            r32[2] = kv32[w0 + kb * 8 + (k1 >> 2)]
            r32[3] = kv32[w1 + kb * 8 + (k1 >> 2)]
            r32s.append(r32)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()                      # the FP8 query below comes from the producer grid
            cute.arch.griddepcontrol_launch_dependents()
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

    @cute.jit
    def combine_store(self, m: Int32, j0: Int32, j1: Int32, h0: Int32, h1: Int32, lane: Int32, seg: Int32,
                      rC: cute.Tensor, L: cute.Tensor):
        """The tail of `body`: combine the warps' partial sums in a fixed order (warp 0), scale, store."""
        t00 = rC[((0, 0), 0, 0)]
        t10 = rC[((1, 0), 0, 0)]
        t01 = rC[((0, 1), 0, 0)]
        t11 = rC[((1, 1), 0, 0)]
        if cutlass.const_expr(self.segs > 1):
            smem = cutlass.utils.SmemAllocator()
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base = (seg * WARP + lane) * 4
            part[base + 0] = t00
            part[base + 1] = t10
            part[base + 2] = t01
            part[base + 3] = t11
            cute.arch.barrier()
        sc = Float32(self.scale)
        if seg == 0:                                    # only warp 0 combines and writes; the others are done
            if cutlass.const_expr(self.segs > 1):
                t00 = Float32(0.0)
                t10 = Float32(0.0)
                t01 = Float32(0.0)
                t11 = Float32(0.0)
                for sg in cutlass.range_constexpr(self.segs):
                    t00 = t00 + part[(sg * WARP + lane) * 4 + 0]
                    t10 = t10 + part[(sg * WARP + lane) * 4 + 1]
                    t01 = t01 + part[(sg * WARP + lane) * 4 + 2]
                    t11 = t11 + part[(sg * WARP + lane) * 4 + 3]
            L[(m * self.H + h0) * self.topk + j0] = t00 * sc
            L[(m * self.H + h1) * self.topk + j0] = t10 * sc
            L[(m * self.H + h0) * self.topk + j1] = t01 * sc
            L[(m * self.H + h1) * self.topk + j1] = t11 * sc

    @cute.jit
    def body(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, L: cute.Tensor, tm: cute.TiledMma):
        pdl_start()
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
        r32 = cute.make_rmem_tensor((4,), Int32)
        rA = cute.make_tensor(cute.recast_ptr(r32.iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(L.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        for jj in cutlass.range(self.seg_kb):
            kb = seg * self.seg_kb + jj
            r32[0] = kv32[w0 + kb * 8 + (k0 >> 2)]
            r32[1] = kv32[w1 + kb * 8 + (k0 >> 2)]
            r32[2] = kv32[w0 + kb * 8 + (k1 >> 2)]
            r32[3] = kv32[w1 + kb * 8 + (k1 >> 2)]
            srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8), cute.make_layout(((4, 2), 1, 1)))
            cute.autovec_copy(srcB, rB)
            cute.gemm(tm, rC, rA, rB, rC)
        t00 = rC[((0, 0), 0, 0)]
        t10 = rC[((1, 0), 0, 0)]
        t01 = rC[((0, 1), 0, 0)]
        t11 = rC[((1, 1), 0, 0)]
        if cutlass.const_expr(self.segs > 1):
            smem = cutlass.utils.SmemAllocator()
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base = (seg * WARP + lane) * 4
            part[base + 0] = t00
            part[base + 1] = t10
            part[base + 2] = t01
            part[base + 3] = t11
            cute.arch.barrier()
        sc = Float32(self.scale)
        if seg == 0:                                    # only warp 0 combines and writes; the others are done
            if cutlass.const_expr(self.segs > 1):
                t00 = Float32(0.0)
                t10 = Float32(0.0)
                t01 = Float32(0.0)
                t11 = Float32(0.0)
                for sg in cutlass.range_constexpr(self.segs):
                    t00 = t00 + part[(sg * WARP + lane) * 4 + 0]
                    t10 = t10 + part[(sg * WARP + lane) * 4 + 1]
                    t01 = t01 + part[(sg * WARP + lane) * 4 + 2]
                    t11 = t11 + part[(sg * WARP + lane) * 4 + 3]
            L[(m * self.H + h0) * self.topk + j0] = t00 * sc
            L[(m * self.H + h1) * self.topk + j0] = t10 * sc
            L[(m * self.H + h0) * self.topk + j1] = t01 * sc
            L[(m * self.H + h1) * self.topk + j1] = t11 * sc


class AttnSoftmaxDigits:

    def __init__(self, M: int, H: int, topk: int, digits: int = 3, valid_max: int = 0):
        assert topk % 1024 == 0 and digits in (1, 2, 3)
        # valid_max = min(capacity, topk) (metadata): only slots < valid_max can be valid; `per` slots per thread,
        # the block is as small as that allows (1K: 2 x 544 threads instead of 2 x 1024)
        valid_max = valid_max or topk
        self.per = (valid_max + 1023) // 1024
        self.BLOCK = ((valid_max + self.per - 1) // self.per + WARP - 1) // WARP * WARP
        assert self.per * self.BLOCK <= topk
        self.M, self.H, self.topk, self.digits = M, H, topk, digits
        self.warps = self.BLOCK // WARP
        self.packed = topk // MMA_K * WARP * 8                       # bytes of one packed [8, topk] operand

    @cute.jit
    def __call__(self, L: cute.Tensor, sel: cute.Tensor, D: cute.Tensor, stream):
        self.kernel(L, sel, D).launch(grid=[self.M * self.H, 1, 1], block=[self.BLOCK, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, L: cute.Tensor, sel: cute.Tensor, D: cute.Tensor):
        pdl_start()
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), byte_alignment=8)
        buf2 = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), byte_alignment=8)
        m = bidx // self.H
        h = bidx - m * self.H
        neg = Float32(-3.0e38)
        xs = []
        ok = []
        xmax = neg
        for c in cutlass.range_constexpr(self.per):
            j = t + c * self.BLOCK
            valid = sel[m * self.topk + j] >= 0
            x = L[bidx * self.topk + j]
            x = x if valid else neg
            xs.append(x)
            ok.append(valid)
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


class AttnSoftmaxDigits4:
    """AttnSoftmaxDigits with 4 CONSECUTIVE slots per thread (thread t: slots 4t..4t+3): the 4 logits and the 4 token
    indices come as one 16-byte vector load each, and the 4 FP8 digits of a K quad are 4 consecutive bytes of the
    lane-packed operand, so every digit plane is written with ONE 32-bit store per thread (3 stores instead of 12
    scattered byte stores). Block = ceil(valid_max / 4) threads rounded to warps (10K: 512, 1K: 288)."""

    def __init__(self, M: int, H: int, topk: int, digits: int = 3, valid_max: int = 0):
        assert topk % 1024 == 0 and digits in (1, 2, 3)
        valid_max = valid_max or topk
        assert valid_max % 4 == 0 and valid_max <= 4096
        self.BLOCK = ((valid_max // 4) + WARP - 1) // WARP * WARP
        self.M, self.H, self.topk, self.digits, self.valid_max = M, H, topk, digits, valid_max
        self.warps = self.BLOCK // WARP
        self.packed = topk // MMA_K * WARP * 8                       # bytes of one packed [8, topk] operand

    @cute.jit
    def __call__(self, L: cute.Tensor, sel: cute.Tensor, D32: cute.Tensor, stream):
        self.kernel(L, sel, D32).launch(grid=[self.M * self.H, 1, 1], block=[self.BLOCK, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, L: cute.Tensor, sel: cute.Tensor, D32: cute.Tensor):
        pdl_start()
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), byte_alignment=8)
        buf2 = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), byte_alignment=8)
        m = bidx // self.H
        h = bidx - m * self.H
        neg = Float32(-3.0e38)
        j0 = t * 4
        ok_t = j0 < self.valid_max
        jj = j0 if ok_t else 0
        lv = cute.make_rmem_tensor((4,), Float32)
        sv = cute.make_rmem_tensor((4,), Int32)
        cute.autovec_copy(cute.make_tensor((L.iterator + bidx * self.topk + jj).align(16), cute.make_layout((4,))), lv)
        cute.autovec_copy(cute.make_tensor((sel.iterator + m * self.topk + jj).align(16), cute.make_layout((4,))), sv)
        xs = []
        ok = []
        xmax = neg
        for c in cutlass.range_constexpr(4):
            valid = (sv[c] >= 0) & ok_t
            x = lv[c] if valid else neg
            xs.append(x)
            ok.append(valid)
            xmax = x if x > xmax else xmax
        wmax = cute.arch.warp_redux_sync(xmax, "fmax")
        if lane == 0:
            buf[warp] = wmax
        cute.arch.barrier()
        part = buf[lane] if lane < self.warps else neg
        rowmax = cute.arch.warp_redux_sync(part, "fmax")
        es = []
        esum = Float32(0.0)
        for c in cutlass.range_constexpr(4):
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
        rems = []
        for c in cutlass.range_constexpr(4):
            rems.append((es[c] / total) * Float32(FP8_MAX))
        # word index of the 4 consecutive bytes packed_act_index(h, j0 .. j0 + 3) (j0 % 4 == 0)
        widx = (((j0 >> 5) * WARP + ((j0 & 15) >> 2) + 4 * h) * 8 + 4 * ((j0 & 31) >> 4)) >> 2
        for dg in cutlass.range_constexpr(self.digits):
            word = Int32(0)
            for c in cutlass.range_constexpr(4):
                a8 = rems[c].to(Float8E4M3FN)
                word = word | ((a8.bitcast(cutlass.Int8).to(Int32) & 0xFF) << (8 * c))
                rems[c] = (rems[c] - a8.to(Float32)) * Float32(16.0)
            if ok_t:
                D32[(m * self.digits + dg) * (self.packed // 4) + widx] = word


class AttnValues:
    """comp[m, h, d] = sum_j p[m, h, j] * kv8[sel[m, j], d]  (p as FP8 digits), rounded to BF16 and written
    row-major as compp[m, h, d], which the value-projection GEMM reads directly (see __init__).
    Only the first min(positions[m] + 1, topk) slots are valid, the others have
    p = 0, so the instruction loop stops after the last valid chunk.

    One block per (operand row, 16 latent dims); `segs` warps per block each own topk / 32 / segs consecutive
    32-token chunks (the gather + MMA chain of one warp is sequential, so the chunk loop is the latency of the
    kernel); the partial sums are combined through shared memory in a fixed order (one barrier)."""

    def __init__(self, M: int, H: int, row_bytes: int, latent: int, topk: int, segs: int = 1, digits: int = 3,
                 valid_max: int = 0):
        assert H == MMA_ROWS_B and latent % MMA_ROWS_A == 0 and topk % MMA_K == 0
        self.M, self.H, self.row, self.latent, self.topk = M, H, row_bytes, latent, topk
        self.KB, self.tiles = topk // MMA_K, latent // MMA_ROWS_A
        assert self.KB % segs == 0 and 1 <= segs <= WARP and digits in (1, 2, 3)
        self.seg_kb, self.digits = self.KB // segs, digits
        # valid_max = min(capacity, topk) (metadata): chunks beyond it can never be valid, their segments are not launched
        valid_max = valid_max or topk
        self.segs = ((valid_max + MMA_K - 1) // MMA_K + self.seg_kb - 1) // self.seg_kb
        self.packed = self.KB * WARP * 8

    @cute.jit
    def __call__(self, D: cute.Tensor, kv8: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(D, kv8, sel, pos, compp, tm).launch(grid=[self.M * self.tiles, 1, 1], block=[WARP * self.segs, 1, 1],
                                                        stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, D: cute.Tensor, kv8: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor, tm: cute.TiledMma):
        pdl_start()
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        row = bidx // self.tiles                        # grid is M * tiles: only real rows exist, compp is [M, H, latent]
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
        rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(kv8.iterator, cute.make_layout((MMA_ROWS_A, MMA_K)))))
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(D.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
        dummy = cute.make_tensor(kv8.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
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
        for jj in cutlass.range(n):
            kb = first + jj
            for sg in cutlass.range_constexpr(2):
                for b in cutlass.range_constexpr(4):
                    tok = kb * MMA_K + (k0 if sg == 0 else k1) + b
                    s = sel[m * self.topk + tok]
                    base = (s if s > 0 else 0) * self.row
                    rA[((b, 0, sg), 0, 0)] = kv8[base + d0]
                    rA[((b, 1, sg), 0, 0)] = kv8[base + d1]
            for dg in cutlass.range_constexpr(self.digits):
                srcB = cute.make_tensor((D.iterator + (m * self.digits + dg) * self.packed + (kb * WARP + lane) * 8).align(8),
                                        cute.make_layout(((4, 2), 1, 1)))
                cute.autovec_copy(srcB, rB)
                cute.gemm(tm, rCs[dg], rA, rB, rCs[dg])
        # digits -> one float32 per accumulator: c * 448 = C1 + C2 / 16 + C3 / 256
        vals = []
        for a in cutlass.range_constexpr(2):
            for bb in cutlass.range_constexpr(2):
                val = rCs[0][((a, bb), 0, 0)]
                for dg in cutlass.range_constexpr(1, self.digits):
                    val = val + rCs[dg][((a, bb), 0, 0)] * Float32(1.0 / 16.0 ** dg)
                vals.append(val)
        if cutlass.const_expr(self.segs > 1):
            smem = cutlass.utils.SmemAllocator()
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


class AttnValues3(AttnValues):
    """AttnValues with a register transpose of the gathered value rows. The A operand (16 latent dims x 32 tokens) is
    token-major in the cache, so the MMA lane layout (2 dims x 8 tokens per lane) needs 16 scattered 1-byte loads per
    lane per chunk = 512 memory transactions per warp-chunk. Here lane l loads the 16 dims of token l with ONE 16-byte
    vector load (32 transactions per warp-chunk) and the bytes are redistributed with 32 warp shuffles + byte selects
    (register-only, no shared memory, no barrier). Same arithmetic as AttnValues."""

    @cute.jit
    def __call__(self, D: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(D, kv32, sel, pos, compp, tm).launch(grid=[self.M * self.tiles, 1, 1], block=[WARP * self.segs, 1, 1],
                                                         stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, D: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor, tm: cute.TiledMma):
        pdl_start()
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        row = bidx // self.tiles
        dt = bidx - row * self.tiles
        m = row
        thr = tm.get_slice(lane)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        d0 = dt * MMA_ROWS_A + (lane >> 2)
        d1 = d0 + 8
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
        hi = lane >= 16                                 # this lane's dims live in words 1 / 3 of the 16-byte vectors
        off = ((lane >> 2) & 3) * 8                     # ... at this byte offset
        wv = cute.make_rmem_tensor((4,), Int32)
        for jj in cutlass.range(n):
            kb = first + jj
            sv = sel[m * self.topk + kb * MMA_K + lane]
            src = cute.make_tensor((kv32.iterator + ((sv if sv > 0 else 0) * (self.row // 4) + dt * (MMA_ROWS_A // 4))).align(16),
                                   cute.make_layout((4,)))
            cute.autovec_copy(src, wv)
            for sg in cutlass.range_constexpr(2):
                for r in cutlass.range_constexpr(2):
                    word = Int32(0)
                    for b in cutlass.range_constexpr(4):
                        j = (lane & 3) * 4 + b + 16 * sg
                        a = cute.arch.shuffle_sync(wv[2 * r], offset=j)
                        c = cute.arch.shuffle_sync(wv[2 * r + 1], offset=j)
                        v = c if hi else a
                        word = word | (((v >> off) & 0xFF) << (8 * b))
                    r32[r + 2 * sg] = word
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
            smem = cutlass.utils.SmemAllocator()
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base4 = (seg * WARP + lane) * 4
            for i in cutlass.range_constexpr(4):
                part[base4 + i] = vals[i]
            cute.arch.barrier()
        inv = Float32(1.0 / FP8_MAX)
        if seg == 0:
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


class AttnValuesT(AttnValues):
    """AttnValues with the A operand (16 latent dims x 32 selected tokens) TRANSPOSED BY THE HARDWARE: lane l loads the
    16 latent dims of token (chunk * 32 + l) with ONE 16-byte vector load (32 loads per warp-chunk instead of 512 scattered
    byte loads), stores them to the warp's shared-memory stage, and `ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8`
    returns the 32 x 16 byte tile transposed, directly in the MMA A fragment layout (LDSM_T_B8). The token indices and
    the row vectors of ALL chunks of the warp are loaded up front (static loop), so the warp's chain pays the two gather
    latencies (index, then row) once instead of once per chunk; the MMAs of chunks beyond the row's valid count are
    skipped (their probability digits are zero anyway). Same arithmetic as AttnValues (bit-identical products)."""

    @cute.jit
    def __call__(self, D: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(D, kv32, sel, pos, compp, tm).launch(grid=[self.M * self.tiles, 1, 1], block=[WARP * self.segs, 1, 1],
                                                         stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, D: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor, tm: cute.TiledMma):
        pdl_start()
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
        # 1. the token index of every (chunk, lane); 2. the 16 latent bytes of that token (rows are 576 = 36 x 16 bytes,
        #    so every 16-dim slice is 16-byte aligned); 3. the warp's stage. Invalid slots (sel < 0) read row 0 like AttnValues.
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


# --------------------------------------------------------------------------- attention without the softmax launch
# The softmax needs the row max and sum over all top-k slots -- a grid-wide dependency that cost one launch (~2 us).
# Instead the logits kernel emits, per (row, head, 16-token tile), the tile max and the tile sum of exp(l - tile max);
# the value kernel combines the tiles (total = sum_tiles s_tile * exp(m_tile - M)) in a short prologue and turns the
# logits of every chunk into the three FP8 probability digits on the fly. Same probabilities as AttnSoftmaxDigits up to
# the association of the float32 sum.
NEG_BIG = -3.0e38


class AttnLogitsStats(AttnLogits):
    """AttnLogits + per-(row, head, tile) softmax statistics ST[((m * H + h) * tiles + tile) * 2 + {0: max, 1: sum}].
    Invalid slots (sel < 0) get L = NEG_BIG and are excluded from the statistics."""

    @cute.jit
    def __call__(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, L: cute.Tensor, ST: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(q8p, kv32, sel, L, ST, tm).launch(grid=[self.M * self.tiles, 1, 1], block=[WARP * self.segs, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, L: cute.Tensor, ST: cute.Tensor, tm: cute.TiledMma):
        pdl_start()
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
        r32 = cute.make_rmem_tensor((4,), Int32)
        rA = cute.make_tensor(cute.recast_ptr(r32.iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(L.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        for jj in cutlass.range(self.seg_kb):
            kb = seg * self.seg_kb + jj
            r32[0] = kv32[w0 + kb * 8 + (k0 >> 2)]
            r32[1] = kv32[w1 + kb * 8 + (k0 >> 2)]
            r32[2] = kv32[w0 + kb * 8 + (k1 >> 2)]
            r32[3] = kv32[w1 + kb * 8 + (k1 >> 2)]
            srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8), cute.make_layout(((4, 2), 1, 1)))
            cute.autovec_copy(srcB, rB)
            cute.gemm(tm, rC, rA, rB, rC)
        t00 = rC[((0, 0), 0, 0)]
        t10 = rC[((1, 0), 0, 0)]
        t01 = rC[((0, 1), 0, 0)]
        t11 = rC[((1, 1), 0, 0)]
        if cutlass.const_expr(self.segs > 1):
            smem = cutlass.utils.SmemAllocator()
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base = (seg * WARP + lane) * 4
            part[base + 0] = t00
            part[base + 1] = t10
            part[base + 2] = t01
            part[base + 3] = t11
            cute.arch.barrier()
        if seg == 0:                                    # only warp 0 combines, masks, reduces and writes
            if cutlass.const_expr(self.segs > 1):
                t00 = Float32(0.0)
                t10 = Float32(0.0)
                t01 = Float32(0.0)
                t11 = Float32(0.0)
                for sg in cutlass.range_constexpr(self.segs):
                    t00 = t00 + part[(sg * WARP + lane) * 4 + 0]
                    t10 = t10 + part[(sg * WARP + lane) * 4 + 1]
                    t01 = t01 + part[(sg * WARP + lane) * 4 + 2]
                    t11 = t11 + part[(sg * WARP + lane) * 4 + 3]
            sc = Float32(self.scale)
            neg = Float32(NEG_BIG)
            ok0 = s0 >= 0
            ok1 = s1 >= 0
            v00 = (t00 * sc) if ok0 else neg
            v10 = (t10 * sc) if ok0 else neg
            v01 = (t01 * sc) if ok1 else neg
            v11 = (t11 * sc) if ok1 else neg
            L[(m * self.H + h0) * self.topk + j0] = v00
            L[(m * self.H + h1) * self.topk + j0] = v10
            L[(m * self.H + h0) * self.topk + j1] = v01
            L[(m * self.H + h1) * self.topk + j1] = v11
            # tile statistics per head: the 8 lanes with the same lane % 4 hold the same two heads (16 tokens)
            ma = v00 if v00 > v01 else v01
            mb = v10 if v10 > v11 else v11
            for off in cutlass.range_constexpr(3):
                oa = cute.arch.shuffle_sync_bfly(ma, offset=4 << off, mask=-1, mask_and_clamp=31)
                ob = cute.arch.shuffle_sync_bfly(mb, offset=4 << off, mask=-1, mask_and_clamp=31)
                ma = ma if ma > oa else oa
                mb = mb if mb > ob else ob
            ea = (cute.math.exp(v00 - ma) if ok0 else Float32(0.0)) + (cute.math.exp(v01 - ma) if ok1 else Float32(0.0))
            eb = (cute.math.exp(v10 - mb) if ok0 else Float32(0.0)) + (cute.math.exp(v11 - mb) if ok1 else Float32(0.0))
            for off in cutlass.range_constexpr(3):
                ea = ea + cute.arch.shuffle_sync_bfly(ea, offset=4 << off, mask=-1, mask_and_clamp=31)
                eb = eb + cute.arch.shuffle_sync_bfly(eb, offset=4 << off, mask=-1, mask_and_clamp=31)
            if lane < 4:
                ST[((m * self.H + h0) * self.tiles + tile) * 2] = ma
                ST[((m * self.H + h0) * self.tiles + tile) * 2 + 1] = ea
                ST[((m * self.H + h1) * self.tiles + tile) * 2] = mb
                ST[((m * self.H + h1) * self.tiles + tile) * 2 + 1] = eb


class AttnValuesStats(AttnValues):
    """AttnValues that builds the three FP8 probability digits itself from the logits L and the tile statistics ST
    (see AttnLogitsStats): per head M = max_tile m_tile, total = sum_tile s_tile * exp(m_tile - M); per chunk
    p = exp(l - M) / total. No digits tensor, no softmax launch."""

    def __init__(self, M: int, H: int, row_bytes: int, latent: int, topk: int, segs: int = 1, digits: int = 3,
                 valid_max: int = 0):
        super().__init__(M, H, row_bytes, latent, topk, segs, digits, valid_max)
        valid_max = valid_max or topk
        self.stat_tiles = (valid_max + MMA_ROWS_A - 1) // MMA_ROWS_A      # tiles the logits kernel launches
        assert self.stat_tiles % 4 == 0

    @cute.jit
    def __call__(self, L: cute.Tensor, ST: cute.Tensor, kv8: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor,
                 stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(L, ST, kv8, sel, pos, compp, tm).launch(grid=[self.M * self.tiles, 1, 1], block=[WARP * self.segs, 1, 1],
                                                            stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, L: cute.Tensor, ST: cute.Tensor, kv8: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor,
               tm: cute.TiledMma):
        pdl_start()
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
        rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(kv8.iterator, cute.make_layout((MMA_ROWS_A, MMA_K)))))
        rb32 = cute.make_rmem_tensor((2,), Int32)
        rB = cute.make_tensor(cute.recast_ptr(rb32.iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2), 1, 1)))
        dummy = cute.make_tensor(L.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
        rCs = []
        for dg in cutlass.range_constexpr(self.digits):
            rc = tm.make_fragment_C(thr.partition_C(dummy))
            rc.fill(0.0)
            rCs.append(rc)
        # prologue: this lane's B-operand head is lane // 4; its 4 lanes combine the tile statistics of that head
        hd = lane >> 2
        sb = (m * self.H + hd) * self.stat_tiles * 2
        mx = Float32(NEG_BIG)
        for i in cutlass.range_constexpr(self.stat_tiles // 4):
            v = ST[sb + ((lane & 3) + 4 * i) * 2]
            mx = mx if mx > v else v
        for off in cutlass.range_constexpr(2):
            o = cute.arch.shuffle_sync_bfly(mx, offset=1 << off, mask=-1, mask_and_clamp=31)
            mx = mx if mx > o else o
        tot = Float32(0.0)
        for i in cutlass.range_constexpr(self.stat_tiles // 4):
            tmx = ST[sb + ((lane & 3) + 4 * i) * 2]
            tsm = ST[sb + ((lane & 3) + 4 * i) * 2 + 1]
            tot = tot + tsm * cute.math.exp(tmx - mx)
        for off in cutlass.range_constexpr(2):
            tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=1 << off, mask=-1, mask_and_clamp=31)
        pscale = Float32(FP8_MAX) / tot
        p = pos[m].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        chunks = (count + (MMA_K - 1)) // MMA_K
        first = seg * self.seg_kb
        n = chunks - first
        n = n if n > 0 else Int32(0)
        n = n if n < self.seg_kb else Int32(self.seg_kb)
        lrow = (m * self.H + hd) * self.topk
        for jj in cutlass.range(n):
            kb = first + jj
            for sg in cutlass.range_constexpr(2):
                for b in cutlass.range_constexpr(4):
                    tok = kb * MMA_K + (k0 if sg == 0 else k1) + b
                    sv = sel[m * self.topk + tok]
                    base = (sv if sv > 0 else 0) * self.row
                    rA[((b, 0, sg), 0, 0)] = kv8[base + d0]
                    rA[((b, 1, sg), 0, 0)] = kv8[base + d1]
            # the 8 logits of this lane's head and tokens -> probabilities -> digits (B fragments built in registers)
            rems = []
            for sg in cutlass.range_constexpr(2):
                for b in cutlass.range_constexpr(4):
                    lval = L[lrow + kb * MMA_K + (k0 if sg == 0 else k1) + b]
                    rems.append(cute.math.exp(lval - mx) * pscale)
            for dg in cutlass.range_constexpr(self.digits):
                for sg in cutlass.range_constexpr(2):
                    word = Int32(0)                     # the 4 FP8 digits of one K half, packed as one 32-bit register
                    for b in cutlass.range_constexpr(4):
                        a8 = rems[sg * 4 + b].to(Float8E4M3FN)
                        word = word | ((a8.bitcast(cutlass.Int8).to(Int32) & 0xFF) << (8 * b))
                        rems[sg * 4 + b] = (rems[sg * 4 + b] - a8.to(Float32)) * Float32(16.0)
                    rb32[sg] = word
                cute.gemm(tm, rCs[dg], rA, rB, rCs[dg])
        vals = []
        for a in cutlass.range_constexpr(2):
            for bb in cutlass.range_constexpr(2):
                val = rCs[0][((a, bb), 0, 0)]
                for dg in cutlass.range_constexpr(1, self.digits):
                    val = val + rCs[dg][((a, bb), 0, 0)] * Float32(1.0 / 16.0 ** dg)
                vals.append(val)
        if cutlass.const_expr(self.segs > 1):
            smem = cutlass.utils.SmemAllocator()
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base4 = (seg * WARP + lane) * 4
            for i in cutlass.range_constexpr(4):
                part[base4 + i] = vals[i]
            cute.arch.barrier()
        inv = Float32(1.0 / FP8_MAX)
        if seg == 0:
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


# --------------------------------------------------------------------------- index scores (warp-level FP8 MMA)
class IndexScores:
    """S FP32 [M * cap]: S[m, t] = (sum_h gate[m, h] * relu(<iq8[m, h], ik8[t]>)) * s_k[t] for t <= positions[m], else -inf.
    One block per (row m, 16 consecutive tokens). A = 16 index keys read in place from the paged index cache
    (token t -> page t // 64, slot t % 64; 16 | 64 so a tile never crosses a page), B = 8 of the 32 index heads
    (iq8 lane-packed per (m, head group) by IndexQuery), K = 128 in 4 instructions per head group. `segs` warps per
    block each own heads / 8 / segs head groups; their gated sums are combined through shared memory (one barrier)."""

    def __init__(self, M: int, heads: int, dim: int, cap: int, page: int, page_bytes: int, segs: int = 1, planes: bool = False):
        assert heads % MMA_ROWS_B == 0 and dim % MMA_K == 0 and cap % MMA_ROWS_A == 0 and page % MMA_ROWS_A == 0
        self.M, self.heads, self.dim, self.cap, self.page, self.page_bytes = M, heads, dim, cap, page, page_bytes
        self.groups, self.KB, self.tiles = heads // MMA_ROWS_B, dim // MMA_K, cap // MMA_ROWS_A
        assert self.groups % segs == 0 and 1 <= segs <= WARP
        self.segs, self.seg_groups = segs, self.groups // segs
        # planes: `S` receives, instead of the scores, the 16 two-bit DIGIT PLANES of every 16-token tile that TopK3
        # consumes (S[(m * tiles + tile) * 16 + r] as Int32 bits), see key_planes_of / TopK3.
        assert not planes or segs == 1
        self.planes = planes

    @cute.jit
    def __call__(self, iq8p: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor, pos: cute.Tensor,
                 S: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(iq8p, gates, ix32, ixf, pos, S, tm).launch(grid=[self.M * self.tiles, 1, 1], block=[WARP * self.segs, 1, 1],
                                                               stream=stream, use_pdl=PDL and PDL_SCORES)

    @cute.kernel
    def kernel(self, iq8p: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor, pos: cute.Tensor,
               S: cute.Tensor, tm: cute.TiledMma):
        pdl_start()
        bidx, _, _ = cute.arch.block_idx()
        self.body(bidx, iq8p, gates, ix32, ixf, pos, S, tm)

    @cute.jit
    def body(self, bidx: Int32, iq8p: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor, pos: cute.Tensor,
             S: cute.Tensor, tm: cute.TiledMma):
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // self.tiles
        tile = bidx - m * self.tiles
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        t0 = tile * MMA_ROWS_A + row0
        t1 = tile * MMA_ROWS_A + row1
        page = t0 // self.page                          # same page for both tokens of the tile
        slot0 = t0 - page * self.page
        slot1 = t1 - page * self.page
        pw = page * (self.page_bytes // 4)
        w0 = pw + slot0 * (self.dim // 4)
        w1 = pw + slot1 * (self.dim // 4)
        r32 = cute.make_rmem_tensor((4,), Int32)
        rA = cute.make_tensor(cute.recast_ptr(r32.iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(iq8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(S.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        zero = Float32(0.0)
        for gi in cutlass.range(self.seg_groups):
            hg = seg * self.seg_groups + gi
            rC.fill(0.0)
            for kb in cutlass.range_constexpr(self.KB):
                r32[0] = ix32[w0 + kb * 8 + (k0 >> 2)]
                r32[1] = ix32[w1 + kb * 8 + (k0 >> 2)]
                r32[2] = ix32[w0 + kb * 8 + (k1 >> 2)]
                r32[3] = ix32[w1 + kb * 8 + (k1 >> 2)]
                srcB = cute.make_tensor((iq8p.iterator + (((m * self.groups + hg) * self.KB + kb) * WARP + lane) * 8).align(8),
                                        cute.make_layout(((4, 2), 1, 1)))
                cute.autovec_copy(srcB, rB)
                cute.gemm(tm, rC, rA, rB, rC)
            g0 = gates[m * self.heads + hg * MMA_ROWS_B + h0]
            g1 = gates[m * self.heads + hg * MMA_ROWS_B + h1]
            a00 = rC[((0, 0), 0, 0)]
            a10 = rC[((1, 0), 0, 0)]
            a01 = rC[((0, 1), 0, 0)]
            a11 = rC[((1, 1), 0, 0)]
            acc0 = acc0 + ((a00 if a00 > zero else zero) * g0 + (a10 if a10 > zero else zero) * g1)
            acc1 = acc1 + ((a01 if a01 > zero else zero) * g0 + (a11 if a11 > zero else zero) * g1)
        # the four lanes that share a token pair hold the four head pairs of every group: sum them
        tot0 = cute.arch.warp_reduction(acc0, operator.add, threads_in_group=4)
        tot1 = cute.arch.warp_reduction(acc1, operator.add, threads_in_group=4)
        if cutlass.const_expr(self.segs > 1):
            smem = cutlass.utils.SmemAllocator()
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 2,)), byte_alignment=16)
            part[(seg * WARP + lane) * 2 + 0] = tot0
            part[(seg * WARP + lane) * 2 + 1] = tot1
            cute.arch.barrier()
            tot0 = Float32(0.0)
            tot1 = Float32(0.0)
            for sg in cutlass.range_constexpr(self.segs):
                tot0 = tot0 + part[(sg * WARP + lane) * 2 + 0]
                tot1 = tot1 + part[(sg * WARP + lane) * 2 + 1]
        if cutlass.const_expr(self.planes):
            # digit planes of the tile's 16 keys: the lane that owns a token pair contributes its two digits at bit
            # 2 * (token % 16); one warp "or" per radix round; lane 0 stores the 16 words. Validity (t <= p) is TopK3's.
            sc0 = ixf[pw + self.page * (self.dim // 4) + slot0]
            sc1 = ixf[pw + self.page * (self.dim // 4) + slot1]
            key_planes_store(score_key(tot0 * sc0), score_key(tot1 * sc1), row0 * 2, row1 * 2, h0 == 0,
                             S, (m * self.tiles + tile) * 16)
        else:
            if (h0 == 0) & (seg == 0):
                p = pos[m].to(Int32)
                ks0 = ixf[pw + self.page * (self.dim // 4) + slot0]
                ks1 = ixf[pw + self.page * (self.dim // 4) + slot1]
                ninf = Float32(-float('inf'))
                S[m * self.cap + t0] = (tot0 * ks0) if t0 <= p else ninf
                S[m * self.cap + t1] = (tot1 * ks1) if t1 <= p else ninf


class IndexScores2(IndexScores):

    def __init__(self, M: int, heads: int, dim: int, cap: int, page: int, page_bytes: int, planes: bool = False,
                 rows_block: bool = False):
        super().__init__(M, heads, dim, cap, page, page_bytes, 1, planes)
        self.rows_block = rows_block

    @cute.jit
    def __call__(self, iq8p: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor, pos: cute.Tensor,
                 S: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        if cutlass.const_expr(self.rows_block):
            self.kernel(iq8p, gates, ix32, ixf, pos, S, tm).launch(grid=[self.tiles, 1, 1], block=[WARP * self.M, 1, 1],
                                                                   stream=stream, use_pdl=PDL)
        else:
            self.kernel(iq8p, gates, ix32, ixf, pos, S, tm).launch(grid=[self.M * self.tiles, 1, 1], block=[WARP, 1, 1],
                                                                   stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, iq8p: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor, pos: cute.Tensor,
               S: cute.Tensor, tm: cute.TiledMma):
        pdl_start()
        bidx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.rows_block):
            m = cute.arch.warp_idx()
            self.body2(m, bidx, iq8p, gates, ix32, ixf, pos, S, tm)
        else:
            m = bidx // self.tiles
            self.body2(m, bidx - m * self.tiles, iq8p, gates, ix32, ixf, pos, S, tm)

    @cute.jit
    def body2(self, m: Int32, tile: Int32, iq8p: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor,
              pos: cute.Tensor, S: cute.Tensor, tm: cute.TiledMma):
        lane = cute.arch.lane_idx()
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        t0 = tile * MMA_ROWS_A + row0
        t1 = tile * MMA_ROWS_A + row1
        page = t0 // self.page                          # same page for both tokens of the tile
        slot0 = t0 - page * self.page
        slot1 = t1 - page * self.page
        pw = page * (self.page_bytes // 4)
        w0 = pw + slot0 * (self.dim // 4)
        w1 = pw + slot1 * (self.dim // 4)
        # the A fragments of all K-blocks, loaded once (the keys do not depend on the head group)
        rAs = []
        for kb in cutlass.range_constexpr(self.KB):
            r32 = cute.make_rmem_tensor((4,), Int32)
            r32[0] = ix32[w0 + kb * 8 + (k0 >> 2)]
            r32[1] = ix32[w1 + kb * 8 + (k0 >> 2)]
            r32[2] = ix32[w0 + kb * 8 + (k1 >> 2)]
            r32[3] = ix32[w1 + kb * 8 + (k1 >> 2)]
            rAs.append(cute.make_tensor(cute.recast_ptr(r32.iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1))))
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(iq8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(S.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        zero = Float32(0.0)
        for hg in cutlass.range_constexpr(self.groups):
            rC.fill(0.0)
            for kb in cutlass.range_constexpr(self.KB):
                srcB = cute.make_tensor((iq8p.iterator + (((m * self.groups + hg) * self.KB + kb) * WARP + lane) * 8).align(8),
                                        cute.make_layout(((4, 2), 1, 1)))
                cute.autovec_copy(srcB, rB)
                cute.gemm(tm, rC, rAs[kb], rB, rC)
            g0 = gates[m * self.heads + hg * MMA_ROWS_B + h0]
            g1 = gates[m * self.heads + hg * MMA_ROWS_B + h1]
            a00 = rC[((0, 0), 0, 0)]
            a10 = rC[((1, 0), 0, 0)]
            a01 = rC[((0, 1), 0, 0)]
            a11 = rC[((1, 1), 0, 0)]
            acc0 = acc0 + ((a00 if a00 > zero else zero) * g0 + (a10 if a10 > zero else zero) * g1)
            acc1 = acc1 + ((a01 if a01 > zero else zero) * g0 + (a11 if a11 > zero else zero) * g1)
        # the four lanes that share a token pair hold the four head pairs of every group: sum them
        tot0 = cute.arch.warp_reduction(acc0, operator.add, threads_in_group=4)
        tot1 = cute.arch.warp_reduction(acc1, operator.add, threads_in_group=4)
        if cutlass.const_expr(self.planes):
            sc0 = ixf[pw + self.page * (self.dim // 4) + slot0]
            sc1 = ixf[pw + self.page * (self.dim // 4) + slot1]
            key_planes_store(score_key(tot0 * sc0), score_key(tot1 * sc1), row0 * 2, row1 * 2, h0 == 0,
                             S, (m * self.tiles + tile) * 16)
        else:
            if h0 == 0:
                p = pos[m].to(Int32)
                ks0 = ixf[pw + self.page * (self.dim // 4) + slot0]
                ks1 = ixf[pw + self.page * (self.dim // 4) + slot1]
                ninf = Float32(-float('inf'))
                S[m * self.cap + t0] = (tot0 * ks0) if t0 <= p else ninf
                S[m * self.cap + t1] = (tot1 * ks1) if t1 <= p else ninf


# --------------------------------------------------------------------------- top-k selection
@cute.jit
def _block_prefix(v: Int32, buf: cute.Tensor) -> Int32:
    """Exclusive prefix sum of `v` over the threads of a <= 1024-thread block (thread order). Hypercube scan
    inside the warp (butterfly shuffles), warp totals through shared memory, one barrier."""
    lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
    pre = Int32(0)
    tot = v
    for b in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_bfly(tot, offset=1 << b, mask=-1, mask_and_clamp=31)
        pre = pre + (other if (lane & (1 << b)) != 0 else 0)
        tot = tot + other
    if lane == 0:
        buf[warp] = tot
    cute.arch.barrier()
    before = Int32(0)
    if lane < warp:
        before = buf[lane]
    return pre + cute.arch.warp_redux_sync(before, "add")


class TopK:
    """sel INT32 [M * topk]: for every row the min(positions[m] + 1, topk) best-scoring tokens t <= positions[m]
    (equal scores: the lower index wins), in ascending token order, then -1.

    One block (1024 threads) per row; every thread owns E = ceil(cap / 1024) consecutive tokens. Exact radix
    select on an order-preserving 32-bit key of the float score: 8 rounds of 4 bits, each round a 16-bin
    histogram of the current bucket reduced over the block; then two block prefix sums (rank among the ties of
    the cut-off key, output position). Deterministic, no atomics."""

    BLOCK = 1024

    def __init__(self, M: int, cap: int, topk: int):
        assert topk % self.BLOCK == 0
        self.M, self.cap, self.topk = M, cap, topk
        self.E = (cap + self.BLOCK - 1) // self.BLOCK
        self.SL = topk // self.BLOCK
        assert self.E <= 15                                        # 4-bit histogram fields per thread

    @cute.jit
    def __call__(self, S: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, stream):
        self.kernel(S, pos, sel).launch(grid=[self.M, 1, 1], block=[self.BLOCK, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, S: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor):
        pdl_start()
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        hbuf = smem.allocate_tensor(Int32, cute.make_layout((8 * WARP * 16,)), byte_alignment=8)   # write-once slots
        pbuf = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        pbuf2 = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        cutbuf = smem.allocate_tensor(Int32, cute.make_layout((8 * 2,)), byte_alignment=8)
        p = pos[m].to(Int32)
        keff = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        U = cutlass.Uint32
        # order-preserving unsigned key of every owned score; 0 marks "not selectable" (t > p or out of range)
        uk = []
        for c in cutlass.range_constexpr(self.E):
            idx = t * self.E + c
            ok = (idx <= p) & (idx < self.cap)
            bits = S[m * self.cap + (idx if idx < self.cap else 0)].bitcast(Int32)
            sk = bits if bits >= 0 else (0 - (bits & 0x7FFFFFFF))
            key = sk.bitcast(U) ^ U(0x80000000)
            uk.append(key if ok else U(0))
        prefix = U(0)
        need = keff
        for r in cutlass.range_constexpr(8):
            shift = 28 - 4 * r
            lo = Int32(0)
            hi = Int32(0)
            for c in cutlass.range_constexpr(self.E):
                inb = Int32(1) if cutlass.const_expr(r == 0) else (Int32(1) if ((uk[c] ^ prefix) >> (shift + 4)) == U(0) else Int32(0))
                dgt = ((uk[c] >> shift) & U(15)).bitcast(Int32)
                one = inb << ((dgt & 7) * 4)
                lo = lo + (one if dgt < 8 else 0)
                hi = hi + (one if dgt >= 8 else 0)
            # 16-bin histogram of the bucket over the block
            hist = []
            for s in cutlass.range_constexpr(16):
                mine = ((lo if s < 8 else hi) >> ((s & 7) * 4)) & 15
                w = cute.arch.warp_redux_sync(mine, "add")
                if lane == 0:
                    hbuf[(r * WARP + warp) * 16 + s] = w
                hist.append(w)
            cute.arch.barrier()
            # One warp scans the 32 warp histograms. Retain the original
            # cutoff recurrence, including above=sum(bins 1..15) when digit 0
            # is chosen. A separate buffer avoids aliasing the later prefix.
            if warp == 0:
                ge0 = Int32(0)
                digit0 = Int32(0)
                above0 = Int32(0)
                for s in cutlass.range_constexpr(15, 0, -1):
                    ge0 = ge0 + cute.arch.warp_redux_sync(hbuf[(r * WARP + lane) * 16 + s], "add")
                    take = ge0 >= need
                    above0 = above0 if (take | (digit0 > 0)) else ge0
                    digit0 = digit0 if digit0 > 0 else (Int32(s) if take else Int32(0))
                if lane == 0:
                    cutbuf[2 * r] = digit0
                    cutbuf[2 * r + 1] = above0
            cute.arch.barrier()
            digit = cutbuf[2 * r]
            above = cutbuf[2 * r + 1]
            need = need - above
            prefix = prefix | (digit.bitcast(U) << shift)
        # ties of the cut-off key: the first `need` in token order are selected
        eqs = []
        n_eq = Int32(0)
        for c in cutlass.range_constexpr(self.E):
            e = Int32(1) if uk[c] == prefix else Int32(0)
            eqs.append(e)
            n_eq = n_eq + e
        eq_before = _block_prefix(n_eq, pbuf)
        picks = []
        n_sel = Int32(0)
        for c in cutlass.range_constexpr(self.E):
            pick = Int32(1) if ((uk[c] > prefix) | ((eqs[c] == 1) & (eq_before < need))) else Int32(0)
            pick = pick if uk[c] != U(0) else Int32(0)
            eq_before = eq_before + eqs[c]
            picks.append(pick)
            n_sel = n_sel + pick
        out = _block_prefix(n_sel, pbuf2)
        for c in cutlass.range_constexpr(self.E):
            if picks[c] == 1:
                sel[m * self.topk + out] = t * self.E + c
            out = out + picks[c]
        for s in cutlass.range_constexpr(self.SL):
            if cutlass.const_expr(self.fit):
                slot = t + s * self.BLOCK
                if (slot >= keff) & (slot < self.topk):
                    sel[m * self.topk + slot] = Int32(-1)
            else:
                slot = t * self.SL + s
                if slot >= keff:
                    sel[m * self.topk + slot] = Int32(-1)


class TopK2:
    """    16 rounds of 2 bits. A round needs only the bucket counts of digits 1..3; every thread packs them into ONE Int32
    (10-bit fields: a warp holds <= 32 * E <= 352 keys) with `(alive << 10 * digit) >> 10`, so the warp level is a
    single reduction; after one barrier lane l of every warp loads the word of warp l and the block totals (14-bit
    fields) take two more reductions. Bucket membership is an `alive` flag per key (one compare per round).
    """

    BLOCK = 1024

    def __init__(self, M: int, cap: int, topk: int):
        assert topk % self.BLOCK == 0
        self.M, self.cap, self.topk = M, cap, topk
        self.E = (cap + self.BLOCK - 1) // self.BLOCK
        self.SL = topk // self.BLOCK
        assert self.E <= 15 and self.BLOCK == WARP * WARP          # 10-bit warp fields, 14-bit block fields, lane <-> warp

    @cute.jit
    def __call__(self, S: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, stream):
        self.kernel(S, pos, sel).launch(grid=[self.M, 1, 1], block=[self.BLOCK, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, S: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor):
        pdl_start()
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        hbuf = smem.allocate_tensor(Int32, cute.make_layout((16 * WARP,)), byte_alignment=8)      # write-once slots
        pbuf = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        pbuf2 = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        p = pos[m].to(Int32)
        keff = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        U = cutlass.Uint32
        # order-preserving unsigned key of every owned score (never 0 for a real score); alive = selectable (t <= p)
        uk = []
        alive = []
        first = t * self.E
        for c in cutlass.range_constexpr(self.E):
            idx = first + c
            ok = (idx <= p) & (idx < self.cap)
            bits = S[m * self.cap + (idx if idx < self.cap else 0)].bitcast(Int32)
            sk = bits if bits >= 0 else (0 - (bits & 0x7FFFFFFF))
            uk.append(sk.bitcast(U) ^ U(0x80000000))
            alive.append(Int32(1) if ok else Int32(0))
        valid = alive
        prefix = U(0)
        need = keff
        for r in cutlass.range_constexpr(16):
            shift = 30 - 2 * r
            packed = Int32(0)
            dgs = []
            for c in cutlass.range_constexpr(self.E):
                dgt = ((uk[c] >> shift) & U(3)).bitcast(Int32)
                dgs.append(dgt)
                packed = packed + ((alive[c] << (dgt * 10)) >> 10)  # digit 0 falls off, digits 1..3 -> bits 0 / 10 / 20
            w = cute.arch.warp_redux_sync(packed, "add")
            if lane == 0:
                hbuf[r * WARP + warp] = w
            cute.arch.barrier()
            mine = hbuf[r * WARP + lane]                            # lane l carries the counts of warp l
            lo = (mine & 0x3FF) | (((mine >> 10) & 0x3FF) << 16)    # digit 1 | digit 2
            tlo = cute.arch.warp_redux_sync(lo, "add")
            ge3 = cute.arch.warp_redux_sync(mine >> 20, "add")      # digit 3
            ge2 = ge3 + (tlo >> 16)
            ge1 = ge2 + (tlo & 0xFFFF)
            digit = Int32(3) if ge3 >= need else (Int32(2) if ge2 >= need else (Int32(1) if ge1 >= need else Int32(0)))
            above = Int32(0) if ge3 >= need else (ge3 if ge2 >= need else (ge2 if ge1 >= need else ge1))
            need = need - above
            prefix = prefix | (digit.bitcast(U) << shift)
            nxt = []
            for c in cutlass.range_constexpr(self.E):
                nxt.append(alive[c] if dgs[c] == digit else Int32(0))
            alive = nxt
        # alive = ties of the cut-off key: the first `need` in token order are selected
        n_eq = Int32(0)
        for c in cutlass.range_constexpr(self.E):
            n_eq = n_eq + alive[c]
        eq_before = _block_prefix(n_eq, pbuf)
        picks = []
        n_sel = Int32(0)
        for c in cutlass.range_constexpr(self.E):
            tie = alive[c] if eq_before < need else Int32(0)
            pick = valid[c] if uk[c] > prefix else tie
            eq_before = eq_before + alive[c]
            picks.append(pick)
            n_sel = n_sel + pick
        out = _block_prefix(n_sel, pbuf2)
        for c in cutlass.range_constexpr(self.E):
            if picks[c] == 1:
                sel[m * self.topk + out] = first + c
            out = out + picks[c]
        for s in cutlass.range_constexpr(self.SL):
            slot = t * self.SL + s
            if slot >= keff:
                sel[m * self.topk + slot] = Int32(-1)


@cute.jit
def score_key(x: Float32) -> cutlass.Uint32:
    """Order-preserving unsigned key of a float32 score (+0 and -0 get the same key; never 0 for a finite score)."""
    bits = x.bitcast(Int32)
    sk = bits if bits >= 0 else (0 - (bits & 0x7FFFFFFF))
    return sk.bitcast(cutlass.Uint32) ^ cutlass.Uint32(0x80000000)


@cute.jit
def key_planes_store(k0: cutlass.Uint32, k1: cutlass.Uint32, sh0: Int32, sh1: Int32, owner, P: cute.Tensor, base: Int32):
    """Warp-collective: P[base + r] = OR over the owner lanes of (digit_r(k0) << sh0) | (digit_r(k1) << sh1), r = 0..15,
    digit_r = bits [31 - 2r, 30 - 2r] of the key. All 32 lanes must call this; lane 0 stores."""
    U = cutlass.Uint32
    lane = cute.arch.lane_idx()
    s0 = sh0.bitcast(U)
    s1 = sh1.bitcast(U)
    for r in cutlass.range_constexpr(16):
        shift = 30 - 2 * r
        c = (((k0 >> shift) & U(3)) << s0) | (((k1 >> shift) & U(3)) << s1)
        c = c if owner else U(0)
        w = cute.arch.warp_redux_sync(c, "or")
        if lane == 0:
            P[base + r] = w.bitcast(Int32)


class KeyPlanes:
    """S FP32 [M * cap] scores -> P Int32 [M * cap/16 * 16] digit planes (the format IndexScores(planes=True) emits).
    Used by the TopK3 dev check; one warp per 16-token tile, lane l < 16 owns token l."""

    def __init__(self, M: int, cap: int):
        assert cap % 16 == 0
        self.M, self.cap, self.tiles = M, cap, cap // 16

    @cute.jit
    def __call__(self, S: cute.Tensor, P: cute.Tensor, stream):
        self.kernel(S, P).launch(grid=[self.M * self.tiles, 1, 1], block=[WARP, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, S: cute.Tensor, P: cute.Tensor):
        pdl_start()
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        m = bidx // self.tiles
        tile = bidx - m * self.tiles
        l = lane if lane < 16 else 0
        k0 = score_key(S[m * self.cap + tile * 16 + l])
        key_planes_store(k0, cutlass.Uint32(0), l * 2, Int32(0), lane < 16, P, bidx * 16)


class TopK3:

    BLOCK = 1024

    def __init__(self, M: int, cap: int, topk: int, fit: bool = False):
        assert topk % 1024 == 0 and cap % 16 == 0
        self.M, self.cap, self.topk = M, cap, topk
        self.tiles = cap // 16
        if fit:
            self.BLOCK = (self.tiles + WARP - 1) // WARP * WARP
        self.fit, self.warps = fit, self.BLOCK // WARP
        self.SL = (topk + self.BLOCK - 1) // self.BLOCK
        assert self.tiles <= self.BLOCK <= WARP * WARP and cap < 16384 and (fit or self.BLOCK * self.SL == topk)

    @cute.jit
    def __call__(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, stream):
        self.kernel(P, pos, sel).launch(grid=[self.M, 1, 1], block=[self.BLOCK, 1, 1], stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor):
        pdl_start()
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        hbuf = smem.allocate_tensor(Int32, cute.make_layout((16 * WARP,)), byte_alignment=8)
        pbuf = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        pbuf2 = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        U = cutlass.Uint32
        p = pos[m].to(Int32)
        keff = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        first = t * 16
        nv = p + 1 - first                                          # valid tokens of this tile
        nv = nv if nv > 0 else Int32(0)
        full = nv >= 16
        low = (U(1) << ((nv * 2) if nv < 16 else Int32(0)).bitcast(U)) - U(1)
        A = U(0x55555555) if full else (U(0x55555555) & low)        # alive keys: bit 2c
        G = U(0)                                                    # keys above the cut
        pbase = (m * self.tiles + (t if t < self.tiles else 0)) * 16
        need = keff
        bsize = p + 1
        D = P[pbase].bitcast(U)
        for r in cutlass.range_constexpr(16):
            # EARLY EXIT: once the chosen bucket holds exactly the `need` keys still wanted, every alive key is selected
            # and further rounds cannot change the result (they only re-split the same set). bsize and need come from
            # block-wide reductions, so the condition is uniform over the block and the barrier inside is legal.
            if bsize != need:
                Dn = P[pbase + (r + 1 if r < 15 else 15)].bitcast(U)
                hi = (D >> 1) & A
                lo = D & A
                is3 = hi & lo
                is2 = hi ^ is3
                is1 = lo ^ is3
                c1 = cute.arch.popc(is1).to(Int32)
                c2 = cute.arch.popc(is2).to(Int32)
                c3 = cute.arch.popc(is3).to(Int32)
                w = cute.arch.warp_redux_sync(c1 | (c2 << 10) | (c3 << 20), "add")
                if lane == 0:
                    hbuf[r * WARP + warp] = w
                cute.arch.barrier()
                mine = hbuf[r * WARP + lane]                        # lane l carries the counts of warp l
                if cutlass.const_expr(self.warps < WARP):
                    mine = mine if lane < self.warps else Int32(0)  # slots of absent warps are never written
                tlo = cute.arch.warp_redux_sync((mine & 0x3FF) | (((mine >> 10) & 0x3FF) << 16), "add")
                ge3 = cute.arch.warp_redux_sync(mine >> 20, "add")
                t2 = tlo >> 16
                t1 = tlo & 0xFFFF
                ge2 = ge3 + t2
                ge1 = ge2 + t1
                take3 = ge3 >= need
                take2 = ge2 >= need
                take1 = ge1 >= need
                above = Int32(0) if take3 else (ge3 if take2 else (ge2 if take1 else ge1))
                bsize = ge3 if take3 else (t2 if take2 else (t1 if take1 else (bsize - ge1)))
                need = need - above
                G = G | (U(0) if take3 else (is3 if take2 else ((is3 | is2) if take1 else (hi | lo))))
                A = is3 if take3 else (is2 if take2 else (is1 if take1 else (A ^ (hi | lo))))
                D = Dn
        # A = ties of the cut-off key: the first `need` in token order are selected
        # Common case (every real case): the bucket holds exactly `need` keys -> all of A is selected, no tie ranking.
        # Otherwise rank the ties in token order (block prefix sum) and keep the lowest `need - before` of this thread
        # (4-step popcount search). bsize / need are block-uniform, so the barrier inside the branch is legal.
        tie = A
        if bsize != need:
            n_eq = cute.arch.popc(A).to(Int32)
            eq_before = _block_prefix(n_eq, pbuf)
            n = need - eq_before
            L2 = Int32(0)
            for step in cutlass.range_constexpr(4):
                cand = L2 + (16 >> step)
                cnt = cute.arch.popc(A & ((U(1) << cand.bitcast(U)) - U(1))).to(Int32)
                L2 = cand if cnt <= n else L2
            tie = A if n_eq <= n else (A & ((U(1) << L2.bitcast(U)) - U(1)))
        S = G | tie
        out = _block_prefix(cute.arch.popc(S).to(Int32), pbuf2)
        for c in cutlass.range_constexpr(16):
            bit = ((S >> (2 * c)) & U(1)).bitcast(Int32)
            if bit == 1:
                sel[m * self.topk + out] = first + c
            out = out + bit
        for s in cutlass.range_constexpr(self.SL):
            slot = t * self.SL + s
            if cutlass.const_expr(self.fit and self.BLOCK * self.SL != self.topk):
                if slot >= keff and slot < self.topk:
                    sel[m * self.topk + slot] = Int32(-1)
            else:
                if slot >= keff:
                    sel[m * self.topk + slot] = Int32(-1)


# --------------------------------------------------------------------------- BF16 GEMM (warp-level BF16 MMA, FP32 accumulate)
# mma.sync.aligned.m16n8k16 with BF16 operands and FP32 accumulators: A = 16 weight rows x 16, B = 8 activation
# rows x 16. Same structure as the FP8 linear; `segs` warps per block split the K loop (each warp accumulates
# K / segs columns) and their partial sums are combined through shared memory in a fixed order.
BF_K = 16


def _bf16_mma_op():
    return _warp.MmaF16BF16Op(BFloat16, Float32, (MMA_ROWS_A, MMA_ROWS_B, BF_K))


@cute.jit
def packed_bf16_index(row: Int32, k: Int32) -> Int32:
    """Element index of activation element (row, k) in the lane-packed B operand of the BF16 MMA (m16n8k16):
    chunk k // 16 holds 32 lanes x 4 elements; lane = (k % 8) // 2 + 4 * row; element = k % 2 + 2 * ((k % 16) // 8).
    Checked against PackActBf16 (the DSL's own operand partition) by the stage check."""
    kk = k & 15
    lane = ((kk & 7) >> 1) + 4 * row
    return ((k >> 4) * WARP + lane) * 4 + (kk & 1) + 2 * (kk >> 3)


class PackWeightBf16:
    """SETUP: W BF16 [batch, n_out, K] -> Wp BF16 [batch * n_out/16 * K/16 * 32 lanes * 8] in MMA lane order."""

    def __init__(self, batch: int, n_out: int, K: int):
        assert n_out % MMA_ROWS_A == 0 and K % BF_K == 0
        self.batch, self.tiles, self.KB, self.n_out, self.K = batch, n_out // MMA_ROWS_A, K // BF_K, n_out, K

    @cute.jit
    def __call__(self, W: cute.Tensor, Wp: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(W, Wp, tm).launch(grid=[self.batch * self.tiles, self.KB, 1], block=[WARP, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, W: cute.Tensor, Wp: cute.Tensor, tm: cute.TiledMma):
        pdl_start()
        tidx, _, _ = cute.arch.thread_idx()
        bt, kb, _ = cute.arch.block_idx()
        thr = tm.get_slice(tidx)
        b = bt // self.tiles
        tile = bt - b * self.tiles
        mat = cute.make_tensor(W.iterator + b * (self.n_out * self.K), cute.make_layout((self.n_out, self.K), stride=(self.K, 1)))
        src = thr.partition_A(cute.local_tile(mat, (MMA_ROWS_A, BF_K), (tile, kb)))
        dst = cute.make_tensor(Wp.iterator + ((bt * self.KB + kb) * WARP + tidx) * 8, cute.make_layout(((2, 2, 2), 1, 1)))
        cute.basic_copy(src, dst)


class PackActBf16:
    """X BF16 [batch, 8, K] (rows >= M zero) -> Xp BF16 [batch * K/16 * 32 lanes * 4] in MMA lane order (check only)."""

    def __init__(self, batch: int, K: int):
        assert K % BF_K == 0
        self.batch, self.KB, self.K = batch, K // BF_K, K

    @cute.jit
    def __call__(self, X: cute.Tensor, Xp: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(X, Xp, tm).launch(grid=[self.batch, self.KB, 1], block=[WARP, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, X: cute.Tensor, Xp: cute.Tensor, tm: cute.TiledMma):
        pdl_start()
        tidx, _, _ = cute.arch.thread_idx()
        b, kb, _ = cute.arch.block_idx()
        thr = tm.get_slice(tidx)
        mat = cute.make_tensor(X.iterator + b * (MMA_ROWS_B * self.K), cute.make_layout((MMA_ROWS_B, self.K), stride=(self.K, 1)))
        src = thr.partition_B(cute.local_tile(mat, (MMA_ROWS_B, BF_K), (0, kb)))
        dst = cute.make_tensor(Xp.iterator + ((b * self.KB + kb) * WARP + tidx) * 4, cute.make_layout(((2, 2), 1, 1)))
        cute.basic_copy(src, dst)


class PackWeightBf16B:
    """SETUP: pack [head, output, K] BF16 weights as m16n8k16 B fragments.

    Each eight-column tile owns 32 lanes x four BF16 elements per K chunk.
    This is an exact permutation; no weight precision changes.
    """

    def __init__(self, batch: int, n_out: int, K: int):
        assert n_out % MMA_ROWS_B == 0 and K % BF_K == 0
        self.batch, self.tiles, self.KB = batch, n_out // MMA_ROWS_B, K // BF_K
        self.n_out, self.K = n_out, K

    @cute.jit
    def __call__(self, W: cute.Tensor, Wp: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(W, Wp, tm).launch(grid=[self.batch * self.tiles, self.KB, 1],
                                     block=[WARP, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, W: cute.Tensor, Wp: cute.Tensor, tm: cute.TiledMma):
        pdl_start()
        lane = cute.arch.lane_idx()
        bt, kb, _ = cute.arch.block_idx()
        head, tile = bt // self.tiles, bt % self.tiles
        thr = tm.get_slice(lane)
        mat = cute.make_tensor(W.iterator + head * self.n_out * self.K,
                               cute.make_layout((self.n_out, self.K), stride=(self.K, 1)))
        src = thr.partition_B(cute.local_tile(mat, (MMA_ROWS_B, BF_K), (tile, kb)))
        dst = cute.make_tensor(Wp.iterator + ((bt * self.KB + kb) * WARP + lane) * 4,
                               cute.make_layout(((2, 2), 1, 1)))
        cute.basic_copy(src, dst)


class Bf16GemmVcSwap:
    """Value projection with decode rows in MMA A and output columns in B.

    One m16n8 tile covers all nine rows. Four warps split K into contiguous
    segments, then warp zero sums FP32 partials in a fixed order. Constant B
    fragments load before the PDL wait; activation A loads follow the wait.
    This tests a new operand layout against the M=9 UMMA control, not a
    staging-depth adjustment. The reduction differs from UMMA's arithmetic.
    """

    def __init__(self, rows: int, batch: int, n_out: int, K: int):
        self.segs = 4
        assert 1 <= rows <= MMA_ROWS_A
        assert n_out % MMA_ROWS_B == 0 and K % (BF_K * self.segs) == 0
        self.rows, self.batch, self.n_out, self.K = rows, batch, n_out, K
        self.tiles, self.KB = n_out // MMA_ROWS_B, K // BF_K
        self.seg_kb = self.KB // self.segs
        self.tf = False

    @cute.jit
    def __call__(self, Wp: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(Wp, X, Y, tm).launch(grid=[self.batch * self.tiles, 1, 1],
                                        block=[WARP * self.segs, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, Wp: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma):
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        bt, _, _ = cute.arch.block_idx()
        head, tile = bt // self.tiles, bt % self.tiles
        thr = tm.get_slice(lane)
        shape_a = thr.partition_A(cute.make_identity_tensor((MMA_ROWS_A, BF_K)))
        shape_b = thr.partition_B(cute.make_identity_tensor((MMA_ROWS_B, BF_K)))
        shape_c = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        rBs = []
        for j in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + j
            rB = tm.make_fragment_B(shape_b.shape)
            src = cute.make_tensor((Wp.iterator + ((bt * self.KB + kb) * WARP + lane) * 4).align(8),
                                   cute.make_layout(((2, 2), 1, 1)))
            cute.autovec_copy(src, rB)
            rBs.append(rB)
        pdl_start_tf(self.tf)
        rA = tm.make_fragment_A(shape_a.shape)
        rC = tm.make_fragment_C(shape_c.shape)
        rC.fill(0.0)
        mat = cute.make_tensor(X.iterator + head * self.K,
                               cute.make_layout((MMA_ROWS_A, self.K), stride=(self.batch * self.K, 1)))
        for j in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + j
            src = thr.partition_A(cute.local_tile(mat, (MMA_ROWS_A, BF_K), (0, kb)))
            rA.fill(0.0)
            for i in cutlass.range_constexpr(cute.size(rA)):
                if shape_a[i][0] < self.rows:
                    rA[i] = src[i]
            cute.gemm(tm, rC, rA, rBs[j], rC)
        smem = cutlass.utils.SmemAllocator()
        partial = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
        for i in cutlass.range_constexpr(4):
            partial[(seg * WARP + lane) * 4 + i] = rC[i]
        cute.arch.barrier()
        if seg == 0:
            for i in cutlass.range_constexpr(4):
                total = Float32(0.0)
                for s in cutlass.range_constexpr(self.segs):
                    total = total + partial[(s * WARP + lane) * 4 + i]
                row, col = shape_c[i][0], shape_c[i][1]
                if row < self.rows:
                    Y[(row * self.batch + head) * self.n_out + tile * MMA_ROWS_B + col] = total.to(BFloat16)


class Bf16GemmKcSwap:
    """Absorb w_kc with decode rows in A, eight latent columns in B.

    The fused caller supplies four warps and keeps RoPE in the same launch.
    K segmentation and FP32 partial summation match the warp-MMA control;
    output is rounded through BF16 before the existing packed FP8 store.
    """

    def __init__(self, rows: int, batch: int, n_out: int, K: int,
                 direct_width: int, direct_head_stride: int, fp8_row: int):
        self.segs = 4
        assert 1 <= rows <= MMA_ROWS_A
        assert n_out % MMA_ROWS_B == 0 and K % (BF_K * self.segs) == 0
        self.rows, self.batch, self.n_out, self.K = rows, batch, n_out, K
        self.direct_width, self.direct_head_stride = direct_width, direct_head_stride
        self.fp8_row = fp8_row
        self.tiles, self.KB = n_out // MMA_ROWS_B, K // BF_K
        self.seg_kb = self.KB // self.segs
        self.blocks = self.batch * self.tiles

    @cute.jit
    def body(self, bt: Int32, Wp: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma):
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        head, tile = bt // self.tiles, bt % self.tiles
        thr = tm.get_slice(lane)
        id_a = thr.partition_A(cute.make_identity_tensor((MMA_ROWS_A, BF_K)))
        id_b = thr.partition_B(cute.make_identity_tensor((MMA_ROWS_B, BF_K)))
        id_c = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        rBs = []
        for j in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + j
            rB = tm.make_fragment_B(id_b.shape)
            src = cute.make_tensor((Wp.iterator + ((bt * self.KB + kb) * WARP + lane) * 4).align(8),
                                   cute.make_layout(((2, 2), 1, 1)))
            cute.autovec_copy(src, rB)
            rBs.append(rB)
        # kc is the wait-then-trigger fence before the logits' pre-wait KV gather.
        pdl_start_tf(False)
        rA = tm.make_fragment_A(id_a.shape)
        rC = tm.make_fragment_C(id_c.shape)
        rC.fill(0.0)
        mat = cute.make_tensor(X.iterator + head * self.direct_head_stride,
                               cute.make_layout((MMA_ROWS_A, self.K), stride=(self.direct_width, 1)))
        for j in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + j
            src = thr.partition_A(cute.local_tile(mat, (MMA_ROWS_A, BF_K), (0, kb)))
            rA.fill(0.0)
            # A has two row halves; predicate each half before its global load.
            for half in cutlass.range_constexpr(2):
                if id_a[((0, half, 0), 0, 0)][0] < self.rows:
                    cute.autovec_copy(src[((None, half, None), 0, 0)],
                                      rA[((None, half, None), 0, 0)])
            cute.gemm(tm, rC, rA, rBs[j], rC)
        smem = cutlass.utils.SmemAllocator()
        partial = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
        for i in cutlass.range_constexpr(4):
            partial[(seg * WARP + lane) * 4 + i] = rC[i]
        cute.arch.barrier()
        if seg == 0:
            for i in cutlass.range_constexpr(4):
                total = Float32(0.0)
                for s in cutlass.range_constexpr(self.segs):
                    total = total + partial[(s * WARP + lane) * 4 + i]
                row, col = id_c[i][0], id_c[i][1]
                if row < self.rows:
                    offset = row * self.batch * self.fp8_row + packed_act_index(head, tile * MMA_ROWS_B + col)
                    Y[offset] = total.to(BFloat16).to(Float32).to(Float8E4M3FN)


class Bf16Gemm:
    """Y BF16: Y[b, m, n] = sum_k X[b, m, k] * W[b, n, k] accumulated in FP32 (batch b = head), rounded to BF16.
    Output index = (m * batch + b) * n_out + n when `rows_major` (layout [rows, batch, n_out]),
    else (b * rows + m) * n_out + n."""

    def __init__(self, rows: int, batch: int, n_out: int, K: int, segs: int, rows_major: bool,
                 direct_width: int = 0, direct_head_stride: int = 0, fp8_row: int = 0,
                 rgfuse: bool = False, tail: bool = False, tin: bool = False, ktail: int = 0):
        assert n_out % MMA_ROWS_A == 0 and K % (BF_K * segs) == 0 and segs <= WARP
        assert direct_width != 0 or rows <= MMA_ROWS_B, \
            'a lane-packed B operand has exactly MMA_ROWS_B rows; pass direct_width to run M > 8'
        self.rows, self.batch, self.n_out, self.K, self.segs, self.rows_major = rows, batch, n_out, K, segs, rows_major
        # fp8_row != 0: Y is FP8; output (row m, batch b, n) is rounded to BF16, cast to FP8 (scale 1) and written as
        # element (operand row b, column n) of row m's lane-packed [8, fp8_row] MMA operand (the attention query)
        self.fp8_row = fp8_row
        # When direct_width is nonzero, Xp is the original row-major hidden
        # output [rows, width], with one head beginning at direct_head_stride.
        # The MMA fragment is loaded through a strided CuTe view, eliminating a
        # separate PackHeadsBf16 launch for the absorbed-query GEMM.
        self.direct_width = direct_width
        self.direct_head_stride = direct_head_stride
        self.tiles, self.KB = n_out // MMA_ROWS_A, K // BF_K
        self.rgroups = (rows + MMA_ROWS_B - 1) // MMA_ROWS_B
        self.rgfuse = bool(rgfuse) and direct_width != 0 and self.rgroups > 1
        self.tail = bool(tail) and self.rgroups > 1
        if self.tail:
            assert direct_width != 0 and not self.rgfuse and rows <= 2 * MMA_ROWS_B
        self.tin = bool(tin) and self.rgroups > 1
        if self.tin:
            assert direct_width != 0 and not self.rgfuse and not self.tail and rows <= 2 * MMA_ROWS_B
        self.ktail = int(ktail) if self.rgroups > 1 else 0
        if self.ktail:
            assert type(self) is not Bf16Gemm, 'ktail needs Bf16GemmKT (partials + semaphore call args)'
            assert self.ktail > 1 and direct_width != 0 and not self.rgfuse and not self.tail \
                and not self.tin and rows <= 2 * MMA_ROWS_B
            assert self.KB % self.ktail == 0 and (self.KB // self.ktail) % segs == 0
        self.grid_rgroups = 1 if (self.rgfuse or self.tail or self.tin or self.ktail) else self.rgroups
        self.main_blocks = batch * self.tiles * self.grid_rgroups
        self.blocks = self.main_blocks + batch * self.tiles * (1 if self.tail else self.ktail)
        # total blocks: what every composed launch must add
        self.seg_kb = self.KB // segs
        self.tf = False                                          # per-kernel trigger-first (build.py, TUNE tf bits 4/8)

    @cute.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(Wp, Xp, Y, tm).launch(grid=[self.blocks, 1, 1], block=[WARP * self.segs, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma):
        bt, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.tin):
            self.body_tin(bt, Wp, Xp, Y, tm)                 # pf-style; PDL handled inline
        elif cutlass.const_expr(self.tail):
            if bt >= self.main_blocks:                           # appended tail-row GEMV blocks
                pdl_start_tf(self.tf)
                self.body_tail(bt - self.main_blocks, Wp, Xp, Y, tm)
            elif cutlass.const_expr(PDL and PDL_GEMM_PF):
                self.body_pf(bt, Wp, Xp, Y, tm)
            else:
                pdl_start_tf(self.tf)
                self.body(bt, Wp, Xp, Y, tm)
        elif cutlass.const_expr(self.rgfuse):
            if cutlass.const_expr(PDL and PDL_GEMM_PF):
                self.body_pf_fused(bt, Wp, Xp, Y, tm)
            else:
                pdl_start_tf(self.tf)
                self.body_fused(bt, Wp, Xp, Y, tm)
        elif cutlass.const_expr(PDL and PDL_GEMM_PF):
            self.body_pf(bt, Wp, Xp, Y, tm)
        else:
            pdl_start_tf(self.tf)
            self.body(bt, Wp, Xp, Y, tm)

    @cute.jit
    def body_pf(self, bt: Int32, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma):
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        wt = bt // self.grid_rgroups                     # weight tile index, row group stripped
        rg = bt - wt * self.grid_rgroups                 # row group; rows rg * MMA_ROWS_B .. + 7 (tail: always 0)
        b = wt // self.tiles
        tile = wt - b * self.tiles
        r_base = rg * MMA_ROWS_B
        thr = tm.get_slice(lane)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        m0, n0 = c00[0], c00[1]
        m1, n1 = c11[0], c11[1]
        rAs = []
        for j in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + j
            rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
            srcA = cute.make_tensor((Wp.iterator + ((wt * self.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
            cute.autovec_copy(srcA, rA)
            rAs.append(rA)
        if cutlass.const_expr(PDL):
            if cutlass.const_expr(PDL_TF or self.tf):
                cute.arch.griddepcontrol_launch_dependents()     # trigger-first, see pdl_start / pdl_start_tf
            cute.arch.griddepcontrol_wait()                      # the activations below come from the producer grid
            if cutlass.const_expr(not (PDL_TF or self.tf)):
                cute.arch.griddepcontrol_launch_dependents()
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        for j in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + j
            if cutlass.const_expr(self.direct_width != 0):
                mat = cute.make_tensor(Xp.iterator + b * self.direct_head_stride
                                       + rg * (MMA_ROWS_B * self.direct_width),
                                       cute.make_layout((MMA_ROWS_B, self.K), stride=(self.direct_width, 1)))
                srcB = thr.partition_B(cute.local_tile(mat, (MMA_ROWS_B, BF_K), (0, kb)))
                if r_base + lane // 4 < self.rows:
                    cute.autovec_copy(srcB, rB)
                else:
                    rB.fill(0.0)
            else:
                srcB = cute.make_tensor((Xp.iterator + ((b * self.KB + kb) * WARP + lane) * 4).align(8),
                                        cute.make_layout(((2, 2), 1, 1)))
                cute.autovec_copy(srcB, rB)
            cute.gemm(tm, rC, rAs[j], rB, rC)
        t00 = rC[((0, 0), 0, 0)]
        t10 = rC[((1, 0), 0, 0)]
        t01 = rC[((0, 1), 0, 0)]
        t11 = rC[((1, 1), 0, 0)]
        if cutlass.const_expr(self.segs > 1):
            smem = cutlass.utils.SmemAllocator()
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base = (seg * WARP + lane) * 4
            part[base + 0] = t00
            part[base + 1] = t10
            part[base + 2] = t01
            part[base + 3] = t11
            cute.arch.barrier()
        if seg == 0:                                    # only warp 0 combines and writes; the others are done
            if cutlass.const_expr(self.segs > 1):
                t00 = Float32(0.0)
                t10 = Float32(0.0)
                t01 = Float32(0.0)
                t11 = Float32(0.0)
                for s in cutlass.range_constexpr(self.segs):
                    t00 = t00 + part[(s * WARP + lane) * 4 + 0]
                    t10 = t10 + part[(s * WARP + lane) * 4 + 1]
                    t01 = t01 + part[(s * WARP + lane) * 4 + 2]
                    t11 = t11 + part[(s * WARP + lane) * 4 + 3]
            g0 = r_base + n0                            # global M row of this accumulator's two columns
            g1 = r_base + n1
            if cutlass.const_expr(self.fp8_row != 0):
                pk0 = packed_act_index(b, tile * MMA_ROWS_A + m0)
                pk1 = packed_act_index(b, tile * MMA_ROWS_A + m1)
                if g0 < self.rows:
                    Y[g0 * (self.batch * self.fp8_row) + pk0] = t00.to(BFloat16).to(Float32).to(Float8E4M3FN)
                    Y[g0 * (self.batch * self.fp8_row) + pk1] = t01.to(BFloat16).to(Float32).to(Float8E4M3FN)
                if g1 < self.rows:
                    Y[g1 * (self.batch * self.fp8_row) + pk0] = t10.to(BFloat16).to(Float32).to(Float8E4M3FN)
                    Y[g1 * (self.batch * self.fp8_row) + pk1] = t11.to(BFloat16).to(Float32).to(Float8E4M3FN)
            else:
                o0 = ((g0 * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + g0)) * self.n_out + tile * MMA_ROWS_A
                o1 = ((g1 * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + g1)) * self.n_out + tile * MMA_ROWS_A
                if g0 < self.rows:
                    Y[o0 + m0] = t00.to(BFloat16)
                    Y[o0 + m1] = t01.to(BFloat16)
                if g1 < self.rows:
                    Y[o1 + m0] = t10.to(BFloat16)
                    Y[o1 + m1] = t11.to(BFloat16)

    @cute.jit
    def body(self, bt: Int32, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma):
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        wt = bt // self.grid_rgroups                     # weight tile index, row group stripped
        rg = bt - wt * self.grid_rgroups                 # row group; rows rg * MMA_ROWS_B .. + 7 (tail: always 0)
        b = wt // self.tiles
        tile = wt - b * self.tiles
        r_base = rg * MMA_ROWS_B
        thr = tm.get_slice(lane)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        m0, n0 = c00[0], c00[1]
        m1, n1 = c11[0], c11[1]
        rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        for j in cutlass.range(self.seg_kb):
            kb = seg * self.seg_kb + j
            srcA = cute.make_tensor((Wp.iterator + ((wt * self.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
            if cutlass.const_expr(self.direct_width != 0):
                mat = cute.make_tensor(Xp.iterator + b * self.direct_head_stride
                                       + rg * (MMA_ROWS_B * self.direct_width),
                                       cute.make_layout((MMA_ROWS_B, self.K), stride=(self.direct_width, 1)))
                srcB = thr.partition_B(cute.local_tile(mat, (MMA_ROWS_B, BF_K), (0, kb)))
            else:
                srcB = cute.make_tensor((Xp.iterator + ((b * self.KB + kb) * WARP + lane) * 4).align(8),
                                         cute.make_layout(((2, 2), 1, 1)))
            cute.autovec_copy(srcA, rA)
            if cutlass.const_expr(self.direct_width != 0):
                # m16n8 B fragments map each four-lane group to one row.
                # The direct source has only M rows, unlike packed sources
                # that include two zero-padding rows. Do not read past it.
                if r_base + lane // 4 < self.rows:
                    cute.autovec_copy(srcB, rB)
                else:
                    rB.fill(0.0)
            else:
                cute.autovec_copy(srcB, rB)
            cute.gemm(tm, rC, rA, rB, rC)
        t00 = rC[((0, 0), 0, 0)]
        t10 = rC[((1, 0), 0, 0)]
        t01 = rC[((0, 1), 0, 0)]
        t11 = rC[((1, 1), 0, 0)]
        if cutlass.const_expr(self.segs > 1):
            smem = cutlass.utils.SmemAllocator()
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base = (seg * WARP + lane) * 4
            part[base + 0] = t00
            part[base + 1] = t10
            part[base + 2] = t01
            part[base + 3] = t11
            cute.arch.barrier()
        if seg == 0:                                    # only warp 0 combines and writes; the others are done
            if cutlass.const_expr(self.segs > 1):
                t00 = Float32(0.0)
                t10 = Float32(0.0)
                t01 = Float32(0.0)
                t11 = Float32(0.0)
                for s in cutlass.range_constexpr(self.segs):
                    t00 = t00 + part[(s * WARP + lane) * 4 + 0]
                    t10 = t10 + part[(s * WARP + lane) * 4 + 1]
                    t01 = t01 + part[(s * WARP + lane) * 4 + 2]
                    t11 = t11 + part[(s * WARP + lane) * 4 + 3]
            g0 = r_base + n0                            # global M row of this accumulator's two columns
            g1 = r_base + n1
            if cutlass.const_expr(self.fp8_row != 0):
                pk0 = packed_act_index(b, tile * MMA_ROWS_A + m0)
                pk1 = packed_act_index(b, tile * MMA_ROWS_A + m1)
                if g0 < self.rows:
                    Y[g0 * (self.batch * self.fp8_row) + pk0] = t00.to(BFloat16).to(Float32).to(Float8E4M3FN)
                    Y[g0 * (self.batch * self.fp8_row) + pk1] = t01.to(BFloat16).to(Float32).to(Float8E4M3FN)
                if g1 < self.rows:
                    Y[g1 * (self.batch * self.fp8_row) + pk0] = t10.to(BFloat16).to(Float32).to(Float8E4M3FN)
                    Y[g1 * (self.batch * self.fp8_row) + pk1] = t11.to(BFloat16).to(Float32).to(Float8E4M3FN)
            else:
                o0 = ((g0 * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + g0)) * self.n_out + tile * MMA_ROWS_A
                o1 = ((g1 * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + g1)) * self.n_out + tile * MMA_ROWS_A
                if g0 < self.rows:
                    Y[o0 + m0] = t00.to(BFloat16)
                    Y[o0 + m1] = t01.to(BFloat16)
                if g1 < self.rows:
                    Y[o1 + m0] = t10.to(BFloat16)
                    Y[o1 + m1] = t11.to(BFloat16)

    @cute.jit
    def body_tail(self, wt: Int32, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma):
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        b = wt // self.tiles
        tile = wt - b * self.tiles
        thr = tm.get_slice(lane)
        idA = thr.partition_A(cute.make_identity_tensor((MMA_ROWS_A, BF_K)))
        rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
        ntr = self.rows - MMA_ROWS_B                     # tail rows (1 at M = 9)
        smem = cutlass.utils.SmemAllocator()
        tacc = smem.allocate_tensor(Float32, cute.make_layout((ntr * self.segs * MMA_ROWS_A * 4,)), byte_alignment=16)
        for tr in cutlass.range_constexpr(ntr):          # each warp zeroes its own [16 x 4] slice
            tacc[(tr * self.segs + seg) * (MMA_ROWS_A * 4) + lane * 2 + 0] = Float32(0.0)
            tacc[(tr * self.segs + seg) * (MMA_ROWS_A * 4) + lane * 2 + 1] = Float32(0.0)
        cute.arch.barrier()
        accs = [Float32(0.0) for _ in range(8 * ntr)]    # one FP32 accumulator per (tail row, fragment element)
        for jj in cutlass.range_constexpr(self.seg_kb):  # fully unrolled, like body_pf's static K loop
            kb = seg * self.seg_kb + jj
            srcA = cute.make_tensor((Wp.iterator + ((wt * self.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
            cute.autovec_copy(srcA, rA)
            for tr in cutlass.range_constexpr(ntr):
                xbase = b * self.direct_head_stride + (MMA_ROWS_B + tr) * self.direct_width + kb * BF_K
                for h in cutlass.range_constexpr(2):
                    for j in cutlass.range_constexpr(2):
                        for i in cutlass.range_constexpr(2):
                            e = tr * 8 + h * 4 + j * 2 + i
                            co = idA[((i, j, h), 0, 0)]
                            accs[e] = accs[e] + rA[((i, j, h), 0, 0)].to(Float32) * Xp[xbase + co[1]].to(Float32)
        for tr in cutlass.range_constexpr(ntr):
            for h in cutlass.range_constexpr(2):
                for j in cutlass.range_constexpr(2):
                    for i in cutlass.range_constexpr(2):
                        co = idA[((i, j, h), 0, 0)]
                        slot = ((tr * self.segs + seg) * MMA_ROWS_A + co[0]) * 4 + lane % 4
                        tacc[slot] = tacc[slot] + accs[tr * 8 + h * 4 + j * 2 + i]
        cute.arch.barrier()
        if seg == 0:                                     # warp 0: one lane per output column, fixed-order sum
            if lane < MMA_ROWS_A:
                for tr in cutlass.range_constexpr(ntr):
                    v = Float32(0.0)
                    for s in cutlass.range_constexpr(self.segs):
                        for t in cutlass.range_constexpr(4):
                            v = v + tacc[((tr * self.segs + s) * MMA_ROWS_A + lane) * 4 + t]
                    g = MMA_ROWS_B + tr
                    if cutlass.const_expr(self.fp8_row != 0):
                        # same rounding chain as the MMA epilogue: BF16 round, then FP8 (scale 1),
                        # into the lane-packed query operand at (operand row b, column tile*16+lane)
                        pk = packed_act_index(b, tile * MMA_ROWS_A + lane)
                        Y[g * (self.batch * self.fp8_row) + pk] = v.to(BFloat16).to(Float32).to(Float8E4M3FN)
                    else:
                        o = ((g * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + g)) * self.n_out + tile * MMA_ROWS_A + lane
                        Y[o] = v.to(BFloat16)

    @cute.jit
    def body_ktail(self, tb: Int32, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor,
                   part: cute.Tensor, sem: cute.Tensor, tm: cute.TiledMma):
        """`body_tail` with the K depth split over `self.ktail` blocks per weight tile
        (Bf16GemmKT). Appended block tb = (weight tile wt) * ktail + (K slice ks) chains only
        the chunks kb in [ks * KB/ktail, (ks+1) * KB/ktail) over its segs warps — the in-block
        arithmetic, smem slots and warp-0 fixed-order seg combine are body_tail's verbatim on
        the shorter range. Warp 0's lane < 16 then stores its column's FP32 partial to `part`
        [(wt * ktail + ks) * ntr * 16 + tr * 16 + lane] and increments its per-column semaphore
        slot sem[wt * 16 + lane] (acq_rel, gpu scope — each lane releases its OWN partial, the
        AttnValuesTPHS pattern). The lane whose increment returns ktail-1 arrived last: it sums
        the ktail partials in FIXED split order (deterministic regardless of arrival), re-arms
        its semaphore slot to 0 (graph replay; `sem` is zeroed once at setup) and writes Y with
        body_tail's epilogue."""
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        wt = tb // self.ktail
        ks = tb - wt * self.ktail
        b = wt // self.tiles
        tile = wt - b * self.tiles
        thr = tm.get_slice(lane)
        idA = thr.partition_A(cute.make_identity_tensor((MMA_ROWS_A, BF_K)))
        rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
        ntr = self.rows - MMA_ROWS_B                     # tail rows (1 at M = 9)
        ks_kb = self.KB // self.ktail                    # chunks of this split block's K slice
        wseg_kb = ks_kb // self.segs                     # chunks per warp
        smem = cutlass.utils.SmemAllocator()
        tacc = smem.allocate_tensor(Float32, cute.make_layout((ntr * self.segs * MMA_ROWS_A * 4,)), byte_alignment=16)
        for tr in cutlass.range_constexpr(ntr):          # each warp zeroes its own [16 x 4] slice
            tacc[(tr * self.segs + seg) * (MMA_ROWS_A * 4) + lane * 2 + 0] = Float32(0.0)
            tacc[(tr * self.segs + seg) * (MMA_ROWS_A * 4) + lane * 2 + 1] = Float32(0.0)
        cute.arch.barrier()
        accs = [Float32(0.0) for _ in range(8 * ntr)]    # one FP32 accumulator per (tail row, fragment element)
        for jj in cutlass.range_constexpr(wseg_kb):      # fully unrolled over the slice's chunks
            kb = ks * ks_kb + seg * wseg_kb + jj
            srcA = cute.make_tensor((Wp.iterator + ((wt * self.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
            cute.autovec_copy(srcA, rA)
            for tr in cutlass.range_constexpr(ntr):
                xbase = b * self.direct_head_stride + (MMA_ROWS_B + tr) * self.direct_width + kb * BF_K
                for h in cutlass.range_constexpr(2):
                    for j in cutlass.range_constexpr(2):
                        for i in cutlass.range_constexpr(2):
                            e = tr * 8 + h * 4 + j * 2 + i
                            co = idA[((i, j, h), 0, 0)]
                            accs[e] = accs[e] + rA[((i, j, h), 0, 0)].to(Float32) * Xp[xbase + co[1]].to(Float32)
        for tr in cutlass.range_constexpr(ntr):
            for h in cutlass.range_constexpr(2):
                for j in cutlass.range_constexpr(2):
                    for i in cutlass.range_constexpr(2):
                        co = idA[((i, j, h), 0, 0)]
                        slot = ((tr * self.segs + seg) * MMA_ROWS_A + co[0]) * 4 + lane % 4
                        tacc[slot] = tacc[slot] + accs[tr * 8 + h * 4 + j * 2 + i]
        cute.arch.barrier()
        if seg == 0:                                     # warp 0: one lane per output column
            if lane < MMA_ROWS_A:
                for tr in cutlass.range_constexpr(ntr):  # fixed-order sum of this block's seg partials
                    v = Float32(0.0)
                    for s in cutlass.range_constexpr(self.segs):
                        for t in cutlass.range_constexpr(4):
                            v = v + tacc[((tr * self.segs + s) * MMA_ROWS_A + lane) * 4 + t]
                    part[(wt * self.ktail + ks) * (ntr * MMA_ROWS_A) + tr * MMA_ROWS_A + lane] = v
                old = cute.arch.atomic_add(sem.iterator + (wt * MMA_ROWS_A + lane), Int32(1), sem="acq_rel", scope="gpu")
                if old == self.ktail - 1:                # this lane arrived last: combine all K slices
                    for tr in cutlass.range_constexpr(ntr):
                        v = Float32(0.0)
                        for s in cutlass.range_constexpr(self.ktail):
                            v = v + part[(wt * self.ktail + s) * (ntr * MMA_ROWS_A) + tr * MMA_ROWS_A + lane]
                        g = MMA_ROWS_B + tr
                        if cutlass.const_expr(self.fp8_row != 0):
                            pk = packed_act_index(b, tile * MMA_ROWS_A + lane)
                            Y[g * (self.batch * self.fp8_row) + pk] = v.to(BFloat16).to(Float32).to(Float8E4M3FN)
                        else:
                            o = ((g * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + g)) * self.n_out + tile * MMA_ROWS_A + lane
                            Y[o] = v.to(BFloat16)
                    sem[wt * MMA_ROWS_A + lane] = Int32(0)       # re-arm for the next call / graph replay

    @cute.jit
    def body_tin(self, bt: Int32, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma):
        """`body_pf` with the tail rows computed IN the main-grid blocks (tin): the block index is
        the weight tile (grid_rgroups == 1, rows 0..7 on the MMA exactly as at M = 6), and each
        warp additionally FMA-accumulates the rows beyond MMA_ROWS_B against the SAME
        register-resident weight fragments it feeds the MMA — no appended blocks, no second read
        of the weight tile. Tail arithmetic, smem slots and combine order are body_tail's
        verbatim (per-warp FP32 partials over the warp's seg chunks in order, collision-free
        (row, seg, out col, lane % 4) slots, warp-0 constexpr-ordered sum), so the tail outputs
        are bit-identical to the accepted tail path and deterministic."""
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        wt = bt                                          # grid_rgroups == 1: block index IS the weight tile
        b = wt // self.tiles
        tile = wt - b * self.tiles
        thr = tm.get_slice(lane)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        m0, n0 = c00[0], c00[1]
        m1, n1 = c11[0], c11[1]
        idA = thr.partition_A(cute.make_identity_tensor((MMA_ROWS_A, BF_K)))
        ntr = self.rows - MMA_ROWS_B                     # tail rows (1 at M = 9)
        smem = cutlass.utils.SmemAllocator()
        part = None
        if cutlass.const_expr(self.segs > 1):
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
        tacc = smem.allocate_tensor(Float32, cute.make_layout((ntr * self.segs * MMA_ROWS_A * 4,)), byte_alignment=16)
        for tr in cutlass.range_constexpr(ntr):          # each warp zeroes its own [16 x 4] slice
            tacc[(tr * self.segs + seg) * (MMA_ROWS_A * 4) + lane * 2 + 0] = Float32(0.0)
            tacc[(tr * self.segs + seg) * (MMA_ROWS_A * 4) + lane * 2 + 1] = Float32(0.0)
        cute.arch.barrier()                              # zeroing vs. cross-lane accumulation below
        rAs = []
        for j in cutlass.range_constexpr(self.seg_kb):   # constant weight fragments before the PDL wait
            kb = seg * self.seg_kb + j
            rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
            srcA = cute.make_tensor((Wp.iterator + ((wt * self.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
            cute.autovec_copy(srcA, rA)
            rAs.append(rA)
        if cutlass.const_expr(PDL):
            if cutlass.const_expr(PDL_TF or self.tf):
                cute.arch.griddepcontrol_launch_dependents()     # trigger-first, see pdl_start / pdl_start_tf
            cute.arch.griddepcontrol_wait()                      # the activations below come from the producer grid
            if cutlass.const_expr(not (PDL_TF or self.tf)):
                cute.arch.griddepcontrol_launch_dependents()
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        accs = [Float32(0.0) for _ in range(8 * ntr)]    # one FP32 accumulator per (tail row, fragment element)
        for j in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + j
            mat = cute.make_tensor(Xp.iterator + b * self.direct_head_stride,
                                   cute.make_layout((MMA_ROWS_B, self.K), stride=(self.direct_width, 1)))
            srcB = thr.partition_B(cute.local_tile(mat, (MMA_ROWS_B, BF_K), (0, kb)))
            cute.autovec_copy(srcB, rB)                  # rows 0..7 all valid: self.rows > MMA_ROWS_B
            cute.gemm(tm, rC, rAs[j], rB, rC)
            for tr in cutlass.range_constexpr(ntr):
                xbase = b * self.direct_head_stride + (MMA_ROWS_B + tr) * self.direct_width + kb * BF_K
                for h in cutlass.range_constexpr(2):
                    for jj in cutlass.range_constexpr(2):
                        for i in cutlass.range_constexpr(2):
                            e = tr * 8 + h * 4 + jj * 2 + i
                            co = idA[((i, jj, h), 0, 0)]
                            accs[e] = accs[e] + rAs[j][((i, jj, h), 0, 0)].to(Float32) * Xp[xbase + co[1]].to(Float32)
        t00 = rC[((0, 0), 0, 0)]
        t10 = rC[((1, 0), 0, 0)]
        t01 = rC[((0, 1), 0, 0)]
        t11 = rC[((1, 1), 0, 0)]
        if cutlass.const_expr(self.segs > 1):
            base = (seg * WARP + lane) * 4
            part[base + 0] = t00
            part[base + 1] = t10
            part[base + 2] = t01
            part[base + 3] = t11
        for tr in cutlass.range_constexpr(ntr):
            for h in cutlass.range_constexpr(2):
                for jj in cutlass.range_constexpr(2):
                    for i in cutlass.range_constexpr(2):
                        co = idA[((i, jj, h), 0, 0)]
                        slot = ((tr * self.segs + seg) * MMA_ROWS_A + co[0]) * 4 + lane % 4
                        tacc[slot] = tacc[slot] + accs[tr * 8 + h * 4 + jj * 2 + i]
        cute.arch.barrier()                              # one barrier covers the MMA seg partials and the tail partials
        if seg == 0:                                     # only warp 0 combines and writes; the others are done
            if cutlass.const_expr(self.segs > 1):
                t00 = Float32(0.0)
                t10 = Float32(0.0)
                t01 = Float32(0.0)
                t11 = Float32(0.0)
                for s in cutlass.range_constexpr(self.segs):
                    t00 = t00 + part[(s * WARP + lane) * 4 + 0]
                    t10 = t10 + part[(s * WARP + lane) * 4 + 1]
                    t01 = t01 + part[(s * WARP + lane) * 4 + 2]
                    t11 = t11 + part[(s * WARP + lane) * 4 + 3]
            if cutlass.const_expr(self.fp8_row != 0):
                pk0 = packed_act_index(b, tile * MMA_ROWS_A + m0)
                pk1 = packed_act_index(b, tile * MMA_ROWS_A + m1)
                Y[n0 * (self.batch * self.fp8_row) + pk0] = t00.to(BFloat16).to(Float32).to(Float8E4M3FN)
                Y[n0 * (self.batch * self.fp8_row) + pk1] = t01.to(BFloat16).to(Float32).to(Float8E4M3FN)
                Y[n1 * (self.batch * self.fp8_row) + pk0] = t10.to(BFloat16).to(Float32).to(Float8E4M3FN)
                Y[n1 * (self.batch * self.fp8_row) + pk1] = t11.to(BFloat16).to(Float32).to(Float8E4M3FN)
            else:
                o0 = ((n0 * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + n0)) * self.n_out + tile * MMA_ROWS_A
                o1 = ((n1 * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + n1)) * self.n_out + tile * MMA_ROWS_A
                Y[o0 + m0] = t00.to(BFloat16)
                Y[o0 + m1] = t01.to(BFloat16)
                Y[o1 + m0] = t10.to(BFloat16)
                Y[o1 + m1] = t11.to(BFloat16)
            if lane < MMA_ROWS_A:                        # tail rows: one lane per output column, fixed-order sum
                for tr in cutlass.range_constexpr(ntr):
                    v = Float32(0.0)
                    for s in cutlass.range_constexpr(self.segs):
                        for t in cutlass.range_constexpr(4):
                            v = v + tacc[((tr * self.segs + s) * MMA_ROWS_A + lane) * 4 + t]
                    g = MMA_ROWS_B + tr
                    if cutlass.const_expr(self.fp8_row != 0):
                        pk = packed_act_index(b, tile * MMA_ROWS_A + lane)
                        Y[g * (self.batch * self.fp8_row) + pk] = v.to(BFloat16).to(Float32).to(Float8E4M3FN)
                    else:
                        o = ((g * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + g)) * self.n_out + tile * MMA_ROWS_A + lane
                        Y[o] = v.to(BFloat16)

    @cute.jit
    def _fused_epilogue(self, lane: Int32, seg: Int32, b: Int32, tile: Int32, rCs, Y: cute.Tensor,
                        m0: Int32, n0: Int32, m1: Int32, n1: Int32):
        """Combine and write every row group's accumulators (rgfuse). The seg partials buffer is
        widened to rgroups slots; one barrier covers all groups."""
        if cutlass.const_expr(self.segs > 1):
            smem = cutlass.utils.SmemAllocator()
            part = smem.allocate_tensor(Float32, cute.make_layout((self.rgroups * self.segs * WARP * 4,)),
                                        byte_alignment=16)
            for rg in cutlass.range_constexpr(self.rgroups):
                base = ((rg * self.segs + seg) * WARP + lane) * 4
                part[base + 0] = rCs[rg][((0, 0), 0, 0)]
                part[base + 1] = rCs[rg][((1, 0), 0, 0)]
                part[base + 2] = rCs[rg][((0, 1), 0, 0)]
                part[base + 3] = rCs[rg][((1, 1), 0, 0)]
            cute.arch.barrier()
        if seg == 0:                                    # only warp 0 combines and writes; the others are done
            for rg in cutlass.range_constexpr(self.rgroups):
                t00 = rCs[rg][((0, 0), 0, 0)]
                t10 = rCs[rg][((1, 0), 0, 0)]
                t01 = rCs[rg][((0, 1), 0, 0)]
                t11 = rCs[rg][((1, 1), 0, 0)]
                if cutlass.const_expr(self.segs > 1):
                    t00 = Float32(0.0)
                    t10 = Float32(0.0)
                    t01 = Float32(0.0)
                    t11 = Float32(0.0)
                    for s in cutlass.range_constexpr(self.segs):
                        t00 = t00 + part[((rg * self.segs + s) * WARP + lane) * 4 + 0]
                        t10 = t10 + part[((rg * self.segs + s) * WARP + lane) * 4 + 1]
                        t01 = t01 + part[((rg * self.segs + s) * WARP + lane) * 4 + 2]
                        t11 = t11 + part[((rg * self.segs + s) * WARP + lane) * 4 + 3]
                g0 = rg * MMA_ROWS_B + n0               # global M row of this accumulator's two columns
                g1 = rg * MMA_ROWS_B + n1
                if cutlass.const_expr(self.fp8_row != 0):
                    pk0 = packed_act_index(b, tile * MMA_ROWS_A + m0)
                    pk1 = packed_act_index(b, tile * MMA_ROWS_A + m1)
                    if g0 < self.rows:
                        Y[g0 * (self.batch * self.fp8_row) + pk0] = t00.to(BFloat16).to(Float32).to(Float8E4M3FN)
                        Y[g0 * (self.batch * self.fp8_row) + pk1] = t01.to(BFloat16).to(Float32).to(Float8E4M3FN)
                    if g1 < self.rows:
                        Y[g1 * (self.batch * self.fp8_row) + pk0] = t10.to(BFloat16).to(Float32).to(Float8E4M3FN)
                        Y[g1 * (self.batch * self.fp8_row) + pk1] = t11.to(BFloat16).to(Float32).to(Float8E4M3FN)
                else:
                    o0 = ((g0 * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + g0)) * self.n_out + tile * MMA_ROWS_A
                    o1 = ((g1 * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + g1)) * self.n_out + tile * MMA_ROWS_A
                    if g0 < self.rows:
                        Y[o0 + m0] = t00.to(BFloat16)
                        Y[o0 + m1] = t01.to(BFloat16)
                    if g1 < self.rows:
                        Y[o1 + m0] = t10.to(BFloat16)
                        Y[o1 + m1] = t11.to(BFloat16)

    @cute.jit
    def body_fused(self, wt: Int32, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma):
        """`body` with ALL row groups owned by this block (rgfuse): each weight fragment is loaded
        ONCE and multiplied into rgroups accumulators. The block index IS the weight tile index
        (self.blocks excludes rgroups). Direct activation path only."""
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        b = wt // self.tiles
        tile = wt - b * self.tiles
        thr = tm.get_slice(lane)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        m0, n0 = c00[0], c00[1]
        m1, n1 = c11[0], c11[1]
        rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
        rCs = []
        for rg in cutlass.range_constexpr(self.rgroups):
            rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
            rC.fill(0.0)
            rCs.append(rC)
        for j in cutlass.range(self.seg_kb):
            kb = seg * self.seg_kb + j
            srcA = cute.make_tensor((Wp.iterator + ((wt * self.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
            cute.autovec_copy(srcA, rA)
            for rg in cutlass.range_constexpr(self.rgroups):
                mat = cute.make_tensor(Xp.iterator + b * self.direct_head_stride
                                       + rg * (MMA_ROWS_B * self.direct_width),
                                       cute.make_layout((MMA_ROWS_B, self.K), stride=(self.direct_width, 1)))
                srcB = thr.partition_B(cute.local_tile(mat, (MMA_ROWS_B, BF_K), (0, kb)))
                if rg * MMA_ROWS_B + lane // 4 < self.rows:
                    cute.autovec_copy(srcB, rB)
                else:
                    rB.fill(0.0)
                cute.gemm(tm, rCs[rg], rA, rB, rCs[rg])
        self._fused_epilogue(lane, seg, b, tile, rCs, Y, m0, n0, m1, n1)

    @cute.jit
    def body_pf_fused(self, wt: Int32, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma):
        """`body_pf` (weight fragments before the PDL wait) with all row groups owned by this
        block (rgfuse): the rAs are loaded once and re-used by every row group's MMA chain."""
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        b = wt // self.tiles
        tile = wt - b * self.tiles
        thr = tm.get_slice(lane)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        m0, n0 = c00[0], c00[1]
        m1, n1 = c11[0], c11[1]
        rAs = []
        for j in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + j
            rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
            srcA = cute.make_tensor((Wp.iterator + ((wt * self.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
            cute.autovec_copy(srcA, rA)
            rAs.append(rA)
        if cutlass.const_expr(PDL):
            if cutlass.const_expr(PDL_TF or self.tf):
                cute.arch.griddepcontrol_launch_dependents()     # trigger-first, see pdl_start / pdl_start_tf
            cute.arch.griddepcontrol_wait()                      # the activations below come from the producer grid
            if cutlass.const_expr(not (PDL_TF or self.tf)):
                cute.arch.griddepcontrol_launch_dependents()
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
        rCs = []
        for rg in cutlass.range_constexpr(self.rgroups):
            rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
            rC.fill(0.0)
            rCs.append(rC)
        for j in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + j
            for rg in cutlass.range_constexpr(self.rgroups):
                mat = cute.make_tensor(Xp.iterator + b * self.direct_head_stride
                                       + rg * (MMA_ROWS_B * self.direct_width),
                                       cute.make_layout((MMA_ROWS_B, self.K), stride=(self.direct_width, 1)))
                srcB = thr.partition_B(cute.local_tile(mat, (MMA_ROWS_B, BF_K), (0, kb)))
                if rg * MMA_ROWS_B + lane // 4 < self.rows:
                    cute.autovec_copy(srcB, rB)
                else:
                    rB.fill(0.0)
                cute.gemm(tm, rCs[rg], rAs[j], rB, rCs[rg])
        self._fused_epilogue(lane, seg, b, tile, rCs, Y, m0, n0, m1, n1)


class Bf16GemmKT(Bf16Gemm):
    """Bf16Gemm with the K-SPLIT appended tail (ktail > 1, see __init__): the main grid is the
    single-row-group shape and ktail blocks per weight tile each GEMV a disjoint K slice of the
    tail rows, combined through a global partials scratch + per-output-column split-K semaphore
    (body_ktail). Separate class because the partials and semaphore are call arguments:
        __call__(Wp, Xp, Y, part, sem, stream)
    part: Float32 [batch * tiles * ktail * ntr * MMA_ROWS_A]; sem: Int32 [batch * tiles *
    MMA_ROWS_A], zero-initialized at setup — every launch leaves it at zero (the winner lane
    re-arms its slot)."""

    @cute.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor,
                 part: cute.Tensor, sem: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(Wp, Xp, Y, part, sem, tm).launch(grid=[self.blocks, 1, 1], block=[WARP * self.segs, 1, 1],
                                                     stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor,
               part: cute.Tensor, sem: cute.Tensor, tm: cute.TiledMma):
        bt, _, _ = cute.arch.block_idx()
        if bt >= self.main_blocks:                       # appended K-split tail-row GEMV blocks
            pdl_start_tf(self.tf)
            self.body_ktail(bt - self.main_blocks, Wp, Xp, Y, part, sem, tm)
        elif cutlass.const_expr(PDL and PDL_GEMM_PF):
            self.body_pf(bt, Wp, Xp, Y, tm)
        else:
            pdl_start_tf(self.tf)
            self.body(bt, Wp, Xp, Y, tm)


class PackHeadsBf16:
    """x BF16 [rows * width] holding [heads, per_head] per row; columns [0, K) of every head -> lane-packed BF16
    B operands xp[h][packed_bf16(row, k)] with 8 operand rows (rows >= `rows` are zeros)."""

    def __init__(self, rows: int, heads: int, per_head: int, K: int, width: int):
        assert K % WARP == 0 and K <= 1024 and K % BF_K == 0
        self.rows, self.heads, self.per_head, self.K, self.width = rows, heads, per_head, K, width
        self.out_packed = K // BF_K * WARP * 4

    @cute.jit
    def __call__(self, x: cute.Tensor, xp: cute.Tensor, stream):
        self.kernel(x, xp).launch(grid=[MMA_ROWS_B * self.heads, 1, 1], block=[self.K, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, x: cute.Tensor, xp: cute.Tensor):
        pdl_start()
        n, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        r = bidx // self.heads
        h = bidx - r * self.heads
        real = r < self.rows
        val = x[(r if real else 0) * self.width + h * self.per_head + n]
        xp[h * self.out_packed + packed_bf16_index(r, n)] = val if real else BFloat16(0.0)


class FusedQkvWk:
    """linear_qkv (block-FP8, blocks [0, tiles)) and gemm_wk (BF16, the following blocks): both consume only
    quant_pre's outputs. Same block size -> the two kernels must use the same number of segments."""

    def __init__(self, lin: BlockFp8Linear, gem: Bf16Gemm):
        assert lin.segs == gem.segs
        self.lin, self.gem = lin, gem

    @cute.jit
    def __call__(self, Wp: cute.Tensor, swt: cute.Tensor, Xp: cute.Tensor, xs: cute.Tensor, Y: cute.Tensor,
                 Wb: cute.Tensor, Xb: cute.Tensor, Yb: cute.Tensor, stream):
        tm8 = cute.make_tiled_mma(_fp8_mma_op())
        tmb = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(Wp, swt, Xp, xs, Y, Wb, Xb, Yb, tm8, tmb).launch(
            grid=[self.lin.tiles + self.gem.blocks, 1, 1], block=[WARP * self.lin.segs, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, Wp: cute.Tensor, swt: cute.Tensor, Xp: cute.Tensor, xs: cute.Tensor, Y: cute.Tensor,
               Wb: cute.Tensor, Xb: cute.Tensor, Yb: cute.Tensor, tm8: cute.TiledMma, tmb: cute.TiledMma):
        pdl_start()
        bidx, _, _ = cute.arch.block_idx()
        if bidx < self.lin.tiles:
            self.lin.body(bidx, Wp, swt, Xp, xs, Y, tm8)
        else:
            self.gem.body(bidx - self.lin.tiles, Wb, Xb, Yb, tmb)


class FusedIndexKc:
    """index_query_key (SIMT, 128-thread blocks [0, M * (heads + 1))) and gemm_kc (BF16 MMA, 4 segments = 128 threads,
    the following blocks): both consume only linear_q2's output (and kg)."""

    def __init__(self, iqk: IndexQueryKey, gem: Bf16Gemm):
        assert WARP * gem.segs == 128
        self.iqk, self.gem = iqk, gem
        self.n_iqk = iqk.M * (iqk.heads + 1)

    @cute.jit
    def __call__(self, v: cute.Tensor, kg: cute.Tensor, lw: cute.Tensor, lb: cute.Tensor, cos_sin: cute.Tensor,
                 pos: cute.Tensor, fp8_max: cute.Tensor, iq8: cute.Tensor, gates: cute.Tensor, ix8: cute.Tensor,
                 ixf: cute.Tensor, Wb: cute.Tensor, Yb: cute.Tensor, stream):
        tmb = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(v, kg, lw, lb, cos_sin, pos, fp8_max, iq8, gates, ix8, ixf, Wb, Yb, tmb).launch(
            grid=[self.n_iqk + self.gem.blocks, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, v: cute.Tensor, kg: cute.Tensor, lw: cute.Tensor, lb: cute.Tensor, cos_sin: cute.Tensor,
               pos: cute.Tensor, fp8_max: cute.Tensor, iq8: cute.Tensor, gates: cute.Tensor, ix8: cute.Tensor,
               ixf: cute.Tensor, Wb: cute.Tensor, Yb: cute.Tensor, tmb: cute.TiledMma):
        pdl_start()
        bidx, _, _ = cute.arch.block_idx()
        if bidx < self.n_iqk:
            self.iqk.body(bidx, v, kg, lw, lb, cos_sin, pos, fp8_max, iq8, gates, ix8, ixf)
        else:
            self.gem.body(bidx - self.n_iqk, Wb, v, Yb, tmb)


class FusedMlaForced:
    """1K: mla_query and the forced selection in one launch of 128-thread blocks (neither synchronizes)."""

    def __init__(self, mla: MlaQuery, forced: ForcedSelection):
        self.mla, self.forced = mla, forced
        self.n_mla = (mla.M * mla.H * mla.row + 127) // 128
        self.n_forced = (forced.M * forced.topk + 127) // 128

    @cute.jit
    def __call__(self, absorbed: cute.Tensor, v: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, q8: cute.Tensor,
                 sel: cute.Tensor, stream):
        self.kernel(absorbed, v, cos_sin, pos, q8, sel).launch(grid=[self.n_mla + self.n_forced, 1, 1], block=[128, 1, 1],
                                                                stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, absorbed: cute.Tensor, v: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, q8: cute.Tensor,
               sel: cute.Tensor):
        pdl_start()
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if bidx < self.n_mla:
            flat = bidx * 128 + t
            if flat < self.mla.M * self.mla.H * self.mla.row:
                self.mla.body(flat, absorbed, v, cos_sin, pos, q8)
        else:
            i = (bidx - self.n_mla) * 128 + t
            if i < self.forced.M * self.forced.topk:
                self.forced.body(i, pos, sel)


class FusedMlaScores:
    """10K: mla_query (one warp per 32 output bytes, blocks [0, n_mla)) and index_scores (the following blocks) in one
    launch; index_scores must run with one segment (32-thread blocks)."""

    def __init__(self, mla: MlaQuery, scores: IndexScores):
        assert scores.segs == 1 and (mla.M * mla.H * mla.row) % WARP == 0
        self.mla, self.scores = mla, scores
        self.n_mla = mla.M * mla.H * mla.row // WARP

    @cute.jit
    def __call__(self, absorbed: cute.Tensor, v: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, q8: cute.Tensor,
                 iq8p: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor, S: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(absorbed, v, cos_sin, pos, q8, iq8p, gates, ix32, ixf, S, tm).launch(
            grid=[self.n_mla + self.scores.M * self.scores.tiles, 1, 1], block=[WARP, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, absorbed: cute.Tensor, v: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, q8: cute.Tensor,
               iq8p: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor, S: cute.Tensor, tm: cute.TiledMma):
        pdl_start()
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if bidx < self.n_mla:
            self.mla.body(bidx * WARP + t, absorbed, v, cos_sin, pos, q8)
        else:
            self.scores.body(bidx - self.n_mla, iq8p, gates, ix32, ixf, pos, S, tm)


class FusedIndexKcMla:
    """index_query_key + the w_kc GEMM writing the attention query's absorbed columns as FP8 directly (no `absorbed`
    tensor, no mla_query launch) + the query's rotary columns + (when the selection is forced) the forced selection.
    128-thread blocks; roles by block index: [index query/key | kc tiles | rope | forced selection]."""

    def __init__(self, iqk: IndexQueryKey, gem: Bf16Gemm, mla: MlaQuery, forced=None):
        assert WARP * gem.segs == 128 and gem.fp8_row == mla.row and gem.batch == mla.H
        self.iqk, self.gem, self.mla, self.forced = iqk, gem, mla, forced
        self.n_iqk = iqk.M * (iqk.heads + 1)
        self.n_kc = gem.blocks
        self.rope_threads = mla.M * mla.H * mla.rope
        self.n_rope = (self.rope_threads + 127) // 128
        self.forced_threads = forced.M * forced.topk if forced is not None else 0
        self.n_forced = (self.forced_threads + 127) // 128

    @cute.jit
    def __call__(self, v: cute.Tensor, kg: cute.Tensor, lw: cute.Tensor, lb: cute.Tensor, cos_sin: cute.Tensor,
                 pos: cute.Tensor, fp8_max: cute.Tensor, iq8: cute.Tensor, gates: cute.Tensor, ix8: cute.Tensor,
                 ixf: cute.Tensor, Wb: cute.Tensor, mq8: cute.Tensor, sel: cute.Tensor, stream):
        tmb = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(v, kg, lw, lb, cos_sin, pos, fp8_max, iq8, gates, ix8, ixf, Wb, mq8, sel, tmb).launch(
            grid=[self.n_iqk + self.n_kc + self.n_rope + self.n_forced, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, v: cute.Tensor, kg: cute.Tensor, lw: cute.Tensor, lb: cute.Tensor, cos_sin: cute.Tensor,
               pos: cute.Tensor, fp8_max: cute.Tensor, iq8: cute.Tensor, gates: cute.Tensor, ix8: cute.Tensor,
               ixf: cute.Tensor, Wb: cute.Tensor, mq8: cute.Tensor, sel: cute.Tensor, tmb: cute.TiledMma):
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if bidx < self.n_iqk:
            pdl_start()
            self.iqk.body(bidx, v, kg, lw, lb, cos_sin, pos, fp8_max, iq8, gates, ix8, ixf)
        else:
            if bidx < self.n_iqk + self.n_kc:
                if cutlass.const_expr(PDL and PDL_GEMM_PF):
                    self.gem.body_pf(bidx - self.n_iqk, Wb, v, mq8, tmb)
                else:
                    pdl_start()
                    self.gem.body(bidx - self.n_iqk, Wb, v, mq8, tmb)
            else:
                pdl_start()
                if bidx < self.n_iqk + self.n_kc + self.n_rope:
                    flat = (bidx - self.n_iqk - self.n_kc) * 128 + t
                    if flat < self.rope_threads:
                        self.mla.rope_body(flat, v, cos_sin, pos, mq8)
                else:
                    if cutlass.const_expr(self.forced is not None):
                        i = (bidx - self.n_iqk - self.n_kc - self.n_rope) * 128 + t
                        if i < self.forced_threads:
                            self.forced.body(i, pos, sel)


class FusedNormsWk:

    def __init__(self, ln: LatentNorms2, gem: Bf16Gemm):
        assert gem.segs * WARP == ln.BLOCK and gem.direct_width == 0
        self.ln, self.gem = ln, gem
        self.n_ln = 2 * ln.M

    @cute.jit
    def __call__(self, u: cute.Tensor, nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, q8: cute.Tensor,
                 qs: cute.Tensor, kv8: cute.Tensor, Wb: cute.Tensor, Xb: cute.Tensor, Yb: cute.Tensor, stream):
        tmb = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(u, nw, cos_sin, pos, q8, qs, kv8, Wb, Xb, Yb, tmb).launch(
            grid=[self.n_ln + self.gem.blocks, 1, 1], block=[self.ln.BLOCK, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, u: cute.Tensor, nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, q8: cute.Tensor,
               qs: cute.Tensor, kv8: cute.Tensor, Wb: cute.Tensor, Xb: cute.Tensor, Yb: cute.Tensor, tmb: cute.TiledMma):
        bidx, _, _ = cute.arch.block_idx()
        if bidx < self.n_ln:
            pdl_start()                                          # the norms read the qkv linear's `u`: wait
            self.ln.body(bidx, u, nw, cos_sin, pos, q8, qs, kv8)
        else:
            if cutlass.const_expr(PDL and PDL_WK_NOWAIT):
                cute.arch.griddepcontrol_launch_dependents()
            else:
                pdl_start()
            self.gem.body(bidx - self.n_ln, Wb, Xb, Yb, tmb)


class VcQuant:
    """Value projection + the o_proj activation quantizer in ONE launch: one 1024-thread block per (head h, 128-column
    group g) of the o_proj input (o_in column = h * v_dim + n): 8 tiles of 16 output columns x `segs` = 4 K segments.
    Epilogue = GroupQuant's arithmetic on the BF16-rounded outputs: per row the group amax over the 8 tiles (shuffles
    inside the tile warp, shared memory across tiles, one barrier), pow2 scale, FP8 written lane-packed for the o_proj
    MMA (rows >= M not written). Wp: lane-packed w_vc [H, v_dim, kv_lora] (pack_w_vc); Xp: compp [H][packed(row, c)]."""

    TILES = 8

    def __init__(self, rows: int, H: int, v_dim: int, K: int, segs: int = 4):
        assert rows <= MMA_ROWS_B and v_dim % 128 == 0 and K % (BF_K * segs) == 0 and self.TILES * segs == 32
        self.rows, self.H, self.v_dim, self.K, self.segs = rows, H, v_dim, K, segs
        self.o_in, self.groups = H * v_dim, v_dim // 128
        self.tiles_per_head, self.KB = v_dim // MMA_ROWS_A, K // BF_K
        self.seg_kb = self.KB // segs

    @cute.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, q: cute.Tensor, sc: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(Wp, Xp, q, sc, tm).launch(grid=[self.H * self.groups, 1, 1], block=[WARP * self.TILES * self.segs, 1, 1],
                                              stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, Wp: cute.Tensor, Xp: cute.Tensor, q: cute.Tensor, sc: cute.Tensor, tm: cute.TiledMma):
        pdl_start()
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        part = smem.allocate_tensor(Float32, cute.make_layout((self.TILES * self.segs * WARP * 4,)), byte_alignment=16)
        amax_buf = smem.allocate_tensor(Float32, cute.make_layout((self.TILES * MMA_ROWS_B,)), byte_alignment=16)
        h = bidx // self.groups
        g = bidx - h * self.groups
        tl = warp // self.segs                          # tile within the group (16 output columns)
        seg = warp - tl * self.segs
        bt = h * self.tiles_per_head + g * self.TILES + tl      # global weight tile
        thr = tm.get_slice(lane)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        m0, n0 = c00[0], c00[1]
        m1, n1 = c11[0], c11[1]
        rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        for j in cutlass.range(self.seg_kb):
            kb = seg * self.seg_kb + j
            srcA = cute.make_tensor((Wp.iterator + ((bt * self.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
            srcB = cute.make_tensor((Xp.iterator + ((h * self.KB + kb) * WARP + lane) * 4).align(8), cute.make_layout(((2, 2), 1, 1)))
            cute.autovec_copy(srcA, rA)
            cute.autovec_copy(srcB, rB)
            cute.gemm(tm, rC, rA, rB, rC)
        base = ((tl * self.segs + seg) * WARP + lane) * 4
        part[base + 0] = rC[((0, 0), 0, 0)]
        part[base + 1] = rC[((1, 0), 0, 0)]
        part[base + 2] = rC[((0, 1), 0, 0)]
        part[base + 3] = rC[((1, 1), 0, 0)]
        cute.arch.barrier()
        # segment 0 of every tile: combine the K segments, round to BF16, tile amax per activation row
        y00 = Float32(0.0)
        y10 = Float32(0.0)
        y01 = Float32(0.0)
        y11 = Float32(0.0)
        if seg == 0:
            for sg in cutlass.range_constexpr(self.segs):
                b2 = ((tl * self.segs + sg) * WARP + lane) * 4
                y00 = y00 + part[b2 + 0]
                y10 = y10 + part[b2 + 1]
                y01 = y01 + part[b2 + 2]
                y11 = y11 + part[b2 + 3]
            y00 = y00.to(BFloat16).to(Float32)
            y10 = y10.to(BFloat16).to(Float32)
            y01 = y01.to(BFloat16).to(Float32)
            y11 = y11.to(BFloat16).to(Float32)
            # rows n0 (y00, y01) and n1 (y10, y11): max over this lane's 2 columns, then over the 8 lanes with the same
            # activation rows (lane ^ 4, ^ 8, ^ 16)
            a0 = cute.math.max(cute.math.absf(y00), cute.math.absf(y01))
            a1 = cute.math.max(cute.math.absf(y10), cute.math.absf(y11))
            for off in cutlass.range_constexpr(3):
                a0 = cute.math.max(a0, cute.arch.shuffle_sync_bfly(a0, offset=4 << off, mask=-1, mask_and_clamp=31))
                a1 = cute.math.max(a1, cute.arch.shuffle_sync_bfly(a1, offset=4 << off, mask=-1, mask_and_clamp=31))
            if lane < 4:
                amax_buf[tl * MMA_ROWS_B + n0] = a0
                amax_buf[tl * MMA_ROWS_B + n1] = a1
        cute.arch.barrier()
        if seg == 0:
            g0 = Float32(0.0)
            g1 = Float32(0.0)
            for t2 in cutlass.range_constexpr(self.TILES):
                g0 = cute.math.max(g0, amax_buf[t2 * MMA_ROWS_B + n0])
                g1 = cute.math.max(g1, amax_buf[t2 * MMA_ROWS_B + n1])
            g0 = g0 if g0 > Float32(1e-10) else Float32(1e-10)
            g1 = g1 if g1 > Float32(1e-10) else Float32(1e-10)
            e0 = pow2_scale_exp(g0)
            e1 = pow2_scale_exp(g1)
            inv0 = ((254 - e0) << 23).bitcast(Float32)
            inv1 = ((254 - e1) << 23).bitcast(Float32)
            col0 = h * self.v_dim + g * 128 + tl * MMA_ROWS_A + m0
            col1 = h * self.v_dim + g * 128 + tl * MMA_ROWS_A + m1
            if n0 < self.rows:
                q[packed_act_index(n0, col0)] = (y00 * inv0).to(Float8E4M3FN)
                q[packed_act_index(n0, col1)] = (y01 * inv0).to(Float8E4M3FN)
                if (tl == 0) & (lane < 4):
                    sc[n0 * (self.o_in // 128) + h * self.groups + g] = (e0 << 23).bitcast(Float32)
            if n1 < self.rows:
                q[packed_act_index(n1, col0)] = (y10 * inv1).to(Float8E4M3FN)
                q[packed_act_index(n1, col1)] = (y11 * inv1).to(Float8E4M3FN)
                if (tl == 0) & (lane < 4):
                    sc[n1 * (self.o_in // 128) + h * self.groups + g] = (e1 << 23).bitcast(Float32)


class VcQuantLast(Bf16Gemm):
    """    After warp 0 has written its BF16 tile of Y (o_in column = h * v_dim + n; group gi = that column // 128, 8 tiles),
    its lanes fence (release), sync, and lane 0 increments ctr[gi] (acq_rel, gpu scope). The block whose increment
    returns 7 is the last of its group: it fences (acquire), reads the group's 128 columns of every row back with
    L2-strong (ld.relaxed.gpu) 32-bit loads, and applies GroupQuant4's arithmetic per row (lane l owns columns 4l..4l+3,
    amax = one warp reduction, pow2 scale, FP8 lane-packed for the o_proj MMA, scale to sc) -- bit-equal to GroupQuant by
    construction. The last block then resets ctr[h] to 0 for the next launch (graph replay). ctr is plan scratch,
    zeroed once at setup; every launch leaves it at zero. Y32 is Y viewed as Int32 words (two BF16 each).
    """

    TPG = 128 // MMA_ROWS_A                                       # tiles per 128-column group

    def __init__(self, rows: int, H: int, v_dim: int, K: int, segs: int, fences: bool = True):
        super().__init__(rows, H, v_dim, K, segs, True)
        assert v_dim % 128 == 0
        self.groups = v_dim // 128                                # 128-column groups per head
        self.G = H * self.groups                                  # groups per row (= counters)
        # fences = explicit fence.acq_rel.gpu on both sides of the counter; without them the release relies on the warp
        # barrier + the acq_rel atomic (cumulativity), the acquire on the atomic + a warp barrier before the strong loads
        self.fences = fences

    @cute.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, Y32: cute.Tensor, q: cute.Tensor, sc: cute.Tensor,
                 ctr: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(Wp, Xp, Y, Y32, q, sc, ctr, tm).launch(grid=[self.batch * self.tiles, 1, 1], block=[WARP * self.segs, 1, 1],
                                                          stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, Y32: cute.Tensor, q: cute.Tensor, sc: cute.Tensor,
               ctr: cute.Tensor, tm: cute.TiledMma):
        pdl_start()
        bt, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        self.body(bt, Wp, Xp, Y, tm)                              # warp 0 writes the BF16 tile; the other warps are done
        if warp == 0:
            h = bt // self.tiles
            gi = h * self.groups + (bt - h * self.tiles) // self.TPG          # (head, group) counter of this tile
            if cutlass.const_expr(self.fences):
                cute.arch.fence_acq_rel_gpu()                     # release: this lane's Y stores
            cute.arch.sync_warp()
            old = Int32(0)
            if lane == 0:
                old = cute.arch.atomic_add(ctr.iterator + gi, Int32(1), sem="acq_rel", scope="gpu")
            old = cute.arch.shuffle_sync(old, 0)
            if old == self.TPG - 1:                               # last block of the group: its 8 tiles are all in L2
                if cutlass.const_expr(self.fences):
                    cute.arch.fence_acq_rel_gpu()                 # acquire
                else:
                    cute.arch.sync_warp()                         # order the lanes' loads after lane 0's acquire
                col = gi * 128 + lane * 4                         # o_in column of this lane's 4 elements
                ws = []
                for r in cutlass.range_constexpr(self.rows):     # all loads first (independent L2 round trips)
                    wa = (r * (self.batch * self.n_out) + col) >> 1
                    ws.append(cute.arch.load(Y32.iterator + wa, Int32, sem="relaxed", scope="gpu"))
                    ws.append(cute.arch.load(Y32.iterator + wa + 1, Int32, sem="relaxed", scope="gpu"))
                for r in cutlass.range_constexpr(self.rows):
                    w0 = ws[2 * r]
                    w1 = ws[2 * r + 1]
                    v0 = (w0 << 16).bitcast(Float32)              # BF16 -> FP32 is the 16-bit left shift (exact)
                    v1 = ((w0 >> 16) << 16).bitcast(Float32)     # high half: low 16 bits cleared
                    v2 = (w1 << 16).bitcast(Float32)
                    v3 = ((w1 >> 16) << 16).bitcast(Float32)
                    a = cute.math.max(cute.math.max(cute.math.absf(v0), cute.math.absf(v1)),
                                      cute.math.max(cute.math.absf(v2), cute.math.absf(v3)))
                    amax = cute.arch.warp_redux_sync(a, "fmax")
                    amax = amax if amax > Float32(1e-10) else Float32(1e-10)
                    e = pow2_scale_exp(amax)
                    inv = ((254 - e) << 23).bitcast(Float32)
                    base = packed_act_index(r, col)               # col % 4 == 0: the four bytes are consecutive
                    q[base + 0] = (v0 * inv).to(Float8E4M3FN)
                    q[base + 1] = (v1 * inv).to(Float8E4M3FN)
                    q[base + 2] = (v2 * inv).to(Float8E4M3FN)
                    q[base + 3] = (v3 * inv).to(Float8E4M3FN)
                    if lane == 0:
                        sc[r * self.G + gi] = (e << 23).bitcast(Float32)
                if lane == 0:
                    cute.arch.store(ctr.iterator + gi, Int32(0), sem="release", scope="gpu")  # ready for the next launch


import cutlass.utils as _utils
import cutlass.utils.blackwell_helpers as _sm100
from cutlass.cute import experimental as _cx
from cutlass.cute.nvgpu import tcgen05 as _tc


class Bf16GemmU:
    """Y[m, b, n] = sum_k X[m, b, k] * W[b, n, k], FP32 accumulate in TMEM, one tcgen05 pass
    over W. batch = the TGV kernel's L dimension (grid z; one CTA works one (M-tile, L)):
    batch 1 is the plain linear (qkv/q2/o), batch H is the per-head gemm_vc, whose activation
    is row-major [rows, batch, K] and whose output is row-major [rows, batch, n_out]."""

    def __init__(self, rows: int, n_out: int, K: int, stages: int = 8, cta_m: int = 64, cta_k: int = 128,
                 batch: int = 1, nscale: bool = False, pc: int = -1, ksplit: int = 1,
                 rfold: bool = False, eps: float = 0.0, rsm: bool = False, ln2f: bool = False, cache_rows: int = 0,
                 input_pf: bool = False, rsm_vec: bool = False, q2_ea: bool = False, rsm_mma: bool = False,
                 rsm_ilp: bool = False, rsm_w3: bool = False):
        assert n_out % cta_m == 0 and K % cta_k == 0 and rows <= 256
        self.rsm_vec = bool(rsm_vec)
        assert not self.rsm_vec or rsm, 'rsm_vec is the vectorized form of rsm'
        self.rsm_mma = bool(rsm_mma)
        self.rsm_ilp = bool(rsm_ilp)
        assert not self.rsm_ilp or rsm_mma
        self.rsm_w3 = bool(rsm_w3)
        assert not self.rsm_w3 or (rsm and not self.rsm_mma and not self.rsm_vec)
        if self.rsm_w3:
            _ctan = 8 * ((rows + 7) // 8)
            assert 32 % _ctan == 0 and (cta_k // 8) % (32 // _ctan) == 0
        assert not self.rsm_mma or (rsm and not self.rsm_vec), 'rsm_mma is the MMA-warp form of rsm'
        if self.rsm_mma:
            _ctan = 8 * ((rows + 7) // 8)                        # = self.cta_n, assigned below
            assert 32 % _ctan == 0 and (cta_k // 8) % (32 // _ctan) == 0
        self.q2_ea = int(q2_ea)
        assert self.q2_ea in (0, 1, 2)
        self.ln2f = bool(ln2f)
        self.ln2_q, self.ln2_kv, self.ln2_rope, self.ln2_kv_row = 2048, 512, 64, 576
        self.cache_rows = int(cache_rows) if cache_rows else rows
        if self.ln2f:
            assert n_out == self.ln2_q + self.ln2_kv + self.ln2_rope and cta_m == 64 and batch == 1 and not nscale
            assert ksplit > 1 and 2 <= rows <= 16 and 1 <= self.cache_rows <= rows and eps > 0.0
            assert self.ln2_q % cta_m == 0
        self.q_tiles = self.ln2_q // cta_m
        assert rows >= 2, ('Bf16GemmU needs rows >= 2: a size-1 decode-row mode faults with '
                           'cudaErrorIllegalInstruction on the device (build.py routes M = 1 to Bf16Gemm)')
        self.cta_n = 8 * ((rows + 7) // 8)                   # tcgen05 bf16 N: multiple of 8
        self.cta_combine = False  # enabled only by separately named Bf16GemmUNCTA
        self.uks_par = False
        self.rows_b = 0
        self.b_pad = False
        self.b_direct = False
        self.rsm_cta = False
        self.rsm_cta_wide = False                             # rsm_cta v2: the whole CTA per row (TUNE rsm=7); see rsm_cta_body
        self.rsm_cta_cp = False                               # rsm_cta v3: one vectorized copy per row slot (TUNE rsm=8)
        self.rsm_cta_rows = False
        self.rsm_src_cs = False
        self.nr_stride = 1
        self.rsm_cta_first = False
        self.bidx_off = 0
        self.ksplit = max(int(ksplit), 1)
        assert (K // cta_k) % self.ksplit == 0, 'ksplit must divide the K-tile count'
        stages = min(stages, K // cta_k // self.ksplit, (232448 - 4096) // ((cta_m + self.cta_n) * cta_k * 2))
        assert stages >= 2, 'cta_k too wide: fewer than 2 pipeline stages fit smem'
        self.rows, self.n_out, self.K, self.batch = rows, n_out, K, batch
        self.cta_m, self.cta_k, self.stages = cta_m, cta_k, stages
        self.nscale = bool(nscale)
        self.rfold = bool(rfold)
        self.eps = float(eps)
        assert not self.rfold or self.nscale, 'rfold rides the nscale epilog'
        assert not self.rfold or K % 256 == 0
        self.pc = int(pc)
        self.k_tiles = K // cta_k
        self.kt_loc = self.k_tiles // self.ksplit             # K tiles streamed per split CTA
        # rsm consumes the existing TMA B tiles in generic shared memory. The
        # epilog warps join the ring's empty barrier so a stage cannot be
        # overwritten until both the MMA and norm readers have finished.
        # It uses the SAME per-epilog-thread acq_rel arrival as the output partials
        # to publish row sumsq partials, and the winner combines both in split order.
        self.rsm = bool(rsm)
        assert not self.rsm or (self.nscale and not self.rfold and self.ksplit > 1)
        # qkv_pf (diagnostic): the pre-normalized entry's B operand is a caller-owned
        # graph input, so its TMA reads may be issued before the incoming PDL wait.
        # The build path enables this only for that qkv instance; all producer-owned
        # activations retain the ordinary wait-then-load ordering.
        self.input_pf = bool(input_pf)
        self.blocks = n_out // cta_m
        self.ln2q = 0
        self.kcq = False
        self.tf = False                                       # unused; weights stream before the wait by construction
        self.push, self.push_rows, self.push_hid = False, 0, 0
        self.flag_wait = False
        self.flag_rows = 0
        self.flag_bounded = False
        self.flag_nopoll = False
        self.fire_top = False
        self.flag_base = self.blocks * 128
        self.po = False
        self.po_pf = False                                    # warp 3: prefetch.global.L2 of the K tiles beyond the ring
        self.po_pf_delay = 0                                  # x 100 ns of nanosleep before that prefetch (pacing knob)
        self.smem_request = None                              # launch smem in bytes (None = the full SM capacity)
        self.use_pdl = None                                   # launch attribute (None = the module's PDL)
        self.carveout = None
        self.w_tiled = False
        self.uks_dsmem = False

    def _launch_kw(self):
        return {'cluster': (1, self.ksplit, 1)} if self.uks_dsmem else {}

    def _mA(self, Wp: cute.Tensor, L: int, l_stride: int):
        """The weight's global view for gemm_body: the plain [n_out, K, L] matrix, or the w_tiled view (above)."""
        if self.w_tiled:
            assert L == 1 and not self.po_pf, 'w_tiled: batch-1 instances only; the L2 prefetch paths address the plain layout'
            return cute.make_tensor(Wp.iterator, cute.make_layout((self.n_out, self.cta_k, self.k_tiles),
                                                                  stride=(self.cta_k, 1, self.n_out * self.cta_k)))
        return cute.make_tensor(Wp.iterator, cute.make_layout((self.n_out, self.K, L), stride=(self.K, 1, l_stride)))

    def set_po(self, stages_fit: int, pf: bool = True, pf_delay: int = 0):
        assert self.ksplit == 1 and self.batch == 1 and not self.nscale and not self.input_pf and not self.ln2q
        assert not self.rsm and not self.rfold and not self.kcq and not self.rsm_w3
        assert 2 <= stages_fit <= self.stages
        self.stages = int(stages_fit)
        self.po, self.po_pf, self.po_pf_delay = True, int(pf), int(pf_delay)   # pf: 0 none, 1 line hints, 2 bulk
        self.flag_wait, self.flag_rows, self.flag_base = True, 0, 0
        self.use_pdl = False
        self.carveout = 100
        self.smem_request = self.stages * (self.cta_m + self.cta_n) * self.cta_k * 2 + 2048

    flag_slots = 384                                          # Int32 words after blocks * 128: COUNT +0, CONS +32,
    flag_copies = 8                                           # diag +64 / +65, READY[i] at +96 + 32 i (i < 8)

    def set_flag_wait(self, rows: int, bounded: bool = False):
        assert self.ksplit > 1 and not self.nscale and not self.input_pf and not self.ln2f and not self.rfold
        assert not self.rsm and self.batch == 1 and rows >= 1
        self.flag_wait, self.flag_rows, self.flag_bounded = True, int(rows), bool(bounded)

    @cute.experimental.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, stream):
        L = self.batch
        mA = self._mA(Wp, L, self.n_out * self.K)
        mB = cute.make_tensor(Xp.iterator, cute.make_layout((self.rows, self.K, L),
                                                            stride=(L * self.K, 1, self.K)))
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, L),
                                                           stride=(1, L * self.n_out, self.n_out)))
        # mC doubles as the dummy scale / partials / semaphore operand — never dereferenced when
        # nscale / ksplit are off (the TGV kernel's dummy-bias trick).
        assert self.ksplit == 1, 'ksplit > 1 needs Bf16GemmUNKS (partials + semaphore call args)'
        self.kernel(mA, mB, mC, mC, mC, mC, mC, mC, mC, mC, mC).launch(grid=(self.blocks, 1, L), block=(256, 1, 1),
                                                           smem=cute.Int64(_utils.get_smem_capacity_in_bytes('sm_100')),
                                                           stream=stream, use_pdl=PDL)

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mS: cute.Tensor,
               mSw: cute.Tensor, mX: cute.Tensor, mP: cute.Tensor, mSem: cute.Tensor,
               mCS: cute.Tensor, mPos: cute.Tensor, mKV: cute.Tensor):
        if cutlass.const_expr(self.ln2q):
            bidx_r, _, _ = cute.arch.block_idx()
            if bidx_r >= self.blocks:
                # invq goes through mSw, the FLAT view: a scalar store through mS's stride-0 broadcast
                # view fails store legalization (the same reason rfold uses mSw / mX). nw rides in mP,
                # a dummy slot at ksplit == 1. At v2 the appended CTAs are kv-only (`nq = rows` of them),
                # since every GEMM CTA computes the q 1/rms itself.
                self.ln2q_body(bidx_r - self.blocks, mX, mSw, mP, mCS, mPos, mKV, mSem)
            else:
                self.gemm_body(mA, mB, mC, mS, mSw, mX, mP, mSem, mCS, mPos, mKV, mC, mC, mC)
        else:
            if cutlass.const_expr(self.rsm_cta):
                bidx_c, bidy_c, _ = cute.arch.block_idx()
                if cutlass.const_expr(self.rsm_cta_first):
                    # rsm_ctaf: the norm CTAs are blocks 0 .. rows - 1 (launched first); the GEMM tiles follow (bidx_off)
                    if cutlass.const_expr(self.uks_dsmem):
                        if bidx_c < Int32(self.bidx_off):
                            ds_row = bidx_c * Int32(self.ksplit) + bidy_c
                            if ds_row < Int32(self.rows):
                                self.rsm_row_cta_body(ds_row, mX, mSw, mSem)
                        else:
                            self.gemm_body(mA, mB, mC, mS, mSw, mX, mP, mSem, mCS, mPos, mKV, mC, mC, mC)
                    else:
                        if bidx_c < Int32(self.rows):
                            if bidy_c == Int32(0):
                                if cutlass.const_expr(self.rsm_src_cs):
                                    self.rsm_row_cta_body(bidx_c, mCS, mSw, mSem)
                                else:
                                    self.rsm_row_cta_body(bidx_c, mX, mSw, mSem)
                        else:
                            self.gemm_body(mA, mB, mC, mS, mSw, mX, mP, mSem, mCS, mPos, mKV, mC, mC, mC)
                else:
                    if bidx_c >= self.blocks:
                        if cutlass.const_expr(self.uks_dsmem):
                            ds_row = (bidx_c - Int32(self.blocks)) * Int32(self.ksplit) + bidy_c
                            if ds_row < Int32(self.rows):
                                self.rsm_row_cta_body(ds_row, mX, mSw, mSem)
                        else:
                            if bidy_c == Int32(0):
                                if cutlass.const_expr(self.rsm_cta_rows):
                                    if cutlass.const_expr(self.rsm_src_cs):
                                        self.rsm_row_cta_body(bidx_c - Int32(self.blocks), mCS, mSw, mSem)
                                    else:
                                        self.rsm_row_cta_body(bidx_c - Int32(self.blocks), mX, mSw, mSem)
                                else:
                                    self.rsm_cta_body(mX, mSw, mSem)
                    else:
                        self.gemm_body(mA, mB, mC, mS, mSw, mX, mP, mSem, mCS, mPos, mKV, mC, mC, mC)
            else:
                self.gemm_body(mA, mB, mC, mS, mSw, mX, mP, mSem, mCS, mPos, mKV, mC, mC, mC)

    @cute.jit
    def gemm_body(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mS: cute.Tensor,
                  mSw: cute.Tensor, mX: cute.Tensor, mP: cute.Tensor, mSem: cute.Tensor,
                  mCS: cute.Tensor, mPos: cute.Tensor, mKV: cute.Tensor,
                  mWk: cute.Tensor, mP3: cute.Tensor, mR8: cute.Tensor):
        STAGES = self.stages
        acc_dtype = Float32
        ab_dtype = mA.element_type
        a_major = _utils.LayoutEnum.from_tensor(mA).mma_major_mode()
        b_major = _utils.LayoutEnum.from_tensor(mB).mma_major_mode()
        tiled_mma = _sm100.make_trivial_tiled_mma(
            ab_dtype, ab_dtype, a_major, b_major, acc_dtype, _tc.CtaGroup.ONE, (self.cta_m, self.cta_n))
        mma_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        n_mma_k = self.cta_k // mma_k                        # straight-line tcgen05.mma per K tile
        mnk = (self.cta_m, self.cta_n, self.cta_k)

        a_sl = _sm100.make_smem_layout_a(tiled_mma, mnk, ab_dtype, STAGES)
        b_sl = _sm100.make_smem_layout_b(tiled_mma, mnk, ab_dtype, STAGES)
        sA = _cx.allocate(ab_dtype, cute.AddressSpace.smem, a_sl, alignment=1024)
        sB = _cx.allocate(ab_dtype, cute.AddressSpace.smem, b_sl, alignment=1024)
        if cutlass.const_expr(self.uks_dsmem):
            assert self.ksplit > 1 and not self.rsm and not self.cta_combine and not self.flag_wait and not self.po, \
                'uks_dsmem: the plain split-K qkv instance only (no norm planes, no CTA-combine, no flag waits)'
            sPl = _cx.allocate(Float32, cute.AddressSpace.smem,
                               cute.make_layout(((self.ksplit - 1) * 128 * (self.cta_m * self.cta_n // 128),)), alignment=16)
        if cutlass.const_expr(self.rsm):
            sNorm = _cx.allocate(Float32, cute.AddressSpace.smem,
                                 cute.make_layout(self.cta_n), alignment=16)
        if cutlass.const_expr(self.push or getattr(self, 'gpush', False)):
            # push: the BF16 output tile staged row-major (row m at m * cta_m) for the 16-byte multicast chunks
            sPush = _cx.allocate(BFloat16, cute.AddressSpace.smem,
                                 cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)), alignment=16)
        if cutlass.const_expr(self.cta_combine):
            sVote = _cx.allocate(Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4)
        if cutlass.const_expr(self.ln2f):
            sLn = _cx.allocate(Float32, cute.AddressSpace.smem, cute.make_layout(64), alignment=16)
            sLnVote = _cx.allocate(Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4)
        if cutlass.const_expr(self.ln2q == 2):
            sNormQ = _cx.allocate(Float32, cute.AddressSpace.smem, cute.make_layout(self.cta_n),
                                  alignment=16)
            if cutlass.const_expr(self.q2_ea == 1):
                sLn2 = _cx.allocate(Float32, cute.AddressSpace.smem, cute.make_layout(self.rows * 4),
                                    alignment=16)             # q2_ea=1: the 4 epilogue warps' per-row partials
        if cutlass.const_expr(self.kcq):
            sQk = _cx.allocate(BFloat16, cute.AddressSpace.smem,
                               cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)), alignment=16)
        acc_layout = _cx.make_tmem_layout_acc(tiled_mma, (self.cta_m, self.cta_n), acc_stage=1)

        bar_full = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(STAGES), alignment=8).iterator
        bar_empty = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(STAGES), alignment=8).iterator
        bar_mma_epi = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8).iterator
        bar_b_epi = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8).iterator
        bar_inv = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8).iterator
        bar_tmem = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8).iterator
        bar_pad = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8).iterator   # b_pad v3
        tmem_base = _cx.allocate(Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4).iterator

        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        if cutlass.const_expr(self.bidx_off):
            bidx = bidx - Int32(self.bidx_off)                   # rsm_ctaf: the norm CTAs own grid-x 0 .. bidx_off - 1
        if cutlass.const_expr(self.kcq):
            kq_h = bidx // 4
            kq_s = bidx - kq_h * 4
            kq_se = kq_s if kq_s < 3 else Int32(0)
            kq_lane = tidx - warp_idx * WARP
            tmb = cute.make_tiled_mma(_bf16_mma_op())
            thrb = tmb.get_slice(kq_lane)
            kq_fr = []
            kq_n0 = 0 if self.kcq_pf else (self.kcq_lt // 2 if self.kcq_lazy else self.kcq_lt)
            if cutlass.const_expr(self.kcq_pf):
                for kq_i in cutlass.range_constexpr(self.kcq_lt):      # kcq_pf: L2 prefetch of this lane's 16 chunks (one
                    for kq_k in cutlass.range_constexpr(self.kcq_ks):  # 128-byte line per 8 lanes), no registers held
                        kq_wt = kq_h * self.kcq_tiles + (warp_idx * self.kcq_lt + kq_i)
                        kq_kb = kq_se * self.kcq_ks + kq_k
                        cute.arch.prefetch((mWk.iterator + ((kq_wt * self.kcq_KB + kq_kb) * WARP + kq_lane) * 8).llvm_ptr,
                                           cache_level="L2")
                # the tail's load loop assigns these names inside a runtime branch; define them on this path too, or the
                # DSL rejects the join (TYPE_UNSTABLE_JOIN: `None` on one path, `_Tensor` on the other)
                kq_a8 = cute.make_rmem_tensor((8,), BFloat16)
                kq_rA = cute.make_tensor(kq_a8.iterator, cute.make_layout(((2, 2, 2), 1, 1)))
                kq_srcA = cute.make_tensor((mWk.iterator + (kq_lane * 8)).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
            for kq_i in cutlass.range_constexpr(kq_n0):                # names prefixed: `kb` / `i` are rebound inside
                for kq_k in cutlass.range_constexpr(self.kcq_ks):      # the role branches' loops (TYPE_UNSTABLE_JOIN)
                    kq_wt = kq_h * self.kcq_tiles + (warp_idx * self.kcq_lt + kq_i)
                    kq_kb = kq_se * self.kcq_ks + kq_k
                    kq_a8 = cute.make_rmem_tensor((8,), BFloat16)
                    kq_rA = cute.make_tensor(kq_a8.iterator, cute.make_layout(((2, 2, 2), 1, 1)))
                    kq_srcA = cute.make_tensor((mWk.iterator + ((kq_wt * self.kcq_KB + kq_kb) * WARP + kq_lane) * 8).align(16),
                                               cute.make_layout(((2, 2, 2), 1, 1)))
                    cute.autovec_copy(kq_srcA, kq_rA)
                    kq_fr.append(kq_rA)
        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(STAGES):
                    cute.arch.mbarrier_init(bar_full + i, 2)     # own DMA_A + DMA_B
                for i in range(STAGES):
                    cute.arch.mbarrier_init(bar_empty + i, 33 if self.rsm_w3 else (129 if ((self.rsm and not self.rsm_mma) or self.q2_ea == 2) else 1))  # MMA + rsm / q2_ea=2 readers (warp 3 under rsm_w3)
                cute.arch.mbarrier_init(bar_mma_epi, 1)          # MMA tcgen05.commit
                cute.arch.mbarrier_init(bar_b_epi, 32)           # whole DMA_B warp (nscale ordering)
                if cutlass.const_expr(self.rfold or self.rsm):
                    cute.arch.mbarrier_init(bar_inv, 32 if (self.rsm_mma or self.rsm_w3) else 128)   # the MMA warp (rsm_mma) / warp 3 (rsm_w3) / the 4 epilog warps (1/rms ready)
                cute.arch.mbarrier_init(bar_tmem, 32 + 128)      # MMA warp + 4 epilog warps
                if cutlass.const_expr(self.b_pad):
                    cute.arch.mbarrier_init(bar_pad, 128)        # b_pad v3: the 4 epilog warps' copy is done
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        a_map = _cx.get_cta_v_map_ab(mA, mnk, tiled_mma, 'A')
        b_map = _cx.get_cta_v_map_ab(mB, mnk, tiled_mma, 'B')
        if cutlass.const_expr(self.w_tiled):
            gA = cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, 0, None))
        else:
            gA = cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, bidz))
        gB = cute.local_tile(mB, (self.cta_n, self.cta_k), (0, None, bidz))
        gD = cute.local_tile(mC, (self.cta_m, self.cta_n), (bidx, 0, bidz))
        # ksplit: this CTA streams and accumulates ONLY its own K/ksplit tile range; the stage
        # ring, phase toggling and producer drain all run on the LOCAL tile count.
        k_tiles = cutlass.Int32(self.kt_loc)
        kt0 = bidy * k_tiles                                 # this split CTA's first global K tile

        if cutlass.const_expr(IKET):
            _iket.range_push("ug_life")
        if warp_idx == 0:                                    # DMA_A: the weight strip; no PDL wait (weights resident)
            if cutlass.const_expr(PDL and (self.flag_wait or self.fire_top)):
                cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(IKET):
                _iket.range_push("ua_stream")                # weight TMA issue loop (blocks on bar_empty = MMA pace)
            phase = cutlass.Int32(1)
            for kt in cutlass.range(k_tiles, unroll=1):
                st = kt % STAGES
                cute.arch.mbarrier_wait(bar_empty + st, phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_full + st,
                        cute.size_in_bytes(sA.element_type, cute.slice_(sA.layout, (None, None, None, 0))))
                _cx.tma_load(gA[None, None, kt0 + kt], sA[None, None, None, st], (bar_full + st).value,
                             cta_v_map=a_map, tma_operation_type=_cx.OperationTypeEnum.SM90_TMA_LOAD,
                             update_expect_tx=False)
                if st == STAGES - 1:
                    phase = phase ^ 1
                if cutlass.const_expr(PDL and self.pc >= 0):
                    if kt == self.pc:                        # early fire (TGV pdl_count): the next
                        cute.arch.griddepcontrol_launch_dependents()  # grid's pre-wait work overlaps
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_launch_dependents()  # idempotent second fire (TGV does the same)
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("ua_tail")                  # producer tail: waits for MMA's last commits
            for kt in cutlass.range(STAGES, unroll=1):       # producer tail: outlive MMA's last commit
                st = (kt + k_tiles) % STAGES
                cute.arch.mbarrier_wait(bar_empty + st, phase)
                if st == STAGES - 1:
                    phase = phase ^ 1
            if cutlass.const_expr(IKET):
                _iket.range_pop()
        elif warp_idx == 1:                                  # DMA_B: the activation
            if cutlass.const_expr(IKET):
                _iket.range_push("ub_wait")                  # the incoming PDL wait (producer grid complete)
            if cutlass.const_expr(self.b_pad):
                cute.arch.mbarrier_wait(bar_pad, 0)
            if cutlass.const_expr(PDL and not self.input_pf and self.flag_wait):
                flag_lane = cute.arch.lane_idx()
                if (flag_lane == 0) & cutlass.const_expr(not self.flag_nopoll):
                    # v2: READY[cta % 8] -- ~15 pollers per line, plain relaxed loads, a nanosleep between polls
                    flag_copy = (bidy * Int32(self.blocks) + bidx) % Int32(self.flag_copies)
                    flag_addr = (mSem.iterator + (self.flag_base + 96 + flag_copy * 32)).toint()
                    flag_seen = cute.arch.inline_ptx(LD_RELAXED_GPU_S32, write_only_types=[Int32],
                                                     read_only_args=[flag_addr])
                    if cutlass.const_expr(self.flag_bounded):
                        # DIAGNOSTIC (qkv_first = 2): bounded poll, CTA (0, 0) records its iteration count and the
                        # ready value it left with (see __init__); wrong `pre` if the cap is hit -- never a default
                        flag_it = Int32(0)
                        while (flag_seen == Int32(0)) & (flag_it < Int32(1 << 20)):
                            cute.arch.inline_ptx(NANOSLEEP_100)
                            flag_seen = cute.arch.inline_ptx(LD_RELAXED_GPU_S32, write_only_types=[Int32],
                                                             read_only_args=[flag_addr])
                            flag_it = flag_it + Int32(1)
                        if (bidx == 0) & (bidy == 0):
                            mSem[self.flag_base + 64] = flag_it
                            mSem[self.flag_base + 65] = flag_seen
                    else:
                        while flag_seen == Int32(0):
                            cute.arch.inline_ptx(NANOSLEEP_100)
                            flag_seen = cute.arch.inline_ptx(LD_RELAXED_GPU_S32, write_only_types=[Int32],
                                                             read_only_args=[flag_addr])
                    flag_old = cute.arch.atomic_add(mSem.iterator + (self.flag_base + 32), Int32(1),
                                                    sem="acq_rel", scope="gpu")
                    if flag_old == Int32(self.blocks * self.ksplit - 1):
                        # last CTA through: every poller has passed and every rmsnorm block has arrived -- re-arm
                        for flag_i in cutlass.range_constexpr(self.flag_copies):
                            mSem[self.flag_base + 96 + flag_i * 32] = Int32(0)
                        mSem[self.flag_base] = Int32(0)
                        mSem[self.flag_base + 32] = Int32(0)
                cute.arch.sync_warp()
                cute.arch.fence_acq_rel_gpu()                 # acquire side of rmsnorm's fence + READY stores
                if cutlass.const_expr(self.po):
                    cute.arch.fence_proxy("async.global")
            if cutlass.const_expr(PDL and not self.input_pf and not self.flag_wait and not getattr(self, 'gpoll', False)):
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(getattr(self, 'gpoll', False)):
                # gpoll (solution, qkv N-split v3): mB IS the local gather buffer (row pitch b_stride) that every rank's
                # root GEMM multicasts its latent column tiles into; instead of waiting for a gather kernel, this warp
                # polls the B rows' 16-byte chunks (lane l: chunks l + 32 i of every row) until no word holds the
                # sentinel, then orders the generic loads before the async-proxy TMA reads. No wait on the producer
                # grid here (the local tiles arrive through a plain store beside the multicast); a griddepcontrol.wait
                # at the end of this role keeps the grid's completion behind the producer's.
                gl = cute.arch.lane_idx()
                NCHK = self.K // 8
                NPL = (NCHK + 31) // 32
                gp_bad = Int32(1)
                while gp_bad != Int32(0):
                    gp_bad = Int32(0)
                    for gr in cutlass.range_constexpr(self.rows):
                        for gi in cutlass.range_constexpr(NPL):
                            gc = gl + gi * 32
                            if gc < Int32(NCHK):
                                ga = (mB.iterator + (gr * self.b_stride + gc * 8)).toint()
                                g0, g1, g2, g3 = cute.arch.inline_ptx(LD_RELAXED_GPU_V4, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[ga])
                                gp_bad = gp_bad | cute.arch.inline_ptx(WORD_HAS_SENT, write_only_types=[Int32], read_only_args=[g0]) \
                                                | cute.arch.inline_ptx(WORD_HAS_SENT, write_only_types=[Int32], read_only_args=[g1]) \
                                                | cute.arch.inline_ptx(WORD_HAS_SENT, write_only_types=[Int32], read_only_args=[g2]) \
                                                | cute.arch.inline_ptx(WORD_HAS_SENT, write_only_types=[Int32], read_only_args=[g3])
                    if gp_bad != Int32(0):
                        cute.arch.inline_ptx(NANOSLEEP_100)
                cute.arch.sync_warp()
                cute.arch.fence_proxy("async.global")
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("ub_stream")                # activation TMA issue loop
            if cutlass.const_expr(self.rfold or (self.ln2q == 2 and self.q2_ea == 1)):
                cute.arch.mbarrier_arrive(bar_b_epi)
            phase = cutlass.Int32(1)
            if cutlass.const_expr(self.b_direct):
                # m1_nopad=3 (see __init__): lane l owns K chunk l (8 BF16) of every B stage's row 0; rows 1..cta_n-1 of
                # every stage slot are zeroed ONCE here (never written again -- a slot's reuse only rewrites row 0)
                dl = cute.arch.lane_idx()
                bn_d = cute.size(sB, mode=[0, 0])
                bk_d = cute.size(sB, mode=[0, 1])
                kd = dl * 8
                off_row0 = cute.crd2idx(((Int32(0) % bn_d, kd % bk_d), Int32(0) // bn_d, kd // bk_d, 0), sB.layout)
                st_stride_d = cute.crd2idx(((Int32(0) % bn_d, kd % bk_d), Int32(0) // bn_d, kd // bk_d, 1), sB.layout) - off_row0
                zv = cute.make_rmem_tensor((8,), BFloat16)
                zv.fill(0.0)
                for rz in cutlass.range_constexpr(1, self.cta_n):
                    off_rz = cute.crd2idx(((Int32(rz) % bn_d, kd % bk_d), Int32(rz) // bn_d, kd // bk_d, 0), sB.layout)
                    for sz in cutlass.range_constexpr(STAGES):
                        cute.autovec_copy(zv, cute.make_tensor((sB.iterator + (off_rz + sz * st_stride_d)).align(16),
                                                               cute.make_layout((8,))))
                for kt in cutlass.range(k_tiles, unroll=1):
                    st = kt % STAGES
                    cute.arch.mbarrier_wait(bar_empty + st, phase)
                    hv = cute.make_rmem_tensor((8,), BFloat16)
                    cute.autovec_copy(cute.make_tensor((mCS.iterator + ((kt0 + kt) * self.cta_k + kd)).align(16),
                                                       cute.make_layout((8,))), hv)
                    cute.autovec_copy(hv, cute.make_tensor((sB.iterator + (off_row0 + st * st_stride_d)).align(16),
                                                           cute.make_layout((8,))))
                    cute.arch.fence_proxy("async.shared", space="cta")   # generic stores -> the MMA's async-proxy reads
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(bar_full + st)        # no tx bytes: A's expect_tx completes the phase
                    if st == STAGES - 1:
                        phase = phase ^ 1
            else:
                for kt in cutlass.range(k_tiles, unroll=1):
                    st = kt % STAGES
                    cute.arch.mbarrier_wait(bar_empty + st, phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bar_full + st,
                            cute.size_in_bytes(sB.element_type, cute.slice_(sB.layout, (None, None, None, 0))))
                    _cx.tma_load(gB[None, None, kt0 + kt], sB[None, None, None, st], (bar_full + st).value,
                                 cta_v_map=b_map, tma_operation_type=_cx.OperationTypeEnum.SM90_TMA_LOAD,
                                 update_expect_tx=False)
                    if st == STAGES - 1:
                        phase = phase ^ 1
            if cutlass.const_expr(getattr(self, 'gpoll', False) and PDL):
                cute.arch.griddepcontrol_wait()              # gpoll: this grid completes behind the producer grid
            if cutlass.const_expr(self.nscale and not self.rfold and not (self.ln2q == 2 and self.q2_ea == 1)):
                cute.arch.mbarrier_arrive(bar_b_epi)
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("ub_tail")
            for kt in cutlass.range(STAGES, unroll=1):
                st = (kt + k_tiles) % STAGES
                cute.arch.mbarrier_wait(bar_empty + st, phase)
                if st == STAGES - 1:
                    phase = phase ^ 1
            if cutlass.const_expr(IKET):
                _iket.range_pop()
        elif warp_idx == 2:                                  # MMA: owns TMEM, issues every tcgen05.mma
            if cutlass.const_expr(IKET):
                _iket.range_push("um_alloc")
            cute.arch.alloc_tmem(256, tmem_base, is_two_cta=False)
            cute.arch.mbarrier_arrive(bar_tmem)              # phase 0: 32 of 160
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
            tptr = cute.arch.retrieve_tmem_ptr(acc_dtype, 16, tmem_base)
            acc_view = cute.make_tensor(tptr, acc_layout)[None, None, None, 0]
            mma_atom = cute.make_mma_atom(tiled_mma.op)
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("um_first_wait")            # the first full barrier: both operands' first tiles landed
                cute.arch.mbarrier_wait(bar_full + 0, 0)
                _iket.range_pop()
                _iket.range_push("um_main")                  # the MMA loop (full-barrier waits = operand arrival pace)
            if cutlass.const_expr(self.rsm_mma):
                LPR = 32 // self.cta_n                       # lanes per decode row (2 at cta_n 16, 4 at cta_n 8)
                CPL = (self.cta_k // 8) // LPR               # 16-byte chunks per lane per stage (16 / 8)
                mlane = cute.arch.lane_idx()
                rr_m = mlane // LPR
                sub_m = mlane - rr_m * LPR
                bn_m = cute.size(sB, mode=[0, 0])
                bk_m = cute.size(sB, mode=[0, 1])
                offs_m = []
                for j in cutlass.range_constexpr(CPL):
                    k0 = (sub_m + j * LPR) * 8
                    offs_m.append(cute.crd2idx(((rr_m % bn_m, k0 % bk_m), rr_m // bn_m, k0 // bk_m, 0), sB.layout))
                k0s = sub_m * 8
                st_stride_m = cute.crd2idx(((rr_m % bn_m, k0s % bk_m), rr_m // bn_m, k0s // bk_m, 1), sB.layout) - offs_m[0]
                sq_m = Float32(0.0)
                if cutlass.const_expr(self.rsm_ilp):
                    accs_m = cute.make_rmem_tensor((8,), Float32)
                    accs_m.fill(0.0)
            phase = cutlass.Int32(0)
            for kt in cutlass.range(k_tiles, unroll=1):
                st = kt % STAGES
                cute.arch.mbarrier_wait(bar_full + st, phase)
                for kb in range(n_mma_k):
                    if kb == 0:
                        mma_atom.set(_tc.Field.ACCUMULATE, kt != 0)
                    else:
                        mma_atom.set(_tc.Field.ACCUMULATE, True)
                    a_f = cute.append_ones(sA[None, None, kb, st], up_to_rank=3)
                    b_f = cute.append_ones(sB[None, None, kb, st], up_to_rank=3)
                    _cx.dot(mma_atom, a_f, b_f, acc_view)
                if cutlass.const_expr(self.rsm_mma):
                    # the squares of this stage's B tile while the tensor core consumes it (both are reads; the stage
                    # is released only by the commit below, which this warp issues after these loads)
                    sbase_m = st * st_stride_m
                    if cutlass.const_expr(self.rsm_ilp):
                        xvs_m = []
                        for j in cutlass.range_constexpr(CPL):
                            xv_m = cute.make_rmem_tensor((8,), BFloat16)
                            cute.autovec_copy(cute.make_tensor((sB.iterator + (offs_m[j] + sbase_m)).align(16),
                                                               cute.make_layout((8,))), xv_m)
                            xvs_m.append(xv_m)
                        for j in cutlass.range_constexpr(CPL):
                            for c in cutlass.range_constexpr(8):
                                v_m = xvs_m[j][c].to(Float32)
                                accs_m[c] = accs_m[c] + v_m * v_m
                    else:
                        for j in cutlass.range_constexpr(CPL):
                            xv_m = cute.make_rmem_tensor((8,), BFloat16)
                            cute.autovec_copy(cute.make_tensor((sB.iterator + (offs_m[j] + sbase_m)).align(16),
                                                               cute.make_layout((8,))), xv_m)
                            for c in cutlass.range_constexpr(8):
                                v_m = xv_m[c].to(Float32)
                                sq_m = sq_m + v_m * v_m
                with cute.arch.elect_one():                  # commit MUST be single-lane (TGV perf note)
                    _tc.commit(bar_empty + st, None, _tc.CtaGroup.ONE)
                if st == STAGES - 1:
                    phase = phase ^ 1
            with cute.arch.elect_one():
                _tc.commit(bar_mma_epi, None, _tc.CtaGroup.ONE)
            if cutlass.const_expr(self.rsm_mma):
                if cutlass.const_expr(self.rsm_ilp):
                    for c in cutlass.range_constexpr(8):
                        sq_m = sq_m + accs_m[c]
                # the LPR lanes of a row: xor 1 .. LPR / 2; lane sub 0 publishes the row's partial for this split CTA
                for off in cutlass.range_constexpr(LPR.bit_length() - 1):
                    sq_m = sq_m + cute.arch.shuffle_sync_bfly(sq_m, offset=1 << off, mask=-1, mask_and_clamp=31)
                if sub_m == 0:
                    sNorm[rr_m] = sq_m
                cute.arch.mbarrier_arrive(bar_inv)           # release the smem stores to the epilogue (32 arrivals)
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("um_dealloc")               # waits for the epilogue's tcgen05.ld, then frees TMEM
            cute.arch.mbarrier_arrive(bar_tmem)              # phase 1: wait for epilog's tcgen05.ld, then free
            cute.arch.mbarrier_wait(bar_tmem, 1)
            cute.arch.dealloc_tmem(tptr, 256, is_two_cta=False)
            if cutlass.const_expr(IKET):
                _iket.range_pop()
        elif warp_idx == 3:
            if cutlass.const_expr(self.po and self.po_pf):
                if cutlass.const_expr(self.po_pf_delay > 0):
                    cute.arch.inline_ptx("nanosleep.u32 %d;" % (self.po_pf_delay * 100))
                pf_lane = cute.arch.lane_idx()
                pf_k0 = STAGES * self.cta_k                  # first K element beyond the ring
                if cutlass.const_expr(self.po_pf == 2):
                    # po_pf=2: ONE bulk L2 prefetch per row (the TMA engine's cp.async.bulk.prefetch.L2, the row's
                    # remaining (K - pf_k0) * 2 contiguous bytes) instead of per-line hints the L2 may drop
                    pf_bytes = (self.K - pf_k0) * 2
                    assert pf_bytes % 16 == 0
                    for pf_it in cutlass.range_constexpr((self.cta_m + WARP - 1) // WARP):
                        pf_r = pf_it * WARP + pf_lane
                        if pf_r < self.cta_m:
                            pf_addr = (mA.iterator + ((bidx * self.cta_m + pf_r) * self.K + pf_k0)).toint()
                            cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], %d;" % pf_bytes,
                                                 read_only_args=[pf_addr])
                else:
                    pf_lpr = (self.K - pf_k0) // 64          # 128-byte lines per row
                    pf_total = self.cta_m * pf_lpr
                    for pf_it in cutlass.range((pf_total + WARP - 1) // WARP, unroll=4):
                        pf_line = pf_it * WARP + pf_lane
                        if pf_line < pf_total:
                            pf_r = pf_line // pf_lpr
                            pf_c = pf_line - pf_r * pf_lpr
                            pf_ofs = (bidx * self.cta_m + pf_r) * self.K + pf_k0 + pf_c * 64
                            cute.arch.prefetch((mA.iterator + pf_ofs).llvm_ptr, cache_level="L2")
            if cutlass.const_expr(self.rsm_w3):
                if cutlass.const_expr(IKET):
                    _iket.range_push("uw_norm")
                LPR3 = 32 // self.cta_n                      # lanes per decode row (4 at cta_n 8, 2 at 16)
                CPL3 = (self.cta_k // 8) // LPR3             # 16-byte chunks per lane per stage (8 / 16)
                lane3 = cute.arch.lane_idx()
                rr3 = lane3 // LPR3
                sub3 = lane3 - rr3 * LPR3
                bn3 = cute.size(sB, mode=[0, 0])
                bk3 = cute.size(sB, mode=[0, 1])
                offs3 = []
                for j in cutlass.range_constexpr(CPL3):
                    k0 = (sub3 + j * LPR3) * 8
                    offs3.append(cute.crd2idx(((rr3 % bn3, k0 % bk3), rr3 // bn3, k0 // bk3, 0), sB.layout))
                k0s3 = sub3 * 8
                st_stride3 = cute.crd2idx(((rr3 % bn3, k0s3 % bk3), rr3 // bn3, k0s3 // bk3, 1), sB.layout) - offs3[0]
                sq3 = Float32(0.0)
                phase3 = cutlass.Int32(0)
                for kt in cutlass.range(k_tiles, unroll=1):
                    st = kt % STAGES
                    cute.arch.mbarrier_wait(bar_full + st, phase3)
                    sbase3 = st * st_stride3
                    for j in cutlass.range_constexpr(CPL3):
                        xv3 = cute.make_rmem_tensor((8,), BFloat16)
                        cute.autovec_copy(cute.make_tensor((sB.iterator + (offs3[j] + sbase3)).align(16),
                                                           cute.make_layout((8,))), xv3)
                        for c in cutlass.range_constexpr(8):
                            v3 = xv3[c].to(Float32)
                            sq3 = sq3 + v3 * v3
                    cute.arch.mbarrier_arrive(bar_empty + st)     # this warp's 32 arrivals + the MMA's commit = 33
                    if st == STAGES - 1:
                        phase3 = phase3 ^ 1
                for off in cutlass.range_constexpr(LPR3.bit_length() - 1):
                    sq3 = sq3 + cute.arch.shuffle_sync_bfly(sq3, offset=1 << off, mask=-1, mask_and_clamp=31)
                if sub3 == 0:
                    sNorm[rr3] = sq3
                cute.arch.mbarrier_arrive(bar_inv)               # release the smem partials to the epilogue (32 arrivals)
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
        elif warp_idx >= 4:                                  # EPILOG: TMEM -> RMEM -> BF16 -> st.global
            if cutlass.const_expr(IKET):
                _iket.range_push("ue_pre")                   # tmem handshake + the nscale / ln2q pre-work before the accumulator
            epi_tid = tidx - 128
            if cutlass.const_expr(self.b_pad):
                # m1_nopad v3 (see Bf16GemmU.__init__ / DMA_B): row 0 of the staging buffer <- the caller's single row,
                # 128 threads x 6 chunks of 16 B, all loads issued before any store; `hidden` is a graph input
                pvs = []
                for pi in cutlass.range_constexpr(self.K // (128 * 8)):
                    pv = cute.make_rmem_tensor((8,), BFloat16)
                    cute.autovec_copy(cute.make_tensor((mCS.iterator + (pi * 128 * 8 + epi_tid * 8)).align(16),
                                                       cute.make_layout((8,))), pv)
                    pvs.append(pv)
                for pi in cutlass.range_constexpr(self.K // (128 * 8)):
                    cute.autovec_copy(pvs[pi], cute.make_tensor((mX.iterator + (pi * 128 * 8 + epi_tid * 8)).align(16),
                                                                cute.make_layout((8,))))
                cute.arch.fence_proxy("async.global")        # generic-proxy stores -> visible to the TMA (async proxy)
                cute.arch.mbarrier_arrive(bar_pad)
            cute.arch.mbarrier_arrive(bar_tmem)
            cute.arch.mbarrier_wait(bar_tmem, 0)             # tmem_base valid
            tptr = cute.arch.retrieve_tmem_ptr(acc_dtype, 16, tmem_base)
            acc_view = cute.make_tensor(tptr, acc_layout)[((None, None), 0, 0, 0)]
            epi_tile = (self.cta_m, self.cta_n)
            d_layout = _utils.LayoutEnum.from_tensor(mC)
            atom = _sm100.get_tmem_load_op((self.cta_m, self.cta_n, self.cta_k), d_layout, mC.element_type,
                                           acc_dtype, epi_tile, False)
            tc_copy = _tc.make_tmem_copy(atom, acc_view)
            gD_epi = cute.flat_divide(gD, epi_tile)
            rl = _cx.make_t2r_rmem_layout(tc_copy, gD_epi, epi_tid)
            rAcc = _cx.allocate(acc_dtype, cute.AddressSpace.rmem, rl, alignment=32)
            rD = _cx.allocate(mC.element_type, cute.AddressSpace.rmem, rl, alignment=32)
            thr = tc_copy.get_slice(epi_tid)
            if cutlass.const_expr(self.nscale):
                # S[m] broadcast over Gemm_M via stride (0, 1, 0) — the TGV bias mechanism with
                # a per-N (decode-row) value. The bar_b_epi wait orders this gmem read behind
                # DMA_B's PDL wait (producer grid complete); it still hides behind the MMA wait.
                # OOB rows load nothing (predicated on mS's true row count) and are never stored.
                tiled_g2r = cute.make_tiled_copy_D(
                    cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), mS.element_type), tc_copy)
                thr_g2r = tiled_g2r.get_slice(epi_tid)
                rS = _cx.allocate(mS.element_type, cute.AddressSpace.rmem, rl, alignment=32)
                if cutlass.const_expr(not (self.rsm or self.q2_ea == 2 or self.rsm_cta)):
                    cute.arch.mbarrier_wait(bar_b_epi, 0)     # (rsm / q2_ea=2 read no gmem producer data here and
                    #                                           join the ring instead -- a wait here would deadlock it)
                if cutlass.const_expr(self.rsm_cta):
                    nr_word = self.blocks * 128 + 384 + (bidy * Int32(self.blocks) + bidx) * Int32(self.nr_stride)
                    nr_addr = (mSem.iterator + nr_word).toint()
                    nr_seen = Int32(1)
                    nr_target = Int32(self.rows if self.rsm_cta_rows else 1)   # v4: one arrival per row CTA
                    if cutlass.const_expr(IKET):
                        _iket.range_push("ue_nr_poll")            # the wait for the norm CTA's READY word
                    if epi_tid == 0:
                        nr_seen = cute.arch.inline_ptx(LD_RELAXED_GPU_S32, write_only_types=[Int32],
                                                       read_only_args=[nr_addr])
                        while nr_seen < nr_target:
                            cute.arch.inline_ptx(NANOSLEEP_200)
                            nr_seen = cute.arch.inline_ptx(LD_RELAXED_GPU_S32, write_only_types=[Int32],
                                                           read_only_args=[nr_addr])
                        mSem[nr_word] = Int32(0)
                        cute.arch.fence_acq_rel_gpu()             # acquire by the polling thread only, before the barrier
                    cute.arch.barrier(barrier_id=1, number_of_threads=128)
                    if cutlass.const_expr(IKET):
                        _iket.range_pop()
                if cutlass.const_expr(self.rsm and (self.rsm_mma or self.rsm_w3)):
                    cute.arch.mbarrier_wait(bar_inv, 0)
                    sS = cute.make_tensor(sNorm.iterator,
                                          cute.make_layout((self.cta_m, self.cta_n), stride=(0, 1)))
                    _cx.partition_and_copy(thr_g2r, sS, rS)
                if cutlass.const_expr(self.rsm and not self.rsm_mma and not self.rsm_w3):
                    # DMA_B passed the incoming PDL wait before issuing these TMA
                    # loads. Each bar_full wait makes that stage visible to the
                    # epilog. Its 128 arrivals join MMA's commit before the ring
                    # can reuse this slot. No hidden global load or cross-CTA wait.
                    lane = cute.arch.lane_idx()
                    bn = cute.size(sB, mode=[0, 0])
                    bk = cute.size(sB, mode=[0, 1])
                    if cutlass.const_expr(self.rsm_vec):
                        TPR = 128 // self.cta_n                  # epilogue threads per decode row (8 at M = 9, 16 at M <= 8)
                        CPT = (self.cta_k // 8) // TPR           # 16-byte chunks per thread per stage (4 / 2)
                        rr = epi_tid // TPR
                        sub = epi_tid - rr * TPR
                        offs0 = []
                        for j in cutlass.range_constexpr(CPT):
                            k0 = (sub + j * TPR) * 8
                            offs0.append(cute.crd2idx(((rr % bn, k0 % bk), rr // bn, k0 // bk, 0), sB.layout))
                        k0s = (sub) * 8
                        st_stride = cute.crd2idx(((rr % bn, k0s % bk), rr // bn, k0s // bk, 1), sB.layout) - offs0[0]
                        sqv = Float32(0.0)
                        phase = Int32(0)
                        for kt in cutlass.range(k_tiles, unroll=1):
                            st = kt % STAGES
                            cute.arch.mbarrier_wait(bar_full + st, phase)
                            sbase = st * st_stride
                            for j in cutlass.range_constexpr(CPT):
                                xv = cute.make_rmem_tensor((8,), BFloat16)
                                cute.autovec_copy(cute.make_tensor((sB.iterator + (offs0[j] + sbase)).align(16),
                                                                   cute.make_layout((8,))), xv)
                                for c in cutlass.range_constexpr(8):
                                    v = xv[c].to(Float32)
                                    sqv = sqv + v * v
                            cute.arch.mbarrier_arrive(bar_empty + st)
                            if st == STAGES - 1:
                                phase = phase ^ 1
                        # the TPR consecutive lanes of a row: xor 1 .. TPR / 2
                        for off in cutlass.range_constexpr(TPR.bit_length() - 1):
                            sqv = sqv + cute.arch.shuffle_sync_bfly(sqv, offset=1 << off, mask=-1, mask_and_clamp=31)
                        if sub == 0:
                            sNorm[rr] = sqv
                    else:
                        sums = cute.make_rmem_tensor((self.cta_n // 4,), Float32)
                        sums.fill(0.0)
                        phase = Int32(0)
                        for kt in cutlass.range(k_tiles, unroll=1):
                            st = kt % STAGES
                            cute.arch.mbarrier_wait(bar_full + st, phase)
                            for ri in cutlass.range_constexpr(self.cta_n // 4):
                                mi = warp_idx - 4 + ri * 4
                                for j in cutlass.range_constexpr(self.cta_k // 32):
                                    kk = lane + j * 32
                                    val = sB[((mi % bn, kk % bk), mi // bn, kk // bk, st)].to(Float32)
                                    sums[ri] = sums[ri] + val * val
                            cute.arch.mbarrier_arrive(bar_empty + st)
                            if st == STAGES - 1:
                                phase = phase ^ 1
                        for ri in cutlass.range_constexpr(self.cta_n // 4):
                            sq = sums[ri]
                            for off in cutlass.range_constexpr(5):
                                sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=1 << off,
                                                                      mask=-1, mask_and_clamp=31)
                            if lane == 0:
                                sNorm[warp_idx - 4 + ri * 4] = sq
                    cute.arch.mbarrier_arrive(bar_inv)
                    cute.arch.mbarrier_wait(bar_inv, 0)
                    sS = cute.make_tensor(sNorm.iterator,
                                          cute.make_layout((self.cta_m, self.cta_n), stride=(0, 1)))
                    _cx.partition_and_copy(thr_g2r, sS, rS)
                if cutlass.const_expr(self.rfold):
                    self.rfold_rows(warp_idx, mX, mSw)
                    # release the S stores to the CTA (mbarrier arrive = .cta release; the
                    # rS copy's loads sit behind the acquire of the wait)
                    cute.arch.mbarrier_arrive(bar_inv)
                    cute.arch.mbarrier_wait(bar_inv, 0)
                if cutlass.const_expr(self.ln2q == 2):
                    lane = cute.arch.lane_idx()
                    if cutlass.const_expr(self.q2_ea == 2):
                        TPR = 128 // self.cta_n
                        CPT = (self.cta_k // 8) // TPR
                        bn = cute.size(sB, mode=[0, 0])
                        bk = cute.size(sB, mode=[0, 1])
                        rr = epi_tid // TPR
                        sub = epi_tid - rr * TPR
                        offs0 = []
                        for j in cutlass.range_constexpr(CPT):
                            k0 = (sub + j * TPR) * 8
                            offs0.append(cute.crd2idx(((rr % bn, k0 % bk), rr // bn, k0 // bk, 0), sB.layout))
                        k0s = sub * 8
                        st_stride = cute.crd2idx(((rr % bn, k0s % bk), rr // bn, k0s // bk, 1), sB.layout) - offs0[0]
                        sqv = Float32(0.0)
                        qphase = Int32(0)
                        for kt in cutlass.range(k_tiles, unroll=1):
                            st = kt % STAGES
                            cute.arch.mbarrier_wait(bar_full + st, qphase)
                            sbase = st * st_stride
                            for j in cutlass.range_constexpr(CPT):
                                xv = cute.make_rmem_tensor((8,), BFloat16)
                                cute.autovec_copy(cute.make_tensor((sB.iterator + (offs0[j] + sbase)).align(16),
                                                                   cute.make_layout((8,))), xv)
                                for c in cutlass.range_constexpr(8):
                                    v = xv[c].to(Float32)
                                    sqv = sqv + v * v
                            cute.arch.mbarrier_arrive(bar_empty + st)
                            if st == STAGES - 1:
                                qphase = qphase ^ 1
                        for off in cutlass.range_constexpr(TPR.bit_length() - 1):
                            sqv = sqv + cute.arch.shuffle_sync_bfly(sqv, offset=1 << off, mask=-1, mask_and_clamp=31)
                        if sub == 0:
                            sNormQ[rr] = cute.math.rsqrt(sqv / Float32(float(self.ln2q_q)) + Float32(self.ln2q_eps))
                    elif cutlass.const_expr(self.q2_ea == 1):
                        ewarp = warp_idx - 4
                        for g0 in cutlass.range_constexpr(0, self.rows, 4):
                            g1 = min(g0 + 4, self.rows)
                            xqs = []
                            for mi in cutlass.range_constexpr(g0, g1):
                                for j in cutlass.range_constexpr(2):
                                    xv = cute.make_rmem_tensor((8,), BFloat16)
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            (mX.iterator + (mi * self.ln2q_w + epi_tid * 16 + j * 8)).align(16),
                                            cute.make_layout((8,))), xv)
                                    xqs.append(xv)
                            for mi in cutlass.range_constexpr(g0, g1):
                                sqq = Float32(0.0)
                                for j in cutlass.range_constexpr(2):
                                    for c in cutlass.range_constexpr(8):
                                        v = xqs[(mi - g0) * 2 + j][c].to(Float32)
                                        sqq = sqq + v * v
                                for off in cutlass.range_constexpr(5):
                                    sqq = sqq + cute.arch.shuffle_sync_bfly(sqq, offset=1 << off,
                                                                          mask=-1, mask_and_clamp=31)
                                if lane == 0:
                                    sLn2[mi * 4 + ewarp] = sqq
                        cute.arch.barrier(barrier_id=1, number_of_threads=128)
                        if epi_tid < self.rows:
                            totq = ((sLn2[epi_tid * 4] + sLn2[epi_tid * 4 + 1]) + sLn2[epi_tid * 4 + 2]) + sLn2[epi_tid * 4 + 3]
                            sNormQ[epi_tid] = cute.math.rsqrt(totq / Float32(float(self.ln2q_q)) + Float32(self.ln2q_eps))
                    else:
                        for mi in cutlass.range_constexpr(self.rows):
                            if warp_idx - 4 == mi % 4:
                                xrs = []
                                for j in cutlass.range_constexpr(self.ln2q_q // 256):
                                    xv = cute.make_rmem_tensor((8,), BFloat16)
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            (mX.iterator + (mi * self.ln2q_w + j * 256 + lane * 8)).align(16),
                                            cute.make_layout((8,))), xv)
                                    xrs.append(xv)
                                sqq = Float32(0.0)
                                for j in cutlass.range_constexpr(self.ln2q_q // 256):
                                    for c in cutlass.range_constexpr(8):
                                        v = xrs[j][c].to(Float32)
                                        sqq = sqq + v * v
                                for off in cutlass.range_constexpr(5):
                                    sqq = sqq + cute.arch.shuffle_sync_bfly(sqq, offset=1 << off,
                                                                          mask=-1, mask_and_clamp=31)
                                if lane == 0:
                                    sNormQ[mi] = cute.math.rsqrt(
                                        sqq / Float32(float(self.ln2q_q)) + Float32(self.ln2q_eps))
                    cute.arch.barrier(barrier_id=1, number_of_threads=128)
                    sSQ = cute.make_tensor(sNormQ.iterator,
                                           cute.make_layout((self.cta_m, self.cta_n), stride=(0, 1)))
                    _cx.partition_and_copy(thr_g2r, sSQ, rS)
                if cutlass.const_expr(self.ln2q == 1):
                    if epi_tid == 0:
                        while cute.arch.atomic_add(mSem.iterator + (self.ln2q_ready + bidx), Int32(0),
                                                   sem="acquire", scope="gpu") == Int32(0):
                            pass
                        mSem[self.ln2q_ready + bidx] = Int32(0)   # re-arm for the next call / replay
                    cute.arch.barrier(barrier_id=1, number_of_threads=128)
                    cute.arch.fence_acq_rel_gpu()                 # acquire the norm CTAs' invq stores
                if cutlass.const_expr(not self.rsm and self.ln2q != 2):
                    gS = cute.local_tile(mS, (self.cta_m, self.cta_n), (bidx, 0, bidz))
                    gS_epi = cute.flat_divide(gS, epi_tile)
                    _cx.partition_and_copy(thr_g2r, gS_epi[None, None, 0, 0], rS)
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("ue_acc_wait")              # waiting for the MMA's final commit
            cute.arch.mbarrier_wait(bar_mma_epi, 0)          # accumulator ready
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("ue_store")                 # TMEM -> RMEM, (split-K combine), BF16, st.global
            _cx.partition_and_copy(thr, acc_view, rAcc)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.mbarrier_arrive(bar_tmem)              # phase 1: MMA may dealloc
            if cutlass.const_expr(self.ksplit > 1 and self.uks_dsmem):
                n_el = self.cta_m * self.cta_n // 128
                assert cute.size(rl) == n_el, 'uks_dsmem: the epilogue fragment is not cta_m * cta_n / 128 elements per thread'
                ds_rank = cute.arch.block_idx_in_cluster()
                if ds_rank > Int32(0):
                    # the DSL's dsmem pointer tensors do not load / store (compile-dsmem1.log); st.shared::cluster by PTX,
                    # one f32 per element: the mapped pointer's integer is the 32-bit shared::cluster window address
                    ds_ptr = cute.arch.map_dsmem_ptr(sPl.iterator + (((ds_rank - 1) * 128 + epi_tid) * n_el), Int32(0))
                    ds_addr = ds_ptr.toint()
                    for i in cutlass.range_constexpr(n_el):
                        cute.arch.inline_ptx("st.shared::cluster.f32 [{$r0}], {$r1};",
                                             read_only_args=[ds_addr + Int32(4 * i), rAcc[i]])
                    cute.arch.cluster_arrive()                   # release: the plane stores precede the arrive
                else:
                    cute.arch.cluster_arrive()
                    cute.arch.cluster_wait()                     # acquire: every pusher's plane has landed
                    for s in cutlass.range_constexpr(1, self.ksplit):
                        for i in cutlass.range_constexpr(n_el):
                            rAcc[i] = rAcc[i] + sPl[((s - 1) * 128 + epi_tid) * n_el + i]
                    if cutlass.const_expr(self.nscale):
                        rAcc.store(rAcc.load() * rS.load())
                    rD.store(rAcc.load().to(mC.element_type))
                    _cx.partition_and_copy(thr, rD, gD_epi[None, None, 0, 0])
            if cutlass.const_expr(self.ksplit > 1 and not self.uks_dsmem):
                tile_id = bidz * Int32(self.blocks) + bidx
                gP = mP[None, None, None, tile_id]
                tiled_p = cute.make_tiled_copy_D(
                    cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32), tc_copy)
                thr_p = tiled_p.get_slice(epi_tid)
                rP = _cx.allocate(Float32, cute.AddressSpace.rmem, rl, alignment=32)
                if cutlass.const_expr(getattr(self, 'gpush', False)):
                    pv = cute.make_rmem_tensor((4,), Int32)       # gpush: allocated before the dynamic combine branch
                _cx.partition_and_copy(thr_p, rAcc, gP[None, None, bidy])
                if cutlass.const_expr(self.rsm):
                    _cx.partition_and_copy(thr_p, rS, gP[None, None, self.ksplit + bidy])
                if cutlass.const_expr(self.cta_combine):
                    old = cta_arrive(mSem, tile_id, epi_tid, sVote)
                else:
                    old = cute.arch.atomic_add(mSem.iterator + (tile_id * 128 + epi_tid), Int32(1),
                                               sem="acq_rel", scope="gpu")
                if old == self.ksplit - 1:                   # this thread arrived last: combine
                    if cutlass.const_expr(self.uks_par):
                        rPs = []
                        for s in cutlass.range_constexpr(self.ksplit):
                            rPs.append(_cx.allocate(Float32, cute.AddressSpace.rmem, rl, alignment=32))
                            _cx.partition_and_copy(thr_p, gP[None, None, s], rPs[s])
                        if cutlass.const_expr(self.rsm):
                            rSs = []
                            for s in cutlass.range_constexpr(self.ksplit):
                                rSs.append(_cx.allocate(Float32, cute.AddressSpace.rmem, rl, alignment=32))
                                _cx.partition_and_copy(thr_p, gP[None, None, self.ksplit + s], rSs[s])
                        accp = rPs[0].load()
                        for s in cutlass.range_constexpr(1, self.ksplit):
                            accp = accp + rPs[s].load()
                        rAcc.store(accp)
                        if cutlass.const_expr(self.rsm):
                            accs = rSs[0].load()
                            for s in cutlass.range_constexpr(1, self.ksplit):
                                accs = accs + rSs[s].load()
                            rS.store(accs)
                            for i in cutlass.range_constexpr(cute.size(rS)):
                                rS[i] = cute.math.rsqrt(rS[i] / Float32(float(self.K)) + Float32(self.eps))
                    else:
                        _cx.partition_and_copy(thr_p, gP[None, None, 0], rAcc)
                        for s in cutlass.range_constexpr(self.ksplit - 1):
                            _cx.partition_and_copy(thr_p, gP[None, None, s + 1], rP)
                            rAcc.store(rAcc.load() + rP.load())
                        if cutlass.const_expr(self.rsm):
                            _cx.partition_and_copy(thr_p, gP[None, None, self.ksplit], rS)
                            for s in cutlass.range_constexpr(self.ksplit - 1):
                                _cx.partition_and_copy(thr_p, gP[None, None, self.ksplit + s + 1], rP)
                                rS.store(rS.load() + rP.load())
                            for i in cutlass.range_constexpr(cute.size(rS)):
                                rS[i] = cute.math.rsqrt(rS[i] / Float32(float(self.K)) + Float32(self.eps))
                    if cutlass.const_expr(self.nscale):
                        rAcc.store(rAcc.load() * rS.load())
                    rD.store(rAcc.load().to(mC.element_type))
                    _cx.partition_and_copy(thr, rD, gD_epi[None, None, 0, 0])
                    if cutlass.const_expr(getattr(self, 'gpush', False)):
                        # gpush (solution, qkv N-split v2): the winning CTA (cta_combine: all 128 epilogue threads) holds
                        # the whole 64-column tile -- stage it row-major and multicast every row's 16-byte chunks into
                        # the gather buffer of every rank (allreduce_norm.GatherOp, at column c0 + bidx * 64 of row m),
                        # sanitized (-0.0 -> +0.0: a stored word never equals the sentinel), and rewrite the local `u`
                        # chunk with the same sanitized words (bitwise-identical `u` on every rank). mWk[0] = the
                        # multicast byte base of the gather buffer; mC's pitch is the full width.
                        _cx.partition_and_copy(thr, rD, sPush)
                        cute.arch.barrier(barrier_id=1, number_of_threads=128)
                        CPR = self.cta_m // 8
                        if epi_tid < Int32(self.rows * CPR):
                            pm = epi_tid // CPR
                            pcn = epi_tid - pm * CPR
                            cute.autovec_copy(cute.make_tensor((cute.recast_ptr(sPush.iterator, dtype=Int32)
                                                                + (pm * self.cta_m + pcn * 8) // 2).align(16),
                                                               cute.make_layout((4,))), pv)
                            pw0 = cute.arch.inline_ptx(SANITIZE_BF16X2, write_only_types=[Int32], read_only_args=[pv[0]])
                            pw1 = cute.arch.inline_ptx(SANITIZE_BF16X2, write_only_types=[Int32], read_only_args=[pv[1]])
                            pw2 = cute.arch.inline_ptx(SANITIZE_BF16X2, write_only_types=[Int32], read_only_args=[pv[2]])
                            pw3 = cute.arch.inline_ptx(SANITIZE_BF16X2, write_only_types=[Int32], read_only_args=[pv[3]])
                            gcol = bidx * Int32(self.cta_m) + pcn * 8                 # column within this rank's slice
                            goff = cutlass.Int64(2) * (pm * cutlass.Int64(self.c_pitch) + cutlass.Int64(self.gpush_c0) + gcol)
                            cute.arch.inline_ptx(MULTIMEM_ST_V4, read_only_args=[mWk[0] + goff, pw0, pw1, pw2, pw3])
                            cute.arch.inline_ptx(ST_GLOBAL_V4, read_only_args=[mWk[1] + goff, pw0, pw1, pw2, pw3])   # the local copy, fast
                            laddr = (mC.iterator + (pm * Int32(self.c_pitch) + gcol)).toint()
                            cute.arch.inline_ptx(ST_GLOBAL_V4, read_only_args=[laddr, pw0, pw1, pw2, pw3])
                    if cutlass.const_expr(self.cta_combine):
                        cta_rearm(mSem, tile_id, epi_tid)
                    else:
                        mSem[tile_id * 128 + epi_tid] = Int32(0)  # next call / graph replay
            if cutlass.const_expr(self.ksplit <= 1):
                if cutlass.const_expr(self.nscale):
                    rAcc.store(rAcc.load() * rS.load())
                rD.store(rAcc.load().to(mC.element_type))
                _cx.partition_and_copy(thr, rD, gD_epi[None, None, 0, 0])  # OOB rows auto-predicated on mC's shape
                if cutlass.const_expr(self.kcq):
                    _cx.partition_and_copy(thr, rD, sQk)
                if cutlass.const_expr(self.push):
                    # push (solution): the same BF16 tile, staged in smem and multicast into the seam's slot buffer --
                    # thread t < push_rows * cta_m / 8 pushes 16-byte chunk t % 8 of row t // 8 of this CTA's 64 columns
                    _cx.partition_and_copy(thr, rD, sPush)
                    cute.arch.barrier(barrier_id=1, number_of_threads=128)
                    CPR = self.cta_m // 8                        # 16-byte chunks per row of the tile
                    pv = cute.make_rmem_tensor((4,), Int32)
                    if epi_tid < Int32(self.push_rows * CPR):
                        pm = epi_tid // CPR
                        pcn = epi_tid - pm * CPR
                        cute.autovec_copy(cute.make_tensor((cute.recast_ptr(sPush.iterator, dtype=Int32)
                                                            + (pm * self.cta_m + pcn * 8) // 2).align(16),
                                                           cute.make_layout((4,))), pv)
                        pw0 = cute.arch.inline_ptx(SANITIZE_BF16X2, write_only_types=[Int32], read_only_args=[pv[0]])
                        pw1 = cute.arch.inline_ptx(SANITIZE_BF16X2, write_only_types=[Int32], read_only_args=[pv[1]])
                        pw2 = cute.arch.inline_ptx(SANITIZE_BF16X2, write_only_types=[Int32], read_only_args=[pv[2]])
                        pw3 = cute.arch.inline_ptx(SANITIZE_BF16X2, write_only_types=[Int32], read_only_args=[pv[3]])
                        poff = cutlass.Int64(2) * (pm * cutlass.Int64(self.push_hid) + bidx * cutlass.Int64(self.cta_m) + pcn * 8)
                        paddr = mP[0] + poff
                        cute.arch.inline_ptx(MULTIMEM_ST_V4, read_only_args=[paddr, pw0, pw1, pw2, pw3])
                        if cutlass.const_expr(self.push_local):
                            # local (solution): the same words into this rank's own-copy buffer (plain store)
                            cute.arch.inline_ptx(ST_GLOBAL_V4, read_only_args=[mP[1] + poff, pw0, pw1, pw2, pw3])
                    PFB = 1 + int(self.push_local)
                    for r in cutlass.range_constexpr(self.npf):
                        # pf (solution): this CTA's share of region r -- chunk c of nchunks, CTA bidx takes c = bidx + blocks * i
                        pf_base = mP[PFB + 2 * r]
                        pf_n = Int32(mP[PFB + 1 + 2 * r] // cutlass.Int64(2048))
                        pf_c = Int32(bidx) + Int32(self.blocks) * epi_tid
                        if pf_c < pf_n:
                            cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], 2048;",
                                                 read_only_args=[pf_base + cutlass.Int64(2048) * pf_c.to(cutlass.Int64)])
            if cutlass.const_expr(self.ln2f):
                self.ln2f_epilog(epi_tid, bidx, mX, mS, mSw, mCS, mPos, mKV, mSem, sLn, sLnVote)
            if cutlass.const_expr(IKET):
                _iket.range_pop()

        if cutlass.const_expr(self.kcq):
            if cutlass.const_expr(IKET):
                _iket.range_push("ug_kcq")
            cute.arch.barrier()                                   # the tile is in sQk; every warp is past its role
            if kq_s == 3:
                mrow = tidx // 8                                  # thread -> (decode row, 8 columns = 4 pairs)
                cg = tidx - mrow * 8
                if mrow < self.rows:
                    xv = cute.make_rmem_tensor((8,), BFloat16)
                    cute.autovec_copy(cute.make_tensor((sQk.iterator + (mrow * self.cta_m + cg * 8)).align(16),
                                                       cute.make_layout((8,))), xv)
                    if cutlass.const_expr(self.cache_rows < self.rows):
                        p = mPos[mrow if mrow < self.cache_rows else Int32(self.cache_rows - 1)].to(Int32)   # m1_nopad
                    else:
                        p = mPos[mrow].to(Int32)
                    r8 = cute.make_rmem_tensor((8,), Float8E4M3FN)
                    for i in cutlass.range_constexpr(4):
                        j = cg * 4 + i                            # pair index = rope column // 2
                        cosv = mCS[p * self.kcq_rope + j]
                        sinv = mCS[p * self.kcq_rope + self.kcq_rope // 2 + j]
                        x0 = xv[2 * i].to(Float32)
                        x1 = xv[2 * i + 1].to(Float32)
                        r8[2 * i] = (x0 * cosv - x1 * sinv).to(Float8E4M3FN)
                        r8[2 * i + 1] = (x0 * sinv + x1 * cosv).to(Float8E4M3FN)
                    cute.autovec_copy(r8, cute.make_tensor(
                        (mR8.iterator + ((mrow * self.kcq_H + kq_h) * self.kcq_rope + cg * 8)).align(8),
                        cute.make_layout((8,))))
            else:
                idc = thrb.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
                c00 = idc[((0, 0), 0, 0)]
                c11 = idc[((1, 1), 0, 0)]
                m0, n0 = c00[0], c00[1]
                m1, n1 = c11[0], c11[1]
                rBs = []
                for rg in cutlass.range_constexpr(self.kcq_rg):
                    mat = cute.make_tensor(sQk.iterator + rg * (MMA_ROWS_B * self.cta_m),
                                           cute.make_layout((MMA_ROWS_B, self.cta_m), stride=(self.cta_m, 1)))
                    for ks in cutlass.range_constexpr(self.kcq_ks):
                        b4 = cute.make_rmem_tensor((4,), BFloat16)
                        rB = cute.make_tensor(b4.iterator, cute.make_layout(((2, 2), 1, 1)))
                        srcB = thrb.partition_B(cute.local_tile(mat, (MMA_ROWS_B, BF_K), (0, ks)))
                        if rg * MMA_ROWS_B + kq_lane // 4 < self.rows:
                            cute.autovec_copy(srcB, rB)
                        else:
                            b4.fill(0.0)                          # padded decode rows: never stored, kept finite
                        rBs.append(rB)
                kq_fr2 = []
                for i in cutlass.range_constexpr(self.kcq_lt):    # branch (a join-crossing list must not change length)
                    if cutlass.const_expr((self.kcq_lazy and i == self.kcq_lt // 2) or (self.kcq_pf and i == 0)):
                        for kq_i in cutlass.range_constexpr(0 if self.kcq_pf else self.kcq_lt // 2, self.kcq_lt):
                            for kq_k in cutlass.range_constexpr(self.kcq_ks):
                                kq_wt = kq_h * self.kcq_tiles + (warp_idx * self.kcq_lt + kq_i)
                                kq_kb = kq_se * self.kcq_ks + kq_k
                                kq_a8 = cute.make_rmem_tensor((8,), BFloat16)
                                kq_rA = cute.make_tensor(kq_a8.iterator, cute.make_layout(((2, 2, 2), 1, 1)))
                                kq_srcA = cute.make_tensor((mWk.iterator + ((kq_wt * self.kcq_KB + kq_kb) * WARP + kq_lane) * 8).align(16),
                                                           cute.make_layout(((2, 2, 2), 1, 1)))
                                cute.autovec_copy(kq_srcA, kq_rA)
                                kq_fr2.append(kq_rA)
                    lt = warp_idx * self.kcq_lt + i
                    for rg in cutlass.range_constexpr(self.kcq_rg):
                        c4 = cute.make_rmem_tensor((4,), Float32)
                        rC = cute.make_tensor(c4.iterator, cute.make_layout(((2, 2), 1, 1)))
                        c4.fill(0.0)
                        for ks in cutlass.range_constexpr(self.kcq_ks):
                            if cutlass.const_expr(self.kcq_pf):
                                cute.gemm(tmb, rC, kq_fr2[i * self.kcq_ks + ks], rBs[rg * self.kcq_ks + ks], rC)
                            elif cutlass.const_expr(self.kcq_lazy and i >= self.kcq_lt // 2):
                                cute.gemm(tmb, rC, kq_fr2[(i - self.kcq_lt // 2) * self.kcq_ks + ks], rBs[rg * self.kcq_ks + ks], rC)
                            else:
                                cute.gemm(tmb, rC, kq_fr[i * self.kcq_ks + ks], rBs[rg * self.kcq_ks + ks], rC)
                        g0 = rg * MMA_ROWS_B + n0                 # decode rows of this lane's accumulators
                        g1 = rg * MMA_ROWS_B + n1
                        l0 = lt * MMA_ROWS_A + m0                 # latent columns
                        l1 = lt * MMA_ROWS_A + m1
                        o0 = ((g0 * 3 + kq_s) * self.kcq_H + kq_h) * self.kcq_lat
                        o1 = ((g1 * 3 + kq_s) * self.kcq_H + kq_h) * self.kcq_lat
                        if g0 < self.rows:
                            mP3[o0 + l0] = rC[((0, 0), 0, 0)]
                            mP3[o0 + l1] = rC[((0, 1), 0, 0)]
                        if g1 < self.rows:
                            mP3[o1 + l0] = rC[((1, 0), 0, 0)]
                            mP3[o1 + l1] = rC[((1, 1), 0, 0)]
            if cutlass.const_expr(IKET):
                _iket.range_pop()                                 # ug_kcq
        if cutlass.const_expr(self.uks_dsmem):
            if warp_idx < Int32(4):
                cute.arch.cluster_arrive()                        # uks_dsmem: the non-epilogue warps' arrival (the epilogue warps arrive in their combine)
        if cutlass.const_expr(IKET):
            _iket.range_pop()                                     # ug_life

    @cute.jit
    def rfold_rows(self, warp_idx: Int32, mX: cute.Tensor, mSw: cute.Tensor):
        lane = cute.arch.lane_idx()
        for ri in cutlass.range_constexpr((self.rows + 3) // 4):
            row = warp_idx - Int32(4) + Int32(ri * 4)
            valid = row < Int32(self.rows)
            rowc = row if valid else Int32(self.rows - 1)
            vecs = []
            for j in cutlass.range_constexpr(self.K // 256):
                hv = cute.make_rmem_tensor((8,), BFloat16)
                cute.autovec_copy(cute.make_tensor((mX.iterator + (rowc * self.K + j * 256 + lane * 8)).align(16),
                                                   cute.make_layout((8,))), hv)
                vecs.append(hv)
            ssq = Float32(0.0)
            for j in cutlass.range_constexpr(self.K // 256):
                for c in cutlass.range_constexpr(8):
                    hvv = vecs[j][c].to(Float32)
                    ssq = ssq + hvv * hvv
            for off in cutlass.range_constexpr(5):
                ssq = ssq + cute.arch.shuffle_sync_bfly(ssq, offset=1 << off, mask=-1, mask_and_clamp=31)
            if valid & (lane == 0):
                mSw[rowc] = cute.math.rsqrt(ssq / Float32(float(self.K)) + Float32(self.eps))

    @cute.jit
    def rsm_row_cta_body(self, row: Int32, mX: cute.Tensor, mSw: cute.Tensor, mSem: cute.Tensor):
        """rsm_cta v4 (TUNE rsm=9 / rsm_ctav=4): norm CTA `row` of the qkv split-K launch (see __init__). 256 threads
        x K / 2048 16-byte chunks each, every load in flight at once (12 live registers), FP32 squares, block_sum,
        thread 0 stores rsqrt(sumsq / K + eps) into mSw[row] (RmsNormW's association class, judged by the gates);
        barrier; threads 0 .. blocks * ksplit - 1 fence (gpu scope, cumulative over the barrier) and increment GEMM
        CTA t's READY counter (release). The epilogues poll until the counter reads `rows` and re-arm it to 0."""
        if cutlass.const_expr(IKET):
            _iket.range_push("nc_wait")
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("nc_rows")
        tidx, _, _ = cute.arch.thread_idx()
        smem_nr = cutlass.utils.SmemAllocator()
        buf_nr = smem_nr.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=8)
        CPT = self.K // 2048                                     # 16-byte chunks per thread (3 at K = 6144)
        vecs = []
        for j in cutlass.range_constexpr(CPT):
            hv = cute.make_rmem_tensor((8,), BFloat16)
            if cutlass.const_expr(self.rsm_src_cs):
                src_row = Int32(0)                                   # rsm_src_cs: the one unpadded row for every norm CTA
            else:
                src_row = row
            cute.autovec_copy(cute.make_tensor((mX.iterator + (src_row * self.K + (j * 256 + tidx) * 8)).align(16),
                                               cute.make_layout((8,))), hv)
            vecs.append(hv)
        ssq = Float32(0.0)
        for j in cutlass.range_constexpr(CPT):
            for c in cutlass.range_constexpr(8):
                hvv = vecs[j][c].to(Float32)
                ssq = ssq + hvv * hvv
        tot = block_sum(ssq, buf_nr, 8)
        if tidx == 0:
            mSw[row] = cute.math.rsqrt(tot / Float32(float(self.K)) + Float32(self.eps))
        cute.arch.barrier()                                      # the store is issued (CTA scope) before anyone releases
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("nc_pub")
        if tidx < Int32(self.blocks * self.ksplit):
            cute.arch.fence_acq_rel_gpu()                        # release, cumulative over the barrier-observed store
            cute.arch.atomic_add(mSem.iterator + (self.blocks * 128 + 384 + tidx * Int32(self.nr_stride)), Int32(1),
                                 sem="release", scope="gpu")     # READY[cta] += 1 (rows arrivals in all)
        if cutlass.const_expr(IKET):
            _iket.range_pop()

    @cute.jit
    def rsm_cta_body(self, mX: cute.Tensor, mSw: cute.Tensor, mSem: cute.Tensor):
        if cutlass.const_expr(IKET):
            _iket.range_push("nc_wait")                          # the norm CTA's PDL wait
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("nc_rows")                          # x loads + squares + the row 1/rms stores
        tidx, _, _ = cute.arch.thread_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        if cutlass.const_expr(self.rsm_cta_cp):
            CPL = self.K // 256                                  # 16-byte chunks per lane per row (24 at K = 6144)
            for ri in cutlass.range_constexpr((self.rows + 7) // 8):
                row = warp + Int32(ri * 8)
                valid = row < Int32(self.rows)
                rowc = row if valid else Int32(self.rows - 1)
                src_v = cute.make_tensor((mX.iterator + (rowc * self.K + lane * 8)).align(16),
                                         cute.make_layout((8, CPL), stride=(1, 256)))
                frag = cute.make_rmem_tensor((8, CPL), BFloat16)
                cute.autovec_copy(src_v, frag)
                ssq = Float32(0.0)
                for j in cutlass.range_constexpr(CPL):
                    for c in cutlass.range_constexpr(8):
                        hvv = frag[(c, j)].to(Float32)
                        ssq = ssq + hvv * hvv
                for off in cutlass.range_constexpr(5):
                    ssq = ssq + cute.arch.shuffle_sync_bfly(ssq, offset=1 << off, mask=-1, mask_and_clamp=31)
                if valid & (lane == 0):
                    mSw[rowc] = cute.math.rsqrt(ssq / Float32(float(self.K)) + Float32(self.eps))
        elif cutlass.const_expr(self.rsm_cta_wide):
            smem_nc = cutlass.utils.SmemAllocator()
            buf_nc = smem_nc.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=8)
            CPP = self.K // 2048                                 # 16-byte chunks per thread per row
            for row in cutlass.range_constexpr(self.rows):
                vecs = []
                for j in cutlass.range_constexpr(CPP):
                    hv = cute.make_rmem_tensor((8,), BFloat16)
                    cute.autovec_copy(cute.make_tensor((mX.iterator + (row * self.K + (j * 256 + tidx) * 8)).align(16),
                                                       cute.make_layout((8,))), hv)
                    vecs.append(hv)
                ssq = Float32(0.0)
                for j in cutlass.range_constexpr(CPP):
                    for c in cutlass.range_constexpr(8):
                        hvv = vecs[j][c].to(Float32)
                        ssq = ssq + hvv * hvv
                tot = block_sum(ssq, buf_nc, 8)
                if tidx == 0:
                    mSw[row] = cute.math.rsqrt(tot / Float32(float(self.K)) + Float32(self.eps))
        else:
            for ri in cutlass.range_constexpr((self.rows + 7) // 8):
                row = warp + Int32(ri * 8)
                valid = row < Int32(self.rows)
                rowc = row if valid else Int32(self.rows - 1)
                vecs = []
                for j in cutlass.range_constexpr(self.K // 256):
                    hv = cute.make_rmem_tensor((8,), BFloat16)
                    cute.autovec_copy(cute.make_tensor((mX.iterator + (rowc * self.K + j * 256 + lane * 8)).align(16),
                                                       cute.make_layout((8,))), hv)
                    vecs.append(hv)
                ssq = Float32(0.0)
                for j in cutlass.range_constexpr(self.K // 256):
                    for c in cutlass.range_constexpr(8):
                        hvv = vecs[j][c].to(Float32)
                        ssq = ssq + hvv * hvv
                for off in cutlass.range_constexpr(5):
                    ssq = ssq + cute.arch.shuffle_sync_bfly(ssq, offset=1 << off, mask=-1, mask_and_clamp=31)
                if valid & (lane == 0):
                    mSw[rowc] = cute.math.rsqrt(ssq / Float32(float(self.K)) + Float32(self.eps))
        cute.arch.barrier()                                      # every row's 1/rms is stored (CTA scope)
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("nc_pub")                           # fence + the READY stores
        if tidx < Int32(self.blocks * self.ksplit):
            cute.arch.fence_acq_rel_gpu()                        # release: cumulative over the barrier-observed stores
            mSem[self.blocks * 128 + 384 + tidx * Int32(self.nr_stride)] = Int32(1)   # READY[cta], one thread per GEMM CTA
        if cutlass.const_expr(IKET):
            _iket.range_pop()

    @cute.jit
    def ln2q_body(self, pb: Int32, u: cute.Tensor, invq: cute.Tensor, nw: cute.Tensor,
                  cos_sin: cute.Tensor, pos: cute.Tensor, kv8: cute.Tensor, sem: cute.Tensor):
        """        Every cast and store formula is `LatentNorms2W`'s, and each thread covers the same four consecutive
        columns it does. What differs is the SUM ASSOCIATION: this block has 8 warps where `ln2w = 512` has
        16, so the q half's per-thread run is 8 squares instead of 4 and the block reduction combines 8 warp
        partials instead of 16. Same deviation class as `LatentNorms2W` itself against `LatentNorms2`, judged
        by the precision report — NOT bit-identical, and the gates decide it.
        """
        # v1: 2 * rows CTAs, pb = 2 m + (0 q | 1 kv). v2: `rows` CTAs, kv only — every GEMM CTA
        # computes the q 1/rms itself, so no cross-CTA publication is needed at all.
        if cutlass.const_expr(self.ln2q == 2):
            m = pb
            is_q = cutlass.Boolean(False)
        else:
            m = pb // 2
            is_q = (pb - m * 2) == 0
        if cutlass.const_expr(self.cache_rows < self.rows):
            mp = m if m < self.cache_rows else Int32(self.cache_rows - 1)
            writes = m < self.cache_rows
        else:
            mp = m
            writes = cutlass.Boolean(True)
        W = 8                                                    # warps at 256 threads
        smem = cutlass.utils.SmemAllocator()
        buf_ss = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=8)
        tidx, _, _ = cute.arch.thread_idx()
        if cutlass.const_expr(getattr(self, 'gpoll', False)):
            # gpoll (solution, qkv N-split v3): `u` is the local gather buffer; this row's kv | rope chunks arrive from
            # the ranks' root GEMMs -- poll them (one 16-byte chunk per thread) instead of waiting for a gather grid
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_launch_dependents()
            NKC = (self.ln2q_w - self.ln2q_q) // 8
            if tidx < Int32(NKC):
                ga = (u.iterator + (m * self.ln2q_w + self.ln2q_q + tidx * 8)).toint()
                gp_bad = Int32(1)
                while gp_bad != Int32(0):
                    g0, g1, g2, g3 = cute.arch.inline_ptx(LD_RELAXED_GPU_V4, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[ga])
                    gp_bad = cute.arch.inline_ptx(WORD_HAS_SENT, write_only_types=[Int32], read_only_args=[g0]) \
                           | cute.arch.inline_ptx(WORD_HAS_SENT, write_only_types=[Int32], read_only_args=[g1]) \
                           | cute.arch.inline_ptx(WORD_HAS_SENT, write_only_types=[Int32], read_only_args=[g2]) \
                           | cute.arch.inline_ptx(WORD_HAS_SENT, write_only_types=[Int32], read_only_args=[g3])
                    if gp_bad != Int32(0):
                        cute.arch.inline_ptx(NANOSLEEP_100)
            cute.arch.barrier()
        else:
            pdl_start()                                          # wait on gemm_qkv, then fire dependents
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        if is_q:
            # lane l of warp w owns the four columns of groups (w * GPW + j); GPW = 2 at 256 threads
            GPW = (self.ln2q_q // 128) // W
            xvs = []
            sq = Float32(0.0)
            for j in cutlass.range_constexpr(GPW):
                k0 = (warp * GPW + j) * 128 + lane * 4
                xv = cute.make_rmem_tensor((4,), BFloat16)
                cute.autovec_copy(cute.make_tensor((u.iterator + m * self.ln2q_w + k0).align(8),
                                                   cute.make_layout((4,))), xv)
                for c in cutlass.range_constexpr(4):
                    v = xv[c].to(Float32)
                    xvs.append(v)
                    sq = sq + v * v
            tot = block_sum(sq, buf_ss, W)
            r = cute.math.rsqrt(tot / Float32(float(self.ln2q_q)) + Float32(self.ln2q_eps))
            if tidx == 0:
                invq[m] = r                                      # qfold: only the per-row 1/rms
        else:
            KT = self.ln2q_k // 4
            is_kv = (tidx < KT) & writes
            kt = tidx if (tidx < KT) else 0
            c0 = self.ln2q_q + kt * 4
            xv = cute.make_rmem_tensor((4,), BFloat16)
            cute.autovec_copy(cute.make_tensor((u.iterator + m * self.ln2q_w + c0).align(8),
                                               cute.make_layout((4,))), xv)
            sq = Float32(0.0)
            for c in cutlass.range_constexpr(4):
                v = xv[c].to(Float32)
                sq = sq + v * v
            sq = sq if is_kv else Float32(0.0)
            tot = block_sum(sq, buf_ss, W)
            r = cute.math.rsqrt(tot / Float32(float(self.ln2q_k)) + Float32(self.ln2q_eps))
            p = pos[mp].to(Int32)
            # rope: pair (2j, 2j+1); row and region bases are even, so the partner is i ^ 1
            is_r = (tidx >= KT) & (tidx < KT + self.ln2q_rope) & writes
            rc = (tidx - KT) if is_r else 0
            i0 = m * self.ln2q_w + self.ln2q_q + self.ln2q_k + rc
            x0 = u[i0].to(Float32)
            other = u[i0 ^ 1].to(Float32)
            j = rc >> 1
            cosv = cos_sin[p * self.ln2q_rope + j]
            sinv = cos_sin[p * self.ln2q_rope + self.ln2q_rope // 2 + j]
            rot = (x0 * cosv - other * sinv) if (rc & 1) == 0 else (other * sinv + x0 * cosv)
            if is_kv:
                nv = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((nw.iterator + c0).align(16),
                                                   cute.make_layout((4,))), nv)
                for c in cutlass.range_constexpr(4):
                    y = ((xv[c].to(Float32) * r) * nv[c]).to(BFloat16).to(Float32)
                    kv8[p * self.ln2q_row + kt * 4 + c] = y.to(Float8E4M3FN)
            if is_r:
                kv8[p * self.ln2q_row + self.ln2q_k + rc] = rot.to(Float8E4M3FN)
        if cutlass.const_expr(self.ln2q == 1):
            if is_q:
                cute.arch.fence_acq_rel_gpu()                    # release this CTA's invq store
            cute.arch.barrier()
            if is_q and tidx == 0:
                old = cute.arch.atomic_add(sem.iterator + self.ln2q_count, Int32(1),
                                           sem="acq_rel", scope="gpu")
                if old == self.rows - 1:                         # every row's 1/rms is published
                    sem[self.ln2q_count] = Int32(0)              # re-arm for the next call / replay
                    for b in cutlass.range(self.blocks, unroll=1):
                        cute.arch.atomic_add(sem.iterator + (self.ln2q_ready + b), Int32(1),
                                             sem="release", scope="gpu")

    @cute.jit
    def ln2f_epilog(self, epi_tid: Int32, bidx: Int32, u: cute.Tensor, nw: cute.Tensor, invq: cute.Tensor,
                    cos_sin: cute.Tensor, pos: cute.Tensor, kv8: cute.Tensor, sem: cute.Tensor,
                    sPart: cute.Tensor, sVote: cute.Tensor):
        lane = epi_tid % WARP
        warp = epi_tid // WARP
        done = self.blocks * 128                                # the tile / region counters follow the per-thread slots
        cute.arch.fence_acq_rel_gpu()                           # release this thread's stores of the tile
        cute.arch.barrier(barrier_id=1, number_of_threads=128)
        if epi_tid == 0:
            role = Int32(0)
            old = cute.arch.atomic_add(sem.iterator + (done + bidx), Int32(1), sem="acq_rel", scope="gpu")
            if old == self.ksplit - 1:                          # the tile's last split CTA: its stores are all published
                sem[done + bidx] = Int32(0)                     # re-arm for the next call / graph replay
                isq = bidx < self.q_tiles
                g = Int32(0) if isq else Int32(1)
                n_g = Int32(self.q_tiles) if isq else Int32(self.blocks - self.q_tiles)
                old2 = cute.arch.atomic_add(sem.iterator + (done + self.blocks + g), Int32(1), sem="acq_rel", scope="gpu")
                if old2 == n_g - 1:                             # the region's last tile: this CTA finishes the region
                    sem[done + self.blocks + g] = Int32(0)
                    role = g + 1
            sVote[0] = role
        cute.arch.barrier(barrier_id=1, number_of_threads=128)
        role = sVote[0]
        if role == 1:
            # ---- region q: 1/rms of u[m, 0:2048] for every row. Thread t holds columns 16 t .. 16 t + 15 of every
            # row (two 16-byte loads per row, all in flight), warp butterfly, four warp partials in fixed order.
            cute.arch.fence_acq_rel_gpu()                       # acquire: the other CTAs' published stores
            xs = []
            for m in cutlass.range_constexpr(self.rows):
                for j in cutlass.range_constexpr(2):
                    xv = cute.make_rmem_tensor((8,), BFloat16)
                    cute.autovec_copy(cute.make_tensor((u.iterator + (m * self.n_out + epi_tid * 16 + j * 8)).align(16),
                                                       cute.make_layout((8,))), xv)
                    xs.append(xv)
            for m in cutlass.range_constexpr(self.rows):
                sq = Float32(0.0)
                for j in cutlass.range_constexpr(2):
                    for c in cutlass.range_constexpr(8):
                        v = xs[m * 2 + j][c].to(Float32)
                        sq = sq + v * v
                w = cute.arch.warp_reduction(sq, operator.add)
                if lane == 0:
                    sPart[m * 4 + warp] = w
            cute.arch.barrier(barrier_id=1, number_of_threads=128)
            if epi_tid < self.rows:
                tot = ((sPart[epi_tid * 4] + sPart[epi_tid * 4 + 1]) + sPart[epi_tid * 4 + 2]) + sPart[epi_tid * 4 + 3]
                invq[epi_tid] = cute.math.rsqrt(tot / Float32(float(self.ln2_q)) + Float32(self.eps))
        if role == 2:
            # ---- region kv | rope: LatentNorms2W.k_body for `cache_rows` rows. Thread t holds the four k latent
            # columns 4 t .. 4 t + 3 (one 8-byte load per row) and, for t < 32, the rope PAIR (2 t, 2 t + 1); every
            # load (u, nw, positions, cos / sin) is issued before the reductions.
            cute.arch.fence_acq_rel_gpu()
            xvs = []
            for m in cutlass.range_constexpr(self.cache_rows):
                xv = cute.make_rmem_tensor((4,), BFloat16)
                cute.autovec_copy(cute.make_tensor((u.iterator + (m * self.n_out + self.ln2_q + epi_tid * 4)).align(8),
                                                   cute.make_layout((4,))), xv)
                xvs.append(xv)
            nv = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((nw.iterator + (self.ln2_q + epi_tid * 4)).align(16),
                                               cute.make_layout((4,))), nv)
            is_r = epi_tid < self.ln2_rope // 2
            rj = epi_tid if is_r else Int32(0)
            rvs = []
            ps = []
            cs = []
            sn = []
            for m in cutlass.range_constexpr(self.cache_rows):
                p = pos[m].to(Int32)
                ps.append(p)
                rv = cute.make_rmem_tensor((2,), BFloat16)
                cute.autovec_copy(cute.make_tensor((u.iterator + (m * self.n_out + self.ln2_q + self.ln2_kv + rj * 2)).align(4),
                                                   cute.make_layout((2,))), rv)
                rvs.append(rv)
                cs.append(cos_sin[p * self.ln2_rope + rj])
                sn.append(cos_sin[p * self.ln2_rope + self.ln2_rope // 2 + rj])
            for m in cutlass.range_constexpr(self.cache_rows):
                sq = Float32(0.0)
                for c in cutlass.range_constexpr(4):
                    v = xvs[m][c].to(Float32)
                    sq = sq + v * v
                w = cute.arch.warp_reduction(sq, operator.add)
                if lane == 0:
                    sPart[m * 4 + warp] = w
            cute.arch.barrier(barrier_id=1, number_of_threads=128)
            for m in cutlass.range_constexpr(self.cache_rows):
                tot = ((sPart[m * 4] + sPart[m * 4 + 1]) + sPart[m * 4 + 2]) + sPart[m * 4 + 3]
                r = cute.math.rsqrt(tot / Float32(float(self.ln2_kv)) + Float32(self.eps))
                rowb = ps[m] * self.ln2_kv_row
                for c in cutlass.range_constexpr(4):
                    y = ((xvs[m][c].to(Float32) * r) * nv[c]).to(BFloat16).to(Float32)
                    kv8[rowb + epi_tid * 4 + c] = y.to(Float8E4M3FN)
                if is_r:
                    # pair (2 j, 2 j + 1): even = x cos - other sin, odd = other sin + x cos (LatentNorms2W)
                    x0 = rvs[m][0].to(Float32)
                    x1 = rvs[m][1].to(Float32)
                    kv8[rowb + self.ln2_kv + rj * 2] = (x0 * cs[m] - x1 * sn[m]).to(Float8E4M3FN)
                    kv8[rowb + self.ln2_kv + rj * 2 + 1] = (x0 * sn[m] + x1 * cs[m]).to(Float8E4M3FN)


class Bf16GemmUPush(Bf16GemmU):

    def __init__(self, rows: int, n_out: int, K: int, *, push_rows: int, push_hid: int, seam_world: int = 0,
                 seam_eps: float = 1e-5, npf: int = 0, push_local: bool = False, **kw):
        super().__init__(rows, n_out, K, **kw)
        # local (solution): the sanitized tile rows are also plain-stored into this rank's local own-copy buffer at
        # mcaddr[1] (allreduce_norm.SeamBuffers.push_local_base); the prefetch pairs then start at mcaddr[2]
        self.push_local = bool(push_local)
        assert self.ksplit == 1 and self.batch == 1 and not self.nscale and 1 <= push_rows <= rows
        assert self.cta_m % 8 == 0 and push_rows * (self.cta_m // 8) <= 128
        self.push, self.push_rows, self.push_hid = True, int(push_rows), int(push_hid)
        # seam (solution): with seam_world > 0 the LAST push_rows CTAs of the grid also do the all-reduce seam's work
        # for one row each after their own push -- poll the seam_world slots of that row in this rank's slot buffer
        # until no 16-byte chunk still holds the sentinel (every CTA's multicast push of every rank is independently
        # visible that way: no flag), sum the partials in f32 in rank order, add the residual, write residual_out,
        # RMSNorm with gamma, write normed; and CTA (row 0) bumps the MoE kernel's epoch word. No seam kernel at all.
        self.seam, self.seam_world, self.seam_eps = seam_world > 0, int(seam_world), float(seam_eps)
        assert not self.seam or (self.push_hid % (8 * 256) == 0 and self.push_rows <= self.blocks)
        # pf (solution): after its push every CTA bulk-prefetches its share of `npf` input-independent weight regions
        # of the NEXT kernel into L2 (2 KB per cp.async.bulk.prefetch.L2); the regions arrive as (byte address, byte
        # count) pairs in the mcaddr tensor after the multicast address: Int64 [1 + 2 * npf]
        self.npf = int(npf)

    @cute.experimental.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, mcaddr: cute.Tensor, stream):
        L = self.batch
        assert not self.seam, 'seam mode launches through call_seam'
        mA = self._mA(Wp, L, self.n_out * self.K)
        mB = cute.make_tensor(Xp.iterator, cute.make_layout((self.rows, self.K, L),
                                                            stride=(L * self.K, 1, self.K)))
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, L),
                                                           stride=(1, L * self.n_out, self.n_out)))
        mAddr = cute.make_tensor(mcaddr.iterator, cute.make_layout((1 + int(self.push_local) + 2 * self.npf,)))
        self.kernel(mA, mB, mC, mC, mC, mC, mAddr, mC, mC, mC, mC).launch(
            grid=(self.blocks, 1, L), block=(256, 1, 1),
            smem=cute.Int64(_utils.get_smem_capacity_in_bytes('sm_100')), stream=stream, use_pdl=PDL)

    @cute.experimental.jit
    def call_seam(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, mcaddr: cute.Tensor,
                  slots: cute.Tensor, resid: cute.Tensor, gamma: cute.Tensor, out_res: cute.Tensor,
                  out_norm: cute.Tensor, epoch: cute.Tensor, stream):
        """seam mode: the GEMM + push + the fused seam. slots: this rank's local slot buffer (BF16 flat, world x MAXR x
        hid); resid / out_res / out_norm: BF16 [push_rows, hid] flat; gamma BF16 [hid]; epoch Int32 [1]."""
        L = self.batch
        assert self.seam and L == 1
        mA = self._mA(Wp, L, self.n_out * self.K)
        mB = cute.make_tensor(Xp.iterator, cute.make_layout((self.rows, self.K, L),
                                                            stride=(L * self.K, 1, self.K)))
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, L),
                                                           stride=(1, L * self.n_out, self.n_out)))
        mAddr = cute.make_tensor(mcaddr.iterator, cute.make_layout((1 + int(self.push_local) + 2 * self.npf,)))
        self.kernel_seam(mA, mB, mC, mAddr, slots, resid, gamma, out_res, out_norm, epoch).launch(
            grid=(self.blocks, 1, L), block=(256, 1, 1),
            smem=cute.Int64(_utils.get_smem_capacity_in_bytes('sm_100')), stream=stream, use_pdl=PDL)

    @cute.experimental.kernel
    def kernel_seam(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mAddr: cute.Tensor,
                    mSlots: cute.Tensor, mRes: cute.Tensor, mGamma: cute.Tensor, mOutRes: cute.Tensor,
                    mOutNorm: cute.Tensor, mEpoch: cute.Tensor):
        self.gemm_body(mA, mB, mC, mC, mC, mC, mAddr, mC, mC, mC, mC, mC, mC, mC)
        bidx, _, _ = cute.arch.block_idx()
        first = Int32(self.blocks - self.push_rows)
        if bidx >= first:
            self.seam_body(bidx - first, mSlots, mRes, mGamma, mOutRes, mOutNorm, mEpoch)

    @cute.jit
    def seam_body(self, row: Int32, mSlots: cute.Tensor, mRes: cute.Tensor, mGamma: cute.Tensor,
                  mOutRes: cute.Tensor, mOutNorm: cute.Tensor, mEpoch: cute.Tensor):
        """The all-reduce seam for `row` on all 256 threads (every warp is past its GEMM role): see __init__."""
        tidx, _, _ = cute.arch.thread_idx()
        W = self.seam_world
        HIDN = self.push_hid
        CH = HIDN // 8 // 256                                 # 16-byte chunks per thread (3 at 6144)
        SLOT = 16 * HIDN                                      # elements between two ranks' slots (MAXR = 16 rows)
        cute.arch.barrier()                                   # every warp is past its role: the GEMM's smem is dead
        sRed = _cx.allocate(Float32, cute.AddressSpace.smem, cute.make_layout(8), alignment=16)
        roff = row * HIDN
        acc = [Float32(0.0)] * (CH * 8)
        sumsq = Float32(0.0)
        for c in cutlass.range_constexpr(CH):
            col = (c * 256 + tidx) * 8
            g_a = (mGamma.iterator + col).toint()
            r_a = (mRes.iterator + (roff + col)).toint()
            r0, r1, r2, r3 = cute.arch.inline_ptx(LD_GLOBAL_V4, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[r_a])
            # poll the W slots' chunk of this row until none holds the sentinel
            vals = cute.make_rmem_tensor((W * 4,), Int32)
            bad = Int32(1)
            while bad != 0:
                bad = Int32(0)
                for sl in cutlass.range_constexpr(W):
                    a = (mSlots.iterator + (sl * SLOT + roff + col)).toint()
                    v0, v1, v2, v3 = cute.arch.inline_ptx(LD_RELAXED_GPU_V4, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[a])
                    vals[sl * 4 + 0] = v0
                    vals[sl * 4 + 1] = v1
                    vals[sl * 4 + 2] = v2
                    vals[sl * 4 + 3] = v3
                    bad = bad | cute.arch.inline_ptx(WORD_HAS_SENT, write_only_types=[Int32], read_only_args=[v0]) \
                              | cute.arch.inline_ptx(WORD_HAS_SENT, write_only_types=[Int32], read_only_args=[v1]) \
                              | cute.arch.inline_ptx(WORD_HAS_SENT, write_only_types=[Int32], read_only_args=[v2]) \
                              | cute.arch.inline_ptx(WORD_HAS_SENT, write_only_types=[Int32], read_only_args=[v3])
                if bad != 0:
                    cute.arch.inline_ptx(NANOSLEEP_100)
            # f32 sum in rank order + residual; the residual_out chunk; the sentinel refill
            rw = (r0, r1, r2, r3)
            words = []
            for j in cutlass.range_constexpr(4):
                al = (rw[j] << 16).bitcast(Float32)
                ah = (rw[j] & Int32(-65536)).bitcast(Float32)
                for sl in cutlass.range_constexpr(W):
                    xw = vals[sl * 4 + j]
                    al = al + (xw << 16).bitcast(Float32)
                    ah = ah + (xw & Int32(-65536)).bitcast(Float32)
                acc[c * 8 + 2 * j] = al
                acc[c * 8 + 2 * j + 1] = ah
                sumsq = sumsq + al * al + ah * ah
                words.append(cute.arch.inline_ptx(CVT_BF16X2, write_only_types=[Int32], read_only_args=[al, ah]))
            o_a = (mOutRes.iterator + (roff + col)).toint()
            cute.arch.inline_ptx(ST_GLOBAL_V4, read_only_args=[o_a, words[0], words[1], words[2], words[3]])
            for sl in cutlass.range_constexpr(W):
                a = (mSlots.iterator + (sl * SLOT + roff + col)).toint()
                cute.arch.inline_ptx(ST_RELAXED_GPU_V4, read_only_args=[a, Int32(SEAM_SENT_I32), Int32(SEAM_SENT_I32),
                                                                        Int32(SEAM_SENT_I32), Int32(SEAM_SENT_I32)])
        total = block_sum(sumsq, sRed, 8)
        rstd = cute.math.rsqrt(total / Float32(float(HIDN)) + Float32(self.seam_eps))
        for c in cutlass.range_constexpr(CH):
            col = (c * 256 + tidx) * 8
            g_a = (mGamma.iterator + col).toint()
            g0, g1, g2, g3 = cute.arch.inline_ptx(LD_GLOBAL_V4, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[g_a])
            gw = (g0, g1, g2, g3)
            words = []
            for j in cutlass.range_constexpr(4):
                gl = (gw[j] << 16).bitcast(Float32)
                gh = (gw[j] & Int32(-65536)).bitcast(Float32)
                words.append(cute.arch.inline_ptx(CVT_BF16X2, write_only_types=[Int32],
                                                  read_only_args=[acc[c * 8 + 2 * j] * rstd * gl, acc[c * 8 + 2 * j + 1] * rstd * gh]))
            n_a = (mOutNorm.iterator + (roff + col)).toint()
            cute.arch.inline_ptx(ST_GLOBAL_V4, read_only_args=[n_a, words[0], words[1], words[2], words[3]])


class Bf16GemmUN(Bf16GemmU):
    """Bf16GemmU with the norm-fold epilog: Y[m, n] = S[m] * sum_k X[m, k] * W'[n, k], where
    W' carries the input RMSNorm's per-column weight (folded at setup — it commutes into the
    contraction) and S is the FP32 per-row 1/rms written by kernels_shared.RmsInv. X is the
    UN-normalized hidden. Replaces the separate rmsnorm launch for a nscale-selected gemm."""

    def __init__(self, rows: int, n_out: int, K: int, stages: int = 8, cta_m: int = 64, cta_k: int = 128,
                 pc: int = -1, b_stride: int = 0, ksplit: int = 1, rfold: bool = False, eps: float = 0.0,
                 rsm: bool = False, rsm_vec: bool = False, q2_ea: bool = False, rsm_mma: bool = False,
                 rsm_ilp: bool = False, rsm_w3: bool = False, cache_rows: int = 0):
        super().__init__(rows, n_out, K, stages=stages, cta_m=cta_m, cta_k=cta_k, batch=1, nscale=True,
                         pc=pc, ksplit=ksplit, rfold=rfold, eps=eps, rsm=rsm, rsm_vec=rsm_vec, q2_ea=q2_ea,
                         rsm_mma=rsm_mma, rsm_ilp=rsm_ilp, rsm_w3=rsm_w3, cache_rows=cache_rows)
        self.b_stride = int(b_stride) if b_stride else K
        assert not self.rfold or self.b_stride == K, 'rfold sums B rows as contiguous [rows, K]'

    @cute.experimental.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, S: cute.Tensor, Y: cute.Tensor, stream):
        mA = self._mA(Wp, 1, 0)
        mB = cute.make_tensor(Xp.iterator, cute.make_layout((self.rows, self.K, 1),
                                                            stride=(self.b_stride, 1, 0)))
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, 1),
                                                           stride=(1, self.n_out, 0)))
        mS = cute.make_tensor(S.iterator, cute.make_layout((self.n_out, self.rows, 1), stride=(0, 1, 0)))
        assert self.ksplit == 1, 'ksplit > 1 needs Bf16GemmUNKS (partials + semaphore call args)'
        # S and Xp ride through as the FLAT mSw / mX args (rfold's scalar store / loads —
        # separate memref roots from the broadcast mS and the TMA operand mB)
        self.kernel(mA, mB, mC, mS, S, Xp, mC, mC, mC, mC, mC).launch(grid=(self.blocks, 1, 1), block=(256, 1, 1),
                                                          smem=cute.Int64(_utils.get_smem_capacity_in_bytes('sm_100')),
                                                          stream=stream, use_pdl=PDL)


class Bf16GemmUNQ(Bf16GemmUN):
    """    Deadlock argument for the epilogue's spin, which must hold or this kernel hangs: the producers are
    CTAs of this same grid, and `blocks + 2 * rows` CTAs are ALL resident simultaneously — each requests
    the full 227 KB of shared memory, so one per SM, and the assert below keeps that total under the SM
    count. No GEMM CTA can therefore be waiting on a norm CTA that has not been scheduled.
    """

    SMS = 148                                                    # sm100

    def __init__(self, *args, q_lora: int = 2048, kv_lora: int = 512, rope: int = 64, width: int = 2624,
                 kv_row: int = 576, eps: float = 1e-5, mode: int = 2, stages_cap: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.ksplit == 1 and self.nscale and not self.ln2f and not self.rfold and not self.rsm
        self.smem_req = int(_utils.get_smem_capacity_in_bytes('sm_100'))
        if stages_cap:
            assert 2 <= stages_cap <= self.stages and self.kt_loc >= stages_cap, stages_cap
            self.stages = int(stages_cap)
            self.smem_req = self.stages * (self.cta_m + self.cta_n) * self.cta_k * 2 + 8192
        assert q_lora % (128 * 8) == 0, 'the q half spreads 128-column groups over this block\'s 8 warps'
        assert kv_lora % 4 == 0 and kv_lora // 4 + rope <= 256, 'the kv half must fit this block'
        assert mode in (1, 2), 'ln2q mode 1 = publish + spin (rejected), 2 = wait-free'
        assert q_lora % 256 == 0, 'mode 2 reduces the q latent over 256 threads in the GEMM epilogue'
        if mode == 1:
            assert self.blocks + 2 * self.rows <= self.SMS, \
                'the v1 epilogue spin needs every norm CTA resident: blocks + 2 M must fit the SMs'
        self.ln2q = int(mode)
        # v1 appends (row, half) CTAs; v2 appends kv-only CTAs and needs no cross-CTA state
        self.ln2q_extra = (2 if mode == 1 else 1) * self.rows
        self.ln2q_q, self.ln2q_k, self.ln2q_rope = int(q_lora), int(kv_lora), int(rope)
        self.ln2q_w, self.ln2q_row, self.ln2q_eps = int(width), int(kv_row), float(eps)
        self.ln2q_count = self.blocks                            # sem slot: the M-arrival counter
        self.ln2q_ready = self.blocks + 1                        # sem slots: one ready flag per GEMM CTA

    @cute.experimental.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, S: cute.Tensor, Y: cute.Tensor,
                 nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, kv8: cute.Tensor,
                 sem: cute.Tensor, stream):
        mA = self._mA(Wp, 1, 0)
        mB = cute.make_tensor(Xp.iterator, cute.make_layout((self.rows, self.K, 1),
                                                            stride=(self.b_stride, 1, 0)))
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, 1),
                                                           stride=(1, self.n_out, 0)))
        mS = cute.make_tensor(S.iterator, cute.make_layout((self.n_out, self.rows, 1), stride=(0, 1, 0)))
        # mS <- the broadcast S view (the GEMM epilogue's scale), mSw <- S flat (the norm CTAs' invq
        # store), mX <- Xp is `u`, mP <- nw (a dummy slot at ksplit == 1). mSem carries the arrival
        # counter and the per-CTA ready flags.
        self.kernel(mA, mB, mC, mS, S, Xp, nw, sem, cos_sin, pos, kv8).launch(
            grid=(self.blocks + self.ln2q_extra, 1, 1), block=(256, 1, 1),
            smem=cute.Int64(self.smem_req), stream=stream, use_pdl=PDL)


class Bf16GemmUNQK(Bf16GemmUNQ):

    def __init__(self, *args, H: int = 8, nope: int = 192, kv_lora: int = 512, rope: int = 64,
                 stages_cap: int = 0, lazy: bool = False, pf: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.ln2q == 2, 'kcq rides the wait-free ln2q epilogue'
        self.kcq_lazy = bool(lazy)
        self.kcq_pf = bool(pf)
        assert not (self.kcq_pf and self.kcq_lazy), 'kcq_pf and kcq_lazy are alternative fragment schedules'
        self.kcq_smem = int(_utils.get_smem_capacity_in_bytes('sm_100'))
        if stages_cap:
            assert 2 <= stages_cap <= self.stages and self.kt_loc >= stages_cap
            self.stages = int(stages_cap)
            self.kcq_smem = self.stages * (self.cta_m + self.cta_n) * self.cta_k * 2 + 8192
        assert self.cta_m == 64 and rope == 64 and nope == 3 * self.cta_m and self.n_out == H * (nope + rope), \
            'kcq: a head is exactly four 64-column tiles, three nope and one rope'
        assert nope % BF_K == 0 and kv_lora % MMA_ROWS_A == 0 and self.cta_n % MMA_ROWS_B == 0
        self.kcq = True
        self.kcq_H, self.kcq_nope, self.kcq_lat, self.kcq_rope = int(H), int(nope), int(kv_lora), int(rope)
        self.kcq_tiles = kv_lora // MMA_ROWS_A                       # 32 latent tiles of 16 (the MMA's M rows)
        self.kcq_KB = nope // BF_K                                   # 12 K chunks of the packed w_kc blob
        self.kcq_ks = self.cta_m // BF_K                             # 4 K chunks per 64-column tile
        self.kcq_lt = self.kcq_tiles // 8                            # 4 latent tiles per warp (all 8 warps join)
        self.kcq_rg = self.cta_n // MMA_ROWS_B                       # decode row groups (1 at M = 6, 2 at M = 9)

    @cute.experimental.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, S: cute.Tensor, Y: cute.Tensor,
                 nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, kv8: cute.Tensor,
                 sem: cute.Tensor, Wk: cute.Tensor, P3: cute.Tensor, R8: cute.Tensor, stream):
        mA = self._mA(Wp, 1, 0)
        mB = cute.make_tensor(Xp.iterator, cute.make_layout((self.rows, self.K, 1),
                                                            stride=(self.b_stride, 1, 0)))
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, 1),
                                                           stride=(1, self.n_out, 0)))
        mS = cute.make_tensor(S.iterator, cute.make_layout((self.n_out, self.rows, 1), stride=(0, 1, 0)))
        self.kernel_kcq(mA, mB, mC, mS, S, Xp, nw, sem, cos_sin, pos, kv8, Wk, P3, R8).launch(
            grid=(self.blocks + self.ln2q_extra, 1, 1), block=(256, 1, 1),
            smem=cute.Int64(self.kcq_smem), stream=stream, use_pdl=PDL)

    @cute.experimental.kernel
    def kernel_kcq(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mS: cute.Tensor,
                   mSw: cute.Tensor, mX: cute.Tensor, mP: cute.Tensor, mSem: cute.Tensor,
                   mCS: cute.Tensor, mPos: cute.Tensor, mKV: cute.Tensor,
                   mWk: cute.Tensor, mP3: cute.Tensor, mR8: cute.Tensor):
        bidx_r, _, _ = cute.arch.block_idx()
        if bidx_r >= self.blocks:
            self.ln2q_body(bidx_r - self.blocks, mX, mSw, mP, mCS, mPos, mKV, mSem)
        else:
            self.gemm_body(mA, mB, mC, mS, mSw, mX, mP, mSem, mCS, mPos, mKV, mWk, mP3, mR8)


class Bf16GemmUNKS(Bf16GemmUN):
    """Bf16GemmUN with the K depth split over `ksplit` CTAs per N tile (grid y) — the
    deterministic split-K combine lives in Bf16GemmU.kernel's epilog. Extra call args (the
    Bf16GemmKT pattern): `part`, FP32 [blocks * ksplit * cta_m * cta_n] tile partials, and
    `sem`, Int32 [blocks * 128] per-(tile, epilog thread) semaphore — `sem` MUST be zeroed at
    setup; the last-arriving thread re-arms its slot to 0 every call (graph replay)."""

    @cute.experimental.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, S: cute.Tensor, Y: cute.Tensor,
                 part: cute.Tensor, sem: cute.Tensor, stream):
        assert self.ksplit > 1
        mA = self._mA(Wp, 1, 0)
        mB = cute.make_tensor(Xp.iterator, cute.make_layout((self.rows_b or self.rows, self.K, 1),
                                                            stride=(self.b_stride, 1, 0)))   # rows_b: m1_nopad
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, 1),
                                                           stride=(1, self.n_out, 0)))
        mS = cute.make_tensor(S.iterator, cute.make_layout((self.n_out, self.rows, 1), stride=(0, 1, 0)))
        mP = cute.make_tensor(part.iterator,
                              cute.make_layout((self.cta_m, self.cta_n, self.ksplit * (2 if self.rsm else 1), self.blocks),
                                               stride=(1, self.cta_m, self.cta_m * self.cta_n,
                                                       self.ksplit * (2 if self.rsm else 1) * self.cta_m * self.cta_n)))
        nc_cols = (self.rows if self.rsm_cta_rows else 1) if self.rsm_cta else 0
        if self.uks_dsmem and self.rsm_cta_rows:
            nc_cols = (self.rows + self.ksplit - 1) // self.ksplit
        self.kernel(mA, mB, mC, mS, S, Xp, mP, sem, mC, mC, mC).launch(grid=(self.blocks + nc_cols, self.ksplit, 1),
                                                           **self._launch_kw(),
                                                           block=(256, 1, 1),
                                                           smem=cute.Int64(_utils.get_smem_capacity_in_bytes('sm_100')),
                                                           stream=stream, use_pdl=PDL)


class Bf16GemmUNCTA(Bf16GemmUNKS):
    """Qkv split-K with one arrival and one winning epilogue CTA per tile.

    The inherited argument/scratch contract stays identical. Only semaphore
    slot tile*128 is used. All 128 epilogue threads publish through named
    barrier 1; the other four warps never participate. No cross-CTA spin.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.ksplit > 1 and not self.rfold and not self.rsm
        self.cta_combine = True


class Bf16GemmUKS(Bf16GemmU):
    """Bf16GemmU (no norm fold, batch 1 — gemm_o's instance) with the K depth split over
    `ksplit` CTAs per N tile (grid y); same deterministic epilog combine and the same scratch
    contract as Bf16GemmUNKS: `part`, FP32 [blocks * ksplit * cta_m * cta_n] tile partials,
    and `sem`, Int32 [blocks * 128] per-(tile, epilog thread) semaphore — `sem` MUST be
    zeroed at setup; the last-arriving thread re-arms its slot to 0 every call (graph
    replay). mS is passed as a dummy (nscale off, never dereferenced)."""

    @cute.experimental.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor,
                 part: cute.Tensor, sem: cute.Tensor, stream):
        assert self.ksplit > 1 and self.batch == 1 and not self.nscale
        mA = self._mA(Wp, 1, 0)
        mB = cute.make_tensor(Xp.iterator, cute.make_layout((self.rows_b or self.rows, self.K, 1), stride=(self.K, 1, 0)))   # rows_b: m1_nopad
        # c_pitch (solution, qkv N-split over the ranks): the output rows' pitch when this instance writes a column
        # SLICE of a wider matrix (Y then points at the slice's first column); 0 = the plain n_out pitch
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, 1),
                                                           stride=(1, getattr(self, 'c_pitch', 0) or self.n_out, 0)))
        mP = cute.make_tensor(part.iterator,
                              cute.make_layout((self.cta_m, self.cta_n, self.ksplit, self.blocks),
                                               stride=(1, self.cta_m, self.cta_m * self.cta_n,
                                                       self.ksplit * self.cta_m * self.cta_n)))
        self.kernel(mA, mB, mC, mC, mC, mC, mP, sem, mC, mC, mC).launch(grid=(self.blocks, self.ksplit, 1), block=(256, 1, 1),
                                                           **self._launch_kw(),
                                                            smem=cute.Int64(_utils.get_smem_capacity_in_bytes('sm_100')),
                                                            stream=stream, use_pdl=PDL)


class Bf16GemmUO(Bf16GemmU):

    @cute.experimental.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, sem: cute.Tensor, stream):
        assert self.po and self.ksplit == 1 and self.batch == 1 and not self.nscale
        mA = self._mA(Wp, 1, 0)
        mB = cute.make_tensor(Xp.iterator, cute.make_layout((self.rows, self.K, 1), stride=(self.K, 1, 0)))
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, 1),
                                                           stride=(1, self.n_out, 0)))
        self.kernel(mA, mB, mC, mC, mC, mC, mC, sem, mC, mC, mC).launch(grid=(self.blocks, 1, 1), block=(256, 1, 1),
                                                             smem=cute.Int64(int(self.smem_request)),
                                                             stream=stream, use_pdl=bool(self.use_pdl),
                                                             preferred_smem_carveout=self.carveout)


class Bf16GemmUKSL(Bf16GemmUKS):

    def __init__(self, *args, **kwargs):
        kwargs['ln2f'] = True
        super().__init__(*args, **kwargs)

    @cute.experimental.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor,
                 part: cute.Tensor, sem: cute.Tensor, nw: cute.Tensor, cos_sin: cute.Tensor,
                 pos: cute.Tensor, invq: cute.Tensor, kv8: cute.Tensor, stream):
        assert self.ksplit > 1 and self.batch == 1 and not self.nscale and self.ln2f
        mA = self._mA(Wp, 1, 0)
        mB = cute.make_tensor(Xp.iterator, cute.make_layout((self.rows, self.K, 1), stride=(self.K, 1, 0)))
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, 1),
                                                           stride=(1, self.n_out, 0)))
        mP = cute.make_tensor(part.iterator,
                              cute.make_layout((self.cta_m, self.cta_n, self.ksplit, self.blocks),
                                               stride=(1, self.cta_m, self.cta_m * self.cta_n,
                                                       self.ksplit * self.cta_m * self.cta_n)))
        # mS <- nw, mSw <- invq, mX <- Y (`u`, flat): the dummy slots of Bf16GemmUKS, dereferenced only by
        # ln2f_epilog (nscale / rfold are off on this instance)
        self.kernel(mA, mB, mC, nw, invq, Y, mP, sem, cos_sin, pos, kv8).launch(
            grid=(self.blocks, self.ksplit, 1), block=(256, 1, 1),
            smem=cute.Int64(_utils.get_smem_capacity_in_bytes('sm_100')), stream=stream, use_pdl=PDL)


class Bf16GemmUNKSPad(Bf16GemmUNKS):

    def __init__(self, *args, direct: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.K % (128 * 8) == 0 and self.cta_k == WARP * 8
        self.b_pad = not direct
        self.b_direct = bool(direct)

    @cute.experimental.jit
    def __call__(self, Wp: cute.Tensor, Xpad: cute.Tensor, S: cute.Tensor, Y: cute.Tensor,
                 part: cute.Tensor, sem: cute.Tensor, src: cute.Tensor, stream):
        assert self.ksplit > 1
        mA = self._mA(Wp, 1, 0)
        mB = cute.make_tensor(Xpad.iterator, cute.make_layout((self.rows, self.K, 1), stride=(self.b_stride, 1, 0)))
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, 1), stride=(1, self.n_out, 0)))
        mS = cute.make_tensor(S.iterator, cute.make_layout((self.n_out, self.rows, 1), stride=(0, 1, 0)))
        mP = cute.make_tensor(part.iterator,
                              cute.make_layout((self.cta_m, self.cta_n, self.ksplit * (2 if self.rsm else 1), self.blocks),
                                               stride=(1, self.cta_m, self.cta_m * self.cta_n,
                                                       self.ksplit * (2 if self.rsm else 1) * self.cta_m * self.cta_n)))
        nc_cols = (self.rows if self.rsm_cta_rows else 1) if self.rsm_cta else 0
        self.kernel(mA, mB, mC, mS, S, Xpad, mP, sem, src, mC, mC).launch(grid=(self.blocks + nc_cols, self.ksplit, 1), block=(256, 1, 1),
                                                             smem=cute.Int64(_utils.get_smem_capacity_in_bytes('sm_100')),
                                                             stream=stream, use_pdl=PDL)


class Bf16GemmUKSPush(Bf16GemmUKS):
    """qkv N-split v2 (solution): Bf16GemmUKS with the CTA-level split-K combine (kernels_splitk_cta) and the gather push
    from the winning CTA's epilogue (gemm_body, `gpush`). Call args as Bf16GemmUKS plus `mcaddr`: Int64 [2], the
    multicast byte base of the gather buffer and the LOCAL byte base of this rank's copy. c_pitch (the full width) and gpush_c0 (this rank's first column) are set
    by build.py."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.ksplit > 1 and not self.rfold and not self.rsm
        self.cta_combine = True
        self.gpush = True
        self.gpush_c0 = 0

    @cute.experimental.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor,
                 part: cute.Tensor, sem: cute.Tensor, mcaddr: cute.Tensor, stream):
        assert self.ksplit > 1 and self.batch == 1 and not self.nscale
        mA = self._mA(Wp, 1, 0)
        mB = cute.make_tensor(Xp.iterator, cute.make_layout((self.rows_b or self.rows, self.K, 1), stride=(self.K, 1, 0)))
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, 1), stride=(1, self.c_pitch or self.n_out, 0)))
        mP = cute.make_tensor(part.iterator,
                              cute.make_layout((self.cta_m, self.cta_n, self.ksplit, self.blocks),
                                               stride=(1, self.cta_m, self.cta_m * self.cta_n,
                                                       self.ksplit * self.cta_m * self.cta_n)))
        mAddr = cute.make_tensor(mcaddr.iterator, cute.make_layout((2,)))
        self.kernel(mA, mB, mC, mC, mC, mC, mP, sem, mC, mC, mC, mAddr, mC, mC).launch(
            grid=(self.blocks, self.ksplit, 1), block=(256, 1, 1),
            smem=cute.Int64(_utils.get_smem_capacity_in_bytes('sm_100')), stream=stream, use_pdl=PDL)

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mS: cute.Tensor,
               mSw: cute.Tensor, mX: cute.Tensor, mP: cute.Tensor, mSem: cute.Tensor,
               mCS: cute.Tensor, mPos: cute.Tensor, mKV: cute.Tensor,
               mWk: cute.Tensor, mP3: cute.Tensor, mR8: cute.Tensor):
        self.gemm_body(mA, mB, mC, mS, mSw, mX, mP, mSem, mCS, mPos, mKV, mWk, mP3, mR8)


class Bf16GemmUKSPadPush(Bf16GemmUKSPush):
    """The padded single-row form of Bf16GemmUKSPush (m1_nopad=3: b_direct, the caller's one row in the mCS slot)."""

    def __init__(self, *args, direct: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.K % (128 * 8) == 0 and self.cta_k == WARP * 8 and direct
        self.b_pad = False
        self.b_direct = True

    @cute.experimental.jit
    def __call__(self, Wp: cute.Tensor, Xpad: cute.Tensor, Y: cute.Tensor,
                 part: cute.Tensor, sem: cute.Tensor, src: cute.Tensor, mcaddr: cute.Tensor, stream):
        assert self.ksplit > 1 and self.batch == 1 and not self.nscale
        mA = self._mA(Wp, 1, 0)
        mB = cute.make_tensor(Xpad.iterator, cute.make_layout((self.rows, self.K, 1), stride=(self.K, 1, 0)))
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, 1), stride=(1, self.c_pitch or self.n_out, 0)))
        mP = cute.make_tensor(part.iterator,
                              cute.make_layout((self.cta_m, self.cta_n, self.ksplit, self.blocks),
                                               stride=(1, self.cta_m, self.cta_m * self.cta_n,
                                                       self.ksplit * self.cta_m * self.cta_n)))
        mAddr = cute.make_tensor(mcaddr.iterator, cute.make_layout((2,)))
        self.kernel(mA, mB, mC, mC, mC, Xpad, mP, sem, src, mC, mC, mAddr, mC, mC).launch(
            grid=(self.blocks, self.ksplit, 1), block=(256, 1, 1),
            smem=cute.Int64(_utils.get_smem_capacity_in_bytes('sm_100')), stream=stream, use_pdl=PDL)


class Bf16GemmUKSPad(Bf16GemmUKS):

    def __init__(self, *args, direct: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.K % (128 * 8) == 0 and self.cta_k == WARP * 8
        self.b_pad = not direct
        self.b_direct = bool(direct)

    @cute.experimental.jit
    def __call__(self, Wp: cute.Tensor, Xpad: cute.Tensor, Y: cute.Tensor,
                 part: cute.Tensor, sem: cute.Tensor, src: cute.Tensor, stream):
        assert self.ksplit > 1 and self.batch == 1 and not self.nscale
        mA = self._mA(Wp, 1, 0)
        mB = cute.make_tensor(Xpad.iterator, cute.make_layout((self.rows, self.K, 1), stride=(self.K, 1, 0)))
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, 1),
                                                           stride=(1, getattr(self, 'c_pitch', 0) or self.n_out, 0)))   # c_pitch: see Bf16GemmUKS
        mP = cute.make_tensor(part.iterator,
                              cute.make_layout((self.cta_m, self.cta_n, self.ksplit, self.blocks),
                                               stride=(1, self.cta_m, self.cta_m * self.cta_n,
                                                       self.ksplit * self.cta_m * self.cta_n)))
        self.kernel(mA, mB, mC, mC, mC, Xpad, mP, sem, src, mC, mC).launch(grid=(self.blocks, self.ksplit, 1), block=(256, 1, 1),
                                                              smem=cute.Int64(_utils.get_smem_capacity_in_bytes('sm_100')),
                                                              stream=stream, use_pdl=PDL)


class Bf16GemmUKc(Bf16GemmU):
    """Bf16GemmU batched over the heads for the w_kc absorption (TUNE kcu, iteration 18): B is
    read IN PLACE from the per-head query `v` [rows, H, nope + rope] (K = the nope leading
    columns of each head's slice -- the qfold strided-B idea plus a per-head L stride), A is the
    raw [H, kv_lora, nope] w_kc, C is row-major BF16 `absorbed` [rows, H, kv_lora]. ONE tcgen05
    pass over w_kc -- no row groups at M = 9, the weight streams before the PDL wait (K = 192 is
    3 tiles at cta_k = 64, so the stage depth self-caps to 3). The FP8 pack and the query rope
    move into kernels_shared.AttnLogitsPHK's fragment production; nothing here writes FP8."""

    def __init__(self, rows: int, n_out: int, K: int, stages: int = 8, cta_m: int = 64, cta_k: int = 64,
                 batch: int = 8, b_row: int = 0, b_head: int = 0):
        super().__init__(rows, n_out, K, stages=stages, cta_m=cta_m, cta_k=cta_k, batch=batch)
        self.b_row = int(b_row) if b_row else batch * K
        self.b_head = int(b_head) if b_head else K

    @cute.experimental.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, stream):
        L = self.batch
        mA = cute.make_tensor(Wp.iterator, cute.make_layout((self.n_out, self.K, L),
                                                            stride=(self.K, 1, self.n_out * self.K)))
        mB = cute.make_tensor(Xp.iterator, cute.make_layout((self.rows, self.K, L),
                                                            stride=(self.b_row, 1, self.b_head)))
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, L),
                                                           stride=(1, L * self.n_out, self.n_out)))
        assert self.ksplit == 1, 'kcu has no split-K arm'
        self.kernel(mA, mB, mC, mC, mC, mC, mC, mC, mC, mC, mC).launch(grid=(self.blocks, 1, L), block=(256, 1, 1),
                                                           smem=cute.Int64(_utils.get_smem_capacity_in_bytes('sm_100')),
                                                           stream=stream, use_pdl=PDL)
