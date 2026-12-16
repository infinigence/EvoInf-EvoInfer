"""Owned CuTe DSL kernels of the candidate (SIMT stage kernels).

Every kernel is specialized on `metadata` (python ints become compile-time constants); nothing is
specialized on tensor values. All tensors are passed FLAT (1-D, contiguous, base-aligned).
"""
from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.cute.nvgpu.tcgen05 as tcgen05
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32
Float16 = cutlass.Float16
from cutlass.cute.nvgpu import warp as _warp
from cutlass.utils import blackwell_helpers as sm100_helpers
try:
    from ..allreduce_norm import ld_v4_u32_relaxed as _ld_v4_relaxed, st_v4_u32 as _st_v4, st_v4_u32_relaxed as _st_v4_relaxed, \
        word_has_sentinel as _word_has_sentinel, nanosleep as _nanosleep, SENT32 as _SENT32, \
        unpack_bf16x2 as _unpack_bf16x2   # gather buffer (allreduce_norm's protocol)
except Exception:                                                 # noqa: BLE001 -- the baseline's own build never uses them
    _ld_v4_relaxed = _st_v4 = _st_v4_relaxed = _word_has_sentinel = _nanosleep = _unpack_bf16x2 = None
    _SENT32 = 0x80008000
LD_V2_GPU = "ld.relaxed.gpu.global.v2.b32 {{$w0}, {$w1}}, [{$r0}];"
ST_V2_GPU = "st.relaxed.gpu.global.v2.b32 [{$r0}], {{$r1}, {$r2}};"
LD_B32_GPU = "ld.relaxed.gpu.global.b32 {$w0}, [{$r0}];"
ST_B32_GPU = "st.relaxed.gpu.global.b32 [{$r0}], {$r1};"

WARP = 32
LDSM_T_B8 = "ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
FP8_MAX = 448.0
MMA_ROWS_A, MMA_ROWS_B, MMA_K = 16, 8, 32          # warp-level FP8 MMA instruction: A rows, B rows, K

PDL = False
PDL_PREFETCH = False
PDL_WK_NOWAIT = False
PDL_GEMM_PF = False
PDL_LOGITS_PF = False
PDL_VALUES_PF = False
PDL_IKM_KEY = False
PDL_IKM_FORCED = False
PDL_SCORES = True
PDL_TOPK = True
PDL_LOGITS = True
# POSX (build.TUNE['posx']): score-pass CTAs and radix-select blocks past the live prefix exit at once (prefix_exit).
POSX = False
POSX_RADIX = False
SHORTK = False
PREW = 0
TOPK_PF = 1
TOPK_DYNFIT = False
TOPK_HOIST = False
LOGITS_POSX = False
SEL_PF = 0
KV_ROW_WORDS = 144                                                # spec.KV_ROW_BYTES // 4 (build.kernels_for asserts)
ZHH_FX = False
SCORES_CARVE = 0
SCORES_MINB = 0


def _scores_hints():
    """Launch keyword arguments of the persistent score pass from SCORES_CARVE / SCORES_MINB (plain Python: evaluated at
    trace time, outside the DSL's statement rewriting)."""
    hints = {}
    if SCORES_CARVE:
        hints['preferred_smem_carveout'] = int(SCORES_CARVE)
    if SCORES_MINB:
        hints['min_blocks_per_mp'] = int(SCORES_MINB)
    return hints


@cute.jit
def pdl_start():
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()


PF_CHUNK = 65536


@cute.jit
def l2_prefetch_chunk(addr: cutlass.Int64):
    """cp.async.bulk.prefetch.L2 of the PF_CHUNK bytes at `addr` (16-byte aligned): a fire-and-forget L2 fill through the
    TMA unit (one instruction per chunk whatever its size), no shared memory, no completion to wait for."""
    cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], 65536;", read_only_args=[addr])


@cute.jit
def pos_then_pdl_start(pos: cute.Tensor, m: Int32) -> Int32:
    if cutlass.const_expr(PREW >= 1):
        p = pos[m].to(Int32)
        pdl_start()
    else:
        pdl_start()
        p = pos[m].to(Int32)
    return p


@cute.jit
def selection_gate(pos: cute.Tensor, m: Int32, first: Int32) -> Int32:
    if cutlass.const_expr(PREW == 2):
        px = pos[m].to(Int32)
        if cutlass.const_expr(SHORTK):
            if px < 16384:
                cute.arch.inline_ptx("exit;")
        if cutlass.const_expr(POSX_RADIX):
            if first > px:
                cute.arch.inline_ptx("exit;")
        pdl_start()
    else:
        px = pos_then_pdl_start(pos, m)
        short_topk_exit(px)
        prefix_exit_radix(first, px)
    return px


@cute.jit
def virt_pos(p: Int32, rank: cutlass.Constexpr[int], world: cutlass.Constexpr[int]) -> Int32:
    P = p // 64
    d = P - Int32(rank)
    nfull = (d + Int32(world - 1)) // Int32(world)
    nfull = nfull if d > 0 else Int32(0)
    part = (p - P * 64 + 1) if (P - (P // Int32(world)) * Int32(world)) == Int32(rank) else Int32(0)
    return nfull * 64 + part - 1


@cute.jit
def forced_shortcut_p(plast: Int32, budget: cutlass.Constexpr[int]):
    """forced_shortcut on an already-loaded positions[M - 1] (see pos_then_pdl_start)."""
    if cutlass.const_expr(budget > 0):
        if plast + 1 <= Int32(budget):
            cute.arch.inline_ptx("exit;")


@cute.jit
def forced_shortcut(pos: cute.Tensor, M: cutlass.Constexpr[int], budget: cutlass.Constexpr[int]):
    if cutlass.const_expr(budget > 0):
        if pos[M - 1].to(Int32) + 1 <= Int32(budget):
            cute.arch.inline_ptx("exit;")


@cute.jit
def prefix_exit(first: Int32, last: Int32):
    """build.TUNE['posx']: the whole CTA exits when its first token lies past `last`, the last valid position of the
    row(s) it serves -- positions[m] for a per-row block, positions[M - 1] (the longest prefix: positions strictly
    increase) for a score span shared by every row.

    The engine plans the operator for its static capacity (128K rows a sequence) while the live prefix is the request's
    length, so without this every score span and every radix-select tile of the capacity is visited on every call.
    Every consumer of the score planes, and every select block, already masks each token with `t <= p` (TopKRS8Hist*,
    _topkrs_masks), so such a block's histogram, counts and masks are all zero; skipping it changes no output byte.
    The outputs it would have written are never read either: planes of t > p by nobody, a count block's BC by
    TopKRSEmitF (which reads it as zero, see there), a count block's MK only by the emit block of the same tiles (which
    exits too). `first` / `last` are block-uniform (one global read of the graph input `positions` by every thread), so
    the exit is uniform over the block and leaves no barrier behind; the graph re-evaluates it on every replay.
    `pdl_start()` must precede it: the dependents are released before the exit."""
    if cutlass.const_expr(POSX):
        if first > last:
            cute.arch.inline_ptx("exit;")


@cute.jit
def prefix_exit_radix(first: Int32, last: Int32):
    """prefix_exit for the radix-select blocks (POSX_RADIX, see there)."""
    if cutlass.const_expr(POSX_RADIX):
        if first > last:
            cute.arch.inline_ptx("exit;")


@cute.jit
def short_topk_exit(px: Int32):
    """The fused zero launch already emitted this short row (px = positions[m] of the row the block serves, loaded
    by pos_then_pdl_start). Call after pdl_start.

    Every thread of the row's CTA sees the same graph input. No histogram,
    cut, count or mask scratch may be consumed after this exit.
    """
    if cutlass.const_expr(SHORTK):
        if px < 16384:
            cute.arch.inline_ptx("exit;")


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


def packed_b_index(row: Int32, k: Int32) -> Int32:
    kk = k & 15
    return ((k >> 4) * WARP + row * 4 + ((kk & 7) >> 1)) * 4 + (kk >> 3) * 2 + (kk & 1)


def packed_a_index(row: Int32, column: Int32) -> Int32:
    """BF16 m16n8k16 A-fragment element offset for one sixteen-row tile."""
    chunk_column = column & 15
    lane = (row & 7) * 4 + ((chunk_column & 7) >> 1)
    slot = (chunk_column & 1) + (row >> 3) * 2 + (chunk_column >> 3) * 4
    return ((column >> 4) * WARP + lane) * 8 + slot


# --------------------------------------------------------------------------- group quantizer
class GroupQuant:
    """x BF16 [rows * K] -> q FP8, s FP32 [rows * K/128]  (pow2 group scales), bit-equal to
    attention_task.fp8.quant_groups_pow2. q is written lane-packed for the FP8 MMA (8 operand rows; the rows
    >= `rows` are NOT written: their accumulators are discarded by the consumer), see packed_act_index. With `emit_bf16` the unquantized input is also written
    lane-packed for the BF16 MMA (pb, see packed_bf16_index), so a BF16 GEMM on the same activations needs no
    pack kernel."""

    def __init__(self, rows: int, K: int, emit_bf16: bool = False, tf: bool = False):
        assert K % 128 == 0 and rows <= 8
        self.rows, self.K, self.G, self.emit_bf16 = rows, K, K // 128, emit_bf16
        # tf (TUNE['tf'] bit 0, quant_o only): launch_dependents BEFORE the wait, so the dependent grid (the staged
        # o_proj linear) starts its pre-wait cp.async weight stream while this quantizer still runs. The wait still
        # gates on the producer grid's completion, so the arithmetic and every load are unchanged (bit-equal).
        self.tf = tf

    @cute.jit
    def __call__(self, x: cute.Tensor, q: cute.Tensor, s: cute.Tensor, pb: cute.Tensor, stream):
        self.kernel(x, q, s, pb).launch(grid=[self.rows * self.G, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, x: cute.Tensor, q: cute.Tensor, s: cute.Tensor, pb: cute.Tensor):
        if cutlass.const_expr(PDL and self.tf):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
        else:
            pdl_start()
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

    def __init__(self, rows: int, K: int, emit_bf16: bool = False, tf: bool = False):
        super().__init__(rows, K, emit_bf16, tf)
        assert (rows * self.G) % 4 == 0
        self.blocks = rows * self.G // 4

    @cute.jit
    def __call__(self, x: cute.Tensor, q: cute.Tensor, s: cute.Tensor, pb: cute.Tensor, stream):
        self.kernel(x, q, s, pb).launch(grid=[self.blocks, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, x: cute.Tensor, q: cute.Tensor, s: cute.Tensor, pb: cute.Tensor):
        if cutlass.const_expr(PDL and self.tf):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
        else:
            pdl_start()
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
                checkpoint q_b and the indexer's wq_b are BF16 linears, so there is no activation
                quantizer here any more: no group amax, no scales, no lane packing.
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


class LatentNorms2W(LatentNorms2):
    """LatentNorms2 with the warp-owned-group idiom (ported by REWRITE from the sibling no-indexer
    task's LatentNorms2W; the same idiom as this file's GroupQuant4). Same launch shape (two blocks
    per row: even = q, odd = k | rope) so FusedNormsWk is unchanged, but `block` threads:

      q block:  warp w owns GPW consecutive 128-column q groups; lane l holds the four consecutive
                columns g * 128 + 4 l .. + 3 (one 8-byte BF16 load, one 16-byte norm-weight load)
                and stores them straight back as BF16; the only block-wide exchange is the q row's
                sum of squares (block_sum).
                With block = 1024 the warps past qb only take part in that block_sum (the fused wk
                GEMM pins the block size at segs * 32, FusedNormsWk).
      k block:  thread t < kv_lora / 4 holds the four consecutive k columns 4 t .. + 3 (same
                vectorized loads); threads kv_lora / 4 .. + rope run exactly LatentNorms2's scalar
                rope path; the remaining threads idle after the block_sum.
    """

    def __init__(self, M: int, q_lora: int, kv_lora: int, rope: int, eps: float, kv_row: int, block: int = 512,
                 ql_packed: bool = False):
        warps = block // 32
        assert block % 32 == 0 and q_lora % 128 == 0 and kv_lora % 128 == 0
        assert kv_lora // 4 + rope <= block and rope % 2 == 0 and (q_lora + kv_lora) % 2 == 0
        qb = q_lora // 128
        assert warps >= qb or qb % warps == 0
        self.M, self.q_lora, self.kv_lora, self.rope, self.eps, self.kv_row = M, q_lora, kv_lora, rope, eps, kv_row
        self.width = q_lora + kv_lora + rope
        self.qb = qb
        self.BLOCK, self.WARPS = block, warps
        self.GPW = max(1, qb // warps)                  # groups per active warp
        self.QW = qb // self.GPW                        # active q warps
        self.KT = kv_lora // 4
        self.ql_packed = ql_packed
        self.KB = q_lora // 16                          # 16-wide K chunks of the BF16 MMA (kernels.BF_K)

    @cute.jit
    def body(self, bidx: Int32, u: cute.Tensor, nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
             ql: cute.Tensor, kv8: cute.Tensor):
        t, _, _ = cute.arch.thread_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        buf_ss = smem.allocate_tensor(Float32, cute.make_layout((self.WARPS,)), byte_alignment=8)
        m = bidx // 2
        is_q = (bidx - m * 2) == 0
        if is_q:                                        # block-uniform branch: barriers stay collective
            self.q_body(m, lane, warp, u, nw, ql, buf_ss)
        else:
            self.k_body(m, t, u, nw, cos_sin, pos, kv8, buf_ss)

    @cute.jit
    def q_body(self, m: Int32, lane: Int32, warp: Int32, u: cute.Tensor, nw: cute.Tensor,
               ql: cute.Tensor, buf_ss: cute.Tensor):
        is_g = warp < self.QW
        w = warp if is_g else 0
        xvs = []
        sq = Float32(0.0)
        for j in cutlass.range_constexpr(self.GPW):
            k0 = (w * self.GPW + j) * 128 + lane * 4
            xv = cute.make_rmem_tensor((4,), BFloat16)
            cute.autovec_copy(cute.make_tensor((u.iterator + m * self.width + k0).align(8), cute.make_layout((4,))), xv)
            for c in cutlass.range_constexpr(4):
                v = xv[c].to(Float32)
                xvs.append(v)
                sq = sq + v * v
        tot = block_sum(sq if is_g else Float32(0.0), buf_ss, self.WARPS)
        r = cute.math.rsqrt(tot / Float32(float(self.q_lora)) + Float32(self.eps))
        for j in cutlass.range_constexpr(self.GPW):
            g = w * self.GPW + j
            k0 = g * 128 + lane * 4
            nv = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((nw.iterator + k0).align(16), cute.make_layout((4,))), nv)
            ys = []
            for c in cutlass.range_constexpr(4):
                ys.append(((xvs[j * 4 + c] * r) * nv[c]).to(BFloat16).to(Float32))
            if is_g:
                if cutlass.const_expr(self.ql_packed):
                    # lane-packed B operand (see __init__): k0 % 4 == 0, so columns k0, k0 + 1 are the slot pair
                    # of MMA lane rr * 4 + (k0 % 8) // 2 and k0 + 2, k0 + 3 the same pair of the next lane (+ 4)
                    rg = m // MMA_ROWS_B
                    rr = m - rg * MMA_ROWS_B
                    base = rg * (self.KB * WARP * 4) + packed_b_index(rr, k0)
                    ql[base + 0] = ys[0].to(BFloat16)
                    ql[base + 1] = ys[1].to(BFloat16)
                    ql[base + 4] = ys[2].to(BFloat16)
                    ql[base + 5] = ys[3].to(BFloat16)
                else:
                    base = m * self.q_lora + k0         # four consecutive columns of the row-major q_latent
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
        tot = block_sum(sq if is_kv else Float32(0.0), buf_ss, self.WARPS)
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


# --------------------------------------------------------------------------- indexer
class IndexQuery:
    """v BF16 [M * v_width] holds the index query at column `iq_off` as [heads, 128]; kg BF16 [M * kg_width]
    holds the gate weights at column `gate_off`. Rotate the first `rope` dims of every head, one float32
    scale per head (max(1e-4, amax) / 448, true division), FP8 -> iq8 [M * heads * 128], written lane-packed
    per (row, group of 8 heads) as B operands of the index-score MMA (packed_act_index(head % 8, dim));
    gates[m, h] = (gate_w * gate_scale) * scale. With `dense`, iq8 is written plain row-major
    [m * heads + h, dim] instead (the layout IndexScoresT5 stages as its tcgen05 B operand)."""

    def __init__(self, M: int, heads: int, dim: int, rope: int, v_width: int, iq_off: int, kg_width: int, gate_off: int,
                 gate_scale: float, dense: bool = False):
        assert dim == 128 and iq_off % 2 == 0 and v_width % 2 == 0
        self.M, self.heads, self.dim, self.rope = M, heads, dim, rope
        self.v_width, self.iq_off, self.kg_width, self.gate_off, self.gate_scale = v_width, iq_off, kg_width, gate_off, gate_scale
        self.dense = dense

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
        if cutlass.const_expr(self.dense):
            iq8[(m * self.heads + h) * 128 + d] = (x * inv).to(Float8E4M3FN)
        else:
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
                 page: int, page_bytes: int, dense: bool = False):
        assert dim == 128 and heads % MMA_ROWS_B == 0 and page_bytes % 4 == 0
        self.M, self.heads, self.dim, self.rope = M, heads, dim, rope
        self.v_width, self.iq_off, self.kg_width, self.gate_off = v_width, iq_off, kg_width, gate_off
        self.gate_scale, self.ln_eps, self.page, self.page_bytes = gate_scale, ln_eps, page, page_bytes
        self.dense = dense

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
            if cutlass.const_expr(self.dense):
                iq8[(m * self.heads + h) * 128 + d] = (x * inv).to(Float8E4M3FN)
            else:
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

    def __init__(self, M: int, topk: int, guarded: bool = False):
        assert topk % 128 == 0
        self.M, self.topk = M, topk
        self.guarded = bool(guarded)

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
        if cutlass.const_expr(self.guarded):
            if p + 1 <= Int32(self.topk):
                sel[i] = j if j <= p else Int32(-1)
        else:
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
    def __call__(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, L: cute.Tensor, pos: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(q8p, kv32, sel, L, pos, tm).launch(grid=[self.M * self.tiles, 1, 1], block=[WARP * self.segs, 1, 1], stream=stream,
                                                       use_pdl=PDL and PDL_LOGITS)

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, L: cute.Tensor, pos: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(PDL and PDL_LOGITS_PF and self.forced):
            self.body_forced_pf(q8p, kv32, L, tm)
        else:
            self.body(q8p, kv32, sel, L, pos, tm)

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
        _rs_push('l_comb')
        if cutlass.const_expr(self.segs > 1):
            smem = cutlass.utils.SmemAllocator()
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base = (seg * WARP + lane) * 4
            part[base + 0] = t00
            part[base + 1] = t10
            part[base + 2] = t01
            part[base + 3] = t11
            cute.arch.barrier()
        _rs_pop()
        sc = Float32(self.scale)
        if seg == 0:                                    # only warp 0 combines and writes; the others are done
            _rs_push('l_store')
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
            _rs_pop()

    @cute.jit
    def body(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, L: cute.Tensor, pos: cute.Tensor,
             tm: cute.TiledMma):
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // self.tiles
        tile = bidx - m * self.tiles
        if cutlass.const_expr(LOGITS_POSX):
            px = pos[m].to(Int32)                        # the graph input, before the wait (PREW = 2's form)
            if tile * MMA_ROWS_A > px:
                cute.arch.inline_ptx("exit;")
            pdl_start()
        else:
            pdl_start()
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        j0 = tile * MMA_ROWS_A + row0
        j1 = tile * MMA_ROWS_A + row1
        _rs_push('l_sel')
        s0 = sel[m * self.topk + j0]
        s1 = sel[m * self.topk + j1]
        w0 = (s0 if s0 > 0 else 0) * (self.row // 4)
        w1 = (s1 if s1 > 0 else 0) * (self.row // 4)
        _rs_pop()
        r32 = cute.make_rmem_tensor((4,), Int32)
        rA = cute.make_tensor(cute.recast_ptr(r32.iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(L.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        for jj in cutlass.range(self.seg_kb):
            _rs_push('l_kb')
            kb = seg * self.seg_kb + jj
            r32[0] = kv32[w0 + kb * 8 + (k0 >> 2)]
            r32[1] = kv32[w1 + kb * 8 + (k0 >> 2)]
            r32[2] = kv32[w0 + kb * 8 + (k1 >> 2)]
            r32[3] = kv32[w1 + kb * 8 + (k1 >> 2)]
            srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8), cute.make_layout(((4, 2), 1, 1)))
            cute.autovec_copy(srcB, rB)
            cute.gemm(tm, rC, rA, rB, rC)
            _rs_pop()
        t00 = rC[((0, 0), 0, 0)]
        t10 = rC[((1, 0), 0, 0)]
        t01 = rC[((0, 1), 0, 0)]
        t11 = rC[((1, 1), 0, 0)]
        _rs_push('l_comb')
        if cutlass.const_expr(self.segs > 1):
            smem = cutlass.utils.SmemAllocator()
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base = (seg * WARP + lane) * 4
            part[base + 0] = t00
            part[base + 1] = t10
            part[base + 2] = t01
            part[base + 3] = t11
            cute.arch.barrier()
        _rs_pop()
        sc = Float32(self.scale)
        if seg == 0:                                    # only warp 0 combines and writes; the others are done
            _rs_push('l_store')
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
            _rs_pop()


class AttnLogitsH(AttnLogits):

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, L: cute.Tensor, pos: cute.Tensor, tm: cute.TiledMma):
        bidx, _, _ = cute.arch.block_idx()
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // self.tiles
        tile = bidx - m * self.tiles
        if cutlass.const_expr(LOGITS_POSX):                  # AttnLogits.body's pre-wait exit, unchanged
            px = pos[m].to(Int32)
            if tile * MMA_ROWS_A > px:
                cute.arch.inline_ptx("exit;")
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        j0 = tile * MMA_ROWS_A + row0
        j1 = tile * MMA_ROWS_A + row1
        # 1. before the wait: the warp's seg_kb query fragments (mq8, three grids back)
        _rs_push('l_pre')
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + jj
            rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
            srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8), cute.make_layout(((4, 2), 1, 1)))
            cute.autovec_copy(srcB, rb)
            rBs.append(rb)
        _rs_pop()
        _rs_push('l_wait')
        pdl_start()                                          # the selection below comes from the producer grid
        _rs_pop()
        # 2. the two selection words, then every key word of the warp's chunks in one burst
        _rs_push('l_gather')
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
        _rs_pop()
        # 3. the MMA chain: the same operands in the same kb order as AttnLogits.body
        _rs_push('l_mma')
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(L.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        for jj in cutlass.range_constexpr(self.seg_kb):
            rA = cute.make_tensor(cute.recast_ptr(r32s[jj].iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
            cute.gemm(tm, rC, rA, rBs[jj], rC)
        _rs_pop()
        self.combine_store(m, j0, j1, h0, h1, lane, seg, rC, L)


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
        _rs_push('s_load')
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
        _rs_pop()
        # block max
        _rs_push('s_max')
        wmax = cute.arch.warp_redux_sync(xmax, "fmax")
        if lane == 0:
            buf[warp] = wmax
        cute.arch.barrier()
        part = buf[lane] if lane < self.warps else neg
        rowmax = cute.arch.warp_redux_sync(part, "fmax")
        _rs_pop()
        # exp and block sum
        _rs_push('s_exp')
        es = []
        esum = Float32(0.0)
        for c in cutlass.range_constexpr(self.per):
            e = cute.math.exp(xs[c] - rowmax)
            e = e if ok[c] else Float32(0.0)
            es.append(e)
            esum = esum + e
        _rs_pop()
        _rs_push('s_sum')
        wsum = cute.arch.warp_reduction(esum, operator.add)
        if lane == 0:
            buf2[warp] = wsum
        cute.arch.barrier()
        part2 = buf2[lane] if lane < self.warps else Float32(0.0)
        total = cute.arch.warp_reduction(part2, operator.add)
        _rs_pop()
        _rs_push('s_store')
        for c in cutlass.range_constexpr(self.per):
            rem = (es[c] / total) * Float32(FP8_MAX)
            at = packed_act_index(h, t + c * self.BLOCK)
            for dg in cutlass.range_constexpr(self.digits):
                a8 = rem.to(Float8E4M3FN)
                D[(m * self.digits + dg) * self.packed + at] = a8
                rem = (rem - a8.to(Float32)) * Float32(16.0)
        _rs_pop()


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


class AttnSoftmaxDigitsP(AttnSoftmaxDigits):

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
        if cutlass.const_expr(PDL):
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
        if cutlass.const_expr(PDL):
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
        # PDL_VALUES_PF: sel / pos / the KV vectors are >= 3 grids back or graph inputs (see the flag's comment), so the
        # gather below runs BEFORE the wait; only the digit planes D (attn_softmax, one grid back) need it.
        if cutlass.const_expr(not (PDL and PDL_VALUES_PF)):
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
        if cutlass.const_expr(PDL and PDL_VALUES_PF):
            cute.arch.griddepcontrol_wait()             # the digit planes below come from the producer grid (attn_softmax)
            cute.arch.griddepcontrol_launch_dependents()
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


class AttnValuesTH(AttnValuesT):
    """AttnValuesT with EVERY post-wait load hoisted ahead of the MMA chain (notes rule 6: a branch between a load and
    the MMA that consumes it stops ptxas from hoisting the next iteration's loads; port by rewrite of the sibling
    no-indexer task's AttnValuesTPH, its vk6). The gather (sel / pos / KV vectors, pre-wait under PDL_VALUES_PF) is
    exactly AttnValuesT's; after the wait ALL seg_kb x digits probability-digit fragments load from global memory in
    one burst (unconditional -- kb stays inside the topk-sized planes, and garbage beyond `count` feeds only MMAs the
    warp-uniform guard skips) and all seg_kb ldmatrix transposes run back to back; only the MMAs keep the `jj < n`
    guard. Same products, same accumulation order as AttnValuesT (bit-identical): the guard skips exactly the same
    MMAs and skipped accumulators stay zero.
    """

    def __init__(self, *args, tf: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.tf = bool(tf)

    @cute.kernel
    def kernel(self, D: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(PDL and self.tf):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(not (PDL and PDL_VALUES_PF)):
            if cutlass.const_expr(PDL and self.tf):
                cute.arch.griddepcontrol_wait()                  # everything below is the producer's data: still wait
            else:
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
        _rs_push('v_sel')
        svs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            svs.append(sel[m * self.topk + (first + jj) * MMA_K + lane])
        _rs_pop()
        _rs_push('v_rows')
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
        _rs_pop()
        _rs_push('v_wait')
        if cutlass.const_expr(PDL and PDL_VALUES_PF):
            cute.arch.griddepcontrol_wait()             # only the digit planes are the producer's data
            if cutlass.const_expr(not self.tf):
                cute.arch.griddepcontrol_launch_dependents()
        _rs_pop()
        # 1. ALL digit fragments of this warp's chunks, one burst of independent global loads
        _rs_push('v_burst')
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = first + jj
            for dg in cutlass.range_constexpr(self.digits):
                rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(D.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
                srcB = cute.make_tensor((D.iterator + (m * self.digits + dg) * self.packed + (kb * WARP + lane) * 8).align(8),
                                        cute.make_layout(((4, 2), 1, 1)))
                cute.autovec_copy(srcB, rb)
                rBs.append(rb)
        _rs_pop()
        # 2. all ldmatrix transposes of the staged value bytes
        _rs_push('v_ldsm')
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
        _rs_pop()
        # 3. the MMA chain; only it keeps the warp-uniform validity guard
        _rs_push('v_mma')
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
        _rs_pop()
        _rs_push('v_comb')
        if cutlass.const_expr(self.segs > 1):
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            base4 = (seg * WARP + lane) * 4
            for i in cutlass.range_constexpr(4):
                part[base4 + i] = vals[i]
            cute.arch.barrier()
        _rs_pop()
        inv = Float32(1.0 / FP8_MAX)
        if seg == 0:                                    # only warp 0 combines and writes; the others are done
            _rs_push('v_store')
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
            _rs_pop()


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
        self.kernel(q8p, kv32, sel, L, ST, tm).launch(grid=[self.M * self.tiles, 1, 1], block=[WARP * self.segs, 1, 1], stream=stream,
                                                      use_pdl=PDL and PDL_LOGITS)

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


class AttnValuesStatsTH(AttnValuesTH):

    def __init__(self, M: int, H: int, row_bytes: int, latent: int, topk: int, segs: int = 1, digits: int = 3,
                 valid_max: int = 0, two_level: bool = False):
        super().__init__(M, H, row_bytes, latent, topk, segs, digits, valid_max)
        valid_max = valid_max or topk
        self.stat_tiles = (valid_max + MMA_ROWS_A - 1) // MMA_ROWS_A      # tiles the logits kernel launches
        assert self.stat_tiles % 4 == 0
        self.two_level = bool(two_level)
        self.nj = (self.stat_tiles + 4 * self.segs - 1) // (4 * self.segs)   # tile pairs per lane, two-level
        self.nw = (self.segs + 3) // 4                                       # warp partials per lane, two-level

    @cute.jit
    def __call__(self, L: cute.Tensor, ST: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor,
                 compp: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(L, ST, kv32, sel, pos, compp, tm).launch(grid=[self.M * self.tiles, 1, 1], block=[WARP * self.segs, 1, 1],
                                                             stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, L: cute.Tensor, ST: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor,
               compp: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(not (PDL and PDL_VALUES_PF)):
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
        # two-level statistics: (max, sum) per (warp, head), each slot written once per launch
        wst = smem.allocate_tensor(Float32, cute.make_layout((self.segs * self.H * 2,)), byte_alignment=16)
        dummy = cute.make_tensor(L.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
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
        # the gather, exactly AttnValuesTH's (pre-wait under PDL_VALUES_PF)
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
        if cutlass.const_expr(PDL and PDL_VALUES_PF):
            cute.arch.griddepcontrol_wait()             # L and ST below are the producer's (attn_logits_stats) data
            cute.arch.griddepcontrol_launch_dependents()
        # 1. ONE burst of independent post-wait loads: the tile statistics (8-byte vectors) and the lane's 8 logits of
        #    every chunk (two 16-byte vectors per chunk). Quad-direct: this head's stat_tiles pairs, the quad's four lanes
        #    interleaved over the tiles. Two-level: this WARP's tiles (seg, seg + segs, ...), lane l taking head l & 7 at
        #    tile positions (l >> 3) + 4 j -- 1..2 pairs per lane instead of 17..32.
        hd = lane >> 2
        sb = (m * self.H + hd) * self.stat_tiles * 2
        sts = []
        wpairs = []
        if cutlass.const_expr(self.two_level):
            hs = lane & 7
            sl = lane >> 3
            sbw = (m * self.H + hs) * self.stat_tiles * 2
            for j in cutlass.range_constexpr(self.nj):
                t = seg + self.segs * (sl + 4 * j)
                okt = t < self.stat_tiles
                tc = t if okt else Int32(0)
                st = cute.make_rmem_tensor((2,), Float32)
                cute.autovec_copy(cute.make_tensor((ST.iterator + sbw + tc * 2).align(8), cute.make_layout((2,))), st)
                wpairs.append((st, okt))
        else:
            for i in cutlass.range_constexpr(self.stat_tiles // 4):
                st = cute.make_rmem_tensor((2,), Float32)
                cute.autovec_copy(cute.make_tensor((ST.iterator + sb + ((lane & 3) + 4 * i) * 2).align(8), cute.make_layout((2,))), st)
                sts.append(st)
        lrow = (m * self.H + hd) * self.topk
        lvs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            kb = first + jj
            for sg in cutlass.range_constexpr(2):
                lv = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((L.iterator + lrow + kb * MMA_K + (k0 if sg == 0 else k1)).align(16),
                                                   cute.make_layout((4,))), lv)
                lvs.append(lv)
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
        # 3. the softmax statistics of this head: M = max over the tiles (exact), total = sum_tile s_tile exp(m_tile - M)
        mx = Float32(NEG_BIG)
        tot = Float32(0.0)
        if cutlass.const_expr(self.two_level):
            # 3a. this warp's partial per head: lanes {h, h + 8, h + 16, h + 24} share head h (butterfly offsets 8, 16).
            #     A lane whose tile is past stat_tiles contributes (NEG_BIG, 0): exp(NEG_BIG - wm) is 0 for a finite wm
            #     and exp(0) * 0 = 0 when the whole quartet is empty -- never a NaN.
            wm = Float32(NEG_BIG)
            for j in cutlass.range_constexpr(self.nj):
                st, okt = wpairs[j]
                v = st[0] if okt else Float32(NEG_BIG)
                wm = wm if wm > v else v
            for off in cutlass.range_constexpr(3, 5):
                o = cute.arch.shuffle_sync_bfly(wm, offset=1 << off, mask=-1, mask_and_clamp=31)
                wm = wm if wm > o else o
            ws = Float32(0.0)
            for j in cutlass.range_constexpr(self.nj):
                st, okt = wpairs[j]
                v = st[0] if okt else Float32(NEG_BIG)
                s = st[1] if okt else Float32(0.0)
                ws = ws + s * cute.math.exp(v - wm)
            for off in cutlass.range_constexpr(3, 5):
                ws = ws + cute.arch.shuffle_sync_bfly(ws, offset=1 << off, mask=-1, mask_and_clamp=31)
            # 3b. publish (warp, head) -> shared memory, each slot written once; one block barrier
            if sl == 0:
                wst[(seg * self.H + hs) * 2] = wm
                wst[(seg * self.H + hs) * 2 + 1] = ws
            cute.arch.barrier()
            # 3c. combine the `segs` warp partials of this lane's B-operand head hd: quad lane q takes warps q, q + 4, ...
            q = lane & 3
            parts = []
            for j in cutlass.range_constexpr(self.nw):
                w = q + 4 * j
                okw = w < self.segs
                wc = w if okw else Int32(0)
                pm = wst[(wc * self.H + hd) * 2]
                ps = wst[(wc * self.H + hd) * 2 + 1]
                parts.append((pm if okw else Float32(NEG_BIG), ps if okw else Float32(0.0)))
            for j in cutlass.range_constexpr(self.nw):
                pm, _ = parts[j]
                mx = mx if mx > pm else pm
            for off in cutlass.range_constexpr(2):
                o = cute.arch.shuffle_sync_bfly(mx, offset=1 << off, mask=-1, mask_and_clamp=31)
                mx = mx if mx > o else o
            for j in cutlass.range_constexpr(self.nw):
                pm, ps = parts[j]
                tot = tot + ps * cute.math.exp(pm - mx)
            for off in cutlass.range_constexpr(2):
                tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=1 << off, mask=-1, mask_and_clamp=31)
        else:
            # quad-direct: this head's pairs in tile order per lane, then the quad's four partials by butterfly
            for i in cutlass.range_constexpr(self.stat_tiles // 4):
                v = sts[i][0]
                mx = mx if mx > v else v
            for off in cutlass.range_constexpr(2):
                o = cute.arch.shuffle_sync_bfly(mx, offset=1 << off, mask=-1, mask_and_clamp=31)
                mx = mx if mx > o else o
            for i in cutlass.range_constexpr(self.stat_tiles // 4):
                tot = tot + sts[i][1] * cute.math.exp(sts[i][0] - mx)
            for off in cutlass.range_constexpr(2):
                tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=1 << off, mask=-1, mask_and_clamp=31)
        pscale = Float32(FP8_MAX) / tot
        # 4. probabilities -> the three FP8 digits of p * 448, packed as the MMA B fragments (registers only)
        rBs = []
        for jj in cutlass.range_constexpr(self.seg_kb):
            rems = []
            for sg in cutlass.range_constexpr(2):
                for b in cutlass.range_constexpr(4):
                    rems.append(cute.math.exp(lvs[jj * 2 + sg][b] - mx) * pscale)
            for dg in cutlass.range_constexpr(self.digits):
                rb32 = cute.make_rmem_tensor((2,), Int32)
                for sg in cutlass.range_constexpr(2):
                    word = Int32(0)                     # the 4 FP8 digits of one K half, one 32-bit register
                    for b in cutlass.range_constexpr(4):
                        a8 = rems[sg * 4 + b].to(Float8E4M3FN)
                        word = word | ((a8.bitcast(cutlass.Int8).to(Int32) & 0xFF) << (8 * b))
                        rems[sg * 4 + b] = (rems[sg * 4 + b] - a8.to(Float32)) * Float32(16.0)
                    rb32[sg] = word
                rBs.append(rb32)
        # 5. the MMA chain; only it keeps the warp-uniform validity guard
        for jj in cutlass.range_constexpr(self.seg_kb):
            if jj < n:
                rA = cute.make_tensor(cute.recast_ptr(r32s[jj].iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
                for dg in cutlass.range_constexpr(self.digits):
                    rB = cute.make_tensor(cute.recast_ptr(rBs[jj * self.digits + dg].iterator, dtype=Float8E4M3FN),
                                          cute.make_layout(((4, 2), 1, 1)))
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


# --------------------------------------------------------------------------- index scores (warp-level FP8 MMA)
class IndexScores:
    """S FP32 [M * cap]: S[m, t] = (sum_h gate[m, h] * relu(<iq8[m, h], ik8[t]>)) * s_k[t] for t <= positions[m], else -inf.
    One block per (row m, 16 consecutive tokens). A = 16 index keys read in place from the paged index cache
    (token t -> page t // 64, slot t % 64; 16 | 64 so a tile never crosses a page), B = 8 of the 32 index heads
    (iq8 lane-packed per (m, head group) by IndexQuery), K = 128 in 4 instructions per head group. `segs` warps per
    block each own heads / 8 / segs head groups; their gated sums are combined through shared memory (one barrier)."""

    def __init__(self, M: int, heads: int, dim: int, cap: int, page: int, page_bytes: int, segs: int = 1, planes: bool = False,
                 forced_exit: int = 0, zero_hh: int = 0):
        assert heads % MMA_ROWS_B == 0 and dim % MMA_K == 0 and cap % MMA_ROWS_A == 0 and page % MMA_ROWS_A == 0
        self.zero_hh = zero_hh
        self.M, self.heads, self.dim, self.cap, self.page, self.page_bytes = M, heads, dim, cap, page, page_bytes
        self.groups, self.KB, self.tiles = heads // MMA_ROWS_B, dim // MMA_K, cap // MMA_ROWS_A
        assert self.groups % segs == 0 and 1 <= segs <= WARP
        self.segs, self.seg_groups = segs, self.groups // segs
        # planes: `S` receives, instead of the scores, the 16 two-bit DIGIT PLANES of every 16-token tile that TopK3
        # consumes (S[(m * tiles + tile) * 16 + r] as Int32 bits), see key_planes_of / TopK3.
        assert not planes or segs == 1
        self.planes = planes
        assert forced_exit == 0 or planes, 'the forced shortcut assumes the planes consumer (TopK3), see forced_shortcut'
        self.forced_exit = forced_exit

    @cute.jit
    def __call__(self, iq8p: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor, pos: cute.Tensor,
                 S: cute.Tensor, HH: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(iq8p, gates, ix32, ixf, pos, S, HH, tm).launch(grid=[self.M * self.tiles, 1, 1], block=[WARP * self.segs, 1, 1],
                                                                   stream=stream, use_pdl=PDL and PDL_SCORES)

    @cute.kernel
    def kernel(self, iq8p: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor, pos: cute.Tensor,
               S: cute.Tensor, HH: cute.Tensor, tm: cute.TiledMma):
        bidx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        zero_hh(HH, bidx, tid, self.M * self.tiles, WARP * self.segs, self.zero_hh)
        m0 = bidx // self.tiles
        if cutlass.const_expr(PREW >= 1):
            # both predicate words (graph input) before the wait, see pos_then_pdl_start
            plast = pos[self.M - 1].to(Int32)
            p0 = pos[m0].to(Int32)
            if cutlass.const_expr(PREW == 2):
                forced_shortcut_p(plast, self.forced_exit)
                if cutlass.const_expr(self.planes):
                    prefix_exit((bidx - m0 * self.tiles) * MMA_ROWS_A, p0)
            pdl_start()
        else:
            pdl_start()
            plast = pos[self.M - 1].to(Int32)
            p0 = pos[m0].to(Int32)
        if cutlass.const_expr(PREW != 2):
            forced_shortcut_p(plast, self.forced_exit)
            if cutlass.const_expr(self.planes):
                # a planes tile past its row's live prefix has no consumer (prefix_exit); the -inf scores of the
                # non-planes form are read by the FP32 top-k and keep their full grid
                prefix_exit((bidx - m0 * self.tiles) * MMA_ROWS_A, p0)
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


class IndexScoresS(IndexScores):

    TPB = 128                                             # 4 warps = 4 tiles = one 64-token page

    def __init__(self, M: int, heads: int, dim: int, cap: int, page: int, page_bytes: int,
                 planes: bool = False):
        super().__init__(M, heads, dim, cap, page, page_bytes, 1, planes)
        assert cap % page == 0 and page == 4 * MMA_ROWS_A
        assert page_bytes == page * (dim + 4)             # keys then the 64 FP32 scales
        self.pages = cap // page
        self.pwords = page_bytes // 4                     # 2112 = 2048 key words + 64 scale words

    @cute.jit
    def __call__(self, iq8p: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor,
                 pos: cute.Tensor, S: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(iq8p, gates, ix32, ixf, pos, S, tm).launch(
            grid=[self.M * self.pages, 1, 1], block=[self.TPB, 1, 1],
            stream=stream, use_pdl=PDL and PDL_SCORES)

    @cute.kernel
    def kernel(self, iq8p: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor,
               pos: cute.Tensor, S: cute.Tensor, tm: cute.TiledMma):
        pdl_start()
        bidx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        sk = smem.allocate_tensor(Int32, cute.make_layout((self.pwords,)), byte_alignment=16)
        m = bidx // self.pages
        pg = bidx - m * self.pages
        pw = pg * self.pwords
        r4 = cute.make_rmem_tensor((4,), Int32)
        for j in cutlass.range_constexpr(self.pwords // (4 * self.TPB)):     # 4 x 512-word rounds
            o = (j * self.TPB + tid) * 4
            src = cute.make_tensor((ix32.iterator + (pw + o)).align(16), cute.make_layout((4,)))
            cute.autovec_copy(src, r4)
            dst = cute.make_tensor((sk.iterator + o).align(16), cute.make_layout((4,)))
            cute.autovec_copy(r4, dst)
        rem = self.pwords - (self.pwords // (4 * self.TPB)) * 4 * self.TPB   # 64 scale words
        if tid < rem // 4:
            o = (self.pwords - rem) + tid * 4
            src = cute.make_tensor((ix32.iterator + (pw + o)).align(16), cute.make_layout((4,)))
            cute.autovec_copy(src, r4)
            dst = cute.make_tensor((sk.iterator + o).align(16), cute.make_layout((4,)))
            cute.autovec_copy(r4, dst)
        cute.arch.barrier()
        sf = cute.make_tensor(cute.recast_ptr(sk.iterator, dtype=Float32),
                              cute.make_layout((self.pwords,)))
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        tile = pg * 4 + warp
        t0 = tile * MMA_ROWS_A + row0
        t1 = tile * MMA_ROWS_A + row1
        slot0 = warp * MMA_ROWS_A + row0                  # token slot within the page
        slot1 = warp * MMA_ROWS_A + row1
        w0 = slot0 * (self.dim // 4)                      # key word base in smem
        w1 = slot1 * (self.dim // 4)
        r32 = cute.make_rmem_tensor((4,), Int32)
        rA = cute.make_tensor(cute.recast_ptr(r32.iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(iq8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(S.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        zero = Float32(0.0)
        for gi in cutlass.range(self.groups):
            rC.fill(0.0)
            for kb in cutlass.range_constexpr(self.KB):
                r32[0] = sk[w0 + kb * 8 + (k0 >> 2)]
                r32[1] = sk[w1 + kb * 8 + (k0 >> 2)]
                r32[2] = sk[w0 + kb * 8 + (k1 >> 2)]
                r32[3] = sk[w1 + kb * 8 + (k1 >> 2)]
                srcB = cute.make_tensor((iq8p.iterator + (((m * self.groups + gi) * self.KB + kb) * WARP + lane) * 8).align(8),
                                        cute.make_layout(((4, 2), 1, 1)))
                cute.autovec_copy(srcB, rB)
                cute.gemm(tm, rC, rA, rB, rC)
            g0 = gates[m * self.heads + gi * MMA_ROWS_B + h0]
            g1 = gates[m * self.heads + gi * MMA_ROWS_B + h1]
            a00 = rC[((0, 0), 0, 0)]
            a10 = rC[((1, 0), 0, 0)]
            a01 = rC[((0, 1), 0, 0)]
            a11 = rC[((1, 1), 0, 0)]
            acc0 = acc0 + ((a00 if a00 > zero else zero) * g0 + (a10 if a10 > zero else zero) * g1)
            acc1 = acc1 + ((a01 if a01 > zero else zero) * g0 + (a11 if a11 > zero else zero) * g1)
        tot0 = cute.arch.warp_reduction(acc0, operator.add, threads_in_group=4)
        tot1 = cute.arch.warp_reduction(acc1, operator.add, threads_in_group=4)
        sc0 = sf[self.page * (self.dim // 4) + slot0]
        sc1 = sf[self.page * (self.dim // 4) + slot1]
        if cutlass.const_expr(self.planes):
            key_planes_store(score_key(tot0 * sc0), score_key(tot1 * sc1), row0 * 2, row1 * 2, h0 == 0,
                             S, (m * self.tiles + tile) * 16)
        else:
            if h0 == 0:
                p = pos[m].to(Int32)
                ninf = Float32(-float('inf'))
                S[m * self.cap + t0] = (tot0 * sc0) if t0 <= p else ninf
                S[m * self.cap + t1] = (tot1 * sc1) if t1 <= p else ninf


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


class IndexScoresP(IndexScores):

    def __init__(self, M: int, heads: int, dim: int, cap: int, page: int, page_bytes: int, planes: bool = False):
        super().__init__(M, heads, dim, cap, page, page_bytes, 1, planes)

    @cute.jit
    def __call__(self, iq8p: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor, pos: cute.Tensor,
                 S: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(iq8p, gates, ix32, ixf, pos, S, tm).launch(grid=[self.M * self.tiles, 1, 1], block=[WARP, 1, 1],
                                                               stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, iq8p: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor, pos: cute.Tensor,
               S: cute.Tensor, tm: cute.TiledMma):
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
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
        sw = pw + self.page * (self.dim // 4)
        # pre-wait: which of this lane's two tokens does the producer overwrite? (`pos` is a graph input)
        hit0 = Int32(0)
        hit1 = Int32(0)
        for mm in cutlass.range_constexpr(self.M):
            p = pos[mm].to(Int32)
            hit0 = hit0 | (Int32(1) if t0 == p else Int32(0))
            hit1 = hit1 | (Int32(1) if t1 == p else Int32(0))
        # pre-wait gather: the A fragments of all K-blocks and the two key scales (possibly stale / torn for the
        # hit tokens -- re-read below)
        r32s = []
        rAs = []
        for kb in cutlass.range_constexpr(self.KB):
            r32 = cute.make_rmem_tensor((4,), Int32)
            r32[0] = ix32[w0 + kb * 8 + (k0 >> 2)]
            r32[1] = ix32[w1 + kb * 8 + (k0 >> 2)]
            r32[2] = ix32[w0 + kb * 8 + (k1 >> 2)]
            r32[3] = ix32[w1 + kb * 8 + (k1 >> 2)]
            r32s.append(r32)
            rAs.append(cute.make_tensor(cute.recast_ptr(r32.iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1))))
        sc0 = ixf[sw + slot0]
        sc1 = ixf[sw + slot1]
        cute.arch.griddepcontrol_wait()                 # iq8 / gates below come from the producer grid
        cute.arch.griddepcontrol_launch_dependents()
        if hit0 != 0:                                   # re-read the words the producer wrote (final values now visible)
            for kb in cutlass.range_constexpr(self.KB):
                r32s[kb][0] = ix32[w0 + kb * 8 + (k0 >> 2)]
                r32s[kb][2] = ix32[w0 + kb * 8 + (k1 >> 2)]
            sc0 = ixf[sw + slot0]
        if hit1 != 0:
            for kb in cutlass.range_constexpr(self.KB):
                r32s[kb][1] = ix32[w1 + kb * 8 + (k0 >> 2)]
                r32s[kb][3] = ix32[w1 + kb * 8 + (k1 >> 2)]
            sc1 = ixf[sw + slot1]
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
            key_planes_store(score_key(tot0 * sc0), score_key(tot1 * sc1), row0 * 2, row1 * 2, h0 == 0,
                             S, (m * self.tiles + tile) * 16)
        else:
            if h0 == 0:
                p = pos[m].to(Int32)
                ninf = Float32(-float('inf'))
                S[m * self.cap + t0] = (tot0 * sc0) if t0 <= p else ninf
                S[m * self.cap + t1] = (tot1 * sc1) if t1 <= p else ninf


class IndexScoresT5:

    NCH = 96                                     # MMA N per chunk (3 query rows x 32 heads)
    TPB = 128
    pad_ok = False

    def __init__(self, M: int, heads: int, dim: int, cap: int, page: int, page_bytes: int, forced_exit: int = 0,
                 zero_hh: int = 0):
        assert dim == 128 and heads == 32 and page == 64 and cap % page == 0
        assert (M * heads) % self.NCH == 0 or self.pad_ok, 'M must be a multiple of 3 (96-wide MMA chunks)'
        self.M, self.heads, self.dim, self.cap = M, heads, dim, cap
        self.zero_hh = zero_hh
        self.page, self.page_bytes = page, page_bytes
        self.forced_exit = forced_exit
        self.pwords = page_bytes // 4
        self.N = M * heads
        self.NB = -(-self.N // self.NCH)         # 2 at M = 6, 3 at M = 9; rounded UP under pad_ok (a partial last chunk)
        self.NPAD = self.NB * self.NCH           # rows of the (possibly padded) B operand the TMA describes
        self.pages = cap // page
        self.spans = (self.pages + 1) // 2
        self.tiles = cap // 16
        self.mma_tiler = (128, self.NCH, 128)

    @cute.jit
    def __call__(self, iq8d: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor,
                 pos: cute.Tensor, S: cute.Tensor, stream):
        tiled_mma = sm100_helpers.make_trivial_tiled_mma(
            Float8E4M3FN, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,
            Float32, tcgen05.CtaGroup.ONE, self.mma_tiler[:2])
        sA_layout = sm100_helpers.make_smem_layout_a(tiled_mma, self.mma_tiler, Float8E4M3FN, 1)
        sB_layout = sm100_helpers.make_smem_layout_b(tiled_mma, self.mma_tiler, Float8E4M3FN, self.NB)
        self.kernel(iq8d, gates, ix32, ixf, S, tiled_mma, sA_layout, sB_layout).launch(
            grid=[self.spans, 1, 1], block=[self.TPB, 1, 1], stream=stream, use_pdl=PDL and PDL_SCORES)

    @cute.jit
    def _swz16(self, row, c16):
        """Word offset (Int32 units) of the 16-byte chunk (row, c16) under S<3,4,3> over row-major width 128 B."""
        return row * 32 + ((c16 ^ (row & 7)) << 2)

    @cute.kernel
    def kernel(self, iq8d: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor,
               S: cute.Tensor, tiled_mma: cute.TiledMma, sA_layout: cute.ComposedLayout,
               sB_layout: cute.ComposedLayout):
        pdl_start()
        tid, _, _ = cute.arch.thread_idx()
        span, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_holding_buf: Int32
            sGates: cute.struct.Align[cute.struct.MemRange[Float32, self.N], 16]
            sSk: cute.struct.Align[cute.struct.MemRange[Float32, self.TPB], 16]
            sKeys: cute.struct.Align[cute.struct.MemRange[Int32, self.M * self.TPB], 16]
            sA: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, 128 * 128], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, self.NB * self.NCH * 128], 1024]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        mbar_ptr = storage.mbar.data_ptr()
        tmem_holding_buf = storage.tmem_holding_buf
        sGates = storage.sGates.get_tensor(cute.make_layout((self.N,)))
        sSk = storage.sSk.get_tensor(cute.make_layout((self.TPB,)))
        sKeys = storage.sKeys.get_tensor(cute.make_layout((self.M * self.TPB,)))
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sA32 = cute.make_tensor(cute.recast_ptr(storage.sA.data_ptr(), dtype=Int32),
                                cute.make_layout((128 * 32,)))
        sB32 = cute.make_tensor(cute.recast_ptr(storage.sB.data_ptr(), dtype=Int32),
                                cute.make_layout((self.NB * self.NCH * 32,)))
        iq32 = cute.make_tensor(cute.recast_ptr(iq8d.iterator, dtype=Int32),
                                cute.make_layout((self.N * 32,)))

        if tid == 0:
            cute.arch.mbarrier_init(mbar_ptr, 1)
        if warp == 0:
            cute.arch.alloc_tmem(Int32(512), tmem_holding_buf)
            cute.arch.sync_warp()

        r4 = cute.make_rmem_tensor((4,), Int32)
        z4 = cute.make_rmem_tensor((4,), Int32)
        for i in cutlass.range_constexpr(4):
            z4[i] = 0

        # stage B: the dense query rows into the swizzled chunk layout (chunk stride NCH * 32 words)
        for rr in cutlass.range_constexpr((self.N + self.TPB - 1) // self.TPB):
            r = rr * self.TPB + tid
            if r < self.N:
                ch = r // self.NCH
                rc = r - ch * self.NCH
                for c in cutlass.range_constexpr(8):
                    src = cute.make_tensor((iq32.iterator + (r * 32 + c * 4)).align(16),
                                           cute.make_layout((4,)))
                    cute.autovec_copy(src, r4)
                    dst = cute.make_tensor(
                        (sB32.iterator + (ch * self.NCH * 32 + self._swz16(rc, c))).align(16),
                        cute.make_layout((4,)))
                    cute.autovec_copy(r4, dst)
                sGates[r] = gates[r]

        # stage A: the span's 128 key rows (2 pages, contiguous per page), zero-fill past the last page
        pg = span * 2 + tid // self.page
        slot = tid - (tid // self.page) * self.page
        if pg < self.pages:
            base = pg * self.pwords + slot * 32
            for c in cutlass.range_constexpr(8):
                src = cute.make_tensor((ix32.iterator + (base + c * 4)).align(16),
                                       cute.make_layout((4,)))
                cute.autovec_copy(src, r4)
                dst = cute.make_tensor((sA32.iterator + self._swz16(tid, c)).align(16),
                                       cute.make_layout((4,)))
                cute.autovec_copy(r4, dst)
            sSk[tid] = ixf[pg * self.pwords + self.page * 32 + slot]
        else:
            for c in cutlass.range_constexpr(8):
                dst = cute.make_tensor((sA32.iterator + self._swz16(tid, c)).align(16),
                                       cute.make_layout((4,)))
                cute.autovec_copy(z4, dst)
            sSk[tid] = Float32(0.0)

        cute.arch.barrier()

        # MMA (warp 0): NB chunks x 4 K-blocks, acc chunk ch at tmem cols [96 ch, 96 ch + 96)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        thr_mma = tiled_mma.get_slice(0)
        tCtAcc_fake = thr_mma.make_fragment_C(acc_shape)
        tmem_ptr = cute.make_ptr(Float32, 0, mem_space=cute.AddressSpace.tmem, assumed_align=16)
        if warp == 0:
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            for ch in cutlass.range_constexpr(self.NB):
                acc = cute.make_tensor(tmem_ptr + ch * self.NCH, tCtAcc_fake.layout)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kb in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc, tCrA[None, None, kb, 0], tCrB[None, None, kb, ch], acc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(mbar_ptr)
            cute.arch.relinquish_tmem_alloc_permit()

        cute.arch.mbarrier_wait(mbar_ptr, Int32(0))

        # epilogue: thread <-> token row; relu * gate summed per m; * s_k; keys through smem
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        zero = Float32(0.0)
        sk = sSk[tid]
        for ch in cutlass.range_constexpr(self.NB):
            acc = cute.make_tensor(tmem_ptr + ch * self.NCH, tCtAcc_fake.layout)
            thr_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, acc).get_slice(tid)
            tS_t2r = thr_tmem_load.partition_S(acc)
            frag_shape = thr_tmem_load.partition_D(
                cute.make_identity_tensor(acc.shape)).shape
            tSrS = cute.make_rmem_tensor(frag_shape, Float32)
            cute.copy(thr_tmem_load, tS_t2r, tSrS)
            cute.arch.fence_view_async_tmem_load()
            for mm in cutlass.range_constexpr(self.NCH // self.heads):
                acc_m = Float32(0.0)
                for h in cutlass.range_constexpr(self.heads):
                    j = mm * self.heads + h
                    v = tSrS[j]
                    v = v if v > zero else zero
                    acc_m = acc_m + v * sGates[ch * self.NCH + j]
                m = ch * (self.NCH // self.heads) + mm
                sKeys[m * self.TPB + tid] = score_key(acc_m * sk).bitcast(Int32)

        cute.arch.barrier()

        # planes: word (m, tile, r) in the key_planes_store convention
        U = cutlass.Uint32
        nwords = self.M * 8 * 16
        for wi in cutlass.range_constexpr((nwords + self.TPB - 1) // self.TPB):
            w = wi * self.TPB + tid
            if w < nwords:
                m = w // 128
                rem = w - m * 128
                tl = rem // 16
                r = rem - tl * 16
                gtile = span * 8 + tl
                if gtile < self.tiles:
                    shift = 30 - 2 * r
                    word = U(0)
                    for j in cutlass.range_constexpr(16):
                        kj = sKeys[m * self.TPB + tl * 16 + j].bitcast(U)
                        word = word | (((kj >> shift) & U(3)) << (2 * j))
                    S[(m * self.tiles + gtile) * 16 + r] = word.bitcast(Int32)

        cute.arch.barrier()
        if warp == 0:
            tmem_ptr_dealloc = cute.arch.retrieve_tmem_ptr(
                Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf)
            cute.arch.dealloc_tmem(tmem_ptr_dealloc, Int32(512))


class IndexScoresT5L(IndexScoresT5):
    """    Why: T5 allocates the full 512 tmem columns as its first instruction, so on any SM only one
    CTA makes progress at a time and its A/B staging, MMA and epilogue are all serial. Staging
    BEFORE the alloc lets a queued CTA's staging overlap the tmem-holding CTA's MMA + epilogue
    (hardware-scheduled pipelining; smem admits 3-5 resident CTAs), and the 801-CTA drain tail
    keeps the PDL overlap with the following topk kernels — which the persistent variant
    (IndexScoresT6) loses: faster isolated at NB = 2 but whole-call SLOWER (see its docstring).
    Kernel body is a copy of the parent's with only the alloc moved; __call__/__init__/_swz16
    are inherited.
    """

    @cute.kernel
    def kernel(self, iq8d: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor,
               S: cute.Tensor, tiled_mma: cute.TiledMma, sA_layout: cute.ComposedLayout,
               sB_layout: cute.ComposedLayout):
        pdl_start()
        tid, _, _ = cute.arch.thread_idx()
        span, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_holding_buf: Int32
            sGates: cute.struct.Align[cute.struct.MemRange[Float32, self.N], 16]
            sSk: cute.struct.Align[cute.struct.MemRange[Float32, self.TPB], 16]
            sKeys: cute.struct.Align[cute.struct.MemRange[Int32, self.M * self.TPB], 16]
            sA: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, 128 * 128], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, self.NB * self.NCH * 128], 1024]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        mbar_ptr = storage.mbar.data_ptr()
        tmem_holding_buf = storage.tmem_holding_buf
        sGates = storage.sGates.get_tensor(cute.make_layout((self.N,)))
        sSk = storage.sSk.get_tensor(cute.make_layout((self.TPB,)))
        sKeys = storage.sKeys.get_tensor(cute.make_layout((self.M * self.TPB,)))
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sA32 = cute.make_tensor(cute.recast_ptr(storage.sA.data_ptr(), dtype=Int32),
                                cute.make_layout((128 * 32,)))
        sB32 = cute.make_tensor(cute.recast_ptr(storage.sB.data_ptr(), dtype=Int32),
                                cute.make_layout((self.NB * self.NCH * 32,)))
        iq32 = cute.make_tensor(cute.recast_ptr(iq8d.iterator, dtype=Int32),
                                cute.make_layout((self.N * 32,)))

        if tid == 0:
            cute.arch.mbarrier_init(mbar_ptr, 1)

        r4 = cute.make_rmem_tensor((4,), Int32)
        z4 = cute.make_rmem_tensor((4,), Int32)
        for i in cutlass.range_constexpr(4):
            z4[i] = 0

        # stage B: the dense query rows into the swizzled chunk layout (BEFORE the tmem alloc)
        for rr in cutlass.range_constexpr((self.N + self.TPB - 1) // self.TPB):
            r = rr * self.TPB + tid
            if r < self.N:
                ch = r // self.NCH
                rc = r - ch * self.NCH
                for c in cutlass.range_constexpr(8):
                    src = cute.make_tensor((iq32.iterator + (r * 32 + c * 4)).align(16),
                                           cute.make_layout((4,)))
                    cute.autovec_copy(src, r4)
                    dst = cute.make_tensor(
                        (sB32.iterator + (ch * self.NCH * 32 + self._swz16(rc, c))).align(16),
                        cute.make_layout((4,)))
                    cute.autovec_copy(r4, dst)
                sGates[r] = gates[r]

        # stage A: the span's 128 key rows (2 pages, contiguous per page), zero-fill past the last page
        pg = span * 2 + tid // self.page
        slot = tid - (tid // self.page) * self.page
        if pg < self.pages:
            base = pg * self.pwords + slot * 32
            for c in cutlass.range_constexpr(8):
                src = cute.make_tensor((ix32.iterator + (base + c * 4)).align(16),
                                       cute.make_layout((4,)))
                cute.autovec_copy(src, r4)
                dst = cute.make_tensor((sA32.iterator + self._swz16(tid, c)).align(16),
                                       cute.make_layout((4,)))
                cute.autovec_copy(r4, dst)
            sSk[tid] = ixf[pg * self.pwords + self.page * 32 + slot]
        else:
            for c in cutlass.range_constexpr(8):
                dst = cute.make_tensor((sA32.iterator + self._swz16(tid, c)).align(16),
                                       cute.make_layout((4,)))
                cute.autovec_copy(z4, dst)
            sSk[tid] = Float32(0.0)

        cute.arch.barrier()

        # LATE tmem alloc: the staging above overlapped the previous CTA's tmem-holding phase
        if warp == 0:
            cute.arch.alloc_tmem(Int32(512), tmem_holding_buf)
            cute.arch.sync_warp()

        # MMA (warp 0): NB chunks x 4 K-blocks, acc chunk ch at tmem cols [96 ch, 96 ch + 96)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        thr_mma = tiled_mma.get_slice(0)
        tCtAcc_fake = thr_mma.make_fragment_C(acc_shape)
        tmem_ptr = cute.make_ptr(Float32, 0, mem_space=cute.AddressSpace.tmem, assumed_align=16)
        if warp == 0:
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            for ch in cutlass.range_constexpr(self.NB):
                acc = cute.make_tensor(tmem_ptr + ch * self.NCH, tCtAcc_fake.layout)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kb in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc, tCrA[None, None, kb, 0], tCrB[None, None, kb, ch], acc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(mbar_ptr)
            cute.arch.relinquish_tmem_alloc_permit()

        cute.arch.mbarrier_wait(mbar_ptr, Int32(0))

        # epilogue: thread <-> token row; relu * gate summed per m; * s_k; keys through smem
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        zero = Float32(0.0)
        sk = sSk[tid]
        for ch in cutlass.range_constexpr(self.NB):
            acc = cute.make_tensor(tmem_ptr + ch * self.NCH, tCtAcc_fake.layout)
            thr_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, acc).get_slice(tid)
            tS_t2r = thr_tmem_load.partition_S(acc)
            frag_shape = thr_tmem_load.partition_D(
                cute.make_identity_tensor(acc.shape)).shape
            tSrS = cute.make_rmem_tensor(frag_shape, Float32)
            cute.copy(thr_tmem_load, tS_t2r, tSrS)
            cute.arch.fence_view_async_tmem_load()
            for mm in cutlass.range_constexpr(self.NCH // self.heads):
                acc_m = Float32(0.0)
                for h in cutlass.range_constexpr(self.heads):
                    j = mm * self.heads + h
                    v = tSrS[j]
                    v = v if v > zero else zero
                    acc_m = acc_m + v * sGates[ch * self.NCH + j]
                m = ch * (self.NCH // self.heads) + mm
                sKeys[m * self.TPB + tid] = score_key(acc_m * sk).bitcast(Int32)

        cute.arch.barrier()

        # planes: word (m, tile, r) in the key_planes_store convention
        U = cutlass.Uint32
        nwords = self.M * 8 * 16
        for wi in cutlass.range_constexpr((nwords + self.TPB - 1) // self.TPB):
            w = wi * self.TPB + tid
            if w < nwords:
                m = w // 128
                rem = w - m * 128
                tl = rem // 16
                r = rem - tl * 16
                gtile = span * 8 + tl
                if gtile < self.tiles:
                    shift = 30 - 2 * r
                    word = U(0)
                    for j in cutlass.range_constexpr(16):
                        kj = sKeys[m * self.TPB + tl * 16 + j].bitcast(U)
                        word = word | (((kj >> shift) & U(3)) << (2 * j))
                    S[(m * self.tiles + gtile) * 16 + r] = word.bitcast(Int32)

        cute.arch.barrier()
        if warp == 0:
            tmem_ptr_dealloc = cute.arch.retrieve_tmem_ptr(
                Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf)
            cute.arch.dealloc_tmem(tmem_ptr_dealloc, Int32(512))


class IndexScoresT5T(IndexScoresT5L):

    @cute.jit
    def __call__(self, iq8d: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor,
                 pos: cute.Tensor, S: cute.Tensor, HH: cute.Tensor, stream):
        tiled_mma = sm100_helpers.make_trivial_tiled_mma(
            Float8E4M3FN, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,
            Float32, tcgen05.CtaGroup.ONE, self.mma_tiler[:2])
        sA_layout = sm100_helpers.make_smem_layout_a(tiled_mma, self.mma_tiler, Float8E4M3FN, 1)
        sB_layout = sm100_helpers.make_smem_layout_b(tiled_mma, self.mma_tiler, Float8E4M3FN, self.NB)
        # gmem views for TMA: A = the index-cache key rows as ((64, pages), 128) fp8 —
        # rows contiguous within a page (128 B), pages page_bytes apart; B = the dense
        # query rows (N, 128) fp8 compact.
        mA = cute.make_tensor(cute.recast_ptr(ix32.iterator, dtype=Float8E4M3FN),
                              cute.make_layout(((self.page, self.pages), self.dim),
                                               stride=((self.dim, self.page_bytes), 1)))
        mB = cute.make_tensor(cute.recast_ptr(iq8d.iterator, dtype=Float8E4M3FN),
                              cute.make_layout((self.N, self.dim), stride=(self.dim, 1)))
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            op, mA, cute.select(sA_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            op, mB, cute.select(sB_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        self.kernel(iq8d, gates, ix32, ixf, pos, S, HH, tiled_mma, sA_layout, sB_layout,
                    tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b).launch(
            grid=[self.spans, 1, 1], block=[self.TPB, 1, 1], stream=stream,
            use_pdl=PDL and PDL_SCORES)

    @cute.kernel
    def kernel(self, iq8d: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor,
               pos: cute.Tensor, S: cute.Tensor, HH: cute.Tensor, tiled_mma: cute.TiledMma, sA_layout: cute.ComposedLayout,
               sB_layout: cute.ComposedLayout, tma_atom_a: cute.CopyAtom,
               mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        span, _, _ = cute.arch.block_idx()
        zero_hh(HH, span, tid, self.spans, self.TPB, self.zero_hh)      # rs3: before any exit or wait
        if cutlass.const_expr(PREW == 2):
            # a dead span exits before the wait (it reads only the graph input `positions`); CTA 0 waits before any
            # exit so that this grid's completion implies its predecessor's (see IndexScoresT5Q)
            plast = pos[self.M - 1].to(Int32)
            if span == 0:
                pdl_start()
            forced_shortcut_p(plast, self.forced_exit)
            prefix_exit(span * 128, plast)
            if span != 0:
                pdl_start()
        else:
            # positions[M - 1] (the longest prefix; a graph input) -- before the wait under PREW, after it otherwise
            plast = pos_then_pdl_start(pos, self.M - 1)
            forced_shortcut_p(plast, self.forced_exit)
            # a span past the longest row's live prefix: exit before the mbarrier init, TMA issue and tmem alloc
            prefix_exit(span * 128, plast)
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_holding_buf: Int32
            sGates: cute.struct.Align[cute.struct.MemRange[Float32, self.N], 16]
            sKeys: cute.struct.Align[cute.struct.MemRange[Int32, self.M * self.TPB], 16]
            sA: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, 128 * 128], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, self.NB * self.NCH * 128], 1024]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        tma_bar = storage.mbar.data_ptr()
        mma_bar = storage.mbar.data_ptr() + 1
        tmem_holding_buf = storage.tmem_holding_buf
        sGates = storage.sGates.get_tensor(cute.make_layout((self.N,)))
        sKeys = storage.sKeys.get_tensor(cute.make_layout((self.M * self.TPB,)))
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)

        _rs_push('setup')
        if tid == 0:
            cute.arch.mbarrier_init(tma_bar, 1)
            cute.arch.mbarrier_init(mma_bar, 1)
            # generic->async-proxy visibility of the barrier init: REQUIRED before the TMA
            # engine may complete against tma_bar (missing it hangs the wait)
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        # TMA partition: gmem tiles of A (M-tile = span) and B (N-tile = chunk)
        thr_mma = tiled_mma.get_slice(0)
        gA_mk = cute.local_tile(mA_tma, cute.select(self.mma_tiler, mode=[0, 2]), (None, None))
        tSgA = thr_mma.partition_A(gA_mk)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, cute.make_layout(1),
            cute.group_modes(sA, 0, 3), cute.group_modes(tSgA, 0, 3))
        gB_nk = cute.local_tile(mB_tma, cute.select(self.mma_tiler, mode=[1, 2]), (None, None))
        tSgB = thr_mma.partition_B(gB_nk)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, 0, cute.make_layout(1),
            cute.group_modes(sB, 0, 3), cute.group_modes(tSgB, 0, 3))

        # cute.copy of a TMA atom emits elect.sync with a FULL-WARP mask: it must run with
        # the whole warp converged (only expect_tx is single-threaded) — running it under
        # `if tid == 0` deadlocks the elect (PTX evidence: results/dev/tma_ptx_dump.py)
        if warp == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    tma_bar, 128 * 128 + self.NB * self.NCH * 128)
            cute.copy(tma_atom_a, tAgA[None, span, 0], tAsA[None, 0], tma_bar_ptr=tma_bar)
            for ch in cutlass.range_constexpr(self.NB):
                cute.copy(tma_atom_b, tBgB[None, ch, 0], tBsB[None, ch], tma_bar_ptr=tma_bar)

        # per-thread s_k (register, T6-style) + gates while the TMA streams
        pg = span * 2 + tid // self.page
        slot = tid - (tid // self.page) * self.page
        sk = Float32(0.0)
        if pg < self.pages:
            sk = ixf[pg * self.pwords + self.page * 32 + slot]
        for rr in cutlass.range_constexpr((self.N + self.TPB - 1) // self.TPB):
            r = rr * self.TPB + tid
            if r < self.N:
                sGates[r] = gates[r]
        cute.arch.barrier()
        _rs_pop()
        _rs_push('tma_wait')
        cute.arch.mbarrier_wait(tma_bar, Int32(0))
        _rs_pop()
        _rs_push('tmem_alloc')
        if warp == 0:
            cute.arch.alloc_tmem(Int32(512), tmem_holding_buf)
            cute.arch.sync_warp()
        _rs_pop()
        _rs_push('mma')

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = thr_mma.make_fragment_C(acc_shape)
        tmem_ptr = cute.make_ptr(Float32, 0, mem_space=cute.AddressSpace.tmem, assumed_align=16)
        if warp == 0:
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            for ch in cutlass.range_constexpr(self.NB):
                acc = cute.make_tensor(tmem_ptr + ch * self.NCH, tCtAcc_fake.layout)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kb in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc, tCrA[None, None, kb, 0], tCrB[None, None, kb, ch], acc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(mma_bar)
            cute.arch.relinquish_tmem_alloc_permit()

        _rs_pop()
        _rs_push('mma_wait')
        cute.arch.mbarrier_wait(mma_bar, Int32(0))
        _rs_pop()
        _rs_push('keys')
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        zero = Float32(0.0)
        for ch in cutlass.range_constexpr(self.NB):
            acc = cute.make_tensor(tmem_ptr + ch * self.NCH, tCtAcc_fake.layout)
            thr_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, acc).get_slice(tid)
            tS_t2r = thr_tmem_load.partition_S(acc)
            frag_shape = thr_tmem_load.partition_D(
                cute.make_identity_tensor(acc.shape)).shape
            tSrS = cute.make_rmem_tensor(frag_shape, Float32)
            cute.copy(thr_tmem_load, tS_t2r, tSrS)
            cute.arch.fence_view_async_tmem_load()
            for mm in cutlass.range_constexpr(self.NCH // self.heads):
                acc_m = Float32(0.0)
                for h in cutlass.range_constexpr(self.heads):
                    j = mm * self.heads + h
                    v = tSrS[j]
                    v = v if v > zero else zero
                    acc_m = acc_m + v * sGates[ch * self.NCH + j]
                m = ch * (self.NCH // self.heads) + mm
                sKeys[m * self.TPB + tid] = score_key(acc_m * sk).bitcast(Int32)

        cute.arch.barrier()
        _rs_pop()
        _rs_push('planes')
        U = cutlass.Uint32
        nwords = self.M * 8 * 16
        for wi in cutlass.range_constexpr((nwords + self.TPB - 1) // self.TPB):
            w = wi * self.TPB + tid
            if w < nwords:
                m = w // 128
                rem = w - m * 128
                tl = rem // 16
                r = rem - tl * 16
                gtile = span * 8 + tl
                if gtile < self.tiles:
                    shift = 30 - 2 * r
                    word = U(0)
                    for j in cutlass.range_constexpr(16):
                        kj = sKeys[m * self.TPB + tl * 16 + j].bitcast(U)
                        word = word | (((kj >> shift) & U(3)) << (2 * j))
                    S[(m * self.tiles + gtile) * 16 + r] = word.bitcast(Int32)

        cute.arch.barrier()
        _rs_pop()
        if warp == 0:
            tmem_ptr_dealloc = cute.arch.retrieve_tmem_ptr(
                Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf)
            cute.arch.dealloc_tmem(tmem_ptr_dealloc, Int32(512))


class IndexScoresT5C(IndexScoresT5T):
    TMEM_COLS = 128

    @cute.kernel
    def kernel(self, iq8d: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor,
               pos: cute.Tensor, S: cute.Tensor, HH: cute.Tensor, tiled_mma: cute.TiledMma, sA_layout: cute.ComposedLayout,
               sB_layout: cute.ComposedLayout, tma_atom_a: cute.CopyAtom,
               mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        span, _, _ = cute.arch.block_idx()
        zero_hh(HH, span, tid, self.spans, self.TPB, self.zero_hh)      # rs3 / fused_rs: before any exit or wait
        if cutlass.const_expr(PREW == 2):
            plast = pos[self.M - 1].to(Int32)
            if span == 0:
                pdl_start()                                       # CTA 0 waits before any exit (see IndexScoresT5Q)
            forced_shortcut_p(plast, self.forced_exit)
            prefix_exit(span * 128, plast)
            if span != 0:
                pdl_start()
        else:
            plast = pos_then_pdl_start(pos, self.M - 1)
            forced_shortcut_p(plast, self.forced_exit)
            prefix_exit(span * 128, plast)
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_holding_buf: Int32
            sGates: cute.struct.Align[cute.struct.MemRange[Float32, self.N], 16]
            sKeys: cute.struct.Align[cute.struct.MemRange[Int32, self.M * self.TPB], 16]
            sA: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, 128 * 128], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, self.NB * self.NCH * 128], 1024]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        tma_bar = storage.mbar.data_ptr()
        mma_bar = storage.mbar.data_ptr() + 1
        tmem_holding_buf = storage.tmem_holding_buf
        sGates = storage.sGates.get_tensor(cute.make_layout((self.N,)))
        sKeys = storage.sKeys.get_tensor(cute.make_layout((self.M * self.TPB,)))
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)

        _rs_push('setup')
        if tid == 0:
            cute.arch.mbarrier_init(tma_bar, 1)
            cute.arch.mbarrier_init(mma_bar, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        thr_mma = tiled_mma.get_slice(0)
        gA_mk = cute.local_tile(mA_tma, cute.select(self.mma_tiler, mode=[0, 2]), (None, None))
        tSgA = thr_mma.partition_A(gA_mk)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, cute.make_layout(1),
            cute.group_modes(sA, 0, 3), cute.group_modes(tSgA, 0, 3))
        gB_nk = cute.local_tile(mB_tma, cute.select(self.mma_tiler, mode=[1, 2]), (None, None))
        tSgB = thr_mma.partition_B(gB_nk)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, 0, cute.make_layout(1),
            cute.group_modes(sB, 0, 3), cute.group_modes(tSgB, 0, 3))

        if warp == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    tma_bar, 128 * 128 + self.NB * self.NCH * 128)
            cute.copy(tma_atom_a, tAgA[None, span, 0], tAsA[None, 0], tma_bar_ptr=tma_bar)
            for ch in cutlass.range_constexpr(self.NB):
                cute.copy(tma_atom_b, tBgB[None, ch, 0], tBsB[None, ch], tma_bar_ptr=tma_bar)

        pg = span * 2 + tid // self.page
        slot = tid - (tid // self.page) * self.page
        sk = Float32(0.0)
        if pg < self.pages:
            sk = ixf[pg * self.pwords + self.page * 32 + slot]
        for rr in cutlass.range_constexpr((self.N + self.TPB - 1) // self.TPB):
            r = rr * self.TPB + tid
            if r < self.N:
                sGates[r] = gates[r]
        cute.arch.barrier()
        _rs_pop()
        _rs_push('tma_wait')
        cute.arch.mbarrier_wait(tma_bar, Int32(0))
        _rs_pop()
        _rs_push('tmem_alloc')
        if warp == 0:
            cute.arch.alloc_tmem(Int32(self.TMEM_COLS), tmem_holding_buf)
            cute.arch.sync_warp()
        cute.arch.barrier()                                        # the allocation's address is in tmem_holding_buf
        # T5T addresses its accumulators at column 0, which is where an allocation of ALL 512 columns lands; a
        # 128-column allocation may land at 128 / 256 / 384 when other CTAs of the SM hold theirs -- use the real base
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf)
        _rs_pop()

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = thr_mma.make_fragment_C(acc_shape)
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        zero = Float32(0.0)
        acc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)         # every chunk: columns [0, 96)
        for ch in cutlass.range_constexpr(self.NB):
            _rs_push('mma')
            if warp == 0:
                tCrA = tiled_mma.make_fragment_A(sA)
                tCrB = tiled_mma.make_fragment_B(sB)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kb in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc, tCrA[None, None, kb, 0], tCrB[None, None, kb, ch], acc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(mma_bar)
                if cutlass.const_expr(ch == 0):
                    cute.arch.relinquish_tmem_alloc_permit()
            _rs_pop()
            _rs_push('mma_wait')
            cute.arch.mbarrier_wait(mma_bar, Int32(ch & 1))
            _rs_pop()
            _rs_push('keys')
            thr_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, acc).get_slice(tid)
            tS_t2r = thr_tmem_load.partition_S(acc)
            frag_shape = thr_tmem_load.partition_D(
                cute.make_identity_tensor(acc.shape)).shape
            tSrS = cute.make_rmem_tensor(frag_shape, Float32)
            cute.copy(thr_tmem_load, tS_t2r, tSrS)
            cute.arch.fence_view_async_tmem_load()
            for mm in cutlass.range_constexpr(self.NCH // self.heads):
                acc_m = Float32(0.0)
                for h in cutlass.range_constexpr(self.heads):
                    j = mm * self.heads + h
                    v = tSrS[j]
                    v = v if v > zero else zero
                    acc_m = acc_m + v * sGates[ch * self.NCH + j]
                m = ch * (self.NCH // self.heads) + mm
                sKeys[m * self.TPB + tid] = score_key(acc_m * sk).bitcast(Int32)
            cute.arch.barrier()                                    # tmem read by every thread before the next MMA / the planes
            _rs_pop()

        _rs_push('planes')
        U = cutlass.Uint32
        nwords = self.M * 8 * 16
        for wi in cutlass.range_constexpr((nwords + self.TPB - 1) // self.TPB):
            w = wi * self.TPB + tid
            if w < nwords:
                m = w // 128
                rem = w - m * 128
                tl = rem // 16
                r = rem - tl * 16
                gtile = span * 8 + tl
                if gtile < self.tiles:
                    shift = 30 - 2 * r
                    word = U(0)
                    for j in cutlass.range_constexpr(16):
                        kj = sKeys[m * self.TPB + tl * 16 + j].bitcast(U)
                        word = word | (((kj >> shift) & U(3)) << (2 * j))
                    S[(m * self.tiles + gtile) * 16 + r] = word.bitcast(Int32)
        cute.arch.barrier()
        _rs_pop()
        if warp == 0:
            cute.arch.dealloc_tmem(tmem_ptr, Int32(self.TMEM_COLS))


class IndexScoresT5P(IndexScoresT5T):

    TMEM_COLS = 128                                               # v2: T5C's allocation (four fit an SM), chunk-serial rounds

    def __init__(self, M: int, heads: int, dim: int, cap: int, page: int, page_bytes: int, forced_exit: int = 0,
                 zero_hh: int = 0, G: int = 444):
        super().__init__(M, heads, dim, cap, page, page_bytes, forced_exit=forced_exit, zero_hh=zero_hh)
        assert G > 0
        self.G = min(G, self.spans)
        self.niter = (self.spans + self.G - 1) // self.G

    @cute.jit
    def __call__(self, iq8d: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor,
                 pos: cute.Tensor, S: cute.Tensor, HH: cute.Tensor, stream):
        tiled_mma = sm100_helpers.make_trivial_tiled_mma(
            Float8E4M3FN, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,
            Float32, tcgen05.CtaGroup.ONE, self.mma_tiler[:2])
        sA_layout = sm100_helpers.make_smem_layout_a(tiled_mma, self.mma_tiler, Float8E4M3FN, 1)
        sB_layout = sm100_helpers.make_smem_layout_b(tiled_mma, self.mma_tiler, Float8E4M3FN, self.NB)
        mA = cute.make_tensor(cute.recast_ptr(ix32.iterator, dtype=Float8E4M3FN),
                              cute.make_layout(((self.page, self.pages), self.dim),
                                               stride=((self.dim, self.page_bytes), 1)))
        mB = cute.make_tensor(cute.recast_ptr(iq8d.iterator, dtype=Float8E4M3FN),
                              cute.make_layout((self.N, self.dim), stride=(self.dim, 1)))
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            op, mA, cute.select(sA_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            op, mB, cute.select(sB_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        self.kernel(iq8d, gates, ix32, ixf, pos, S, HH, tiled_mma, sA_layout, sB_layout,
                    tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b).launch(
            grid=[self.G, 1, 1], block=[self.TPB, 1, 1], stream=stream,
            use_pdl=PDL and PDL_SCORES)

    @cute.kernel
    def kernel(self, iq8d: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor,
               pos: cute.Tensor, S: cute.Tensor, HH: cute.Tensor, tiled_mma: cute.TiledMma, sA_layout: cute.ComposedLayout,
               sB_layout: cute.ComposedLayout, tma_atom_a: cute.CopyAtom,
               mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        zero_hh(HH, b, tid, self.G, self.TPB, self.zero_hh)            # fused_rs / rs3: before any exit or wait
        # positions[M - 1] (the longest prefix; a graph input) before the wait: a CTA whose FIRST span is past it has
        # no live span at all (its spans only grow) and exits before the wait; the forced shortcut likewise.
        # CTA 0 waits before any exit (see IndexScoresT5Q).
        plast = pos[self.M - 1].to(Int32)
        if b == 0:
            pdl_start()
        forced_shortcut_p(plast, self.forced_exit)
        if b * 128 > plast:
            cute.arch.inline_ptx("exit;")
        if b != 0:
            pdl_start()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, 3]
            tmem_holding_buf: Int32
            sGates: cute.struct.Align[cute.struct.MemRange[Float32, self.N], 16]
            sKeys: cute.struct.Align[cute.struct.MemRange[Int32, self.M * self.TPB], 16]
            sA0: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, 128 * 128], 1024]
            sA1: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, 128 * 128], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, self.NB * self.NCH * 128], 1024]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        tma_bar0 = storage.mbar.data_ptr()
        tma_bar1 = storage.mbar.data_ptr() + 1
        mma_bar = storage.mbar.data_ptr() + 2
        tmem_holding_buf = storage.tmem_holding_buf
        sGates = storage.sGates.get_tensor(cute.make_layout((self.N,)))
        sKeys = storage.sKeys.get_tensor(cute.make_layout((self.M * self.TPB,)))
        sA0 = storage.sA0.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sA1 = storage.sA1.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)

        if tid == 0:
            cute.arch.mbarrier_init(tma_bar0, 1)
            cute.arch.mbarrier_init(tma_bar1, 1)
            cute.arch.mbarrier_init(mma_bar, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        # TMA partitions: A (M-tile = span) into either buffer, B (N-tile = chunk) once
        thr_mma = tiled_mma.get_slice(0)
        gA_mk = cute.local_tile(mA_tma, cute.select(self.mma_tiler, mode=[0, 2]), (None, None))
        tSgA = thr_mma.partition_A(gA_mk)
        tAsA0, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, cute.make_layout(1),
            cute.group_modes(sA0, 0, 3), cute.group_modes(tSgA, 0, 3))
        tAsA1, _ = cpasync.tma_partition(
            tma_atom_a, 0, cute.make_layout(1),
            cute.group_modes(sA1, 0, 3), cute.group_modes(tSgA, 0, 3))
        gB_nk = cute.local_tile(mB_tma, cute.select(self.mma_tiler, mode=[1, 2]), (None, None))
        tSgB = thr_mma.partition_B(gB_nk)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, 0, cute.make_layout(1),
            cute.group_modes(sB, 0, 3), cute.group_modes(tSgB, 0, 3))

        # first span: A into buffer 0 and B, one expect_tx on tma_bar0 (converged warp 0, see T5T)
        if warp == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    tma_bar0, 128 * 128 + self.NB * self.NCH * 128)
            cute.copy(tma_atom_a, tAgA[None, b, 0], tAsA0[None, 0], tma_bar_ptr=tma_bar0)
            for ch in cutlass.range_constexpr(self.NB):
                cute.copy(tma_atom_b, tBgB[None, ch, 0], tBsB[None, ch], tma_bar_ptr=tma_bar0)

        # gates (once) and this thread's s_k of the first span, while the TMA streams
        for rr in cutlass.range_constexpr((self.N + self.TPB - 1) // self.TPB):
            r = rr * self.TPB + tid
            if r < self.N:
                sGates[r] = gates[r]
        slot = tid - (tid // self.page) * self.page
        pg = b * 2 + tid // self.page
        skcur = Float32(0.0)
        if pg < self.pages:
            skcur = ixf[pg * self.pwords + self.page * 32 + slot]
        cute.arch.barrier()

        if warp == 0:
            cute.arch.alloc_tmem(Int32(self.TMEM_COLS), tmem_holding_buf)
            cute.arch.sync_warp()
        cute.arch.barrier()
        # the allocation's real base (a 128-column allocation may land at 128 / 256 / 384: T5C)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf)

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = thr_mma.make_fragment_C(acc_shape)
        acc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)         # every chunk: the same 96 columns
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        zero = Float32(0.0)
        U = cutlass.Uint32
        nwords = self.M * 8 * 16
        nmma = 0                                                  # commits so far (static): mma_bar parity

        for it in cutlass.range_constexpr(self.niter):
            span = b + it * self.G
            if span * 128 <= plast:                                # block-uniform: this span is live
                nspan = span + self.G
                nxt = (nspan * 128 <= plast) if (it + 1 < self.niter) else False
                # A(it) landed (buffer it % 2, parity (it // 2) & 1)
                _rs_push('tma_wait')
                if cutlass.const_expr(it % 2 == 0):
                    cute.arch.mbarrier_wait(tma_bar0, Int32((it // 2) & 1))
                else:
                    cute.arch.mbarrier_wait(tma_bar1, Int32((it // 2) & 1))
                _rs_pop()
                sk = skcur
                sknext = Float32(0.0)
                for ch in cutlass.range_constexpr(self.NB):
                    # MMA of chunk ch into the 96 columns (the previous chunk's keys were read: barrier below)
                    _rs_push('mma')
                    if warp == 0:
                        tCrA = tiled_mma.make_fragment_A(sA0 if it % 2 == 0 else sA1)
                        tCrB = tiled_mma.make_fragment_B(sB)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for kb in cutlass.range_constexpr(4):
                            cute.gemm(tiled_mma, acc, tCrA[None, None, kb, 0], tCrB[None, None, kb, ch], acc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(mma_bar)
                        if cutlass.const_expr(it == 0 and ch == 0):
                            cute.arch.relinquish_tmem_alloc_permit()
                    _rs_pop()
                    _rs_push('mma_wait')
                    cute.arch.mbarrier_wait(mma_bar, Int32(nmma & 1))
                    _rs_pop()
                    nmma += 1
                    _rs_push('keys')
                    if cutlass.const_expr(ch == self.NB - 1):
                        # the LAST chunk's MMA has read sA: the NEXT span's A may stream into the other buffer (its
                        # own previous MMA completed at it - 1) under the rest of this epilogue
                        if cutlass.const_expr(it + 1 < self.niter):
                            if nxt:
                                if warp == 0:
                                    if cutlass.const_expr((it + 1) % 2 == 0):
                                        with cute.arch.elect_one():
                                            cute.arch.mbarrier_arrive_and_expect_tx(tma_bar0, 128 * 128)
                                        cute.copy(tma_atom_a, tAgA[None, nspan, 0], tAsA0[None, 0], tma_bar_ptr=tma_bar0)
                                    else:
                                        with cute.arch.elect_one():
                                            cute.arch.mbarrier_arrive_and_expect_tx(tma_bar1, 128 * 128)
                                        cute.copy(tma_atom_a, tAgA[None, nspan, 0], tAsA1[None, 0], tma_bar_ptr=tma_bar1)
                                pgn = nspan * 2 + tid // self.page
                                if pgn < self.pages:
                                    sknext = ixf[pgn * self.pwords + self.page * 32 + slot]
                    # keys of chunk ch: tmem -> registers, relu * gate summed per m, * s_k
                    thr_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, acc).get_slice(tid)
                    tS_t2r = thr_tmem_load.partition_S(acc)
                    frag_shape = thr_tmem_load.partition_D(
                        cute.make_identity_tensor(acc.shape)).shape
                    tSrS = cute.make_rmem_tensor(frag_shape, Float32)
                    cute.copy(thr_tmem_load, tS_t2r, tSrS)
                    cute.arch.fence_view_async_tmem_load()
                    for mm in cutlass.range_constexpr(self.NCH // self.heads):
                        acc_m = Float32(0.0)
                        for h in cutlass.range_constexpr(self.heads):
                            j = mm * self.heads + h
                            v = tSrS[j]
                            v = v if v > zero else zero
                            acc_m = acc_m + v * sGates[ch * self.NCH + j]
                        m = ch * (self.NCH // self.heads) + mm
                        sKeys[m * self.TPB + tid] = score_key(acc_m * sk).bitcast(Int32)
                    cute.arch.barrier()                          # tmem read by every thread before the next MMA
                    _rs_pop()
                skcur = sknext
                _rs_push('planes')
                for wi in cutlass.range_constexpr((nwords + self.TPB - 1) // self.TPB):
                    w = wi * self.TPB + tid
                    if w < nwords:
                        m = w // 128
                        rem = w - m * 128
                        tl = rem // 16
                        r = rem - tl * 16
                        gtile = span * 8 + tl
                        if gtile < self.tiles:
                            shift = 30 - 2 * r
                            word = U(0)
                            for j in cutlass.range_constexpr(16):
                                kj = sKeys[m * self.TPB + tl * 16 + j].bitcast(U)
                                word = word | (((kj >> shift) & U(3)) << (2 * j))
                            S[(m * self.tiles + gtile) * 16 + r] = word.bitcast(Int32)
                cute.arch.barrier()                              # planes done: sKeys free for the next span
                _rs_pop()

        if warp == 0:
            cute.arch.dealloc_tmem(tmem_ptr, Int32(self.TMEM_COLS))


class IndexScoresT5Q(IndexScoresT5P):
    TMEM_COLS = 128
    B_BYTES = 96 * 128                                            # one query chunk (NCH rows x 128 FP8)
    pad_ok = True

    def __init__(self, M: int, heads: int, dim: int, cap: int, page: int, page_bytes: int, forced_exit: int = 0,
                 zero_hh: int = 0, G: int = 592, keys_fmt: bool = False, diag_off: int = 0,
                 one_chunk: bool = False, prefetch_a: bool = False, keys_min: int = 0, pass_hist: bool = False,
                 zero_off: int = 0, hist_min: int = 16384, hist_alias: bool = True, dyn_ctr: int = -1,
                 vrank: int = -1, vworld: int = 8, keys_all: bool = False, pf_n: int = 0, pf_next: bool = False,
                 pre_a: bool = False, pre_a2: bool = False):
        super().__init__(M, heads, dim, cap, page, page_bytes, forced_exit=forced_exit, zero_hh=zero_hh, G=G)
        self.pre_a2 = bool(pre_a2)
        self.pre_a = bool(pre_a)
        self.pf_next = bool(pf_next)
        self.pf_n = int(pf_n)
        assert self.pf_n <= self.G
        self.vrank, self.vworld = int(vrank), int(vworld)
        self.pg_stride = self.vworld if self.vrank >= 0 else 1
        self.pg_base = self.vrank if self.vrank >= 0 else 0
        self.keys_all = bool(keys_all)
        assert not self.keys_all or keys_fmt, 'keys_all: the keys format'
        self.pass_hist = bool(pass_hist)
        self.zero_off = int(zero_off)
        self.hist_min = int(hist_min)                             # rows with positions[m] >= hist_min get a histogram (the select's long rows)
        self.hist_alias = bool(hist_alias) and bool(keys_fmt)     # the histogram in the long rows' unused sKeys slots (DIAGNOSTIC off: own region)
        # dyn_ctr (T5Q_DYN): the HHF word (int offset) of the span queue's counter, zeroed by FusedIndexKcMla every call; -1 = static spans
        self.dyn_ctr = int(dyn_ctr)
        assert self.dyn_ctr < 0 or not one_chunk, 'T5Q_DYN: the two-deep B ring (NB >= 2, set below) is assumed'
        self.keys_min = int(keys_min)                             # with keys_fmt: the keys-row threshold (0 = 16384); alone: TopKSample's rows
        assert not one_chunk or (M <= 3 and self.NB == 1)
        self.NB = 1 if one_chunk else max(self.NB, 2)
        assert not self.pre_a2 or (self.pre_a and self.NB == 1 and self.niter <= 2 and not T5Q_PIPE and not T5Q_DYN), \
            'pre_a2: with pre_a and one_chunk, niter <= 2, the static non-pipelined span loop'
        self.NPAD = self.NB * self.NCH
        # diag_off (DIAGNOSTIC, build.TUNE['t5q_diag']): > 0 = every mbarrier wait is bounded (2M try_wait polls) and a
        # The first warp-leader timeout records count/kind/CTA/span/chunk/warp/parity/spins, then falls through.
        self.diag_off = int(diag_off)
        self.PF = bool(prefetch_a)
        self.keys_fmt = bool(keys_fmt)

    @cute.jit
    def _vpos(self, p: Int32) -> Int32:
        """The rank's virtual prefix position of the real position p (the real one when the pass is not sliced)."""
        if cutlass.const_expr(self.vrank >= 0):
            return virt_pos(p, self.vrank, self.vworld)
        return p

    @cute.jit
    def _pgw(self, pg: Int32) -> Int32:
        """Int32 word offset of virtual page `pg`'s index-cache page (real page pg * pg_stride + pg_base)."""
        return (pg * self.pg_stride + self.pg_base) * self.pwords

    @cute.jit
    def _zero(self, HH: cute.Tensor, b: Int32, tid: Int32):
        """The pass's HHF zeroing: everything but the level-0 histograms under pass_hist (those are FusedIndexKcMla's: this pass
        flushes into them, and a late CTA's zeroing could land after an early CTA's flush), the whole scratch otherwise."""
        if cutlass.const_expr(self.pass_hist):
            zero_hh_seg(HH, b, tid, self.G, self.TPB, self.M, FRS_HB, 256, FRS_HB - 256)      # levels 1-2 of every row
            zero_hh(HH, b, tid, self.G, self.TPB, self.zero_hh, self.zero_off)                 # [SYNC_OFF, TOTAL): counters, block counts
        else:
            zero_hh(HH, b, tid, self.G, self.TPB, self.zero_hh, self.zero_off)

    @cute.jit
    def _wait(self, bar, parity: Int32, kind: cutlass.Constexpr[int], HH: cute.Tensor, b: Int32, it: cutlass.Constexpr[int],
              ch: cutlass.Constexpr[int]):
        """mbarrier wait; with diag_off > 0 a bounded poll that records a timeout in HH instead of hanging."""
        if cutlass.const_expr(self.diag_off > 0):
            done = Int32(0)
            spins = Int32(0)
            while (done == 0) & (spins < Int32(2000000)):
                done = Int32(1) if cute.arch.mbarrier_try_wait(bar, parity) else Int32(0)
                spins = spins + 1
            if done == 0:
                tid, _, _ = cute.arch.thread_idx()
                if tid % 32 == 0:
                    first = cute.arch.atomic_add(HH.iterator + self.diag_off, Int32(1), sem="relaxed", scope="gpu")
                    if first == 0:
                        HH[self.diag_off + 1] = Int32(kind)
                        HH[self.diag_off + 2] = b
                        HH[self.diag_off + 3] = Int32(it)
                        HH[self.diag_off + 4] = Int32(ch)
                        HH[self.diag_off + 5] = tid // 32
                        HH[self.diag_off + 6] = parity
                        HH[self.diag_off + 7] = spins
        elif cutlass.const_expr(T5Q_WAIT == 1):
            done = Int32(0)
            while done == 0:
                done = Int32(1) if cute.arch.mbarrier_try_wait(bar, parity) else Int32(0)
        elif cutlass.const_expr(T5Q_WAIT == 2):
            done = Int32(0)
            while done == 0:
                done = Int32(1) if cute.arch.mbarrier_try_wait(bar, parity) else Int32(0)
                if done == 0:
                    cute.arch.inline_ptx("nanosleep.u32 64;")
        else:
            cute.arch.mbarrier_wait(bar, parity)

    @cute.jit
    def __call__(self, iq8d: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor,
                 pos: cute.Tensor, S: cute.Tensor, HH: cute.Tensor, stream):
        self._launch(iq8d, gates, ix32, ixf, pos, S, HH, HH, stream)       # no prefetch table (pf_n == 0): HH stands in

    @cute.jit
    def call_pf(self, iq8d: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor,
                pos: cute.Tensor, S: cute.Tensor, HH: cute.Tensor, PF: cute.Tensor, stream):
        """pf_n form: `PF` Int64 [pf_n] = the 64 KB-chunk addresses CTAs 0 .. pf_n - 1 prefetch into L2 at entry."""
        self._launch(iq8d, gates, ix32, ixf, pos, S, HH, PF, stream)

    @cute.jit
    def _launch(self, iq8d: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor,
                pos: cute.Tensor, S: cute.Tensor, HH: cute.Tensor, PF: cute.Tensor, stream):
        tiled_mma = sm100_helpers.make_trivial_tiled_mma(
            Float8E4M3FN, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,
            Float32, tcgen05.CtaGroup.ONE, self.mma_tiler[:2])
        sA_layout = sm100_helpers.make_smem_layout_a(tiled_mma, self.mma_tiler, Float8E4M3FN, 2 if self.pre_a2 else 1)
        sB_layout = sm100_helpers.make_smem_layout_b(tiled_mma, self.mma_tiler, Float8E4M3FN, 1 if self.pre_a2 else 2)   # chunk slots
        # rank-sliced pass (vrank >= 0): virtual page j is real page j * pg_stride + pg_base -- the TMA view strides over them
        mA = cute.make_tensor(cute.recast_ptr(ix32.iterator + self.pg_base * self.pwords, dtype=Float8E4M3FN),
                              cute.make_layout(((self.page, self.pages), self.dim),
                                               stride=((self.dim, self.page_bytes * self.pg_stride), 1)))
        # B = the plan's iq8 operand, NPAD rows (= N at M = 6 / 9; whole chunks under scores_anym). TMA/MMA read
        # the padded rows; the constexpr epilogue emits no score for m >= M.
        mB = cute.make_tensor(cute.recast_ptr(iq8d.iterator, dtype=Float8E4M3FN),
                              cute.make_layout((self.NPAD, self.dim), stride=(self.dim, 1)))
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            op, mA, cute.select(sA_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            op, mB, cute.select(sB_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        self.kernel(iq8d, gates, ix32, ixf, pos, S, HH, PF, tiled_mma, sA_layout, sB_layout,
                    tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b).launch(
            grid=[self.G, 1, 1], block=[self.TPB, 1, 1], stream=stream,
            use_pdl=PDL and PDL_SCORES, **_scores_hints())

    @cute.kernel
    def kernel(self, iq8d: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor,
               pos: cute.Tensor, S: cute.Tensor, HH: cute.Tensor, PF: cute.Tensor, tiled_mma: cute.TiledMma,
               sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout, tma_atom_a: cute.CopyAtom,
               mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        warp0 = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if cutlass.const_expr(self.pf_n > 0):
            if (b < Int32(self.pf_n)) & (tid == 0):
                l2_prefetch_chunk(PF[b])                          # the chain's later weights into L2: before any exit or wait

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, 5 if self.pre_a2 else 4]
            tmem_holding_buf: Int32
            sGates: cute.struct.Align[cute.struct.MemRange[Float32, self.N], 16]
            sKeys: cute.struct.Align[cute.struct.MemRange[Int32, self.M * 256 if (self.pass_hist and self.hist_alias) else self.M * self.TPB], 16]
            sHist: cute.struct.Align[cute.struct.MemRange[Int32, self.M * 256 if (self.pass_hist and not self.hist_alias) else 4], 16]
            sPos: cute.struct.Align[cute.struct.MemRange[Int32, 16], 16]
            sGrab: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]
            sA: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, (2 if self.pre_a2 else 1) * 128 * 128], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, (1 if self.pre_a2 else 2) * self.NCH * 128], 1024]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        tmem_holding_buf = storage.tmem_holding_buf
        if cutlass.const_expr(T5Q_RELINQ == 2):
            # T5Q_RELINQ = 2: the TMEM allocation and the permit release are the CTA's FIRST instructions, so the SM admits the next
            # CTA of this kernel ~0.3 us after this one started whatever this one does next (a dead CTA deallocates before its exit)
            if warp0 == 0:
                cute.arch.alloc_tmem(Int32(self.TMEM_COLS), tmem_holding_buf)
                cute.arch.relinquish_tmem_alloc_permit()
                cute.arch.sync_warp()
        if cutlass.const_expr(not ZHH_FX):
            self._zero(HH, b, tid)
        plast = self._vpos(pos[self.M - 1].to(Int32))
        longmask = Int32(0)
        histmask = Int32(0)
        posv = []
        if cutlass.const_expr(self.keys_fmt or self.keys_min > 0 or self.pass_hist):
            for mq in cutlass.range_constexpr(self.M):
                posv.append(self._vpos(pos[mq].to(Int32)))
            for mq in cutlass.range_constexpr(self.M):
                if posv[mq] >= Int32(self.keys_min if self.keys_min > 0 else 16384):
                    longmask = longmask | Int32(1 << mq)
                if posv[mq] >= Int32(self.hist_min):
                    histmask = histmask | Int32(1 << mq)
            if cutlass.const_expr(self.keys_all):
                longmask = Int32((1 << self.M) - 1)              # keys_all: every row row-major keys, no planes phase
        if b == 0:
            pdl_start()
        if cutlass.const_expr(T5Q_RELINQ == 1 and self.forced_exit > 0):
            if plast + 1 <= Int32(self.forced_exit):
                cute.arch.relinquish_tmem_alloc_permit()      # every CTA exits: free the SM's admission at once
        if cutlass.const_expr(T5Q_RELINQ == 2 and self.forced_exit > 0):
            if plast + 1 <= Int32(self.forced_exit):
                if warp0 == 0:                                # every CTA exits: give the TMEM back first
                    tp0 = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf)
                    cute.arch.dealloc_tmem(tp0, Int32(self.TMEM_COLS))
        forced_shortcut_p(plast, self.forced_exit)
        if cutlass.const_expr(ZHH_FX):
            self._zero(HH, b, tid)
        if b * 128 > plast:
            if cutlass.const_expr(T5Q_RELINQ == 1):
                cute.arch.relinquish_tmem_alloc_permit()      # dead span: the next CTA may be admitted while this one exits
            if cutlass.const_expr(T5Q_RELINQ == 2):
                if warp0 == 0:                                # dead span: give the TMEM back, then exit
                    tp1 = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf)
                    cute.arch.dealloc_tmem(tp1, Int32(self.TMEM_COLS))
            cute.arch.inline_ptx("exit;")
        if cutlass.const_expr(not self.pre_a):
            if b != 0:
                pdl_start()
        warp = warp0
        if cutlass.const_expr(self.pf_next and self.niter > 1):
            # pf_next: thread t < 2 (niter - 1) prefetches page (t & 1) of span b + (1 + t // 2) G (whole 8448-byte pages: keys + scales)
            if tid < Int32(2 * (self.niter - 1)):
                spn = b + (1 + tid // 2) * Int32(self.G)
                if spn * 128 <= plast:
                    pgp = spn * 2 + (tid & 1)
                    if pgp < self.pages:
                        cute.arch.inline_ptx(f"cp.async.bulk.prefetch.L2.global [{{$r0}}], {self.page_bytes};",
                                             read_only_args=[(ix32.iterator + self._pgw(pgp)).toint()])
        # pass_hist smem: with keys_fmt a row is either LONG (keys to S + its histogram) or SHORT (planes through sKeys), never
        # both, so one M x 256-int region serves as both (row m: [m * 256, +128) its sKeys slots, [m * 256, +256) its histogram --
        # the flush reads only histmask rows); without keys_fmt (form 1) the histogram has its own region
        HN = self.M * 256 if self.pass_hist else 4
        KSTR = 256 if (self.pass_hist and self.hist_alias) else self.TPB        # sKeys row stride
        sKeysR = storage.sKeys.get_tensor(cute.make_layout((self.M * KSTR,)))
        if cutlass.const_expr(self.pass_hist and self.hist_alias):
            sHist = sKeysR
        else:
            sHist = storage.sHist.get_tensor(cute.make_layout((HN,)))
        sPos = storage.sPos.get_tensor(cute.make_layout((16,)))
        sGrab = storage.sGrab.get_tensor(cute.make_layout((4,)))
        if cutlass.const_expr(self.pass_hist):
            if histmask != 0:                                     # block-uniform: no histogram row -> nothing to zero or flush
                for hi in cutlass.range_constexpr((HN + self.TPB - 1) // self.TPB):
                    hidx = hi * self.TPB + tid
                    if hidx < HN:
                        sHist[hidx] = 0                           # visible to every warp after the mbarrier-init barrier below
            if tid == 0:
                for mq in cutlass.range_constexpr(self.M):
                    sPos[mq] = posv[mq]                           # the rows' positions, read back per chunk (not 9 live registers)
        tma_a = storage.mbar.data_ptr()
        tma_b0 = storage.mbar.data_ptr() + 1
        tma_b1 = storage.mbar.data_ptr() + 2
        mma_bar = storage.mbar.data_ptr() + 3
        tma_a2 = storage.mbar.data_ptr() + 4                       # pre_a2: the second span's A (stage 1 of sA)
        sGates = storage.sGates.get_tensor(cute.make_layout((self.N,)))
        sKeys = storage.sKeys.get_tensor(cute.make_layout((self.M * self.TPB,)))
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)

        if tid == 0:
            cute.arch.mbarrier_init(tma_a, 1)
            if cutlass.const_expr(self.pre_a2):
                cute.arch.mbarrier_init(tma_a2, 1)
            cute.arch.mbarrier_init(tma_b0, 1)
            cute.arch.mbarrier_init(tma_b1, 1)
            cute.arch.mbarrier_init(mma_bar, 1)
            cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(T5Q_RELINQ == 1):
            if warp == 0:
                cute.arch.alloc_tmem(Int32(self.TMEM_COLS), tmem_holding_buf)
                cute.arch.relinquish_tmem_alloc_permit()
                cute.arch.sync_warp()
        cute.arch.barrier()

        thr_mma = tiled_mma.get_slice(0)
        gA_mk = cute.local_tile(mA_tma, cute.select(self.mma_tiler, mode=[0, 2]), (None, None))
        tSgA = thr_mma.partition_A(gA_mk)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, cute.make_layout(1),
            cute.group_modes(sA, 0, 3), cute.group_modes(tSgA, 0, 3))
        gB_nk = cute.local_tile(mB_tma, cute.select(self.mma_tiler, mode=[1, 2]), (None, None))
        tSgB = thr_mma.partition_B(gB_nk)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, 0, cute.make_layout(1),
            cute.group_modes(sB, 0, 3), cute.group_modes(tSgB, 0, 3))

        # The producer writes only the index-cache rows named by positions.  For a stable first span, issue
        # its A tile before the PDL wait and leave touched spans on the ordinary post-wait path.  This is
        # device-side and graph-safe; CTA 0 retains the early wait above for the all-forced completion rule.
        span_touched = Int32(0)
        if cutlass.const_expr(self.PF):
            for mm in cutlass.range_constexpr(self.M):
                pp = pos[mm].to(Int32)
                lo = b * Int32(128)
                hi = lo + Int32(128)
                span_touched = span_touched | (Int32(1) if ((pp >= lo) & (pp < hi)) else Int32(0))
            if b != 0:
                if (span_touched == 0) & (warp == 0):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(tma_a, 128 * 128)
                    cute.copy(tma_atom_a, tAgA[None, b, 0], tAsA[None, 0], tma_bar_ptr=tma_a)
                pdl_start()

        span1_touched = Int32(0)
        span1_live = Int32(0)
        if cutlass.const_expr(self.pre_a):
            # pre_a: the first span's A tile before the wait when no row of this call lies in it (virtual positions; b == 0 waited above)
            lo_v = b * Int32(128)
            lo_v1 = (b + Int32(self.G)) * Int32(128)
            for mm in cutlass.range_constexpr(self.M):
                vp = self._vpos(pos[mm].to(Int32))
                span_touched = span_touched | (Int32(1) if ((vp >= lo_v) & (vp < lo_v + Int32(128))) else Int32(0))
                if cutlass.const_expr(self.pre_a2):
                    span1_touched = span1_touched | (Int32(1) if ((vp >= lo_v1) & (vp < lo_v1 + Int32(128))) else Int32(0))
            if cutlass.const_expr(self.pre_a2):
                span1_live = Int32(1) if lo_v1 <= plast else Int32(0)
            if b != 0:
                if (span_touched == 0) & (warp == 0):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(tma_a, 128 * 128)
                    cute.copy(tma_atom_a, tAgA[None, b, 0], tAsA[None, 0], tma_bar_ptr=tma_a)
                if cutlass.const_expr(self.pre_a2):
                    # pre_a2: the second span's tile into stage 1 as well
                    if (span1_live != 0) & (span1_touched == 0) & (warp == 0):
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(tma_a2, 128 * 128)
                        cute.copy(tma_atom_a, tAgA[None, b + Int32(self.G), 0], tAsA[None, 1], tma_bar_ptr=tma_a2)
                pdl_start()
        # first span: A, and the B ring primed with chunks 0 and 1 (converged warp 0, see T5T)
        if warp == 0:
            if cutlass.const_expr(not (self.PF or self.pre_a)) or b == 0 or span_touched != 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(tma_a, 128 * 128)
                cute.copy(tma_atom_a, tAgA[None, b, 0], tAsA[None, 0], tma_bar_ptr=tma_a)
            if cutlass.const_expr(self.pre_a2):
                if (span1_live != 0) & ((b == 0) | (span1_touched != 0)):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(tma_a2, 128 * 128)
                    cute.copy(tma_atom_a, tAgA[None, b + Int32(self.G), 0], tAsA[None, 1], tma_bar_ptr=tma_a2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(tma_b0, self.B_BYTES)
            cute.copy(tma_atom_b, tBgB[None, 0, 0], tBsB[None, 0], tma_bar_ptr=tma_b0)
            if cutlass.const_expr(self.NB > 1):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(tma_b1, self.B_BYTES)
                cute.copy(tma_atom_b, tBgB[None, 1, 0], tBsB[None, 1], tma_bar_ptr=tma_b1)

        for rr in cutlass.range_constexpr((self.N + self.TPB - 1) // self.TPB):
            r = rr * self.TPB + tid
            if r < self.N:
                sGates[r] = gates[r]
        slot = tid - (tid // self.page) * self.page
        pg = b * 2 + tid // self.page
        skcur = Float32(0.0)
        if pg < self.pages:
            skcur = ixf[self._pgw(pg) + self.page * 32 + slot]
        if cutlass.const_expr(T5Q_DYN):
            # T5Q_DYN: this CTA's first span is b (static); its SECOND comes from the queue, grabbed now (after the PDL wait: the counter
            # was zeroed by the predecessor) so the span's A tile can be prefetched under the first span's epilogue
            if tid == 0:
                sGrab[0] = Int32(self.G) + cute.arch.atomic_add(HH.iterator + self.dyn_ctr, Int32(1), sem="relaxed", scope="gpu")
        cute.arch.barrier()

        if cutlass.const_expr(T5Q_RELINQ == 0):
            if warp == 0:
                cute.arch.alloc_tmem(Int32(self.TMEM_COLS), tmem_holding_buf)
                cute.arch.sync_warp()
            cute.arch.barrier()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf)

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = thr_mma.make_fragment_C(acc_shape)
        acc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        zero = Float32(0.0)
        U = cutlass.Uint32
        nwords = self.M * 8 * 16
        NB = self.NB
        # keys_fmt: bit m of `longmask` = row m is long (keys format); block-uniform (graph-input reads)

        if cutlass.const_expr(T5Q_DYN):
            # ---- T5Q_DYN: span b first, then the spans the queue hands out (>= G, each exactly once, in grab order); the loop runs
            # while the current span is live. `nspan` (the next span, maybe dead) is known to every thread at the top of an iteration.
            span = b
            nspan = sGrab[0]
            it = Int32(0)
            while span * 128 <= plast:
                nxt = nspan * 128 <= plast
                _rs_push('tma_wait')
                if warp == 0:
                    self._wait(tma_a, it & 1, 1, HH, b, 0, 0)
                _rs_pop()
                sk = skcur
                sknext = Float32(0.0)
                for ch in cutlass.range_constexpr(NB):
                    g = it * NB + ch                              # global chunk index of this CTA (dynamic: `it` is)
                    buf = g % 2                                   # the B ring slot
                    gpar = (g // 2) & 1
                    _rs_push('mma')
                    if warp == 0:
                        if buf == 0:
                            self._wait(tma_b0, gpar, 2, HH, b, 0, ch)
                        else:
                            self._wait(tma_b1, gpar, 3, HH, b, 0, ch)
                        tCrA = tiled_mma.make_fragment_A(sA)
                        tCrB = tiled_mma.make_fragment_B(sB)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        if buf == 0:
                            for kb in cutlass.range_constexpr(4):
                                cute.gemm(tiled_mma, acc, tCrA[None, None, kb, 0], tCrB[None, None, kb, 0], acc)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        else:
                            for kb in cutlass.range_constexpr(4):
                                cute.gemm(tiled_mma, acc, tCrA[None, None, kb, 0], tCrB[None, None, kb, 1], acc)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(mma_bar)
                    _rs_pop()
                    _rs_push('mma_wait')
                    self._wait(mma_bar, g & 1, 4, HH, b, 0, ch)
                    _rs_pop()
                    # buffer `buf` is free: the chunk two ahead streams into it (same span, or the next span if live)
                    do_refill = True
                    if cutlass.const_expr(ch + 2 >= NB):
                        do_refill = nxt
                    if do_refill:
                        if warp == 0:
                            if buf == 0:
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(tma_b0, self.B_BYTES)
                                cute.copy(tma_atom_b, tBgB[None, (ch + 2) % NB, 0], tBsB[None, 0], tma_bar_ptr=tma_b0)
                            else:
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(tma_b1, self.B_BYTES)
                                cute.copy(tma_atom_b, tBgB[None, (ch + 2) % NB, 0], tBsB[None, 1], tma_bar_ptr=tma_b1)
                    if cutlass.const_expr(ch == NB - 1):
                        # the span's last MMA has read sA: the next span's A streams in under this epilogue; thread 0 grabs the span
                        # after next (the keys barrier below publishes it; it is read at the end of the iteration)
                        if nxt:
                            if warp == 0:
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(tma_a, 128 * 128)
                                cute.copy(tma_atom_a, tAgA[None, nspan, 0], tAsA[None, 0], tma_bar_ptr=tma_a)
                            pgn = nspan * 2 + tid // self.page
                            if pgn < self.pages:
                                sknext = ixf[self._pgw(pgn) + self.page * 32 + slot]
                            if tid == 0:
                                sGrab[0] = Int32(self.G) + cute.arch.atomic_add(HH.iterator + self.dyn_ctr, Int32(1), sem="relaxed",
                                                                                 scope="gpu")
                    _rs_push('keys')
                    thr_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, acc).get_slice(tid)
                    tS_t2r = thr_tmem_load.partition_S(acc)
                    frag_shape = thr_tmem_load.partition_D(
                        cute.make_identity_tensor(acc.shape)).shape
                    tSrS = cute.make_rmem_tensor(frag_shape, Float32)
                    cute.copy(thr_tmem_load, tS_t2r, tSrS)
                    cute.arch.fence_view_async_tmem_load()
                    for mm in cutlass.range_constexpr(self.NCH // self.heads):
                        m = ch * (self.NCH // self.heads) + mm
                        if cutlass.const_expr(m < self.M):
                            acc_m = Float32(0.0)
                            for h in cutlass.range_constexpr(self.heads):
                                j = mm * self.heads + h
                                v = tSrS[j]
                                v = v if v > zero else zero
                                acc_m = acc_m + v * sGates[ch * self.NCH + j]
                            keym = score_key(acc_m * sk).bitcast(Int32)
                            if cutlass.const_expr(self.pass_hist):
                                if ((histmask >> m) & 1) != 0:
                                    if span * 128 + tid <= sPos[m]:
                                        hd = (keym.bitcast(U) >> U(24)).bitcast(Int32)
                                        cute.arch.atomic_add(sHist.iterator + (m * 256 + hd), Int32(1), sem="relaxed", scope="cta")
                            if cutlass.const_expr(self.keys_fmt or self.keys_min > 0):
                                if ((longmask >> m) & 1) != 0:
                                    S[m * self.tiles * 16 + span * 128 + tid] = keym
                                else:
                                    sKeysR[m * KSTR + tid] = keym
                            else:
                                sKeysR[m * KSTR + tid] = keym
                    cute.arch.barrier()                          # tmem read by every thread before the next MMA; sGrab published
                    _rs_pop()
                skcur = sknext
                do_planes = True
                if cutlass.const_expr(self.keys_fmt or self.keys_min > 0):
                    do_planes = longmask != Int32((1 << self.M) - 1)      # block-uniform: every row stored as keys -> no planes
                if do_planes:
                    _rs_push('planes')
                    for wi in cutlass.range_constexpr((nwords + self.TPB - 1) // self.TPB):
                        w = wi * self.TPB + tid
                        if w < nwords:
                            m = w // 128
                            rem = w - m * 128
                            tl = rem // 16
                            r = rem - tl * 16
                            gtile = span * 8 + tl
                            do_word = gtile < self.tiles
                            if cutlass.const_expr(self.keys_fmt or self.keys_min > 0):
                                do_word = do_word & (((longmask >> m) & 1) == 0)         # planes for short rows only
                            if do_word:
                                shift = 30 - 2 * r
                                word = U(0)
                                for j in cutlass.range_constexpr(16):
                                    kj = sKeysR[m * KSTR + tl * 16 + j].bitcast(U)
                                    word = word | (((kj >> shift) & U(3)) << (2 * j))
                                S[(m * self.tiles + gtile) * 16 + r] = word.bitcast(Int32)
                    cute.arch.barrier()                              # planes done: sKeys free for the next span
                    _rs_pop()
                span = nspan
                nspan = sGrab[0]
                it = it + 1
        else:
            for it in cutlass.range_constexpr(self.niter):
                span = b + it * self.G
                if span * 128 <= plast:                                # block-uniform: this span is live
                    nspan = span + self.G
                    nxt = (nspan * 128 <= plast) if (it + 1 < self.niter) else False
                    _rs_push('tma_wait')
                    if cutlass.const_expr(self.pre_a2 and it == 1):
                        if cutlass.const_expr(T5Q_TMA_WARP):
                            if warp == 0:
                                self._wait(tma_a2, Int32(0), 1, HH, b, it, 0)      # pre_a2: the second span's own stage / barrier
                        else:
                            self._wait(tma_a2, Int32(0), 1, HH, b, it, 0)
                    elif cutlass.const_expr(T5Q_TMA_WARP):
                        if warp == 0:
                            self._wait(tma_a, Int32(it & 1), 1, HH, b, it, 0)
                    else:
                        self._wait(tma_a, Int32(it & 1), 1, HH, b, it, 0)
                    _rs_pop()
                    sk = skcur
                    sknext = Float32(0.0)
                    if cutlass.const_expr(T5Q_PIPE):
                        # ---- T5Q_PIPE: the span's first MMA in the prologue, then per chunk: MMA wait -> refills -> TMEM read + barrier ->
                        # the NEXT chunk's MMA (warp 0) -> this chunk's epilogue (all warps, no trailing barrier)
                        g0 = it * NB
                        buf0 = g0 % 2 if cutlass.const_expr(NB > 1) else 0
                        _rs_push('mma')
                        if warp == 0:
                            if cutlass.const_expr(buf0 == 0):
                                self._wait(tma_b0, Int32((g0 // 2) & 1) if cutlass.const_expr(NB > 1) else Int32(0), 2, HH, b, it, 0)
                            else:
                                self._wait(tma_b1, Int32((g0 // 2) & 1), 3, HH, b, it, 0)
                            tCrA0 = tiled_mma.make_fragment_A(sA)
                            tCrB0 = tiled_mma.make_fragment_B(sB)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for kb in cutlass.range_constexpr(4):
                                cute.gemm(tiled_mma, acc, tCrA0[None, None, kb, 0], tCrB0[None, None, kb, buf0], acc)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            with cute.arch.elect_one():
                                tcgen05.commit(mma_bar)
                        _rs_pop()
                        for ch in cutlass.range_constexpr(NB):
                            g = it * NB + ch                          # global chunk index of this CTA (static)
                            buf = g % 2 if cutlass.const_expr(NB > 1) else 0
                            _rs_push('mma_wait')
                            self._wait(mma_bar, Int32(g & 1), 4, HH, b, it, ch)
                            _rs_pop()
                            # buffer `buf` is free: the chunk two ahead streams into it (same span, or the next span if live)
                            if cutlass.const_expr(NB > 1):
                                g2 = g + 2
                                if cutlass.const_expr(g2 < (it + 1) * NB):
                                    if warp == 0:
                                        if cutlass.const_expr(buf == 0):
                                            with cute.arch.elect_one():
                                                cute.arch.mbarrier_arrive_and_expect_tx(tma_b0, self.B_BYTES)
                                            cute.copy(tma_atom_b, tBgB[None, g2 % NB, 0], tBsB[None, 0], tma_bar_ptr=tma_b0)
                                        else:
                                            with cute.arch.elect_one():
                                                cute.arch.mbarrier_arrive_and_expect_tx(tma_b1, self.B_BYTES)
                                            cute.copy(tma_atom_b, tBgB[None, g2 % NB, 0], tBsB[None, 1], tma_bar_ptr=tma_b1)
                                elif cutlass.const_expr(it + 1 < self.niter):
                                    if nxt:
                                        if warp == 0:
                                            if cutlass.const_expr(buf == 0):
                                                with cute.arch.elect_one():
                                                    cute.arch.mbarrier_arrive_and_expect_tx(tma_b0, self.B_BYTES)
                                                cute.copy(tma_atom_b, tBgB[None, g2 % NB, 0], tBsB[None, 0], tma_bar_ptr=tma_b0)
                                            else:
                                                with cute.arch.elect_one():
                                                    cute.arch.mbarrier_arrive_and_expect_tx(tma_b1, self.B_BYTES)
                                                cute.copy(tma_atom_b, tBgB[None, g2 % NB, 0], tBsB[None, 1], tma_bar_ptr=tma_b1)
                            if cutlass.const_expr(ch == NB - 1 and it + 1 < self.niter):
                                # the span's last MMA has read sA: the next span's A streams in under this epilogue (pre_a2: it was
                                # issued into stage 1 at the CTA's head; only its scales are loaded here)
                                if nxt:
                                    if cutlass.const_expr(not self.pre_a2):
                                        if warp == 0:
                                            with cute.arch.elect_one():
                                                cute.arch.mbarrier_arrive_and_expect_tx(tma_a, 128 * 128)
                                            cute.copy(tma_atom_a, tAgA[None, nspan, 0], tAsA[None, 0], tma_bar_ptr=tma_a)
                                    pgn = nspan * 2 + tid // self.page
                                    if pgn < self.pages:
                                        sknext = ixf[self._pgw(pgn) + self.page * 32 + slot]
                            _rs_push('keys')
                            thr_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, acc).get_slice(tid)
                            tS_t2r = thr_tmem_load.partition_S(acc)
                            frag_shape = thr_tmem_load.partition_D(
                                cute.make_identity_tensor(acc.shape)).shape
                            tSrS = cute.make_rmem_tensor(frag_shape, Float32)
                            cute.copy(thr_tmem_load, tS_t2r, tSrS)
                            cute.arch.fence_view_async_tmem_load()
                            cute.arch.barrier()                      # every thread has its accumulator rows: TMEM is free
                            if cutlass.const_expr(ch + 1 < NB):
                                # the next chunk's MMA runs under this chunk's epilogue
                                g1 = g + 1
                                buf1 = g1 % 2
                                if warp == 0:
                                    if cutlass.const_expr(buf1 == 0):
                                        self._wait(tma_b0, Int32((g1 // 2) & 1), 2, HH, b, it, ch + 1)
                                    else:
                                        self._wait(tma_b1, Int32((g1 // 2) & 1), 3, HH, b, it, ch + 1)
                                    tCrA1 = tiled_mma.make_fragment_A(sA)
                                    tCrB1 = tiled_mma.make_fragment_B(sB)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                                    for kb in cutlass.range_constexpr(4):
                                        cute.gemm(tiled_mma, acc, tCrA1[None, None, kb, 0], tCrB1[None, None, kb, buf1], acc)
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    with cute.arch.elect_one():
                                        tcgen05.commit(mma_bar)
                            for mm in cutlass.range_constexpr(self.NCH // self.heads):
                                m = ch * (self.NCH // self.heads) + mm
                                if cutlass.const_expr(m < self.M):
                                    acc_m = Float32(0.0)
                                    for h in cutlass.range_constexpr(self.heads):
                                        j = mm * self.heads + h
                                        v = tSrS[j]
                                        v = v if v > zero else zero
                                        acc_m = acc_m + v * sGates[ch * self.NCH + j]
                                    keym = score_key(acc_m * sk).bitcast(Int32)
                                    if cutlass.const_expr(self.pass_hist):
                                        if ((histmask >> m) & 1) != 0:
                                            if span * 128 + tid <= sPos[m]:
                                                hd = (keym.bitcast(U) >> U(24)).bitcast(Int32)
                                                cute.arch.atomic_add(sHist.iterator + (m * 256 + hd), Int32(1), sem="relaxed", scope="cta")
                                    if cutlass.const_expr(self.keys_fmt or self.keys_min > 0):
                                        if ((longmask >> m) & 1) != 0:
                                            S[m * self.tiles * 16 + span * 128 + tid] = keym
                                        else:
                                            sKeysR[m * KSTR + tid] = keym
                                    else:
                                        sKeysR[m * KSTR + tid] = keym
                            _rs_pop()
                        cute.arch.barrier()                          # the last chunk's keys are in sKeysR before the planes read them
                    else:
                        for ch in cutlass.range_constexpr(NB):
                            g = it * NB + ch                              # global chunk index of this CTA (static)
                            buf = g % 2 if cutlass.const_expr(NB > 1) else 0
                            _rs_push('mma')
                            if cutlass.const_expr(T5Q_LAG and g == 0):
                                if (b == 0) & (warp == 1):
                                    cute.arch.inline_ptx("nanosleep.u32 100000;")
                            if cutlass.const_expr(T5Q_TMA_WARP):
                                # Only the MMA consumer observes TMA parity; B is refilled before the keys CTA rendezvous.
                                # An epilogue warp observing the old phase after that refill could wait forever.
                                if warp == 0:
                                    if cutlass.const_expr(buf == 0):
                                        self._wait(tma_b0, Int32((g // 2) & 1) if cutlass.const_expr(NB > 1) else Int32(0),
                                                   2, HH, b, it, ch)
                                    else:
                                        self._wait(tma_b1, Int32((g // 2) & 1), 3, HH, b, it, ch)
                            else:
                                if cutlass.const_expr(buf == 0):
                                    self._wait(tma_b0, Int32((g // 2) & 1) if cutlass.const_expr(NB > 1) else Int32(0),
                                               2, HH, b, it, ch)
                                else:
                                    self._wait(tma_b1, Int32((g // 2) & 1), 3, HH, b, it, ch)
                            if warp == 0:
                                tCrA = tiled_mma.make_fragment_A(sA)
                                tCrB = tiled_mma.make_fragment_B(sB)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                                for kb in cutlass.range_constexpr(4):
                                    cute.gemm(tiled_mma, acc, tCrA[None, None, kb, it if self.pre_a2 else 0], tCrB[None, None, kb, buf], acc)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                with cute.arch.elect_one():
                                    tcgen05.commit(mma_bar)
                                if cutlass.const_expr(g == 0 and T5Q_RELINQ == 0):
                                    cute.arch.relinquish_tmem_alloc_permit()
                            _rs_pop()
                            _rs_push('mma_wait')
                            self._wait(mma_bar, Int32(g & 1), 4, HH, b, it, ch)
                            _rs_pop()
                            # buffer `buf` is free: the chunk two ahead streams into it (same span, or the next span if live)
                            if cutlass.const_expr(NB > 1):
                                g2 = g + 2
                                if cutlass.const_expr(g2 < (it + 1) * NB):
                                    if warp == 0:
                                        if cutlass.const_expr(buf == 0):
                                            with cute.arch.elect_one():
                                                cute.arch.mbarrier_arrive_and_expect_tx(tma_b0, self.B_BYTES)
                                            cute.copy(tma_atom_b, tBgB[None, g2 % NB, 0], tBsB[None, 0], tma_bar_ptr=tma_b0)
                                        else:
                                            with cute.arch.elect_one():
                                                cute.arch.mbarrier_arrive_and_expect_tx(tma_b1, self.B_BYTES)
                                            cute.copy(tma_atom_b, tBgB[None, g2 % NB, 0], tBsB[None, 1], tma_bar_ptr=tma_b1)
                                elif cutlass.const_expr(it + 1 < self.niter):
                                    if nxt:
                                        if warp == 0:
                                            if cutlass.const_expr(buf == 0):
                                                with cute.arch.elect_one():
                                                    cute.arch.mbarrier_arrive_and_expect_tx(tma_b0, self.B_BYTES)
                                                cute.copy(tma_atom_b, tBgB[None, g2 % NB, 0], tBsB[None, 0], tma_bar_ptr=tma_b0)
                                            else:
                                                with cute.arch.elect_one():
                                                    cute.arch.mbarrier_arrive_and_expect_tx(tma_b1, self.B_BYTES)
                                                cute.copy(tma_atom_b, tBgB[None, g2 % NB, 0], tBsB[None, 1], tma_bar_ptr=tma_b1)
                            if cutlass.const_expr(ch == NB - 1 and it + 1 < self.niter):
                                # the span's last MMA has read sA: the next span's A streams in under this epilogue (pre_a2: it was
                                # issued into stage 1 at the CTA's head; only its scales are loaded here)
                                if nxt:
                                    if cutlass.const_expr(not self.pre_a2):
                                        if warp == 0:
                                            with cute.arch.elect_one():
                                                cute.arch.mbarrier_arrive_and_expect_tx(tma_a, 128 * 128)
                                            cute.copy(tma_atom_a, tAgA[None, nspan, 0], tAsA[None, 0], tma_bar_ptr=tma_a)
                                    pgn = nspan * 2 + tid // self.page
                                    if pgn < self.pages:
                                        sknext = ixf[self._pgw(pgn) + self.page * 32 + slot]
                            _rs_push('keys')
                            thr_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, acc).get_slice(tid)
                            tS_t2r = thr_tmem_load.partition_S(acc)
                            frag_shape = thr_tmem_load.partition_D(
                                cute.make_identity_tensor(acc.shape)).shape
                            tSrS = cute.make_rmem_tensor(frag_shape, Float32)
                            cute.copy(thr_tmem_load, tS_t2r, tSrS)
                            cute.arch.fence_view_async_tmem_load()
                            for mm in cutlass.range_constexpr(self.NCH // self.heads):
                                m = ch * (self.NCH // self.heads) + mm
                                # scores_anym: a padding row of the last chunk (m >= M) has no gates, no key slot and no
                                # consumer -- skipped at trace time (m is a constexpr); M = 6 / 9 emit exactly as before
                                if cutlass.const_expr(m < self.M):
                                    acc_m = Float32(0.0)
                                    for h in cutlass.range_constexpr(self.heads):
                                        j = mm * self.heads + h
                                        v = tSrS[j]
                                        v = v if v > zero else zero
                                        acc_m = acc_m + v * sGates[ch * self.NCH + j]
                                    keym = score_key(acc_m * sk).bitcast(Int32)
                                    if cutlass.const_expr(self.pass_hist):
                                        # pass_hist: the row's level-0 histogram (top byte of the key) over its VALID tokens, either format
                                        if ((histmask >> m) & 1) != 0:
                                            if span * 128 + tid <= sPos[m]:
                                                hd = (keym.bitcast(U) >> U(24)).bitcast(Int32)
                                                cute.arch.atomic_add(sHist.iterator + (m * 256 + hd), Int32(1), sem="relaxed", scope="cta")
                                    if cutlass.const_expr(self.keys_fmt or self.keys_min > 0):
                                        if ((longmask >> m) & 1) != 0:
                                            S[m * self.tiles * 16 + span * 128 + tid] = keym      # keys format: S[m * cap + token]
                                        else:
                                            sKeysR[m * KSTR + tid] = keym
                                    else:
                                        sKeysR[m * KSTR + tid] = keym
                            cute.arch.barrier()                          # tmem read by every thread before the next MMA
                            _rs_pop()
                    skcur = sknext
                    do_planes = True
                    if cutlass.const_expr(self.keys_fmt or self.keys_min > 0):
                        do_planes = longmask != Int32((1 << self.M) - 1)      # block-uniform: every row stored as keys -> no planes
                    if do_planes:
                        _rs_push('planes')
                        for wi in cutlass.range_constexpr((nwords + self.TPB - 1) // self.TPB):
                            w = wi * self.TPB + tid
                            if w < nwords:
                                m = w // 128
                                rem = w - m * 128
                                tl = rem // 16
                                r = rem - tl * 16
                                gtile = span * 8 + tl
                                do_word = gtile < self.tiles
                                if cutlass.const_expr(self.keys_fmt or self.keys_min > 0):
                                    do_word = do_word & (((longmask >> m) & 1) == 0)         # planes for short rows only
                                if do_word:
                                    shift = 30 - 2 * r
                                    word = U(0)
                                    for j in cutlass.range_constexpr(16):
                                        kj = sKeysR[m * KSTR + tl * 16 + j].bitcast(U)
                                        word = word | (((kj >> shift) & U(3)) << (2 * j))
                                    S[(m * self.tiles + gtile) * 16 + r] = word.bitcast(Int32)
                        cute.arch.barrier()                              # planes done: sKeys free for the next span
                        _rs_pop()

        if cutlass.const_expr(self.pass_hist):
            # pass_hist: flush this CTA's nonzero level-0 bins into the select's row histograms (HHF[m * FRS_HB + bin], zeroed by
            # FusedIndexKcMla before this grid's PDL wait returned); the select reads them complete after its own PDL wait
            _rs_push('hflush')
            if histmask != 0:                                     # block-uniform
                cute.arch.barrier()                              # every span's atomics are done
            if cutlass.const_expr(PH_FLUSH_VEC and HN % self.TPB == 0):
                assert HN == self.M * 256 and self.TPB == 128
                hvv = cute.make_rmem_tensor((2 * self.M,), Int32)
                for hq in cutlass.range_constexpr(self.M):
                    cute.autovec_copy(cute.make_tensor((sHist.iterator + (hq * 256 + 2 * tid)).align(8), cute.make_layout((2,))),
                                      cute.make_tensor(hvv.iterator + 2 * hq, cute.make_layout((2,))))
                for hq in cutlass.range_constexpr(self.M):
                    v64 = hvv[2 * hq].to(cutlass.Int64) | (hvv[2 * hq + 1].to(cutlass.Int64) << 32)   # (defined on every path)
                    if ((histmask >> hq) & 1) != 0:               # block-uniform; a short row's slots hold its sKeys, not counts
                        if v64 != 0:
                            # (cute.arch.red with an Int64 dtype fails in the NVVM backend of DSL 4.6.2: inline PTX, generic address)
                            cute.arch.inline_ptx(RED_ADD_U64, read_only_args=[(HH.iterator + (hq * FRS_HB + 2 * tid)).toint(), v64])
            else:
                for hi in cutlass.range_constexpr((HN + self.TPB - 1) // self.TPB):
                    hidx = hi * self.TPB + tid
                    if hidx < HN:
                        hrow_m = hidx // 256
                        if ((histmask >> hrow_m) & 1) != 0:       # a short row's slots hold its sKeys, not counts
                            hv = sHist[hidx]
                            if hv != 0:
                                cute.arch.red(HH.iterator + (hrow_m * FRS_HB + (hidx - hrow_m * 256)), hv, op="add",
                                              dtype=Int32, sem="relaxed", scope="gpu")
            _rs_pop()
        if warp == 0:
            cute.arch.dealloc_tmem(tmem_ptr, Int32(self.TMEM_COLS))


class IndexScoresT6:
    """    Same MMA tiler, K-block order and epilogue association as IndexScoresT5, so the digit
    planes are bit-identical. Differences: grid = min(spans, PERS = 148) CTAs; each CTA stages
    the dense query operand B ONCE (T5 re-stages the same 24-37 KB per span: ~20-30 MB of L2
    re-reads per call at 100K) and loops over spans strided by the grid, cp.async
    double-buffering the next span's A (index-cache pages) under the current span's
    MMA + epilogue. mbarrier phase alternates per iteration; a block's active iterations are a
    prefix, so phase = it & 1 holds. `pos` is accepted and unused, as in T5.
    """

    NCH = 96
    TPB = 128
    PERS = 148                                   # sm103 SM count; one persistent CTA per SM

    def __init__(self, M: int, heads: int, dim: int, cap: int, page: int, page_bytes: int):
        assert dim == 128 and heads == 32 and page == 64 and cap % page == 0
        assert (M * heads) % self.NCH == 0, 'M must be a multiple of 3 (96-wide MMA chunks)'
        self.M, self.heads, self.dim, self.cap = M, heads, dim, cap
        self.page, self.page_bytes = page, page_bytes
        self.pwords = page_bytes // 4
        self.N = M * heads
        self.NB = self.N // self.NCH
        self.pages = cap // page
        self.spans = (self.pages + 1) // 2
        self.tiles = cap // 16
        self.mma_tiler = (128, self.NCH, 128)
        self.G = min(self.spans, self.PERS)
        self.niter = (self.spans + self.G - 1) // self.G

    @cute.jit
    def __call__(self, iq8d: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor,
                 pos: cute.Tensor, S: cute.Tensor, stream):
        tiled_mma = sm100_helpers.make_trivial_tiled_mma(
            Float8E4M3FN, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,
            Float32, tcgen05.CtaGroup.ONE, self.mma_tiler[:2])
        sA_layout = sm100_helpers.make_smem_layout_a(tiled_mma, self.mma_tiler, Float8E4M3FN, 1)
        sB_layout = sm100_helpers.make_smem_layout_b(tiled_mma, self.mma_tiler, Float8E4M3FN, self.NB)
        self.kernel(iq8d, gates, ix32, ixf, S, tiled_mma, sA_layout, sB_layout).launch(
            grid=[self.G, 1, 1], block=[self.TPB, 1, 1], stream=stream, use_pdl=PDL and PDL_SCORES)

    @cute.jit
    def _swz16(self, row, c16):
        """Word offset (Int32 units) of the 16-byte chunk (row, c16) under S<3,4,3> over row-major width 128 B."""
        return row * 32 + ((c16 ^ (row & 7)) << 2)

    @cute.jit
    def _stage_a_async(self, ix8: cute.Tensor, ixf: cute.Tensor, dst8, dst32: cute.Tensor,
                       tid, span) -> Float32:
        """Issue the cp.async stage of one span's 128 key rows into the buffer at dst8/dst32,
        zero-filling past the last page directly (visible after the consuming barrier).
        Returns this thread's s_k (register; Float32(0) past the end). One commit group."""
        atomA = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
                                    Float8E4M3FN, num_bits_per_copy=128)
        pg = span * 2 + tid // self.page
        slot = tid - (tid // self.page) * self.page
        skn = Float32(0.0)
        if pg < self.pages:
            base = pg * self.pwords + slot * 32
            for c in cutlass.range_constexpr(8):
                src = cute.make_tensor((ix8.iterator + (base + c * 4) * 4).align(16),
                                       cute.make_layout((16,)))
                dst = cute.make_tensor((dst8 + self._swz16(tid, c) * 4).align(16),
                                       cute.make_layout((16,)))
                cute.copy(atomA, src, dst)
            skn = ixf[pg * self.pwords + self.page * 32 + slot]
        else:
            z4 = cute.make_rmem_tensor((4,), Int32)
            for i in cutlass.range_constexpr(4):
                z4[i] = 0
            for c in cutlass.range_constexpr(8):
                dst = cute.make_tensor((dst32.iterator + self._swz16(tid, c)).align(16),
                                       cute.make_layout((4,)))
                cute.autovec_copy(z4, dst)
        cute.arch.cp_async_commit_group()
        return skn

    @cute.kernel
    def kernel(self, iq8d: cute.Tensor, gates: cute.Tensor, ix32: cute.Tensor, ixf: cute.Tensor,
               S: cute.Tensor, tiled_mma: cute.TiledMma, sA_layout: cute.ComposedLayout,
               sB_layout: cute.ComposedLayout):
        pdl_start()
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_holding_buf: Int32
            sGates: cute.struct.Align[cute.struct.MemRange[Float32, self.N], 16]
            sKeys: cute.struct.Align[cute.struct.MemRange[Int32, self.M * self.TPB], 16]
            sA0: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, 128 * 128], 1024]
            sA1: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, 128 * 128], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, self.NB * self.NCH * 128], 1024]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        mbar_ptr = storage.mbar.data_ptr()
        tmem_holding_buf = storage.tmem_holding_buf
        sGates = storage.sGates.get_tensor(cute.make_layout((self.N,)))
        sKeys = storage.sKeys.get_tensor(cute.make_layout((self.M * self.TPB,)))
        sA0t = storage.sA0.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sA1t = storage.sA1.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sA32_0 = cute.make_tensor(cute.recast_ptr(storage.sA0.data_ptr(), dtype=Int32),
                                  cute.make_layout((128 * 32,)))
        sA32_1 = cute.make_tensor(cute.recast_ptr(storage.sA1.data_ptr(), dtype=Int32),
                                  cute.make_layout((128 * 32,)))
        sB32 = cute.make_tensor(cute.recast_ptr(storage.sB.data_ptr(), dtype=Int32),
                                cute.make_layout((self.NB * self.NCH * 32,)))
        iq32 = cute.make_tensor(cute.recast_ptr(iq8d.iterator, dtype=Int32),
                                cute.make_layout((self.N * 32,)))
        ix8 = cute.make_tensor(cute.recast_ptr(ix32.iterator, dtype=Float8E4M3FN),
                               cute.make_layout((self.pages * self.pwords * 4,)))

        if tid == 0:
            cute.arch.mbarrier_init(mbar_ptr, 1)
        if warp == 0:
            cute.arch.alloc_tmem(Int32(512), tmem_holding_buf)
            cute.arch.sync_warp()

        r4 = cute.make_rmem_tensor((4,), Int32)

        # A(span = b) into buffer 0 first (longest latency), then B + gates (L2)
        skcur = self._stage_a_async(ix8, ixf, storage.sA0.data_ptr(), sA32_0, tid, b)

        for rr in cutlass.range_constexpr((self.N + self.TPB - 1) // self.TPB):
            r = rr * self.TPB + tid
            if r < self.N:
                ch = r // self.NCH
                rc = r - ch * self.NCH
                for c in cutlass.range_constexpr(8):
                    src = cute.make_tensor((iq32.iterator + (r * 32 + c * 4)).align(16),
                                           cute.make_layout((4,)))
                    cute.autovec_copy(src, r4)
                    dst = cute.make_tensor(
                        (sB32.iterator + (ch * self.NCH * 32 + self._swz16(rc, c))).align(16),
                        cute.make_layout((4,)))
                    cute.autovec_copy(r4, dst)
                sGates[r] = gates[r]

        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        thr_mma = tiled_mma.get_slice(0)
        tCtAcc_fake = thr_mma.make_fragment_C(acc_shape)
        tmem_ptr = cute.make_ptr(Float32, 0, mem_space=cute.AddressSpace.tmem, assumed_align=16)
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        zero = Float32(0.0)
        U = cutlass.Uint32
        nwords = self.M * 8 * 16

        for it in cutlass.range_constexpr(self.niter):
            span = b + it * self.G
            if span < self.spans:                # block-uniform (b, it, G, spans all uniform)
                # prefetch the NEXT span's A into the other buffer, under this span's MMA
                sknext = Float32(0.0)
                if cutlass.const_expr(it + 1 < self.niter):
                    nspan = b + (it + 1) * self.G
                    if nspan < self.spans:       # block-uniform
                        if cutlass.const_expr((it + 1) % 2 == 0):
                            sknext = self._stage_a_async(ix8, ixf, storage.sA0.data_ptr(),
                                                         sA32_0, tid, nspan)
                        else:
                            sknext = self._stage_a_async(ix8, ixf, storage.sA1.data_ptr(),
                                                         sA32_1, tid, nspan)

                if warp == 0:
                    tCrA = tiled_mma.make_fragment_A(sA0t if it % 2 == 0 else sA1t)
                    tCrB = tiled_mma.make_fragment_B(sB)
                    for ch in cutlass.range_constexpr(self.NB):
                        acc = cute.make_tensor(tmem_ptr + ch * self.NCH, tCtAcc_fake.layout)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for kb in cutlass.range_constexpr(4):
                            cute.gemm(tiled_mma, acc, tCrA[None, None, kb, 0],
                                      tCrB[None, None, kb, ch], acc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    with cute.arch.elect_one():
                        tcgen05.commit(mbar_ptr)
                    if cutlass.const_expr(it == 0):
                        cute.arch.relinquish_tmem_alloc_permit()

                cute.arch.mbarrier_wait(mbar_ptr, Int32(it % 2))

                sk = skcur
                for ch in cutlass.range_constexpr(self.NB):
                    acc = cute.make_tensor(tmem_ptr + ch * self.NCH, tCtAcc_fake.layout)
                    thr_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, acc).get_slice(tid)
                    tS_t2r = thr_tmem_load.partition_S(acc)
                    frag_shape = thr_tmem_load.partition_D(
                        cute.make_identity_tensor(acc.shape)).shape
                    tSrS = cute.make_rmem_tensor(frag_shape, Float32)
                    cute.copy(thr_tmem_load, tS_t2r, tSrS)
                    cute.arch.fence_view_async_tmem_load()
                    for mm in cutlass.range_constexpr(self.NCH // self.heads):
                        acc_m = Float32(0.0)
                        for h in cutlass.range_constexpr(self.heads):
                            j = mm * self.heads + h
                            v = tSrS[j]
                            v = v if v > zero else zero
                            acc_m = acc_m + v * sGates[ch * self.NCH + j]
                        m = ch * (self.NCH // self.heads) + mm
                        sKeys[m * self.TPB + tid] = score_key(acc_m * sk).bitcast(Int32)
                skcur = sknext

                cute.arch.barrier()              # sKeys visible for the planes pass

                for wi in cutlass.range_constexpr((nwords + self.TPB - 1) // self.TPB):
                    w = wi * self.TPB + tid
                    if w < nwords:
                        m = w // 128
                        rem = w - m * 128
                        tl = rem // 16
                        r = rem - tl * 16
                        gtile = span * 8 + tl
                        if gtile < self.tiles:
                            shift = 30 - 2 * r
                            word = U(0)
                            for j in cutlass.range_constexpr(16):
                                kj = sKeys[m * self.TPB + tl * 16 + j].bitcast(U)
                                word = word | (((kj >> shift) & U(3)) << (2 * j))
                            S[(m * self.tiles + gtile) * 16 + r] = word.bitcast(Int32)

                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()              # planes done (sKeys free) + next A landed

        cute.arch.barrier()
        if warp == 0:
            tmem_ptr_dealloc = cute.arch.retrieve_tmem_ptr(
                Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf)
            cute.arch.dealloc_tmem(tmem_ptr_dealloc, Int32(512))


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

    def __init__(self, M: int, cap: int, topk: int, fit: bool = False, look: bool = False, hist0: bool = False):
        assert topk % 1024 == 0 and cap % 16 == 0
        self.M, self.cap, self.topk = M, cap, topk
        self.tiles = cap // 16
        self.hist0 = bool(hist0)
        assert not self.hist0 or not look, 'hist0: not with the H20 lookahead (rounds 0-3 are not run)'
        if fit:
            self.BLOCK = (self.tiles + WARP - 1) // WARP * WARP
        self.fit, self.warps = fit, self.BLOCK // WARP
        self.SL = (topk + self.BLOCK - 1) // self.BLOCK
        assert self.tiles <= self.BLOCK <= WARP * WARP and cap <= 16384 and (fit or self.BLOCK * self.SL == topk)
        self.look = bool(look)

    @cute.jit
    def __call__(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, stream):
        self.kernel(P, pos, sel).launch(grid=[self.M, 1, 1], block=[self.BLOCK, 1, 1], stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor):
        pdl_start()
        self.body(P, pos, sel)

    @cute.jit
    def body(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor):
        m, _, _ = cute.arch.block_idx()
        self.body_m(P, pos, sel, m)

    @cute.jit
    def body_m(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, m: Int32, HH=None):
        t, _, _ = cute.arch.thread_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        hbuf = smem.allocate_tensor(Int32, cute.make_layout((16 * WARP,)), byte_alignment=8)
        pbuf = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        pbuf2 = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        if cutlass.const_expr(self.look):
            lbuf = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        if cutlass.const_expr(self.hist0):
            h0st = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)     # hist0: warp 0's (b* | need', bsize'), written once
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
        nw = Int32(self.warps)                                      # warps taking part in the rounds (TOPK_DYNFIT: live)
        if cutlass.const_expr(TOPK_HOIST):
            # the first plane word(s) in flight under the tail writes below (TOPK_HOIST; dead warps' loads are wasted)
            D = P[pbase].bitcast(U)
            Dq = []
            for i in cutlass.range_constexpr(TOPK_PF - 1):
                Dq.append(P[pbase + (i + 1 if i + 1 < 16 else 15)].bitcast(U))
        if cutlass.const_expr(TOPK_DYNFIT):
            nw = ((p + 16) // 16 + WARP - 1) // WARP                # ceil(ceil((p + 1) / 16) / 32)
            nw = nw if nw < Int32(self.warps) else Int32(self.warps)
            # the -1 tail first (slots >= keff; this thread's share), then the dead warps leave
            for s_ in cutlass.range_constexpr(self.SL):
                slot = t * self.SL + s_
                if cutlass.const_expr(self.fit and self.BLOCK * self.SL != self.topk):
                    if slot >= keff and slot < self.topk:
                        sel[m * self.topk + slot] = Int32(-1)
                else:
                    if slot >= keff:
                        sel[m * self.topk + slot] = Int32(-1)
            if warp >= nw:
                cute.arch.inline_ptx("exit;")
        if cutlass.const_expr(self.hist0):
            assert not TOPK_HOIST and TOPK_PF == 1, 'hist0: the shipped depth-1 pipelining without the hoist'
            _rs_push('bh0')
            v03 = cute.make_rmem_tensor((4,), Int32)
            v47 = cute.make_rmem_tensor((4,), Int32)
            cute.autovec_copy(cute.make_tensor((P.iterator + pbase).align(16), cute.make_layout((4,))), v03)
            cute.autovec_copy(cute.make_tensor((P.iterator + (pbase + 4)).align(16), cute.make_layout((4,))), v47)
            D0 = v03[0].bitcast(U)
            D1 = v03[1].bitcast(U)
            D2 = v03[2].bitcast(U)
            D3 = v03[3].bitcast(U)
            D = v47[0].bitcast(U)
            Dq = [v47[1].bitcast(U), v47[2].bitcast(U), v47[3].bitcast(U)]   # rounds 5-7's words, already loaded
            if warp == 0:
                hA = cute.make_rmem_tensor((4,), Int32)
                hB = cute.make_rmem_tensor((4,), Int32)
                cute.autovec_copy(cute.make_tensor((HH.iterator + (m * FRS_HB + 8 * lane)).align(16), cute.make_layout((4,))), hA)
                cute.autovec_copy(cute.make_tensor((HH.iterator + (m * FRS_HB + 8 * lane + 4)).align(16), cute.make_layout((4,))), hB)
                hb = [hA[0], hA[1], hA[2], hA[3], hB[0], hB[1], hB[2], hB[3]]
                inc = [hb[0]]
                for i in cutlass.range_constexpr(1, 8):
                    inc.append(inc[i - 1] + hb[i])                  # inclusive scan of the lane's 8 bins
                ltot = inc[7]
                lpre = Int32(0)
                for b in cutlass.range_constexpr(5):                # exclusive prefix of the lane totals (hypercube scan)
                    other = cute.arch.shuffle_sync_bfly(ltot, offset=1 << b, mask=-1, mask_and_clamp=31)
                    lpre = lpre + (other if (lane & (1 << b)) != 0 else 0)
                    ltot = ltot + other
                R = (p + 1) - need                                  # keys NOT selected: the cut bin holds the R-th key from the bottom
                pk1 = Int32(0)                                      # (b* << 16) | need' of the lane that holds the cut bin, else 0
                pk2 = Int32(0)                                      # bsize' = H[b*] of that lane, else 0
                for i in cutlass.range_constexpr(8):
                    pe_i = lpre + (inc[i - 1] if i > 0 else Int32(0))   # exclusive prefix of bin 8 lane + i
                    hit = (pe_i <= R) & (R < pe_i + hb[i])          # exactly one (lane, i) over the warp: the ranges partition [0, p + 1)
                    pk1 = ((Int32(8) * lane + i) << 16) | (pe_i + hb[i] - R) if hit else pk1   # need' = pe + H - R in [1, need]
                    pk2 = hb[i] if hit else pk2
                w1 = cute.arch.warp_redux_sync(pk1, "max")
                w2 = cute.arch.warp_redux_sync(pk2, "max")
                if lane == 0:
                    h0st[0] = w1
                    h0st[1] = w2
            cute.arch.barrier()                                     # warp 0's slot is written once per launch
            w1b = h0st[0]
            bstar = w1b >> 16
            need = w1b & 0xFFFF
            bsize = h0st[1]
            for r0 in cutlass.range_constexpr(4):
                Dr0 = (D0, D1, D2, D3)[r0]
                dg = (bstar >> (6 - 2 * r0)) & 3
                hi0 = (Dr0 >> 1) & A
                lo0 = Dr0 & A
                is3_ = hi0 & lo0
                is2_ = hi0 ^ is3_
                is1_ = lo0 ^ is3_
                tk3 = dg == 3
                tk2 = dg >= 2
                tk1 = dg >= 1
                G = G | (U(0) if tk3 else (is3_ if tk2 else ((is3_ | is2_) if tk1 else (hi0 | lo0))))
                A = is3_ if tk3 else (is2_ if tk2 else (is1_ if tk1 else (A ^ (hi0 | lo0))))
            _rs_pop()
        elif cutlass.const_expr(not TOPK_HOIST):
            D = P[pbase].bitcast(U)
            Dq = []                                                 # the queue of prefetched words beyond D (PF - 1 deep)
            for i in cutlass.range_constexpr(TOPK_PF - 1):
                Dq.append(P[pbase + (i + 1 if i + 1 < 16 else 15)].bitcast(U))
        sk1 = Int32(0)
        sk2 = Int32(0)
        if cutlass.const_expr(self.look):
            D1 = P[pbase + 1].bitcast(U)
            D2 = P[pbase + 2].bitcast(U)
            D3 = P[pbase + 3].bitcast(U)
        for r in cutlass.range_constexpr(4 if self.hist0 else 0, 16):   # hist0: rounds 0-3 were decided above
            # EARLY EXIT: once the chosen bucket holds exactly the `need` keys still wanted, every alive key is selected
            # and further rounds cannot change the result (they only re-split the same set). bsize and need come from
            # block-wide reductions, so the condition is uniform over the block and the barrier inside is legal.
            if cutlass.const_expr(self.look and r in (1, 2)):
                sk = sk1 if r == 1 else sk2
                go = Int32(0) if sk != 0 else (Int32(1) if bsize != need else Int32(0))
                cond = go != 0
            else:
                cond = bsize != need
            if cond:
                _rs_push('brnd')
                if cutlass.const_expr(self.look and r < 3):
                    Dr = (D, D1, D2)[r]
                    Dn = D3
                elif cutlass.const_expr(self.look and r == 3):
                    Dr = D3
                    Dn = P[pbase + 4].bitcast(U)
                else:
                    Dr = D
                    if cutlass.const_expr(self.hist0 and r < 7):
                        Dn = Dq.pop(0)                           # hist0: words 5-7 came with the 16-byte load of words 4-7
                        Dq.append(Dq[-1])                        # (the queue keeps its length across the dynamic round branch)
                    elif cutlass.const_expr(TOPK_PF > 1):
                        # round r + PF's word enters the queue; the head of the queue is next round's word
                        nr = r + TOPK_PF if r + TOPK_PF < 16 else 15
                        Dq.append(P[pbase + nr].bitcast(U))
                        Dn = Dq.pop(0)
                    else:
                        Dn = P[pbase + (r + 1 if r < 15 else 15)].bitcast(U)
                hi = (Dr >> 1) & A
                lo = Dr & A
                is3 = hi & lo
                is2 = hi ^ is3
                is1 = lo ^ is3
                c1 = cute.arch.popc(is1).to(Int32)
                c2 = cute.arch.popc(is2).to(Int32)
                c3 = cute.arch.popc(is3).to(Int32)
                w = cute.arch.warp_redux_sync(c1 | (c2 << 10) | (c3 << 20), "add")
                if lane == 0:
                    hbuf[r * WARP + warp] = w
                if cutlass.const_expr(self.look and r == 0):
                    is0 = A ^ (hi | lo)
                    LK = U(0)
                    for bi in cutlass.range_constexpr(4):
                        msk = (is3, is2, is1, is0)[bi]
                        for ri in cutlass.range_constexpr(2):
                            Dl = (D1, D2)[ri]
                            hq = (Dl >> 1) & msk
                            lq = Dl & msk
                            b0 = U(1) if hq != U(0) else U(0)
                            b1 = U(2) if hq != msk else U(0)
                            b2 = U(4) if lq != U(0) else U(0)
                            b3 = U(8) if lq != msk else U(0)
                            LK = LK | ((b0 | b1 | b2 | b3) << U((bi * 2 + ri) * 4))
                    wl = cute.arch.warp_redux_sync(LK, "or")
                    if lane == 0:
                        lbuf[warp] = wl.bitcast(Int32)
                cute.arch.barrier()
                mine = hbuf[r * WARP + lane]                        # lane l carries the counts of warp l
                if cutlass.const_expr(self.warps < WARP or TOPK_DYNFIT):
                    mine = mine if lane < nw else Int32(0)          # slots of absent / exited warps are never written
                tlo = cute.arch.warp_redux_sync((mine & 0x3FF) | (((mine >> 10) & 0x3FF) << 16), "add")
                ge3 = cute.arch.warp_redux_sync(mine >> 20, "add")
                t2 = tlo >> 16
                t1 = tlo & 0xFFFF
                ge2 = ge3 + t2
                ge1 = ge2 + t1
                take3 = ge3 >= need
                take2 = ge2 >= need
                take1 = ge1 >= need
                if cutlass.const_expr(self.look and r == 0):
                    minl = lbuf[lane]
                    if cutlass.const_expr(self.warps < WARP or TOPK_DYNFIT):
                        minl = minl if lane < nw else Int32(0)
                    LKb = cute.arch.warp_redux_sync(minl.bitcast(U), "or")
                    bsel = Int32(0) if take3 else (Int32(1) if take2 else (Int32(2) if take1 else Int32(3)))
                    g1 = (LKb >> (bsel * 8).bitcast(U)) & U(0xF)
                    g2 = (LKb >> (bsel * 8 + 4).bitcast(U)) & U(0xF)
                    # degenerate <=> any == all on both planes <=> (any XOR not-all) set for hi and for lo
                    d1 = ((g1 ^ (g1 >> 1)) & U(5)) == U(5)
                    d2 = ((g2 ^ (g2 >> 1)) & U(5)) == U(5)
                    sk1 = Int32(1) if d1 else Int32(0)
                    sk2 = sk1 if d2 else Int32(0)
                above = Int32(0) if take3 else (ge3 if take2 else (ge2 if take1 else ge1))
                bsize = ge3 if take3 else (t2 if take2 else (t1 if take1 else (bsize - ge1)))
                need = need - above
                G = G | (U(0) if take3 else (is3 if take2 else ((is3 | is2) if take1 else (hi | lo))))
                A = is3 if take3 else (is2 if take2 else (is1 if take1 else (A ^ (hi | lo))))
                D = Dn
                _rs_pop()
        # A = ties of the cut-off key: the first `need` in token order are selected
        # Common case (every real case): the bucket holds exactly `need` keys -> all of A is selected, no tie ranking.
        # Otherwise rank the ties in token order (block prefix sum) and keep the lowest `need - before` of this thread
        # (4-step popcount search). bsize / need are block-uniform, so the barrier inside the branch is legal.
        _rs_push('bemit')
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
        if cutlass.const_expr(not TOPK_DYNFIT):                     # (TOPK_DYNFIT wrote the tail before the rounds)
            for s in cutlass.range_constexpr(self.SL):
                slot = t * self.SL + s
                if cutlass.const_expr(self.fit and self.BLOCK * self.SL != self.topk):
                    if slot >= keff and slot < self.topk:
                        sel[m * self.topk + slot] = Int32(-1)
                else:
                    if slot >= keff:
                        sel[m * self.topk + slot] = Int32(-1)
        _rs_pop()


class TopK3PrefixZero(TopK3):
    """TopK3 for a short device prefix, or the original radix histogram zero.

    One existing 1024-thread block per row. For a short row, `tiles` is the
    full-capacity plane stride but threads only own its first 16384 tokens.
    Long rows zero HH and retain the ordinary radix suffix. No added launch.
    """

    def __init__(self, M: int, cap: int, topk: int, look: bool = False, hist0: bool = False):
        assert cap > 16384
        super().__init__(M, 16384, topk, look=look, hist0=hist0)
        self.tiles = cap // 16
        self.capacity = cap

    @cute.jit
    def __call__(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor,
                 HH: cute.Tensor, stream):
        self.kernel(P, pos, sel, HH).launch(grid=[self.M, 1, 1], block=[self.BLOCK, 1, 1],
                                           stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, HH: cute.Tensor):
        m, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        px = pos_then_pdl_start(pos, m)
        if px < 16384:
            self.body(P, pos, sel)
        else:
            HH[m * 1024 + tid] = 0


class TopK4Prefix(TopK3PrefixZero):

    @cute.jit
    def body_m(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, m: Int32):
        t, _, _ = cute.arch.thread_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        # SHARED-SLOT RULE (see TopK3): one slot per (round, word, warp), each written once per launch
        hbuf = smem.allocate_tensor(Int32, cute.make_layout((8 * 8 * WARP,)), byte_alignment=16)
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
        A = U(EVEN) if full else (U(EVEN) & low)                    # alive keys: bit 2c
        G = U(0)                                                    # keys above the cut
        pbase = (m * self.tiles + (t if t < self.tiles else 0)) * 16
        need = keff
        bsize = p + 1
        # the two plane words of the NEXT round are loaded before this round's reductions (depth-1 pipelining, as TopK3)
        D0 = P[pbase].bitcast(U)
        D1 = P[pbase + 1].bitcast(U)
        for r in cutlass.range_constexpr(8):
            if bsize != need:                                       # block-uniform (reduction results)
                nxt = 2 * r + 2 if r < 7 else 14
                D0n = P[pbase + nxt].bitcast(U)
                D1n = P[pbase + nxt + 1].bitcast(U)
                h1 = (D0 >> U(1)) & A
                h0 = D0 & A
                l1 = (D1 >> U(1)) & A
                l0 = D1 & A
                H3 = h1 & h0
                H = [A ^ (h1 | h0), h0 ^ H3, h1 ^ H3, H3]          # tokens whose hi digit bits are 0, 1, 2, 3
                L3 = l1 & l0
                Lm = [A ^ (l1 | l0), l0 ^ L3, l1 ^ L3, L3]
                mk = []
                for b in cutlass.range_constexpr(16):
                    mk.append(H[b >> 2] & Lm[b & 3])
                # block totals of the 16 bucket counts: two 16-bit fields per word, warp then block
                wt = []
                for k in cutlass.range_constexpr(8):
                    c2 = cute.arch.popc(mk[2 * k]).to(Int32) | (cute.arch.popc(mk[2 * k + 1]).to(Int32) << 16)
                    w = cute.arch.warp_redux_sync(c2, "add")
                    if lane == 0:
                        hbuf[(r * 8 + k) * WARP + warp] = w
                cute.arch.barrier()
                T = []
                for k in cutlass.range_constexpr(8):
                    mine = hbuf[(r * 8 + k) * WARP + lane]              # lane l carries the counts of warp l
                    tot = cute.arch.warp_redux_sync(mine, "add")
                    T.append(tot & 0xFFFF)
                    T.append((tot >> 16) & 0xFFFF)
                # the bucket where the cumulative count from the top crosses `need`
                ge = Int32(0)
                bsel = Int32(0)
                above = Int32(0)
                bsz = Int32(0)
                found = Int32(0)
                for b in cutlass.range_constexpr(15, -1, -1):
                    ge_b = ge + T[b]
                    hit = (found == 0) & (ge_b >= need)
                    bsel = Int32(b) if hit else bsel
                    above = ge if hit else above
                    bsz = T[b] if hit else bsz
                    found = Int32(1) if hit else found
                    ge = ge_b
                newA = U(0)
                for b in cutlass.range_constexpr(16):
                    G = G | (mk[b] if Int32(b) > bsel else U(0))
                    newA = newA | (mk[b] if Int32(b) == bsel else U(0))
                A = newA
                bsize = bsz
                need = need - above
                D0 = D0n
                D1 = D1n
        # ties of the cut-off key (A): the first `need` in token order, exactly as TopK3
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
        for s_ in cutlass.range_constexpr(self.SL):
            slot = t * self.SL + s_
            if slot >= keff:
                sel[m * self.topk + slot] = Int32(-1)


class TopK3M:
    """TopK3 for a capacity whose tiles do not fit one-per-thread. Same result, same digit-plane input."""

    def __init__(self, M: int, cap: int, topk: int, block: int = WARP * WARP, stride_cap: int = 0):
        assert topk % 1024 == 0 and cap % 16 == 0 and block % WARP == 0 and block <= WARP * WARP
        self.M, self.cap, self.topk, self.BLOCK = M, cap, topk, block
        self.tiles = cap // 16
        self.stride = (stride_cap // 16) if stride_cap else self.tiles
        assert self.stride >= self.tiles
        self.TPT = (self.tiles + self.BLOCK - 1) // self.BLOCK
        self.warps = self.BLOCK // WARP
        self.SL = (topk + self.BLOCK - 1) // self.BLOCK
        assert self.BLOCK * self.SL == topk
        assert WARP * 16 * self.TPT < 65536          # a warp's per-digit total must not carry out of its 16-bit field

    @cute.jit
    def __call__(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, stream):
        self.kernel(P, pos, sel).launch(grid=[self.M, 1, 1], block=[self.BLOCK, 1, 1], stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor):
        pdl_start()
        m, _, _ = cute.arch.block_idx()
        self.body(P, pos, sel, m)

    @cute.jit
    def body(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, m: Int32):
        """The whole select of row m by this block (BLOCK threads; every thread must call it)."""
        t, _, _ = cute.arch.thread_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        # two words per (round, warp) -- see the reduction below; as in TopK3 a slot is written ONCE per launch
        hbuf = smem.allocate_tensor(Int32, cute.make_layout((2 * 16 * WARP,)), byte_alignment=8)
        pbuf = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        pbuf2 = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        U = cutlass.Uint32
        p = pos[m].to(Int32)
        keff = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        A, base, G = [], [], []
        for i in cutlass.range_constexpr(self.TPT):
            tile = t * self.TPT + i
            first = tile * 16
            nv = p + 1 - first                                      # valid tokens of this tile
            nv = nv if nv > 0 else Int32(0)
            full = nv >= 16
            low = (U(1) << ((nv * 2) if nv < 16 else Int32(0)).bitcast(U)) - U(1)
            a = U(0x55555555) if full else (U(0x55555555) & low)    # alive keys: bit 2c
            live = tile < self.tiles                                # BLOCK * TPT may exceed the row's tiles
            A.append(a if live else U(0))
            base.append((m * self.stride + (tile if live else Int32(0))) * 16)
            G.append(U(0))
        need = keff
        bsize = p + 1
        for r in cutlass.range_constexpr(16):
            # EARLY EXIT, as in TopK3: once the chosen bucket holds exactly the `need` keys still wanted, every
            # alive key is selected and later rounds only re-split the same set. bsize and need come from
            # block-wide reductions, so the condition is uniform over the block and the barrier inside is legal.
            if bsize != need:
                c1, c2, c3 = Int32(0), Int32(0), Int32(0)
                for i in cutlass.range_constexpr(self.TPT):
                    D = P[base[i] + r].bitcast(U)
                    hi = (D >> 1) & A[i]
                    lo = D & A[i]
                    is3 = hi & lo
                    c3 = c3 + cute.arch.popc(is3).to(Int32)
                    c2 = c2 + cute.arch.popc(hi ^ is3).to(Int32)
                    c1 = c1 + cute.arch.popc(lo ^ is3).to(Int32)
                wa = cute.arch.warp_redux_sync(c3 | (c2 << 16), "add")
                wb = cute.arch.warp_redux_sync(c1, "add")
                if lane == 0:
                    hbuf[(r * WARP + warp) * 2] = wa
                    hbuf[(r * WARP + warp) * 2 + 1] = wb
                cute.arch.barrier()
                ma = hbuf[(r * WARP + lane) * 2]                    # lane l carries the counts of warp l
                mb = hbuf[(r * WARP + lane) * 2 + 1]
                if cutlass.const_expr(self.warps < WARP):
                    ma = ma if lane < self.warps else Int32(0)      # slots of absent warps are never written
                    mb = mb if lane < self.warps else Int32(0)
                ge3 = cute.arch.warp_redux_sync(ma & 0xFFFF, "add")
                t2 = cute.arch.warp_redux_sync((ma >> 16) & 0xFFFF, "add")
                t1 = cute.arch.warp_redux_sync(mb, "add")
                ge2 = ge3 + t2
                ge1 = ge2 + t1
                take3 = ge3 >= need
                take2 = ge2 >= need
                take1 = ge1 >= need
                above = Int32(0) if take3 else (ge3 if take2 else (ge2 if take1 else ge1))
                bsize = ge3 if take3 else (t2 if take2 else (t1 if take1 else (bsize - ge1)))
                need = need - above
                for i in cutlass.range_constexpr(self.TPT):
                    D = P[base[i] + r].bitcast(U)                   # second load: L1/L2 hit, keeps the masks off the RF
                    hi = (D >> 1) & A[i]
                    lo = D & A[i]
                    is3 = hi & lo
                    is2 = hi ^ is3
                    is1 = lo ^ is3
                    G[i] = G[i] | (U(0) if take3 else (is3 if take2 else ((is3 | is2) if take1 else (hi | lo))))
                    A[i] = is3 if take3 else (is2 if take2 else (is1 if take1 else (A[i] ^ (hi | lo))))
        # A = ties of the cut-off key: the first `need` in token order are selected. Common case (every real
        # case): the bucket holds exactly `need` keys -> all of A is selected and no ranking runs.
        tie = list(A)
        if bsize != need:
            n_eq = Int32(0)
            for i in cutlass.range_constexpr(self.TPT):
                n_eq = n_eq + cute.arch.popc(A[i]).to(Int32)
            eq_before = _block_prefix(n_eq, pbuf)
            n = need - eq_before                                    # ties of THIS thread that are selected
            for i in cutlass.range_constexpr(self.TPT):
                ni = n if n > 0 else Int32(0)                       # a later tile of an exhausted thread takes none
                L2 = Int32(0)
                for step in cutlass.range_constexpr(4):
                    cand = L2 + (16 >> step)
                    cnt = cute.arch.popc(A[i] & ((U(1) << cand.bitcast(U)) - U(1))).to(Int32)
                    L2 = cand if cnt <= ni else L2
                have = cute.arch.popc(A[i]).to(Int32)
                tie[i] = A[i] if have <= ni else (A[i] & ((U(1) << L2.bitcast(U)) - U(1)))
                n = n - have
        n_sel = Int32(0)
        S = []
        for i in cutlass.range_constexpr(self.TPT):
            S.append(G[i] | tie[i])
            n_sel = n_sel + cute.arch.popc(S[i]).to(Int32)
        out = _block_prefix(n_sel, pbuf2)
        for i in cutlass.range_constexpr(self.TPT):
            first = (t * self.TPT + i) * 16
            for c in cutlass.range_constexpr(16):
                bit = ((S[i] >> (2 * c)) & U(1)).bitcast(Int32)
                if bit == 1:
                    sel[m * self.topk + out] = first + c
                out = out + bit
        for s in cutlass.range_constexpr(self.SL):
            slot = t * self.SL + s
            if slot >= keff:
                sel[m * self.topk + slot] = Int32(-1)


class TopK3W:
    """    Same digit planes, same 2-bit rounds, same crossing rule, same early exit, same tie rule (the first `need` exact ties
    in token order) and the same token-order emission as TopK3 / TopK3M: the lanes partition the row in token order (a
    lane's tiles are consecutive), so the per-tile logic is TopK3M's with the block prefix sums replaced by warp prefix
    sums -- the selection is bit-identical by construction; the strict map decides. The other warps of the block write
    their share of the -1 tail (TOPK_DYNFIT's order: tail first, then leave) and exit.
    """

    def __init__(self, M: int, cap: int, topk: int, tpl: int, block: int = WARP * WARP):
        assert topk % block == 0 and cap % 16 == 0 and 1 <= tpl <= 16
        self.M, self.cap, self.topk, self.TPL, self.BLOCK = M, cap, topk, tpl, block
        self.tiles = cap // 16                                    # the planes' row stride
        self.MAXP = WARP * tpl * 16                               # rows with positions[m] < MAXP fit the warp
        assert self.MAXP <= cap and WARP * 16 * tpl < 65536       # a per-digit total must fit its 16-bit field
        self.SL = topk // block

    @cute.jit
    def body_m(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, m: Int32):
        """The select of row m (positions[m] < MAXP, > topk - 1) by warp 0 of this BLOCK-thread block; every thread calls it."""
        t, _, _ = cute.arch.thread_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        U = cutlass.Uint32
        p = pos[m].to(Int32)
        keff = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        # the -1 tail (slots >= keff; this thread's share), then every warp but warp 0 leaves
        for s_ in cutlass.range_constexpr(self.SL):
            slot = t * self.SL + s_
            if slot >= keff:
                sel[m * self.topk + slot] = Int32(-1)
        if warp != 0:
            cute.arch.inline_ptx("exit;")
        A, base, G = [], [], []
        for i in cutlass.range_constexpr(self.TPL):
            tile = lane * self.TPL + i
            first = tile * 16
            nv = p + 1 - first                                      # valid tokens of this tile
            nv = nv if nv > 0 else Int32(0)
            full = nv >= 16
            low = (U(1) << ((nv * 2) if nv < 16 else Int32(0)).bitcast(U)) - U(1)
            A.append(U(0x55555555) if full else (U(0x55555555) & low))   # alive keys: bit 2c
            base.append((m * self.tiles + tile) * 16)
            G.append(U(0))
        need = keff
        bsize = p + 1
        D = []
        for i in cutlass.range_constexpr(self.TPL):
            D.append(P[base[i]].bitcast(U))
        for r in cutlass.range_constexpr(16):
            # EARLY EXIT (TopK3's): once the chosen bucket holds exactly the `need` keys still wanted, every alive key is
            # selected; bsize / need come from warp reductions, so the condition is warp-uniform
            if bsize != need:
                _rs_push('wrnd')
                Dn = []
                for i in cutlass.range_constexpr(self.TPL):         # next round's words, in flight during this round
                    Dn.append(P[base[i] + (r + 1 if r < 15 else 15)].bitcast(U))
                his, los = [], []
                c1, c2, c3 = Int32(0), Int32(0), Int32(0)
                for i in cutlass.range_constexpr(self.TPL):
                    hi = (D[i] >> 1) & A[i]
                    lo = D[i] & A[i]
                    is3 = hi & lo
                    c3 = c3 + cute.arch.popc(is3).to(Int32)
                    c2 = c2 + cute.arch.popc(hi ^ is3).to(Int32)
                    c1 = c1 + cute.arch.popc(lo ^ is3).to(Int32)
                    his.append(hi)
                    los.append(lo)
                wa = cute.arch.warp_redux_sync(c3 | (c2 << 16), "add")   # totals <= 512 * TPL < 65536 per field
                t1 = cute.arch.warp_redux_sync(c1, "add")
                ge3 = wa & 0xFFFF
                t2 = (wa >> 16) & 0xFFFF
                ge2 = ge3 + t2
                ge1 = ge2 + t1
                take3 = ge3 >= need
                take2 = ge2 >= need
                take1 = ge1 >= need
                above = Int32(0) if take3 else (ge3 if take2 else (ge2 if take1 else ge1))
                bsize = ge3 if take3 else (t2 if take2 else (t1 if take1 else (bsize - ge1)))
                need = need - above
                for i in cutlass.range_constexpr(self.TPL):
                    hi = his[i]
                    lo = los[i]
                    is3 = hi & lo
                    is2 = hi ^ is3
                    is1 = lo ^ is3
                    G[i] = G[i] | (U(0) if take3 else (is3 if take2 else ((is3 | is2) if take1 else (hi | lo))))
                    A[i] = is3 if take3 else (is2 if take2 else (is1 if take1 else (A[i] ^ (hi | lo))))
                D = Dn
                _rs_pop()
        # A = ties of the cut-off key: the first `need` in token order are selected (TopK3M's per-tile rule, the block
        # prefix replaced by the warp prefix -- the lanes hold the row's tiles in token order)
        _rs_push('wemit')
        tie = list(A)
        if bsize != need:
            n_eq = Int32(0)
            for i in cutlass.range_constexpr(self.TPL):
                n_eq = n_eq + cute.arch.popc(A[i]).to(Int32)
            eq_before = _warp_prefix(n_eq)
            n = need - eq_before                                    # ties of THIS lane that are selected
            for i in cutlass.range_constexpr(self.TPL):
                ni = n if n > 0 else Int32(0)                       # a later tile of an exhausted lane takes none
                L2 = Int32(0)
                for step in cutlass.range_constexpr(4):
                    cand = L2 + (16 >> step)
                    cnt = cute.arch.popc(A[i] & ((U(1) << cand.bitcast(U)) - U(1))).to(Int32)
                    L2 = cand if cnt <= ni else L2
                have = cute.arch.popc(A[i]).to(Int32)
                tie[i] = A[i] if have <= ni else (A[i] & ((U(1) << L2.bitcast(U)) - U(1)))
                n = n - have
        n_sel = Int32(0)
        S = []
        for i in cutlass.range_constexpr(self.TPL):
            S.append(G[i] | tie[i])
            n_sel = n_sel + cute.arch.popc(S[i]).to(Int32)
        out = _warp_prefix(n_sel)
        for i in cutlass.range_constexpr(self.TPL):
            first = (lane * self.TPL + i) * 16
            for c in cutlass.range_constexpr(16):
                bit = ((S[i] >> (2 * c)) & U(1)).bitcast(Int32)
                if bit == 1:
                    sel[m * self.topk + out] = first + c
                out = out + bit
        _rs_pop()


@cute.jit
def _warp_prefix(v: Int32) -> Int32:
    """Exclusive prefix sum of `v` over the lanes of the warp (lane order): _block_prefix's hypercube scan alone."""
    lane = cute.arch.lane_idx()
    pre = Int32(0)
    tot = v
    for b in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_bfly(tot, offset=1 << b, mask=-1, mask_and_clamp=31)
        pre = pre + (other if (lane & (1 << b)) != 0 else 0)
        tot = tot + other
    return pre


class TopKRSBase:
    THREADS = 256

    def __init__(self, M: int, cap: int, topk: int):
        assert cap % 16 == 0 and cap > topk and topk % 1024 == 0
        self.M, self.cap, self.topk = M, cap, topk
        self.tiles = cap // 16
        self.NB = (self.tiles + self.THREADS - 1) // self.THREADS
        assert self.NB <= 1024


class TopKRSZero(TopKRSBase):
    ZB = 32

    @cute.jit
    def __call__(self, H1: cute.Tensor, H2: cute.Tensor, stream):
        self.kernel(H1, H2).launch(grid=[self.M * self.ZB, 1, 1], block=[1024, 1, 1],
                                   stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, H1: cute.Tensor, H2: cute.Tensor):
        pdl_start()
        bidx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        m = bidx // self.ZB
        blk = bidx - m * self.ZB
        base = m * 65536 + blk * (65536 // self.ZB)
        for j in cutlass.range_constexpr(65536 // self.ZB // 1024):
            H1[base + j * 1024 + tid] = 0
            H2[base + j * 1024 + tid] = 0


class TopKRSHist(TopKRSBase):
    """level 1: H[m][hi16] += 1 for every valid token. level 2: H[m][lo16] += 1 for tokens whose
    hi16 equals CUT[m][0]. Counts only -- commutative, so atomicAdd order cannot change the result."""

    def __init__(self, M: int, cap: int, topk: int, level: int):
        super().__init__(M, cap, topk)
        assert level in (1, 2)
        self.level = level

    @cute.jit
    def __call__(self, P: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, H: cute.Tensor, stream):
        self.kernel(P, pos, CUT, H).launch(grid=[self.M * self.NB, 1, 1], block=[self.THREADS, 1, 1],
                                           stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, P: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, H: cute.Tensor):
        pdl_start()
        bidx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        U = cutlass.Uint32
        m = bidx // self.NB
        blk = bidx - m * self.NB
        tile = blk * self.THREADS + tid
        if tile < self.tiles:
            p = pos[m].to(Int32)
            base = (m * self.tiles + tile) * 16
            cut_hi = Int32(0)
            if cutlass.const_expr(self.level == 2):
                cut_hi = CUT[m * 4 + 0]
            nw = 16 if self.level == 2 else 8
            rw = cute.make_rmem_tensor((nw,), Int32)
            src = cute.make_tensor((P.iterator + base).align(16), cute.make_layout((nw,)))
            cute.autovec_copy(src, rw)
            ws = []
            for r in cutlass.range_constexpr(nw):
                ws.append(rw[r].bitcast(U))
            for c in cutlass.range_constexpr(16):
                if tile * 16 + c <= p:
                    hi = U(0)
                    for r in cutlass.range_constexpr(8):
                        hi = hi | (((ws[r] >> (2 * c)) & U(3)) << (14 - 2 * r))
                    if cutlass.const_expr(self.level == 1):
                        cute.arch.atomic_add(H.iterator + (m * 65536 + hi.bitcast(Int32)), Int32(1),
                                             sem="relaxed", scope="gpu")
                    else:
                        if hi.bitcast(Int32) == cut_hi:
                            lo = U(0)
                            for r in cutlass.range_constexpr(8):
                                lo = lo | (((ws[8 + r] >> (2 * c)) & U(3)) << (14 - 2 * r))
                            cute.arch.atomic_add(H.iterator + (m * 65536 + lo.bitcast(Int32)), Int32(1),
                                                 sem="relaxed", scope="gpu")


class TopKRSDecide(TopKRSBase):
    BLOCK = 1024
    PER = 65536 // 1024

    def __init__(self, M: int, cap: int, topk: int, level: int):
        super().__init__(M, cap, topk)
        assert level in (1, 2)
        self.level = level

    @cute.jit
    def __call__(self, H: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, H2: cute.Tensor, stream):
        self.kernel(H, pos, CUT, H2).launch(grid=[self.M, 1, 1], block=[self.BLOCK, 1, 1],
                                            stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, H: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, H2: cute.Tensor):
        pdl_start()
        m, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        need0 = Int32(0)
        if cutlass.const_expr(self.level == 1):
            p = pos[m].to(Int32)
            need0 = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        else:
            need0 = CUT[m * 4 + 1]
        top = 65535 - tid * self.PER
        lo0 = 65536 - (tid + 1) * self.PER
        s = Int32(0)
        r4 = cute.make_rmem_tensor((4,), Int32)
        for j in cutlass.range_constexpr(self.PER // 4):
            src = cute.make_tensor((H.iterator + (m * 65536 + lo0 + j * 4)).align(16), cute.make_layout((4,)))
            cute.autovec_copy(src, r4)
            s = s + r4[0] + r4[1] + r4[2] + r4[3]
        above = _block_prefix(s, buf)
        if (above < need0) & (above + s >= need0):        # exactly one thread (cumulative crossing)
            run = above
            cut = Int32(0)
            need = Int32(0)
            found = Int32(0)
            for j in cutlass.range_constexpr(self.PER):
                b = top - j
                cnt = H[m * 65536 + b]
                hit = (found == 0) & (run + cnt >= need0)
                cut = b if hit else cut
                need = (need0 - run) if hit else need
                found = Int32(1) if hit else found
                run = run + cnt
            if cutlass.const_expr(self.level == 1):
                CUT[m * 4 + 0] = cut
                CUT[m * 4 + 1] = need
            else:
                CUT[m * 4 + 2] = cut
                CUT[m * 4 + 3] = need


class TopKRSCount(TopKRSBase):
    """BC[(m * NB + blk) * 2 + (0 | 1)] = this block's (# key > cut, # key == cut) over valid tokens."""

    @cute.jit
    def __call__(self, P: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, BC: cute.Tensor, stream):
        self.kernel(P, pos, CUT, BC).launch(grid=[self.M * self.NB, 1, 1], block=[self.THREADS, 1, 1],
                                            stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, P: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, BC: cute.Tensor):
        pdl_start()
        bidx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        smem = cutlass.utils.SmemAllocator()
        bufg = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        bufe = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        U = cutlass.Uint32
        m = bidx // self.NB
        blk = bidx - m * self.NB
        tile = blk * self.THREADS + tid
        gt, eq = _topkrs_masks(self, P, pos, CUT, m, tile)
        ngt = cute.arch.popc(gt).to(Int32)
        neq = cute.arch.popc(eq).to(Int32)
        pg = _block_prefix(ngt, bufg)
        pe = _block_prefix(neq, bufe)
        if tid == self.THREADS - 1:                       # the last thread's prefix + own = block total
            BC[(m * self.NB + blk) * 2 + 0] = pg + ngt
            BC[(m * self.NB + blk) * 2 + 1] = pe + neq


class TopKRSScan(TopKRSBase):
    """OFF[(m * NB + b) * 2] = emission offset of block b (prefix of gt + eq-take counts, block =
    token order); +1 = # exact ties before block b. Also writes the -1 tail of `sel`."""
    BLOCK = 1024

    @cute.jit
    def __call__(self, BC: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, OFF: cute.Tensor,
                 sel: cute.Tensor, stream):
        self.kernel(BC, pos, CUT, OFF, sel).launch(grid=[self.M, 1, 1], block=[self.BLOCK, 1, 1],
                                                   stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, BC: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, OFF: cute.Tensor, sel: cute.Tensor):
        pdl_start()
        m, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        smem = cutlass.utils.SmemAllocator()
        bufe = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        bufs = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        need_eq = CUT[m * 4 + 3]
        g = Int32(0)
        e = Int32(0)
        if tid < self.NB:
            g = BC[(m * self.NB + tid) * 2 + 0]
            e = BC[(m * self.NB + tid) * 2 + 1]
        eqb = _block_prefix(e, bufe)
        take = need_eq - eqb
        take = Int32(0) if take < 0 else take
        take = e if take > e else take
        off = _block_prefix(g + take, bufs)
        if tid < self.NB:
            OFF[(m * self.NB + tid) * 2 + 0] = off
            OFF[(m * self.NB + tid) * 2 + 1] = eqb
        p = pos[m].to(Int32)
        keff = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        for j in cutlass.range_constexpr((self.topk + self.BLOCK - 1) // self.BLOCK):
            slot = tid + j * self.BLOCK
            if (slot >= keff) & (slot < self.topk):
                sel[m * self.topk + slot] = Int32(-1)


class TopKRSEmit(TopKRSBase):
    """sel[m, out] = selected tokens in ascending token order: every key > cut, plus the first
    need_eq exact ties in token order (the ranking is OFF/eq prefixes + in-block prefixes)."""

    @cute.jit
    def __call__(self, P: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, OFF: cute.Tensor,
                 sel: cute.Tensor, stream):
        self.kernel(P, pos, CUT, OFF, sel).launch(grid=[self.M * self.NB, 1, 1], block=[self.THREADS, 1, 1],
                                                  stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, P: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, OFF: cute.Tensor, sel: cute.Tensor):
        pdl_start()
        bidx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        smem = cutlass.utils.SmemAllocator()
        bufe = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        bufs = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        U = cutlass.Uint32
        m = bidx // self.NB
        blk = bidx - m * self.NB
        tile = blk * self.THREADS + tid
        gt, eq = _topkrs_masks(self, P, pos, CUT, m, tile)
        ngt = cute.arch.popc(gt).to(Int32)
        neq = cute.arch.popc(eq).to(Int32)
        need_eq = CUT[m * 4 + 3]
        eqpre = _block_prefix(neq, bufe)
        eqbase = OFF[(m * self.NB + blk) * 2 + 1] + eqpre
        take = need_eq - eqbase
        take = Int32(0) if take < 0 else take
        take = neq if take > neq else take
        selpre = _block_prefix(ngt + take, bufs)
        out = OFF[(m * self.NB + blk) * 2 + 0] + selpre
        taken = Int32(0)
        for c in cutlass.range_constexpr(16):
            gbit = ((gt >> c) & U(1)).bitcast(Int32)
            ebit = ((eq >> c) & U(1)).bitcast(Int32)
            e_take = (ebit == 1) & (taken < take)
            if (gbit == 1) | e_take:
                sel[m * self.topk + out] = tile * 16 + c
                out = out + 1
            taken = taken + (Int32(1) if e_take else Int32(0))


@cute.jit
def _topkrs_masks(k, P: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, m: Int32, tile: Int32):
    """(gt_mask, eq_mask) U32 for the 16 tokens of `tile` against the 32-bit cut (bit c = token c).
    Invalid tokens (t > p) and out-of-range tiles produce zero bits."""
    U = cutlass.Uint32
    gt = U(0)
    eq = U(0)
    if tile < k.tiles:
        p = pos[m].to(Int32)
        cut_hi = CUT[m * 4 + 0]
        cut_lo = CUT[m * 4 + 2]
        base = (m * k.tiles + tile) * 16
        rw = cute.make_rmem_tensor((16,), Int32)
        src = cute.make_tensor((P.iterator + base).align(16), cute.make_layout((16,)))
        cute.autovec_copy(src, rw)
        ws = []
        for r in cutlass.range_constexpr(16):
            ws.append(rw[r].bitcast(U))
        for c in cutlass.range_constexpr(16):
            if tile * 16 + c <= p:
                hi = U(0)
                lo = U(0)
                for r in cutlass.range_constexpr(8):
                    hi = hi | (((ws[r] >> (2 * c)) & U(3)) << (14 - 2 * r))
                    lo = lo | (((ws[8 + r] >> (2 * c)) & U(3)) << (14 - 2 * r))
                hii = hi.bitcast(Int32)
                loi = lo.bitcast(Int32)
                g = (hii > cut_hi) | ((hii == cut_hi) & (loi > cut_lo))
                e = (hii == cut_hi) & (loi == cut_lo)
                gt = gt | (U(1 << c) if g else U(0))
                eq = eq | (U(1 << c) if e else U(0))
    return gt, eq


class TopKRSCountM(TopKRSCount):
    """TopKRSCount that ALSO stores each tile's (gt, eq) masks packed into one Int32
    (gt << 16 | eq) so the emit launch does not re-read the 64 B of plane words per tile and
    re-derive them (count 4.3 + emit 5.1 us isolated, both mask recomputes — the last
    structural duplication in the topk=5 section). Counts written exactly as TopKRSCount."""

    @cute.jit
    def __call__(self, P: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, BC: cute.Tensor,
                 MK: cute.Tensor, stream):
        self.kernel(P, pos, CUT, BC, MK).launch(grid=[self.M * self.NB, 1, 1],
                                                block=[self.THREADS, 1, 1],
                                                stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, P: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, BC: cute.Tensor,
               MK: cute.Tensor):
        bidx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        # past the live prefix: its BC (read as zero by TopKRSEmitF) and MK (read only by the emit block of the same
        # tiles, which exits too) are not written
        mx = bidx // self.NB
        px = selection_gate(pos, mx, (bidx - mx * self.NB) * self.THREADS * 16)
        smem = cutlass.utils.SmemAllocator()
        bufg = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        bufe = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        U = cutlass.Uint32
        m = bidx // self.NB
        blk = bidx - m * self.NB
        tile = blk * self.THREADS + tid
        gt, eq = _topkrs_masks(self, P, pos, CUT, m, tile)
        if tile < self.tiles:
            MK[m * self.tiles + tile] = ((gt << 16) | eq).bitcast(Int32)
        ngt = cute.arch.popc(gt).to(Int32)
        neq = cute.arch.popc(eq).to(Int32)
        pg = _block_prefix(ngt, bufg)
        pe = _block_prefix(neq, bufe)
        if tid == self.THREADS - 1:                       # the last thread's prefix + own = block total
            BC[(m * self.NB + blk) * 2 + 0] = pg + ngt
            BC[(m * self.NB + blk) * 2 + 1] = pe + neq


class TopKRSEmitF(TopKRSBase):
    """TopKRSEmit with the scan launch folded in and the masks read from MK: each block loads
    BC (2*NB ints), recomputes the block-offset prefixes in-block (identical integer sums, so
    identical values), broadcasts its own (off, eqb) through smem, and emits from the packed
    masks. Block 0 of each row writes the -1 tail (empty when keff == topk, i.e. always at
    100K). Replaces topk_scan + topk_emit in the TUNE['topk'] = 5 chain; same selection, same
    order, bit-deterministic."""

    def __init__(self, M: int, cap: int, topk: int):
        super().__init__(M, cap, topk)
        assert self.NB <= self.THREADS

    @cute.jit
    def __call__(self, pos: cute.Tensor, CUT: cute.Tensor, BC: cute.Tensor, MK: cute.Tensor,
                 sel: cute.Tensor, stream):
        self.kernel(pos, CUT, BC, MK, sel).launch(grid=[self.M * self.NB, 1, 1],
                                                  block=[self.THREADS, 1, 1],
                                                  stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, pos: cute.Tensor, CUT: cute.Tensor, BC: cute.Tensor, MK: cute.Tensor,
               sel: cute.Tensor):
        bidx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        mx = bidx // self.NB
        # a block past the prefix emits nothing; block 0 (the -1 tail) is live
        px = selection_gate(pos, mx, (bidx - mx * self.NB) * self.THREADS * 16)
        smem = cutlass.utils.SmemAllocator()
        bufe = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        bufs = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        own = smem.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=8)
        U = cutlass.Uint32
        m = bidx // self.NB
        blk = bidx - m * self.NB
        need_eq = CUT[m * 4 + 3]
        # the scan stage, in-block: identical integer prefixes over BC in block order
        g = Int32(0)
        e = Int32(0)
        live_bc = tid < self.NB
        if cutlass.const_expr(POSX_RADIX):
            live_bc = live_bc & (tid * self.THREADS * 16 <= px)   # a count block past the prefix did not write BC: zero
        if live_bc:
            g = BC[(m * self.NB + tid) * 2 + 0]
            e = BC[(m * self.NB + tid) * 2 + 1]
        eqb_t = _block_prefix(e, bufe)
        take_t = need_eq - eqb_t
        take_t = Int32(0) if take_t < 0 else take_t
        take_t = e if take_t > e else take_t
        off_t = _block_prefix(g + take_t, bufs)
        if tid == blk:
            own[0] = off_t
            own[1] = eqb_t
        cute.arch.barrier()
        out = own[0]
        eqbase0 = own[1]
        # the -1 tail (keff < topk only; empty at 100K)
        if blk == 0:
            if cutlass.const_expr(PREW >= 1):
                p = px
            else:
                p = pos[m].to(Int32)
            keff = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
            for j in cutlass.range_constexpr((self.topk + self.THREADS - 1) // self.THREADS):
                slot = tid + j * self.THREADS
                if (slot >= keff) & (slot < self.topk):
                    sel[m * self.topk + slot] = Int32(-1)
        # the emit stage, masks from MK
        tile = blk * self.THREADS + tid
        gt = U(0)
        eq = U(0)
        if tile < self.tiles:
            mk = MK[m * self.tiles + tile].bitcast(U)
            gt = mk >> 16
            eq = mk & U(0xFFFF)
        ngt = cute.arch.popc(gt).to(Int32)
        neq = cute.arch.popc(eq).to(Int32)
        eqpre = _block_prefix(neq, bufe)
        eqbase = eqbase0 + eqpre
        take = need_eq - eqbase
        take = Int32(0) if take < 0 else take
        take = neq if take > neq else take
        selpre = _block_prefix(ngt + take, bufs)
        out = out + selpre
        taken = Int32(0)
        for c in cutlass.range_constexpr(16):
            gbit = ((gt >> c) & U(1)).bitcast(Int32)
            ebit = ((eq >> c) & U(1)).bitcast(Int32)
            e_take = (ebit == 1) & (taken < take)
            if (gbit == 1) | e_take:
                sel[m * self.topk + out] = tile * 16 + c
                out = out + 1
            taken = taken + (Int32(1) if e_take else Int32(0))


class TopKRS8Zero(TopKRSBase):
    """HH[m][4][256] = 0 (the four level histograms, atomicAdd-accumulated by the hist launches)."""
    BLOCK = 1024

    @cute.jit
    def __call__(self, HH: cute.Tensor, stream):
        self.kernel(HH).launch(grid=[self.M, 1, 1], block=[self.BLOCK, 1, 1],
                               stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, HH: cute.Tensor):
        pdl_start()
        m, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        HH[m * 1024 + tid] = 0


class TopKRS8Hist(TopKRSBase):
    """Level l: smem-first 256-bin histogram of digit l over the tokens whose top 8l key bits
    equal the accumulated prefix (level 0: all valid tokens). Global traffic per block: the
    4*(l+1) plane words per tile + at most 256 flush atomicAdds."""

    def __init__(self, M: int, cap: int, topk: int, level: int):
        super().__init__(M, cap, topk)
        assert level in (0, 1, 2, 3)
        self.level = level

    @cute.jit
    def __call__(self, P: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, CUT2: cute.Tensor,
                 HH: cute.Tensor, stream):
        self.kernel(P, pos, CUT, CUT2, HH).launch(grid=[self.M * self.NB, 1, 1],
                                                  block=[self.THREADS, 1, 1],
                                                  stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, P: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, CUT2: cute.Tensor,
               HH: cute.Tensor):
        bidx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        mx = bidx // self.NB
        px = selection_gate(pos, mx, (bidx - mx * self.NB) * self.THREADS * 16)
        U = cutlass.Uint32
        smem = cutlass.utils.SmemAllocator()
        hist = smem.allocate_tensor(Int32, cute.make_layout((256,)), byte_alignment=16)
        hist[tid] = 0
        cute.arch.barrier()
        m = bidx // self.NB
        blk = bidx - m * self.NB
        tile = blk * self.THREADS + tid
        if tile < self.tiles:
            if cutlass.const_expr(PREW >= 1):
                p = px
            else:
                p = pos[m].to(Int32)
            pc = Int32(0)
            if cutlass.const_expr(self.level == 1):
                pc = CUT2[m * 4 + 0]
            if cutlass.const_expr(self.level == 2):
                pc = CUT[m * 4 + 0]
            if cutlass.const_expr(self.level == 3):
                pc = CUT2[m * 4 + 2]
            nw = 4 * (self.level + 1)
            rw = cute.make_rmem_tensor((nw,), Int32)
            src = cute.make_tensor((P.iterator + (m * self.tiles + tile) * 16).align(16),
                                   cute.make_layout((nw,)))
            cute.autovec_copy(src, rw)
            ws = []
            for r in cutlass.range_constexpr(nw):
                ws.append(rw[r].bitcast(U))
            for c in cutlass.range_constexpr(16):
                if tile * 16 + c <= p:
                    dig = U(0)
                    for r in cutlass.range_constexpr(4):
                        dig = dig | (((ws[4 * self.level + r] >> (2 * c)) & U(3)) << (6 - 2 * r))
                    if cutlass.const_expr(self.level == 0):
                        cute.arch.atomic_add(hist.iterator + dig.bitcast(Int32), Int32(1),
                                             sem="relaxed", scope="cta")
                    else:
                        pref = U(0)
                        for r in cutlass.range_constexpr(4 * self.level):
                            pref = pref | (((ws[r] >> (2 * c)) & U(3)) << (8 * self.level - 2 - 2 * r))
                        if pref.bitcast(Int32) == pc:
                            cute.arch.atomic_add(hist.iterator + dig.bitcast(Int32), Int32(1),
                                                 sem="relaxed", scope="cta")
        cute.arch.barrier()
        v = hist[tid]
        if v != 0:
            cute.arch.atomic_add(HH.iterator + (m * 1024 + self.level * 256 + tid), v,
                                 sem="relaxed", scope="gpu")


class TopKRS8Decide(TopKRSBase):
    """Level l: scan the 256 bins from the top, extend the cut prefix by the crossing digit and
    carry `need` (ties still to take). One 256-thread block per row, one bin per thread."""
    BLOCK = 256

    def __init__(self, M: int, cap: int, topk: int, level: int):
        super().__init__(M, cap, topk)
        assert level in (0, 1, 2, 3)
        self.level = level

    @cute.jit
    def __call__(self, HH: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, CUT2: cute.Tensor,
                 stream):
        self.kernel(HH, pos, CUT, CUT2).launch(grid=[self.M, 1, 1], block=[self.BLOCK, 1, 1],
                                               stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, HH: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, CUT2: cute.Tensor):
        m, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        px = selection_gate(pos, m, Int32(0))                # one block per row: never past the prefix (first = 0)
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        need0 = Int32(0)
        if cutlass.const_expr(self.level == 0):
            if cutlass.const_expr(PREW >= 1):
                p = px
            else:
                p = pos[m].to(Int32)
            need0 = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        if cutlass.const_expr(self.level == 1):
            need0 = CUT2[m * 4 + 1]
        if cutlass.const_expr(self.level == 2):
            need0 = CUT[m * 4 + 1]
        if cutlass.const_expr(self.level == 3):
            need0 = CUT2[m * 4 + 3]
        b = 255 - tid                                     # thread order = descending bin order
        s = HH[m * 1024 + self.level * 256 + b]
        above = _block_prefix(s, buf)
        if (above < need0) & (above + s >= need0):        # exactly one thread (cumulative crossing)
            need = need0 - above
            if cutlass.const_expr(self.level == 0):
                CUT2[m * 4 + 0] = b
                CUT2[m * 4 + 1] = need
            if cutlass.const_expr(self.level == 1):
                CUT[m * 4 + 0] = (CUT2[m * 4 + 0] << 8) | b
                CUT[m * 4 + 1] = need
            if cutlass.const_expr(self.level == 2):
                CUT2[m * 4 + 2] = (CUT[m * 4 + 0] << 8) | b
                CUT2[m * 4 + 3] = need
            if cutlass.const_expr(self.level == 3):
                CUT[m * 4 + 2] = ((CUT2[m * 4 + 2] & 255) << 8) | b
                CUT[m * 4 + 3] = need


@cute.jit
def _decide_prologue8(k, HH: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor,
                      CUT2: cute.Tensor, m: Int32, dbuf: cute.Tensor, bc: cute.Tensor):
    """The body of TopKRS8Decide for level `k.level - 1`, run by all 256 threads of a block as
    a PROLOGUE (TUNE['topk'] = 6). Every block of the launch computes the identical (cut, need)
    from HH[level-1] (256 ints, L2-resident after the previous hist launch), broadcasts the
    accumulated prefix through bc[0] for its own filter, and the crossing thread also writes
    CUT / CUT2 exactly as the standalone decide would — duplicate IDENTICAL stores across
    blocks, read only by LATER launches (a same-launch read of these globals could race and
    is not allowed; use bc). Caller must barrier() after. dbuf: WARP ints, used by no other
    reduction (SHARED-SLOT RULE)."""
    tid, _, _ = cute.arch.thread_idx()
    prev = k.level - 1
    need0 = Int32(0)
    if cutlass.const_expr(prev == 0):
        p = pos[m].to(Int32)
        need0 = (p + 1) if (p + 1) < k.topk else Int32(k.topk)
    if cutlass.const_expr(prev == 1):
        need0 = CUT2[m * 4 + 1]
    if cutlass.const_expr(prev == 2):
        need0 = CUT[m * 4 + 1]
    b = 255 - tid
    s = HH[m * 1024 + prev * 256 + b]
    above = _block_prefix(s, dbuf)
    if (above < need0) & (above + s >= need0):
        need = need0 - above
        if cutlass.const_expr(prev == 0):
            CUT2[m * 4 + 0] = b
            CUT2[m * 4 + 1] = need
            bc[0] = b
        if cutlass.const_expr(prev == 1):
            v = (CUT2[m * 4 + 0] << 8) | b
            CUT[m * 4 + 0] = v
            CUT[m * 4 + 1] = need
            bc[0] = v
        if cutlass.const_expr(prev == 2):
            v = (CUT[m * 4 + 0] << 8) | b
            CUT2[m * 4 + 2] = v
            CUT2[m * 4 + 3] = need
            bc[0] = v


class TopKRS8HistF(TopKRSBase):
    """TopKRS8Hist level 1/2/3 with the PREVIOUS level's decide folded in as a redundant
    per-block prologue (TUNE['topk'] = 6): removes the decide launch (~1.25 us of launch
    latency each) from the four-level select's critical path. Histogram writes, cuts and
    therefore the final selection are bit-identical to the topk=5 chain (probe topkrs8f,
    asserted HH / CUT / CUT2 / selection equality + determinism).
    """

    def __init__(self, M: int, cap: int, topk: int, level: int):
        super().__init__(M, cap, topk)
        assert level in (1, 2, 3)
        self.level = level

    @cute.jit
    def __call__(self, P: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, CUT2: cute.Tensor,
                 HH: cute.Tensor, stream):
        self.kernel(P, pos, CUT, CUT2, HH).launch(grid=[self.M * self.NB, 1, 1],
                                                  block=[self.THREADS, 1, 1],
                                                  stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, P: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, CUT2: cute.Tensor,
               HH: cute.Tensor):
        bidx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        # past the live prefix: no histogram contribution, and the folded decide's CUT / CUT2 stores are duplicates
        # of the ones block 0 of the row (always live: token 0 <= p) makes
        mx = bidx // self.NB
        px = selection_gate(pos, mx, (bidx - mx * self.NB) * self.THREADS * 16)
        U = cutlass.Uint32
        smem = cutlass.utils.SmemAllocator()
        hist = smem.allocate_tensor(Int32, cute.make_layout((256,)), byte_alignment=16)
        dbuf = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        bc = smem.allocate_tensor(Int32, cute.make_layout((1,)), byte_alignment=8)
        hist[tid] = 0
        m = bidx // self.NB
        blk = bidx - m * self.NB
        _decide_prologue8(self, HH, pos, CUT, CUT2, m, dbuf, bc)
        cute.arch.barrier()
        pc = bc[0]
        tile = blk * self.THREADS + tid
        if tile < self.tiles:
            if cutlass.const_expr(PREW >= 1):
                p = px
            else:
                p = pos[m].to(Int32)
            nw = 4 * (self.level + 1)
            rw = cute.make_rmem_tensor((nw,), Int32)
            src = cute.make_tensor((P.iterator + (m * self.tiles + tile) * 16).align(16),
                                   cute.make_layout((nw,)))
            cute.autovec_copy(src, rw)
            ws = []
            for r in cutlass.range_constexpr(nw):
                ws.append(rw[r].bitcast(U))
            for c in cutlass.range_constexpr(16):
                if tile * 16 + c <= p:
                    pref = U(0)
                    for r in cutlass.range_constexpr(4 * self.level):
                        pref = pref | (((ws[r] >> (2 * c)) & U(3)) << (8 * self.level - 2 - 2 * r))
                    if pref.bitcast(Int32) == pc:
                        dig = U(0)
                        for r in cutlass.range_constexpr(4):
                            dig = dig | (((ws[4 * self.level + r] >> (2 * c)) & U(3)) << (6 - 2 * r))
                        cute.arch.atomic_add(hist.iterator + dig.bitcast(Int32), Int32(1),
                                             sem="relaxed", scope="cta")
        cute.arch.barrier()
        v = hist[tid]
        if v != 0:
            cute.arch.atomic_add(HH.iterator + (m * 1024 + self.level * 256 + tid), v,
                                 sem="relaxed", scope="gpu")


try:
    from cutlass.cute.experimental import iket as _iket           # TopKRSFused, emitted only when IKET_RS is set by a profiling runner
except Exception:                                                 # noqa: BLE001
    _iket = None
IKET_RS = False


@cute.jit
def _rs_push(name: cutlass.Constexpr[str]):
    if cutlass.const_expr(IKET_RS and _iket is not None):
        _iket.range_push(name)


@cute.jit
def _rs_pop():
    if cutlass.const_expr(IKET_RS and _iket is not None):
        _iket.range_pop()


RS_FENCE = True
# RS_ARRIVE_RET (build.TUNE['rs_arrive']): the row barrier's arrive is an atom.add that returns the count (1) instead of a
# red + a poll load (0): the last arriving block sees the target one L2 round trip earlier.
RS_ARRIVE_RET = False
RS_SPIN_MAX = 0
# The first fused-radix level has one private 257-bin histogram per warp.
# Zero each disjoint region within its warp, so no block-wide barrier is
# needed before that level's atomics; levels 1 and 2 retain the block barrier.
RS_L0_WARPZERO = False
T5Q_WAIT = 0
T5Q_TMA_WARP = False
T5Q_LAG = False
T5Q_RELINQ = 0                                                     # 0 / 1 / 2 (2 = allocate + relinquish as the CTA's first instructions)
T5Q_PIPE = False
T5Q_DYN = False
PACK_PF_EARLY = False
PH_FLUSH_VEC = False
RS_SUMPOLL = 0
RS_LEADER = False                                                   # block 0 publishes each long-row radix decision
RS_CLUSTER = False
RS_EMIT2 = False
BC_TAG = 1 << 30                                                   # 16-byte strong load per thread at the 4096-bin levels
BC_MASK = BC_TAG - 1                                               # RS_SUMPOLL: 'written' tag on a block-count word (< 2^14)
LD_V4_GPU = "ld.relaxed.gpu.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"


@cute.jit
def row_barrier(ctr: cute.Pointer, target: Int32):
    """All threads of the block call this. Thread 0 publishes the block's prior global writes (fence + release
    red-add on the row's counter, no return value to wait for), spins until the counter reaches `target`
    (= barrier number x live blocks of the row; the counter only grows, so a late reader of an earlier barrier still
    passes), acquires; the block barriers order the other threads' writes before the arrive and their reads after
    the acquire."""
    tid, _, _ = cute.arch.thread_idx()
    cute.arch.barrier()
    if tid == 0:
        if cutlass.const_expr(RS_FENCE):
            cute.arch.fence_acq_rel_gpu()
        if cutlass.const_expr(RS_ARRIVE_RET):
            # the arrive returns the count: the LAST block to arrive (the one on the critical path) proceeds after ONE
            # round trip instead of red + a poll load
            got = cute.arch.atomic_add(ctr, Int32(1), sem="acq_rel", scope="gpu") + 1
        else:
            cute.arch.red(ctr, Int32(1), op="add", dtype=Int32, sem="release", scope="gpu")
            got = cute.arch.load(ctr, Int32, sem="acquire", scope="gpu")
        if cutlass.const_expr(RS_SPIN_MAX > 0):
            spins = Int32(0)                                       # DIAGNOSTIC: a bounded spin never hangs the device
            while (got < target) & (spins < Int32(RS_SPIN_MAX)):
                got = cute.arch.load(ctr, Int32, sem="acquire", scope="gpu")
                spins = spins + 1
        else:
            while got < target:
                got = cute.arch.load(ctr, Int32, sem="acquire", scope="gpu")
        if cutlass.const_expr(RS_FENCE):
            cute.arch.fence_acq_rel_gpu()
    cute.arch.barrier()


@cute.jit
def _tile_words(P: cute.Tensor, base: Int32, nw: cutlass.Constexpr[int]):
    """Plane words [0, nw) of the tile at word offset `base` (16-byte aligned), as a list of Uint32."""
    U = cutlass.Uint32
    rw = cute.make_rmem_tensor((nw,), Int32)
    src = cute.make_tensor((P.iterator + base).align(16), cute.make_layout((nw,)))
    cute.autovec_copy(src, rw)
    ws = []
    for r in cutlass.range_constexpr(nw):
        ws.append(rw[r].bitcast(U))
    return ws


try:
    from cutlass.cute.experimental import iket as _iket           # TopKRSFused, emitted only when IKET_RS is set by a profiling runner
except Exception:                                                 # noqa: BLE001
    _iket = None
IKET_RS = False


@cute.jit
def _rs_push(name: cutlass.Constexpr[str]):
    if cutlass.const_expr(IKET_RS and _iket is not None):
        _iket.range_push(name)


@cute.jit
def _rs_pop():
    if cutlass.const_expr(IKET_RS and _iket is not None):
        _iket.range_pop()


@cute.jit
def _warp_agg_add(hist: cute.Tensor, dig: Int32, nbins: cutlass.Constexpr[int]):
    """hist[dig] += 1 for every lane of the warp whose `dig` < nbins (nbins = "no token"), with ONE shared atomic per
    distinct value in the warp: match.any.sync groups the lanes by value, the lowest lane of each group adds the
    group's size. Warp-collective: all 32 lanes must call it (no divergent branch around the call)."""
    U = cutlass.Uint32
    lane = cute.arch.lane_idx()
    mask = cute.arch.inline_ptx("match.any.sync.b32 {$w0}, {$r0}, 0xffffffff;", write_only_types=[Int32], read_only_args=[dig])
    lower = mask & ((Int32(1) << lane) - 1)
    if (lower == 0) & (dig < nbins):
        cute.arch.atomic_add(hist.iterator + dig, cute.arch.popc(mask.bitcast(U)).to(Int32), sem="relaxed", scope="cta")


FRS_BITS = (8, 12, 12)
FRS_WORDS = (4, 6, 6)
FRS_FIRST = (0, 4, 10)
FRS_BINS = (256, 4096, 4096)
FRS_HOFF = (0, 256, 4352)
FRS_HB = 8448                                                     # HHF histogram ints per row
FRS_SW = 17                                                       # shared-memory word stride of a staged tile (bank-conflict-free)
FRS_PW = 257                                                      # per-warp private level-0 histogram stride (ints)
FRS_HSM = WARP * FRS_PW                                           # shared histogram ints (>= FRS_BINS[1])
EVEN = 0x55555555


class TopKRSFused(TopKRSBase):
    """One launch for the whole selection at capacity > 16384 (see the section comment above)."""
    THREADS = 1024
    TPB = 512                                                     # tiles per block of a long row (8192 tokens)
    LX_CAP = 512                                                  # lean_exact: the cut bin's keys ranked exactly up to this many

    def __init__(self, M: int, cap: int, topk: int, short_radix: bool = False, contig: bool = False,
                 keys_fmt: bool = False, topk_w: int = 0, forced_elsewhere: bool = False, long_min: int = 16384,
                 short_look: bool = False, cluster: int = 0, pass_hist: bool = False, ph_form: int = 2, short_keys: bool = False,
                 hist0: bool = False, vrank: int = -1, vworld: int = 8, lean: bool = False, merge=None, push_slot: int = 0,
                 lean_exact: bool = False, short_lean: bool = False):
        super().__init__(M, cap, topk)
        self.short_lean = bool(short_lean)
        self.lean_exact = bool(lean_exact)
        self.push_slot = int(push_slot)
        self.merge = merge
        assert merge is None or (merge.M == M and merge.THREADS == self.THREADS and merge.candk == topk and merge.cap == cap
                                 and not merge.pdl and vrank >= 0), 'merge: a non-PDL CandMerge of this (M, topk, cap) on the sliced select'
        self.vrank, self.vworld = int(vrank), int(vworld)
        self.lean = bool(lean)
        assert not self.lean or (keys_fmt and pass_hist and (self.vrank >= 0 or lean_exact) and RS_SUMPOLL == 2 and int(ph_form) != 3), \
            'lean: the sliced sumpoll keys path (keys_fmt, pass_hist, vrank) or lean_exact'
        assert not (lean_exact and push_slot), 'lean_exact is the contiguous plan, push_slot the sliced one'
        self.hist0 = bool(hist0)
        assert not self.hist0 or (keys_fmt and pass_hist and not short_keys and not topk_w and int(short_radix) == 0 and not short_look), \
            'hist0: pass_hist + keys_fmt, TopK3 short rows only'
        self.short_keys = bool(short_keys)
        assert not self.short_keys or (keys_fmt and pass_hist)
        self.ph_form = int(ph_form)
        self.one_per_sm = self.ph_form == 5
        self.reg_budget = self.ph_form in (2, 6)                  # 6 = the form that found it; 2 ships it
        self.pass_hist = bool(pass_hist)
        assert not self.pass_hist or (int(long_min) == 16384), 'pass_hist: the pass builds histograms for rows of >= 16384 tokens'
        self.forced_elsewhere = bool(forced_elsewhere)
        self.short_w = TopK3W(M, cap, topk, topk_w, self.THREADS) if topk_w else None
        self.long_min = int(long_min)
        self.cluster = int(cluster)
        assert self.long_min <= 16384 and self.long_min >= self.TPB * 16 // 8, 'long_min: TopK3 must still fit its rows'
        # keys_fmt (build.TUNE['keys_fmt']): the long rows' scores arrive as row-major 32-bit keys (IndexScoresT5Q
        # keys_fmt) -- the radix path reads eight keys per thread directly (select_k), no plane-word digit extraction
        self.keys_fmt = bool(keys_fmt)
        assert cap > 16384 and topk % self.THREADS == 0
        self.NB = (self.tiles + self.TPB - 1) // self.TPB          # blocks per row (the last may be partial)
        assert self.cluster in (0, 16) and (not self.cluster or self.NB == 16), 'cluster selector needs the 16-CTA 128K row'
        assert self.NB <= 256 and self.M * self.NB <= 148, 'the row barrier needs every live block resident (148 SMs, 1 block each)'
        assert self.NB <= WARP, 'RS_SUMPOLL: warp 0 polls one block-count pair per lane'
        self.short_radix = int(short_radix)
        # contig (build.TUNE['frs_contig']): the long path owns its tiles CONTIGUOUSLY for every phase and classifies the
        # tokens against the cut incrementally, level by level (select_c) -- one staging, no separate count pass
        self.contig = bool(contig)
        self.short = TopK3PrefixZero(M, cap, topk, look=bool(short_look), hist0=self.hist0)
        self.short4 = TopK4Prefix(M, cap, topk)
        self.short_m = TopK3M(M, 16384, topk, block=512 if self.short_radix == 3 else 256, stride_cap=cap)
        assert self.short.BLOCK == self.THREADS and self.short.tiles == self.tiles == self.short4.tiles
        self.HIST_OFF = 0                                         # HHF layout (ints)
        self.SYNC_OFF = M * FRS_HB
        self.BC_OFF = self.SYNC_OFF + M * 32
        self.TOTAL = self.BC_OFF + M * self.NB * 2

    @cute.jit
    def __call__(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, HHF: cute.Tensor, KV: cute.Tensor, stream):
        if cutlass.const_expr(self.cluster):
            self.kernel(P, pos, sel, HHF, KV).launch(
                grid=[self.M * self.NB, 1, 1], block=[self.THREADS, 1, 1],
                cluster=[self.cluster, 1, 1], stream=stream, use_pdl=PDL and PDL_TOPK)
        else:
            self.kernel(P, pos, sel, HHF, KV).launch(
                grid=[self.M * self.NB, 1, 1], block=[self.THREADS, 1, 1],
                stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.jit
    def call_push(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, HHF: cute.Tensor, KV: cute.Tensor,
                  mcaddr: cute.Tensor, stream):
        """push_slot form: mcaddr Int64 [1] = the candidate buffer's multicast byte address."""
        assert self.push_slot > 0 and self.merge is None and not self.cluster and self.lean
        self.kernel_push(P, pos, sel, HHF, KV, mcaddr).launch(
            grid=[self.M * self.NB, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel_push(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, HHF: cute.Tensor, KV: cute.Tensor, mcaddr: cute.Tensor):
        self._main(P, pos, sel, HHF, KV, None, None, mcaddr, None, None)

    @cute.jit
    def _cand_word(self, P: cute.Tensor, sel: cute.Tensor, m: Int32, e: Int32):
        """push_slot: the (real position, key) words of row m's emitted entry e (virtual token -> real, key 0 -> 1)."""
        v = sel[m * self.topk + e]
        W = self.vworld
        real = ((v >> 6) * Int32(W) + Int32(self.vrank)) * 64 + (v & 63) if v >= 0 else Int32(-1)
        kw = P[m * self.cap + (v if v >= 0 else Int32(0))] if v >= 0 else Int32(1)
        kw = kw if kw != 0 else Int32(1)
        return real, kw

    @cute.jit
    def _push_range(self, P: cute.Tensor, sel: cute.Tensor, mc: cutlass.Int64, m: Int32, a0: Int32, a1: Int32, tid: Int32):
        """push_slot: entries [a0, a1) of row m (this block's stores): full pairs as 16-byte multimem.st, odd ends as 8-byte ones."""
        TH = cutlass.const_expr(self.THREADS)
        base = Int32(self.vrank * self.push_slot) + m * Int32(self.topk * 2)
        c_lo = (a0 + 1) >> 1
        c_hi = a1 >> 1
        c = c_lo + tid
        while c < c_hi:
            r0, k0 = self._cand_word(P, sel, m, 2 * c)
            r1, k1 = self._cand_word(P, sel, m, 2 * c + 1)
            addr = mc + (base + 4 * c).to(cutlass.Int64) * cutlass.Int64(4)
            cute.arch.inline_ptx("multimem.st.relaxed.sys.global.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                                 read_only_args=[addr, r0, k0, r1, k1])
            c = c + TH
        if a1 > a0:
            if ((a0 & 1) == 1) & (tid == 0):
                r0, k0 = self._cand_word(P, sel, m, a0)
                addr = mc + (base + 2 * a0).to(cutlass.Int64) * cutlass.Int64(4)
                cute.arch.inline_ptx("multimem.st.relaxed.sys.global.v2.f32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, r0, k0])
            if ((a1 & 1) == 1) & (tid == 1) & (a1 - 1 >= ((a0 + 1) >> 1) * 2):
                r0, k0 = self._cand_word(P, sel, m, a1 - 1)
                addr = mc + (base + 2 * (a1 - 1)).to(cutlass.Int64) * cutlass.Int64(4)
                cute.arch.inline_ptx("multimem.st.relaxed.sys.global.v2.f32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, r0, k0])

    @cute.jit
    def call_fused(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, HHF: cute.Tensor, KV: cute.Tensor,
                   slots: cute.Tensor, sel_out: cute.Tensor, mcaddr: cute.Tensor, stamps: cute.Tensor, epoch: cute.Tensor, stream):
        """merge form: slots Int32 = this rank's candidate buffer, sel_out Int32 [M * 2048] the merged selection, mcaddr Int64 [1] =
        the buffer's multicast byte address, stamps Int64 (the merge's diagnostic stamps or a dummy), epoch Int32 [MAXR] the
        rows' call-parity words (CandMerge tagged)."""
        assert self.merge is not None and not self.cluster
        self.kernel_fused(P, pos, sel, HHF, KV, slots, sel_out, mcaddr, stamps, epoch).launch(
            grid=[self.M * self.NB, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel_fused(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, HHF: cute.Tensor, KV: cute.Tensor,
                     slots: cute.Tensor, sel_out: cute.Tensor, mcaddr: cute.Tensor, stamps: cute.Tensor, epoch: cute.Tensor):
        self._main(P, pos, sel, HHF, KV, slots, sel_out, mcaddr, stamps, epoch)

    @cute.kernel
    def kernel(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, HHF: cute.Tensor, KV: cute.Tensor):
        self._main(P, pos, sel, HHF, KV, None, None, None, None, None)

    @cute.jit
    def _main(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, HHF: cute.Tensor, KV: cute.Tensor,
              slots, sel_out, mcaddr, stamps, epoch):
        bidx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        m = bidx // self.NB
        blk = bidx - m * self.NB
        preal = pos[m].to(Int32)                                  # the row's real position (the fused merge's forced test)
        px = preal                                                # the graph input, before the wait
        if cutlass.const_expr(self.vrank >= 0):
            px = virt_pos(px, self.vrank, self.vworld)            # the rank's virtual prefix position (sliced select)
        nlive = px // (self.TPB * 16) + 1                         # blocks of this row with a live token
        if px < self.long_min:
            nlive = Int32(1)                                      # a short row: block 0 alone
        if blk >= nlive:
            # In the cluster form every CTA of a long row must reach each cluster barrier;
            # only short rows may leave their unused CTAs before the PDL wait.
            if cutlass.const_expr(not self.cluster) or px < self.long_min:
                cute.arch.inline_ptx("exit;")                     # dead block: exits before the wait (counts as triggered)
        pdl_start()
        smem = cutlass.utils.SmemAllocator()
        sbuf = smem.allocate_tensor(Int32, cute.make_layout((self.THREADS * FRS_SW,)), byte_alignment=16)
        hist = smem.allocate_tensor(Int32, cute.make_layout((FRS_HSM,)), byte_alignment=16)
        st = smem.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
        own = smem.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=8)
        bufs = [smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8) for _ in range(9)]
        if cutlass.const_expr(self.merge is not None):
            mhist = smem.allocate_tensor(Int32, cute.make_layout((self.merge.HIST_INTS,)), byte_alignment=16)   # the merge's radix bins
        if cutlass.const_expr(self.one_per_sm):
            pad = smem.allocate_tensor(Int32, cute.make_layout((3072,)), byte_alignment=16)   # +12 KB: 106 -> 118 KB, one block per SM
            if tid == 0:
                pad[0] = 0
        if px + 1 <= self.topk:
            # forced row: every token is selected, in token order -- TopK3's round-0 early exit, without the plane read
            # (forced_elsewhere: already written by the index / kc / mla launch; this block waited above and leaves)
            if cutlass.const_expr(not self.forced_elsewhere):
                for j in cutlass.range_constexpr(self.topk // self.THREADS):
                    slot = tid + j * self.THREADS
                    sel[m * self.topk + slot] = slot if slot <= px else Int32(-1)
        elif px < self.long_min:
            if cutlass.const_expr(self.short_keys and self.short_lean):
                self.short_lean_body(P, sel, HHF, hist, st, bufs, sbuf, m, px)   # level 0 from the pass, one 12-bit level, ranked bin
            elif cutlass.const_expr(self.short_keys):
                self.short_keys_body(P, sel, HHF, hist, st, bufs, m, px)
            elif cutlass.const_expr(self.short_w is not None):
                if px < self.short_w.MAXP:
                    self.short_w.body_m(P, pos, sel, m)
                else:
                    self.short_body(P, pos, sel, HHF, sbuf, hist, st, own, bufs, m, px)
            else:
                self.short_body(P, pos, sel, HHF, sbuf, hist, st, own, bufs, m, px)
        else:
            if cutlass.const_expr(self.keys_fmt):
                if cutlass.const_expr(self.pass_hist and RS_SUMPOLL and self.ph_form != 3):
                    if cutlass.const_expr(self.reg_budget):
                        if m > Int32(1 << 20):                    # never (m < M), not foldable (the grid size is not known to the kernel)
                            self.select_c(P, sel, HHF, sbuf, hist, st, own, bufs, m, blk, px, nlive, KV)
                    if cutlass.const_expr(self.lean):
                        if cutlass.const_expr(self.push_slot > 0):
                            self.select_lean(P, sel, HHF, hist, st, bufs, m, blk, px, nlive, mcaddr[0])   # + the range push
                        else:
                            self.select_lean(P, sel, HHF, hist, st, bufs, m, blk, px, nlive)
                    else:
                        self.select_k2(P, sel, HHF, hist, st, own, bufs, m, blk, px, nlive)   # pass_hist: level 0 from the pass, sumpoll
                else:
                    self.select_k(P, sel, HHF, hist, st, own, bufs, m, blk, px, nlive)
            elif cutlass.const_expr(self.contig):
                self.select_c(P, sel, HHF, sbuf, hist, st, own, bufs, m, blk, px, nlive, KV)
            else:
                self.select(P, sel, HHF, sbuf, hist, st, own, bufs, m, blk, px, nlive, 8, False)
        if cutlass.const_expr(self.merge is not None):
            # the fused merge: the row's blocks count their completion (release: this block's sel stores are issued before the
            # barrier below); the last one (acquire) merges the row. nlive is 1 for forced / short rows (block 0 alone).
            cute.arch.barrier()
            if tid == 0:
                st[6] = cute.arch.atomic_add(HHF.iterator + (self.SYNC_OFF + m * 32 + 2), Int32(1), sem="acq_rel", scope="gpu")
            cute.arch.barrier()
            if st[6] == nlive - 1:                                # block-uniform
                cute.arch.fence_acq_rel_gpu()
                lane = cute.arch.lane_idx()
                warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
                self.merge.body(tid, m, lane, warp, preal, mhist, st, bufs[0], bufs[1], sel.iterator, P.iterator, slots.iterator,
                                mcaddr[0], sel_out.iterator, stamps.iterator, epoch.iterator, KV.iterator)

    SL_CAP = 128                                                  # short_lean: the cut bin's keys ranked directly up to this many

    @cute.jit
    def short_lean_body(self, P: cute.Tensor, sel: cute.Tensor, HHF: cute.Tensor, hist: cute.Tensor, st: cute.Tensor, bufs,
                        sbuf: cute.Tensor, m: Int32, px: Int32):
        """short_lean (see __init__): the short binding row's exact select, levels 0 (the pass) + one 12-bit level + a direct rank."""
        tid, _, _ = cute.arch.thread_idx()
        U = cutlass.Uint32
        KPT = 16
        TH = cutlass.const_expr(self.THREADS)
        t0 = tid * KPT
        nv = px + 1 - t0
        nv = Int32(0) if nv < 0 else (Int32(KPT) if nv > KPT else nv)
        keff = (px + 1) if (px + 1) < self.topk else Int32(self.topk)
        _rs_push('stage')
        kr = cute.make_rmem_tensor((KPT,), Int32)
        src = cute.make_tensor((P.iterator + (m * self.cap + t0)).align(16), cute.make_layout((KPT,)))
        cute.autovec_copy(src, kr)
        vm = (Int32(1) << nv) - 1
        if tid < 256:
            hist[tid] = HHF[self.HIST_OFF + m * FRS_HB + tid]
        cute.arch.barrier()
        _rs_pop()
        _rs_push('dec')
        _ss_decide(hist, Int32(0), st, 0, keff)                   # st[0] = the cut's top byte, st[1] = the need inside it
        b0 = st[0].bitcast(U)
        need0 = st[1]
        _rs_pop()
        # ---- level 1: 12 bits (key bits 23..12) of the keys in the top-byte cut bin, 4096 bins
        _rs_push('h')
        for i in cutlass.range_constexpr(4096 // TH):
            hist[tid + i * TH] = 0
        if tid == 0:
            st[6] = 0                                             # the cut bin's append counter
        cute.arch.barrier()
        for j in cutlass.range_constexpr(KPT):
            k = kr[j].bitcast(U)
            ok = (((vm >> j) & 1) == 1) & ((k >> U(24)) == b0)
            if ok:
                cute.arch.atomic_add(hist.iterator + ((k >> U(12)) & U(0xFFF)).bitcast(Int32), Int32(1), sem="relaxed", scope="cta")
        cute.arch.barrier()
        _rs_pop()
        _rs_push('dec')
        PER = cutlass.const_expr(4096 // TH)
        cnt = []
        s_ = Int32(0)
        for i in cutlass.range_constexpr(PER):
            v = hist[4095 - tid * PER - i]
            cnt.append(v)
            s_ = s_ + v
        above = _block_prefix(s_, bufs[0])
        if (above < need0) & (above + s_ >= need0):
            run = above
            found = Int32(0)
            dsel = Int32(0)
            nsel = Int32(0)
            csel = Int32(0)
            for i in cutlass.range_constexpr(PER):
                bb = 4095 - tid * PER - i
                hit = (found == 0) & (run + cnt[i] >= need0)
                dsel = bb if hit else dsel
                nsel = (need0 - run) if hit else nsel
                csel = cnt[i] if hit else csel
                found = Int32(1) if hit else found
                run = run + cnt[i]
            st[2] = dsel
            st[3] = nsel
            st[4] = csel
        cute.arch.barrier()
        pc = (b0 << U(12)) | st[2].bitcast(U)                     # the 20-bit cut bin
        need1 = st[3]                                             # keys still to take from the bin
        E = st[4]                                                 # keys in the bin (>= need1)
        _rs_pop()
        if E <= Int32(self.SL_CAP):                               # block-uniform
            _rs_push('emit')
            ga = U(0)
            ea = U(0)
            for j in cutlass.range_constexpr(KPT):
                hi = kr[j].bitcast(U) >> U(12)
                live = ((vm >> j) & 1) == 1
                ga = ga | (U(1 << j) if (live & (hi > pc)) else U(0))
                ea = ea | (U(1 << j) if (live & (hi == pc)) else U(0))
            na = cute.arch.popc(ga).to(Int32)
            out = m * self.topk + _block_prefix(na, bufs[1])      # slots [0, keff - need1): every key above the bin
            for j in cutlass.range_constexpr(KPT):
                gbit = ((ga >> U(j)) & U(1)).bitcast(Int32)
                ebit = ((ea >> U(j)) & U(1)).bitcast(Int32)
                if gbit == 1:
                    sel[out] = t0 + j
                    out = out + 1
                if ebit == 1:
                    slot = cute.arch.atomic_add(st.iterator + 6, Int32(1), sem="relaxed", scope="cta")
                    sbuf[slot] = kr[j]
                    sbuf[self.SL_CAP + slot] = t0 + j
            for j in cutlass.range_constexpr(self.topk // TH):    # the -1 tail (none for a binding row)
                sl2 = tid + j * TH
                if sl2 >= keff:
                    sel[m * self.topk + sl2] = Int32(-1)
            cute.arch.barrier()
            # the bin's E keys: rank by (key desc, token asc); the need1 best take slots [keff - need1, keff)
            if tid < E:
                ki = sbuf[tid].bitcast(U)
                ti = sbuf[self.SL_CAP + tid]
                r = Int32(0)
                q = Int32(0)
                while q < E:
                    kq = sbuf[q].bitcast(U)
                    tq = sbuf[self.SL_CAP + q]
                    r = r + (Int32(1) if ((kq > ki) | ((kq == ki) & (tq < ti))) else Int32(0))
                    q = q + 1
                if r < need1:
                    sel[m * self.topk + (keff - need1) + r] = ti
            _rs_pop()
        else:
            self.short_keys_body(P, sel, HHF, hist, st, bufs, m, px)

    @cute.jit
    def short_keys_body(self, P: cute.Tensor, sel: cute.Tensor, HHF: cute.Tensor, hist: cute.Tensor, st: cute.Tensor, bufs,
                        m: Int32, px: Int32):
        """short_keys: the short binding row's exact select over 16 keys per thread, level 0 from the pass (see __init__)."""
        tid, _, _ = cute.arch.thread_idx()
        U = cutlass.Uint32
        KPT = 16
        t0 = tid * KPT
        nv = px + 1 - t0
        nv = Int32(0) if nv < 0 else (Int32(KPT) if nv > KPT else nv)
        keff = (px + 1) if (px + 1) < self.topk else Int32(self.topk)
        _rs_push('stage')
        kr = cute.make_rmem_tensor((KPT,), Int32)
        src = cute.make_tensor((P.iterator + (m * self.cap + t0)).align(16), cute.make_layout((KPT,)))
        cute.autovec_copy(src, kr)
        vm = (Int32(1) << nv) - 1
        # level 0: the pass's 256-bin histogram of this row (complete: the pass finished before this grid's PDL wait returned)
        if tid < 256:
            hist[tid] = HHF[self.HIST_OFF + m * FRS_HB + tid]
        cute.arch.barrier()
        _rs_pop()
        _rs_push('dec')
        _ss_decide(hist, Int32(0), st, 0, keff)                   # st[0] = the cut's top byte, st[1] = the need inside it; buffer 1 zeroed
        prefix = st[0].bitcast(U)
        nd = st[1]
        _rs_pop()
        for L in cutlass.range_constexpr(1, 4):
            hb = Int32(L & 1)
            _rs_push('h')
            for j in cutlass.range_constexpr(KPT):
                k = kr[j].bitcast(U)
                ok = (((vm >> j) & 1) == 1) & ((k >> U(32 - 8 * L)) == prefix)
                if ok:
                    dig = ((k >> U(24 - 8 * L)) & U(0xFF)).bitcast(Int32)
                    cute.arch.atomic_add(hist.iterator + (hb * 256 + dig), Int32(1), sem="relaxed", scope="cta")
            cute.arch.barrier()
            _rs_pop()
            _rs_push('dec')
            _ss_decide(hist, hb, st, L, nd)
            prefix = (prefix << U(8)) | st[2 * L].bitcast(U)
            nd = st[2 * L + 1]
            _rs_pop()
        _rs_push('emit')
        gt, eq = _ss_flags(kr, vm, KPT, prefix)
        _ss_emit(gt, eq, KPT, nd, Int32(0), Int32(0), sel, m * self.topk, t0, kr, True, bufs[0], bufs[1])
        for j in cutlass.range_constexpr(self.topk // self.THREADS):    # the -1 tail (none for a binding row)
            slot = tid + j * self.THREADS
            if slot >= keff:
                sel[m * self.topk + slot] = Int32(-1)
        _rs_pop()

    @cute.jit
    def short_body(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, HHF: cute.Tensor, sbuf: cute.Tensor,
                   hist: cute.Tensor, st: cute.Tensor, own: cute.Tensor, bufs, m: Int32, px: Int32):
        """The short row's select (positions[m] < 16384, not forced), by the variant `short_radix` names."""
        tid, _, _ = cute.arch.thread_idx()
        if cutlass.const_expr(self.short_radix == 1):
            self.select(P, sel, HHF, sbuf, hist, st, own, bufs, m, Int32(0), px, Int32(1), 16, True)
        elif cutlass.const_expr(self.short_radix == 2):
            self.short4.body_m(P, pos, sel, m)                    # one block: TopK3's select with 4-bit rounds
        elif cutlass.const_expr(self.short_radix in (3, 4)):
            if tid >= self.short_m.BLOCK:
                cute.arch.inline_ptx("exit;")                     # exited warps do not count in the body's barriers
            self.short_m.body(P, pos, sel, m)                     # TopK3M: 2 / 4 tiles per thread over the first 1024 tiles
        elif cutlass.const_expr(self.hist0):
            self.short.body_m(P, pos, sel, m, HHF)
        else:
            self.short.body_m(P, pos, sel, m)                     # one block: TopK3PrefixZero's select, verbatim

    @cute.jit
    def select_k(self, P: cute.Tensor, sel: cute.Tensor, HHF: cute.Tensor, hist: cute.Tensor,
                 st: cute.Tensor, own: cute.Tensor, bufs, m: Int32, blk: Int32, p: Int32, nlive: Int32):
        """select_c over row-major KEYS (keys_fmt): thread (tile ti, half q) holds its eight consecutive tokens' 32-bit
        keys in registers (two 16-byte loads); a level's digit is a shift-and-mask of the key, its prefix test one
        compare, the final classification an unsigned compare against the 32-bit cut. Same levels (8 / 12 / 12), same
        crossing rule, same tie rule and token-order emission as select / select_c: the selection is identical."""
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        U = cutlass.Uint32
        TPT = 8
        q = tid & 1
        ti = tid >> 1
        keff = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        ctr = HHF.iterator + (self.SYNC_OFF + m * 32)
        hrow = HHF.iterator + (self.HIST_OFF + m * FRS_HB)
        tc = blk * (self.THREADS // 2) + ti
        cl = tc < self.tiles
        t0 = tc * 16 + q * TPT
        nv = p + 1 - t0
        nv = Int32(0) if nv < 0 else (Int32(TPT) if nv > TPT else nv)
        _rs_push('stage')
        kr = cute.make_rmem_tensor((TPT,), Int32)
        src = cute.make_tensor((P.iterator + (m * self.tiles * 16 + (t0 if cl else Int32(0)))).align(16),
                               cute.make_layout((TPT,)))
        cute.autovec_copy(src, kr)
        keys = []
        for j in cutlass.range_constexpr(TPT):
            keys.append(kr[j].bitcast(U))
        _rs_pop()
        need = keff
        pc = U(0)
        for L in cutlass.range_constexpr(3):
            B = FRS_BINS[L]
            PER = max(1, B // self.THREADS)
            cnt = []
            mine = tid * PER < B
            if cutlass.const_expr(L > 0 or not self.pass_hist):   # pass_hist: level 0's histogram arrived complete from the pass
                _rs_push('h')
                if cutlass.const_expr(L == 0):
                    if cutlass.const_expr(RS_L0_WARPZERO):
                        for i in cutlass.range_constexpr((FRS_PW + WARP - 1) // WARP):
                            idx = warp * FRS_PW + cute.arch.lane_idx() + i * WARP
                            if idx < FRS_HSM:
                                hist[idx] = 0
                    else:
                        for i in cutlass.range_constexpr((FRS_HSM + self.THREADS - 1) // self.THREADS):
                            idx = tid + i * self.THREADS
                            if idx < FRS_HSM:
                                hist[idx] = 0
                else:
                    for i in cutlass.range_constexpr(B // self.THREADS):
                        hist[tid + i * self.THREADS] = 0
                if cutlass.const_expr(RS_L0_WARPZERO and L == 0):
                    cute.arch.sync_warp()
                else:
                    cute.arch.barrier()
                hbase = warp * FRS_PW if L == 0 else Int32(0)
                for j in cutlass.range_constexpr(TPT):
                    k = keys[j]
                    if cutlass.const_expr(L == 0):
                        dig = k >> U(24)
                        ok = j < nv
                    elif cutlass.const_expr(L == 1):
                        dig = (k >> U(12)) & U(0xFFF)
                        ok = (j < nv) & ((k >> U(24)) == pc)
                    else:
                        dig = k & U(0xFFF)
                        ok = (j < nv) & ((k >> U(12)) == pc)
                    if ok:
                        cute.arch.atomic_add(hist.iterator + (hbase + dig.bitcast(Int32)), Int32(1), sem="relaxed", scope="cta")
                cute.arch.barrier()
                _rs_pop()
                _rs_push('flush')
                if cutlass.const_expr(L == 0):
                    tot = Int32(0)
                    if mine:
                        for ww in cutlass.range_constexpr(WARP):
                            tot = tot + hist[ww * FRS_PW + (B - 1 - tid)]
                        if tot != 0:
                            cute.arch.red(hrow + (FRS_HOFF[L] + B - 1 - tid), tot, op="add", dtype=Int32,
                                          sem="relaxed", scope="gpu")
                else:
                    for i in cutlass.range_constexpr(PER):
                        v = hist[tid + i * self.THREADS]
                        if v != 0:
                            cute.arch.red(hrow + (FRS_HOFF[L] + tid + i * self.THREADS), v, op="add", dtype=Int32,
                                          sem="relaxed", scope="gpu")
                _rs_pop()
            if cutlass.const_expr(L > 0 or not self.pass_hist):
                _rs_push('bar')
                row_barrier(ctr, Int32(L + (0 if self.pass_hist else 1)) * nlive)
                _rs_pop()
            _rs_push('dec')
            for i in cutlass.range_constexpr(PER):
                v = Int32(0)
                if mine:
                    v = cute.arch.load(hrow + (FRS_HOFF[L] + B - 1 - tid * PER - i), Int32, sem="relaxed", scope="gpu")
                cnt.append(v)
            s_ = Int32(0)
            for i in cutlass.range_constexpr(PER):
                s_ = s_ + cnt[i]
            above = _block_prefix(s_, bufs[L])
            if mine & (above < need) & (above + s_ >= need):
                run = above
                found = Int32(0)
                dsel = Int32(0)
                nsel = Int32(0)
                for i in cutlass.range_constexpr(PER):
                    bb = B - 1 - tid * PER - i
                    hit = (found == 0) & (run + cnt[i] >= need)
                    dsel = bb if hit else dsel
                    nsel = (need - run) if hit else nsel
                    found = Int32(1) if hit else found
                    run = run + cnt[i]
                st[2 * L] = dsel
                st[2 * L + 1] = nsel
            cute.arch.barrier()
            pc = (pc << U(FRS_BITS[L])) | st[2 * L].bitcast(U)
            need = st[2 * L + 1]
            _rs_pop()
        cut = pc
        need_eq = need
        _rs_push('count')
        gt = U(0)
        eq = U(0)
        for j in cutlass.range_constexpr(TPT):
            k = keys[j]
            g = (j < nv) & (k > cut)
            e = (j < nv) & (k == cut)
            gt = gt | (U(1 << j) if g else U(0))
            eq = eq | (U(1 << j) if e else U(0))
        ngt = cute.arch.popc(gt).to(Int32)
        neq_ = cute.arch.popc(eq).to(Int32)
        pg = _block_prefix(ngt, bufs[3])
        pe = _block_prefix(neq_, bufs[4])
        if tid == self.THREADS - 1:
            HHF[self.BC_OFF + (m * self.NB + blk) * 2 + 0] = pg + ngt
            HHF[self.BC_OFF + (m * self.NB + blk) * 2 + 1] = pe + neq_
        _rs_pop()
        _rs_push('bar')
        row_barrier(ctr, Int32(3 if self.pass_hist else 4) * nlive)
        _rs_pop()
        _rs_push('emit')
        g0 = Int32(0)
        e0 = Int32(0)
        if tid < nlive:
            g0 = cute.arch.load(HHF.iterator + (self.BC_OFF + (m * self.NB + tid) * 2), Int32, sem="relaxed", scope="gpu")
            e0 = cute.arch.load(HHF.iterator + (self.BC_OFF + (m * self.NB + tid) * 2 + 1), Int32, sem="relaxed", scope="gpu")
        eqb_t = _block_prefix(e0, bufs[5])
        take_t = need_eq - eqb_t
        take_t = Int32(0) if take_t < 0 else take_t
        take_t = e0 if take_t > e0 else take_t
        off_t = _block_prefix(g0 + take_t, bufs[6])
        if tid == blk:
            own[0] = off_t
            own[1] = eqb_t
        cute.arch.barrier()
        out0 = own[0]
        eqbase0 = own[1]
        if blk == 0:
            for j in cutlass.range_constexpr(self.topk // self.THREADS):
                slot = tid + j * self.THREADS
                if slot >= keff:
                    sel[m * self.topk + slot] = Int32(-1)
        eqbase = eqbase0 + pe
        take = need_eq - eqbase
        take = Int32(0) if take < 0 else take
        take = neq_ if take > neq_ else take
        out = out0 + _block_prefix(ngt + take, bufs[7])
        taken = Int32(0)
        for j in cutlass.range_constexpr(TPT):
            gbit = ((gt >> U(j)) & U(1)).bitcast(Int32)
            ebit = ((eq >> U(j)) & U(1)).bitcast(Int32)
            e_take = (ebit == 1) & (taken < take)
            if (gbit == 1) | e_take:
                sel[m * self.topk + out] = t0 + j
                out = out + 1
            taken = taken + (Int32(1) if e_take else Int32(0))
        _rs_pop()

    @cute.jit
    def select_lean(self, P: cute.Tensor, sel: cute.Tensor, HHF: cute.Tensor, hist: cute.Tensor,
                    st: cute.Tensor, bufs, m: Int32, blk: Int32, p: Int32, nlive: Int32, mc=None):
        tid, _, _ = cute.arch.thread_idx()
        U = cutlass.Uint32
        TPT = 8
        q = tid & 1
        ti = tid >> 1
        keff = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        hrow = HHF.iterator + (self.HIST_OFF + m * FRS_HB)
        tc = blk * (self.THREADS // 2) + ti
        cl = tc < self.tiles
        t0 = tc * 16 + q * TPT
        nv = p + 1 - t0
        nv = Int32(0) if nv < 0 else (Int32(TPT) if nv > TPT else nv)
        _rs_push('stage')
        kr = cute.make_rmem_tensor((TPT,), Int32)
        src = cute.make_tensor((P.iterator + (m * self.tiles * 16 + (t0 if cl else Int32(0)))).align(16),
                               cute.make_layout((TPT,)))
        cute.autovec_copy(src, kr)
        keys = []
        for j in cutlass.range_constexpr(TPT):
            keys.append(kr[j].bitcast(U))
        _rs_pop()
        need = keff
        pc = U(0)
        expect = p + 1                                            # the level-0 histogram's total: the row's valid tokens
        for L in cutlass.range_constexpr(2):
            B = FRS_BINS[L]
            PER = max(1, B // self.THREADS)
            mine = tid * PER < B
            if cutlass.const_expr(L > 0):                        # level 0's histogram arrived complete from the pass
                _rs_push('h')
                for i in cutlass.range_constexpr(B // self.THREADS):
                    hist[tid + i * self.THREADS] = 0
                cute.arch.barrier()
                for j in cutlass.range_constexpr(TPT):
                    k = keys[j]
                    dig = (k >> U(12)) & U(0xFFF)
                    ok = (j < nv) & ((k >> U(24)) == pc)
                    if ok:
                        cute.arch.atomic_add(hist.iterator + dig.bitcast(Int32), Int32(1), sem="relaxed", scope="cta")
                cute.arch.barrier()
                _rs_pop()
                _rs_push('flush')
                for i in cutlass.range_constexpr(PER):
                    v = hist[tid + i * self.THREADS]
                    if v != 0:
                        cute.arch.red(hrow + (FRS_HOFF[L] + tid + i * self.THREADS), v, op="add", dtype=Int32,
                                      sem="relaxed", scope="gpu")
                _rs_pop()
            _rs_push('poll')
            cr = cute.make_rmem_tensor((PER,), Int32)
            above = Int32(0)
            s_ = Int32(0)
            v = Int32(0)
            go = Int32(1)
            while go == 1:
                s_ = Int32(0)
                if cutlass.const_expr(PER == 4):
                    b0, b1, b2, b3 = cute.arch.inline_ptx(
                        LD_V4_GPU, write_only_types=[Int32, Int32, Int32, Int32],
                        read_only_args=[(hrow + (FRS_HOFF[L] + B - 4 - tid * 4)).toint()])
                    cr[0] = b3
                    cr[1] = b2
                    cr[2] = b1
                    cr[3] = b0
                    s_ = b0 + b1 + b2 + b3
                else:
                    for i in cutlass.range_constexpr(PER):
                        v = Int32(0)
                        if mine:
                            v = cute.arch.load(hrow + (FRS_HOFF[L] + B - 1 - tid * PER - i), Int32, sem="relaxed", scope="gpu")
                        cr[i] = v
                        s_ = s_ + v
                above = _block_prefix(s_, bufs[L])
                if tid == self.THREADS - 1:
                    st[7] = above + s_
                cute.arch.barrier()
                go = Int32(0) if st[7] == expect else Int32(1)
            cnt = []
            for i in cutlass.range_constexpr(PER):
                cnt.append(cr[i])
            s_ = Int32(0)
            for i in cutlass.range_constexpr(PER):
                s_ = s_ + cnt[i]
            _rs_pop()
            _rs_push('dec')
            if mine & (above < need) & (above + s_ >= need):
                run = above
                found = Int32(0)
                dsel = Int32(0)
                nsel = Int32(0)
                csel = Int32(0)
                for i in cutlass.range_constexpr(PER):
                    bb = B - 1 - tid * PER - i
                    hit = (found == 0) & (run + cnt[i] >= need)
                    dsel = bb if hit else dsel
                    nsel = (need - run) if hit else nsel
                    csel = cnt[i] if hit else csel
                    found = Int32(1) if hit else found
                    run = run + cnt[i]
                st[2 * L] = dsel
                st[2 * L + 1] = nsel
                st[6] = csel
            cute.arch.barrier()
            pc = (pc << U(FRS_BITS[L])) | st[2 * L].bitcast(U)
            need = st[2 * L + 1]
            expect = st[6]                                        # the cut bin's count (>= need)
            _rs_pop()
        # ---- emission: the keys above the 20-bit cut bin (all of them: keff - need in the row) and `need` keys of the bin
        _rs_push('emit')
        ga = U(0)
        ea = U(0)
        for j in cutlass.range_constexpr(TPT):
            hi = keys[j] >> U(12)
            g = (j < nv) & (hi > pc)
            e = (j < nv) & (hi == pc)
            ga = ga | (U(1 << j) if g else U(0))
            ea = ea | (U(1 << j) if e else U(0))
        na = cute.arch.popc(ga).to(Int32)
        ne = cute.arch.popc(ea).to(Int32)
        packed = _block_prefix(na + (ne << 16), bufs[3])         # both counts <= 8192 per block
        pa = packed & Int32(0xFFFF)
        pe = packed >> 16
        if tid == self.THREADS - 1:
            st[7] = packed + na + (ne << 16)                     # the block's totals
        cute.arch.barrier()
        tot = st[7]
        if tid == 0:
            st[4] = cute.arch.atomic_add(HHF.iterator + (self.SYNC_OFF + m * 32), tot & Int32(0xFFFF), sem="relaxed", scope="gpu")
            st[5] = cute.arch.atomic_add(HHF.iterator + (self.SYNC_OFF + m * 32 + 1), tot >> 16, sem="relaxed", scope="gpu")
        cute.arch.barrier()
        out_a = st[4] + pa                                       # this thread's first above-slot: [0, keff - need)
        out_e = (keff - need) + st[5] + pe                       # this thread's first bin-slot: [keff - need, keff), the first `need` claims win
        lx = False
        if cutlass.const_expr(self.lean_exact):
            lx = expect <= Int32(self.LX_CAP)                    # row-uniform: the bin's keys are collected and ranked exactly
        crow = HHF.iterator + (self.HIST_OFF + m * FRS_HB + FRS_HOFF[2])   # lean_exact: the row's (key, token) area (level-2 region)
        for j in cutlass.range_constexpr(TPT):
            gbit = ((ga >> U(j)) & U(1)).bitcast(Int32)
            ebit = ((ea >> U(j)) & U(1)).bitcast(Int32)
            if gbit == 1:
                sel[m * self.topk + out_a] = t0 + j
                out_a = out_a + 1
            if ebit == 1:
                if lx:
                    ci = out_e - (keff - need)                   # the key's index within the bin: < expect <= LX_CAP
                    cute.arch.store(crow + 2 * ci, keys[j].bitcast(Int32), sem="relaxed", scope="gpu")
                    cute.arch.store(crow + 2 * ci + 1, t0 + j, sem="relaxed", scope="gpu")
                else:
                    if out_e < keff:
                        sel[m * self.topk + out_e] = t0 + j
                out_e = out_e + 1
        _rs_pop()
        if cutlass.const_expr(self.lean_exact):
            if lx:                                               # row-uniform
                _rs_push('lx_rank')
                cute.arch.barrier()                              # every thread's bin stores precede the arrival below
                if tid == 0:
                    st[6] = cute.arch.atomic_add(HHF.iterator + (self.SYNC_OFF + m * 32 + 2), Int32(1), sem="acq_rel", scope="gpu")
                cute.arch.barrier()
                if st[6] == nlive - 1:                           # block-uniform: the row's last block ranks the bin
                    cute.arch.fence_acq_rel_gpu()
                    ki = U(0)
                    ti = Int32(0)
                    if tid < expect:                             # stage the bin's (key, token) pairs in shared memory (hist is free)
                        ki = cute.arch.load(crow + 2 * tid, Int32, sem="relaxed", scope="gpu").bitcast(U)
                        ti = cute.arch.load(crow + 2 * tid + 1, Int32, sem="relaxed", scope="gpu")
                        hist[2 * tid] = ki.bitcast(Int32)
                        hist[2 * tid + 1] = ti
                    cute.arch.barrier()
                    if tid < expect:
                        r = Int32(0)
                        q = Int32(0)
                        while q < expect:
                            kq = hist[2 * q].bitcast(U)
                            tq = hist[2 * q + 1]
                            r = r + (Int32(1) if ((kq > ki) | ((kq == ki) & (tq < ti))) else Int32(0))
                            q = q + 1
                        if r < need:
                            sel[m * self.topk + (keff - need) + r] = ti
                _rs_pop()
        if cutlass.const_expr(mc is not None):
            # push_slot: the block's two output ranges, re-read from its own stores (CTA-visible after the barrier)
            _rs_push('push')
            cute.arch.barrier()
            a0 = st[4]
            a1 = a0 + (tot & Int32(0xFFFF))
            b0 = (keff - need) + st[5]
            b1 = b0 + (tot >> 16)
            b0 = b0 if b0 < keff else keff
            b1 = b1 if b1 < keff else keff
            self._push_range(P, sel, mc, m, a0, a1, tid)
            self._push_range(P, sel, mc, m, b0, b1, tid)
            _rs_pop()

    @cute.jit
    def select_k2(self, P: cute.Tensor, sel: cute.Tensor, HHF: cute.Tensor, hist: cute.Tensor,
                  st: cute.Tensor, own: cute.Tensor, bufs, m: Int32, blk: Int32, p: Int32, nlive: Int32):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        U = cutlass.Uint32
        TPT = 8
        q = tid & 1
        ti = tid >> 1
        keff = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        hrow = HHF.iterator + (self.HIST_OFF + m * FRS_HB)
        tc = blk * (self.THREADS // 2) + ti
        cl = tc < self.tiles
        t0 = tc * 16 + q * TPT
        nv = p + 1 - t0
        nv = Int32(0) if nv < 0 else (Int32(TPT) if nv > TPT else nv)
        _rs_push('stage')
        kr = cute.make_rmem_tensor((TPT,), Int32)
        src = cute.make_tensor((P.iterator + (m * self.tiles * 16 + (t0 if cl else Int32(0)))).align(16),
                               cute.make_layout((TPT,)))
        cute.autovec_copy(src, kr)
        keys = []
        for j in cutlass.range_constexpr(TPT):
            keys.append(kr[j].bitcast(U))
        _rs_pop()
        need = keff
        pc = U(0)
        expect = p + 1                                            # the level-0 histogram's total: the row's valid tokens
        for L in cutlass.range_constexpr(3):
            B = FRS_BINS[L]
            PER = max(1, B // self.THREADS)
            mine = tid * PER < B
            if cutlass.const_expr(L > 0):                        # level 0's histogram arrived complete from the pass
                _rs_push('h')
                for i in cutlass.range_constexpr(B // self.THREADS):
                    hist[tid + i * self.THREADS] = 0
                cute.arch.barrier()
                for j in cutlass.range_constexpr(TPT):
                    k = keys[j]
                    if cutlass.const_expr(L == 1):
                        dig = (k >> U(12)) & U(0xFFF)
                        ok = (j < nv) & ((k >> U(24)) == pc)
                    else:
                        dig = k & U(0xFFF)
                        ok = (j < nv) & ((k >> U(12)) == pc)
                    if ok:
                        cute.arch.atomic_add(hist.iterator + dig.bitcast(Int32), Int32(1), sem="relaxed", scope="cta")
                cute.arch.barrier()
                _rs_pop()
                _rs_push('flush')
                for i in cutlass.range_constexpr(PER):
                    v = hist[tid + i * self.THREADS]
                    if v != 0:
                        cute.arch.red(hrow + (FRS_HOFF[L] + tid + i * self.THREADS), v, op="add", dtype=Int32,
                                      sem="relaxed", scope="gpu")
                _rs_pop()
            # the poll: the row histogram's bins (one 16-byte strong load per thread at the 4096-bin levels) until their sum is
            # the known total -- every live block's adds have landed -- which is also the decide's read
            _rs_push('poll')
            cr = cute.make_rmem_tensor((PER,), Int32)
            above = Int32(0)
            s_ = Int32(0)
            v = Int32(0)
            go = Int32(1)
            spins = Int32(0)
            while go == 1:
                s_ = Int32(0)
                if cutlass.const_expr(RS_SUMPOLL == 2 and PER == 4):
                    b0, b1, b2, b3 = cute.arch.inline_ptx(
                        LD_V4_GPU, write_only_types=[Int32, Int32, Int32, Int32],
                        read_only_args=[(hrow + (FRS_HOFF[L] + B - 4 - tid * 4)).toint()])
                    cr[0] = b3
                    cr[1] = b2
                    cr[2] = b1
                    cr[3] = b0
                    s_ = b0 + b1 + b2 + b3
                else:
                    for i in cutlass.range_constexpr(PER):
                        v = Int32(0)
                        if mine:
                            v = cute.arch.load(hrow + (FRS_HOFF[L] + B - 1 - tid * PER - i), Int32, sem="relaxed", scope="gpu")
                        cr[i] = v
                        s_ = s_ + v
                above = _block_prefix(s_, bufs[L])
                if tid == self.THREADS - 1:
                    st[7] = above + s_
                cute.arch.barrier()
                go = Int32(0) if st[7] == expect else Int32(1)
                if cutlass.const_expr(RS_SPIN_MAX > 0):
                    spins = spins + 1
                    if spins > Int32(RS_SPIN_MAX):
                        cute.arch.inline_ptx("trap;")
            cnt = []
            for i in cutlass.range_constexpr(PER):
                cnt.append(cr[i])
            s_ = Int32(0)
            for i in cutlass.range_constexpr(PER):
                s_ = s_ + cnt[i]
            _rs_pop()
            _rs_push('dec')
            if mine & (above < need) & (above + s_ >= need):
                run = above
                found = Int32(0)
                dsel = Int32(0)
                nsel = Int32(0)
                csel = Int32(0)
                for i in cutlass.range_constexpr(PER):
                    bb = B - 1 - tid * PER - i
                    hit = (found == 0) & (run + cnt[i] >= need)
                    dsel = bb if hit else dsel
                    nsel = (need - run) if hit else nsel
                    csel = cnt[i] if hit else csel
                    found = Int32(1) if hit else found
                    run = run + cnt[i]
                st[2 * L] = dsel
                st[2 * L + 1] = nsel
                st[6] = csel
            cute.arch.barrier()
            pc = (pc << U(FRS_BITS[L])) | st[2 * L].bitcast(U)
            need = st[2 * L + 1]
            expect = st[6]                                        # the next level's histogram total: the cut bin's count
            _rs_pop()
        cut = pc
        need_eq = need
        _rs_push('count')
        gt = U(0)
        eq = U(0)
        for j in cutlass.range_constexpr(TPT):
            k = keys[j]
            g = (j < nv) & (k > cut)
            e = (j < nv) & (k == cut)
            gt = gt | (U(1 << j) if g else U(0))
            eq = eq | (U(1 << j) if e else U(0))
        ngt = cute.arch.popc(gt).to(Int32)
        neq_ = cute.arch.popc(eq).to(Int32)
        pg = Int32(0)
        pe = Int32(0)
        if cutlass.const_expr(RS_EMIT2):
            packed = _block_prefix(ngt + (neq_ << 16), bufs[3])  # one prefix for both counts (each <= 8192 per block)
            pg = packed & Int32(0xFFFF)
            pe = packed >> 16
        else:
            pg = _block_prefix(ngt, bufs[3])
            pe = _block_prefix(neq_, bufs[4])
        if tid == self.THREADS - 1:
            # tagged block counts: a reader knows the word is this call's once it is nonzero (the pass zeroed HHF)
            cute.arch.store(HHF.iterator + (self.BC_OFF + (m * self.NB + blk) * 2 + 0), (pg + ngt) | Int32(BC_TAG),
                            sem="relaxed", scope="gpu")
            cute.arch.store(HHF.iterator + (self.BC_OFF + (m * self.NB + blk) * 2 + 1), (pe + neq_) | Int32(BC_TAG),
                            sem="relaxed", scope="gpu")
        _rs_pop()
        _rs_push('poll')
        g0 = Int32(0)
        e0 = Int32(0)
        go = Int32(1)
        spins = Int32(0)
        okw = Int32(1)
        while go == 1:
            okc = Int32(1)
            if tid < nlive:
                g0 = cute.arch.load(HHF.iterator + (self.BC_OFF + (m * self.NB + tid) * 2), Int32, sem="relaxed", scope="gpu")
                e0 = cute.arch.load(HHF.iterator + (self.BC_OFF + (m * self.NB + tid) * 2 + 1), Int32, sem="relaxed", scope="gpu")
                okc = Int32(1) if (g0 != 0) & (e0 != 0) else Int32(0)
            if warp == 0:
                okw = cute.arch.warp_redux_sync(okc, "and")
                if tid == 0:
                    st[7] = okw
            cute.arch.barrier()
            go = Int32(0) if st[7] == 1 else Int32(1)
            cute.arch.barrier()
            if cutlass.const_expr(RS_SPIN_MAX > 0):
                spins = spins + 1
                if spins > Int32(RS_SPIN_MAX):
                    cute.arch.inline_ptx("trap;")
        g0 = g0 & Int32(BC_MASK)
        e0 = e0 & Int32(BC_MASK)
        _rs_pop()
        _rs_push('emit')
        if cutlass.const_expr(RS_EMIT2):
            # warp 0 holds the nlive blocks' counts one per lane: two warp scans (no block prefix), lane blk publishes its block's
            # output offset and tie base
            if warp == 0:
                lane = cute.arch.lane_idx()
                pre_e = Int32(0)
                tot_e = e0
                for bb in cutlass.range_constexpr(5):
                    other = cute.arch.shuffle_sync_bfly(tot_e, offset=1 << bb, mask=-1, mask_and_clamp=31)
                    pre_e = pre_e + (other if (lane & (1 << bb)) != 0 else 0)
                    tot_e = tot_e + other
                take_w = need_eq - pre_e
                take_w = Int32(0) if take_w < 0 else take_w
                take_w = e0 if take_w > e0 else take_w
                pre_o = Int32(0)
                tot_o = g0 + take_w
                for bb in cutlass.range_constexpr(5):
                    other = cute.arch.shuffle_sync_bfly(tot_o, offset=1 << bb, mask=-1, mask_and_clamp=31)
                    pre_o = pre_o + (other if (lane & (1 << bb)) != 0 else 0)
                    tot_o = tot_o + other
                if lane == blk:
                    own[0] = pre_o
                    own[1] = pre_e
            cute.arch.barrier()
            out0 = own[0]
            eqbase0 = own[1]
            if blk == 0:
                for j in cutlass.range_constexpr(self.topk // self.THREADS):
                    slot = tid + j * self.THREADS
                    if slot >= keff:
                        sel[m * self.topk + slot] = Int32(-1)
            budget = need_eq - eqbase0                            # ties this block may still take
            budget = Int32(0) if budget < 0 else budget
            take = budget - pe                                    # this thread's share: after the pe ties before it
            take = Int32(0) if take < 0 else take
            take = neq_ if take > neq_ else take
            tbefore = pe if pe < budget else budget               # ties taken by the threads before this one
            out = out0 + pg + tbefore
            taken = Int32(0)
            for j in cutlass.range_constexpr(TPT):
                gbit = ((gt >> U(j)) & U(1)).bitcast(Int32)
                ebit = ((eq >> U(j)) & U(1)).bitcast(Int32)
                e_take = (ebit == 1) & (taken < take)
                if (gbit == 1) | e_take:
                    sel[m * self.topk + out] = t0 + j
                    out = out + 1
                taken = taken + (Int32(1) if e_take else Int32(0))
        else:
            eqb_t = _block_prefix(e0, bufs[5])
            take_t = need_eq - eqb_t
            take_t = Int32(0) if take_t < 0 else take_t
            take_t = e0 if take_t > e0 else take_t
            off_t = _block_prefix(g0 + take_t, bufs[6])
            if tid == blk:
                own[0] = off_t
                own[1] = eqb_t
            cute.arch.barrier()
            out0 = own[0]
            eqbase0 = own[1]
            if blk == 0:
                for j in cutlass.range_constexpr(self.topk // self.THREADS):
                    slot = tid + j * self.THREADS
                    if slot >= keff:
                        sel[m * self.topk + slot] = Int32(-1)
            eqbase = eqbase0 + pe
            take = need_eq - eqbase
            take = Int32(0) if take < 0 else take
            take = neq_ if take > neq_ else take
            out = out0 + _block_prefix(ngt + take, bufs[7])
            taken = Int32(0)
            for j in cutlass.range_constexpr(TPT):
                gbit = ((gt >> U(j)) & U(1)).bitcast(Int32)
                ebit = ((eq >> U(j)) & U(1)).bitcast(Int32)
                e_take = (ebit == 1) & (taken < take)
                if (gbit == 1) | e_take:
                    sel[m * self.topk + out] = t0 + j
                    out = out + 1
                taken = taken + (Int32(1) if e_take else Int32(0))
        _rs_pop()

    @cute.jit
    def select_c(self, P: cute.Tensor, sel: cute.Tensor, HHF: cute.Tensor, sbuf: cute.Tensor, hist: cute.Tensor,
                 st: cute.Tensor, own: cute.Tensor, bufs, m: Int32, blk: Int32, p: Int32, nlive: Int32, KV: cute.Tensor):
        """The long-row select with CONTIGUOUS tile ownership for every phase (block blk: tiles blk * 512 .. + 511, eight
        consecutive tokens per thread) and INCREMENTAL classification: after each level's decide the tile's tokens are
        compared against that level's cut digit bit-parallel over the level's words, carrying `eqm` (still tied with the
        cut prefix) and `gtm` (above the cut) -- `eqm` is also the histogram filter of the next level, so no prefix is
        re-derived and no separate 16-word count pass runs. One staging (32 KB) instead of two. Selection identical to
        `select` (same cut, same tie rule, token-order emission)."""
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        U = cutlass.Uint32
        TPT = 8
        LPT = 2
        TPBv = self.THREADS // LPT
        WPT = 8
        q = tid & 1
        ti = tid >> 1
        keff = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        ctr = HHF.iterator + (self.SYNC_OFF + m * 32)
        hrow = HHF.iterator + (self.HIST_OFF + m * FRS_HB)
        tc = blk * TPBv + ti
        cl = tc < self.tiles
        nvc = p + 1 - tc * 16
        nvc = Int32(0) if nvc < 0 else (Int32(16) if nvc > 16 else nvc)
        _rs_push('stage')
        sW = cute.make_tensor(sbuf.iterator, cute.make_layout((TPBv * FRS_SW,)))
        wc = _tile_words(P, (m * self.tiles + (tc if cl else Int32(0))) * 16 + q * WPT, WPT)
        for i in cutlass.range_constexpr(WPT):
            sW[ti * FRS_SW + q * WPT + i] = wc[i].bitcast(Int32)
        cute.arch.barrier()
        _rs_pop()
        vm = U(EVEN) if nvc >= 16 else (U(EVEN) & ((U(1) << (nvc * 2).bitcast(U)) - U(1)))
        eqm = vm                                                  # bit 2c: token c (valid) still ties the cut prefix
        gtm = U(0)                                                # bit 2c: token c is above the cut
        need = keff
        pc = U(0)
        expect = p + 1                                            # RS_SUMPOLL: the level-0 row histogram's total (valid tokens)
        for L in cutlass.range_constexpr(3):
            B, f, n = FRS_BINS[L], FRS_FIRST[L], FRS_WORDS[L]
            PER = max(1, B // self.THREADS)
            _rs_push('h')
            ph_skip = cutlass.const_expr(self.pass_hist and L == 0)   # pass_hist: level 0's histogram arrived complete from the pass
            if cutlass.const_expr(not ph_skip):
                if cutlass.const_expr(L == 0):
                    if cutlass.const_expr(RS_L0_WARPZERO):
                        for i in cutlass.range_constexpr((FRS_PW + WARP - 1) // WARP):
                            idx = warp * FRS_PW + cute.arch.lane_idx() + i * WARP
                            if idx < FRS_HSM:
                                hist[idx] = 0
                    else:
                        for i in cutlass.range_constexpr((FRS_HSM + self.THREADS - 1) // self.THREADS):
                            idx = tid + i * self.THREADS
                            if idx < FRS_HSM:
                                hist[idx] = 0
                else:
                    for i in cutlass.range_constexpr(B // self.THREADS):
                        hist[tid + i * self.THREADS] = 0
                if cutlass.const_expr(RS_L0_WARPZERO and L == 0):
                    cute.arch.sync_warp()
                else:
                    cute.arch.barrier()
            w = []
            for i in cutlass.range_constexpr(n):
                w.append(sW[ti * FRS_SW + f + i].bitcast(U))
            if cutlass.const_expr(not ph_skip):
                hbase = warp * FRS_PW if L == 0 else Int32(0)
                for j in cutlass.range_constexpr(TPT):
                    c = q * TPT + j
                    sh = (c * 2).bitcast(U)
                    dig = U(0)
                    for i in cutlass.range_constexpr(n):
                        dig = dig | (((w[i] >> sh) & U(3)) << U(2 * (n - 1 - i)))
                    if ((eqm >> sh) & U(1)) == U(1):
                        cute.arch.atomic_add(hist.iterator + (hbase + dig.bitcast(Int32)), Int32(1), sem="relaxed", scope="cta")
                cute.arch.barrier()
            _rs_pop()
            cnt = []
            for i in cutlass.range_constexpr(PER):
                cnt.append(Int32(0))
            mine = tid * PER < B
            _rs_push('flush')
            if cutlass.const_expr(ph_skip):
                pass
            elif cutlass.const_expr(L == 0):
                tot = Int32(0)
                if mine:
                    for ww in cutlass.range_constexpr(WARP):
                        tot = tot + hist[ww * FRS_PW + (B - 1 - tid)]
                    if tot != 0:
                        cute.arch.red(hrow + (FRS_HOFF[L] + B - 1 - tid), tot, op="add", dtype=Int32,
                                      sem="relaxed", scope="gpu")
            else:
                for i in cutlass.range_constexpr(PER):
                    v = hist[tid + i * self.THREADS]
                    if v != 0:
                        cute.arch.red(hrow + (FRS_HOFF[L] + tid + i * self.THREADS), v, op="add", dtype=Int32,
                                      sem="relaxed", scope="gpu")
            _rs_pop()
            if cutlass.const_expr(RS_CLUSTER):
                # All 16 CTAs of a long row are resident in one hardware cluster.  The
                # release/acquire cluster barrier replaces the SUM-poll loop: every CTA has
                # finished its global histogram adds before any CTA reads the completed row.
                _rs_push('clbar')
                cute.arch.fence_acq_rel_cluster()
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                _rs_pop()
                do_decide = True
            elif cutlass.const_expr(RS_LEADER and RS_SUMPOLL):
                do_decide = blk == 0
            else:
                do_decide = True
            v = Int32(0)
            if do_decide:
                if cutlass.const_expr(RS_CLUSTER):
                    # The cluster barrier above is the completion condition.  Read the
                    # histogram once and run the same prefix/cut logic as the fallback.
                    _rs_push('dec')
                    for i in cutlass.range_constexpr(PER):
                        v = Int32(0)
                        if mine:
                            v = cute.arch.load(hrow + (FRS_HOFF[L] + B - 1 - tid * PER - i), Int32,
                                               sem="relaxed", scope="gpu")
                        cnt[i] = v
                    s_ = Int32(0)
                    for i in cutlass.range_constexpr(PER):
                        s_ = s_ + cnt[i]
                    above = _block_prefix(s_, bufs[L])
                elif cutlass.const_expr(RS_SUMPOLL):
                    # The histogram's known total makes the completing poll the decide's input.
                    _rs_push('poll')
                    cr = cute.make_rmem_tensor((PER,), Int32)
                    above = Int32(0)
                    s_ = Int32(0)
                    v = Int32(0)
                    go = Int32(1)
                    spins = Int32(0)
                    while go == 1:
                        s_ = Int32(0)
                        if cutlass.const_expr(RS_SUMPOLL == 2 and PER == 4):
                            b0, b1, b2, b3 = cute.arch.inline_ptx(
                                LD_V4_GPU, write_only_types=[Int32, Int32, Int32, Int32],
                                read_only_args=[(hrow + (FRS_HOFF[L] + B - 4 - tid * 4)).toint()])
                            cr[0] = b3
                            cr[1] = b2
                            cr[2] = b1
                            cr[3] = b0
                            s_ = b0 + b1 + b2 + b3
                        else:
                            for i in cutlass.range_constexpr(PER):
                                v = Int32(0)
                                if mine:
                                    v = cute.arch.load(hrow + (FRS_HOFF[L] + B - 1 - tid * PER - i), Int32,
                                                       sem="relaxed", scope="gpu")
                                cr[i] = v
                                s_ = s_ + v
                        above = _block_prefix(s_, bufs[L])
                        if tid == self.THREADS - 1:
                            st[7] = above + s_
                        cute.arch.barrier()
                        go = Int32(0) if st[7] == expect else Int32(1)
                        if cutlass.const_expr(RS_SPIN_MAX > 0):
                            spins = spins + 1
                            if spins > Int32(RS_SPIN_MAX):
                                cute.arch.inline_ptx("trap;")
                    for i in cutlass.range_constexpr(PER):
                        cnt[i] = cr[i]
                    s_ = Int32(0)
                    for i in cutlass.range_constexpr(PER):
                        s_ = s_ + cnt[i]
                    _rs_pop()
                    _rs_push('dec')
                else:
                    _rs_push('bar')
                    row_barrier(ctr, Int32(L + 1) * nlive)
                    _rs_pop()
                    _rs_push('dec')
                    for i in cutlass.range_constexpr(PER):
                        v = Int32(0)
                        if mine:
                            v = cute.arch.load(hrow + (FRS_HOFF[L] + B - 1 - tid * PER - i), Int32,
                                               sem="relaxed", scope="gpu")
                        cnt[i] = v
                    s_ = Int32(0)
                    for i in cutlass.range_constexpr(PER):
                        s_ = s_ + cnt[i]
                    above = _block_prefix(s_, bufs[L])
                if mine & (above < need) & (above + s_ >= need):
                    run = above
                    found = Int32(0)
                    dsel = Int32(0)
                    nsel = Int32(0)
                    csel = Int32(0)
                    for i in cutlass.range_constexpr(PER):
                        bb = B - 1 - tid * PER - i
                        hit = (found == 0) & (run + cnt[i] >= need)
                        dsel = bb if hit else dsel
                        nsel = (need - run) if hit else nsel
                        if cutlass.const_expr(RS_SUMPOLL):
                            csel = cnt[i] if hit else csel
                        found = Int32(1) if hit else found
                        run = run + cnt[i]
                    st[2 * L] = dsel
                    st[2 * L + 1] = nsel
                    if cutlass.const_expr(RS_SUMPOLL):
                        st[6] = csel
                cute.arch.barrier()
                if cutlass.const_expr(RS_LEADER and RS_SUMPOLL):
                    if tid == 0:
                        dec = HHF.iterator + (self.SYNC_OFF + m * 32 + 16 + L * 4)
                        cute.arch.store(dec + 0, st[2 * L], sem="relaxed", scope="gpu")
                        cute.arch.store(dec + 1, st[2 * L + 1], sem="relaxed", scope="gpu")
                        cute.arch.store(dec + 2, st[6], sem="relaxed", scope="gpu")
                        cute.arch.store(dec + 3, Int32(1), sem="release", scope="gpu")
            else:
                _rs_push('wait')
                if tid == 0:
                    dec = HHF.iterator + (self.SYNC_OFF + m * 32 + 16 + L * 4)
                    ready = cute.arch.load(dec + 3, Int32, sem="acquire", scope="gpu")
                    while ready == 0:
                        ready = cute.arch.load(dec + 3, Int32, sem="acquire", scope="gpu")
                    st[2 * L] = cute.arch.load(dec + 0, Int32, sem="relaxed", scope="gpu")
                    st[2 * L + 1] = cute.arch.load(dec + 1, Int32, sem="relaxed", scope="gpu")
                    st[6] = cute.arch.load(dec + 2, Int32, sem="relaxed", scope="gpu")
                cute.arch.barrier()
                _rs_pop()
                _rs_push('dec')
            dL = st[2 * L].bitcast(U)
            pc = (pc << U(FRS_BITS[L])) | dL
            need = st[2 * L + 1]
            if cutlass.const_expr(RS_SUMPOLL):
                expect = st[6]
            # incremental classification against this level's cut digit, word by word (most significant first)
            eqn = eqm
            gacc = U(0)
            for i in cutlass.range_constexpr(n):
                wv = w[i]
                d = (dL >> U(2 * (n - 1 - i))) & U(3)
                x = wv ^ (d * U(EVEN))
                neq = (x | (x >> U(1))) & U(EVEN)
                hi = (wv >> U(1)) & U(EVEN)
                lo = wv & U(EVEN)
                g = neq if d == U(0) else (hi if d == U(1) else ((hi & lo) if d == U(2) else U(0)))
                gacc = gacc | (eqn & g)
                eqn = eqn & (neq ^ U(EVEN))
            gtm = gtm | gacc
            eqm = eqn
            _rs_pop()
        need_eq = need
        _rs_push('count')
        mym = U(EVEN & ((1 << (2 * TPT)) - 1)) << (q * TPT * 2).bitcast(U)
        gt = gtm & mym
        eq = eqm & mym
        ngt = cute.arch.popc(gt).to(Int32)
        neq_ = cute.arch.popc(eq).to(Int32)
        pg = _block_prefix(ngt, bufs[3])
        pe = _block_prefix(neq_, bufs[4])
        if tid == self.THREADS - 1:
            if cutlass.const_expr(RS_SUMPOLL):
                # tagged block counts: a reader knows the word is this call's once it is nonzero (the pass zeroed HHF)
                cute.arch.store(HHF.iterator + (self.BC_OFF + (m * self.NB + blk) * 2 + 0), (pg + ngt) | Int32(BC_TAG),
                                sem="relaxed", scope="gpu")
                cute.arch.store(HHF.iterator + (self.BC_OFF + (m * self.NB + blk) * 2 + 1), (pe + neq_) | Int32(BC_TAG),
                                sem="relaxed", scope="gpu")
            else:
                HHF[self.BC_OFF + (m * self.NB + blk) * 2 + 0] = pg + ngt
                HHF[self.BC_OFF + (m * self.NB + blk) * 2 + 1] = pe + neq_
        _rs_pop()
        g0 = Int32(0)
        e0 = Int32(0)
        if cutlass.const_expr(RS_CLUSTER):
            _rs_push('clbar')
            cute.arch.fence_acq_rel_cluster()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            _rs_pop()
            _rs_push('emit')
            if tid < nlive:
                g0 = cute.arch.load(HHF.iterator + (self.BC_OFF + (m * self.NB + tid) * 2), Int32,
                                    sem="relaxed", scope="gpu")
                e0 = cute.arch.load(HHF.iterator + (self.BC_OFF + (m * self.NB + tid) * 2 + 1), Int32,
                                    sem="relaxed", scope="gpu")
            g0 = g0 & Int32(BC_MASK)
            e0 = e0 & Int32(BC_MASK)
        elif cutlass.const_expr(RS_SUMPOLL):
            _rs_push('poll')
            go = Int32(1)
            spins = Int32(0)
            ok = Int32(1)
            okw = Int32(1)
            while go == 1:
                ok = Int32(1)
                if tid < nlive:
                    g0 = cute.arch.load(HHF.iterator + (self.BC_OFF + (m * self.NB + tid) * 2), Int32, sem="relaxed",
                                        scope="gpu")
                    e0 = cute.arch.load(HHF.iterator + (self.BC_OFF + (m * self.NB + tid) * 2 + 1), Int32, sem="relaxed",
                                        scope="gpu")
                    ok = Int32(1) if (g0 != 0) & (e0 != 0) else Int32(0)
                if warp == 0:
                    okw = cute.arch.warp_redux_sync(ok, "and")
                    if tid == 0:
                        st[7] = okw
                cute.arch.barrier()
                go = Int32(0) if st[7] == 1 else Int32(1)
                cute.arch.barrier()
                if cutlass.const_expr(RS_SPIN_MAX > 0):
                    spins = spins + 1                             # DIAGNOSTIC: a wrong expectation traps, never hangs
                    if spins > Int32(RS_SPIN_MAX):
                        cute.arch.inline_ptx("trap;")
            g0 = g0 & Int32(BC_MASK)
            e0 = e0 & Int32(BC_MASK)
            _rs_pop()
            _rs_push('emit')
        else:
            _rs_push('bar')
            row_barrier(ctr, Int32(4) * nlive)
            _rs_pop()
            _rs_push('emit')
            if tid < nlive:
                g0 = cute.arch.load(HHF.iterator + (self.BC_OFF + (m * self.NB + tid) * 2), Int32, sem="relaxed", scope="gpu")
                e0 = cute.arch.load(HHF.iterator + (self.BC_OFF + (m * self.NB + tid) * 2 + 1), Int32, sem="relaxed", scope="gpu")
        eqb_t = _block_prefix(e0, bufs[5])
        take_t = need_eq - eqb_t
        take_t = Int32(0) if take_t < 0 else take_t
        take_t = e0 if take_t > e0 else take_t
        off_t = _block_prefix(g0 + take_t, bufs[6])
        if tid == blk:
            own[0] = off_t
            own[1] = eqb_t
        cute.arch.barrier()
        out0 = own[0]
        eqbase0 = own[1]
        if blk == 0:
            for j in cutlass.range_constexpr(self.topk // self.THREADS):
                slot = tid + j * self.THREADS
                if slot >= keff:
                    sel[m * self.topk + slot] = Int32(-1)
        eqbase = eqbase0 + pe
        take = need_eq - eqbase
        take = Int32(0) if take < 0 else take
        take = neq_ if take > neq_ else take
        out = out0 + _block_prefix(ngt + take, bufs[7])
        taken = Int32(0)
        for j in cutlass.range_constexpr(TPT):
            c = q * TPT + j
            gbit = ((gt >> U(2 * c)) & U(1)).bitcast(Int32)
            ebit = ((eq >> U(2 * c)) & U(1)).bitcast(Int32)
            e_take = (ebit == 1) & (taken < take)
            if (gbit == 1) | e_take:
                sel[m * self.topk + out] = tc * 16 + c
                out = out + 1
            taken = taken + (Int32(1) if e_take else Int32(0))
        _rs_pop()

    @cute.jit
    def select(self, P: cute.Tensor, sel: cute.Tensor, HHF: cute.Tensor, sbuf: cute.Tensor, hist: cute.Tensor,
               st: cute.Tensor, own: cute.Tensor, bufs, m: Int32, blk: Int32, p: Int32, nlive: Int32,
               TPT: cutlass.Constexpr[int], single: cutlass.Constexpr[bool]):
        """The select of row m by this block: TPT consecutive tokens per thread (16 = one tile per thread, a single
        block: `single`; 8 = half a tile, nlive blocks with row barriers). All threads call it."""
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        U = cutlass.Uint32
        LPT = 16 // TPT                                           # threads per tile
        TPBv = self.THREADS // LPT                                # tiles per block: 1024 (single) or 512
        WPT = 16 // LPT                                           # staged words per thread
        q = tid & (LPT - 1)                                       # my part of the tile: tokens q * TPT .. + TPT - 1
        ti = tid // LPT                                           # my tile slot within the block
        keff = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        ctr = HHF.iterator + (self.SYNC_OFF + m * 32)
        hrow = HHF.iterator + (self.HIST_OFF + m * FRS_HB)
        # the histogram tile (strided over the live blocks for a long row) and the count / emission tile (contiguous)
        if cutlass.const_expr(single):
            th = ti
            tc = ti
        else:
            th = blk + ti * nlive
            tc = blk * TPBv + ti
        hl = th < self.tiles
        cl = tc < self.tiles
        nvh = p + 1 - th * 16                                     # valid tokens of the histogram tile: 0..16
        nvh = Int32(0) if nvh < 0 else (Int32(16) if nvh > 16 else nvh)
        nvc = p + 1 - tc * 16
        nvc = Int32(0) if nvc < 0 else (Int32(16) if nvc > 16 else nvc)
        # ---- stage the plane words: sW = histogram tiles, sC = count tiles (the same tensor when single)
        _rs_push('stage')
        sW = cute.make_tensor(sbuf.iterator, cute.make_layout((TPBv * FRS_SW,)))
        if cutlass.const_expr(single):
            sC = sW
        else:
            sC = cute.make_tensor(sbuf.iterator + TPBv * FRS_SW, cute.make_layout((TPBv * FRS_SW,)))
        wh = _tile_words(P, (m * self.tiles + (th if hl else Int32(0))) * 16 + q * WPT, WPT)
        for i in cutlass.range_constexpr(WPT):
            sW[ti * FRS_SW + q * WPT + i] = wh[i].bitcast(Int32)
        if cutlass.const_expr(not single):
            wc = _tile_words(P, (m * self.tiles + (tc if cl else Int32(0))) * 16 + q * WPT, WPT)
            for i in cutlass.range_constexpr(WPT):
                sC[ti * FRS_SW + q * WPT + i] = wc[i].bitcast(Int32)
        cute.arch.barrier()
        _rs_pop()
        # ---- the three radix levels
        need = keff
        pc = U(0)                                                 # the accumulated cut prefix
        for L in cutlass.range_constexpr(3):
            B, f, n = FRS_BINS[L], FRS_FIRST[L], FRS_WORDS[L]
            PER = max(1, B // self.THREADS)                       # bins per deciding thread (1 at 256 bins: threads < 256)
            _rs_push('h')
            if cutlass.const_expr(L == 0):
                if cutlass.const_expr(RS_L0_WARPZERO):
                    for i in cutlass.range_constexpr((FRS_PW + WARP - 1) // WARP):
                        idx = warp * FRS_PW + cute.arch.lane_idx() + i * WARP
                        if idx < FRS_HSM:
                            hist[idx] = 0
                else:
                    for i in cutlass.range_constexpr((FRS_HSM + self.THREADS - 1) // self.THREADS):
                        idx = tid + i * self.THREADS
                        if idx < FRS_HSM:
                            hist[idx] = 0
            else:
                for i in cutlass.range_constexpr(B // self.THREADS):
                    hist[tid + i * self.THREADS] = 0
            if cutlass.const_expr(RS_L0_WARPZERO and L == 0):
                cute.arch.sync_warp()
            else:
                cute.arch.barrier()
            w = []
            for r in cutlass.range_constexpr(f + n):
                w.append(sW[ti * FRS_SW + r].bitcast(U))
            mt = U(0xFFFFFFFF)                                    # bit 2c: token c's prefix equals pc
            for r in cutlass.range_constexpr(f):
                bits = (pc >> U(2 * (f - 1 - r))) & U(3)
                x = w[r] ^ (bits * U(EVEN))
                mt = mt & ((x | (x >> U(1))) ^ U(0xFFFFFFFF))
            hbase = warp * FRS_PW if L == 0 else Int32(0)         # level 0: this warp's private histogram
            for j in cutlass.range_constexpr(TPT):
                c = q * TPT + j
                sh = (c * 2).bitcast(U)
                dig = U(0)
                for i in cutlass.range_constexpr(n):
                    dig = dig | (((w[f + i] >> sh) & U(3)) << U(2 * (n - 1 - i)))
                ok = c < nvh
                if cutlass.const_expr(f > 0):
                    ok = ok & (((mt >> sh) & U(1)) == U(1))
                if ok:
                    cute.arch.atomic_add(hist.iterator + (hbase + dig.bitcast(Int32)), Int32(1), sem="relaxed", scope="cta")
            cute.arch.barrier()
            _rs_pop()
            # ---- decide: bins in descending order, PER per deciding thread; the crossing thread extends the prefix
            cnt = []
            mine = tid * PER < B
            if cutlass.const_expr(L == 0):
                # the per-warp private histograms summed: bin 255 - tid, threads < 256
                tot = Int32(0)
                if mine:
                    for ww in cutlass.range_constexpr(WARP):
                        tot = tot + hist[ww * FRS_PW + (B - 1 - tid)]
                if cutlass.const_expr(single):
                    cnt.append(tot)
                else:
                    _rs_push('flush')
                    if mine:
                        if tot != 0:
                            cute.arch.red(hrow + (FRS_HOFF[L] + B - 1 - tid), tot, op="add", dtype=Int32,
                                          sem="relaxed", scope="gpu")
                    _rs_pop()
            else:
                if cutlass.const_expr(single):
                    for i in cutlass.range_constexpr(PER):
                        cnt.append(hist[B - 1 - tid * PER - i])
                else:
                    _rs_push('flush')
                    for i in cutlass.range_constexpr(PER):
                        v = hist[tid + i * self.THREADS]
                        if v != 0:
                            cute.arch.red(hrow + (FRS_HOFF[L] + tid + i * self.THREADS), v, op="add", dtype=Int32,
                                          sem="relaxed", scope="gpu")
                    _rs_pop()
            if cutlass.const_expr(not single):
                _rs_push('bar')
                row_barrier(ctr, Int32(L + 1) * nlive)
                _rs_pop()
                for i in cutlass.range_constexpr(PER):
                    v = Int32(0)
                    if mine:
                        v = cute.arch.load(hrow + (FRS_HOFF[L] + B - 1 - tid * PER - i), Int32, sem="relaxed", scope="gpu")
                    cnt.append(v)
            _rs_push('dec')
            s = Int32(0)
            for i in cutlass.range_constexpr(PER):
                s = s + cnt[i]
            above = _block_prefix(s, bufs[L])
            if mine & (above < need) & (above + s >= need):       # exactly one thread: the cumulative crossing
                run = above
                found = Int32(0)
                dsel = Int32(0)
                nsel = Int32(0)
                for i in cutlass.range_constexpr(PER):
                    b = B - 1 - tid * PER - i
                    hit = (found == 0) & (run + cnt[i] >= need)
                    dsel = b if hit else dsel
                    nsel = (need - run) if hit else nsel
                    found = Int32(1) if hit else found
                    run = run + cnt[i]
                st[2 * L] = dsel
                st[2 * L + 1] = nsel
            cute.arch.barrier()
            pc = (pc << U(FRS_BITS[L])) | st[2 * L].bitcast(U)
            need = st[2 * L + 1]
            _rs_pop()
        cut = pc                                                  # the 32-bit key of the cut-off token
        need_eq = need                                            # exact ties still to take (in token order)
        # ---- count: the count tile's 16 tokens against the cut, bit-parallel word by word (even bit 2c = token c)
        _rs_push('count')
        eqm = U(EVEN)                                             # tokens equal to the cut so far
        gtm = U(0)                                                # tokens above the cut
        for r in cutlass.range_constexpr(16):
            wv = sC[ti * FRS_SW + r].bitcast(U)
            d = (cut >> U(30 - 2 * r)) & U(3)                     # the cut's digit r (block-uniform)
            x = wv ^ (d * U(EVEN))
            neq = (x | (x >> U(1))) & U(EVEN)
            hi = (wv >> U(1)) & U(EVEN)
            lo = wv & U(EVEN)
            g = neq if d == U(0) else (hi if d == U(1) else ((hi & lo) if d == U(2) else U(0)))
            gtm = gtm | (eqm & g)
            eqm = eqm & (neq ^ U(EVEN))
        vm = U(EVEN) if nvc >= 16 else (U(EVEN) & ((U(1) << (nvc * 2).bitcast(U)) - U(1)))
        mym = U(EVEN & ((1 << (2 * TPT)) - 1)) << (q * TPT * 2).bitcast(U)   # my TPT tokens
        gt = gtm & vm & mym
        eq = eqm & vm & mym
        ngt = cute.arch.popc(gt).to(Int32)
        neq_ = cute.arch.popc(eq).to(Int32)
        pg = _block_prefix(ngt, bufs[3])
        pe = _block_prefix(neq_, bufs[4])
        out0 = Int32(0)
        eqbase0 = Int32(0)
        if cutlass.const_expr(not single):
            if tid == self.THREADS - 1:                           # the last thread's prefix + own = block total
                HHF[self.BC_OFF + (m * self.NB + blk) * 2 + 0] = pg + ngt
                HHF[self.BC_OFF + (m * self.NB + blk) * 2 + 1] = pe + neq_
            _rs_pop()
            _rs_push('bar')
            row_barrier(ctr, Int32(4) * nlive)
            _rs_pop()
            _rs_push('emit')
            # the block offsets from BC (identical integer prefixes in every block)
            g0 = Int32(0)
            e0 = Int32(0)
            if tid < nlive:
                g0 = cute.arch.load(HHF.iterator + (self.BC_OFF + (m * self.NB + tid) * 2), Int32, sem="relaxed", scope="gpu")
                e0 = cute.arch.load(HHF.iterator + (self.BC_OFF + (m * self.NB + tid) * 2 + 1), Int32, sem="relaxed", scope="gpu")
            eqb_t = _block_prefix(e0, bufs[5])
            take_t = need_eq - eqb_t
            take_t = Int32(0) if take_t < 0 else take_t
            take_t = e0 if take_t > e0 else take_t
            off_t = _block_prefix(g0 + take_t, bufs[6])
            if tid == blk:
                own[0] = off_t
                own[1] = eqb_t
            cute.arch.barrier()
            out0 = own[0]
            eqbase0 = own[1]
        else:
            _rs_pop()
            _rs_push('emit')
        # ---- emit in token order; block 0 writes the -1 tail (keff < topk only)
        if blk == 0:
            for j in cutlass.range_constexpr(self.topk // self.THREADS):
                slot = tid + j * self.THREADS
                if slot >= keff:
                    sel[m * self.topk + slot] = Int32(-1)
        eqbase = eqbase0 + pe
        take = need_eq - eqbase
        take = Int32(0) if take < 0 else take
        take = neq_ if take > neq_ else take
        out = out0 + _block_prefix(ngt + take, bufs[7])
        taken = Int32(0)
        for j in cutlass.range_constexpr(TPT):
            c = q * TPT + j
            gbit = ((gt >> U(2 * c)) & U(1)).bitcast(Int32)
            ebit = ((eq >> U(2 * c)) & U(1)).bitcast(Int32)
            e_take = (ebit == 1) & (taken < take)
            if (gbit == 1) | e_take:
                tok = tc * 16 + c
                sel[m * self.topk + out] = tok
                if cutlass.const_expr(SEL_PF == 1):
                    for l in cutlass.range_constexpr(5):
                        cute.arch.prefetch(KV.iterator + (tok * KV_ROW_WORDS + l * 32), cache_level='L2')
                elif cutlass.const_expr(SEL_PF == 2):
                    cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], 576;",
                                         read_only_args=[(KV.iterator + tok * KV_ROW_WORDS).toint()])
                out = out + 1
            taken = taken + (Int32(1) if e_take else Int32(0))
        _rs_pop()


RS3_BITS = (10, 10, 12)
RS3_WORDS = (5, 5, 6)                       # plane words per level (2 key bits per word)
RS3_BINS = (1 << 10, 1 << 10, 1 << 12)
RS3_OFF = (0, 1024, 2048)                   # HH offset of each level's histogram within a row
RS3_HB = 6144                               # HH ints per row


@cute.jit
def _rs3_digit(ws, c, first_word: cutlass.Constexpr[int], nwords: cutlass.Constexpr[int]):
    """The key bits held by plane words [first_word, first_word + nwords) of token c, as a 2*nwords-bit value
    (word first_word at the top)."""
    U = cutlass.Uint32
    dig = U(0)
    for r in cutlass.range_constexpr(nwords):
        dig = dig | (((ws[first_word + r] >> (2 * c)) & U(3)) << (2 * (nwords - 1 - r)))
    return dig


@cute.jit
def _rs3_decide_body(H: cute.Tensor, hbase: Int32, nbins: cutlass.Constexpr[int], need0: Int32, dbuf: cute.Tensor):
    """The crossing bin of a `nbins`-bin histogram (H[hbase + b]) scanned from the TOP against `need0`, by 256
    threads. Thread t owns the PER = nbins // 256 consecutive bins below top_t = nbins - 1 - t * PER (descending
    bin order = thread order). Returns (found, bin, need) with found True on exactly one thread; need = need0 -
    (count of keys in bins above `bin`)."""
    tid, _, _ = cute.arch.thread_idx()
    PER = nbins // 256
    top = nbins - 1 - tid * PER
    s = Int32(0)
    for j in cutlass.range_constexpr(PER):
        s = s + H[hbase + top - j]
    above = _block_prefix(s, dbuf)
    found = (above < need0) & (above + s >= need0)          # exactly one thread (cumulative crossing)
    run = above
    b = Int32(0)
    hit = Int32(0)
    for j in cutlass.range_constexpr(PER):
        v = H[hbase + top - j]
        take = (hit == 0) & (run + v >= need0)
        b = (top - j) if take else b
        hit = hit | (Int32(1) if take else Int32(0))
        run = run if hit != 0 else run + v
    return found, b, need0 - run


@cute.jit
def _rs3_prologue(k, HH: cute.Tensor, pos: cute.Tensor, CUT2: cute.Tensor, m: Int32, px: Int32,
                  dbuf: cute.Tensor, bc: cute.Tensor):
    """Decide of level k.level - 1 as a redundant per-block prologue (every block of the launch computes the same
    (prefix, need) from HH, the crossing thread also stores CUT2 -- duplicate identical stores read only by LATER
    launches; the block reads its own copy through bc). Caller must barrier() after."""
    prev = k.level - 1
    need0 = Int32(0)
    if cutlass.const_expr(prev == 0):
        need0 = (px + 1) if (px + 1) < k.topk else Int32(k.topk)
    if cutlass.const_expr(prev == 1):
        need0 = CUT2[m * 4 + 1]
    found, b, need = _rs3_decide_body(HH, m * RS3_HB + RS3_OFF[prev], RS3_BINS[prev], need0, dbuf)
    if found:
        if cutlass.const_expr(prev == 0):
            CUT2[m * 4 + 0] = b
            CUT2[m * 4 + 1] = need
            bc[0] = b
        if cutlass.const_expr(prev == 1):
            v = (CUT2[m * 4 + 0] << RS3_BITS[1]) | b
            CUT2[m * 4 + 2] = v
            CUT2[m * 4 + 3] = need
            bc[0] = v


SS_STRIDE = 32                                                     # sample stride of a long row (tokens)
SS_STRIDE_S = 16                                                   # sample stride of a single-block row (one key per thread)
SS_KEYS_MIN = 8192                                                 # rows with positions[m] >= this are stored as keys (else planes)
SS_TAG = 1 << 30                                                   # 'written' tag of a published block count (counts < 2^14)
SS_MASK = SS_TAG - 1
SS_FORCE = False                                                   # DIAGNOSTIC (build.TUNE['ss'] == 2): every long row takes the fallback


@cute.jit
def _ss_decide(hist: cute.Tensor, hb: Int32, st: cute.Tensor, L: cutlass.Constexpr[int], need: Int32):
    """After a level's atomics into histogram buffer hb (the caller's block barrier): warp 0 alone reads the 256 bins (lane l
    owns bins 255 - 8l .. 248 - 8l, descending), scans the lane sums and finds the crossing bin -> st[2L] = digit,
    st[2L + 1] = the need inside it. Meanwhile warps 8..15 zero the OTHER buffer for the next level. All threads call it;
    ends with a block barrier (the st slots are written once per level)."""
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    if warp == 0:
        c = []
        s_ = Int32(0)
        for i in cutlass.range_constexpr(8):
            v = hist[hb * 256 + (255 - 8 * lane - i)]
            c.append(v)
            s_ = s_ + v
        pre = Int32(0)
        tot = s_
        for b in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_bfly(tot, offset=1 << b, mask=-1, mask_and_clamp=31)
            pre = pre + (other if (lane & (1 << b)) != 0 else 0)
            tot = tot + other
        if (pre < need) & (pre + s_ >= need):
            run = pre
            found = Int32(0)
            dsel = Int32(0)
            nsel = Int32(0)
            for i in cutlass.range_constexpr(8):
                hit = (found == 0) & (run + c[i] >= need)
                dsel = (255 - 8 * lane - i) if hit else dsel
                nsel = (need - run) if hit else nsel
                found = Int32(1) if hit else found
                run = run + c[i]
            st[2 * L] = dsel
            st[2 * L + 1] = nsel
    elif (tid >= 256) & (tid < 512):
        hist[(hb ^ 1) * 256 + (tid - 256)] = 0                    # the next level's buffer (its last reader was the previous decide)
    cute.arch.barrier()


@cute.jit
def _ss_select(kr: cute.Tensor, vm: Int32, need: Int32, KPT: cutlass.Constexpr[int], NLEV: cutlass.Constexpr[int],
               hist: cute.Tensor, st: cute.Tensor):
    """Radix select over the block's keys: the thread holds kr[0..KPT) (Int32 bit patterns of unsigned keys), bit j of
    `vm` = kr[j] is live. NLEV 8-bit levels (4 = exact; 2 = the 16-bit prefix, enough for a pivot); returns the prefix of
    the `need`-th largest key (Uint32, the full key at NLEV = 4) and how many keys equal to it the selection takes.
    Block-uniform. Zeroes histogram buffer 0 itself; `st` holds 2 * NLEV slots written once."""
    tid, _, _ = cute.arch.thread_idx()
    U = cutlass.Uint32
    if tid < 256:
        hist[tid] = 0
    cute.arch.barrier()
    prefix = U(0)
    nd = need
    for L in cutlass.range_constexpr(NLEV):
        hb = Int32(L & 1)
        _rs_push('h')
        for j in cutlass.range_constexpr(KPT):
            k = kr[j].bitcast(U)
            ok = ((vm >> j) & 1) == 1
            if cutlass.const_expr(L > 0):
                ok = ok & ((k >> U(32 - 8 * L)) == prefix)
            if ok:
                dig = ((k >> U(24 - 8 * L)) & U(0xFF)).bitcast(Int32)
                cute.arch.atomic_add(hist.iterator + (hb * 256 + dig), Int32(1), sem="relaxed", scope="cta")
        cute.arch.barrier()
        _rs_pop()
        _rs_push('d')
        _ss_decide(hist, hb, st, L, nd)
        prefix = (prefix << U(8)) | st[2 * L].bitcast(U)
        nd = st[2 * L + 1]
        _rs_pop()
    return prefix, nd


@cute.jit
def _ss_flags(kr: cute.Tensor, vm: Int32, KPT: cutlass.Constexpr[int], cut: cutlass.Uint32):
    """Bit masks over the thread's keys: bit j set in `gt` if kr[j] is live and > cut, in `eq` if live and == cut."""
    U = cutlass.Uint32
    gt = U(0)
    eq = U(0)
    for j in cutlass.range_constexpr(KPT):
        k = kr[j].bitcast(U)
        ok = ((vm >> j) & 1) == 1
        gt = gt | (U(1 << j) if (ok & (k > cut)) else U(0))
        eq = eq | (U(1 << j) if (ok & (k == cut)) else U(0))
    return gt, eq


@cute.jit
def _ss_emit(gt: cutlass.Uint32, eq: cutlass.Uint32, KPT: cutlass.Constexpr[int], need_eq: Int32, base_eq: Int32,
             base_out: Int32, sel: cute.Tensor, sbase: Int32, tok0: Int32, tr: cute.Tensor, seq: cutlass.Constexpr[bool],
             bufa: cute.Tensor, bufb: cute.Tensor):
    """Token-order emission over the block's keys (thread order = token order): every key > cut, then the first need_eq
    keys == cut (base_eq ties precede this block's keys, base_out outputs do). The token of key j is tok0 + j (`seq`) or
    tr[j]. Returns (the thread's output end, its tie prefix end): in the last thread these are the block's totals.
    All threads call it (two block prefixes)."""
    U = cutlass.Uint32
    ngt = cute.arch.popc(gt).to(Int32)
    neq = cute.arch.popc(eq).to(Int32)
    pe = _block_prefix(neq, bufa)
    take = need_eq - (base_eq + pe)
    take = Int32(0) if take < 0 else take
    take = neq if take > neq else take
    out = base_out + _block_prefix(ngt + take, bufb)
    taken = Int32(0)
    for j in cutlass.range_constexpr(KPT):
        gbit = ((gt >> U(j)) & U(1)).bitcast(Int32)
        ebit = ((eq >> U(j)) & U(1)).bitcast(Int32)
        e_take = (ebit == 1) & (taken < take)
        if (gbit == 1) | e_take:
            if cutlass.const_expr(seq):
                sel[sbase + out] = tok0 + j
            else:
                sel[sbase + out] = tr[j]
            out = out + 1
        taken = taken + (Int32(1) if e_take else Int32(0))
    return out + 0, pe + neq


@cute.jit
def _ss_poll(HHF: cute.Tensor, off: Int32, nlive: Int32, st2: cute.Tensor, slot: cutlass.Constexpr[int]):
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    v = Int32(0)
    go = Int32(1)
    spins = Int32(0)
    okw = Int32(1)
    while go == 1:
        ok = Int32(1)
        if (warp == 0) & (lane < nlive):
            v = cute.arch.load(HHF.iterator + (off + lane), Int32, sem="acquire", scope="gpu")
            ok = Int32(1) if v != 0 else Int32(0)
        if warp == 0:
            okw = cute.arch.warp_redux_sync(ok, "and")
            if tid == 0:
                st2[slot] = okw
        cute.arch.barrier()
        go = Int32(0) if st2[slot] == 1 else Int32(1)
        cute.arch.barrier()
        if cutlass.const_expr(RS_SPIN_MAX > 0):
            spins = spins + 1
            if spins > Int32(RS_SPIN_MAX):
                cute.arch.inline_ptx("trap;")
    return v


class TopKSample(TopKRSBase):
    """The sampling select (section comment above). Arguments as TopKRSFused: P = the pass's output (keys for rows with
    positions[m] >= SS_KEYS_MIN, digit planes below: Int32 [M * cap]), pos, sel, HHF (counts | diag | samples -- zeroed by
    the pass -- | candidate regions), KV (unused, kept for the launch signature)."""
    THREADS = 1024
    TB = 8192                                                     # tokens per block of a long row (8 per thread)
    KPT_L = 8
    KPT_S = 16                                                    # keys per thread of a single-block row (<= 16384 tokens)
    SHORT_MAX = 16384
    CPB = 4096                                                    # candidate capacity of one block's region
    CAP = 8192                                                    # fix-up capacity of a row (8 per thread)
    KPT_F = 8

    def __init__(self, M: int, cap: int, topk: int):
        super().__init__(M, cap, topk)
        assert cap % self.TB == 0 and cap > self.SHORT_MAX and topk % self.THREADS == 0 and topk <= self.CAP
        assert self.TB == self.THREADS * self.KPT_L and self.SHORT_MAX == self.THREADS * self.KPT_S
        assert self.CAP == self.THREADS * self.KPT_F and (self.KPT_L * 4) == SS_STRIDE and self.KPT_S == SS_STRIDE_S
        assert SS_KEYS_MIN < self.SHORT_MAX and topk <= SS_KEYS_MIN
        self.NB = cap // self.TB                                  # blocks per row (16 at capacity 131072)
        assert self.NB <= WARP, 'the poll uses one lane per block'
        assert self.M * self.NB <= 148, 'the poll needs every live block resident (148 SMs, one 1024-thread block each)'
        self.NS = cap // SS_STRIDE                                # sample slots per row
        assert self.NS <= self.THREADS * 4, 'four samples per thread'
        mu = topk // SS_STRIDE
        self.R = mu + 4 * int(round(mu ** 0.5))                   # the pivot's rank among a long row's samples (96 at k = 2048)
        mus = topk // SS_STRIDE_S
        self.RS = mus + 4 * int(round(mus ** 0.5))                # ... among a single-block row's samples (172)
        assert self.R <= self.SHORT_MAX // SS_STRIDE and self.RS <= SS_KEYS_MIN // SS_STRIDE_S + 1
        self.short = TopK3PrefixZero(M, cap, topk)                # rows of <= SS_KEYS_MIN tokens: TopK3's body over the planes
        assert self.short.BLOCK == self.THREADS
        # HHF layout (ints): the pass zeroes [0, ZERO_TOTAL); the candidate regions are written before they are read
        self.CNT_OFF = 0                                          # tagged candidate counts, one per (row, block)
        self.SYNC_OFF = M * WARP                                  # 16 spare ints (t5q_diag record at SYNC_OFF + 8)
        self.SMP_OFF = self.SYNC_OFF + 16                         # the sample keys (0 = not yet written this call)
        self.ZERO_TOTAL = self.SMP_OFF + M * self.NS
        self.CAND_OFF = self.ZERO_TOTAL
        self.TOTAL = self.CAND_OFF + M * self.NB * self.CPB * 2   # region of (row, block): CPB keys then CPB tokens
        assert self.SMP_OFF % 4 == 0 and self.CAND_OFF % 4 == 0 and (self.CPB * 2) % 4 == 0

    @cute.jit
    def __call__(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, HHF: cute.Tensor, KV: cute.Tensor, stream):
        self.kernel(P, pos, sel, HHF).launch(grid=[self.M * self.NB, 1, 1], block=[self.THREADS, 1, 1],
                                             stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, P: cute.Tensor, pos: cute.Tensor, sel: cute.Tensor, HHF: cute.Tensor):
        bidx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        m = bidx // self.NB
        blk = bidx - m * self.NB
        px = pos[m].to(Int32)                                     # the graph input, before the wait
        nlive = px // self.TB + 1                                 # live blocks of this row
        if px < self.SHORT_MAX:
            nlive = Int32(1)
        if blk >= nlive:
            cute.arch.inline_ptx("exit;")                         # dead block: exits before the wait (counts as triggered)
        pdl_start()
        smem = cutlass.utils.SmemAllocator()
        hist = smem.allocate_tensor(Int32, cute.make_layout((2 * 256,)), byte_alignment=16)    # double-buffered 256-bin histogram
        cands = smem.allocate_tensor(Int32, cute.make_layout((2 * self.CAP,)), byte_alignment=16)   # single-block candidates: keys | tokens
        stp = smem.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)     # the pivot select's decisions
        stf = smem.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)     # the fix-up / fallback select's
        st2 = smem.allocate_tensor(Int32, cute.make_layout((16,)), byte_alignment=16)    # polls, counts, streaming bases
        cnts = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=16)
        offs = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=16)
        bufs = [smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8) for _ in range(6)]
        keff = (px + 1) if (px + 1) < self.topk else Int32(self.topk)
        if px + 1 <= self.topk:
            # forced row: every token is selected, in token order
            for j in cutlass.range_constexpr(self.topk // self.THREADS):
                slot = tid + j * self.THREADS
                sel[m * self.topk + slot] = slot if slot <= px else Int32(-1)
        elif px < SS_KEYS_MIN:
            self.short.body_m(P, pos, sel, m)                     # TopK3PrefixZero's select over the planes, verbatim
        elif px < self.SHORT_MAX:
            self.single(P, sel, m, px, keff, hist, cands, stp, stf, st2, bufs)
        else:
            self.multi(P, sel, HHF, m, blk, px, keff, nlive, hist, stp, stf, st2, cnts, offs, bufs)

    @cute.jit
    def single(self, P: cute.Tensor, sel: cute.Tensor, m: Int32, px: Int32, keff: Int32, hist: cute.Tensor,
               cands: cute.Tensor, stp: cute.Tensor, stf: cute.Tensor, st2: cute.Tensor, bufs):
        """A row of 8193..16384 tokens: one block, 16 consecutive keys per thread; the sampling select in shared memory."""
        tid, _, _ = cute.arch.thread_idx()
        U = cutlass.Uint32
        t0 = tid * self.KPT_S
        nv = px + 1 - t0
        nv = Int32(0) if nv < 0 else (Int32(self.KPT_S) if nv > self.KPT_S else nv)
        _rs_push('stage')
        kr = cute.make_rmem_tensor((self.KPT_S,), Int32)
        src = cute.make_tensor((P.iterator + (m * self.cap + t0)).align(16), cute.make_layout((self.KPT_S,)))
        cute.autovec_copy(src, kr)
        _rs_pop()
        vm = (Int32(1) << nv) - 1
        # the pivot: the RS-th largest of the row's samples (token tid * 16 of every live thread), 16-bit prefix
        _rs_push('pivot')
        ks = cute.make_rmem_tensor((1,), Int32)
        ks[0] = kr[0]
        vs = Int32(1) if nv > 0 else Int32(0)
        pp, _ = _ss_select(ks, vs, Int32(self.RS), 1, 2, hist, stp)
        pivot = pp << U(16)
        _rs_pop()
        # candidates (key >= pivot) compacted in token order into shared memory
        _rs_push('compact')
        cm = Int32(0)
        for j in cutlass.range_constexpr(self.KPT_S):
            ok = (((vm >> j) & 1) == 1) & (kr[j].bitcast(U) >= pivot)
            cm = cm | (Int32(1 << j) if ok else Int32(0))
        cnt = cute.arch.popc(cm.bitcast(U)).to(Int32)
        off = _block_prefix(cnt, bufs[0])
        if tid == self.THREADS - 1:
            st2[8] = off + cnt
        o = off
        for j in cutlass.range_constexpr(self.KPT_S):
            if ((cm >> j) & 1) == 1:
                if o < self.CAP:
                    cands[o] = kr[j]
                    cands[self.CAP + o] = t0 + j
                o = o + 1
        cute.arch.barrier()
        C = st2[8]
        _rs_pop()
        if (C < keff) | (C > self.CAP):
            # fallback: the exact select over the 16 keys per thread directly (never the common path)
            _rs_push('fallback')
            cut, need_eq = _ss_select(kr, vm, keff, self.KPT_S, 4, hist, stf)
            gt, eq = _ss_flags(kr, vm, self.KPT_S, cut)
            _ss_emit(gt, eq, self.KPT_S, need_eq, Int32(0), Int32(0), sel, m * self.topk, t0, kr, True, bufs[1], bufs[2])
            _rs_pop()
        else:
            _rs_push('select')
            kf = cute.make_rmem_tensor((self.KPT_F,), Int32)
            tf = cute.make_rmem_tensor((self.KPT_F,), Int32)
            vf = Int32(0)
            for i in cutlass.range_constexpr(self.KPT_F):
                g = tid * self.KPT_F + i
                ok = g < C
                gi = g if ok else Int32(0)
                kf[i] = cands[gi] if ok else Int32(0)
                tf[i] = cands[self.CAP + gi] if ok else Int32(0)
                vf = vf | (Int32(1 << i) if ok else Int32(0))
            cut, need_eq = _ss_select(kf, vf, keff, self.KPT_F, 4, hist, stf)
            _rs_pop()
            _rs_push('emit')
            gt, eq = _ss_flags(kf, vf, self.KPT_F, cut)
            _ss_emit(gt, eq, self.KPT_F, need_eq, Int32(0), Int32(0), sel, m * self.topk, Int32(0), tf, False,
                     bufs[1], bufs[2])
            _rs_pop()

    @cute.jit
    def multi(self, P: cute.Tensor, sel: cute.Tensor, HHF: cute.Tensor, m: Int32, blk: Int32, px: Int32, keff: Int32,
              nlive: Int32, hist: cute.Tensor, stp: cute.Tensor, stf: cute.Tensor, st2: cute.Tensor, cnts: cute.Tensor,
              offs: cute.Tensor, bufs):
        """A row of > 16384 tokens: nlive blocks of 8192 consecutive tokens (8 per thread), two device-scope phases."""
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        U = cutlass.Uint32
        t0 = blk * self.TB + tid * self.KPT_L
        nv = px + 1 - t0
        nv = Int32(0) if nv < 0 else (Int32(self.KPT_L) if nv > self.KPT_L else nv)
        _rs_push('stage')
        kr = cute.make_rmem_tensor((self.KPT_L,), Int32)
        src = cute.make_tensor((P.iterator + (m * self.cap + t0)).align(16), cute.make_layout((self.KPT_L,)))
        cute.autovec_copy(src, kr)
        _rs_pop()
        vm = (Int32(1) << nv) - 1
        # phase 1: the fixed-stride sample (token t0 of every fourth thread: t0 % 32 == 0); a key is never 0 and the pass
        # zeroed the buffer, so the readers below spin on their own words -- no flag, no release, no separate poll
        _rs_push('sample')
        if ((tid & 3) == 0) & (nv > 0):
            HHF[self.SMP_OFF + m * self.NS + t0 // SS_STRIDE] = kr[0]
        _rs_pop()
        _rs_push('swait')
        ns = px // SS_STRIDE + 1
        nvs = ns - tid * 4
        nvs = Int32(0) if nvs < 0 else (Int32(4) if nvs > 4 else nvs)
        sptr = (HHF.iterator + (self.SMP_OFF + m * self.NS + tid * 4)).toint()
        s0 = Int32(0)
        s1 = Int32(0)
        s2 = Int32(0)
        s3 = Int32(0)
        go = Int32(1)
        spins = Int32(0)
        while go == 1:
            s0, s1, s2, s3 = cute.arch.inline_ptx(LD_V4_GPU, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[sptr])
            ok = ((nvs < 1) | (s0 != 0)) & ((nvs < 2) | (s1 != 0)) & ((nvs < 3) | (s2 != 0)) & ((nvs < 4) | (s3 != 0))
            go = Int32(0) if ok else Int32(1)
            if cutlass.const_expr(RS_SPIN_MAX > 0):
                spins = spins + 1
                if spins > Int32(RS_SPIN_MAX):
                    cute.arch.inline_ptx("trap;")
        ks = cute.make_rmem_tensor((4,), Int32)
        ks[0] = s0
        ks[1] = s1
        ks[2] = s2
        ks[3] = s3
        vs = (Int32(1) << nvs) - 1
        _rs_pop()
        # the pivot: the 16-bit prefix of the R-th largest sample, identical in every block of the row
        _rs_push('pivot')
        pp, _ = _ss_select(ks, vs, Int32(self.R), 4, 2, hist, stp)
        pivot = pp << U(16)
        _rs_pop()
        # phase 2: candidates (key >= pivot) compacted in token order into this block's region, the tagged count published
        _rs_push('compact')
        cm = Int32(0)
        for j in cutlass.range_constexpr(self.KPT_L):
            ok = (((vm >> j) & 1) == 1) & (kr[j].bitcast(U) >= pivot)
            cm = cm | (Int32(1 << j) if ok else Int32(0))
        cnt = cute.arch.popc(cm.bitcast(U)).to(Int32)
        off = _block_prefix(cnt, bufs[0])
        if tid == self.THREADS - 1:
            st2[8] = off + cnt
        rbase = self.CAND_OFF + (m * self.NB + blk) * (self.CPB * 2)
        o = off
        for j in cutlass.range_constexpr(self.KPT_L):
            if ((cm >> j) & 1) == 1:
                if o < self.CPB:
                    HHF[rbase + o] = kr[j]
                    HHF[rbase + self.CPB + o] = t0 + j
                o = o + 1
        cute.arch.barrier()
        total = st2[8]
        if tid == 0:
            cute.arch.store(HHF.iterator + (self.CNT_OFF + m * WARP + blk), total | Int32(SS_TAG), sem="release", scope="gpu")
        _rs_pop()
        if blk != 0:
            cute.arch.inline_ptx("exit;")                         # published; block 0 finishes the row
        _rs_push('poll2')
        v = _ss_poll(HHF, self.CNT_OFF + m * WARP, nlive, st2, 1)
        # warp 0: the live blocks' counts, their exclusive prefix (candidate order = block order = token order), the total
        c = (v & Int32(SS_MASK)) if lane < nlive else Int32(0)
        pre = Int32(0)
        tot = c
        for b in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_bfly(tot, offset=1 << b, mask=-1, mask_and_clamp=31)
            pre = pre + (other if (lane & (1 << b)) != 0 else 0)
            tot = tot + other
        if warp == 0:
            cnts[lane] = c
            offs[lane] = pre
            bad = cute.arch.warp_redux_sync(Int32(1) if c > self.CPB else Int32(0), "add")
            if tid == 0:
                st2[9] = tot
                st2[10] = bad
        cute.arch.barrier()
        _rs_pop()
        C = st2[9]
        bad = st2[10]
        fb = (C < keff) | (C > self.CAP) | (bad != 0)
        if cutlass.const_expr(SS_FORCE):
            fb = True
        if fb:
            _rs_push('fallback')
            self.fallback(P, sel, m, px, keff, hist, stf, st2, bufs)
            _rs_pop()
        else:
            _rs_push('gather')
            ends = []
            ofs = []
            for bb in cutlass.range_constexpr(self.NB):
                ends.append(offs[bb] + cnts[bb])
                ofs.append(offs[bb])
            kf = cute.make_rmem_tensor((self.KPT_F,), Int32)
            tf = cute.make_rmem_tensor((self.KPT_F,), Int32)
            vf = Int32(0)
            for i in cutlass.range_constexpr(self.KPT_F):
                g = tid * self.KPT_F + i
                ok = g < C
                b = Int32(0)
                for bb in cutlass.range_constexpr(self.NB):
                    b = b + (Int32(1) if (ends[bb] <= g) else Int32(0))
                ob = Int32(0)
                for bb in cutlass.range_constexpr(self.NB):
                    ob = ofs[bb] if b == bb else ob
                bsel = b if ok else Int32(0)
                idx = (g - ob) if ok else Int32(0)
                src_i = self.CAND_OFF + (m * self.NB + bsel) * (self.CPB * 2) + idx
                kv_ = HHF[src_i]
                tv_ = HHF[src_i + self.CPB]
                kf[i] = kv_ if ok else Int32(0)
                tf[i] = tv_ if ok else Int32(0)
                vf = vf | (Int32(1 << i) if ok else Int32(0))
            _rs_pop()
            _rs_push('select')
            cut, need_eq = _ss_select(kf, vf, keff, self.KPT_F, 4, hist, stf)
            _rs_pop()
            _rs_push('emit')
            gt, eq = _ss_flags(kf, vf, self.KPT_F, cut)
            _ss_emit(gt, eq, self.KPT_F, need_eq, Int32(0), Int32(0), sel, m * self.topk, Int32(0), tf, False,
                     bufs[1], bufs[2])
            _rs_pop()

    @cute.jit
    def fallback(self, P: cute.Tensor, sel: cute.Tensor, m: Int32, px: Int32, keff: Int32, hist: cute.Tensor,
                 stf: cute.Tensor, st2: cute.Tensor, bufs):
        """The exact select of a long row by ONE block streaming all its keys from P (16 per thread per chunk of 16384
        tokens): four radix levels, then a token-order emission pass. Slow (one read of the row per level + the emission
        pass), always correct, bounded; the sampling path's safety net."""
        tid, _, _ = cute.arch.thread_idx()
        U = cutlass.Uint32
        N = px + 1
        nch = (N + self.SHORT_MAX - 1) // self.SHORT_MAX
        kr = cute.make_rmem_tensor((self.KPT_S,), Int32)
        if tid < 256:
            hist[tid] = 0
        cute.arch.barrier()
        prefix = U(0)
        nd = keff
        for L in cutlass.range_constexpr(4):
            hb = Int32(L & 1)
            for c in cutlass.range(nch):
                t0 = c * self.SHORT_MAX + tid * self.KPT_S
                nv = N - t0
                nv = Int32(0) if nv < 0 else (Int32(self.KPT_S) if nv > self.KPT_S else nv)
                ta = t0 if (t0 + self.KPT_S) <= self.cap else Int32(0)
                src = cute.make_tensor((P.iterator + (m * self.cap + ta)).align(16), cute.make_layout((self.KPT_S,)))
                cute.autovec_copy(src, kr)
                for j in cutlass.range_constexpr(self.KPT_S):
                    k = kr[j].bitcast(U)
                    ok = j < nv
                    if cutlass.const_expr(L > 0):
                        ok = ok & ((k >> U(32 - 8 * L)) == prefix)
                    if ok:
                        dig = ((k >> U(24 - 8 * L)) & U(0xFF)).bitcast(Int32)
                        cute.arch.atomic_add(hist.iterator + (hb * 256 + dig), Int32(1), sem="relaxed", scope="cta")
            cute.arch.barrier()
            _ss_decide(hist, hb, stf, L, nd)
            prefix = (prefix << U(8)) | stf[2 * L].bitcast(U)
            nd = stf[2 * L + 1]
        cut = prefix
        need_eq = nd
        base_out = Int32(0)
        base_eq = Int32(0)
        for c in cutlass.range(nch):
            t0 = c * self.SHORT_MAX + tid * self.KPT_S
            nv = N - t0
            nv = Int32(0) if nv < 0 else (Int32(self.KPT_S) if nv > self.KPT_S else nv)
            ta = t0 if (t0 + self.KPT_S) <= self.cap else Int32(0)
            src = cute.make_tensor((P.iterator + (m * self.cap + ta)).align(16), cute.make_layout((self.KPT_S,)))
            cute.autovec_copy(src, kr)
            vm = (Int32(1) << nv) - 1
            gt, eq = _ss_flags(kr, vm, self.KPT_S, cut)
            out_end, eq_end = _ss_emit(gt, eq, self.KPT_S, need_eq, base_eq, base_out, sel, m * self.topk, t0, kr, True,
                                       bufs[1], bufs[2])
            if tid == self.THREADS - 1:
                st2[11] = out_end                                 # the last thread's end = the block's output count so far
                st2[12] = base_eq + eq_end                        # ties seen so far (base + this chunk's)
            cute.arch.barrier()
            base_out = st2[11]
            base_eq = st2[12]
            cute.arch.barrier()


class TopKRS3Hist(TopKRSBase):
    """Level l of the 3-level select: smem-first RS3_BINS[l]-bin histogram of the level's digit over the tokens whose
    higher key bits equal the accumulated prefix (level 0: every valid token), with the previous level's decide as a
    prologue (levels 1 and 2). Flushes only the nonzero bins (global atomicAdd, counts only: commutative)."""

    def __init__(self, M: int, cap: int, topk: int, level: int):
        super().__init__(M, cap, topk)
        assert level in (0, 1, 2)
        self.level = level
        self.nbins = RS3_BINS[level]
        self.nread = (8, 12, 16)[level]      # plane words loaded per tile (16-byte multiples covering the level)
        assert self.nread >= sum(RS3_WORDS[:level + 1])

    @cute.jit
    def __call__(self, P: cute.Tensor, pos: cute.Tensor, CUT2: cute.Tensor, HH: cute.Tensor, stream):
        self.kernel(P, pos, CUT2, HH).launch(grid=[self.M * self.NB, 1, 1], block=[self.THREADS, 1, 1],
                                             stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, P: cute.Tensor, pos: cute.Tensor, CUT2: cute.Tensor, HH: cute.Tensor):
        bidx, _, _ = cute.arch.block_idx()
        self.hist_body(P, pos, CUT2, HH, bidx)

    @cute.jit
    def hist_body(self, P: cute.Tensor, pos: cute.Tensor, CUT2: cute.Tensor, HH: cute.Tensor, bidx: Int32):
        tid, _, _ = cute.arch.thread_idx()
        mx = bidx // self.NB
        # past the live prefix: no histogram contribution; the prologue's CUT2 stores are duplicates of block 0's
        px = selection_gate(pos, mx, (bidx - mx * self.NB) * self.THREADS * 16)
        U = cutlass.Uint32
        smem = cutlass.utils.SmemAllocator()
        hist = smem.allocate_tensor(Int32, cute.make_layout((self.nbins,)), byte_alignment=16)
        dbuf = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        bc = smem.allocate_tensor(Int32, cute.make_layout((1,)), byte_alignment=8)
        for j in cutlass.range_constexpr(self.nbins // self.THREADS):
            hist[j * self.THREADS + tid] = 0
        m = bidx // self.NB
        blk = bidx - m * self.NB
        pc = Int32(0)
        if cutlass.const_expr(self.level > 0):
            _rs3_prologue(self, HH, pos, CUT2, m, px, dbuf, bc)
        cute.arch.barrier()
        if cutlass.const_expr(self.level > 0):
            pc = bc[0]
        tile = blk * self.THREADS + tid
        if tile < self.tiles:
            rw = cute.make_rmem_tensor((self.nread,), Int32)
            src = cute.make_tensor((P.iterator + (m * self.tiles + tile) * 16).align(16),
                                   cute.make_layout((self.nread,)))
            cute.autovec_copy(src, rw)
            ws = []
            for r in cutlass.range_constexpr(self.nread):
                ws.append(rw[r].bitcast(U))
            first = sum(RS3_WORDS[:self.level])
            for c in cutlass.range_constexpr(16):
                if tile * 16 + c <= px:
                    dig = _rs3_digit(ws, c, first, RS3_WORDS[self.level])
                    if cutlass.const_expr(self.level == 0):
                        cute.arch.atomic_add(hist.iterator + dig.bitcast(Int32), Int32(1), sem="relaxed", scope="cta")
                    else:
                        pref = _rs3_digit(ws, c, 0, first)
                        if pref.bitcast(Int32) == pc:
                            cute.arch.atomic_add(hist.iterator + dig.bitcast(Int32), Int32(1), sem="relaxed", scope="cta")
        cute.arch.barrier()
        for j in cutlass.range_constexpr(self.nbins // self.THREADS):
            v = hist[j * self.THREADS + tid]
            if v != 0:
                cute.arch.atomic_add(HH.iterator + (m * RS3_HB + RS3_OFF[self.level] + j * self.THREADS + tid), v,
                                     sem="relaxed", scope="gpu")


class TopKRS3Hist0K(TopKRS3Hist):
    """rs3 + shortk: the level-0 hist launch carries M extra 256-thread blocks, one per row, that run the whole
    select of a SHORT row (positions[m] < 16384: its <= 1024 plane tiles, TopK3M with TPT = 4 over the full-capacity
    plane stride) and exit otherwise; the histogram blocks of a short row exit (SHORTK, selection_gate), as do that
    row's blocks of every later selection launch (short_topk_exit). No launch is added: the graph keeps 6 selection
    launches at every prefix. Same select as TopK3 / TopK3M (same digit planes, same tie rule, token-order emission)."""

    def __init__(self, M: int, cap: int, topk: int):
        super().__init__(M, cap, topk, 0)
        assert cap > 16384
        self.short = TopK3M(M, 16384, topk, block=self.THREADS, stride_cap=cap)

    @cute.jit
    def __call__(self, P: cute.Tensor, pos: cute.Tensor, CUT2: cute.Tensor, HH: cute.Tensor, sel: cute.Tensor, stream):
        self.kernel(P, pos, CUT2, HH, sel).launch(grid=[self.M * self.NB + self.M, 1, 1], block=[self.THREADS, 1, 1],
                                                  stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, P: cute.Tensor, pos: cute.Tensor, CUT2: cute.Tensor, HH: cute.Tensor, sel: cute.Tensor):
        bidx, _, _ = cute.arch.block_idx()
        if bidx < self.M * self.NB:
            self.hist_body(P, pos, CUT2, HH, bidx)
        else:
            m = bidx - self.M * self.NB
            if cutlass.const_expr(PREW == 2):
                px = pos[m].to(Int32)
                if px >= 16384:
                    cute.arch.inline_ptx("exit;")          # a long row: the radix chain selects it
                pdl_start()
            else:
                px = pos_then_pdl_start(pos, m)
                if px >= 16384:
                    cute.arch.inline_ptx("exit;")
            self.short.body(P, pos, sel, m)


class TopKRS3Decide(TopKRSBase):
    """The final decide (level 2, 4096 bins, one 256-thread block per row): the crossing digit completes the 32-bit
    cut; CUT[0] = cut >> 16, CUT[2] = cut & 0xFFFF, CUT[3] = need_eq -- the contract TopKRSCountM / TopKRSEmitF read."""
    BLOCK = 256

    def __init__(self, M: int, cap: int, topk: int):
        super().__init__(M, cap, topk)

    @cute.jit
    def __call__(self, HH: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, CUT2: cute.Tensor, stream):
        self.kernel(HH, pos, CUT, CUT2).launch(grid=[self.M, 1, 1], block=[self.BLOCK, 1, 1],
                                               stream=stream, use_pdl=PDL and PDL_TOPK)

    @cute.kernel
    def kernel(self, HH: cute.Tensor, pos: cute.Tensor, CUT: cute.Tensor, CUT2: cute.Tensor):
        m, _, _ = cute.arch.block_idx()
        px = selection_gate(pos, m, Int32(0))                # one block per row: never past the prefix
        smem = cutlass.utils.SmemAllocator()
        dbuf = smem.allocate_tensor(Int32, cute.make_layout((WARP,)), byte_alignment=8)
        U = cutlass.Uint32
        need0 = CUT2[m * 4 + 3]
        found, b, need = _rs3_decide_body(HH, m * RS3_HB + RS3_OFF[2], RS3_BINS[2], need0, dbuf)
        if found:
            cut = (CUT2[m * 4 + 2].bitcast(U) << U(RS3_BITS[2])) | b.bitcast(U)
            CUT[m * 4 + 0] = ((cut >> U(16)) & U(0xFFFF)).bitcast(Int32)
            CUT[m * 4 + 2] = (cut & U(0xFFFF)).bitcast(Int32)
            CUT[m * 4 + 3] = need


@cute.jit
def zero_hh(HH: cute.Tensor, bidx: Int32, tid: Int32, blocks: cutlass.Constexpr[int], threads: cutlass.Constexpr[int],
            n: cutlass.Constexpr[int], off: cutlass.Constexpr[int] = 0):
    """rs3: the score pass zeroes the M * RS3_HB histogram ints (grid-strided so every grid shape covers them). Sound
    before the PDL wait: the previous call's consumers of HH are complete, and this call's first consumer (hist0)
    waits on this grid's completion."""
    if cutlass.const_expr(n > 0):
        for i in cutlass.range_constexpr((n + blocks * threads - 1) // (blocks * threads)):
            idx = (i * blocks + bidx) * threads + tid
            if idx < n:
                HH[off + idx] = 0


@cute.jit
def zero_hh_seg(HH: cute.Tensor, bidx: Int32, tid: Int32, blocks: cutlass.Constexpr[int], threads: cutlass.Constexpr[int],
                rows: cutlass.Constexpr[int], row_stride: cutlass.Constexpr[int], seg_off: cutlass.Constexpr[int],
                seg_n: cutlass.Constexpr[int]):
    if cutlass.const_expr(rows * seg_n > 0):
        n = rows * seg_n
        for i in cutlass.range_constexpr((n + blocks * threads - 1) // (blocks * threads)):
            idx = (i * blocks + bidx) * threads + tid
            if idx < n:
                r = idx // seg_n
                HH[r * row_stride + seg_off + (idx - r * seg_n)] = 0


# --------------------------------------------------------------------------- BF16 GEMM (warp-level BF16 MMA, FP32 accumulate)
# mma.sync.aligned.m16n8k16 with BF16 operands and FP32 accumulators: A = 16 weight rows x 16, B = 8 activation
# rows x 16. Same structure as the FP8 linear; `segs` warps per block split the K loop (each warp accumulates
# K / segs columns) and their partial sums are combined through shared memory in a fixed order.
BF_K = 16
SFOLD_GROUP = 4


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

    def __init__(self, batch: int, n_out: int, K: int, interleave: int = 0):
        assert n_out % MMA_ROWS_A == 0 and K % BF_K == 0
        self.batch, self.tiles, self.KB, self.n_out, self.K = batch, n_out // MMA_ROWS_A, K // BF_K, n_out, K
        self.interleave = int(interleave)
        assert self.interleave == 0 or self.KB % self.interleave == 0, 'interleave: n_chunks must divide KB'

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
        kbp = kb
        if cutlass.const_expr(self.interleave > 0):
            kbp = (kb % self.interleave) * (self.KB // self.interleave) + kb // self.interleave
        dst = cute.make_tensor(Wp.iterator + ((bt * self.KB + kbp) * WARP + tidx) * 8, cute.make_layout(((2, 2, 2), 1, 1)))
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


class PackRowsBf16:
    """Row-major BF16 ``X[rows, K]`` -> one or more lane-packed MMA B tiles.

    The final tile is padded with zero rows in the packed operand, so a caller
    can pack a short m6 input without a separate PyTorch copy into an 8-row
    scratch buffer.  The element mapping is the same as PackActBf16, written
    explicitly so the row predicate applies before an out-of-range load.
    """

    def __init__(self, batch: int, width: int, rows: int, pf_slices: int = 0, pf_slice_elems: int = 0, pf_lines: int = 0,
                 pf_table: int = 0):
        assert width % BF_K == 0 and 1 <= rows <= batch * MMA_ROWS_B
        self.batch, self.chunks, self.width, self.rows = batch, width // BF_K, width, rows
        self.pf_table = int(pf_table)
        self.pf_slices, self.pf_slice_elems, self.pf_lines = int(pf_slices), int(pf_slice_elems), int(pf_lines)
        self.pf = self.pf_slices > 0 and self.pf_lines > 0

    @cute.jit
    def __call__(self, source: cute.Tensor, packed: cute.Tensor, stream):
        self.kernel(source, packed, packed).launch(grid=[self.batch, self.chunks, 1], block=[WARP, 1, 1], stream=stream, use_pdl=PDL)

    @cute.jit
    def call_pf(self, source: cute.Tensor, packed: cute.Tensor, W: cute.Tensor, stream):
        """pack_pf form: `W` = the packed qkv weights (PackWeightBf16's layout, the GEMM's A operand), prefetched into L2."""
        self.kernel(source, packed, W).launch(grid=[self.batch, self.chunks, 1], block=[WARP, 1, 1], stream=stream, use_pdl=PDL)

    @cute.jit
    def call_pft(self, source: cute.Tensor, packed: cute.Tensor, T: cute.Tensor, stream):
        """pf_table form: `T` Int64 [pf_table] = the 64 KB-chunk addresses prefetched into L2 (one bulk prefetch per chunk)."""
        self.kernel_pft(source, packed, T).launch(grid=[self.batch, self.chunks, 1], block=[WARP, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel_pft(self, source: cute.Tensor, packed: cute.Tensor, T: cute.Tensor):
        lane = cute.arch.lane_idx()
        batch_idx, chunk, _ = cute.arch.block_idx()
        G = self.batch * self.chunks
        g = batch_idx * self.chunks + chunk
        for i in cutlass.range_constexpr((self.pf_table + G - 1) // G):
            idx = g + i * G
            if (idx < Int32(self.pf_table)) & (lane == 0):
                l2_prefetch_chunk(T[idx])                        # constant weights: before the wait, fire-and-forget
        pdl_start()
        self._pack(source, packed, batch_idx, chunk, lane)

    @cute.kernel
    def kernel(self, source: cute.Tensor, packed: cute.Tensor, W: cute.Tensor):
        pdl_start()
        lane = cute.arch.lane_idx()
        batch_idx, chunk, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.pf and PACK_PF_EARLY):
            self.prefetch_w(W, batch_idx, chunk, lane)
        self._pack(source, packed, batch_idx, chunk, lane)
        if cutlass.const_expr(self.pf and not PACK_PF_EARLY):
            self.prefetch_w(W, batch_idx, chunk, lane)         # after the packer's own loads / stores (fire-and-forget: no wait)

    @cute.jit
    def _pack(self, source: cute.Tensor, packed: cute.Tensor, batch_idx: Int32, chunk: Int32, lane: Int32):
        row = batch_idx * MMA_ROWS_B + lane // 4
        column = (lane & 3) * 2
        output_offset = (batch_idx * self.chunks + chunk) * WARP * 4 + lane * 4
        for half in cutlass.range_constexpr(2):
            for pair in cutlass.range_constexpr(2):
                element = chunk * BF_K + column + pair + half * 8
                packed[output_offset + pair + half * 2] = source[row * self.width + element] if row < self.rows else BFloat16(0.0)

    @cute.jit
    def prefetch_w(self, W: cute.Tensor, batch_idx: Int32, chunk: Int32, lane: Int32):
        """pack_pf: grid-strided over the pf_slices x pf_lines lines: thread g of the batch x chunks x 32 takes lines g, g + G, ..."""
        G = self.batch * self.chunks * WARP
        L = self.pf_slices * self.pf_lines
        g = (batch_idx * self.chunks + chunk) * WARP + lane
        for i in cutlass.range_constexpr((L + G - 1) // G):
            idx = i * G + g
            if idx < L:
                sl = idx // self.pf_lines
                ln = idx - sl * self.pf_lines
                cute.arch.inline_ptx("prefetch.global.L2 [{$r0}];",
                                     read_only_args=[(W.iterator + (sl * self.pf_slice_elems + ln * 64)).toint()])


class PackRowsBf16W(PackRowsBf16):

    def __init__(self, batch: int, width: int, rows: int, warps: int):
        super().__init__(batch, width, rows)
        assert 1 <= warps <= 32
        self.warps = warps
        self.nblk = (self.batch * self.chunks + warps - 1) // warps

    @cute.jit
    def __call__(self, source: cute.Tensor, packed: cute.Tensor, stream):
        self.kernel(source, packed, packed).launch(grid=[self.nblk, 1, 1], block=[WARP * self.warps, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, source: cute.Tensor, packed: cute.Tensor, W: cute.Tensor):
        pdl_start()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        bidx, _, _ = cute.arch.block_idx()
        flat = bidx * self.warps + warp                             # (batch_idx, chunk) flattened
        if flat < self.batch * self.chunks:
            batch_idx = flat // self.chunks
            chunk = flat - batch_idx * self.chunks
            row = batch_idx * MMA_ROWS_B + lane // 4
            column = (lane & 3) * 2
            output_offset = (batch_idx * self.chunks + chunk) * WARP * 4 + lane * 4
            for half in cutlass.range_constexpr(2):
                for pair in cutlass.range_constexpr(2):
                    element = chunk * BF_K + column + pair + half * 8
                    packed[output_offset + pair + half * 2] = source[row * self.width + element] if row < self.rows else BFloat16(0.0)


FPACK_STRIDE = 32                                                  # ints between FusedPackQkv's counters: one 128-byte line each


class FusedPackQkv:
    """    Why: the packer was the first kernel of the call (384 one-warp blocks, 1.6 us) and the qkv linear could only launch
    after every packer block had triggered, 0.7 us later (CUPTI, results/flame-t17/t4-timeline-ship3: gap +0.74) -- 2.3
    us before the first weight byte streams. Here the weight stream starts with the call and the packer runs under it.
    Scheduling: the packer blocks have the LOWEST indices (dispatched first), need no shared memory and one warp each,
    and three GEMM blocks leave 1 024 registers on an SM -- room for a packer warp (asserted) -- so a spinning GEMM block
    can never starve a packer block.
    """

    def __init__(self, gem: Bf16Gemm, hidden: int, rows: int):
        assert gem.direct_width == 0 and gem.wseg > 1 and not gem.fold and not gem.ifold and not gem.sfold and \
            gem.pf_depth == 0 and not gem.force_ws, 'FusedPackQkv: the packed body_ws qkv linear'
        self.gem, self.hidden, self.rows = gem, hidden, rows
        self.warps = gem.warps
        self.rgroups, self.chunks = gem.rgroups, hidden // BF_K
        assert self.chunks == gem.KB
        self.per_rg = (self.chunks + self.warps - 1) // self.warps
        self.n_pack = self.rgroups * self.per_rg
        self.blocks = self.n_pack + gem.blocks
        # counters: one per row group (target = chunks), then `done`, each on its own 128-byte line (FPACK_STRIDE ints)
        self.NF = (self.rgroups + 1) * FPACK_STRIDE

    @cute.jit
    def __call__(self, x: cute.Tensor, Xp: cute.Tensor, Wp: cute.Tensor, Y: cute.Tensor, flags: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(x, Xp, Wp, Y, flags, tm).launch(grid=[self.blocks, 1, 1], block=[WARP * self.warps, 1, 1], stream=stream,
                                                    use_pdl=PDL)

    @cute.kernel
    def kernel(self, x: cute.Tensor, Xp: cute.Tensor, Wp: cute.Tensor, Y: cute.Tensor, flags: cute.Tensor, tm: cute.TiledMma):
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        if bidx < self.n_pack:
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_wait()                  # no programmatic predecessor in the graph: immediate
            rg = bidx // self.per_rg
            chunk = (bidx - rg * self.per_rg) * self.warps + warp
            if chunk < self.chunks:                              # warp-uniform
                row = rg * MMA_ROWS_B + lane // 4
                column = (lane & 3) * 2
                output_offset = (rg * self.chunks + chunk) * WARP * 4 + lane * 4
                for half in cutlass.range_constexpr(2):
                    for pair in cutlass.range_constexpr(2):
                        element = chunk * BF_K + column + pair + half * 8
                        Xp[output_offset + pair + half * 2] = x[row * self.hidden + element] if row < self.rows else BFloat16(0.0)
                cute.arch.sync_warp()                            # the warp's stores are ordered before lane 0's release
                if lane == 0:
                    cute.arch.red(flags.iterator + rg * FPACK_STRIDE, Int32(1), op="add", dtype=Int32, sem="release", scope="gpu")
        else:
            self.gem.body_ws(bidx - self.n_pack, Wp, Xp, Y, tm, self.gem.wseg, self.gem.wdepth, flags)
            if warp == 0:                                        # the last GEMM block resets the counters for the next replay
                cute.arch.sync_warp()
                old = Int32(0)
                if lane == 0:
                    old = cute.arch.atomic_add(flags.iterator + self.rgroups * FPACK_STRIDE, Int32(1), sem="acq_rel", scope="gpu")
                    if old == Int32(self.gem.blocks - 1):
                        for r in cutlass.range_constexpr(self.rgroups):
                            cute.arch.store(flags.iterator + r * FPACK_STRIDE, Int32(0), sem="relaxed", scope="gpu")
                        cute.arch.store(flags.iterator + self.rgroups * FPACK_STRIDE, Int32(0), sem="relaxed", scope="gpu")


class PackWeightBf16B:
    """Setup-only packing of BF16 output weights into eight-column MMA B tiles."""

    def __init__(self, outputs: int, width: int):
        assert outputs % MMA_ROWS_B == 0 and width % BF_K == 0
        self.outputs, self.width = outputs, width
        self.tiles, self.chunks = outputs // MMA_ROWS_B, width // BF_K

    @cute.jit
    def __call__(self, source: cute.Tensor, packed: cute.Tensor, stream):
        tiled_mma = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(source, packed, tiled_mma).launch(
            grid=[self.tiles, self.chunks, 1], block=[WARP, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, source: cute.Tensor, packed: cute.Tensor, tiled_mma: cute.TiledMma):
        pdl_start()
        lane = cute.arch.lane_idx()
        tile, chunk, _ = cute.arch.block_idx()
        thread_mma = tiled_mma.get_slice(lane)
        matrix = cute.make_tensor(source.iterator, cute.make_layout(
            (self.outputs, self.width), stride=(self.width, 1)))
        fragment = thread_mma.partition_B(cute.local_tile(matrix, (MMA_ROWS_B, BF_K), (tile, chunk)))
        destination = cute.make_tensor(
            packed.iterator + ((tile * self.chunks + chunk) * WARP + lane) * 4,
            cute.make_layout(((2, 2), 1, 1)))
        cute.basic_copy(fragment, destination)


class Bf16GemmPackedSwap:
    """Sixteen activation rows by sixteen output columns, with unchanged K segments."""

    def __init__(self, rows: int, outputs: int, width: int, segments: int):
        assert 8 < rows <= MMA_ROWS_A and outputs % MMA_ROWS_A == 0
        assert 1 <= segments <= WARP and width % (BF_K * segments) == 0
        self.rows, self.outputs, self.width, self.segments = rows, outputs, width, segments
        self.tiles, self.chunks = outputs // MMA_ROWS_A, width // BF_K
        self.segment_chunks = self.chunks // segments

    @cute.jit
    def __call__(self, weights: cute.Tensor, activation: cute.Tensor, output: cute.Tensor, stream):
        tiled_mma = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(weights, activation, output, tiled_mma).launch(
            grid=[self.tiles, 1, 1], block=[WARP * self.segments, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, weights: cute.Tensor, activation: cute.Tensor, output: cute.Tensor,
               tiled_mma: cute.TiledMma):
        lane, segment = cute.arch.lane_idx(), cute.arch.warp_idx()
        tile, _, _ = cute.arch.block_idx()
        thread_mma = tiled_mma.get_slice(lane)
        weight_fragments = []
        for chunk_offset in cutlass.range_constexpr(self.segment_chunks):
            chunk = segment * self.segment_chunks + chunk_offset
            for half in cutlass.range_constexpr(2):
                fragment = tiled_mma.make_fragment_B(thread_mma.partition_B(cute.make_tensor(
                    weights.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
                source = cute.make_tensor(
                    (weights.iterator + (((tile * 2 + half) * self.chunks + chunk) * WARP + lane) * 4).align(8),
                    cute.make_layout(((2, 2), 1, 1)))
                cute.autovec_copy(source, fragment)
                weight_fragments.append(fragment)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        accumulators = []
        for half in cutlass.range_constexpr(2):
            accumulator = tiled_mma.make_fragment_C(thread_mma.partition_C(cute.make_tensor(
                output.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
            accumulator.fill(0.0)
            accumulators.append(accumulator)
        activation_fragment = tiled_mma.make_fragment_A(thread_mma.partition_A(cute.make_tensor(
            activation.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
        for chunk_offset in cutlass.range_constexpr(self.segment_chunks):
            chunk = segment * self.segment_chunks + chunk_offset
            source = cute.make_tensor(
                (activation.iterator + (chunk * WARP + lane) * 8).align(16),
                cute.make_layout(((2, 2, 2), 1, 1)))
            cute.autovec_copy(source, activation_fragment)
            for half in cutlass.range_constexpr(2):
                cute.gemm(tiled_mma, accumulators[half], activation_fragment,
                          weight_fragments[chunk_offset * 2 + half], accumulators[half])
        allocator = cutlass.utils.SmemAllocator()
        partials = allocator.allocate_tensor(
            Float32, cute.make_layout((self.segments * 2 * WARP * 4,)), byte_alignment=16)
        for half in cutlass.range_constexpr(2):
            for element in cutlass.range_constexpr(4):
                partials[((segment * 2 + half) * WARP + lane) * 4 + element] = \
                    accumulators[half][((element & 1, element >> 1), 0, 0)]
        cute.arch.barrier()
        if segment == 0:
            coordinates = thread_mma.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
            for half in cutlass.range_constexpr(2):
                for element in cutlass.range_constexpr(4):
                    total = Float32(0.0)
                    for partial in cutlass.range_constexpr(self.segments):
                        total = total + partials[((partial * 2 + half) * WARP + lane) * 4 + element]
                    coordinate = coordinates[((element & 1, element >> 1), 0, 0)]
                    row, column = coordinate[0], tile * MMA_ROWS_A + half * MMA_ROWS_B + coordinate[1]
                    if row < self.rows:
                        output[row * self.outputs + column] = total.to(BFloat16)


PUSH_MC_ST_V4 = "multimem.st.relaxed.sys.global.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};"
PUSH_ST_V4 = "st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};"
PUSH_SANITIZE = ("{ .reg .pred p, q; .reg .b32 lo, hi; and.b32 lo, {$r0}, 0xffff; and.b32 hi, {$r0}, 0xffff0000; "
                 "setp.eq.u32 p, lo, 0x8000; setp.eq.u32 q, hi, 0x80000000; mov.b32 {$w0}, {$r0}; "
                 "@p and.b32 {$w0}, {$w0}, 0xffff0000; @q and.b32 {$w0}, {$w0}, 0x0000ffff; }")


@cute.jit
def push_sanitize(w: Int32) -> Int32:
    return cute.arch.inline_ptx(PUSH_SANITIZE, write_only_types=[Int32], read_only_args=[w])


class Bf16Gemm:
    """Y BF16: Y[b, m, n] = sum_k X[b, m, k] * W[b, n, k] accumulated in FP32 (batch b = head), rounded to BF16.
    Output index = (m * batch + b) * n_out + n when `rows_major` (layout [rows, batch, n_out]),
    else (b * rows + m) * n_out + n."""

    def __init__(self, rows: int, batch: int, n_out: int, K: int, segs: int, rows_major: bool,
                 direct_width: int = 0, direct_head_stride: int = 0, fp8_row: int = 0, packed_out: bool = False,
                 fold: bool = False, tf: bool = False, pf_depth: int = 0, wseg: int = 1, wdepth: int = 0,
                 packed_a_out: bool = False, clamp: bool = False, ifold: bool = False, hoist_b: bool = False,
                 force_ws: bool = False, sfold: bool = False, sfold_bd: int = 4, sfold_reg: bool = False,
                 sfold_hoist: int = 0, w_l2: int = 0, w_interleave: bool = False, w_smem: int = 0, w_smem_blk: int = 0,
                 w_smem_rel: int = 1, push_hid: int = 0, tile_base: int = 0, tile_count: int = 0, pf_table: int = 0,
                 tile_base2: int = 0, tile_count2: int = 0, push_col0: int = 0, push_local: bool = True):
        self.tile_base2, self.tile_count2 = int(tile_base2), int(tile_count2)
        # push_col0 / push_local (q2 split): with push_hid > 0 only the tiles whose columns are >= push_col0 are pushed (at column
        # col - push_col0 of the push buffer row), the tiles below are stored into Y as usual; push_local = False skips the plain
        # store into the own-copy buffer (the consumer polls the multicast buffer for every column, its own share included)
        self.push_col0, self.push_local = int(push_col0), bool(push_local)
        assert self.push_col0 % MMA_ROWS_A == 0
        self.pf_table = int(pf_table)
        self.w_l2 = int(w_l2)
        assert n_out % MMA_ROWS_A == 0 and K % (BF_K * segs) == 0 and segs <= WARP
        self.rows, self.batch, self.n_out, self.K, self.segs, self.rows_major = rows, batch, n_out, K, segs, rows_major
        # fp8_row != 0: Y is FP8; output (row m, batch b, n) is rounded to BF16, cast to FP8 (scale 1) and written as
        # element (operand row b, column n) of row m's lane-packed [8, fp8_row] MMA operand (the attention query)
        self.fp8_row = fp8_row
        assert not packed_out or (rows_major and fp8_row == 0)
        self.packed_out = packed_out
        assert not packed_a_out or (rows_major and rows <= MMA_ROWS_A and fp8_row == 0
                                    and not packed_out and not fold and pf_depth == 0 and wseg == 1)
        self.packed_a_out = packed_a_out
        # When direct_width is nonzero, Xp is the original row-major hidden
        # output [rows, width], with one head beginning at direct_head_stride.
        # The MMA fragment is loaded through a strided CuTe view, eliminating a
        # separate PackHeadsBf16 launch for the absorbed-query GEMM.
        self.direct_width = direct_width
        self.direct_head_stride = direct_head_stride
        self.tiles, self.KB = n_out // MMA_ROWS_A, K // BF_K
        self.full_tiles = self.tiles
        self.tile_base = int(tile_base)
        if tile_count:
            assert batch == 1 and 0 <= tile_base and tile_base + tile_count <= self.tiles and not ifold and not fold
            assert not self.tile_count2 or self.tile_base2 + self.tile_count2 <= self.tiles
            self.tiles = int(tile_count) + int(tile_count2)
        self.rgroups = (rows + MMA_ROWS_B - 1) // MMA_ROWS_B
        assert not fold or (direct_width == 0 and fp8_row == 0 and segs > 1), 'fold: packed operands, segs > 1'
        self.fold = bool(fold) and self.rgroups > 1
        assert not ifold or (direct_width == 0 and fp8_row == 0 and not fold and not tf and pf_depth == 0
                             and not packed_a_out), 'ifold: packed operands, not with fold / trigger-first / pf_depth'
        self.ifold = bool(ifold) and self.rgroups > 1
        self.sfold = bool(sfold)
        assert not self.sfold or ((direct_width == 0 or clamp) and fp8_row == 0 and not self.fold and not self.ifold
                                  and not tf and pf_depth == 0 and not packed_a_out and not force_ws and not hoist_b), \
            'sfold: packed / clamped-direct operands, plain schedule'
        self.sfold_bd = int(sfold_bd)
        self.sfold_reg = bool(sfold_reg)                # weights hoisted into registers (body_pf's way) instead of the cp.async stage
        # sfold_hoist (register form): weight fragments per warp issued BEFORE the wait; the remaining ones roll `hoist`
        # chunks ahead of the MMA chain (0 = all n_chunks: body_pf's hoist-all, 64 registers of fragments at 16 chunks)
        self.sfold_hoist = int(sfold_hoist) if sfold_hoist else 1 << 30
        self.w_interleave = bool(w_interleave)
        assert not self.w_interleave or (int(wseg) > 1 and not w_l2), 'w_interleave: body_ws (wseg > 1), not with w_l2'
        self.w_smem = int(w_smem)
        assert self.w_smem == 0 or (int(wseg) > 1 and not self.w_interleave and not w_l2 and 2 <= self.w_smem <= 16), \
            'w_smem: body_ws (wseg > 1), 2..16 slots, not with w_interleave / w_l2'
        self.w_smem_blk = int(w_smem_blk)
        assert self.w_smem_blk == 0 or (int(wseg) > 1 and self.w_interleave and not w_l2 and self.w_smem == 0
                                        and 2 <= self.w_smem_blk <= 16), 'w_smem_blk: body_ws + w_interleave, 2..16 stages'
        self.w_smem_rel = int(w_smem_rel)
        assert self.w_smem_rel >= 1 and (self.w_smem_blk == 0 or self.w_smem_rel < self.w_smem_blk), 'w_smem_rel: 1 <= K < S'

        self.blocks = batch * self.tiles * (1 if (self.fold or self.ifold or self.sfold) else self.rgroups)   # total blocks: what every composed launch must add
        self.seg_kb = self.KB // segs
        if self.sfold:
            # the parked partials alias the stage slots of chunks rg * wseg + g (g < wseg) of the SAME warp: every such
            # slot must already be consumed when segment g = 0 parks (after seg_kb chunks)
            assert (self.rgroups - 1) * max(1, int(wseg)) + 0 < self.seg_kb, 'sfold: rgroups * wseg partial slots must fit the first segment'
            assert 1 <= self.sfold_bd <= max(1, int(wseg)) * self.seg_kb, 'sfold_bd: 1..wseg * seg_kb'
        self.tf = bool(tf)
        assert 0 <= pf_depth <= self.seg_kb and not (self.fold and pf_depth) and not (tf and pf_depth), \
            'pf_depth: 0..seg_kb, not with fold or trigger-first'
        self.pf_depth = int(pf_depth)
        assert not clamp or direct_width != 0, 'clamp: direct (row-major) operands only'
        self.clamp = bool(clamp)
        assert not hoist_b or (direct_width != 0 and clamp and wseg == 1 and pf_depth == 0
                               and not fold and not ifold), 'hoist_b: clamped direct body_pf only'
        self.hoist_b = bool(hoist_b)
        assert wseg >= 1 and segs % wseg == 0, 'wseg must divide segs'
        assert wseg == 1 or ((direct_width == 0 or self.clamp) and fp8_row == 0 and not self.fold and not tf
                             and pf_depth == 0), \
            'wseg > 1: packed or clamped-direct operands only, not with fold / trigger-first / pf_depth'
        self.wseg = int(wseg)
        self.force_ws = bool(force_ws)
        assert not self.force_ws or (direct_width == 0 and fp8_row == 0 and not self.fold and not tf and pf_depth == 0
                                     and not self.ifold and not sfold), 'force_ws: packed operands, plain schedule'
        self.warps = segs // self.wseg                   # warps per block (= segs for every wseg == 1 build)
        self.wdepth = int(wdepth) if wdepth else self.seg_kb
        assert 1 <= self.wdepth <= self.wseg * self.seg_kb, 'wdepth: 1..wseg * seg_kb'
        self.push_hid = int(push_hid)
        self.push = self.push_hid > 0
        assert not self.push or (rows_major and fp8_row == 0 and not packed_out and not packed_a_out and (direct_width == 0 or self.clamp)
                                 and batch * n_out - self.push_col0 <= self.push_hid and self.segs > 1
                                 and (self.sfold or self.wseg > 1 or (not self.fold and not self.ifold and self.wseg == 1 and not self.force_ws
                                                     and self.pf_depth == 0))), 'push: body_pf / body_sfold / body_ws, plain row-major output'

    @cute.jit
    def store_a_output(self, output: cute.Tensor, row_first: Int32, row_second: Int32,
                       column_first: Int32, column_second: Int32,
                       first_first: Float32, second_first: Float32,
                       first_second: Float32, second_second: Float32):
        if row_first < self.rows:
            output[packed_a_index(row_first, column_first)] = first_first.to(BFloat16)
            output[packed_a_index(row_first, column_second)] = first_second.to(BFloat16)
        if row_second < self.rows:
            output[packed_a_index(row_second, column_first)] = second_first.to(BFloat16)
            output[packed_a_index(row_second, column_second)] = second_second.to(BFloat16)

    @cute.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(Wp, Xp, Y, tm).launch(grid=[self.blocks, 1, 1], block=[WARP * self.warps, 1, 1], stream=stream, use_pdl=PDL)

    @cute.jit
    def call_ws(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, mAddr: cute.Tensor, T: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel_ws(Wp, Xp, Y, mAddr, T, tm).launch(grid=[self.blocks, 1, 1], block=[WARP * self.warps, 1, 1], stream=stream,
                                                       use_pdl=PDL)

    @cute.kernel
    def kernel_ws(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, mAddr: cute.Tensor, T: cute.Tensor, tm: cute.TiledMma):
        bt, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.pf_table > 0):
            tid_, _, _ = cute.arch.thread_idx()
            per = (self.pf_table + self.blocks - 1) // self.blocks
            if tid_ < Int32(per):
                idx = bt * Int32(per) + tid_
                if idx < Int32(self.pf_table):
                    l2_prefetch_chunk(T[idx])                     # the chain's later weights into L2: before any wait
        assert self.wseg > 1 and not self.ifold, 'call_ws: the body_ws schedule'
        self.body_ws(bt, Wp, Xp, Y, tm, self.wseg, self.wdepth, mAddr=mAddr)

    @cute.jit
    def call_push(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, mAddr: cute.Tensor, stream):
        """The push build (push_hid > 0): mAddr Int64 [2] = (multicast slot address, own-copy address), see PUSH_MC_ST_V4."""
        tm = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel_push(Wp, Xp, Y, mAddr, tm).launch(grid=[self.blocks, 1, 1], block=[WARP * self.warps, 1, 1], stream=stream,
                                                      use_pdl=PDL)

    @cute.kernel
    def kernel_push(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, mAddr: cute.Tensor, tm: cute.TiledMma):
        bt, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.sfold):
            self.body_sfold(bt, Wp, Xp, Y, tm, self.wseg, self.sfold_bd, self.sfold_reg, mAddr=mAddr)
        else:
            assert PDL and PDL_GEMM_PF, 'push: the body_pf schedule'
            self.body_pf(bt, Wp, Xp, Y, tm, mAddr=mAddr)

    @cute.jit
    def split_tile(self, b: Int32, tile: Int32):
        """Split GEMM (tile_base / tile_count [+ tile_base2 / tile_count2]): this launch's tile index -> the tile of the FULL
        weight and its flat index `wt`. Identity when the launch covers the whole weight."""
        if cutlass.const_expr(self.tile_base != 0 or self.tile_count2 != 0 or self.tiles != self.full_tiles):
            if cutlass.const_expr(self.tile_count2 > 0):
                n1 = Int32(self.tiles - self.tile_count2)
                tile = (tile + Int32(self.tile_base)) if tile < n1 else (tile - n1 + Int32(self.tile_base2))
            else:
                tile = tile + Int32(self.tile_base)
        return tile, b * Int32(self.full_tiles) + tile

    @cute.jit
    def _pushed_tile(self, tile: Int32):
        """push_col0: 1 if this (full-weight) tile's columns are pushed (col >= push_col0), else 0 (stored into Y as usual)."""
        if cutlass.const_expr(self.push_col0 > 0):
            return tile * Int32(MMA_ROWS_A) >= Int32(self.push_col0)
        return True

    @cute.jit
    def _push_tile(self, sPw: cute.Tensor, w_off: cutlass.Constexpr[int], r_base: Int32, b: Int32, tile: Int32,
                   mAddr: cute.Tensor, lane: Int32):
        """Warp 0, after the staged tile rows are complete (sync_warp): lane l < 16 pushes the 16-byte half h = l % 2 of row
        g = l // 2 of this row group (rows < self.rows only): one multimem.st into every rank's slot, one plain st into the
        own-copy buffer. sPw: the staged rows as Int32 words (row g's 16 BF16 at words w_off + 8 g .. + 7)."""
        g = lane >> 1
        h = lane & 1
        if (lane < Int32(16)) & (r_base + g < Int32(self.rows)) & self._pushed_tile(tile):
            wi = w_off + g * 8 + h * 4
            w0 = push_sanitize(sPw[wi])
            w1 = push_sanitize(sPw[wi + 1])
            w2 = push_sanitize(sPw[wi + 2])
            w3 = push_sanitize(sPw[wi + 3])
            col = b * self.n_out + tile * MMA_ROWS_A + h * 8 - Int32(self.push_col0)
            off = ((r_base + g).to(cutlass.Int64) * cutlass.Int64(self.push_hid) + col.to(cutlass.Int64)) * cutlass.Int64(2)
            cute.arch.inline_ptx(PUSH_MC_ST_V4, read_only_args=[mAddr[0] + off, w0, w1, w2, w3])
            if cutlass.const_expr(self.push_local):
                cute.arch.inline_ptx(PUSH_ST_V4, read_only_args=[mAddr[1] + off, w0, w1, w2, w3])

    @cute.kernel
    def kernel(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma):
        bt, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.sfold):
            self.body_sfold(bt, Wp, Xp, Y, tm, self.wseg, self.sfold_bd, self.sfold_reg)
        elif cutlass.const_expr(self.wseg > 1 or self.ifold or self.force_ws):
            if cutlass.const_expr(self.ifold):
                self.body_ws_ifold(bt, Wp, Xp, Y, tm, self.wseg, self.wdepth)
            else:
                self.body_ws(bt, Wp, Xp, Y, tm, self.wseg, self.wdepth)
        else:
            if cutlass.const_expr(self.fold):
                self.body_fold(bt, Wp, Xp, Y, tm)
            else:
                if cutlass.const_expr(self.pf_depth > 0):
                    self.body_pf_pipe(bt, Wp, Xp, Y, tm, self.pf_depth)
                else:
                    if cutlass.const_expr(PDL and PDL_GEMM_PF):
                        self.body_pf(bt, Wp, Xp, Y, tm)
                    else:
                        if cutlass.const_expr(PDL and self.tf):
                            cute.arch.griddepcontrol_launch_dependents()
                            cute.arch.griddepcontrol_wait()      # the activations come from the producer grid: still wait
                        else:
                            pdl_start()
                        self.body(bt, Wp, Xp, Y, tm)

    @cute.jit
    def body_ws(self, bt: Int32, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma,
                wseg: cutlass.Constexpr[int], depth: cutlass.Constexpr[int], flags=None, mAddr=None):
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        wt = bt // self.rgroups                          # weight tile index, row group stripped
        rg = bt - wt * self.rgroups                      # row group; rows rg * MMA_ROWS_B .. + 7
        b = wt // self.tiles
        tile = wt - b * self.tiles
        tile, wt = self.split_tile(b, tile)              # qkv split: this launch's tiles are a window of the full weight
        r_base = rg * MMA_ROWS_B
        thr = tm.get_slice(lane)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        m0, n0 = c00[0], c00[1]
        m1, n1 = c11[0], c11[1]
        smem = cutlass.utils.SmemAllocator()
        part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
        if cutlass.const_expr(self.push):
            # the staged output tile of this row group (push): [8 rows][16 columns] BF16, read back as Int32 words by _push_tile
            sP = smem.allocate_tensor(BFloat16, cute.make_layout((MMA_ROWS_B * MMA_ROWS_A,)), byte_alignment=16)
            sPw = cute.make_tensor(cute.recast_ptr(sP.iterator, dtype=Int32), cute.make_layout((MMA_ROWS_B * MMA_ROWS_A // 2,)))
        n_chunks = wseg * self.seg_kb                    # the warp's chunks: segments warp * wseg .. + wseg - 1, in kb order
        kb0 = warp * n_chunks                            # first K chunk of the warp
        rAs = []
        rBs = []
        if cutlass.const_expr(self.w_smem_blk > 0):
            # w_smem_blk: the block's ring (S stages x 12 chunks x 256 BF16), S full-barriers (count 1, expect_tx 6144), S release counters
            SB = self.w_smem_blk
            NW = self.segs // wseg
            @cute.struct
            class BlkRingStorage:
                fbars: cute.struct.MemRange[cutlass.Int64, SB]
                cnt: cute.struct.MemRange[Int32, SB]
            bst = smem.allocate(BlkRingStorage)
            bring = smem.allocate_tensor(BFloat16, cute.make_layout((SB * NW * 256,)), byte_alignment=128)
            fbar = bst.fbars.data_ptr()
            cnt = bst.cnt.get_tensor(cute.make_layout((SB,)))
            tid_, _, _ = cute.arch.thread_idx()
            if tid_ == 0:
                for r in cutlass.range_constexpr(SB):
                    cute.arch.mbarrier_init(fbar + r, 1)
                    cnt[r] = 0
                cute.arch.mbarrier_init_fence()
            cute.arch.barrier()                                    # the ring's barriers are initialized before any wait on them
            if tid_ == 0:
                # prime: the first SB steps in flight BEFORE the PDL wait (the weights are never producer data); step j's 12 chunks
                # sit at interleaved positions j * NW .. j * NW + NW - 1 of the tile: one contiguous 6144-byte copy
                for r in cutlass.range_constexpr(min(SB, n_chunks)):
                    cute.arch.mbarrier_arrive_and_expect_tx(fbar + r, Int32(NW * 512))
                    bulk_copy_step(bring.iterator + r * (NW * 256), Wp.iterator + ((wt * self.KB + r * NW) * WARP) * 8, fbar + r)
        if cutlass.const_expr(self.w_smem > 0):
            # w_smem: this warp's ring (RD slots x 256 BF16) and RD mbarriers; slot r holds chunk j with j % RD == r, phase (j // RD) & 1
            RD = self.w_smem
            @cute.struct
            class RingStorage:
                bars: cute.struct.MemRange[cutlass.Int64, RD * (self.segs // wseg)]
            rst = smem.allocate(RingStorage)
            ring = smem.allocate_tensor(BFloat16, cute.make_layout((RD * 256 * (self.segs // wseg),)), byte_alignment=128)
            wbar = rst.bars.data_ptr() + warp * RD                 # this warp's RD barriers
            wring = ring.iterator + warp * (RD * 256)              # this warp's RD slots
            if lane == 0:
                for r in cutlass.range_constexpr(RD):
                    cute.arch.mbarrier_init(wbar + r, 1)
                cute.arch.mbarrier_init_fence()
            cute.arch.sync_warp()
            # prime: the first RD chunks in flight BEFORE the wait (the weights are never producer data)
            if lane == 0:
                for r in cutlass.range_constexpr(min(RD, n_chunks)):
                    cute.arch.mbarrier_arrive_and_expect_tx(wbar + r, Int32(512))
                    bulk_copy_chunk(wring + r * 256, Wp.iterator + ((wt * self.KB + kb0 + r) * WARP) * 8, wbar + r)
        if cutlass.const_expr(self.w_l2 & 1):
            n_lines = n_chunks * 4                       # 128-byte lines of the slice (512 bytes per chunk)
            for i in cutlass.range_constexpr((n_lines + WARP - 1) // WARP):
                ln = lane + i * WARP
                if cutlass.const_expr(n_lines % WARP == 0):
                    cute.arch.inline_ptx("prefetch.global.L2::evict_last [{$r0}];",
                                         read_only_args=[(Wp.iterator + (wt * self.KB + kb0) * WARP * 8 + ln * 64).toint()])
                else:
                    if ln < n_lines:
                        cute.arch.inline_ptx("prefetch.global.L2::evict_last [{$r0}];",
                                             read_only_args=[(Wp.iterator + (wt * self.KB + kb0) * WARP * 8 + ln * 64).toint()])
        # prime A: the first `depth` constant weight fragments, BEFORE the wait (the weights are never producer data)
        _rs_push('w_prime')
        if cutlass.const_expr(self.w_smem == 0 and self.w_smem_blk == 0):
            for j in cutlass.range_constexpr(min(depth, n_chunks)):
                kb = kb0 + j
                kbp = kb
                if cutlass.const_expr(self.w_interleave):
                    kbp = j * self.warps + warp                   # the interleaved position of (warp, step j)
                rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
                srcA = cute.make_tensor((Wp.iterator + ((wt * self.KB + kbp) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
                cute.autovec_copy(srcA, rA)
                rAs.append(rA)
        _rs_pop()
        _rs_push('w_wait')
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()                      # the activations below come from the producer grid
            if cutlass.const_expr(flags is None):
                cute.arch.griddepcontrol_launch_dependents()
        _rs_pop()
        if cutlass.const_expr(flags is not None):
            tid_, _, _ = cute.arch.thread_idx()
            if tid_ == 0:
                got = cute.arch.load(flags.iterator + rg * FPACK_STRIDE, Int32, sem="acquire", scope="gpu")
                while got < Int32(self.KB):
                    got = cute.arch.load(flags.iterator + rg * FPACK_STRIDE, Int32, sem="acquire", scope="gpu")
            cute.arch.barrier()
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_launch_dependents()
        # prime B: the first `depth` activation fragments, after the wait
        _rs_push('w_main')
        for j in cutlass.range_constexpr(min(depth, n_chunks)):
            kb = kb0 + j
            rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
            self.load_b(rB, kb, b, rg, r_base, lane, Xp, thr)
            rBs.append(rB)
        # steady state: issue chunk j + depth of both operands, consume chunk j; one accumulator per SEGMENT, from zero,
        # parked in that segment's slot when its seg_kb chunks are done (every shared slot written once per launch)
        for g in cutlass.range_constexpr(wseg):
            rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
            rC.fill(0.0)
            for jj in cutlass.range_constexpr(self.seg_kb):
                j = g * self.seg_kb + jj
                if cutlass.const_expr(j + depth < n_chunks):
                    kb = kb0 + j + depth
                    if cutlass.const_expr(self.w_smem == 0 and self.w_smem_blk == 0):
                        kbp = kb
                        if cutlass.const_expr(self.w_interleave):
                            kbp = (j + depth) * self.warps + warp
                        rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
                        srcA = cute.make_tensor((Wp.iterator + ((wt * self.KB + kbp) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
                        cute.autovec_copy(srcA, rA)
                        rAs.append(rA)
                    rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
                    self.load_b(rB, kb, b, rg, r_base, lane, Xp, thr)
                    rBs.append(rB)
                if cutlass.const_expr(self.w_smem_blk > 0):
                    # w_smem_blk: step j from stage j % SB (phase (j // SB) & 1); the last releasing warp re-arms it with step j + SB
                    SB = self.w_smem_blk
                    NW = self.segs // wseg
                    stage = j % SB
                    _rs_push('ws_wait')
                    cute.arch.mbarrier_wait(fbar + stage, Int32((j // SB) & 1))
                    _rs_pop()
                    rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
                    srcA = cute.make_tensor((bring.iterator + (stage * (NW * 256) + warp * 256 + lane * 8)).align(16),
                                            cute.make_layout(((2, 2, 2), 1, 1)))
                    cute.autovec_copy(srcA, rA)
                    cute.gemm(tm, rC, rA, rBs[j], rC)
                    _rs_push('ws_issue')
                    KR = self.w_smem_rel
                    # release the K = KR stages of steps j - KR + 1 .. j at the group's last step (or at the last step that still re-arms),
                    # ONE fence for the group; each stage's last releaser (shared acq_rel counter) re-arms it with its step + SB
                    last_rearm = min(n_chunks - SB - 1, n_chunks - 1)   # the last step whose stage is re-armed
                    if cutlass.const_expr(j <= last_rearm and ((j + 1) % KR == 0 or j == last_rearm)):
                        cute.arch.sync_warp()                      # every lane's LDS of the group's stages is complete (fed the MMAs)
                        if lane == 0:
                            cute.arch.fence_proxy("async.shared", space="cta")   # generic reads ordered before the async-proxy refills
                            for jr in cutlass.range_constexpr(max(0, j - KR + 1 if (j + 1) % KR == 0 else (j // KR) * KR), j + 1):
                                if cutlass.const_expr(jr + SB < n_chunks):
                                    stg = jr % SB
                                    old = cute.arch.atomic_add(cnt.iterator + stg, Int32(1), sem="acq_rel", scope="cta")
                                    if old % NW == NW - 1:         # the last of the NW warps to release this use of the stage
                                        cute.arch.mbarrier_arrive_and_expect_tx(fbar + stg, Int32(NW * 512))
                                        bulk_copy_step(bring.iterator + stg * (NW * 256),
                                                       Wp.iterator + ((wt * self.KB + (jr + SB) * NW) * WARP) * 8, fbar + stg)
                    _rs_pop()
                elif cutlass.const_expr(self.w_smem > 0):
                    # w_smem: chunk j from this warp's ring slot j % RD (phase (j // RD) & 1); then the slot is re-armed with chunk j + RD
                    RD = self.w_smem
                    slot = j % RD
                    _rs_push('ws_wait')
                    cute.arch.mbarrier_wait(wbar + slot, Int32((j // RD) & 1))
                    _rs_pop()
                    rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
                    srcA = cute.make_tensor((wring + (slot * 256 + lane * 8)).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
                    cute.autovec_copy(srcA, rA)
                    cute.gemm(tm, rC, rA, rBs[j], rC)
                    _rs_push('ws_issue')
                    if cutlass.const_expr(j + RD < n_chunks):
                        cute.arch.sync_warp()
                        if lane == 0:
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.mbarrier_arrive_and_expect_tx(wbar + slot, Int32(512))
                            bulk_copy_chunk(wring + slot * 256, Wp.iterator + ((wt * self.KB + kb0 + j + RD) * WARP) * 8, wbar + slot)
                    _rs_pop()
                else:
                    cute.gemm(tm, rC, rAs[j], rBs[j], rC)
            base = ((warp * wseg + g) * WARP + lane) * 4     # slot of segment warp * wseg + g: body_pf's slot for that segment
            part[base + 0] = rC[((0, 0), 0, 0)]
            part[base + 1] = rC[((1, 0), 0, 0)]
            part[base + 2] = rC[((0, 1), 0, 0)]
            part[base + 3] = rC[((1, 1), 0, 0)]
        _rs_pop()
        _rs_push('w_comb')
        cute.arch.barrier()
        if warp == 0:                                   # only warp 0 combines and writes; the others are done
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
            if cutlass.const_expr(self.packed_out):
                c0 = b * self.n_out + tile * MMA_ROWS_A + m0    # columns of the flattened [rows, batch * n_out] row
                c1 = b * self.n_out + tile * MMA_ROWS_A + m1
                if cutlass.const_expr(self.rgroups > 1):
                    tb = (r_base // MMA_ROWS_B) * (MMA_ROWS_B * self.batch * self.n_out)   # = rg * tile stride
                    if g0 < self.rows:
                        Y[tb + packed_b_index(g0 - r_base, c0)] = t00.to(BFloat16)
                        Y[tb + packed_b_index(g0 - r_base, c1)] = t01.to(BFloat16)
                    if g1 < self.rows:
                        Y[tb + packed_b_index(g1 - r_base, c0)] = t10.to(BFloat16)
                        Y[tb + packed_b_index(g1 - r_base, c1)] = t11.to(BFloat16)
                else:
                    if g0 < self.rows:
                        Y[packed_b_index(g0, c0)] = t00.to(BFloat16)
                        Y[packed_b_index(g0, c1)] = t01.to(BFloat16)
                    if g1 < self.rows:
                        Y[packed_b_index(g1, c0)] = t10.to(BFloat16)
                        Y[packed_b_index(g1, c1)] = t11.to(BFloat16)
            elif cutlass.const_expr(self.push):
                sP[n0 * MMA_ROWS_A + m0] = t00.to(BFloat16)
                sP[n0 * MMA_ROWS_A + m1] = t01.to(BFloat16)
                sP[n1 * MMA_ROWS_A + m0] = t10.to(BFloat16)
                sP[n1 * MMA_ROWS_A + m1] = t11.to(BFloat16)
                cute.arch.sync_warp()
                self._push_tile(sPw, 0, r_base, b, tile, mAddr, lane)
            else:
                o0 = ((g0 * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + g0)) * self.n_out + tile * MMA_ROWS_A
                o1 = ((g1 * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + g1)) * self.n_out + tile * MMA_ROWS_A
                if g0 < self.rows:
                    Y[o0 + m0] = t00.to(BFloat16)
                    Y[o0 + m1] = t01.to(BFloat16)
                if g1 < self.rows:
                    Y[o1 + m0] = t10.to(BFloat16)
                    Y[o1 + m1] = t11.to(BFloat16)
        _rs_pop()

    @cute.jit
    def body_ws_ifold(self, bt: Int32, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma,
                      wseg: cutlass.Constexpr[int], depth: cutlass.Constexpr[int]):
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        wt = bt                                          # one block per weight tile: no row-group decode
        b = wt // self.tiles
        tile = wt - b * self.tiles
        thr = tm.get_slice(lane)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        m0, n0 = c00[0], c00[1]
        m1, n1 = c11[0], c11[1]
        smem = cutlass.utils.SmemAllocator()
        part = smem.allocate_tensor(Float32, cute.make_layout((self.rgroups * self.segs * WARP * 4,)), byte_alignment=16)
        n_chunks = wseg * self.seg_kb                    # the warp's chunks: segments warp * wseg .. + wseg - 1, in kb order
        kb0 = warp * n_chunks                            # first K chunk of the warp
        rAs = []
        rBs = []
        for rg in cutlass.range_constexpr(self.rgroups):
            rBs.append([])
        # prime A: the first `depth` constant weight fragments, BEFORE the wait (the weights are never producer data)
        for j in cutlass.range_constexpr(min(depth, n_chunks)):
            kb = kb0 + j
            rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
            srcA = cute.make_tensor((Wp.iterator + ((wt * self.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
            cute.autovec_copy(srcA, rA)
            rAs.append(rA)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()                      # the activations below come from the producer grid
            cute.arch.griddepcontrol_launch_dependents()
        # prime B: the first `depth` activation fragments of EVERY row group, after the wait
        for j in cutlass.range_constexpr(min(depth, n_chunks)):
            kb = kb0 + j
            for rg in cutlass.range_constexpr(self.rgroups):
                rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
                self.load_b(rB, kb, b, rg, rg * MMA_ROWS_B, lane, Xp, thr)
                rBs[rg].append(rB)
        # steady state: issue chunk j + depth of the weight and of every row group's activation, consume chunk j into
        # one accumulator PER (segment, row group), from zero; park each in its own slot when the segment is done
        for g in cutlass.range_constexpr(wseg):
            rCs = []
            for rg in cutlass.range_constexpr(self.rgroups):
                rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
                rC.fill(0.0)
                rCs.append(rC)
            for jj in cutlass.range_constexpr(self.seg_kb):
                j = g * self.seg_kb + jj
                if cutlass.const_expr(j + depth < n_chunks):
                    kb = kb0 + j + depth
                    rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
                    srcA = cute.make_tensor((Wp.iterator + ((wt * self.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
                    cute.autovec_copy(srcA, rA)
                    rAs.append(rA)
                    for rg in cutlass.range_constexpr(self.rgroups):
                        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
                        self.load_b(rB, kb, b, rg, rg * MMA_ROWS_B, lane, Xp, thr)
                        rBs[rg].append(rB)
                for rg in cutlass.range_constexpr(self.rgroups):
                    cute.gemm(tm, rCs[rg], rAs[j], rBs[rg][j], rCs[rg])
            for rg in cutlass.range_constexpr(self.rgroups):
                base = ((rg * self.segs + warp * wseg + g) * WARP + lane) * 4     # slot of (row group, segment): body_fold's order
                part[base + 0] = rCs[rg][((0, 0), 0, 0)]
                part[base + 1] = rCs[rg][((1, 0), 0, 0)]
                part[base + 2] = rCs[rg][((0, 1), 0, 0)]
                part[base + 3] = rCs[rg][((1, 1), 0, 0)]
        cute.arch.barrier()
        if warp == 0:                                   # only warp 0 combines and writes; the others are done
            for rg in cutlass.range_constexpr(self.rgroups):
                t00 = Float32(0.0)
                t10 = Float32(0.0)
                t01 = Float32(0.0)
                t11 = Float32(0.0)
                for s in cutlass.range_constexpr(self.segs):
                    sb = ((rg * self.segs + s) * WARP + lane) * 4
                    t00 = t00 + part[sb + 0]
                    t10 = t10 + part[sb + 1]
                    t01 = t01 + part[sb + 2]
                    t11 = t11 + part[sb + 3]
                r_base = rg * MMA_ROWS_B
                g0 = r_base + n0                        # global M row of this accumulator's two columns
                g1 = r_base + n1
                if cutlass.const_expr(self.packed_out):
                    c0 = b * self.n_out + tile * MMA_ROWS_A + m0    # columns of the flattened [rows, batch * n_out] row
                    c1 = b * self.n_out + tile * MMA_ROWS_A + m1
                    tb = rg * (MMA_ROWS_B * self.batch * self.n_out)    # row group rg's own 8-row tile
                    if g0 < self.rows:
                        Y[tb + packed_b_index(g0 - r_base, c0)] = t00.to(BFloat16)
                        Y[tb + packed_b_index(g0 - r_base, c1)] = t01.to(BFloat16)
                    if g1 < self.rows:
                        Y[tb + packed_b_index(g1 - r_base, c0)] = t10.to(BFloat16)
                        Y[tb + packed_b_index(g1 - r_base, c1)] = t11.to(BFloat16)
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
    def body_sfold(self, bt: Int32, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma,
                   wseg: cutlass.Constexpr[int], bd: cutlass.Constexpr[int], reg: cutlass.Constexpr[bool], mAddr=None):
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        wt = bt                                          # one block per weight tile: no row-group decode
        b = wt // self.tiles
        tile = wt - b * self.tiles
        tile, wt = self.split_tile(b, tile)              # q2 split: a window of the full weight
        thr = tm.get_slice(lane)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        m0, n0 = c00[0], c00[1]
        m1, n1 = c11[0], c11[1]
        n_chunks = wseg * self.seg_kb                    # the warp's chunks: segments warp * wseg .. + wseg - 1, in kb order
        kb0 = warp * n_chunks                            # first K chunk of the warp
        grp = SFOLD_GROUP                                # fragments per cp.async commit group
        ngroups = (n_chunks + grp - 1) // grp
        smem = cutlass.utils.SmemAllocator()
        # reg (build.TUNE['q2o_sfold_reg']): the weight fragments hoisted into REGISTERS before the wait, as body_pf does
        # (n_chunks x 4 registers per lane), with a compact partials buffer; else the cp.async STAGE below (the block's
        # whole weight tile: warps x n_chunks x 32 lanes x 8 BF16 (16 bytes), lane l's fragment of chunk j at
        # (j * 32 + l) * 16 bytes of its warp's region -- written by lane l's cp.async, read back by lane l only) whose
        # consumed slots double as the partials buffer
        if cutlass.const_expr(reg):
            pstride = wseg * self.rgroups * WARP * 4     # per-warp partials region (Float32 elements)
            stage = smem.allocate_tensor(Float32, cute.make_layout((self.warps * pstride,)), byte_alignment=16)
        else:
            pstride = n_chunks * WARP * 4
            stage = smem.allocate_tensor(BFloat16, cute.make_layout((self.warps * n_chunks * WARP * 8,)), byte_alignment=128)
        if cutlass.const_expr(self.push):
            # the staged output tile rows of every row group (push): [rg][8 rows][16 columns] BF16, read back as Int32 words
            sP = smem.allocate_tensor(BFloat16, cute.make_layout((self.rgroups * MMA_ROWS_B * MMA_ROWS_A,)), byte_alignment=16)
            sPw = cute.make_tensor(cute.recast_ptr(sP.iterator, dtype=Int32),
                                   cute.make_layout((self.rgroups * MMA_ROWS_B * MMA_ROWS_A // 2,)))
        wbase = warp * (n_chunks * WARP * 8)             # this warp's stage region (BF16 elements)
        _rs_push('g_prime')
        rAs = []
        hoist = min(self.sfold_hoist, n_chunks)          # weight fragments issued before the wait; the rest roll `hoist` ahead
        if cutlass.const_expr(reg):
            for j in cutlass.range_constexpr(hoist):
                kb = kb0 + j
                rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
                srcA = cute.make_tensor((Wp.iterator + ((wt * self.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
                cute.autovec_copy(srcA, rA)
                rAs.append(rA)
        else:
            atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BFloat16, num_bits_per_copy=128)
            for j in cutlass.range_constexpr(n_chunks):
                kb = kb0 + j
                src = cute.make_tensor((Wp.iterator + ((wt * self.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout((8,)))
                dst = cute.make_tensor((stage.iterator + (wbase + (j * WARP + lane) * 8)).align(16), cute.make_layout((8,)))
                cute.copy(atom, src, dst)
                if cutlass.const_expr(j % grp == grp - 1 or j == n_chunks - 1):
                    cute.arch.cp_async_commit_group()    # one group per `grp` chunks, consumed group by group below
        _rs_pop()
        _rs_push('g_wait')
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()                      # the activations below come from the producer grid
            cute.arch.griddepcontrol_launch_dependents()
        _rs_pop()
        _rs_push('g_main')
        rBs = []
        for rg in cutlass.range_constexpr(self.rgroups):
            rBs.append([])
        # prime the activation window: the first `bd` fragments of EVERY row group, after the wait
        for j in cutlass.range_constexpr(min(bd, n_chunks)):
            for rg in cutlass.range_constexpr(self.rgroups):
                rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
                self.load_b(rB, kb0 + j, b, rg, rg * MMA_ROWS_B, lane, Xp, thr)
                rBs[rg].append(rB)
        # partials view (Float32): slot (rg, g) of warp w = chunk slot rg * wseg + g of w's stage region (consumed by
        # the time it is written), or the compact buffer under `reg`
        if cutlass.const_expr(reg):
            part = stage
        else:
            part = cute.make_tensor(cute.recast_ptr(stage.iterator, dtype=Float32),
                                    cute.make_layout((self.warps * n_chunks * WARP * 4,)))
        pbase = warp * pstride                           # this warp's partials region (Float32 elements)
        for g in cutlass.range_constexpr(wseg):
            rCs = []
            for rg in cutlass.range_constexpr(self.rgroups):
                rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
                rC.fill(0.0)
                rCs.append(rC)
            for jj in cutlass.range_constexpr(self.seg_kb):
                j = g * self.seg_kb + jj
                if cutlass.const_expr(j + bd < n_chunks):
                    for rg in cutlass.range_constexpr(self.rgroups):
                        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
                        self.load_b(rB, kb0 + j + bd, b, rg, rg * MMA_ROWS_B, lane, Xp, thr)
                        rBs[rg].append(rB)
                if cutlass.const_expr(reg):
                    if cutlass.const_expr(j + hoist < n_chunks):        # rolling: the fragment `hoist` chunks ahead
                        kb = kb0 + j + hoist
                        rA2 = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
                        srcA = cute.make_tensor((Wp.iterator + ((wt * self.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
                        cute.autovec_copy(srcA, rA2)
                        rAs.append(rA2)
                    rA = rAs[j]
                else:
                    if cutlass.const_expr(j % grp == 0):
                        cute.arch.cp_async_wait_group(ngroups - 1 - j // grp)   # this chunk's group has landed (later ones may fly)
                    rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
                    srcA = cute.make_tensor((stage.iterator + (wbase + (j * WARP + lane) * 8)).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
                    cute.autovec_copy(srcA, rA)
                for rg in cutlass.range_constexpr(self.rgroups):
                    cute.gemm(tm, rCs[rg], rA, rBs[rg][j], rCs[rg])
            for rg in cutlass.range_constexpr(self.rgroups):
                pb = pbase + ((rg * wseg + g) * WARP + lane) * 4       # a consumed chunk slot of this lane (constructor assert)
                part[pb + 0] = rCs[rg][((0, 0), 0, 0)]
                part[pb + 1] = rCs[rg][((1, 0), 0, 0)]
                part[pb + 2] = rCs[rg][((0, 1), 0, 0)]
                part[pb + 3] = rCs[rg][((1, 1), 0, 0)]
        _rs_pop()
        _rs_push('g_comb')
        cute.arch.barrier()
        if warp == 0:                                   # only warp 0 combines and writes; the others are done
            for rg in cutlass.range_constexpr(self.rgroups):
                t00 = Float32(0.0)
                t10 = Float32(0.0)
                t01 = Float32(0.0)
                t11 = Float32(0.0)
                for s in cutlass.range_constexpr(self.segs):     # segment s = warp s // wseg, its g = s % wseg: body_pf's order
                    sb = (s // wseg) * pstride + ((rg * wseg + (s % wseg)) * WARP + lane) * 4
                    t00 = t00 + part[sb + 0]
                    t10 = t10 + part[sb + 1]
                    t01 = t01 + part[sb + 2]
                    t11 = t11 + part[sb + 3]
                r_base = rg * MMA_ROWS_B
                g0 = r_base + n0                        # global M row of this accumulator's two columns
                g1 = r_base + n1
                if cutlass.const_expr(self.packed_out):
                    c0 = b * self.n_out + tile * MMA_ROWS_A + m0    # columns of the flattened [rows, batch * n_out] row
                    c1 = b * self.n_out + tile * MMA_ROWS_A + m1
                    if cutlass.const_expr(self.rgroups > 1):
                        tb = rg * (MMA_ROWS_B * self.batch * self.n_out)    # row group rg's own 8-row tile
                        if g0 < self.rows:
                            Y[tb + packed_b_index(g0 - r_base, c0)] = t00.to(BFloat16)
                            Y[tb + packed_b_index(g0 - r_base, c1)] = t01.to(BFloat16)
                        if g1 < self.rows:
                            Y[tb + packed_b_index(g1 - r_base, c0)] = t10.to(BFloat16)
                            Y[tb + packed_b_index(g1 - r_base, c1)] = t11.to(BFloat16)
                    else:
                        if g0 < self.rows:
                            Y[packed_b_index(g0, c0)] = t00.to(BFloat16)
                            Y[packed_b_index(g0, c1)] = t01.to(BFloat16)
                        if g1 < self.rows:
                            Y[packed_b_index(g1, c0)] = t10.to(BFloat16)
                            Y[packed_b_index(g1, c1)] = t11.to(BFloat16)
                else:
                    o0 = ((g0 * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + g0)) * self.n_out + tile * MMA_ROWS_A
                    o1 = ((g1 * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + g1)) * self.n_out + tile * MMA_ROWS_A
                    store_y = True
                    if cutlass.const_expr(self.push and self.push_col0 > 0):
                        store_y = not self._pushed_tile(tile)     # q2 split: the pushed tiles reach every rank by multicast
                    if store_y:
                        if g0 < self.rows:
                            Y[o0 + m0] = t00.to(BFloat16)
                            Y[o0 + m1] = t01.to(BFloat16)
                        if g1 < self.rows:
                            Y[o1 + m0] = t10.to(BFloat16)
                            Y[o1 + m1] = t11.to(BFloat16)
                    if cutlass.const_expr(self.push):
                        sP[rg * (MMA_ROWS_B * MMA_ROWS_A) + n0 * MMA_ROWS_A + m0] = t00.to(BFloat16)
                        sP[rg * (MMA_ROWS_B * MMA_ROWS_A) + n0 * MMA_ROWS_A + m1] = t01.to(BFloat16)
                        sP[rg * (MMA_ROWS_B * MMA_ROWS_A) + n1 * MMA_ROWS_A + m0] = t10.to(BFloat16)
                        sP[rg * (MMA_ROWS_B * MMA_ROWS_A) + n1 * MMA_ROWS_A + m1] = t11.to(BFloat16)
            if cutlass.const_expr(self.push):
                cute.arch.sync_warp()                   # the staged rows of every row group are complete
                for rg in cutlass.range_constexpr(self.rgroups):
                    self._push_tile(sPw, rg * (MMA_ROWS_B * MMA_ROWS_A // 2), rg * MMA_ROWS_B, b, tile, mAddr, lane)
        _rs_pop()

    @cute.jit
    def body_fold(self, bt: Int32, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma):
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        wt = bt                                          # weight tile index: the row groups live inside the block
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
            cute.arch.griddepcontrol_wait()                      # the activations below come from the producer grid
            cute.arch.griddepcontrol_launch_dependents()
        smem = cutlass.utils.SmemAllocator()
        part = smem.allocate_tensor(Float32, cute.make_layout((self.rgroups * self.segs * WARP * 4,)), byte_alignment=16)
        for rg in cutlass.range_constexpr(self.rgroups):
            rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
            rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
            rC.fill(0.0)
            for j in cutlass.range_constexpr(self.seg_kb):
                kb = seg * self.seg_kb + j
                # packed operand holds rgroups 8-row tiles per batch: [b][rg][kb][lane][4] (PackRowsBf16 / packed_out)
                srcB = cute.make_tensor((Xp.iterator + (((b * self.rgroups + rg) * self.KB + kb) * WARP + lane) * 4).align(8),
                                        cute.make_layout(((2, 2), 1, 1)))
                cute.autovec_copy(srcB, rB)
                cute.gemm(tm, rC, rAs[j], rB, rC)
            base = ((rg * self.segs + seg) * WARP + lane) * 4     # every shared slot written once per launch
            part[base + 0] = rC[((0, 0), 0, 0)]
            part[base + 1] = rC[((1, 0), 0, 0)]
            part[base + 2] = rC[((0, 1), 0, 0)]
            part[base + 3] = rC[((1, 1), 0, 0)]
        cute.arch.barrier()
        if seg == 0:                                    # only warp 0 combines and writes; the others are done
            for rg in cutlass.range_constexpr(self.rgroups):
                t00 = Float32(0.0)
                t10 = Float32(0.0)
                t01 = Float32(0.0)
                t11 = Float32(0.0)
                for s in cutlass.range_constexpr(self.segs):
                    sb = ((rg * self.segs + s) * WARP + lane) * 4
                    t00 = t00 + part[sb + 0]
                    t10 = t10 + part[sb + 1]
                    t01 = t01 + part[sb + 2]
                    t11 = t11 + part[sb + 3]
                r_base = rg * MMA_ROWS_B
                g0 = r_base + n0                        # global M row of this accumulator's two columns
                g1 = r_base + n1
                if cutlass.const_expr(self.packed_out):
                    c0 = b * self.n_out + tile * MMA_ROWS_A + m0    # columns of the flattened [rows, batch * n_out] row
                    c1 = b * self.n_out + tile * MMA_ROWS_A + m1
                    tb = rg * (MMA_ROWS_B * self.batch * self.n_out)    # row group rg's own 8-row tile
                    if g0 < self.rows:
                        Y[tb + packed_b_index(g0 - r_base, c0)] = t00.to(BFloat16)
                        Y[tb + packed_b_index(g0 - r_base, c1)] = t01.to(BFloat16)
                    if g1 < self.rows:
                        Y[tb + packed_b_index(g1 - r_base, c0)] = t10.to(BFloat16)
                        Y[tb + packed_b_index(g1 - r_base, c1)] = t11.to(BFloat16)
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
    def body_pf(self, bt: Int32, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma, flags=None,
                target: cutlass.Constexpr[int] = 0, mAddr=None):
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        wt = bt // self.rgroups                          # weight tile index, row group stripped
        rg = bt - wt * self.rgroups                      # row group; rows rg * MMA_ROWS_B .. + 7
        b = wt // self.tiles
        tile = wt - b * self.tiles
        tile, wt = self.split_tile(b, tile)              # q2 split: a window of the full weight
        r_base = rg * MMA_ROWS_B
        thr = tm.get_slice(lane)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        m0, n0 = c00[0], c00[1]
        m1, n1 = c11[0], c11[1]
        if cutlass.const_expr(PDL and self.tf):
            cute.arch.griddepcontrol_launch_dependents()
        _rs_push('g_prime')
        rAs = []
        for j in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + j
            rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
            srcA = cute.make_tensor((Wp.iterator + ((wt * self.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
            cute.autovec_copy(srcA, rA)
            rAs.append(rA)
        _rs_pop()
        _rs_push('g_wait')
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()                      # the activations below come from the producer grid
            if cutlass.const_expr(not self.tf and flags is None):
                cute.arch.griddepcontrol_launch_dependents()
        _rs_pop()
        if cutlass.const_expr(flags is not None):
            _rs_push('g_poll')
            tid_, _, _ = cute.arch.thread_idx()
            if tid_ == 0:
                got = cute.arch.load(flags.iterator, Int32, sem="acquire", scope="gpu")
                if cutlass.const_expr(RS_SPIN_MAX > 0):
                    spins = Int32(0)                             # DIAGNOSTIC bound: a timeout falls through to a wrong result
                    while (got < Int32(target)) & (spins < Int32(RS_SPIN_MAX)):
                        got = cute.arch.load(flags.iterator, Int32, sem="acquire", scope="gpu")
                        spins = spins + 1
                else:
                    while got < Int32(target):
                        got = cute.arch.load(flags.iterator, Int32, sem="acquire", scope="gpu")
            cute.arch.barrier()
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_launch_dependents()
            _rs_pop()
        _rs_push('g_main')
        rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        if cutlass.const_expr(self.hoist_b):
            rBs = []
            for j in cutlass.range_constexpr(self.seg_kb):
                rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
                self.load_b(rb, seg * self.seg_kb + j, b, rg, r_base, lane, Xp, thr)
                rBs.append(rb)
        for j in cutlass.range_constexpr(self.seg_kb):
            kb = seg * self.seg_kb + j
            if cutlass.const_expr(self.hoist_b):
                cute.gemm(tm, rC, rAs[j], rBs[j], rC)
            elif cutlass.const_expr(self.direct_width != 0 and self.clamp):
                self.load_b(rB, kb, b, rg, r_base, lane, Xp, thr)
            elif cutlass.const_expr(self.direct_width != 0):
                mat = cute.make_tensor(Xp.iterator + b * self.direct_head_stride
                                       + rg * (MMA_ROWS_B * self.direct_width),
                                       cute.make_layout((MMA_ROWS_B, self.K), stride=(self.direct_width, 1)))
                srcB = thr.partition_B(cute.local_tile(mat, (MMA_ROWS_B, BF_K), (0, kb)))
                if r_base + lane // 4 < self.rows:
                    cute.autovec_copy(srcB, rB)
                else:
                    rB.fill(0.0)
            else:
                if cutlass.const_expr(self.rgroups > 1):
                    # packed operand holds rgroups 8-row tiles per batch: [b][rg][kb][lane][4]
                    srcB = cute.make_tensor((Xp.iterator + (((b * self.rgroups + rg) * self.KB + kb) * WARP + lane) * 4).align(8),
                                            cute.make_layout(((2, 2), 1, 1)))
                else:
                    srcB = cute.make_tensor((Xp.iterator + ((b * self.KB + kb) * WARP + lane) * 4).align(8),
                                            cute.make_layout(((2, 2), 1, 1)))
                cute.autovec_copy(srcB, rB)
            if cutlass.const_expr(not self.hoist_b):
                cute.gemm(tm, rC, rAs[j], rB, rC)
        _rs_pop()
        _rs_push('g_comb')
        t00 = rC[((0, 0), 0, 0)]
        t10 = rC[((1, 0), 0, 0)]
        t01 = rC[((0, 1), 0, 0)]
        t11 = rC[((1, 1), 0, 0)]
        if cutlass.const_expr(self.segs > 1):
            smem = cutlass.utils.SmemAllocator()
            part = smem.allocate_tensor(Float32, cute.make_layout((self.segs * WARP * 4,)), byte_alignment=16)
            if cutlass.const_expr(self.push):
                # the staged output tile rows (push): [8 rows][16 columns] BF16, read back as Int32 words
                sP = smem.allocate_tensor(BFloat16, cute.make_layout((MMA_ROWS_B * MMA_ROWS_A,)), byte_alignment=16)
                sPw = cute.make_tensor(cute.recast_ptr(sP.iterator, dtype=Int32), cute.make_layout((MMA_ROWS_B * MMA_ROWS_A // 2,)))
            base = (seg * WARP + lane) * 4
            part[base + 0] = t00
            part[base + 1] = t10
            part[base + 2] = t01
            part[base + 3] = t11
            cute.arch.barrier()
        _rs_pop()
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
            if cutlass.const_expr(self.push):
                sP[n0 * MMA_ROWS_A + m0] = t00.to(BFloat16)
                sP[n0 * MMA_ROWS_A + m1] = t01.to(BFloat16)
                sP[n1 * MMA_ROWS_A + m0] = t10.to(BFloat16)
                sP[n1 * MMA_ROWS_A + m1] = t11.to(BFloat16)
                cute.arch.sync_warp()                   # the staged rows are complete
                self._push_tile(sPw, 0, r_base, b, tile, mAddr, lane)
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
                if cutlass.const_expr(self.packed_a_out):
                    self.store_a_output(Y, g0, g1, b * self.n_out + tile * MMA_ROWS_A + m0,
                                        b * self.n_out + tile * MMA_ROWS_A + m1, t00, t10, t01, t11)
                elif cutlass.const_expr(self.packed_out):
                    c0 = b * self.n_out + tile * MMA_ROWS_A + m0    # columns of the flattened [rows, batch * n_out] row
                    c1 = b * self.n_out + tile * MMA_ROWS_A + m1
                    if cutlass.const_expr(self.rgroups > 1):
                        tb = rg * (MMA_ROWS_B * self.batch * self.n_out)
                        if g0 < self.rows:
                            Y[tb + packed_b_index(g0 - r_base, c0)] = t00.to(BFloat16)
                            Y[tb + packed_b_index(g0 - r_base, c1)] = t01.to(BFloat16)
                        if g1 < self.rows:
                            Y[tb + packed_b_index(g1 - r_base, c0)] = t10.to(BFloat16)
                            Y[tb + packed_b_index(g1 - r_base, c1)] = t11.to(BFloat16)
                    else:
                        if g0 < self.rows:
                            Y[packed_b_index(g0, c0)] = t00.to(BFloat16)
                            Y[packed_b_index(g0, c1)] = t01.to(BFloat16)
                        if g1 < self.rows:
                            Y[packed_b_index(g1, c0)] = t10.to(BFloat16)
                            Y[packed_b_index(g1, c1)] = t11.to(BFloat16)
                else:
                    o0 = ((g0 * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + g0)) * self.n_out + tile * MMA_ROWS_A
                    o1 = ((g1 * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + g1)) * self.n_out + tile * MMA_ROWS_A
                    store_y = True
                    if cutlass.const_expr(self.push and self.push_col0 > 0):
                        store_y = not self._pushed_tile(tile)     # q2 split: the pushed tiles reach every rank (and this one) by multicast
                    if store_y:
                        if g0 < self.rows:
                            Y[o0 + m0] = t00.to(BFloat16)
                            Y[o0 + m1] = t01.to(BFloat16)
                        if g1 < self.rows:
                            Y[o1 + m0] = t10.to(BFloat16)
                            Y[o1 + m1] = t11.to(BFloat16)

    @cute.jit
    def body_pipe(self, bt: Int32, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma,
                  depth: cutlass.Constexpr[int]):
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        wt = bt // self.rgroups                          # weight tile index, row group stripped
        rg = bt - wt * self.rgroups                      # row group; rows rg * MMA_ROWS_B .. + 7
        b = wt // self.tiles
        tile = wt - b * self.tiles
        r_base = rg * MMA_ROWS_B
        thr = tm.get_slice(lane)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        m0, n0 = c00[0], c00[1]
        m1, n1 = c11[0], c11[1]
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        rAs = []
        rBs = []
        # prime: the first `depth` fragments of both operands
        for j in cutlass.range_constexpr(min(depth, self.seg_kb)):
            kb = seg * self.seg_kb + j
            rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
            srcA = cute.make_tensor((Wp.iterator + ((wt * self.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
            cute.autovec_copy(srcA, rA)
            rAs.append(rA)
            rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
            self.load_b(rB, kb, b, rg, r_base, lane, Xp, thr)
            rBs.append(rB)
        # steady state: issue chunk j + depth, consume chunk j
        for j in cutlass.range_constexpr(self.seg_kb):
            if cutlass.const_expr(j + depth < self.seg_kb):
                kb = seg * self.seg_kb + j + depth
                rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
                srcA = cute.make_tensor((Wp.iterator + ((wt * self.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
                cute.autovec_copy(srcA, rA)
                rAs.append(rA)
                rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
                self.load_b(rB, kb, b, rg, r_base, lane, Xp, thr)
                rBs.append(rB)
            cute.gemm(tm, rC, rAs[j], rBs[j], rC)
        self.store_c(rC[((0, 0), 0, 0)], rC[((1, 0), 0, 0)], rC[((0, 1), 0, 0)], rC[((1, 1), 0, 0)],
                     seg, lane, r_base, b, tile, m0, n0, m1, n1, Y)

    @cute.jit
    def body_pf_pipe(self, bt: Int32, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma,
                     depth: cutlass.Constexpr[int]):
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        wt = bt // self.rgroups                          # weight tile index, row group stripped
        rg = bt - wt * self.rgroups                      # row group; rows rg * MMA_ROWS_B .. + 7
        b = wt // self.tiles
        tile = wt - b * self.tiles
        r_base = rg * MMA_ROWS_B
        thr = tm.get_slice(lane)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        m0, n0 = c00[0], c00[1]
        m1, n1 = c11[0], c11[1]
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        rAs = []
        rBs = []
        # prime A: the first `depth` constant weight fragments, BEFORE the wait (the weights are never producer data)
        for j in cutlass.range_constexpr(min(depth, self.seg_kb)):
            kb = seg * self.seg_kb + j
            rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
            srcA = cute.make_tensor((Wp.iterator + ((wt * self.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
            cute.autovec_copy(srcA, rA)
            rAs.append(rA)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()                      # the activations below come from the producer grid
            cute.arch.griddepcontrol_launch_dependents()
        # prime B: the first `depth` activation fragments, after the wait
        for j in cutlass.range_constexpr(min(depth, self.seg_kb)):
            kb = seg * self.seg_kb + j
            rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
            self.load_b(rB, kb, b, rg, r_base, lane, Xp, thr)
            rBs.append(rB)
        # steady state: issue chunk j + depth of both operands, consume chunk j
        for j in cutlass.range_constexpr(self.seg_kb):
            if cutlass.const_expr(j + depth < self.seg_kb):
                kb = seg * self.seg_kb + j + depth
                rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
                srcA = cute.make_tensor((Wp.iterator + ((wt * self.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
                cute.autovec_copy(srcA, rA)
                rAs.append(rA)
                rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
                self.load_b(rB, kb, b, rg, r_base, lane, Xp, thr)
                rBs.append(rB)
            cute.gemm(tm, rC, rAs[j], rBs[j], rC)
        self.store_c(rC[((0, 0), 0, 0)], rC[((1, 0), 0, 0)], rC[((0, 1), 0, 0)], rC[((1, 1), 0, 0)],
                     seg, lane, r_base, b, tile, m0, n0, m1, n1, Y)

    @cute.jit
    def load_b(self, rB: cute.Tensor, kb: Int32, b: Int32, rg: Int32, r_base: Int32, lane: Int32, Xp: cute.Tensor,
               thr: cute.ThrMma):
        """The B (activation) fragment of K chunk kb, exactly as `body` loads it: the row-guarded strided view in
        DIRECT mode, the row-group tile of the lane-packed operand otherwise."""
        if cutlass.const_expr(self.direct_width != 0):
            if cutlass.const_expr(self.clamp):
                row = r_base + lane // 4
                rr = row if row < self.rows else self.rows - 1
                srcB = cute.make_tensor((Xp.iterator + b * self.direct_head_stride + rr * self.direct_width
                                         + kb * BF_K + (lane & 3) * 2).align(4),
                                        cute.make_layout(((2, 2), 1, 1), stride=((1, 8), 16, 16)))
                cute.autovec_copy(srcB, rB)
            else:
                mat = cute.make_tensor(Xp.iterator + b * self.direct_head_stride
                                       + rg * (MMA_ROWS_B * self.direct_width),
                                       cute.make_layout((MMA_ROWS_B, self.K), stride=(self.direct_width, 1)))
                srcB = thr.partition_B(cute.local_tile(mat, (MMA_ROWS_B, BF_K), (0, kb)))
                if r_base + lane // 4 < self.rows:
                    cute.autovec_copy(srcB, rB)
                else:
                    rB.fill(0.0)
        else:
            if cutlass.const_expr(self.rgroups > 1):
                # packed operand holds rgroups 8-row tiles per batch: [b][rg][kb][lane][4]
                srcB = cute.make_tensor((Xp.iterator + (((b * self.rgroups + rg) * self.KB + kb) * WARP + lane) * 4).align(8),
                                        cute.make_layout(((2, 2), 1, 1)))
            else:
                srcB = cute.make_tensor((Xp.iterator + ((b * self.KB + kb) * WARP + lane) * 4).align(8),
                                        cute.make_layout(((2, 2), 1, 1)))
            cute.autovec_copy(srcB, rB)

    @cute.jit
    def store_c(self, t00: Float32, t10: Float32, t01: Float32, t11: Float32, seg: Int32, lane: Int32, r_base: Int32,
                b: Int32, tile: Int32, m0: Int32, n0: Int32, m1: Int32, n1: Int32, Y: cute.Tensor):
        """The epilogue of `body` / `body_pf`, verbatim: the segments' partial sums are combined by warp 0 through
        shared memory in segment order (one barrier), then rounded to BF16 (or FP8) and stored in the layout the
        constructor selected. Only body_pipe calls this; body and body_pf keep their inline copies untouched."""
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
                if cutlass.const_expr(self.packed_out):
                    c0 = b * self.n_out + tile * MMA_ROWS_A + m0    # columns of the flattened [rows, batch * n_out] row
                    c1 = b * self.n_out + tile * MMA_ROWS_A + m1
                    if cutlass.const_expr(self.rgroups > 1):
                        tb = (r_base // MMA_ROWS_B) * (MMA_ROWS_B * self.batch * self.n_out)   # = rg * tile stride
                        if g0 < self.rows:
                            Y[tb + packed_b_index(g0 - r_base, c0)] = t00.to(BFloat16)
                            Y[tb + packed_b_index(g0 - r_base, c1)] = t01.to(BFloat16)
                        if g1 < self.rows:
                            Y[tb + packed_b_index(g1 - r_base, c0)] = t10.to(BFloat16)
                            Y[tb + packed_b_index(g1 - r_base, c1)] = t11.to(BFloat16)
                    else:
                        if g0 < self.rows:
                            Y[packed_b_index(g0, c0)] = t00.to(BFloat16)
                            Y[packed_b_index(g0, c1)] = t01.to(BFloat16)
                        if g1 < self.rows:
                            Y[packed_b_index(g1, c0)] = t10.to(BFloat16)
                            Y[packed_b_index(g1, c1)] = t11.to(BFloat16)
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
        wt = bt // self.rgroups                          # weight tile index, row group stripped
        rg = bt - wt * self.rgroups                      # row group; rows rg * MMA_ROWS_B .. + 7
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
                if cutlass.const_expr(self.rgroups > 1):
                    # packed operand holds rgroups 8-row tiles per batch: [b][rg][kb][lane][4]
                    srcB = cute.make_tensor((Xp.iterator + (((b * self.rgroups + rg) * self.KB + kb) * WARP + lane) * 4).align(8),
                                            cute.make_layout(((2, 2), 1, 1)))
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
                if cutlass.const_expr(self.packed_a_out):
                    self.store_a_output(Y, g0, g1, b * self.n_out + tile * MMA_ROWS_A + m0,
                                        b * self.n_out + tile * MMA_ROWS_A + m1, t00, t10, t01, t11)
                elif cutlass.const_expr(self.packed_out):
                    c0 = b * self.n_out + tile * MMA_ROWS_A + m0    # columns of the flattened [rows, batch * n_out] row
                    c1 = b * self.n_out + tile * MMA_ROWS_A + m1
                    if cutlass.const_expr(self.rgroups > 1):
                        tb = rg * (MMA_ROWS_B * self.batch * self.n_out)
                        if g0 < self.rows:
                            Y[tb + packed_b_index(g0 - r_base, c0)] = t00.to(BFloat16)
                            Y[tb + packed_b_index(g0 - r_base, c1)] = t01.to(BFloat16)
                        if g1 < self.rows:
                            Y[tb + packed_b_index(g1 - r_base, c0)] = t10.to(BFloat16)
                            Y[tb + packed_b_index(g1 - r_base, c1)] = t11.to(BFloat16)
                    else:
                        if g0 < self.rows:
                            Y[packed_b_index(g0, c0)] = t00.to(BFloat16)
                            Y[packed_b_index(g0, c1)] = t01.to(BFloat16)
                        if g1 < self.rows:
                            Y[packed_b_index(g1, c0)] = t10.to(BFloat16)
                            Y[packed_b_index(g1, c1)] = t11.to(BFloat16)
                else:
                    o0 = ((g0 * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + g0)) * self.n_out + tile * MMA_ROWS_A
                    o1 = ((g1 * self.batch + b) if cutlass.const_expr(self.rows_major) else (b * self.rows + g1)) * self.n_out + tile * MMA_ROWS_A
                    if g0 < self.rows:
                        Y[o0 + m0] = t00.to(BFloat16)
                        Y[o0 + m1] = t01.to(BFloat16)
                    if g1 < self.rows:
                        Y[o1 + m0] = t10.to(BFloat16)
                        Y[o1 + m1] = t11.to(BFloat16)


class Bf16GemmT5:
    """    Y[m, n] = sum_k X[m, k] * W[n, k], batch 1, rows_major output Y[m * n_out + n].
    W is the ORIGINAL row-major [n_out, K] BF16 weight (not PackWeightBf16's lane order).

    Grid = strips (ceil(n_out / 128)) * ksplit one-128-thread-CTA blocks; block (strip, s)
    owns output columns [128 strip, 128 strip + 128) and the K range [s, s + 1) * K / ksplit.
    Per 128-element K chunk: stage W's 128 x 128 tile (32 KB) and X's 16 x 128 tile (4 KB,
    rows >= M zeroed) into S<3,4,3>-swizzled smem -- layouts printed by g5_layout_probe.py:
    16-byte chunk (r, c8) of a 64-element K-half at word r * 32 + ((c8 ^ (r & 7)) << 2),
    halves at +4096 (A) / +512 (B) words -- barrier, warp 0 issues the 8 (128, 16, 16) MMAs
    accumulating in tmem, tcgen05.commit, all threads mbarrier-wait, next chunk (single
    buffer; phase = chunk parity). Chunk 0 of A is staged BEFORE the PDL wait (weights are
    call inputs, the stream overlaps the producer grid -- Bf16Gemm.body_pf's argument); X is
    producer data and stages after it. tmem alloc is late (IndexScoresT5L's argument).
    Epilogue (g5_layout_probe.py: Ld32x32b Rep16 maps thread t <-> strip column t, element
    j <-> activation row j): ksplit == 1 writes Y BF16 directly; ksplit > 1 stores FP32
    partials and the LAST-ARRIVING block of the strip (VcQuantLast's counter protocol:
    acq_rel atomic + gpu fences, relaxed strong loads, ctr self-reset for graph replay)
    sums the ksplit partials in fixed index order and writes Y. Deterministic: the atomic
    only elects WHO reduces; the reduction order is a fixed loop.
    """

    TPB = 128

    def __init__(self, rows: int, n_out: int, K: int, ksplit: int, fix: int = 0):
        assert rows <= 16 and K % 128 == 0
        self.rows, self.n_out, self.K, self.ksplit = rows, n_out, K, ksplit
        # fix: DIAGNOSTIC sync-variant bitmask (g5_gemm_probe.py bisection of the g5-arb race).
        # bit 0 = fence_view_async_shared after every staging round (generic->async proxy
        # visibility of the smem operands); bit 1 = an extra block barrier after every
        # mbarrier_wait (async->generic before the next round's smem overwrite);
        # bit 2 = mbarrier_init_fence after the mbarrier init.
        self.fix = fix
        self.strips = (n_out + 127) // 128
        self.kchunks = K // 128
        assert self.kchunks % ksplit == 0, (K, ksplit)
        self.ck_per = self.kchunks // ksplit
        self.blocks = self.strips * ksplit
        self.mma_tiler = (128, 16, 128)

    @cute.jit
    def __call__(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, Pp32: cute.Tensor,
                 ctr: cute.Tensor, stream):
        tiled_mma = sm100_helpers.make_trivial_tiled_mma(
            BFloat16, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
            Float32, tcgen05.CtaGroup.ONE, self.mma_tiler[:2])
        sA_layout = sm100_helpers.make_smem_layout_a(tiled_mma, self.mma_tiler, BFloat16, 1)
        sB_layout = sm100_helpers.make_smem_layout_b(tiled_mma, self.mma_tiler, BFloat16, 1)
        self.kernel(W, X, Y, Pp32, ctr, tiled_mma, sA_layout, sB_layout).launch(
            grid=[self.blocks, 1, 1], block=[self.TPB, 1, 1], stream=stream, use_pdl=PDL)

    @cute.jit
    def _stage_a(self, tid: Int32, strip: Int32, kbase: Int32, W32: cute.Tensor, sA32: cute.Tensor,
                 r4: cute.Tensor, z4: cute.Tensor):
        """Thread t stages row t of the 128 x 128 W tile: 16 16-byte chunks, swizzled."""
        row_g = strip * 128 + tid
        wrow = (row_g * self.K + kbase) >> 1                    # Int32 word base of the row's chunk range
        for cc in cutlass.range_constexpr(16):
            h = cc // 8
            c8 = cc - h * 8
            dst = cute.make_tensor(
                (sA32.iterator + (h * 4096 + tid * 32 + ((c8 ^ (tid & 7)) << 2))).align(16),
                cute.make_layout((4,)))
            if row_g < self.n_out:
                src = cute.make_tensor((W32.iterator + (wrow + h * 32 + c8 * 4)).align(16),
                                       cute.make_layout((4,)))
                cute.autovec_copy(src, r4)
                cute.autovec_copy(r4, dst)
            else:
                cute.autovec_copy(z4, dst)

    @cute.jit
    def _stage_b(self, tid: Int32, kbase: Int32, X32: cute.Tensor, sB32: cute.Tensor,
                 r4: cute.Tensor, z4: cute.Tensor):
        """16 rows x 16 chunks = 256 16-byte chunks over 128 threads (2 each), swizzled."""
        for rr in cutlass.range_constexpr(2):
            i = rr * self.TPB + tid
            row = i // 16
            cc = i - row * 16
            h = cc // 8
            c8 = cc - h * 8
            dst = cute.make_tensor(
                (sB32.iterator + (h * 512 + row * 32 + ((c8 ^ (row & 7)) << 2))).align(16),
                cute.make_layout((4,)))
            if row < self.rows:
                src = cute.make_tensor(
                    (X32.iterator + ((row * self.K + kbase) >> 1) + h * 32 + c8 * 4).align(16),
                    cute.make_layout((4,)))
                cute.autovec_copy(src, r4)
                cute.autovec_copy(r4, dst)
            else:
                cute.autovec_copy(z4, dst)

    @cute.kernel
    def kernel(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, Pp32: cute.Tensor,
               ctr: cute.Tensor, tiled_mma: cute.TiledMma, sA_layout: cute.ComposedLayout,
               sB_layout: cute.ComposedLayout):
        tid, _, _ = cute.arch.thread_idx()
        bt, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        strip = bt // self.ksplit
        s = bt - strip * self.ksplit
        k0 = s * (self.ck_per * 128)

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_holding_buf: Int32
            sOld: cute.struct.MemRange[Int32, 1]
            sA: cute.struct.Align[cute.struct.MemRange[BFloat16, 128 * 128], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[BFloat16, 16 * 128], 1024]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        mbar_ptr = storage.mbar.data_ptr()
        tmem_holding_buf = storage.tmem_holding_buf
        sOld = storage.sOld.get_tensor(cute.make_layout((1,)))
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sA32 = cute.make_tensor(cute.recast_ptr(storage.sA.data_ptr(), dtype=Int32),
                                cute.make_layout((128 * 64,)))
        sB32 = cute.make_tensor(cute.recast_ptr(storage.sB.data_ptr(), dtype=Int32),
                                cute.make_layout((16 * 64,)))
        W32 = cute.make_tensor(cute.recast_ptr(W.iterator, dtype=Int32),
                               cute.make_layout((self.n_out * self.K // 2,)))
        X32 = cute.make_tensor(cute.recast_ptr(X.iterator, dtype=Int32),
                               cute.make_layout((self.rows * self.K // 2,)))

        if tid == 0:
            cute.arch.mbarrier_init(mbar_ptr, 1)
            if cutlass.const_expr(self.fix & 4):
                cute.arch.mbarrier_init_fence()

        r4 = cute.make_rmem_tensor((4,), Int32)
        z4 = cute.make_rmem_tensor((4,), Int32)
        for i in cutlass.range_constexpr(4):
            z4[i] = 0

        # chunk 0 of A: BEFORE the PDL wait (weights are call inputs; overlap the producer grid)
        self._stage_a(tid, strip, k0, W32, sA32, r4, z4)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        self._stage_b(tid, k0, X32, sB32, r4, z4)
        if cutlass.const_expr(self.fix & 1):
            cute.arch.fence_view_async_shared()
        # LATE tmem alloc (IndexScoresT5L): the pre-wait A stage above overlapped any tmem holder
        if warp == 0:
            cute.arch.alloc_tmem(Int32(512), tmem_holding_buf)
            cute.arch.sync_warp()
        cute.arch.barrier()

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        thr_mma = tiled_mma.get_slice(0)
        tCtAcc_fake = thr_mma.make_fragment_C(acc_shape)
        tmem_ptr = cute.make_ptr(Float32, 0, mem_space=cute.AddressSpace.tmem, assumed_align=16)
        acc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

        # chunk 0 MMA (peeled: ACCUMULATE starts False)
        if warp == 0:
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for j in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc, tCrA[None, None, (i, j), 0], tCrB[None, None, (i, j), 0], acc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(mbar_ptr)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.mbarrier_wait(mbar_ptr, Int32(0))
        if cutlass.const_expr(self.fix & 2):
            cute.arch.barrier()

        # remaining chunks: stage (smem free after the wait above), barrier, MMA, wait
        if cutlass.const_expr(self.ck_per > 1):
            for cki in cutlass.range(self.ck_per - 1):
                ck = cki + 1
                kbase = k0 + ck * 128
                self._stage_a(tid, strip, kbase, W32, sA32, r4, z4)
                self._stage_b(tid, kbase, X32, sB32, r4, z4)
                if cutlass.const_expr(self.fix & 1):
                    cute.arch.fence_view_async_shared()
                cute.arch.barrier()
                if warp == 0:
                    tCrA = tiled_mma.make_fragment_A(sA)
                    tCrB = tiled_mma.make_fragment_B(sB)
                    for j in cutlass.range_constexpr(2):
                        for i in cutlass.range_constexpr(4):
                            cute.gemm(tiled_mma, acc, tCrA[None, None, (i, j), 0], tCrB[None, None, (i, j), 0], acc)
                    with cute.arch.elect_one():
                        tcgen05.commit(mbar_ptr)
                cute.arch.mbarrier_wait(mbar_ptr, ck & 1)
                if cutlass.const_expr(self.fix & 2):
                    cute.arch.barrier()

        # epilogue: thread t <-> strip column t, element j <-> activation row j (g5_layout_probe)
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)), Float32)
        thr_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, acc).get_slice(tid)
        tS_t2r = thr_tmem_load.partition_S(acc)
        frag_shape = thr_tmem_load.partition_D(cute.make_identity_tensor(acc.shape)).shape
        tSrS = cute.make_rmem_tensor(frag_shape, Float32)
        cute.copy(thr_tmem_load, tS_t2r, tSrS)
        cute.arch.fence_view_async_tmem_load()

        g = strip * 128 + tid                                   # this thread's global output column
        if cutlass.const_expr(self.ksplit == 1):
            if g < self.n_out:
                for j in cutlass.range_constexpr(self.rows):
                    Y[j * self.n_out + g] = tSrS[j].to(BFloat16)
        else:
            base = ((strip * self.ksplit + s) * self.TPB + tid) * 16
            for j in cutlass.range_constexpr(16):
                Pp32[base + j] = tSrS[j].bitcast(Int32)
            cute.arch.fence_acq_rel_gpu()                       # release this thread's partials
            cute.arch.barrier()                                 # whole block's partials are out
            if tid == 0:
                sOld[0] = cute.arch.atomic_add(ctr.iterator + strip, Int32(1),
                                               sem="acq_rel", scope="gpu")
            cute.arch.barrier()
            if sOld[0] == self.ksplit - 1:                      # last block of the strip reduces
                cute.arch.fence_acq_rel_gpu()                   # acquire
                if g < self.n_out:
                    for j in cutlass.range_constexpr(self.rows):
                        t = Float32(0.0)
                        for sp in cutlass.range_constexpr(self.ksplit):
                            slot = ((strip * self.ksplit + sp) * self.TPB + tid) * 16 + j
                            w = cute.arch.load(Pp32.iterator + slot, Int32, sem="relaxed", scope="gpu")
                            t = t + w.bitcast(Float32)
                        Y[j * self.n_out + g] = t.to(BFloat16)
                cute.arch.barrier()
                if tid == 0:
                    cute.arch.store(ctr.iterator + strip, Int32(0), sem="release", scope="gpu")

        cute.arch.barrier()
        if warp == 0:
            tmem_ptr_dealloc = cute.arch.retrieve_tmem_ptr(
                Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf)
            cute.arch.dealloc_tmem(tmem_ptr_dealloc, Int32(512))


class Bf16GemmT5V2(Bf16GemmT5):

    @cute.jit
    def __call__(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, Pp32: cute.Tensor,
                 ctr: cute.Tensor, stream):
        tiled_mma = sm100_helpers.make_trivial_tiled_mma(
            BFloat16, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,
            Float32, tcgen05.CtaGroup.ONE, self.mma_tiler[:2])
        sA_layout = sm100_helpers.make_smem_layout_a(tiled_mma, self.mma_tiler, BFloat16, 2)
        sB_layout = sm100_helpers.make_smem_layout_b(tiled_mma, self.mma_tiler, BFloat16, 2)
        mA = cute.make_tensor(W.iterator,
                              cute.make_layout((self.n_out, self.K), stride=(self.K, 1)))
        mB = cute.make_tensor(X.iterator,
                              cute.make_layout((self.rows, self.K), stride=(self.K, 1)))
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            op, mA, cute.select(sA_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            op, mB, cute.select(sB_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        self.kernel(Y, Pp32, ctr, tiled_mma, sA_layout, sB_layout,
                    tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b).launch(
            grid=[self.blocks, 1, 1], block=[self.TPB, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, Y: cute.Tensor, Pp32: cute.Tensor, ctr: cute.Tensor,
               tiled_mma: cute.TiledMma, sA_layout: cute.ComposedLayout,
               sB_layout: cute.ComposedLayout, tma_atom_a: cute.CopyAtom,
               mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        bt, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        strip = bt // self.ksplit
        s = bt - strip * self.ksplit
        ck0 = s * self.ck_per                        # this block's first K chunk (global index)

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, 4]   # tma[0], tma[1], mma[0], mma[1]
            tmem_holding_buf: Int32
            sOld: cute.struct.MemRange[Int32, 1]
            sA: cute.struct.Align[cute.struct.MemRange[BFloat16, 2 * 128 * 128], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[BFloat16, 2 * 16 * 128], 1024]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        tma_bar0 = storage.mbar.data_ptr()
        tma_bar1 = storage.mbar.data_ptr() + 1
        mma_bar0 = storage.mbar.data_ptr() + 2
        mma_bar1 = storage.mbar.data_ptr() + 3
        tmem_holding_buf = storage.tmem_holding_buf
        sOld = storage.sOld.get_tensor(cute.make_layout((1,)))
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)

        if tid == 0:
            cute.arch.mbarrier_init(tma_bar0, 1)
            cute.arch.mbarrier_init(tma_bar1, 1)
            cute.arch.mbarrier_init(mma_bar0, 1)
            cute.arch.mbarrier_init(mma_bar1, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        thr_mma = tiled_mma.get_slice(0)
        gA_mk = cute.local_tile(mA_tma, cute.select(self.mma_tiler, mode=[0, 2]), (None, None))
        tSgA = thr_mma.partition_A(gA_mk)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, cute.make_layout(1),
            cute.group_modes(sA, 0, 3), cute.group_modes(tSgA, 0, 3))
        gB_nk = cute.local_tile(mB_tma, cute.select(self.mma_tiler, mode=[1, 2]), (None, None))
        tSgB = thr_mma.partition_B(gB_nk)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, 0, cute.make_layout(1),
            cute.group_modes(sB, 0, 3), cute.group_modes(tSgB, 0, 3))
        EXP = Int32(128 * 128 * 2 + 16 * 128 * 2)    # A 32 KB + B 4 KB per stage fill

        # A chunk 0/1 stream BEFORE the PDL wait (weights are call inputs; the expect_tx
        # covers A+B per buffer and the barrier completes once B lands after the wait)
        if warp == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(tma_bar0, EXP)
            cute.copy(tma_atom_a, tAgA[None, strip, ck0], tAsA[None, 0], tma_bar_ptr=tma_bar0)
            if cutlass.const_expr(self.ck_per > 1):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(tma_bar1, EXP)
                cute.copy(tma_atom_a, tAgA[None, strip, ck0 + 1], tAsA[None, 1],
                          tma_bar_ptr=tma_bar1)
        pdl_start()
        if warp == 0:
            cute.copy(tma_atom_b, tBgB[None, 0, ck0], tBsB[None, 0], tma_bar_ptr=tma_bar0)
            if cutlass.const_expr(self.ck_per > 1):
                cute.copy(tma_atom_b, tBgB[None, 0, ck0 + 1], tBsB[None, 1],
                          tma_bar_ptr=tma_bar1)
            cute.arch.alloc_tmem(Int32(512), tmem_holding_buf)
            cute.arch.sync_warp()
        cute.arch.barrier()

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = thr_mma.make_fragment_C(acc_shape)
        tmem_ptr = cute.make_ptr(Float32, 0, mem_space=cute.AddressSpace.tmem, assumed_align=16)
        acc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)

        # peeled chunk 0 (buffer 0): ACCUMULATE starts False
        cute.arch.mbarrier_wait(tma_bar0, Int32(0))
        if warp == 0:
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for j in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc, tCrA[None, None, (i, j), 0],
                              tCrB[None, None, (i, j), 0], acc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(mma_bar0)
            cute.arch.relinquish_tmem_alloc_permit()

        # pipeline: while MMA(ck) runs on buffer b, TMA(ck+1) is in flight into 1-b; buffer
        # 1-b is re-filled with chunk ck+1 only after ITS previous MMA (ck-1) committed
        if cutlass.const_expr(self.ck_per > 1):
            for cki in cutlass.range(self.ck_per - 1):
                ck = cki + 1
                b = ck & 1
                if ck + 1 < self.ck_per:            # prefetch chunk ck+1 into buffer 1-b
                    if b == 1:                      # 1-b == 0
                        cute.arch.mbarrier_wait(mma_bar0, ((ck - 1) >> 1) & 1)
                        if warp == 0:
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(tma_bar0, EXP)
                            cute.copy(tma_atom_a, tAgA[None, strip, ck0 + ck + 1],
                                      tAsA[None, 0], tma_bar_ptr=tma_bar0)
                            cute.copy(tma_atom_b, tBgB[None, 0, ck0 + ck + 1],
                                      tBsB[None, 0], tma_bar_ptr=tma_bar0)
                    else:                           # 1-b == 1
                        cute.arch.mbarrier_wait(mma_bar1, ((ck - 1) >> 1) & 1)
                        if warp == 0:
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(tma_bar1, EXP)
                            cute.copy(tma_atom_a, tAgA[None, strip, ck0 + ck + 1],
                                      tAsA[None, 1], tma_bar_ptr=tma_bar1)
                            cute.copy(tma_atom_b, tBgB[None, 0, ck0 + ck + 1],
                                      tBsB[None, 1], tma_bar_ptr=tma_bar1)
                if b == 1:
                    cute.arch.mbarrier_wait(tma_bar1, (ck >> 1) & 1)
                    if warp == 0:
                        for j in cutlass.range_constexpr(2):
                            for i in cutlass.range_constexpr(4):
                                cute.gemm(tiled_mma, acc, tCrA[None, None, (i, j), 1],
                                          tCrB[None, None, (i, j), 1], acc)
                        with cute.arch.elect_one():
                            tcgen05.commit(mma_bar1)
                else:
                    cute.arch.mbarrier_wait(tma_bar0, (ck >> 1) & 1)
                    if warp == 0:
                        for j in cutlass.range_constexpr(2):
                            for i in cutlass.range_constexpr(4):
                                cute.gemm(tiled_mma, acc, tCrA[None, None, (i, j), 0],
                                          tCrB[None, None, (i, j), 0], acc)
                        with cute.arch.elect_one():
                            tcgen05.commit(mma_bar0)

        # last chunk's MMA must be complete before the tmem load (commits are in issue order)
        last = self.ck_per - 1
        if cutlass.const_expr((self.ck_per - 1) & 1 == 1):
            cute.arch.mbarrier_wait(mma_bar1, (last >> 1) & 1)
        else:
            cute.arch.mbarrier_wait(mma_bar0, (last >> 1) & 1)

        # epilogue: thread t <-> strip column t, element j <-> activation row j (v1's, verbatim)
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)), Float32)
        thr_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, acc).get_slice(tid)
        tS_t2r = thr_tmem_load.partition_S(acc)
        frag_shape = thr_tmem_load.partition_D(cute.make_identity_tensor(acc.shape)).shape
        tSrS = cute.make_rmem_tensor(frag_shape, Float32)
        cute.copy(thr_tmem_load, tS_t2r, tSrS)
        cute.arch.fence_view_async_tmem_load()

        g = strip * 128 + tid
        if cutlass.const_expr(self.ksplit == 1):
            if g < self.n_out:
                for j in cutlass.range_constexpr(self.rows):
                    Y[j * self.n_out + g] = tSrS[j].to(BFloat16)
        else:
            base = ((strip * self.ksplit + s) * self.TPB + tid) * 16
            for j in cutlass.range_constexpr(16):
                Pp32[base + j] = tSrS[j].bitcast(Int32)
            cute.arch.fence_acq_rel_gpu()
            cute.arch.barrier()
            if tid == 0:
                sOld[0] = cute.arch.atomic_add(ctr.iterator + strip, Int32(1),
                                               sem="acq_rel", scope="gpu")
            cute.arch.barrier()
            if sOld[0] == self.ksplit - 1:
                cute.arch.fence_acq_rel_gpu()
                if g < self.n_out:
                    for j in cutlass.range_constexpr(self.rows):
                        t = Float32(0.0)
                        for sp in cutlass.range_constexpr(self.ksplit):
                            slot = ((strip * self.ksplit + sp) * self.TPB + tid) * 16 + j
                            w = cute.arch.load(Pp32.iterator + slot, Int32,
                                               sem="relaxed", scope="gpu")
                            t = t + w.bitcast(Float32)
                        Y[j * self.n_out + g] = t.to(BFloat16)
                cute.arch.barrier()
                if tid == 0:
                    cute.arch.store(ctr.iterator + strip, Int32(0), sem="release", scope="gpu")

        cute.arch.barrier()
        if warp == 0:
            tmem_ptr_dealloc = cute.arch.retrieve_tmem_ptr(
                Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf)
            cute.arch.dealloc_tmem(tmem_ptr_dealloc, Int32(512))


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

    def __init__(self, iqk: IndexQueryKey, gem: Bf16Gemm, mla: MlaQuery, forced=None, hh_zero: int = 0, tf: bool = False,
                 ctr_zero: int = -1, iq_gather: int = 0, iq_direct: bool = False):
        assert WARP * gem.segs == 128 and gem.fp8_row == mla.row and gem.batch == mla.H
        self.iqk, self.gem, self.mla, self.forced = iqk, gem, mla, forced
        self.iq_direct = bool(iq_direct)
        assert not self.iq_direct or (iq_gather > 0 and iqk.dense)
        self.iq_gather = int(iq_gather)
        assert not self.iq_gather or (_ld_v4_relaxed is not None and self.iq_gather >= iqk.heads * iqk.dim and iqk.dim == 128)
        self.tf = bool(tf)
        # ctr_zero (T5Q_DYN): the HHF offset of the 16 ints holding the pass's span-queue counter (and the t5q_diag record), zeroed by
        # block 0 before its waits -- the pass's CTAs grab from the counter after their PDL wait on this grid; -1 = none
        self.ctr_zero = int(ctr_zero)
        self.n_iqk = iqk.M * (iqk.heads + 1)
        self.n_kc = gem.blocks
        self.rope_threads = mla.M * mla.H * mla.rope
        self.n_rope = (self.rope_threads + 127) // 128
        self.forced_threads = forced.M * forced.topk if forced is not None else 0
        self.n_forced = (self.forced_threads + 127) // 128
        self.nblocks = self.n_iqk + self.n_kc + self.n_rope + self.n_forced
        self.hh_zero = int(hh_zero)

    @cute.jit
    def __call__(self, v: cute.Tensor, kg: cute.Tensor, lw: cute.Tensor, lb: cute.Tensor, cos_sin: cute.Tensor,
                 pos: cute.Tensor, fp8_max: cute.Tensor, iq8: cute.Tensor, gates: cute.Tensor, ix8: cute.Tensor,
                 ixf: cute.Tensor, Wb: cute.Tensor, mq8: cute.Tensor, sel: cute.Tensor, hh: cute.Tensor, stream):
        assert not self.iq_gather, 'iq_gather: call_g (the gather buffer argument)'
        tmb = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(v, kg, lw, lb, cos_sin, pos, fp8_max, iq8, gates, ix8, ixf, Wb, mq8, sel, hh, v, tmb).launch(
            grid=[self.nblocks, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=PDL)

    @cute.jit
    def call_g(self, v: cute.Tensor, kg: cute.Tensor, lw: cute.Tensor, lb: cute.Tensor, cos_sin: cute.Tensor,
               pos: cute.Tensor, fp8_max: cute.Tensor, iq8: cute.Tensor, gates: cute.Tensor, ix8: cute.Tensor,
               ixf: cute.Tensor, Wb: cute.Tensor, mq8: cute.Tensor, sel: cute.Tensor, hh: cute.Tensor, gb: cute.Tensor, stream):
        """iq_gather form: `gb` BF16 [>= M, iq_gather] = this rank's copy of the index-query gather buffer."""
        tmb = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(v, kg, lw, lb, cos_sin, pos, fp8_max, iq8, gates, ix8, ixf, Wb, mq8, sel, hh, gb, tmb).launch(
            grid=[self.nblocks, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=PDL)

    @cute.jit
    def _poll_iq(self, m: Int32, h: Int32, t: Int32, v: cute.Tensor, gb: cute.Tensor):
        """iq_gather: thread t < 16 polls chunk t (16 B) of head h's 128 index-query columns of row m in the gather buffer until no
        word is the sentinel, copies it into `v` and refills it; one block barrier."""
        if t < Int32(16):
            goff = m * self.iq_gather + h * 128 + t * 8
            w = _ld_v4_relaxed(gb.iterator + goff)
            bad = _word_has_sentinel(w[0]) | _word_has_sentinel(w[1]) | _word_has_sentinel(w[2]) | _word_has_sentinel(w[3])
            while bad != 0:
                _nanosleep(32)
                w = _ld_v4_relaxed(gb.iterator + goff)
                bad = _word_has_sentinel(w[0]) | _word_has_sentinel(w[1]) | _word_has_sentinel(w[2]) | _word_has_sentinel(w[3])
            _st_v4(v.iterator + (m * self.iqk.v_width + self.iqk.iq_off + h * 128 + t * 8), w[0], w[1], w[2], w[3])
            _st_v4_relaxed(gb.iterator + goff, Int32(_SENT32), Int32(_SENT32), Int32(_SENT32), Int32(_SENT32))
        cute.arch.barrier()

    @cute.jit
    def _iq_direct(self, m: Int32, h: Int32, d: Int32, kg: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
                   fp8_max: cute.Tensor, iq8: cute.Tensor, gates: cute.Tensor, gb: cute.Tensor):
        """iq_direct (see __init__): IndexQueryKey.body's query branch for head h of row m, its operand polled from the gather buffer."""
        iqk = self.iqk
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=8)
        p = pos[m].to(Int32)                                     # the constant operands first
        j = (d >> 1) if d < iqk.rope else 0
        cosv = cos_sin[p * iqk.rope + j]
        sinv = cos_sin[p * iqk.rope + iqk.rope // 2 + j]
        fmax = fp8_max[0]
        waddr = (gb.iterator + (m * self.iq_gather + h * 128 + (d & -2))).toint()   # the word of dims (d & ~1, d | 1)
        w = cute.arch.inline_ptx(LD_B32_GPU, write_only_types=[Int32], read_only_args=[waddr])
        while _word_has_sentinel(w) != 0:
            _nanosleep(32)
            w = cute.arch.inline_ptx(LD_B32_GPU, write_only_types=[Int32], read_only_args=[waddr])
        lo, hi = _unpack_bf16x2(w)
        x = lo if (d & 1) == 0 else hi
        other = hi if (d & 1) == 0 else lo
        rot = (x * cosv - other * sinv) if (d & 1) == 0 else (other * sinv + x * cosv)
        x = rot if d < iqk.rope else x
        amax = block_amax(cute.math.absf(x), buf, 4)
        # every thread has read its word (block_amax's barrier): the even thread of each pair refills it
        if (d & 1) == 0:
            cute.arch.inline_ptx(ST_B32_GPU, read_only_args=[waddr, Int32(_SENT32)])
        amax = amax if amax > Float32(1e-4) else Float32(1e-4)
        scale = amax / fmax
        inv = Float32(1.0) / scale
        iq8[(m * iqk.heads + h) * 128 + d] = (x * inv).to(Float8E4M3FN)
        if d == 0:
            gw = kg[m * iqk.kg_width + iqk.gate_off + h].to(Float32)
            gates[m * iqk.heads + h] = (gw * Float32(iqk.gate_scale)) * scale

    @cute.jit
    def _key_direct(self, m: Int32, d: Int32, kg: cute.Tensor, lw: cute.Tensor, lb: cute.Tensor, cos_sin: cute.Tensor,
                    pos: cute.Tensor, fp8_max: cute.Tensor, ix8: cute.Tensor, ixf: cute.Tensor):
        """iq_direct (see __init__): IndexQueryKey.body's key branch for row m with its constant operands loaded before the PDL wait."""
        iqk = self.iqk
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=8)
        buf_m = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=8)
        buf_v = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=8)
        p = pos[m].to(Int32)
        lwd = lw[d]
        lbd = lb[d]
        j = d >> 1 if d < iqk.rope else 0
        cosv = cos_sin[p * iqk.rope + j]
        sinv = cos_sin[p * iqk.rope + iqk.rope // 2 + j]
        fmax = fp8_max[0]
        pdl_start()                                              # `kg` (two grids back): waits for the chain's order
        x = kg[m * iqk.kg_width + d].to(Float32)
        mean = block_sum(x, buf_m, 4) / Float32(128.0)
        c = x - mean
        var = block_sum(c * c, buf_v, 4) / Float32(128.0)
        y = (c * cute.math.rsqrt(var + Float32(iqk.ln_eps))) * lwd + lbd
        other = cute.arch.shuffle_sync_bfly(y, offset=1, mask=-1, mask_and_clamp=31)
        rot = (y * cosv - other * sinv) if (d & 1) == 0 else (other * sinv + y * cosv)
        y = rot if d < iqk.rope else y
        y = y.to(BFloat16).to(Float32)
        amax = block_amax(cute.math.absf(y), buf, 4)
        amax = amax if amax > Float32(1e-4) else Float32(1e-4)
        scale = amax / fmax
        inv = Float32(1.0) / scale
        page = p // iqk.page
        slot = p - page * iqk.page
        ix8[page * iqk.page_bytes + slot * 128 + d] = (y * inv).to(Float8E4M3FN)
        if d == 0:
            ixf[page * (iqk.page_bytes // 4) + iqk.page * 32 + slot] = scale

    @cute.kernel
    def kernel(self, v: cute.Tensor, kg: cute.Tensor, lw: cute.Tensor, lb: cute.Tensor, cos_sin: cute.Tensor,
               pos: cute.Tensor, fp8_max: cute.Tensor, iq8: cute.Tensor, gates: cute.Tensor, ix8: cute.Tensor,
               ixf: cute.Tensor, Wb: cute.Tensor, mq8: cute.Tensor, sel: cute.Tensor, hh: cute.Tensor, gb: cute.Tensor,
               tmb: cute.TiledMma):
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(PDL and self.tf):
            cute.arch.griddepcontrol_launch_dependents()          # tf: the pass launches now; its dead CTAs churn under this grid
        if cutlass.const_expr(self.hh_zero > 0):
            zero_hh_seg(hh, bidx, t, self.nblocks, 128, self.hh_zero, FRS_HB, 0, 256)   # pass_hist: the rows' level-0 histograms, before any wait
        if cutlass.const_expr(self.ctr_zero >= 0):
            if (bidx == 0) & (t < 16):
                hh[self.ctr_zero + t] = 0                        # T5Q_DYN: the span queue's counter (+ the diag record), before any wait
        if bidx < self.n_iqk:
            if cutlass.const_expr(self.iq_direct):
                local = bidx % (self.iqk.heads + 1)
                if local < self.iqk.heads:
                    if cutlass.const_expr(PDL):
                        cute.arch.griddepcontrol_launch_dependents()   # query block: polls the gather buffer, no wait
                    self._iq_direct(bidx // (self.iqk.heads + 1), local, t, kg, cos_sin, pos, fp8_max, iq8, gates, gb)
                else:
                    self._key_direct(bidx // (self.iqk.heads + 1), t, kg, lw, lb, cos_sin, pos, fp8_max, ix8, ixf)
            elif cutlass.const_expr(self.iq_gather > 0):
                local = bidx % (self.iqk.heads + 1)
                if local < self.iqk.heads:
                    # query block: its head's columns arrive through the gather buffer (self-validating) -- no wait, trigger at once
                    if cutlass.const_expr(PDL):
                        cute.arch.griddepcontrol_launch_dependents()
                    self._poll_iq(bidx // (self.iqk.heads + 1), local, t, v, gb)
                else:
                    pdl_start()                                    # key block: reads `kg` (two grids back); waits for the chain's order
            elif cutlass.const_expr(PDL and PDL_IKM_KEY):
                if bidx % (self.iqk.heads + 1) == self.iqk.heads:
                    cute.arch.griddepcontrol_launch_dependents()   # key block: reads only `kg`, two grids back (PDL_IKM_KEY)
                else:
                    pdl_start()                                    # query block reads `v` (the immediate producer): wait
            else:
                pdl_start()
            if cutlass.const_expr(not self.iq_direct):
                self.iqk.body(bidx, v, kg, lw, lb, cos_sin, pos, fp8_max, iq8, gates, ix8, ixf)
        else:
            if bidx < self.n_iqk + self.n_kc:
                if cutlass.const_expr(PDL and PDL_GEMM_PF):
                    self.gem.body_pf(bidx - self.n_iqk, Wb, v, mq8, tmb)
                else:
                    pdl_start()
                    self.gem.body(bidx - self.n_iqk, Wb, v, mq8, tmb)
            else:
                if bidx < self.n_iqk + self.n_kc + self.n_rope:
                    pdl_start()
                    flat = (bidx - self.n_iqk - self.n_kc) * 128 + t
                    if flat < self.rope_threads:
                        self.mla.rope_body(flat, v, cos_sin, pos, mq8)
                else:
                    if cutlass.const_expr(self.forced is not None):
                        if cutlass.const_expr(PDL and PDL_IKM_FORCED):
                            cute.arch.griddepcontrol_launch_dependents()   # forced selection reads only `pos`, a graph input
                        else:
                            pdl_start()
                        i = (bidx - self.n_iqk - self.n_kc - self.n_rope) * 128 + t
                        if i < self.forced_threads:
                            self.forced.body(i, pos, sel)


class FusedNormsWk:

    def __init__(self, ln: LatentNorms2, gem: Bf16Gemm, tf: bool = False, pipe: int = 0, gather: bool = False,
                 own_cols: tuple = (0, 0), wait_end: bool = False, direct: bool = False):
        assert gem.segs * WARP == ln.BLOCK
        self.ln, self.gem = ln, gem
        self.direct = bool(direct)
        assert not self.direct or (gather and own_cols[1] == 0 and ln.GPW == 1 and ln.q_lora % 4 == 0 and ln.kv_lora % 4 == 0
                                   and ln.rope % 4 == 0)
        self.wait_end = bool(wait_end)
        self.n_ln = 2 * ln.M
        # own_cols (gather form 2): (c0, n) = this rank's own column range of the latent; those chunks are polled in the LOCAL `u`
        # (the root GEMM's epilogue plain-stores them there, sanitized) instead of through the multicast loopback, and the norm
        # block refills them with the sentinel after its body (so `u` must be sentinel-filled at setup; no other kernel reads `u`).
        self.own_cols = (int(own_cols[0]), int(own_cols[1]))
        assert self.own_cols[0] % 8 == 0 and self.own_cols[1] % 8 == 0
        self.gather = bool(gather)
        assert not self.gather or (_ld_v4_relaxed is not None and ln.width % 8 == 0 and ln.q_lora % 8 == 0 and ln.BLOCK >= ln.q_lora // 8)
        # tf (TUNE['tf'] bit 1): the norm blocks launch_dependents BEFORE their wait on the qkv linear, so the
        # dependent grid (the staged q2 linear, 12 MB of weights) starts its pre-wait cp.async weight stream under
        # the qkv linear instead of after it. Waits still gate on grid completion: bit-equal. The wk GEMM blocks
        # already trigger at once (PDL_WK_NOWAIT), so with tf every block triggers at launch.
        self.tf = tf
        self.pipe = pipe

    @cute.jit
    def __call__(self, u: cute.Tensor, nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, ql: cute.Tensor,
                 kv8: cute.Tensor, Wb: cute.Tensor, Xb: cute.Tensor, Yb: cute.Tensor, stream):
        assert not self.gather, 'gather: call_g (the gather buffer argument)'
        tmb = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(u, nw, cos_sin, pos, ql, kv8, Wb, Xb, Yb, u, tmb).launch(
            grid=[self.n_ln + self.gem.blocks, 1, 1], block=[self.ln.BLOCK, 1, 1], stream=stream, use_pdl=PDL)

    @cute.jit
    def call_g(self, u: cute.Tensor, nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, ql: cute.Tensor,
               kv8: cute.Tensor, Wb: cute.Tensor, Xb: cute.Tensor, Yb: cute.Tensor, gb: cute.Tensor, stream):
        """gather form: `gb` BF16 [>= M, width] = this rank's copy of the symmetric gather buffer (unused when not gather)."""
        tmb = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(u, nw, cos_sin, pos, ql, kv8, Wb, Xb, Yb, gb, tmb).launch(
            grid=[self.n_ln + self.gem.blocks, 1, 1], block=[self.ln.BLOCK, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, u: cute.Tensor, nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, ql: cute.Tensor,
               kv8: cute.Tensor, Wb: cute.Tensor, Xb: cute.Tensor, Yb: cute.Tensor, gb: cute.Tensor, tmb: cute.TiledMma):
        bidx, _, _ = cute.arch.block_idx()
        if bidx < self.n_ln:
            if cutlass.const_expr(self.direct):
                if cutlass.const_expr(PDL):
                    cute.arch.griddepcontrol_launch_dependents()   # no wait: the latent arrives through the gather buffer
                self._norm_direct(bidx, nw, cos_sin, pos, ql, kv8, gb)
            else:
                if cutlass.const_expr(self.gather):
                    if cutlass.const_expr(PDL):
                        cute.arch.griddepcontrol_launch_dependents()   # no wait: the latent arrives through the gather buffer
                    self._poll_gather(bidx, u, gb)
                elif cutlass.const_expr(PDL and self.tf):
                    cute.arch.griddepcontrol_launch_dependents()
                    cute.arch.griddepcontrol_wait()                  # the norms read the qkv linear's `u`: still wait
                else:
                    pdl_start()                                      # the norms read the qkv linear's `u`: wait
                self.ln.body(bidx, u, nw, cos_sin, pos, ql, kv8)
            if cutlass.const_expr(self.gather and self.own_cols[1] > 0):
                self._refill_own(bidx, u)                        # gather form 2: the own chunks of `u` back to the sentinel
            if cutlass.const_expr(PDL and self.gather and self.wait_end):
                cute.arch.griddepcontrol_wait()                  # ROOT_AR: complete only after the root grid
        else:
            if cutlass.const_expr(PDL and PDL_WK_NOWAIT):
                cute.arch.griddepcontrol_launch_dependents()
            else:
                pdl_start()
            if cutlass.const_expr(self.pipe > 0):
                # Xb is either `pre` (a graph input) or pack_qkv's lane-packed operand, TWO grids back: this grid is
                # launched only after every block of the qkv linear has passed its own griddepcontrol.wait (= pack_qkv
                # complete and visible) and triggered -- the PDL_WK_NOWAIT / PDL_IKM_KEY completeness argument
                self.gem.body_pipe(bidx - self.n_ln, Wb, Xb, Yb, tmb, self.pipe)
            else:
                self.gem.body(bidx - self.n_ln, Wb, Xb, Yb, tmb)


    @cute.jit
    def _poll_gather(self, bidx: Int32, u: cute.Tensor, gb: cute.Tensor):
        """gather: this norm block's half of row m -- the q block (even) the chunks of columns [0, q_lora), the k block (odd) the
        rest -- polled from the gather buffer until no word is the sentinel, copied into `u`, refilled; one block barrier."""
        t, _, _ = cute.arch.thread_idx()
        m = bidx // 2
        is_q = (bidx - m * 2) == 0
        W8 = cutlass.const_expr(self.ln.width // 8)
        Q8 = cutlass.const_expr(self.ln.q_lora // 8)
        lo = Int32(0) if is_q else Int32(Q8)
        n = Int32(Q8) if is_q else Int32(W8 - Q8)
        O0 = cutlass.const_expr(self.own_cols[0] // 8)
        O1 = cutlass.const_expr((self.own_cols[0] + self.own_cols[1]) // 8)
        if t < n:
            c = lo + t
            off = m * self.ln.width + c * 8
            own = (c >= Int32(O0)) & (c < Int32(O1)) if cutlass.const_expr(self.own_cols[1] > 0) else False
            if own:
                # gather form 2: this rank's own chunk, plain-stored into `u` by the root GEMM's epilogue (sanitized): poll it there
                v = _ld_v4_relaxed(u.iterator + off)
                bad = _word_has_sentinel(v[0]) | _word_has_sentinel(v[1]) | _word_has_sentinel(v[2]) | _word_has_sentinel(v[3])
                while bad != 0:
                    _nanosleep(32)
                    v = _ld_v4_relaxed(u.iterator + off)
                    bad = _word_has_sentinel(v[0]) | _word_has_sentinel(v[1]) | _word_has_sentinel(v[2]) | _word_has_sentinel(v[3])
            else:
                v = _ld_v4_relaxed(gb.iterator + off)
                bad = _word_has_sentinel(v[0]) | _word_has_sentinel(v[1]) | _word_has_sentinel(v[2]) | _word_has_sentinel(v[3])
                while bad != 0:
                    _nanosleep(32)
                    v = _ld_v4_relaxed(gb.iterator + off)
                    bad = _word_has_sentinel(v[0]) | _word_has_sentinel(v[1]) | _word_has_sentinel(v[2]) | _word_has_sentinel(v[3])
                _st_v4(u.iterator + off, v[0], v[1], v[2], v[3])
                _st_v4_relaxed(gb.iterator + off, Int32(_SENT32), Int32(_SENT32), Int32(_SENT32), Int32(_SENT32))
        cute.arch.barrier()                                      # the row's half is in `u` before the norm reads it

    @cute.jit
    def _poll_piece(self, gb: cute.Tensor, off: Int32):
        """direct: the two words (4 BF16 columns) of the latent gather buffer at element offset `off` (a multiple of 4), polled
        until neither holds the sentinel; the piece is NOT refilled here."""
        addr = (gb.iterator + off).toint()
        w0, w1 = cute.arch.inline_ptx(LD_V2_GPU, write_only_types=[Int32, Int32], read_only_args=[addr])
        bad = _word_has_sentinel(w0) | _word_has_sentinel(w1)
        while bad != 0:
            _nanosleep(32)
            w0, w1 = cute.arch.inline_ptx(LD_V2_GPU, write_only_types=[Int32, Int32], read_only_args=[addr])
            bad = _word_has_sentinel(w0) | _word_has_sentinel(w1)
        return w0, w1

    @cute.jit
    def _refill_piece(self, gb: cute.Tensor, off: Int32):
        cute.arch.inline_ptx(ST_V2_GPU, read_only_args=[(gb.iterator + off).toint(), Int32(_SENT32), Int32(_SENT32)])

    @cute.jit
    def _norm_direct(self, bidx: Int32, nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, ql: cute.Tensor,
                     kv8: cute.Tensor, gb: cute.Tensor):
        """direct (see __init__): the norm block of row m = bidx // 2 (even: the q latent, odd: kv latent + rope) from the gather
        buffer's 8-byte pieces into registers -- LatentNorms2W.q_body / k_body with the constant operands loaded first."""
        ln = self.ln
        t, _, _ = cute.arch.thread_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        buf_ss = smem.allocate_tensor(Float32, cute.make_layout((ln.WARPS,)), byte_alignment=8)
        m = bidx // 2
        is_q = (bidx - m * 2) == 0
        W = cutlass.const_expr(ln.width)
        if is_q:                                        # block-uniform branch: barriers stay collective
            is_g = warp < ln.QW
            w = warp if is_g else 0
            k0 = w * 128 + lane * 4
            nv = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((nw.iterator + k0).align(16), cute.make_layout((4,))), nv)   # before the poll
            xs = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
            sq = Float32(0.0)
            if is_g:
                off = m * W + k0
                w0, w1 = self._poll_piece(gb, off)
                self._refill_piece(gb, off)              # this thread's piece only (the q block reads every q piece once)
                x0, x1 = _unpack_bf16x2(w0)
                x2, x3 = _unpack_bf16x2(w1)
                xs = [x0, x1, x2, x3]
                for c in cutlass.range_constexpr(4):
                    sq = sq + xs[c] * xs[c]
            tot = block_sum(sq if is_g else Float32(0.0), buf_ss, ln.WARPS)
            r = cute.math.rsqrt(tot / Float32(float(ln.q_lora)) + Float32(ln.eps))
            ys = []
            for c in cutlass.range_constexpr(4):
                ys.append(((xs[c] * r) * nv[c]).to(BFloat16).to(Float32))
            if is_g:
                if cutlass.const_expr(ln.ql_packed):
                    rg = m // MMA_ROWS_B
                    rr = m - rg * MMA_ROWS_B
                    base = rg * (ln.KB * WARP * 4) + packed_b_index(rr, k0)
                    ql[base + 0] = ys[0].to(BFloat16)
                    ql[base + 1] = ys[1].to(BFloat16)
                    ql[base + 4] = ys[2].to(BFloat16)
                    ql[base + 5] = ys[3].to(BFloat16)
                else:
                    base = m * ln.q_lora + k0
                    for c in cutlass.range_constexpr(4):
                        ql[base + c] = ys[c].to(BFloat16)
        else:
            is_kv = t < ln.KT
            kt = t if is_kv else 0
            c0 = ln.q_lora + kt * 4
            is_r = (t >= ln.KT) & (t < ln.KT + ln.rope)
            rc = (t - ln.KT) if is_r else 0
            # the constant operands first: the row's position, the rope pair's cos / sin, the kv norm weights
            p = pos[m].to(Int32)
            j = rc >> 1
            cosv = cos_sin[p * ln.rope + j]
            sinv = cos_sin[p * ln.rope + ln.rope // 2 + j]
            nv = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((nw.iterator + c0).align(16), cute.make_layout((4,))), nv)
            xs = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
            sq = Float32(0.0)
            if is_kv:
                off = m * W + c0
                w0, w1 = self._poll_piece(gb, off)
                self._refill_piece(gb, off)              # this thread's kv piece only
                x0, x1 = _unpack_bf16x2(w0)
                x2, x3 = _unpack_bf16x2(w1)
                xs = [x0, x1, x2, x3]
                for c in cutlass.range_constexpr(4):
                    sq = sq + xs[c] * xs[c]
            x0r = Float32(0.0)
            other = Float32(0.0)
            roff = m * W + ln.q_lora + ln.kv_lora + (rc & ~3)
            if is_r:
                # the rope column rc and its partner rc ^ 1: the same word of the 4-column piece (four threads poll each piece)
                r0, r1 = self._poll_piece(gb, roff)
                rw = r0 if (rc & 2) == 0 else r1
                lo, hi = _unpack_bf16x2(rw)
                x0r = lo if (rc & 1) == 0 else hi
                other = hi if (rc & 1) == 0 else lo
            tot = block_sum(sq if is_kv else Float32(0.0), buf_ss, ln.WARPS)
            # every thread of the block has read its pieces (block_sum's barrier): the rope pieces' owners refill them
            if is_r:
                if (rc & 3) == 0:
                    self._refill_piece(gb, roff)
            r = cute.math.rsqrt(tot / Float32(float(ln.kv_lora)) + Float32(ln.eps))
            rot = (x0r * cosv - other * sinv) if (rc & 1) == 0 else (other * sinv + x0r * cosv)
            if is_kv:
                for c in cutlass.range_constexpr(4):
                    y = ((xs[c] * r) * nv[c]).to(BFloat16).to(Float32)
                    kv8[p * ln.kv_row + kt * 4 + c] = y.to(Float8E4M3FN)
            if is_r:
                kv8[p * ln.kv_row + ln.kv_lora + rc] = rot.to(Float8E4M3FN)

    @cute.jit
    def _refill_own(self, bidx: Int32, u: cute.Tensor):
        """gather form 2: after the norm body (block barrier), this block's own-range chunks of `u` are refilled with the sentinel."""
        t, _, _ = cute.arch.thread_idx()
        m = bidx // 2
        is_q = (bidx - m * 2) == 0
        W8 = cutlass.const_expr(self.ln.width // 8)
        Q8 = cutlass.const_expr(self.ln.q_lora // 8)
        O0 = cutlass.const_expr(self.own_cols[0] // 8)
        O1 = cutlass.const_expr((self.own_cols[0] + self.own_cols[1]) // 8)
        lo = Int32(0) if is_q else Int32(Q8)
        n = Int32(Q8) if is_q else Int32(W8 - Q8)
        cute.arch.barrier()                                      # every thread's reads of `u` are done
        if t < n:
            c = lo + t
            if (c >= Int32(O0)) & (c < Int32(O1)):
                _st_v4_relaxed(u.iterator + (m * self.ln.width + c * 8), Int32(_SENT32), Int32(_SENT32), Int32(_SENT32), Int32(_SENT32))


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


NEG_SPLIT = -3.0e38
MLA_FNW = False
# ldmatrix.sync.aligned.m8n8.x4.shared.b16: lane l supplies the shared address of row (l % 16) of a 16-row x 32-byte tile
# at byte offset (l // 16) * 16 and receives the four 32-bit words of the FP8 MMA A fragment (rows 0-7 / 8-15 x bytes 0-15 /
# 16-31 = a0 / a1 / a2 / a3: lane t holds row t // 4 (+ 8), bytes (t % 4) * 4 .. + 3 (+ 16)), the same word order as the
# direct loads of AttnLogits.body (_lane_rows). Operand syntax as LDSM_T_B8.
LDSM_X4_B16 = "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
RED_ADD_U64 = "red.relaxed.gpu.add.u64 [{$r0}], {$r1};"


LD_DSMEM_B32 = "ld.shared::cluster.b32 {$w0}, [{$r0}];"


@cute.jit
def dsmem_load_f32(local_ptr: cute.Pointer, rank: Int32) -> Float32:
    """One 32-bit word of a peer CTA's shared memory at the same offset as `local_ptr` in ours (cluster form of AttnMlaSplit).
    The DSL maps the address (mapa) but does not load through dsmem tensors, so the load is inline PTX."""
    a = cute.arch.map_dsmem_ptr(local_ptr, rank).toint()
    w = cute.arch.inline_ptx(LD_DSMEM_B32, write_only_types=[Int32], read_only_args=[a])
    return w.bitcast(Float32)


@cute.jit
def dsmem_load_i32(local_ptr: cute.Pointer, rank: Int32) -> Int32:
    a = cute.arch.map_dsmem_ptr(local_ptr, rank).toint()
    return cute.arch.inline_ptx(LD_DSMEM_B32, write_only_types=[Int32], read_only_args=[a])


# st.async v4 into a peer CTA's shared memory with mbarrier complete_tx accounting (the DSL's store_async_dsmem supports only
# a scalar through its public wrapper; the instruction itself takes a vector). Addresses are 32-bit shared::cluster addresses
# (map_dsmem_ptr(...).toint()).
ST_ASYNC_V4 = "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}}, [{$r5}];"


@cute.jit
def dsmem_store_async_v4(local_ptr: cute.Pointer, v0: Int32, v1: Int32, v2: Int32, v3: Int32, mbar: cute.Pointer, rank: Int32):
    a = cute.arch.map_dsmem_ptr(local_ptr, rank).toint()
    b = cute.arch.map_dsmem_ptr(mbar, rank).toint()
    cute.arch.inline_ptx(ST_ASYNC_V4, read_only_args=[a, v0, v1, v2, v3, b])


CP_ASYNC_BULK_ROW = ("{ .reg .u64 g; cvta.to.global.u64 g, {$r1}; "
                     "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [g], 576, [{$r2}]; }")


@cute.jit
def bulk_copy_row(dst_smem: cute.Pointer, src_gmem: cute.Pointer, mbar: cute.Pointer):
    cute.arch.inline_ptx(CP_ASYNC_BULK_ROW, read_only_args=[dst_smem.toint(), src_gmem.toint(), mbar.toint()])


@cute.jit
def bulk_copy_row_addr(dst_smem: cute.Pointer, src_addr: cutlass.Int64, mbar: cute.Pointer):
    """bulk_copy_row with the source as a 64-bit generic address (a per-slot SELECT between two sources, mla_zero_dead = 2)."""
    cute.arch.inline_ptx(CP_ASYNC_BULK_ROW, read_only_args=[dst_smem.toint(), src_addr, mbar.toint()])


CP_ASYNC_BULK_CHUNK = ("{ .reg .u64 g; cvta.to.global.u64 g, {$r1}; "
                       "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [g], 512, [{$r2}]; }")


@cute.jit
def bulk_copy_chunk(dst_smem: cute.Pointer, src_gmem: cute.Pointer, mbar: cute.Pointer):
    cute.arch.inline_ptx(CP_ASYNC_BULK_CHUNK, read_only_args=[dst_smem.toint(), src_gmem.toint(), mbar.toint()])


CP_ASYNC_BULK_STEP = ("{ .reg .u64 g; cvta.to.global.u64 g, {$r1}; "
                      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [g], 6144, [{$r2}]; }")


@cute.jit
def bulk_copy_step(dst_smem: cute.Pointer, src_gmem: cute.Pointer, mbar: cute.Pointer):
    cute.arch.inline_ptx(CP_ASYNC_BULK_STEP, read_only_args=[dst_smem.toint(), src_gmem.toint(), mbar.toint()])


class AttnMlaSplit:
    """compp BF16 [M * H * latent] = the sparse MLA of every row in ONE launch (see the section comment).

    q8p FP8 [M * H * row_bytes] lane-packed (MlaQuery / FusedIndexKcMla's layout, AttnLogits' B operand); kv32 Int32 [capacity *
    row_bytes / 4]; sel Int32 [M * topk]; pos Int64 [M]; part FP32 [M * S * H * latent] and stat FP32 [M * S * 16] are
    plan scratch written before they are read on every call; ctr Int32 [M] is zero at the start of every call and left at
    zero by the last CTA of each row."""

    def __init__(self, M: int, H: int, row_bytes: int, latent: int, topk: int, softmax_scale: float, split: int = 128,
                 valid_max: int = 0, cluster: int = 0, push: int = 0, vc: int = 0, v_dim: int = 256, bulk_gather: bool = False,
                 flat: bool = False, zero_dead: bool = False, q_late: bool = False, pf_n: int = 0):
        assert H == MMA_ROWS_B and row_bytes % MMA_K == 0 and latent % MMA_ROWS_A == 0 and latent <= row_bytes
        self.pf_n = int(pf_n)
        self.Q_LATE = bool(q_late)
        self.BULK = bool(bulk_gather)
        # mla_gather=2 is a structural diagnostic: issue the same TMA rows through
        # two independent half-size transactions.  The stage layout and row order
        # remain unchanged; the two completion barriers are both waited before MMA.
        # It is deliberately default-off until a paired timing run shows that the
        # TMA request granularity helps without changing the numerical path.
        self.BULK_HALVES = int(bulk_gather) in (2, 3, 4)
        self.HALF_WAIT = int(bulk_gather) in (3, 4)
        self.NPIECE = 4 if int(bulk_gather) == 4 else 2
        self.ZERO_DEAD = int(zero_dead) if self.BULK_HALVES else 0
        assert not self.HALF_WAIT or ((split // MMA_ROWS_A) % self.NPIECE == 0 and split % self.NPIECE == 0), 'mla_gather: warps per piece'
        assert not self.HALF_WAIT or (self.BULK_HALVES and (split // MMA_ROWS_A) % 2 == 0), 'mla_gather=3: an even warp count'
        assert not self.BULK or (row_bytes % 16 == 0 and split <= WARP * (split // MMA_ROWS_A)), 'bulk_gather: one thread per row'
        assert not self.BULK_HALVES or split % 2 == 0
        assert split % MMA_K == 0 and topk % split == 0 and 64 <= split <= 256 and row_bytes % 16 == 0
        self.M, self.H, self.row, self.latent, self.topk, self.scale = M, H, row_bytes, latent, topk, float(softmax_scale)
        self.T = split
        self.S = topk // split                                  # splits per row = CTAs per row
        self.KB = row_bytes // MMA_K                            # 18 key chunks of 32 bytes (the logits' k)
        self.TILES = split // MMA_ROWS_A                        # 16-slot logits tiles per split, one per warp
        self.CH = split // MMA_K                                # 32-slot value chunks
        self.DT = latent // MMA_ROWS_A                          # 16-dim value tiles (32)
        self.WARPS = self.TILES
        self.THREADS = WARP * self.WARPS
        assert self.DT % self.WARPS == 0 and (self.H * latent) % (4 * self.THREADS) == 0
        self.DPW = self.DT // self.WARPS                        # value tiles per warp
        self.GRP = self.H * latent // (4 * self.THREADS)        # combine: 4-wide output groups per thread
        self.STRIDE = row_bytes + 16                            # staged row stride (bytes): 592 = 37 x 16, conflict-free ldmatrix
        self.SW = self.STRIDE // 4                              # ... in words
        self.RPW = split // self.WARPS                          # rows gathered per warp (16)
        self.CHUNKS = row_bytes // 16                           # 36 16-byte chunks per row
        self.TAIL = self.CHUNKS - WARP                          # chunks past the first 32 (4)
        assert self.RPW == 16 and 0 < self.TAIL <= 8 and WARP % self.TAIL == 0 and self.RPW % (WARP // self.TAIL) == 0
        self.PS = split + 8                                     # F16 probability row stride (elements): conflict-free 8-byte B loads
        self.valid_max = valid_max or topk
        self.FLAT = bool(flat)
        if self.FLAT:
            self.FSL = latent // self.S                           # dims per CTA in the flat reduce (32 at S = 16)
            assert self.FSL * self.S == latent and self.H * self.FSL == self.THREADS, 'flat: one output per thread'
        self.C = int(cluster)
        assert not (flat and self.C), 'flat: no cluster'
        if self.C:
            assert self.S % self.C == 0 and self.C in (2, 4, 8, 16) and latent % self.C == 0
            self.NCL = self.S // self.C                           # clusters per row
            self.SLICE = latent // self.C                         # dims reduced by one CTA of the cluster
            self.OPT = (self.H * self.SLICE) // self.THREADS      # outputs per thread in the cluster reduce (1 or 2)
            assert self.OPT in (1, 2) and self.OPT * self.THREADS == self.H * self.SLICE and self.SLICE % self.OPT == 0
            assert self.T * self.STRIDE >= self.H * latent * 4    # the stage holds the CTA's FP32 partial O
        self.PUSH = int(push) if self.C > 0 else 0
        if self.PUSH:
            assert self.NCL == 1, 'mla_push needs one cluster per row (topk // mla_fused == mla_cluster)'
            self.RBYTES = self.H * self.SLICE * 4 + 64            # bytes one live peer sends to one owner: its slice + (max | sum)
        self.VC = bool(vc) and self.PUSH > 0
        self.VC2 = False
        self.VC2DUMP = False
        self.VC2DUMPC = False
        self.VC2LAYOUT = False
        self.VC1DUMP = int(vc) == 5 and bool(vc)
        self.VD = int(v_dim)
        if self.VC:
            self.OUT_PER = self.H * self.VD // self.C             # output columns owned by one CTA (128 at C = 16)
            self.JW = self.H * self.VD // (self.WARPS * WARP)     # output columns per lane in the partial (8 at T = 128)
            self.JSPAN = self.VD * self.H // self.WARPS           # output columns per warp
            assert self.OUT_PER * self.C == self.H * self.VD and self.OUT_PER <= self.THREADS and self.OUT_PER % 4 == 0
            assert self.JW in (4, 8) and self.JW * WARP * self.WARPS == self.H * self.VD and self.WARPS % self.H == 0
            assert self.OUT_PER % self.JW == 0 and self.VD % self.JSPAN == 0
            self.VCBYTES = self.OUT_PER * 4                       # bytes every CTA sends to one owner
            # form 2 (vc = 2): ALL-GATHER of the normalized latent instead of a split-K -- every CTA pushes its slice (H x SLICE
            # floats, as 16-byte vectors) to every peer, the owner of output columns [JB r', JB r' + JB) of head r' // CH then
            # computes them over the FULL latent from local shared memory (thread = 8 columns x DD latent rows; the weight
            # loads are issued BEFORE the gather wait, which they overlap) and sums the DG row groups through shared memory:
            # one push round, no second reduce. The gather lands in the stage (free: a peer can push only after it received
            # this CTA's first-stage push, which follows this CTA's last stage read).
            self.VC2 = int(vc) in (2, 3, 4)                    # 3 / 4 = form 2 + DIAGNOSTIC dump of the gathered latent / of cvec into `part`
            self.VC2DUMP = int(vc) == 3
            self.VC2DUMPC = int(vc) in (4, 5, 6)
            self.VC2LAYOUT = int(vc) == 6                        # 6 = form 1 + form 2's shared-memory LAYOUT (a 16 KB buffer before rbuf), no gather
        if self.VC2:
            self.CPH = self.C // self.H                       # CTAs per head (2 at C = 16) -- NOT `CH`, the value-chunk count
            self.JB = self.VD // self.CPH                     # output columns per CTA (128)
            self.CG = self.JB // 8                            # column groups of 8 (16)
            self.DG = self.THREADS // self.CG                 # latent row groups (16)
            self.DD = self.latent // self.DG                  # latent rows per thread (32)
            self.NVEC = self.H * self.SLICE // 4              # 16-byte vectors of one slice (64)
            assert self.CPH * self.H == self.C and self.JB * self.CPH == self.VD and self.CG * 8 == self.JB
            assert self.DG * self.CG == self.THREADS and self.DD * self.DG == self.latent and self.DD % 2 == 0
            assert (self.C * self.NVEC) % self.THREADS == 0 and self.JB <= self.THREADS and self.T * self.STRIDE >= self.H * self.latent * 4
            self.VC2BYTES = self.H * self.SLICE * 4           # bytes every CTA sends to every peer (1024)

        assert self.ZERO_DEAD != 2 or (self.PUSH and not self.FLAT and getattr(self, 'NCL', 1) == 1 and not self.VC2DUMP
                                        and not self.VC2DUMPC and not self.VC1DUMP), \
            'mla_zero_dead = 2 reads `part` as zeros: the push form with one cluster per row and no part-writing diagnostics'

    @cute.jit
    def _gexpect(self, gbar: cute.Pointer, gbar2: cute.Pointer, forced, live_e: Int32 = None):
        """Arm the gather barrier(s) with the bytes they will count: every slot copies one 576-byte row (live or not) -- or, with
        ZERO_DEAD on a forced row, only the live slots of each piece (`live_e` = the CTA's live slot count, block-uniform)."""
        if cutlass.const_expr(self.ZERO_DEAD == 1 and self.HALF_WAIT):
            if forced:
                TP = self.T // self.NPIECE
                for q in cutlass.range_constexpr(self.NPIECE):
                    lv = live_e - Int32(q * TP)
                    lv = Int32(0) if lv < 0 else (Int32(TP) if lv > TP else lv)
                    cute.arch.mbarrier_arrive_and_expect_tx(gbar + q, lv * Int32(KV_ROW_WORDS * 4))
            else:
                cute.arch.mbarrier_arrive_and_expect_tx(gbar, Int32(self.T * KV_ROW_WORDS * 4))
        elif cutlass.const_expr(self.ZERO_DEAD == 1):           # gather form 2 (two halves for every row): live-aware on forced rows
            if forced:
                h1 = self.T // 2
                lv0 = Int32(h1) if live_e > h1 else live_e
                lv1 = live_e - Int32(h1)
                lv1 = Int32(0) if lv1 < 0 else lv1
                cute.arch.mbarrier_arrive_and_expect_tx(gbar, lv0 * Int32(KV_ROW_WORDS * 4))
                cute.arch.mbarrier_arrive_and_expect_tx(gbar2, lv1 * Int32(KV_ROW_WORDS * 4))
            else:
                cute.arch.mbarrier_arrive_and_expect_tx(gbar, Int32((self.T // 2) * KV_ROW_WORDS * 4))
                cute.arch.mbarrier_arrive_and_expect_tx(gbar2, Int32((self.T - self.T // 2) * KV_ROW_WORDS * 4))
        elif cutlass.const_expr(self.HALF_WAIT):
            if forced:                                           # NPIECE in-order transactions (block-uniform)
                if cutlass.const_expr(self.NPIECE == 2):
                    cute.arch.mbarrier_arrive_and_expect_tx(gbar, Int32((self.T // 2) * KV_ROW_WORDS * 4))
                    cute.arch.mbarrier_arrive_and_expect_tx(gbar2, Int32((self.T - self.T // 2) * KV_ROW_WORDS * 4))
                else:
                    for q in cutlass.range_constexpr(self.NPIECE):
                        cute.arch.mbarrier_arrive_and_expect_tx(gbar + q, Int32((self.T // self.NPIECE) * KV_ROW_WORDS * 4))
            else:
                cute.arch.mbarrier_arrive_and_expect_tx(gbar, Int32(self.T * KV_ROW_WORDS * 4))
        elif cutlass.const_expr(self.BULK_HALVES):
            cute.arch.mbarrier_arrive_and_expect_tx(gbar, Int32((self.T // 2) * KV_ROW_WORDS * 4))
            cute.arch.mbarrier_arrive_and_expect_tx(gbar2, Int32((self.T - self.T // 2) * KV_ROW_WORDS * 4))
        else:
            cute.arch.mbarrier_arrive_and_expect_tx(gbar, Int32(self.T * KV_ROW_WORDS * 4))   # every slot copies one row

    @cute.jit
    def _gwait(self, bar: cute.Pointer):
        """Wait for phase 0 of a gather mbarrier (one phase per launch), rs_spin_max-bounded in the diagnostic mode."""
        if cutlass.const_expr(RS_SPIN_MAX > 0):
            gdone = Int32(0)                                     # DIAGNOSTIC bound (never a production fallback)
            gspins = Int32(0)
            while (gdone == 0) & (gspins < Int32(RS_SPIN_MAX)):
                gdone = Int32(1) if cute.arch.mbarrier_try_wait(bar, Int32(0)) else Int32(0)
                gspins = gspins + 1
        else:
            cute.arch.mbarrier_wait(bar, Int32(0))

    @cute.jit
    def gather_bulk(self, stage: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, m: Int32, j0: Int32, p: Int32, tid: Int32,
                    gbar: cute.Pointer, use_sel: cutlass.Constexpr[bool]):
        """bulk_gather form of `gather`: thread t < T issues the bulk copy of slot t's KV row into stage row t (see __init__)."""
        if tid < self.T:
            r = tid
            if cutlass.const_expr(use_sel):
                sv = sel[m * self.topk + j0 + r]
                rowi = sv if sv > 0 else Int32(0)
            else:
                rowi = (j0 + r) if (j0 + r) <= p else Int32(0)
            bulk_copy_row(stage.iterator + r * self.SW, kv32.iterator + rowi * KV_ROW_WORDS, gbar)

    @cute.jit
    def gather_bulk_half(self, stage: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, m: Int32, j0: Int32, p: Int32,
                         tid: Int32, first: cutlass.Constexpr[int], count: cutlass.Constexpr[int],
                         gbar: cute.Pointer, use_sel: cutlass.Constexpr[bool], zsrc=None):
        """Issue one half of the split's rows through its own TMA transaction barrier. ZERO_DEAD (forced rows only): form 1 -- a dead
        slot's stage row is zero-filled by plain 16-byte stores (the barrier expects only the live rows); form 2 -- a dead slot bulk-copies
        a distinct zero row of `zsrc` (the barrier expects every row, as without the knob)."""
        if tid < count:
            r = Int32(first) + tid
            if cutlass.const_expr(use_sel):
                sv = sel[m * self.topk + j0 + r]
                rowi = sv if sv > 0 else Int32(0)
                bulk_copy_row(stage.iterator + r * self.SW, kv32.iterator + rowi * KV_ROW_WORDS, gbar)
            elif cutlass.const_expr(self.ZERO_DEAD == 2):
                a_live = (kv32.iterator + (j0 + r) * KV_ROW_WORDS).toint()
                a_zero = (zsrc.iterator + r * KV_ROW_WORDS).toint()          # zsrc: FP32 zeros, 144 words = 576 bytes per slot
                bulk_copy_row_addr(stage.iterator + r * self.SW, a_live if (j0 + r) <= p else a_zero, gbar)
            elif cutlass.const_expr(self.ZERO_DEAD == 1):
                if (j0 + r) <= p:
                    bulk_copy_row(stage.iterator + r * self.SW, kv32.iterator + (j0 + r) * KV_ROW_WORDS, gbar)
                else:
                    zrow = cute.make_rmem_tensor((4,), Int32)
                    zrow.fill(0)
                    for k in cutlass.range_constexpr(self.CHUNKS):     # 36 x 16 bytes
                        cute.autovec_copy(zrow, cute.make_tensor((stage.iterator + (r * self.SW + 4 * k)).align(16), cute.make_layout((4,))))
            else:
                rowi = (j0 + r) if (j0 + r) <= p else Int32(0)
                bulk_copy_row(stage.iterator + r * self.SW, kv32.iterator + rowi * KV_ROW_WORDS, gbar)

    @cute.jit
    def gather(self, stage: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, m: Int32, j0: Int32, p: Int32, warp: Int32, lane: Int32,
               use_sel: cutlass.Constexpr[bool]):
        """Issue the split's KV rows into the stage by 16-byte cp.async (no wait): warp w stages rows w * 16 .. w * 16 + 15 of the
        split; per row the 32 lanes copy chunks 0-31 (one 512-byte coalesced request), then two instructions cover the 4 tail
        chunks of 8 rows each. use_sel = False: the row's selection is the identity (slot j = token j, the forced regime
        p + 1 <= topk) and `sel` is not read -- callable BEFORE the PDL wait (rows are >= 5 grids old, `positions` is an input);
        a slot past the row's valid prefix (j > p) reads row 0 like an unselected slot, never a row past the prefix (the
        poison_future_rows control fills those with garbage, FP8 NaNs included, which 0 x NaN would carry into the output)."""
        atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), Int32, num_bits_per_copy=128)
        rbase = warp * self.RPW
        for i in cutlass.range_constexpr(self.RPW):
            r = rbase + i
            if cutlass.const_expr(use_sel):
                sv = sel[m * self.topk + j0 + r]
                rowi = sv if sv > 0 else Int32(0)
            else:
                rowi = (j0 + r) if (j0 + r) <= p else Int32(0)
            src = cute.make_tensor((kv32.iterator + (rowi * KV_ROW_WORDS + lane * 4)).align(16), cute.make_layout((4,)))
            dst = cute.make_tensor((stage.iterator + (r * self.SW + lane * 4)).align(16), cute.make_layout((4,)))
            cute.copy(atom, src, dst)
        for i2 in cutlass.range_constexpr(self.RPW // (WARP // self.TAIL)):
            r = rbase + i2 * (WARP // self.TAIL) + lane // self.TAIL
            ch = WARP + lane % self.TAIL
            if cutlass.const_expr(use_sel):
                sv = sel[m * self.topk + j0 + r]
                rowi = sv if sv > 0 else Int32(0)
            else:
                rowi = (j0 + r) if (j0 + r) <= p else Int32(0)
            src = cute.make_tensor((kv32.iterator + (rowi * KV_ROW_WORDS + ch * 4)).align(16), cute.make_layout((4,)))
            dst = cute.make_tensor((stage.iterator + (r * self.SW + ch * 4)).align(16), cute.make_layout((4,)))
            cute.copy(atom, src, dst)
        cute.arch.cp_async_commit_group()

    @cute.jit
    def __call__(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor,
                 part: cute.Tensor, stat: cute.Tensor, ctr: cute.Tensor, wvc: cute.Tensor, oinp: cute.Tensor, stream):
        assert self.pf_n == 0, 'pf_n: call_pf (the prefetch table argument)'
        self._launch(q8p, kv32, sel, pos, compp, part, stat, ctr, wvc, oinp, ctr, stream)

    @cute.jit
    def call_pf(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor,
                part: cute.Tensor, stat: cute.Tensor, ctr: cute.Tensor, wvc: cute.Tensor, oinp: cute.Tensor, PF: cute.Tensor, stream):
        """pf_n form: `PF` Int64 [pf_n] = the 64 KB-chunk addresses the CTAs prefetch into L2 at entry."""
        self._launch(q8p, kv32, sel, pos, compp, part, stat, ctr, wvc, oinp, PF, stream)

    @cute.jit
    def _launch(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor,
                part: cute.Tensor, stat: cute.Tensor, ctr: cute.Tensor, wvc: cute.Tensor, oinp: cute.Tensor, PF: cute.Tensor, stream):
        tm8 = cute.make_tiled_mma(_fp8_mma_op())
        tm16 = cute.make_tiled_mma(_warp.MmaF16BF16Op(Float16, Float32, (MMA_ROWS_A, MMA_ROWS_B, BF_K)))
        if cutlass.const_expr(self.C > 0):
            self.kernel(q8p, kv32, sel, pos, compp, part, stat, ctr, wvc, oinp, PF, tm8, tm16).launch(
                grid=[self.M * self.S, 1, 1], block=[self.THREADS, 1, 1], cluster=[self.C, 1, 1], stream=stream,
                use_pdl=PDL and PDL_LOGITS)
        else:
            self.kernel(q8p, kv32, sel, pos, compp, part, stat, ctr, wvc, oinp, PF, tm8, tm16).launch(
                grid=[self.M * self.S, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=PDL and PDL_LOGITS)

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor,
               part: cute.Tensor, stat: cute.Tensor, ctr: cute.Tensor, wvc: cute.Tensor, oinp: cute.Tensor, PF: cute.Tensor,
               tm8: cute.TiledMma, tm16: cute.TiledMma):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // self.S
        c = bidx - m * self.S
        j0 = c * self.T                                          # first selection slot of this split
        if cutlass.const_expr(self.pf_n > 0):
            # pf_n: this CTA's share of the tail weights' chunks into L2, before anything else (the CTA idles until its PDL wait)
            per = (self.pf_n + self.M * self.S - 1) // (self.M * self.S)
            if tid < Int32(per):
                pidx = bidx * Int32(per) + tid
                if pidx < Int32(self.pf_n):
                    l2_prefetch_chunk(PF[pidx])
        smem = cutlass.utils.SmemAllocator()
        if cutlass.const_expr(self.PUSH):
            @cute.struct
            class PushStorage:
                mbar: cute.struct.MemRange[cutlass.Int64, 2]
            pst = smem.allocate(PushStorage)
            mbar = pst.mbar.data_ptr()
            mbar2 = pst.mbar.data_ptr() + 1                      # vc: the owner's second transaction barrier
            if cutlass.const_expr(self.VC):
                cvec = smem.allocate_tensor(Float32, cute.make_layout((self.H * self.SLICE,)), byte_alignment=16)
                if cutlass.const_expr(self.VC2):
                    red2 = smem.allocate_tensor(Float32, cute.make_layout((self.DG * self.JB,)), byte_alignment=16)
                    cfull = smem.allocate_tensor(Float32, cute.make_layout((self.H * self.latent,)), byte_alignment=16)   # the all-gathered latent
                else:
                    rbuf2 = smem.allocate_tensor(Float32, cute.make_layout((self.C * self.OUT_PER,)), byte_alignment=16)
                    if cutlass.const_expr(self.VC2LAYOUT):
                        dummy16k = smem.allocate_tensor(Float32, cute.make_layout((self.H * self.latent,)), byte_alignment=16)
            rbuf = smem.allocate_tensor(Float32, cute.make_layout((self.C * self.H * self.SLICE,)), byte_alignment=16)
            rstat = smem.allocate_tensor(Float32, cute.make_layout((self.C * 16,)), byte_alignment=16)
        if cutlass.const_expr(self.BULK):
            @cute.struct
            class GatherStorage:
                gbar: cute.struct.MemRange[cutlass.Int64, self.NPIECE if self.HALF_WAIT else (2 if self.BULK_HALVES else 1)]
            gst = smem.allocate(GatherStorage)
            gbar = gst.gbar.data_ptr()
            gbar2 = gbar + 1
        stage = smem.allocate_tensor(Int32, cute.make_layout((self.T * self.SW,)), byte_alignment=128)
        p16 = smem.allocate_tensor(Float16, cute.make_layout((self.H * self.PS,)), byte_alignment=16)
        red = smem.allocate_tensor(Float32, cute.make_layout((2 * self.WARPS * self.H,)), byte_alignment=16)
        sOld = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        sstat = smem.allocate_tensor(Float32, cute.make_layout((self.S * 16,)), byte_alignment=16)   # the combine's copy of the row's statistics
        sst = smem.allocate_tensor(Float32, cute.make_layout((16,)), byte_alignment=16)                # cluster form: this CTA's (max | sum) per head
        sflag = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)                # cluster form: rank 0's counter result
        neg = Float32(NEG_SPLIT)
        rank_p = Int32(0)
        if cutlass.const_expr(self.C > 0):
            rank_p = cute.arch.block_idx_in_cluster()
        # --- before the PDL wait: the graph input `positions` and the FP8 query (mq8: written by the fused index / kc /
        # mla launch THREE grids back -- the score pass and the select between it and this grid both wait before they
        # trigger, the PDL_VALUES_PF / AttnLogitsH transitivity argument)
        p = pos[m].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        forced = (p + 1) <= Int32(self.topk)                    # the identity selection (block-uniform; used below and by HALF_WAIT)
        live_e = Int32(self.T)
        if cutlass.const_expr(self.ZERO_DEAD == 1):
            live_e = count - j0                                  # this CTA's live slots (block-uniform), for the barriers' expect_tx
            live_e = Int32(0) if live_e < 0 else (Int32(self.T) if live_e > self.T else live_e)
        if cutlass.const_expr(self.PUSH):
            # the row's live splits (block-uniform, from the graph input): the bytes this owner will receive
            n_live = (count + self.T - 1) // self.T
            if tid == 0:
                cute.arch.mbarrier_init(mbar, 1)
                if cutlass.const_expr(self.VC):
                    cute.arch.mbarrier_init(mbar2, 1)
                if cutlass.const_expr(self.BULK):
                    cute.arch.mbarrier_init(gbar, 1)
                    if cutlass.const_expr(self.BULK_HALVES):
                        cute.arch.mbarrier_init(gbar2, 1)
                    if cutlass.const_expr(self.HALF_WAIT and self.NPIECE > 2):
                        for q in cutlass.range_constexpr(2, self.NPIECE):
                            cute.arch.mbarrier_init(gbar + q, 1)
                cute.arch.mbarrier_init_fence()                  # init visible to the async proxy / the peers' st.async
                cute.arch.mbarrier_arrive_and_expect_tx(mbar, n_live * self.RBYTES)
                if cutlass.const_expr(self.VC2):
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar2, Int32(self.C * self.VC2BYTES))
                elif cutlass.const_expr(self.VC):
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar2, Int32(self.C * self.VCBYTES))
                if cutlass.const_expr(self.BULK):
                    self._gexpect(gbar, gbar2, forced, live_e)
            cute.arch.cluster_arrive_relaxed()                   # arrive early: every peer's barrier is initialized ...
        elif cutlass.const_expr(self.BULK):
            if tid == 0:
                cute.arch.mbarrier_init(gbar, 1)
                if cutlass.const_expr(self.BULK_HALVES):
                    cute.arch.mbarrier_init(gbar2, 1)
                if cutlass.const_expr(self.HALF_WAIT and self.NPIECE > 2):
                    for q in cutlass.range_constexpr(2, self.NPIECE):
                        cute.arch.mbarrier_init(gbar + q, 1)
                cute.arch.mbarrier_init_fence()
                self._gexpect(gbar, gbar2, forced, live_e)
        if cutlass.const_expr(self.BULK):
            cute.arch.barrier()                                  # the gather barrier is initialized before any thread's bulk copy
        live = count - j0
        live = live if live > 0 else Int32(0)
        live = live if live < self.T else Int32(self.T)          # valid slots of this split (block-uniform)
        thr8 = tm8.get_slice(lane)
        rBs = []
        if cutlass.const_expr(not self.Q_LATE):
            for kb in cutlass.range_constexpr(self.KB):
                rb = tm8.make_fragment_B(thr8.partition_B(cute.make_tensor(q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
                srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8), cute.make_layout(((4, 2), 1, 1)))
                cute.autovec_copy(srcB, rb)
                rBs.append(rb)
        # forced regime (p + 1 <= topk: every slot j of the row is token j, the identity the reference emits and the candidate
        # reproduces exactly): the gather reads no producer data and runs BEFORE the PDL wait, under the select launch
        if forced & (live > 0):
            _rs_push('m_gather_pre')
            if cutlass.const_expr(self.BULK and self.HALF_WAIT):
                if cutlass.const_expr(self.NPIECE == 2):
                    self.gather_bulk_half(stage, kv32, sel, m, j0, p, tid, 0, self.T // 2, gbar, False, part)
                    self.gather_bulk_half(stage, kv32, sel, m, j0, p, tid, self.T // 2, self.T - self.T // 2, gbar2, False, part)
                else:
                    for q in cutlass.range_constexpr(self.NPIECE):
                        self.gather_bulk_half(stage, kv32, sel, m, j0, p, tid, q * (self.T // self.NPIECE), self.T // self.NPIECE,
                                              gbar + q, False, part)
            elif cutlass.const_expr(self.BULK):
                if cutlass.const_expr(self.BULK_HALVES):
                    self.gather_bulk_half(stage, kv32, sel, m, j0, p, tid, 0, self.T // 2, gbar, False, part)
                    self.gather_bulk_half(stage, kv32, sel, m, j0, p, tid, self.T // 2, self.T - self.T // 2, gbar2, False, part)
                else:
                    self.gather_bulk(stage, kv32, sel, m, j0, p, tid, gbar, False)
            else:
                self.gather(stage, kv32, sel, m, j0, p, warp, lane, False)
            if cutlass.const_expr(self.ZERO_DEAD == 1):
                cute.arch.barrier()                              # the dead slots' zero rows (plain stores by their owning threads) are visible to every warp's ldmatrix
            _rs_pop()
        if cutlass.const_expr(MLA_FNW and PDL):
            if forced:
                cute.arch.griddepcontrol_launch_dependents()
            else:
                pdl_start()
        else:
            pdl_start()                                          # the selection below is the producer grid's data
        if cutlass.const_expr(self.Q_LATE):
            for kb in cutlass.range_constexpr(self.KB):          # q_late: the query only after the wait (its producer is the predecessor)
                rb = tm8.make_fragment_B(thr8.partition_B(cute.make_tensor(q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
                srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8), cute.make_layout(((4, 2), 1, 1)))
                cute.autovec_copy(srcB, rb)
                rBs.append(rb)
        if cutlass.const_expr(self.PUSH):
            cute.arch.cluster_wait()                             # ... before anyone pushes (wait late; the peers arrived long ago)
        if live > 0:
            _rs_push('m_gather')
            if not forced:
                if cutlass.const_expr(self.BULK):
                    if cutlass.const_expr(self.BULK_HALVES and not self.HALF_WAIT):
                        self.gather_bulk_half(stage, kv32, sel, m, j0, p, tid, 0, self.T // 2, gbar, True)
                        self.gather_bulk_half(stage, kv32, sel, m, j0, p, tid, self.T // 2, self.T - self.T // 2, gbar2, True)
                    else:
                        self.gather_bulk(stage, kv32, sel, m, j0, p, tid, gbar, True)   # HALF_WAIT: a binding row's single transaction
                else:
                    self.gather(stage, kv32, sel, m, j0, p, warp, lane, True)
            if cutlass.const_expr(self.BULK and self.HALF_WAIT):
                # mla_gather = 3: a forced row -- this warp's half only (the other half before the softmax barrier, below); a
                # binding row -- the single transaction (block-uniform branches)
                if forced:
                    if cutlass.const_expr(self.NPIECE == 2):
                        if warp < self.WARPS // 2:
                            self._gwait(gbar)
                        else:
                            self._gwait(gbar2)
                    else:
                        pq = warp // (self.WARPS // self.NPIECE)  # this warp's piece (warp-uniform)
                        for q in cutlass.range_constexpr(self.NPIECE):
                            if pq == q:
                                self._gwait(gbar + q)
                else:
                    self._gwait(gbar)
            elif cutlass.const_expr(self.BULK):
                # one mbarrier phase: every thread observes the T x 576 bytes landed (async-proxy writes visible to its ldmatrix reads)
                if cutlass.const_expr(RS_SPIN_MAX > 0):
                    gdone = Int32(0)                             # DIAGNOSTIC bound (never a production fallback)
                    gspins = Int32(0)
                    while (gdone == 0) & (gspins < Int32(RS_SPIN_MAX)):
                        gdone = Int32(1) if cute.arch.mbarrier_try_wait(gbar, Int32(0)) else Int32(0)
                        gspins = gspins + 1
                else:
                    cute.arch.mbarrier_wait(gbar, Int32(0))
                if cutlass.const_expr(self.BULK_HALVES):
                    if cutlass.const_expr(RS_SPIN_MAX > 0):
                        gdone2 = Int32(0)
                        gspins2 = Int32(0)
                        while (gdone2 == 0) & (gspins2 < Int32(RS_SPIN_MAX)):
                            gdone2 = Int32(1) if cute.arch.mbarrier_try_wait(gbar2, Int32(0)) else Int32(0)
                            gspins2 = gspins2 + 1
                    else:
                        cute.arch.mbarrier_wait(gbar2, Int32(0))
            else:
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
            _rs_pop()
            _rs_push('m_logits')
            # --- phase 1: logits of the warp's 16 slots x 8 heads (A = staged rows via ldmatrix.x4, B = the query)
            idc8 = thr8.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
            c00 = idc8[((0, 0), 0, 0)]
            c11 = idc8[((1, 1), 0, 0)]
            row0, h0 = c00[0], c00[1]
            row1, h1 = c11[0], c11[1]
            rC = tm8.make_fragment_C(thr8.partition_C(cute.make_tensor(part.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
            rC.fill(0.0)
            r32 = cute.make_rmem_tensor((4,), Int32)
            rA = cute.make_tensor(cute.recast_ptr(r32.iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
            trow = warp * MMA_ROWS_A + (lane & 15)
            for kb in cutlass.range_constexpr(self.KB):
                addr = (stage.iterator + (trow * self.SW + kb * 8 + (lane >> 4) * 4)).toint()
                w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_X4_B16, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[addr])
                r32[0] = w0
                r32[1] = w1
                r32[2] = w2
                r32[3] = w3
                cute.gemm(tm8, rC, rA, rBs[kb], rC)
            _rs_pop()
            if cutlass.const_expr(self.BULK and self.HALF_WAIT):
                # mla_gather = 3 (forced row): the OTHER half's rows must have landed before the values phase reads every row; every
                # thread observes the phase itself (async-proxy visibility is per observing thread), ahead of the softmax's block barrier
                if forced:
                    _rs_push('m_gather2')
                    if cutlass.const_expr(self.NPIECE == 2):
                        if warp < self.WARPS // 2:
                            self._gwait(gbar2)
                        else:
                            self._gwait(gbar)
                    else:
                        pq = warp // (self.WARPS // self.NPIECE)
                        for q in cutlass.range_constexpr(self.NPIECE):   # the other pieces (a completed phase returns at once)
                            if pq != q:
                                self._gwait(gbar + q)
                    _rs_pop()
            _rs_push('m_softmax')
            # --- phase 2: scale, mask, per-head max / sum of exp over the split, probabilities to shared F16
            sc = Float32(self.scale)
            t0 = warp * MMA_ROWS_A + row0
            t1 = warp * MMA_ROWS_A + row1
            ok0 = t0 < live
            ok1 = t1 < live
            l00 = (rC[((0, 0), 0, 0)] * sc) if ok0 else neg
            l10 = (rC[((1, 0), 0, 0)] * sc) if ok0 else neg
            l01 = (rC[((0, 1), 0, 0)] * sc) if ok1 else neg
            l11 = (rC[((1, 1), 0, 0)] * sc) if ok1 else neg
            mx0 = cute.arch.fmax(l00, l01)
            mx1 = cute.arch.fmax(l10, l11)
            for off in cutlass.range_constexpr(3):               # lanes with equal lane % 4 hold the same heads: xor 4, 8, 16
                mx0 = cute.arch.fmax(mx0, cute.arch.shuffle_sync_bfly(mx0, offset=4 << off, mask=-1, mask_and_clamp=31))
                mx1 = cute.arch.fmax(mx1, cute.arch.shuffle_sync_bfly(mx1, offset=4 << off, mask=-1, mask_and_clamp=31))
            if lane < 4:
                red[warp * self.H + h0] = mx0
                red[warp * self.H + h1] = mx1
            cute.arch.barrier()
            M0 = red[h0]
            M1 = red[h1]
            for w in cutlass.range_constexpr(1, self.WARPS):
                M0 = cute.arch.fmax(M0, red[w * self.H + h0])
                M1 = cute.arch.fmax(M1, red[w * self.H + h1])
            e00 = cute.math.exp(l00 - M0)
            e10 = cute.math.exp(l10 - M1)
            e01 = cute.math.exp(l01 - M0)
            e11 = cute.math.exp(l11 - M1)
            s0 = e00 + e01
            s1 = e10 + e11
            for off in cutlass.range_constexpr(3):
                s0 = s0 + cute.arch.shuffle_sync_bfly(s0, offset=4 << off, mask=-1, mask_and_clamp=31)
                s1 = s1 + cute.arch.shuffle_sync_bfly(s1, offset=4 << off, mask=-1, mask_and_clamp=31)
            if lane < 4:
                red[self.WARPS * self.H + warp * self.H + h0] = s0
                red[self.WARPS * self.H + warp * self.H + h1] = s1
            p16[h0 * self.PS + t0] = e00.to(Float16)
            p16[h1 * self.PS + t0] = e10.to(Float16)
            p16[h0 * self.PS + t1] = e01.to(Float16)
            p16[h1 * self.PS + t1] = e11.to(Float16)
            cute.arch.barrier()
            if tid < self.H:                                     # the split's statistics: row max and sum of exp per head
                ssum = red[self.WARPS * self.H + tid]
                smax = red[tid]
                for w in cutlass.range_constexpr(1, self.WARPS):
                    ssum = ssum + red[self.WARPS * self.H + w * self.H + tid]
                    smax = cute.arch.fmax(smax, red[w * self.H + tid])
                if cutlass.const_expr(self.C > 0):
                    sst[tid] = smax
                    sst[8 + tid] = ssum
                else:
                    stat[(m * self.S + c) * 16 + tid] = smax
                    stat[(m * self.S + c) * 16 + 8 + tid] = ssum
            _rs_pop()
            _rs_push('m_values')
            # --- phase 3: partial O = P x V on the F16 MMA; warp w owns value tiles w * DPW .. + DPW - 1 (16 dims each)
            thr16 = tm16.get_slice(lane)
            idc16 = thr16.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
            d00 = idc16[((0, 0), 0, 0)]
            d11 = idc16[((1, 1), 0, 0)]
            vr0, vh0 = d00[0], d00[1]                             # (dim row, head) of this lane's C fragment
            vr1, vh1 = d11[0], d11[1]
            dummy16 = cute.make_tensor(part.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
            rOs = []
            for i in cutlass.range_constexpr(self.DPW):
                ro = tm16.make_fragment_C(thr16.partition_C(dummy16))
                ro.fill(0.0)
                rOs.append(ro)
            r32v = cute.make_rmem_tensor((4,), Int32)
            rA8 = cute.make_tensor(cute.recast_ptr(r32v.iterator, dtype=Float8E4M3FN), cute.make_layout((16,)))
            rA16 = cute.make_rmem_tensor((16,), Float16)
            w16 = cute.make_tensor(cute.recast_ptr(rA16.iterator, dtype=Int32), cute.make_layout((8,)))
            rAa = cute.make_rmem_tensor((4,), Int32)
            rAb = cute.make_rmem_tensor((4,), Int32)
            fAa = cute.make_tensor(cute.recast_ptr(rAa.iterator, dtype=Float16), cute.make_layout(((2, 2, 2), 1, 1)))
            fAb = cute.make_tensor(cute.recast_ptr(rAb.iterator, dtype=Float16), cute.make_layout(((2, 2, 2), 1, 1)))
            rBa = tm16.make_fragment_B(thr16.partition_B(cute.make_tensor(p16.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
            rBb = tm16.make_fragment_B(thr16.partition_B(cute.make_tensor(p16.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
            pb0 = (lane >> 2) * self.PS + (lane & 3) * 4         # P[head lane // 4][slots (lane % 4) * 4 ..] of a chunk
            for i in cutlass.range_constexpr(self.DPW):
                dt = warp * self.DPW + i
                for ch in cutlass.range_constexpr(self.CH):
                    # the 32 x 16-byte tile (slots ch * 32 .. + 31, dims dt * 16 .. + 15) transposed into the FP8 A fragment
                    addr = (stage.iterator + ((ch * MMA_K + lane) * self.SW + dt * 4)).toint()
                    w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[addr])
                    r32v[0] = w0
                    r32v[1] = w1
                    r32v[2] = w2
                    r32v[3] = w3
                    rA16.store(rA8.load().to(Float16))           # FP8 -> F16, exact
                    # F16 A fragments: slots (lane % 4) * 4 + {0, 1} as k 2c, 2c + 1 and + {2, 3} as k 8 + 2c, 8 + 2c + 1
                    # (first 16 slots of the chunk: words a0 / a1; the next 16: a2 / a3) -- B below uses the same k order
                    rAa[0] = w16[0]
                    rAa[1] = w16[2]
                    rAa[2] = w16[1]
                    rAa[3] = w16[3]
                    rAb[0] = w16[4]
                    rAb[1] = w16[6]
                    rAb[2] = w16[5]
                    rAb[3] = w16[7]
                    srcBa = cute.make_tensor((p16.iterator + (pb0 + ch * MMA_K)).align(8), cute.make_layout(((2, 2), 1, 1)))
                    cute.autovec_copy(srcBa, rBa)
                    srcBb = cute.make_tensor((p16.iterator + (pb0 + ch * MMA_K + 16)).align(8), cute.make_layout(((2, 2), 1, 1)))
                    cute.autovec_copy(srcBb, rBb)
                    cute.gemm(tm16, rOs[i], fAa, rBa, rOs[i])
                    cute.gemm(tm16, rOs[i], fAb, rBb, rOs[i])
            _rs_pop()
            _rs_push('m_partial')
            if cutlass.const_expr(self.PUSH == 2):
                # form 4c: stage the warp's DPW tiles (16 dims x 8 heads each, [h][d]) in the stage -- free once every warp is past
                # its ldmatrix reads (one CTA barrier, which also orders phase 2's sst stores before the 64 pushing threads) --
                # then lane l pushes head l // 4, dims (l % 4) * 4 .. + 3 of each tile as ONE 16-byte st.async to the owning peer
                cute.arch.barrier()
                ptile = cute.make_tensor(cute.recast_ptr(stage.iterator, dtype=Float32), cute.make_layout((self.WARPS * self.DPW * 128,)))
                for i in cutlass.range_constexpr(self.DPW):
                    tb = (warp * self.DPW + i) * 128
                    ptile[tb + vh0 * 16 + vr0] = rOs[i][((0, 0), 0, 0)]
                    ptile[tb + vh1 * 16 + vr0] = rOs[i][((1, 0), 0, 0)]
                    ptile[tb + vh0 * 16 + vr1] = rOs[i][((0, 1), 0, 0)]
                    ptile[tb + vh1 * 16 + vr1] = rOs[i][((1, 1), 0, 0)]
                cute.arch.sync_warp()
                hh = lane >> 2
                kk = lane & 3
                for i in cutlass.range_constexpr(self.DPW):
                    dt = warp * self.DPW + i
                    peer = dt // (self.SLICE // MMA_ROWS_A)
                    dloc = dt * MMA_ROWS_A - peer * self.SLICE
                    srcv = cute.make_tensor((ptile.iterator + ((warp * self.DPW + i) * 128 + hh * 16 + kk * 4)).align(16),
                                            cute.make_layout((4,)))
                    pv = cute.make_rmem_tensor((4,), Float32)
                    cute.autovec_copy(srcv, pv)
                    dsmem_store_async_v4((rbuf.iterator + ((rank_p * self.H + hh) * self.SLICE + dloc + kk * 4)).align(16),
                                         pv[0].bitcast(Int32), pv[1].bitcast(Int32), pv[2].bitcast(Int32), pv[3].bitcast(Int32), mbar, peer)
                if tid < 4 * self.C:                             # the statistics: peer tid // 4 gets quarter tid % 4 of (max | sum)
                    peer_q = tid >> 2
                    quarter = tid & 3
                    srcs = cute.make_tensor((sst.iterator + quarter * 4).align(16), cute.make_layout((4,)))
                    sv4 = cute.make_rmem_tensor((4,), Float32)
                    cute.autovec_copy(srcs, sv4)
                    dsmem_store_async_v4((rstat.iterator + (rank_p * 16 + quarter * 4)).align(16),
                                         sv4[0].bitcast(Int32), sv4[1].bitcast(Int32), sv4[2].bitcast(Int32), sv4[3].bitcast(Int32), mbar, peer_q)
            elif cutlass.const_expr(self.PUSH):
                # push: the four fragment values of value tile dt go to the peer owning dims [dt * 16, dt * 16 + 16)
                for i in cutlass.range_constexpr(self.DPW):
                    dt = warp * self.DPW + i
                    peer = dt // (self.SLICE // MMA_ROWS_A)
                    dloc = dt * MMA_ROWS_A - peer * self.SLICE
                    cute.arch.store_async_dsmem(rbuf.iterator + ((rank_p * self.H + vh0) * self.SLICE + dloc + vr0),
                                                rOs[i][((0, 0), 0, 0)].bitcast(Int32), mbar, peer)
                    cute.arch.store_async_dsmem(rbuf.iterator + ((rank_p * self.H + vh1) * self.SLICE + dloc + vr0),
                                                rOs[i][((1, 0), 0, 0)].bitcast(Int32), mbar, peer)
                    cute.arch.store_async_dsmem(rbuf.iterator + ((rank_p * self.H + vh0) * self.SLICE + dloc + vr1),
                                                rOs[i][((0, 1), 0, 0)].bitcast(Int32), mbar, peer)
                    cute.arch.store_async_dsmem(rbuf.iterator + ((rank_p * self.H + vh1) * self.SLICE + dloc + vr1),
                                                rOs[i][((1, 1), 0, 0)].bitcast(Int32), mbar, peer)
                if tid < self.H:                                 # the statistics (sst, written in phase 2) to every peer
                    for q in cutlass.range_constexpr(self.C):
                        cute.arch.store_async_dsmem(rstat.iterator + (rank_p * 16 + tid), sst[tid].bitcast(Int32), mbar, Int32(q))
                        cute.arch.store_async_dsmem(rstat.iterator + (rank_p * 16 + 8 + tid), sst[8 + tid].bitcast(Int32), mbar, Int32(q))
            elif cutlass.const_expr(self.C > 0):
                cute.arch.barrier()                              # every warp is done reading the staged rows
                sred = cute.make_tensor(cute.recast_ptr(stage.iterator, dtype=Float32), cute.make_layout((self.H * self.latent,)))
                for i in cutlass.range_constexpr(self.DPW):
                    dbase = (warp * self.DPW + i) * MMA_ROWS_A
                    sred[vh0 * self.latent + dbase + vr0] = rOs[i][((0, 0), 0, 0)]
                    sred[vh1 * self.latent + dbase + vr0] = rOs[i][((1, 0), 0, 0)]
                    sred[vh0 * self.latent + dbase + vr1] = rOs[i][((0, 1), 0, 0)]
                    sred[vh1 * self.latent + dbase + vr1] = rOs[i][((1, 1), 0, 0)]
            else:
                pbase = (m * self.S + c) * (self.H * self.latent)
                for i in cutlass.range_constexpr(self.DPW):
                    dbase = (warp * self.DPW + i) * MMA_ROWS_A
                    part[pbase + vh0 * self.latent + dbase + vr0] = rOs[i][((0, 0), 0, 0)]
                    part[pbase + vh1 * self.latent + dbase + vr0] = rOs[i][((1, 0), 0, 0)]
                    part[pbase + vh0 * self.latent + dbase + vr1] = rOs[i][((0, 1), 0, 0)]
                    part[pbase + vh1 * self.latent + dbase + vr1] = rOs[i][((1, 1), 0, 0)]
            _rs_pop()
        else:
            if tid < self.H:                                     # a split past the row's valid count: empty statistic
                if cutlass.const_expr(self.C > 0):
                    sst[tid] = neg
                    sst[8 + tid] = Float32(0.0)
                else:
                    stat[(m * self.S + c) * 16 + tid] = neg
                    stat[(m * self.S + c) * 16 + 8 + tid] = Float32(0.0)
        if cutlass.const_expr(self.FLAT):
            _rs_push('m_flat_arrive')
            cute.arch.fence_acq_rel_gpu()                        # this CTA's partial + statistics stores are visible before the arrive
            cute.arch.barrier()
            if tid == 0:
                cute.arch.red(ctr.iterator + m, Int32(1), op="add", dtype=Int32, sem="release", scope="gpu")
                got = cute.arch.load(ctr.iterator + m, Int32, sem="acquire", scope="gpu")
                if cutlass.const_expr(RS_SPIN_MAX > 0):
                    fspins = Int32(0)                            # DIAGNOSTIC bound (never a production fallback)
                    while (got < Int32(self.S)) & (fspins < Int32(RS_SPIN_MAX)):
                        got = cute.arch.load(ctr.iterator + m, Int32, sem="acquire", scope="gpu")
                        fspins = fspins + 1
                else:
                    while got < Int32(self.S):
                        got = cute.arch.load(ctr.iterator + m, Int32, sem="acquire", scope="gpu")
            cute.arch.barrier()                                  # every thread's loads below follow thread 0's acquire
            _rs_pop()
            _rs_push('m_flat_reduce')
            fsb = (m * self.S) * 16                              # the row's statistics (S x (8 max | 8 sum)): one strong load per thread
            if tid < self.S * 16:
                sstat[tid] = cute.arch.load(stat.iterator + (fsb + tid), Float32, sem="relaxed", scope="gpu")
            fh = tid // self.FSL
            fd = c * self.FSL + (tid - fh * self.FSL)
            fvs = []
            for q in cutlass.range_constexpr(self.S):            # S independent strong loads: one round trip
                fvs.append(cute.arch.load(part.iterator + ((m * self.S + q) * (self.H * self.latent) + fh * self.latent + fd),
                                          Float32, sem="relaxed", scope="gpu"))
            cute.arch.barrier()                                  # sstat complete
            fmx = neg
            for q in cutlass.range_constexpr(self.S):
                if (count - q * self.T) > 0:
                    fmx = cute.arch.fmax(fmx, sstat[q * 16 + fh])
            fzero = Float32(0.0)
            ftot = Float32(0.0)
            facc = Float32(0.0)
            for q in cutlass.range_constexpr(self.S):
                falive = (count - q * self.T) > 0                # an empty split never wrote its partial: select, never multiply
                fw = cute.math.exp(sstat[q * 16 + fh] - fmx)
                fw = fw if falive else fzero
                ftot = ftot + fw * (sstat[q * 16 + 8 + fh] if falive else fzero)
                facc = facc + fw * (fvs[q] if falive else fzero)
            finv = Float32(1.0) / ftot
            compp[m * (self.H * self.latent) + fh * self.latent + fd] = (facc * finv).to(BFloat16)
            _rs_pop()
            cute.arch.barrier()                                  # this CTA's reads of the partials are done
            if tid == 0:                                         # depart; the last departing CTA resets the counter for the next replay
                fold = cute.arch.atomic_add(ctr.iterator + m, Int32(1), sem="acq_rel", scope="gpu")
                if fold == Int32(2 * self.S - 1):
                    cute.arch.store(ctr.iterator + m, Int32(0), sem="relaxed", scope="gpu")
        elif cutlass.const_expr(self.C == 0):
            # --- arrive; the last CTA of the row combines (Bf16GemmT5's protocol: release fence + acq_rel counter, acquire fence,
            # strong loads of the other CTAs' partials, counter reset for the next replay)
            _rs_push('m_arrive')
            cute.arch.fence_acq_rel_gpu()
            cute.arch.barrier()
            if tid == 0:
                sOld[0] = cute.arch.atomic_add(ctr.iterator + m, Int32(1), sem="acq_rel", scope="gpu")
            cute.arch.barrier()
            _rs_pop()
            if sOld[0] == self.S - 1:
                _rs_push('m_combine')
                cute.arch.fence_acq_rel_gpu()
                # 1. the row's statistics (S x (8 max | 8 sum)) to shared memory: one strong load per thread
                sbase = (m * self.S) * 16
                for i in cutlass.range_constexpr((self.S * 16 + self.THREADS - 1) // self.THREADS):
                    idx = i * self.THREADS + tid
                    if idx < self.S * 16:
                        sstat[idx] = cute.arch.load(stat.iterator + (sbase + idx), Float32, sem="relaxed", scope="gpu")
                cute.arch.barrier()
                for g in cutlass.range_constexpr(self.GRP):
                    o = (g * self.THREADS + tid) * 4                 # four consecutive outputs (head o // latent, dims o % latent ..)
                    h = o // self.latent
                    vs = []
                    for cc in cutlass.range_constexpr(self.S):
                        v = cute.arch.inline_ptx(
                            LD_V4_GPU, write_only_types=[Int32, Int32, Int32, Int32],
                            read_only_args=[(part.iterator + ((m * self.S + cc) * (self.H * self.latent) + o)).toint()])
                        vs.append(v)
                    mx = neg
                    for cc in cutlass.range_constexpr(self.S):
                        mx = cute.arch.fmax(mx, sstat[cc * 16 + h])
                    tot = Float32(0.0)
                    a0 = Float32(0.0)
                    a1 = Float32(0.0)
                    a2 = Float32(0.0)
                    a3 = Float32(0.0)
                    zero = Float32(0.0)
                    for cc in cutlass.range_constexpr(self.S):
                        sm = sstat[cc * 16 + 8 + h]
                        alive = sm > zero                            # an empty split never wrote its partial: select, never multiply
                        wgt = cute.math.exp(sstat[cc * 16 + h] - mx)
                        wgt = wgt if alive else zero
                        tot = tot + wgt * sm
                        v0, v1, v2, v3 = vs[cc]
                        a0 = a0 + wgt * (v0.bitcast(Float32) if alive else zero)
                        a1 = a1 + wgt * (v1.bitcast(Float32) if alive else zero)
                        a2 = a2 + wgt * (v2.bitcast(Float32) if alive else zero)
                        a3 = a3 + wgt * (v3.bitcast(Float32) if alive else zero)
                    inv = Float32(1.0) / tot
                    obase = m * (self.H * self.latent) + o
                    compp[obase + 0] = (a0 * inv).to(BFloat16)
                    compp[obase + 1] = (a1 * inv).to(BFloat16)
                    compp[obase + 2] = (a2 * inv).to(BFloat16)
                    compp[obase + 3] = (a3 * inv).to(BFloat16)
                cute.arch.barrier()
                if tid == 0:
                    cute.arch.store(ctr.iterator + m, Int32(0), sem="release", scope="gpu")   # ready for the next replay
                _rs_pop()
        elif cutlass.const_expr(self.PUSH):
            # --- push form: wait for every live peer's slice + statistics (one hardware wait), reduce from LOCAL shared memory
            _rs_push('m_push_wait')
            if cutlass.const_expr(RS_SPIN_MAX > 0):
                done = Int32(0)                                  # DIAGNOSTIC bound (never a production fallback): a timeout
                spins = Int32(0)                                 # falls through to a wrong result instead of hanging the card
                while (done == 0) & (spins < Int32(RS_SPIN_MAX)):
                    done = Int32(1) if cute.arch.mbarrier_try_wait(mbar, Int32(0)) else Int32(0)
                    spins = spins + 1
            else:
                cute.arch.mbarrier_wait(mbar, Int32(0))
            _rs_pop()
            _rs_push('m_push_reduce')
            idx0 = tid * self.OPT
            h = idx0 // self.SLICE
            dd0 = idx0 - h * self.SLICE
            d0 = rank_p * self.SLICE + dd0
            zero = Float32(0.0)
            mx = neg
            for q in cutlass.range_constexpr(self.C):
                lq = count - q * self.T
                if lq > 0:
                    mx = cute.arch.fmax(mx, rstat[q * 16 + h])
            tot = Float32(0.0)
            accs = []
            for k in cutlass.range_constexpr(self.OPT):
                accs.append(Float32(0.0))
            for q in cutlass.range_constexpr(self.C):
                lq = count - q * self.T
                alive = lq > 0
                wgt = cute.math.exp(rstat[q * 16 + h] - mx)
                wgt = wgt if alive else zero
                tot = tot + wgt * (rstat[q * 16 + 8 + h] if alive else zero)
                for k in cutlass.range_constexpr(self.OPT):
                    accs[k] = accs[k] + wgt * (rbuf[(q * self.H + h) * self.SLICE + dd0 + k] if alive else zero)
            inv = Float32(1.0) / tot
            if cutlass.const_expr(self.VC):
                for k in cutlass.range_constexpr(self.OPT):      # the vc GEMM's input: the BF16-rounded latent, as a float
                    cvec[h * self.SLICE + dd0 + k] = (accs[k] * inv).to(BFloat16).to(Float32)
            else:
                for k in cutlass.range_constexpr(self.OPT):
                    compp[m * (self.H * self.latent) + h * self.latent + d0 + k] = (accs[k] * inv).to(BFloat16)
            _rs_pop()
            if cutlass.const_expr(self.VC2DUMPC):
                # DIAGNOSTIC (vc = 4 / 5): this CTA's cvec (H * SLICE floats), its rstat (C * 16), addresses (8), then the first
                # (H * latent - H * SLICE - C * 16 - 8) floats of its rbuf -> part[(m * S + rank) * H * latent ...]
                cute.arch.barrier()
                base = (m * self.S + rank_p) * (self.H * self.latent)
                if tid < self.H * self.SLICE:
                    part[base + tid] = cvec[tid]
                if tid < self.C * 16:
                    part[base + self.H * self.SLICE + tid] = rstat[tid]
                ab = base + self.H * self.SLICE + self.C * 16
                if tid == 0:
                    part[ab + 0] = cvec.iterator.toint().bitcast(Float32)
                    part[ab + 1] = rbuf.iterator.toint().bitcast(Float32)
                    part[ab + 2] = stage.iterator.toint().bitcast(Float32)
                    part[ab + 3] = mbar.toint().bitcast(Float32)
                    part[ab + 4] = mbar2.toint().bitcast(Float32)
                    part[ab + 5] = count.to(Float32)
                    part[ab + 6] = Float32(0.0)
                    part[ab + 7] = Float32(0.0)
                nrb = self.H * self.latent - self.H * self.SLICE - self.C * 16 - 8
                for i in cutlass.range_constexpr((nrb + self.THREADS - 1) // self.THREADS):
                    idx = i * self.THREADS + tid
                    if idx < nrb:
                        part[ab + 8 + idx] = rbuf[idx]
            if cutlass.const_expr(self.VC2):
                # --- vc stage, form 2: all-gather the latent, then full-K products for this CTA's output columns
                _rs_push('m_vc_gather')
                cute.arch.barrier()                              # cvec complete
                vec = tid % self.NVEC                             # vector vec of this CTA's slice: head vec // (SLICE / 4), dims 4 x (vec % (SLICE / 4))
                vh2 = vec // (self.SLICE // 4)
                vd2 = (vec - vh2 * (self.SLICE // 4)) * 4
                srcc = cute.make_tensor((cvec.iterator + vec * 4).align(16), cute.make_layout((4,)))
                cv4 = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(srcc, cv4)
                for i in cutlass.range_constexpr(self.C * self.NVEC // self.THREADS):
                    peer2 = tid // self.NVEC + (self.THREADS // self.NVEC) * i
                    dsmem_store_async_v4((cfull.iterator + (vh2 * self.latent + rank_p * self.SLICE + vd2)).align(16),
                                         cv4[0].bitcast(Int32), cv4[1].bitcast(Int32), cv4[2].bitcast(Int32), cv4[3].bitcast(Int32),
                                         mbar2, peer2)
                _rs_pop()
                _rs_push('m_vc_w1')
                hr = rank_p // self.CPH
                jbase = (rank_p - hr * self.CPH) * self.JB
                cg = tid % self.CG
                dg = tid // self.CG
                j0 = jbase + cg * 8
                wbase = (hr * self.latent + dg * self.DD) * self.VD + j0
                rws = []
                for i in cutlass.range_constexpr(self.DD // 2):   # first half of the weight rows: in flight under the gather wait
                    srcw = cute.make_tensor((wvc.iterator + (wbase + i * self.VD)).align(16), cute.make_layout((8,)))
                    rw = cute.make_rmem_tensor((8,), BFloat16)
                    cute.autovec_copy(srcw, rw)
                    rws.append(rw)
                _rs_pop()
                _rs_push('m_vc_wait')
                if cutlass.const_expr(RS_SPIN_MAX > 0):
                    done2 = Int32(0)                             # DIAGNOSTIC bound, as for the first wait
                    spins2 = Int32(0)
                    while (done2 == 0) & (spins2 < Int32(RS_SPIN_MAX)):
                        done2 = Int32(1) if cute.arch.mbarrier_try_wait(mbar2, Int32(0)) else Int32(0)
                        spins2 = spins2 + 1
                else:
                    cute.arch.mbarrier_wait(mbar2, Int32(0))
                _rs_pop()
                if cutlass.const_expr(self.VC2DUMP):
                    # DIAGNOSTIC: the gathered latent of this CTA -> part[(m * S + rank) * H * latent ...]
                    for i in cutlass.range_constexpr(self.H * self.latent // self.THREADS):
                        idx = i * self.THREADS + tid
                        part[(m * self.S + rank_p) * (self.H * self.latent) + idx] = cfull[idx]
                _rs_push('m_vc_fma')
                vacc = []
                for k in cutlass.range_constexpr(8):
                    vacc.append(Float32(0.0))
                cbase = hr * self.latent + dg * self.DD
                for i in cutlass.range_constexpr(self.DD // 2):
                    cv = cfull[cbase + i]
                    for k in cutlass.range_constexpr(8):
                        vacc[k] = vacc[k] + cv * rws[i][k].to(Float32)
                rws2 = []
                for i in cutlass.range_constexpr(self.DD // 2, self.DD):
                    srcw = cute.make_tensor((wvc.iterator + (wbase + i * self.VD)).align(16), cute.make_layout((8,)))
                    rw = cute.make_rmem_tensor((8,), BFloat16)
                    cute.autovec_copy(srcw, rw)
                    rws2.append(rw)
                for i in cutlass.range_constexpr(self.DD // 2, self.DD):
                    cv = cfull[cbase + i]
                    for k in cutlass.range_constexpr(8):
                        vacc[k] = vacc[k] + cv * rws2[i - self.DD // 2][k].to(Float32)
                for k in cutlass.range_constexpr(8):
                    red2[dg * self.JB + cg * 8 + k] = vacc[k]
                cute.arch.barrier()
                if tid < self.JB:
                    osum = Float32(0.0)
                    for g in cutlass.range_constexpr(self.DG):
                        osum = osum + red2[g * self.JB + tid]
                    col = hr * self.VD + jbase + tid
                    tb = (m // MMA_ROWS_B) * (MMA_ROWS_B * self.H * self.VD)
                    oinp[tb + packed_b_index(m - (m // MMA_ROWS_B) * MMA_ROWS_B, col)] = osum.to(BFloat16)
                _rs_pop()
            elif cutlass.const_expr(self.VC):
                # --- vc stage: partial o_in of this CTA's latent slice, pushed to the output owners, summed by the owner
                _rs_push('m_vc_mul')
                cute.arch.barrier()                              # cvec complete
                vh = warp % self.H
                j0 = (warp // self.H) * self.JSPAN + lane * self.JW
                vacc = []
                for k in cutlass.range_constexpr(self.JW):
                    vacc.append(Float32(0.0))
                wrow = (vh * self.latent + rank_p * self.SLICE) * self.VD + j0
                for dd in cutlass.range_constexpr(self.SLICE):
                    srcw = cute.make_tensor((wvc.iterator + (wrow + dd * self.VD)).align(2 * self.JW), cute.make_layout((self.JW,)))
                    rw = cute.make_rmem_tensor((self.JW,), BFloat16)
                    cute.autovec_copy(srcw, rw)
                    cv = cvec[vh * self.SLICE + dd]
                    for k in cutlass.range_constexpr(self.JW):
                        vacc[k] = vacc[k] + cv * rw[k].to(Float32)
                _rs_pop()
                _rs_push('m_vc_push')
                oidx = vh * self.VD + j0                         # first output column of this lane (JW consecutive)
                owner = oidx // self.OUT_PER
                oloc = oidx - owner * self.OUT_PER
                for k4 in cutlass.range_constexpr(self.JW // 4):
                    dsmem_store_async_v4((rbuf2.iterator + (rank_p * self.OUT_PER + oloc + k4 * 4)).align(16),
                                         vacc[k4 * 4 + 0].bitcast(Int32), vacc[k4 * 4 + 1].bitcast(Int32),
                                         vacc[k4 * 4 + 2].bitcast(Int32), vacc[k4 * 4 + 3].bitcast(Int32), mbar2, owner)
                _rs_pop()
                _rs_push('m_vc_wait')
                if cutlass.const_expr(RS_SPIN_MAX > 0):
                    done2 = Int32(0)                             # DIAGNOSTIC bound, as for the first wait
                    spins2 = Int32(0)
                    while (done2 == 0) & (spins2 < Int32(RS_SPIN_MAX)):
                        done2 = Int32(1) if cute.arch.mbarrier_try_wait(mbar2, Int32(0)) else Int32(0)
                        spins2 = spins2 + 1
                else:
                    cute.arch.mbarrier_wait(mbar2, Int32(0))
                _rs_pop()
                _rs_push('m_vc_sum')
                if tid < self.OUT_PER:
                    osum = Float32(0.0)
                    for r in cutlass.range_constexpr(self.C):
                        osum = osum + rbuf2[r * self.OUT_PER + tid]
                    col = rank_p * self.OUT_PER + tid            # = h * v_dim + j of the flattened [M, H * v_dim] output
                    tb = (m // MMA_ROWS_B) * (MMA_ROWS_B * self.H * self.VD)
                    oinp[tb + packed_b_index(m - (m // MMA_ROWS_B) * MMA_ROWS_B, col)] = osum.to(BFloat16)
                _rs_pop()
        else:
            # --- cluster form: publish this CTA's partial (sred) and statistics (sst), reduce a slice of the dims through DSMEM
            _rs_push('m_cluster')
            sred = cute.make_tensor(cute.recast_ptr(stage.iterator, dtype=Float32), cute.make_layout((self.H * self.latent,)))
            rank = cute.arch.block_idx_in_cluster()
            cl = c // self.C                                     # the row's cluster index
            _rs_push('m_cl_bar0')
            cute.arch.cluster_arrive()                           # release: every thread's sred / sst stores
            cute.arch.cluster_wait()                             # acquire: every peer's
            _rs_pop()
            _rs_push('m_cl_load')
            idx0 = tid * self.OPT
            h = idx0 // self.SLICE
            dd0 = idx0 - h * self.SLICE
            d0 = rank * self.SLICE + dd0
            mxs = []
            sms = []
            for q in cutlass.range_constexpr(self.C):
                mxs.append(dsmem_load_f32(sst.iterator + h, Int32(q)))
                sms.append(dsmem_load_f32(sst.iterator + (8 + h), Int32(q)))
            vals = []
            for q in cutlass.range_constexpr(self.C):
                row_v = []
                for k in cutlass.range_constexpr(self.OPT):
                    row_v.append(dsmem_load_f32(sred.iterator + (h * self.latent + d0 + k), Int32(q)))
                vals.append(row_v)
            _rs_pop()
            _rs_push('m_cl_math')
            mx = neg
            for q in cutlass.range_constexpr(self.C):
                mx = cute.arch.fmax(mx, mxs[q])
            zero = Float32(0.0)
            tot = Float32(0.0)
            accs = []
            for k in cutlass.range_constexpr(self.OPT):
                accs.append(Float32(0.0))
            for q in cutlass.range_constexpr(self.C):
                alive = sms[q] > zero
                wgt = cute.math.exp(mxs[q] - mx)
                wgt = wgt if alive else zero
                tot = tot + wgt * sms[q]
                for k in cutlass.range_constexpr(self.OPT):
                    accs[k] = accs[k] + wgt * (vals[q][k] if alive else zero)
            if cutlass.const_expr(self.NCL == 1):
                inv = Float32(1.0) / tot
                for k in cutlass.range_constexpr(self.OPT):
                    compp[m * (self.H * self.latent) + h * self.latent + d0 + k] = (accs[k] * inv).to(BFloat16)
            else:
                # the cluster's reduced slice and statistics to global scratch; the row's last-arriving cluster combines
                cbase = ((m * self.NCL + cl) * self.H + h) * self.latent + d0
                for k in cutlass.range_constexpr(self.OPT):
                    part[cbase + k] = accs[k]
                if (rank == 0) & (dd0 == 0):
                    stat[(m * self.NCL + cl) * 16 + h] = mx
                    stat[(m * self.NCL + cl) * 16 + 8 + h] = tot
                cute.arch.fence_acq_rel_gpu()
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()                         # every CTA's global writes are out
                if rank == 0:
                    if tid == 0:
                        sflag[0] = cute.arch.atomic_add(ctr.iterator + m, Int32(1), sem="acq_rel", scope="gpu")
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()                         # rank 0's flag is visible cluster-wide
                last = dsmem_load_i32(sflag.iterator, Int32(0))
                if last == self.NCL - 1:
                    cute.arch.fence_acq_rel_gpu()
                    gms = []
                    gts = []
                    gvs = []
                    for cl2 in cutlass.range_constexpr(self.NCL):
                        sb2 = (m * self.NCL + cl2) * 16
                        gms.append(cute.arch.load(stat.iterator + (sb2 + h), Float32, sem="relaxed", scope="gpu"))
                        gts.append(cute.arch.load(stat.iterator + (sb2 + 8 + h), Float32, sem="relaxed", scope="gpu"))
                        row_g = []
                        for k in cutlass.range_constexpr(self.OPT):
                            row_g.append(cute.arch.load(part.iterator + (((m * self.NCL + cl2) * self.H + h) * self.latent + d0 + k),
                                                        Float32, sem="relaxed", scope="gpu"))
                        gvs.append(row_g)
                    gmx = neg
                    for cl2 in cutlass.range_constexpr(self.NCL):
                        gmx = cute.arch.fmax(gmx, gms[cl2])
                    gtot = Float32(0.0)
                    gacc = []
                    for k in cutlass.range_constexpr(self.OPT):
                        gacc.append(Float32(0.0))
                    for cl2 in cutlass.range_constexpr(self.NCL):
                        wg = cute.math.exp(gms[cl2] - gmx)
                        gtot = gtot + wg * gts[cl2]
                        for k in cutlass.range_constexpr(self.OPT):
                            gacc[k] = gacc[k] + wg * gvs[cl2][k]
                    inv = Float32(1.0) / gtot
                    for k in cutlass.range_constexpr(self.OPT):
                        compp[m * (self.H * self.latent) + h * self.latent + d0 + k] = (gacc[k] * inv).to(BFloat16)
                    if rank == 0:
                        if tid == 0:
                            cute.arch.store(ctr.iterator + m, Int32(0), sem="release", scope="gpu")   # ready for the next replay
            _rs_pop()
            _rs_push('m_cl_bar1')
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()                             # no CTA exits while a peer may still read its shared memory
            _rs_pop()
            _rs_pop()
        if cutlass.const_expr(MLA_FNW and PDL):
            if forced:                                           # MLA_FNW: the deferred wait -- this grid completes after the select grid
                _rs_push('m_fnw_wait')
                cute.arch.griddepcontrol_wait()
                _rs_pop()


class FusedVcO:
    """    Why: the tail was two launches, 2.6 + 2.4 us after their predecessors at m6-1K (fp-r1-timeline-a) for 2 MB + 25 MB of
    weights; the o launch could only start when the vc blocks had triggered, so its 25 MB stream overlapped vc's ~2.5 us and
    its launch hop stood between vc's end and its own B loads. Here the stream starts with the MLA launch.
    Scheduling / liveness: the vc blocks have the LOWEST indices (dispatched first), use 32 registers and 4 KB of shared
    memory, and depend on nothing in this grid (their wait is the PDL wait on the MLA launch); an o block spins only on the
    counter the vc blocks release, so a spinning o block cannot starve a vc block of a slot once the vc blocks are resident,
    which in-order dispatch of the lowest indices guarantees. Same products, same accumulation order as the two launches:
    bit-identical by construction (the strict map decides). M <= 8 only (vc and o share the 256-thread body_pf block).
    """

    def __init__(self, vc: Bf16Gemm, o: Bf16Gemm):
        for g in (vc, o):
            assert not (g.sfold or g.fold or g.ifold or g.force_ws) and g.wseg == 1 and g.pf_depth == 0 and not g.tf, \
                'FusedVcO: both GEMMs must run body_pf'
        assert vc.segs == o.segs, 'FusedVcO: one block size for both roles'
        assert vc.packed_out and o.direct_width == 0, 'FusedVcO: vc writes the packed operand gemm_o reads'
        self.vc, self.o = vc, o
        self.segs = vc.segs
        self.n_vc = vc.blocks
        self.blocks = vc.blocks + o.blocks
        self.NF = 2 * FPACK_STRIDE                                # [0] = vc arrivals, [FPACK_STRIDE] = o done counter

    @cute.jit
    def __call__(self, Wvc: cute.Tensor, Xc: cute.Tensor, Oin: cute.Tensor, Wo: cute.Tensor, Y: cute.Tensor, flags: cute.Tensor,
                 stream):
        tm = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(Wvc, Xc, Oin, Wo, Y, flags, tm).launch(grid=[self.blocks, 1, 1], block=[WARP * self.segs, 1, 1], stream=stream,
                                                           use_pdl=PDL)

    @cute.kernel
    def kernel(self, Wvc: cute.Tensor, Xc: cute.Tensor, Oin: cute.Tensor, Wo: cute.Tensor, Y: cute.Tensor, flags: cute.Tensor,
               tm: cute.TiledMma):
        bidx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        if bidx < self.n_vc:
            self.vc.body_pf(bidx, Wvc, Xc, Oin, tm)
            cute.arch.barrier()                                  # warp 0's packed stores are out before the release
            if tid == 0:
                cute.arch.red(flags.iterator, Int32(1), op="add", dtype=Int32, sem="release", scope="gpu")
        else:
            self.o.body_pf(bidx - self.n_vc, Wo, Oin, Y, tm, flags, self.n_vc)
            cute.arch.barrier()                                  # this block's stores and poll are done
            if tid == 0:                                         # the last o block resets the counters for the next replay
                old = cute.arch.atomic_add(flags.iterator + FPACK_STRIDE, Int32(1), sem="acq_rel", scope="gpu")
                if old == Int32(self.o.blocks - 1):
                    cute.arch.store(flags.iterator, Int32(0), sem="relaxed", scope="gpu")
                    cute.arch.store(flags.iterator + FPACK_STRIDE, Int32(0), sem="relaxed", scope="gpu")


class FusedQ2KcMla:
    """    Blocks [0, n_q2) are the q2 GEMM's weight tiles exactly as gemm_q2_packed runs them (weights hoisted before the PDL
    wait, the wait, the trigger, the chain, warp 0's row-major BF16 stores into `v`); after the stores each tile block
    releases (block barrier, then red.release.gpu by thread 0) the ARRIVAL COUNTER of the head its 16 columns belong to:
    one counter per attention head (its nope + rope columns = TQ tiles) and one per index head (idim columns = TI tiles),
    each on its own 128-byte line (FPACK_STRIDE). The following blocks are the roles, every one a 128-thread body (in a
    256-thread launch the block's warps 4..7 exit at once -- exited warps take no part in bar.sync, the TOPK_DYNFIT
    precedent): kc tiles (Bf16Gemm.body_pf with its flags poll: w_kc fragments hoisted, PDL wait, then thread 0 polls
    the head's counter with ld.acquire.gpu until all TQ tiles have released it, block barrier, B loads from `v`), index
    query blocks (poll their index head's counter to TI, then IndexQueryKey.body), the index key blocks (kg only: no
    poll), the rope blocks (poll the HPB heads their 128 threads cover) and the forced-selection blocks (positions only).
    Every role block increments a done counter when it has finished; the last one resets every counter to zero, so each
    graph replay starts from zero (VcQuantLast / FusedVcO's pattern).
    """

    def __init__(self, gem: Bf16Gemm, iqk: IndexQueryKey, kc: Bf16Gemm, mla: MlaQuery, forced=None, persist: bool = False):
        self.persist = bool(persist)
        assert not (gem.fold or gem.ifold or gem.force_ws) and gem.pf_depth == 0 and not gem.tf and gem.direct_width == 0, \
            'FusedQ2KcMla: the q2 linear runs body_pf (M <= 8) or body_sfold (M > 8)'
        assert gem.sfold or gem.wseg == 1, 'FusedQ2KcMla: wseg > 1 only through body_sfold'
        assert gem.batch == 1 and gem.rows_major and gem.fp8_row == 0 and not gem.packed_out and not gem.packed_a_out
        assert gem.sfold or gem.rgroups == 1, 'FusedQ2KcMla: several row groups only through body_sfold (one block per tile)'
        assert gem.warps % 4 == 0 and gem.warps >= 4, 'FusedQ2KcMla: the roles are 128-thread bodies (4 warps)'
        assert WARP * kc.segs == 128 and kc.fp8_row == mla.row and kc.batch == mla.H
        assert not (kc.sfold or kc.fold or kc.ifold or kc.force_ws) and kc.wseg == 1 and kc.pf_depth == 0 and not kc.tf
        self.H, self.PQ, self.ih, self.idim = mla.H, mla.nope + mla.rope, iqk.heads, iqk.dim
        self.QC = self.H * self.PQ                                  # the attention heads' columns of `v`
        assert gem.n_out == self.QC + self.ih * self.idim == iqk.v_width == mla.v_width and iqk.iq_off == self.QC
        assert self.PQ % MMA_ROWS_A == 0 and self.idim % MMA_ROWS_A == 0
        self.TQ = self.PQ // MMA_ROWS_A                            # q2 tiles per attention head (kc / rope target)
        self.TI = self.idim // MMA_ROWS_A                          # q2 tiles per index head (index-query target)
        assert mla.rope <= 128 and 128 % mla.rope == 0 and self.H % (128 // mla.rope) == 0
        self.HPB = 128 // mla.rope                                 # attention heads per rope block (never straddles a row)
        self.gem, self.iqk, self.kc, self.mla, self.forced = gem, iqk, kc, mla, forced
        self.n_q2 = gem.blocks
        assert self.n_q2 == gem.tiles
        self.n_kc = kc.blocks
        self.n_iqk = iqk.M * (iqk.heads + 1)
        self.rope_threads = mla.M * mla.H * mla.rope
        self.n_rope = (self.rope_threads + 127) // 128
        self.forced_threads = forced.M * forced.topk if forced is not None else 0
        self.n_forced = (self.forced_threads + 127) // 128
        self.n_roles = self.n_kc + self.n_iqk + self.n_rope + self.n_forced
        # persist (form 2) roles, sized so that ONE role per tile block covers them at M6 and M9 (334 / 373 roles for 384
        # tiles): a w_kc tile role covers ALL row groups of its weight tile (kc.batch x kc.tiles roles, not x rgroups), an
        # index-query role covers NH heads of one row with its loads hoisted together, a key role is one row's LayerNorm,
        # the rope / forced roles are the 128-thread blocks of the separate launch.
        assert not kc.clamp, 'FusedQ2KcMla: the folded w_kc role replicates body_pf\'s row-guarded direct read (kc_clamp = 0)'
        self.NH = 4 if iqk.heads % 4 == 0 else 1
        self.n_kc2 = kc.batch * kc.tiles
        self.n_iqr = iqk.M * (iqk.heads // self.NH)
        self.n_key = iqk.M
        self.n_roles2 = self.n_kc2 + self.n_iqr + self.n_key + self.n_rope + self.n_forced
        self.blocks = self.n_q2 if self.persist else self.n_q2 + self.n_roles
        self.rounds = (self.n_roles2 + self.n_q2 - 1) // self.n_q2   # persist: roles per tile block (ceil; 1 at M6 / M9)
        self.n_done = self.n_q2 if self.persist else self.n_roles # arrivals on the done counter before the reset
        self.NC = self.H + self.ih                                 # arrival counters
        self.NF = (self.NC + 1) * FPACK_STRIDE                     # + the done counter, one 128-byte line each
        self.threads = WARP * gem.warps

    @cute.jit
    def _poll(self, flags: cute.Tensor, ctr: Int32, target: cutlass.Constexpr[int]):
        """Thread 0 acquires counter `ctr` until `target` tiles have released it; the block barrier orders every thread's
        reads of `v` after the acquire (RS_SPIN_MAX bounds the spin in the diagnostic mode, never in production)."""
        tid, _, _ = cute.arch.thread_idx()
        _rs_push('f_poll')
        if tid == 0:
            got = cute.arch.load(flags.iterator + ctr * FPACK_STRIDE, Int32, sem="acquire", scope="gpu")
            if cutlass.const_expr(RS_SPIN_MAX > 0):
                spins = Int32(0)                                   # DIAGNOSTIC bound: a timeout falls through to a wrong result
                while (got < Int32(target)) & (spins < Int32(RS_SPIN_MAX)):
                    got = cute.arch.load(flags.iterator + ctr * FPACK_STRIDE, Int32, sem="acquire", scope="gpu")
                    spins = spins + 1
            else:
                while got < Int32(target):
                    got = cute.arch.load(flags.iterator + ctr * FPACK_STRIDE, Int32, sem="acquire", scope="gpu")
        cute.arch.barrier()
        _rs_pop()

    @cute.jit
    def __call__(self, Wq: cute.Tensor, Xq: cute.Tensor, v: cute.Tensor, kg: cute.Tensor, lw: cute.Tensor, lb: cute.Tensor,
                 cos_sin: cute.Tensor, pos: cute.Tensor, fp8_max: cute.Tensor, iq8: cute.Tensor, gates: cute.Tensor,
                 ix8: cute.Tensor, ixf: cute.Tensor, Wkc: cute.Tensor, mq8: cute.Tensor, sel: cute.Tensor, flags: cute.Tensor,
                 stream):
        tm = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel(Wq, Xq, v, kg, lw, lb, cos_sin, pos, fp8_max, iq8, gates, ix8, ixf, Wkc, mq8, sel, flags, tm).launch(
            grid=[self.blocks, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=PDL)

    @cute.kernel
    def kernel(self, Wq: cute.Tensor, Xq: cute.Tensor, v: cute.Tensor, kg: cute.Tensor, lw: cute.Tensor, lb: cute.Tensor,
               cos_sin: cute.Tensor, pos: cute.Tensor, fp8_max: cute.Tensor, iq8: cute.Tensor, gates: cute.Tensor,
               ix8: cute.Tensor, ixf: cute.Tensor, Wkc: cute.Tensor, mq8: cute.Tensor, sel: cute.Tensor, flags: cute.Tensor,
               tm: cute.TiledMma):
        bidx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        if bidx < self.n_q2:
            # a q2 weight tile: gemm_q2_packed's own body (hoisted weights, PDL wait, trigger, chain, warp 0 stores)
            if cutlass.const_expr(self.gem.sfold):
                self.gem.body_sfold(bidx, Wq, Xq, v, tm, self.gem.wseg, self.gem.sfold_bd, self.gem.sfold_reg)
            else:
                self.gem.body_pf(bidx, Wq, Xq, v, tm)
            cute.arch.barrier()                                    # warp 0's stores of this tile's columns are out before the release
            if tid == 0:
                col0 = bidx * MMA_ROWS_A
                ctr = (col0 // self.PQ) if col0 < Int32(self.QC) else (Int32(self.H) + (col0 - Int32(self.QC)) // self.idim)
                cute.arch.red(flags.iterator + ctr * FPACK_STRIDE, Int32(1), op="add", dtype=Int32, sem="release", scope="gpu")
            if cutlass.const_expr(self.persist):
                if tid < 128:                                      # form 2: this block's roles b, b + n_q2, ...; warps 4..7 exit
                    for rr in cutlass.range_constexpr(self.rounds):
                        r = bidx + rr * self.n_q2
                        if r < self.n_roles2:
                            self._role2(r, tid, v, kg, lw, lb, cos_sin, pos, fp8_max, iq8, gates, ix8, ixf, Wkc, mq8, sel, flags, tm)
                    self._done(tid, flags)
        else:
            if tid < 128:                                          # the roles are 128-thread bodies; the other warps exit
                self._role(bidx - self.n_q2, tid, v, kg, lw, lb, cos_sin, pos, fp8_max, iq8, gates, ix8, ixf, Wkc, mq8, sel, flags, tm)
                self._done(tid, flags)

    @cute.jit
    def _poll_n(self, flags: cute.Tensor, ctr0: Int32, n: cutlass.Constexpr[int], target: cutlass.Constexpr[int]):
        """Thread 0 acquires counters ctr0 .. ctr0 + n - 1 in turn, then ONE block barrier (the poll's barrier form)."""
        tid, _, _ = cute.arch.thread_idx()
        _rs_push('f_poll')
        if tid == 0:
            mn = cute.arch.load(flags.iterator + ctr0 * FPACK_STRIDE, Int32, sem="acquire", scope="gpu")
            for i in cutlass.range_constexpr(1, n):
                g = cute.arch.load(flags.iterator + (ctr0 + i) * FPACK_STRIDE, Int32, sem="acquire", scope="gpu")
                mn = g if g < mn else mn
            spins = Int32(0)                                       # DIAGNOSTIC bound (RS_SPIN_MAX): a timeout falls through
            while (mn < Int32(target)) & ((spins < Int32(RS_SPIN_MAX)) if cutlass.const_expr(RS_SPIN_MAX > 0) else True):
                mn = cute.arch.load(flags.iterator + ctr0 * FPACK_STRIDE, Int32, sem="acquire", scope="gpu")
                for i in cutlass.range_constexpr(1, n):
                    g = cute.arch.load(flags.iterator + (ctr0 + i) * FPACK_STRIDE, Int32, sem="acquire", scope="gpu")
                    mn = g if g < mn else mn
                spins = spins + 1
        cute.arch.barrier()
        _rs_pop()

    @cute.jit
    def _kc_role(self, kt: Int32, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, flags: cute.Tensor, tm: cute.TiledMma):
        """w_kc weight tile `kt` (head kt // tiles, tile kt % tiles) for ALL row groups, by threads 0..127 (4 warps = the kc
        GEMM's 4 K segments). The head's arrival counter is polled FIRST, then the segment's 3 weight fragments and every row
        group's activation fragments are issued together (one L2 round trip instead of body_pf's hoist -> poll -> B loads
        chain); per row group the kb-ordered MMA chain per segment, the parked partials and warp 0's in-order segment combine
        are body_pf's verbatim (direct row-guarded B read, fp8_row epilogue): bit-identical by construction."""
        kc = self.kc
        lane, seg = cute.arch.lane_idx(), cute.arch.warp_idx()
        b = kt // kc.tiles
        tile = kt - b * kc.tiles
        thr = tm.get_slice(lane)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        m0, n0 = c00[0], c00[1]
        m1, n1 = c11[0], c11[1]
        smem = cutlass.utils.SmemAllocator()
        part = smem.allocate_tensor(Float32, cute.make_layout((kc.rgroups * kc.segs * WARP * 4,)), byte_alignment=16)
        rAs = []                                                   # the constant weight fragments: issued before the poll (hidden under it)
        for j in cutlass.range_constexpr(kc.seg_kb):
            kb = seg * kc.seg_kb + j
            rA = tm.make_fragment_A(thr.partition_A(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, BF_K)))))
            srcA = cute.make_tensor((Wp.iterator + ((kt * kc.KB + kb) * WARP + lane) * 8).align(16), cute.make_layout(((2, 2, 2), 1, 1)))
            cute.autovec_copy(srcA, rA)
            rAs.append(rA)
        self._poll_n(flags, b, 1, self.TQ)                        # this head's TQ q2 tiles have released their columns of `v`
        _rs_push('k_main')
        rBs = []
        for rg in cutlass.range_constexpr(kc.rgroups):
            r_base = rg * MMA_ROWS_B
            rBs.append([])
            for j in cutlass.range_constexpr(kc.seg_kb):
                kb = seg * kc.seg_kb + j
                rB = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Xp.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
                mat = cute.make_tensor(Xp.iterator + b * kc.direct_head_stride + rg * (MMA_ROWS_B * kc.direct_width),
                                       cute.make_layout((MMA_ROWS_B, kc.K), stride=(kc.direct_width, 1)))
                srcB = thr.partition_B(cute.local_tile(mat, (MMA_ROWS_B, BF_K), (0, kb)))
                if r_base + lane // 4 < kc.rows:
                    cute.autovec_copy(srcB, rB)
                else:
                    rB.fill(0.0)
                rBs[rg].append(rB)
        for rg in cutlass.range_constexpr(kc.rgroups):
            rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(Wp.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
            rC.fill(0.0)
            for j in cutlass.range_constexpr(kc.seg_kb):
                cute.gemm(tm, rC, rAs[j], rBs[rg][j], rC)
            base = ((rg * kc.segs + seg) * WARP + lane) * 4
            part[base + 0] = rC[((0, 0), 0, 0)]
            part[base + 1] = rC[((1, 0), 0, 0)]
            part[base + 2] = rC[((0, 1), 0, 0)]
            part[base + 3] = rC[((1, 1), 0, 0)]
        cute.arch.barrier()
        if seg == 0:                                               # warp 0 combines the segments in order and writes (body_pf)
            for rg in cutlass.range_constexpr(kc.rgroups):
                t00 = Float32(0.0)
                t10 = Float32(0.0)
                t01 = Float32(0.0)
                t11 = Float32(0.0)
                for s in cutlass.range_constexpr(kc.segs):
                    sb = ((rg * kc.segs + s) * WARP + lane) * 4
                    t00 = t00 + part[sb + 0]
                    t10 = t10 + part[sb + 1]
                    t01 = t01 + part[sb + 2]
                    t11 = t11 + part[sb + 3]
                r_base = rg * MMA_ROWS_B
                g0 = r_base + n0
                g1 = r_base + n1
                pk0 = packed_act_index(b, tile * MMA_ROWS_A + m0)
                pk1 = packed_act_index(b, tile * MMA_ROWS_A + m1)
                if g0 < kc.rows:
                    Y[g0 * (kc.batch * kc.fp8_row) + pk0] = t00.to(BFloat16).to(Float32).to(Float8E4M3FN)
                    Y[g0 * (kc.batch * kc.fp8_row) + pk1] = t01.to(BFloat16).to(Float32).to(Float8E4M3FN)
                if g1 < kc.rows:
                    Y[g1 * (kc.batch * kc.fp8_row) + pk0] = t10.to(BFloat16).to(Float32).to(Float8E4M3FN)
                    Y[g1 * (kc.batch * kc.fp8_row) + pk1] = t11.to(BFloat16).to(Float32).to(Float8E4M3FN)
        _rs_pop()

    @cute.jit
    def _iq_role(self, ir: Int32, v: cute.Tensor, kg: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, fp8_max: cute.Tensor,
                 iq8: cute.Tensor, gates: cute.Tensor, flags: cute.Tensor):
        """Index-query role `ir`: NH consecutive index heads of one row (IndexQueryKey.body's query branch per head, with the
        NH heads' loads issued together after one poll of their NH counters; each head's rotation, block amax, scale,
        FP8 store and gate are the body's verbatim)."""
        iqk = self.iqk
        d, _, _ = cute.arch.thread_idx()
        per_row = iqk.heads // self.NH
        m = ir // per_row
        h0 = (ir - m * per_row) * self.NH
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Float32, cute.make_layout((self.NH * 4,)), byte_alignment=16)   # [head][warp] warp maxima
        # everything that does not depend on `v` is issued BEFORE the poll: positions, the rotary pair, the gate weights, FP8_MAX
        p = pos[m].to(Int32)
        j = (d >> 1) if d < iqk.rope else 0
        cosv = cos_sin[p * iqk.rope + j]
        sinv = cos_sin[p * iqk.rope + iqk.rope // 2 + j]
        fmax = fp8_max[0]
        gws = []
        for i in cutlass.range_constexpr(self.NH):
            gws.append(kg[m * iqk.kg_width + iqk.gate_off + h0 + i].to(Float32))
        self._poll_n(flags, Int32(self.H) + h0, self.NH, self.TI)
        _rs_push('q_main')
        xs = []
        others = []
        for i in cutlass.range_constexpr(self.NH):
            idx = m * iqk.v_width + iqk.iq_off + (h0 + i) * 128 + d
            xs.append(v[idx].to(Float32))
            others.append(v[idx ^ 1].to(Float32))
        rots = []
        for i in cutlass.range_constexpr(self.NH):
            x = xs[i]
            other = others[i]
            rot = (x * cosv - other * sinv) if (d & 1) == 0 else (other * sinv + x * cosv)
            rots.append(rot if d < iqk.rope else x)
        # the NH block maxima through ONE barrier (block_amax's arithmetic per head: warp fmax, the 4 warps' maxima, fmax --
        # max is exact and order-free, so the result is block_amax's bit for bit)
        for i in cutlass.range_constexpr(self.NH):
            wm = cute.arch.warp_redux_sync(cute.math.absf(rots[i]), "fmax")
            if lane == 0:
                buf[i * 4 + warp] = wm
        cute.arch.barrier()
        for i in cutlass.range_constexpr(self.NH):
            h = h0 + i
            x = rots[i]
            part = Float32(0.0)
            if lane < 4:
                part = buf[i * 4 + lane]
            amax = cute.arch.warp_redux_sync(part, "fmax")
            amax = amax if amax > Float32(1e-4) else Float32(1e-4)
            scale = amax / fmax
            inv = Float32(1.0) / scale
            if cutlass.const_expr(iqk.dense):
                iq8[(m * iqk.heads + h) * 128 + d] = (x * inv).to(Float8E4M3FN)
            else:
                hg = h // MMA_ROWS_B
                iq8[(m * (iqk.heads // MMA_ROWS_B) + hg) * (MMA_ROWS_B * 128)
                    + packed_act_index(h - hg * MMA_ROWS_B, d)] = (x * inv).to(Float8E4M3FN)
            if d == 0:
                gates[m * iqk.heads + h] = (gws[i] * Float32(iqk.gate_scale)) * scale
        _rs_pop()

    @cute.jit
    def _role2(self, rb: Int32, tid: Int32, v: cute.Tensor, kg: cute.Tensor, lw: cute.Tensor, lb: cute.Tensor, cos_sin: cute.Tensor,
               pos: cute.Tensor, fp8_max: cute.Tensor, iq8: cute.Tensor, gates: cute.Tensor, ix8: cute.Tensor, ixf: cute.Tensor,
               Wkc: cute.Tensor, mq8: cute.Tensor, sel: cute.Tensor, flags: cute.Tensor, tm: cute.TiledMma):
        """Persist-form role `rb`, run by threads 0..127 of a tile block after its own tile: [folded w_kc tiles | NH-head index
        query roles | key rows | rope blocks | forced-selection blocks]."""
        _rs_push('f_role')
        if rb < self.n_kc2:
            self._kc_role(rb, Wkc, v, mq8, flags, tm)
        else:
            rb2 = rb - self.n_kc2
            if rb2 < self.n_iqr:
                self._iq_role(rb2, v, kg, cos_sin, pos, fp8_max, iq8, gates, flags)
            else:
                rb3 = rb2 - self.n_iqr
                if rb3 < self.n_key:                               # the row's index key: IndexQueryKey.body's key branch (kg only)
                    self.iqk.body(rb3 * (self.iqk.heads + 1) + self.iqk.heads, v, kg, lw, lb, cos_sin, pos, fp8_max, iq8, gates, ix8, ixf)
                else:
                    rb4 = rb3 - self.n_key
                    if rb4 < self.n_rope:
                        flat0 = rb4 * 128
                        h0 = (flat0 // self.mla.rope) % self.H
                        self._poll_n(flags, h0, self.HPB, self.TQ)
                        flat = flat0 + tid
                        if flat < self.rope_threads:
                            self.mla.rope_body(flat, v, cos_sin, pos, mq8)
                    else:
                        if cutlass.const_expr(self.forced is not None):
                            i = (rb4 - self.n_rope) * 128 + tid
                            if i < self.forced_threads:
                                self.forced.body(i, pos, sel)
        _rs_pop()
        cute.arch.barrier()                                        # the role's shared buffers are free for the next role

    @cute.jit
    def _done(self, tid: Int32, flags: cute.Tensor):
        """The block has finished its roles: count it on the done counter; the last block resets every counter for the next replay."""
        cute.arch.barrier()                                        # this block's stores and polls are done
        if tid == 0:
            old = cute.arch.atomic_add(flags.iterator + self.NC * FPACK_STRIDE, Int32(1), sem="acq_rel", scope="gpu")
            if old == Int32(self.n_done - 1):
                for c in cutlass.range_constexpr(self.NC + 1):
                    cute.arch.store(flags.iterator + c * FPACK_STRIDE, Int32(0), sem="relaxed", scope="gpu")

    @cute.jit
    def _role(self, rb: Int32, tid: Int32, v: cute.Tensor, kg: cute.Tensor, lw: cute.Tensor, lb: cute.Tensor, cos_sin: cute.Tensor,
              pos: cute.Tensor, fp8_max: cute.Tensor, iq8: cute.Tensor, gates: cute.Tensor, ix8: cute.Tensor, ixf: cute.Tensor,
              Wkc: cute.Tensor, mq8: cute.Tensor, sel: cute.Tensor, flags: cute.Tensor, tm: cute.TiledMma):
        """Role `rb` of the index / kc / mla launch, run by threads 0..127 of this block: [kc tiles | index query + key blocks |
        rope blocks | forced-selection blocks], each polling the arrival counter(s) of the head whose `v` columns it reads."""
        _rs_push('f_role')
        if rb < self.n_kc:
            # a w_kc tile of head `head`: body_pf's flags poll on that head's counter (after its weight hoist and wait)
            head = (rb // self.kc.rgroups) // self.kc.tiles
            fl = cute.make_tensor(flags.iterator + head * FPACK_STRIDE, cute.make_layout((FPACK_STRIDE,)))
            self.kc.body_pf(rb, Wkc, v, mq8, tm, fl, self.TQ)
        else:
            pdl_start()                                            # kg (the index key / gate) comes from the norms launch
            rb2 = rb - self.n_kc
            if rb2 < self.n_iqk:
                local = rb2 % (self.iqk.heads + 1)
                if local < self.iqk.heads:                         # an index query block: its head's idim columns of `v`
                    self._poll(flags, Int32(self.H) + local, self.TI)
                self.iqk.body(rb2, v, kg, lw, lb, cos_sin, pos, fp8_max, iq8, gates, ix8, ixf)
            else:
                rb3 = rb2 - self.n_iqk
                if rb3 < self.n_rope:
                    flat0 = rb3 * 128
                    h0 = (flat0 // self.mla.rope) % self.H
                    for i in cutlass.range_constexpr(self.HPB):
                        self._poll(flags, h0 + i, self.TQ)
                    flat = flat0 + tid
                    if flat < self.rope_threads:
                        self.mla.rope_body(flat, v, cos_sin, pos, mq8)
                else:
                    if cutlass.const_expr(self.forced is not None):
                        i = (rb3 - self.n_rope) * 128 + tid
                        if i < self.forced_threads:
                            self.forced.body(i, pos, sel)
        _rs_pop()
        cute.arch.barrier()                                        # the role's shared buffers are free for the next role
