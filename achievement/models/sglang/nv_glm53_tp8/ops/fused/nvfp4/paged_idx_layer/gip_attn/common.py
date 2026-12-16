"""Shared helpers of the candidate's CuTe-DSL kernels: compilation (TVM-FFI, fake tensors), small device helpers."""
from __future__ import annotations

import os

if not os.environ.get("CUTE_DSL_ARCH"):                    # sm103 (the environment may export it empty)
    os.environ["CUTE_DSL_ARCH"] = "sm_103a"

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

WARP = 32
FP8_MAX = 448.0

LD_DSMEM_B32 = "ld.shared::cluster.b32 {$w0}, [{$r0}];"
LD_DSMEM_V4 = "ld.shared::cluster.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
RED_ADD_U64 = "red.relaxed.gpu.global.add.u64 [{$r0}], {$r1};"
ST_ASYNC_V4 = ("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}}, "
               "[{$r5}];")


def flat(dtype, n=None, align=16):
    """Fake flat contiguous tensor; n=None -> dynamic length."""
    n = cute.sym_int() if n is None else n
    return cute.runtime.make_fake_compact_tensor(dtype, (n,), stride_order=(0,), assumed_align=align)


ARCH = "sm_103a"                                           # sm103; pinned per compile (an earlier cutlass import may
                                                            # have fixed the env manager's arch to an empty string)


def compile_fn(obj, *fakes):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(obj, *fakes, stream, options=f"--enable-tvm-ffi --gpu-arch {ARCH}")


PF_CHUNK = 65536
PF_ASM = "cp.async.bulk.prefetch.L2.global [{$r0}], 65536;"


@cute.jit
def l2_prefetch(base: cute.Tensor, nbytes: cutlass.Constexpr[int], idx: Int32, nidx: Int32):
    """Fire-and-forget L2 prefetch of the nbytes (a multiple of 64 KB) from the start of `base`: this thread
    (index idx of nidx cooperating threads) issues every nidx-th 64 KB chunk."""
    nch = nbytes // PF_CHUNK
    b = base.iterator.toint()
    for c in cutlass.range(idx, nch, nidx):
        cute.arch.inline_ptx(PF_ASM, read_only_args=[b + Int64(c) * Int64(PF_CHUNK)])


@cute.jit
def pdl_wait():
    cute.arch.griddepcontrol_wait()


@cute.jit
def pdl_launch():
    cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def dsmem_ld_f32(local_ptr: cute.Pointer, rank: Int32) -> Float32:
    """One 32-bit word of a cluster peer's shared memory at the same offset as `local_ptr`."""
    a = cute.arch.map_dsmem_ptr(local_ptr, rank).toint()
    w = cute.arch.inline_ptx(LD_DSMEM_B32, write_only_types=[Int32], read_only_args=[a])
    return w.bitcast(Float32)


@cute.jit
def dsmem_ld_v4(local_ptr: cute.Pointer, rank: Int32):
    """Four consecutive 32-bit floats (16-byte aligned) of a cluster peer's shared memory."""
    a = cute.arch.map_dsmem_ptr(local_ptr, rank).toint()
    w0, w1, w2, w3 = cute.arch.inline_ptx(LD_DSMEM_V4, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[a])
    return w0.bitcast(Float32), w1.bitcast(Float32), w2.bitcast(Float32), w3.bitcast(Float32)


@cute.jit
def st_async_v4(local_ptr: cute.Pointer, v0: Float32, v1: Float32, v2: Float32, v3: Float32, local_mbar: cute.Pointer,
                rank: Int32):
    """16 bytes into a cluster peer's shared memory at the offset of `local_ptr` (16-byte aligned), counted by the
    peer's mbarrier at the offset of `local_mbar` (transaction bytes)."""
    a = cute.arch.map_dsmem_ptr(local_ptr, rank).toint()
    b = cute.arch.map_dsmem_ptr(local_mbar, rank).toint()
    cute.arch.inline_ptx(ST_ASYNC_V4, read_only_args=[a, v0.bitcast(Int32), v1.bitcast(Int32), v2.bitcast(Int32),
                                                      v3.bitcast(Int32), b])


@cute.jit
def score_key(x: Float32) -> cutlass.Uint32:
    """Order-preserving uint32 key of a float32 (larger float -> larger key)."""
    U = cutlass.Uint32
    b = x.bitcast(U)
    return (~b) if (b & U(0x80000000)) != U(0) else (b | U(0x80000000))


# ---------------------------------------------------------------------------------------------------------------------
# IEEE-rounded scalar ops as inline PTX: the compiler may neither contract them into FMAs nor approximate them. The DSA
# index query must reproduce the reference's fused_q_indexer_rope_first_quant arithmetic bit for bit (its SASS:
# x' = fma(xr, c, -rn(xi * s)), y' = fma(xi, c, rn(xr * s)); scale = div.rn(max(1e-4, amax), 448); inv = rcp.rn(scale)).
# ---------------------------------------------------------------------------------------------------------------------
@cute.jit
def mul_rn(a: Float32, b: Float32) -> Float32:
    return cute.arch.inline_ptx("mul.rn.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b])


@cute.jit
def fma_rn(a: Float32, b: Float32, c: Float32) -> Float32:
    return cute.arch.inline_ptx("fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};", write_only_types=[Float32],
                                read_only_args=[a, b, c])


@cute.jit
def div_rn(a: Float32, b: Float32) -> Float32:
    return cute.arch.inline_ptx("div.rn.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b])


@cute.jit
def rcp_rn(a: Float32) -> Float32:
    return cute.arch.inline_ptx("rcp.rn.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[a])


@cute.jit
def rope_pair(xr: Float32, xi: Float32, c: Float32, s: Float32):
    """The reference's interleaved RoPE of one (real, imag) pair, rounding for rounding."""
    return fma_rn(xr, c, Float32(0.0) - mul_rn(xi, s)), fma_rn(xi, c, mul_rn(xr, s))


@cute.jit
def fp8_scale(amax: Float32):
    """(scale, 1 / scale) of a row of absolute maximum amax: div.rn(max(1e-4, amax), 448) and its rcp.rn (the
    divisor is a PTX immediate: a constant inline-asm operand does not lower)."""
    m = cute.arch.fmax(amax, Float32(1e-4))
    sc = cute.arch.inline_ptx("div.rn.f32 {$w0}, {$r0}, 0f43E00000;", write_only_types=[Float32], read_only_args=[m])
    return sc, rcp_rn(sc)


CVT_F16_BITS = "{ .reg .b16 h; cvt.rn.f16.f32 h, {$r0}; cvt.u32.u16 {$w0}, h; }"
CVT_F16BITS_F32 = "{ .reg .b16 h; cvt.u16.u32 h, {$r0}; cvt.f32.f16 {$w0}, h; }"
# the reference's cluster-path plan (topk_v2.cuh topk_plan): candidate thresholds and the largest row count above each
PLAN_T = (65536, 98304, 131072, 196608, 262144, 393216)
PLAN_CAP = (30, 48, 60, 80, 112, 128)


@cute.jit
def f16_key12(x: Float32) -> Int32:
    """extract_coarse_bin<12>(x): the top 12 bits of the order-preserving key of fp16(x) (round to nearest)."""
    hb = cute.arch.inline_ptx(CVT_F16_BITS, write_only_types=[Int32], read_only_args=[x]).bitcast(Uint32)
    key = ((~hb) & Uint32(0xFFFF)) if (hb & Uint32(0x8000)) != Uint32(0) else (hb | Uint32(0x8000))
    return (key >> Uint32(4)).bitcast(Int32)


@cute.jit
def _f16_okey_to_f32(okey: Uint32) -> Float32:
    """to_finite_val: the fp32 value of the fp16 whose order-preserving key is okey (finite keys)."""
    ob = okey & Uint32(0xFFFF)
    hb = (ob ^ Uint32(0x8000)) if (ob & Uint32(0x8000)) != Uint32(0) else ((~ob) & Uint32(0xFFFF))
    return cute.arch.inline_ptx(CVT_F16BITS_F32, write_only_types=[Float32], read_only_args=[hb.bitcast(Int32)])


@cute.jit
def _f16_okey_to_f32_sat(okey: Uint32) -> Float32:
    """The slow path's to_val: +/-inf keys as +/-65536, NaN-space keys saturated."""
    v = _f16_okey_to_f32(okey)
    if okey < Uint32(0x03FF):
        v = Float32(-3.4028234663852886e38) * Float32(2.0)          # -inf
    if okey == Uint32(0x03FF):
        v = Float32(-65536.0)
    if okey == Uint32(0xFC00):
        v = Float32(65536.0)
    if okey > Uint32(0xFC00):
        v = Float32(3.4028234663852886e38)
    return v


@cute.jit
def coarse_bin_lower_key(bin_: Int32, bits: Int32) -> Uint32:
    """score_key(coarse_bin_lower_bound<bits>(bin_)): the order-preserving fp32 key of the smallest fp32 value whose
    coarse bin is >= bin_ (bit-exact port; bin_ may be 2^bits: then FLT_MAX)."""
    shift = (Int32(16) - bits).bitcast(Uint32)
    key = bin_.bitcast(Uint32) << shift
    nb = (Int32(1) << bits).bitcast(Uint32)
    lo = Float32(0.0)
    if ((key - Uint32(0x0401)) <= Uint32(0xFBFF - 0x0401)) & (bin_.bitcast(Uint32) < nb):
        lo = Float32(0.5) * (_f16_okey_to_f32(key) + _f16_okey_to_f32(key - Uint32(1)))
    else:
        lo = Float32(0.5) * (_f16_okey_to_f32_sat(key) + _f16_okey_to_f32_sat(key - Uint32(1)))
        if bin_ == Int32(0):
            lo = Float32(-3.4028234663852886e38)
        if bin_.bitcast(Uint32) >= nb:
            lo = Float32(3.4028234663852886e38)
    return score_key(lo)


@cute.jit
def plan_threshold(lens_fn, M: Int32, lane: Int32) -> Int32:
    """topk_plan's cluster_threshold over the M rows' lengths (one warp; lens_fn(r) = row r's length): the smallest
    candidate threshold whose own and every higher candidate's row count stays within its cap, at least 65536."""
    c0 = Int32(0)
    c1 = Int32(0)
    c2 = Int32(0)
    c3 = Int32(0)
    c4 = Int32(0)
    c5 = Int32(0)
    for r in cutlass.range(lane, M, WARP):
        L = lens_fn(r)
        c0 = c0 + (Int32(1) if L > Int32(PLAN_T[0]) else Int32(0))
        c1 = c1 + (Int32(1) if L > Int32(PLAN_T[1]) else Int32(0))
        c2 = c2 + (Int32(1) if L > Int32(PLAN_T[2]) else Int32(0))
        c3 = c3 + (Int32(1) if L > Int32(PLAN_T[3]) else Int32(0))
        c4 = c4 + (Int32(1) if L > Int32(PLAN_T[4]) else Int32(0))
        c5 = c5 + (Int32(1) if L > Int32(PLAN_T[5]) else Int32(0))
    import operator
    cs = [cute.arch.warp_reduction(c, operator.add) for c in (c0, c1, c2, c3, c4, c5)]
    chosen = Int32(PLAN_T[5])
    go = Int32(1)
    for j in cutlass.range_constexpr(5, -1, -1):
        if go != 0:
            if cs[j] > Int32(PLAN_CAP[j]):
                go = Int32(0)
            else:
                chosen = Int32(PLAN_T[j])
    return chosen


@cute.jit
def row_bits(L: Int32, M: Int32, W: Int32, cthr: Int32) -> Int32:
    """The coarse-bin width (10 = cluster path, 12 = register / streaming) the reference's topk_transform_512_v2 uses
    for a row of L keys in a call of M rows over a W-page logits width; cthr = plan_threshold (used when M > 30)."""
    floor = Int32(32768) if M <= Int32(15) else Int32(65536)
    use_cluster = (W * Int32(64) > floor) & (M <= Int32(512))
    lim = floor if M <= Int32(30) else cthr
    return Int32(10) if (use_cluster & (L > lim)) else Int32(12)


@cute.jit
def block_sum(val: Float32, buf: cute.Tensor, warps: cutlass.Constexpr[int]) -> Float32:
    """Sum over the block (every thread gets the result); `buf` >= warps slots, used once per launch."""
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


@cute.jit
def block_max(val: Float32, buf: cute.Tensor, warps: cutlass.Constexpr[int]) -> Float32:
    lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
    wmax = cute.arch.warp_redux_sync(val, "fmax")
    if lane == 0:
        buf[warp] = wmax
    cute.arch.barrier()
    part = Float32(-3.0e38)
    if lane < warps:
        part = buf[lane]
    return cute.arch.warp_redux_sync(part, "fmax")


TOPK_ = 2048


@cute.jit
def req_spans(L: Int32) -> Int32:
    """Score-pass spans (128 keys) of a request whose longest row sees L keys (0: every row selects all of its keys)."""
    return (L + 127) // 128 if L > TOPK_ else Int32(0)


@cute.jit
def ref_chunk(L: Int32) -> Int32:
    """The reference cluster top-k's chunk of a row of L keys (positions per cluster rank): ceil(L / 1024) * 128."""
    return (L + 1023) // 1024 * 128


SPLIT_SPANS = 4096


@cute.jit
def req_split_mask(seq_lens: cute.Tensor, B: Int32, n: cutlass.Constexpr[int], lane: Int32) -> Int32:
    """ONE full warp: the bitmask of the requests b < B (<= 32) split over the ranks: >= SPLIT_SPANS spans, more than
    1/8 of all requests' spans, and all n rows on one reference chunk grid (chunk(seq + 1) == chunk(seq + n)). A
    function of the live seq_lens only, so every rank (and every kernel) derives the same set."""
    ns = Int32(0)
    grid = Int32(0)
    if lane < B:
        sq = seq_lens[lane]
        ns = req_spans(sq + n)
        if ref_chunk(sq + 1) == ref_chunk(sq + n):
            grid = Int32(1)
    tot = cute.arch.warp_redux_sync(ns, "add")
    ok = (lane < B) & (ns >= Int32(SPLIT_SPANS)) & (ns * 8 > tot) & (grid != Int32(0))
    return cute.arch.vote_ballot_sync(ok).to(Int32)


@cute.jit
def split_span_range(sq: Int32, n: cutlass.Constexpr[int], rank: Int32):
    """(first span, span count) of split request with seq_lens sq that `rank` scores / collects: cluster chunk `rank`
    of its rows (chunk / 128 spans, clipped to the request's spans)."""
    cs = ref_chunk(sq + 1) // 128
    ns = req_spans(sq + n)
    s0 = rank * cs
    s1 = s0 + cs
    s0 = s0 if s0 < ns else ns
    s1 = s1 if s1 < ns else ns
    return s0, s1 - s0


@cute.jit
def req_owner_mask(seq_lens: cute.Tensor, B: Int32, n: cutlass.Constexpr[int], rank: cutlass.Constexpr[int],
                   lane: Int32, excl=0) -> Int32:
    """ONE full warp: the bitmask of the requests b < B (<= 32) owned by `rank`. Longest-processing-time-first over the
    8 ranks: requests by descending score spans (ties: lower index first), each to the least-loaded rank (ties: lower
    rank). A function of the live seq_lens only, so every rank (and every kernel) derives the same assignment. excl:
    requests owned by nobody (split ones: weight 0 here, so the others' assignment is as without them)."""
    ex = Int32(excl)
    w = Int32(0)
    if (lane < B) & (((ex >> lane) & 1) == 0):
        w = req_spans(seq_lens[lane] + n)
    pos = Int32(0)
    for j in cutlass.range_constexpr(WARP):
        wj = cute.arch.shuffle_sync(w, j)
        if (Int32(j) < B) & ((wj > w) | ((wj == w) & (Int32(j) < lane))):
            pos = pos + 1
    load = Int32(0)                                     # lane q < 8: rank q's spans so far
    own = Int32(-1)
    for i in cutlass.range(B, unroll=1):
        sm = cute.arch.vote_ballot_sync((pos == i) & (lane < B))
        src = Int32(31) - cute.arch.clz(sm).to(Int32)
        wi = cute.arch.shuffle_sync(w, src)
        key = Int32(0x7FFFFFFF)
        if lane < 8:
            key = (load << 3) | lane
        q = cute.arch.warp_redux_sync(key, "min") & 7
        if lane == q:
            load = load + wi
        if lane == src:
            own = q
    return cute.arch.vote_ballot_sync(own == Int32(rank)).to(Int32) & ~ex


class PlanRole:

    def __init__(self, n: int, part_rank: int, split: bool):
        self.n, self.part_rank, self.split = int(n), int(part_rank), bool(split)

    @cute.jit
    def run(self, seq_lens: cute.Tensor, plan: cute.Tensor, M: Int32, lane: Int32):
        n = self.n
        sp = Int32(0)
        if cutlass.const_expr(self.split):
            sp = req_split_mask(seq_lens, M // n, n, lane)
        own = Int32(-1)
        if cutlass.const_expr(self.part_rank >= 0):
            own = req_owner_mask(seq_lens, M // n, n, self.part_rank, lane, sp)
        cthr = plan_threshold(lambda rr: seq_lens[rr // n] + (rr - (rr // n) * n) + 1, M, lane)
        if lane == 0:
            plan[0] = own
            plan[1] = cthr
            plan[2] = sp
