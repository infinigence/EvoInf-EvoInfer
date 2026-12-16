"""Shared helpers of the candidate's CuTe-DSL kernels: compilation (TVM-FFI, fake tensors), small device helpers."""
from __future__ import annotations

import os

if not os.environ.get("CUTE_DSL_ARCH"):                    # sm103 (the environment may export it empty)
    os.environ["CUTE_DSL_ARCH"] = "sm_103a"

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint16, Uint32

WARP = 32
FP8_MAX = 448.0

LD_DSMEM_B32 = "ld.shared::cluster.b32 {$w0}, [{$r0}];"
LD_DSMEM_V4 = "ld.shared::cluster.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
RED_ADD_U64 = "red.relaxed.gpu.global.add.u64 [{$r0}], {$r1};"
LD_V4F_GPU = "ld.relaxed.gpu.global.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
BULK_G2S = ("{ .reg .u64 g; cvta.to.global.u64 g, {$r1}; "
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [g], {$r2}, [{$r3}]; }")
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
def l2_prefetch_ktiles(base: cute.Tensor, NT: cutlass.Constexpr[int], KB: cutlass.Constexpr[int],
                       KS: cutlass.Constexpr[int], NCH: cutlass.Constexpr[int], idx: Int32, nidx: Int32):
    """Fire-and-forget L2 prefetch of the leading NCH 64 KB chunks (4 k-blocks of 16 KB) of every split-K CTA's k-range
    of a tile_weights(tm=128) weight [NT tiles][KB k-blocks][128 x 64 BF16]: CTA (tile t, rank ks) reads k-blocks
    [ks KB / KS, (ks + 1) KB / KS) in order, so every CTA of the GEMM finds its first NCH x 64 KB in L2 (prefetching the
    first bytes of the tensor instead would only speed up the first tiles' CTAs). This thread (index idx of nidx
    cooperating threads) issues every nidx-th chunk."""
    b = base.iterator.toint()
    for c in cutlass.range(idx, NT * KS * NCH, nidx):
        tk = c // NCH
        j = c - tk * NCH
        t = tk // KS
        ks = tk - t * KS
        kb = (ks * KB) // KS + 4 * j
        cute.arch.inline_ptx(PF_ASM, read_only_args=[b + Int64(t * KB + kb) * Int64(16384)])


PF_ASM_ROW = "cp.async.bulk.prefetch.L2.global [{$r0}], 512;"


@cute.jit
def l2_prefetch_ktiles_rm(base: cute.Tensor, NT: cutlass.Constexpr[int], KB: cutlass.Constexpr[int],
                          KS: cutlass.Constexpr[int], NCH: cutlass.Constexpr[int], idx: Int32, nidx: Int32):
    """l2_prefetch_ktiles for a row-major [NT x 128, KB x 64] weight (fixmem: GLM53_WEIGHT_LAYOUT=native): the same
    bytes -- every split-K CTA's leading NCH x 4 k-blocks -- as 128 rows x 512 bytes per chunk."""
    b = base.iterator.toint()
    for c in cutlass.range(idx, NT * KS * NCH * 128, nidx):
        tkj = c // 128
        r = c - tkj * 128
        tk = tkj // NCH
        j = tkj - tk * NCH
        t = tk // KS
        ks = tk - t * KS
        kb = (ks * KB) // KS + 4 * j
        cute.arch.inline_ptx(PF_ASM_ROW, read_only_args=[b + (Int64(t * 128 + r) * Int64(KB * 64) + Int64(kb * 64)) * Int64(2)])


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
def ld_v4_gpu(addr: Int64):
    """Four consecutive floats of global memory (16-byte aligned), coherent at GPU scope (another CTA's writes,
    ordered by an acquire)."""
    return cute.arch.inline_ptx(LD_V4F_GPU, write_only_types=[Float32, Float32, Float32, Float32], read_only_args=[addr])


@cute.jit
def bulk_g2s(dst: Int32, src: Int64, nbytes: Int32, mbar: Int32):
    """cp.async.bulk of nbytes (a multiple of 16) global -> shared, completing on the mbarrier at mbar."""
    cute.arch.inline_ptx(BULK_G2S, read_only_args=[dst, src, nbytes, mbar])


@cute.jit
def score_key(x: Float32) -> cutlass.Uint32:
    """Order-preserving uint32 key of a float32 (larger float -> larger key)."""
    U = cutlass.Uint32
    b = x.bitcast(U)
    return (~b) if (b & U(0x80000000)) != U(0) else (b | U(0x80000000))


@cute.jit
def expand_score_key(x: Uint16) -> Int32:
    """Reconstruct the order-preserving 32-bit key from its stored high half.

    The score pass stores only the high 16 bits to halve the global key stream.  The
    level-0 histogram (bits 31..20) is unchanged; the omitted low bits are treated
    as ties by the exact-selection finish.
    """
    return (x.to(Uint32) << Uint32(16)).bitcast(Int32)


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


CVT_E4M3X4 = ("{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0}; "
              "cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2}; mov.b32 {$w0}, {lo, hi}; }")


@cute.jit
def e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32) -> Int32:
    """Four floats -> four E4M3 bytes (a in the low byte), round-to-nearest, saturating: the same values as four
    .to(Float8E4M3FN) conversions in two packed instructions (the element-wise form compiles to one F2FP + mask +
    two byte permutes per value)."""
    return cute.arch.inline_ptx(CVT_E4M3X4, write_only_types=[Int32], read_only_args=[a, b, c, d])


MUL_RN = "mul.rn.f32 {$w0}, {$r0}, {$r1};"
FMA_RN = "fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};"


@cute.jit
def fmul_rn(a: Float32, b: Float32) -> Float32:
    """a * b rounded (never contracted into an FMA by the compiler)."""
    return cute.arch.inline_ptx(MUL_RN, write_only_types=[Float32], read_only_args=[a, b])


@cute.jit
def ffma_rn(a: Float32, b: Float32, c: Float32) -> Float32:
    """fma(a, b, c), one rounding."""
    return cute.arch.inline_ptx(FMA_RN, write_only_types=[Float32], read_only_args=[a, b, c])


@cute.jit
def rope_pair(xr: Float32, xi: Float32, c: Float32, s: Float32):
    """(xr c - xi s, xr s + xi c) with nvcc's contraction of SGLang's rope (the JIT kernels' SASS):
    fma(xr, c, -(xi s)), fma(xi, c, xr s) -- bitwise the baseline's rotated values."""
    return ffma_rn(xr, c, -fmul_rn(xi, s)), ffma_rn(xi, c, fmul_rn(xr, s))
