"""Inline-PTX building blocks shared by every kernel of the candidate (CuTe-DSL `@cute.jit` helpers).

Addresses are plain integers: a generic 64-bit global address (Int64) or a 32-bit shared-window address
(`smem_ptr.toint()`). Every helper is a thin wrapper over one PTX instruction (or a fixed short sequence), so
the device code reads like the PTX it emits.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

I4 = [Int32] * 4

# ----------------------------------------------------------------------------- global loads / stores
@cute.jit
def ld_v4(a: Int64):
    """16-byte global load through L1 (read-only data)."""
    return cute.arch.inline_ptx("ld.global.nc.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                write_only_types=I4, read_only_args=[a])


@cute.jit
def ld_v4_cg(a: Int64):
    """16-byte global load, L2 only (data another grid of this step wrote)."""
    return cute.arch.inline_ptx("ld.global.cg.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                write_only_types=I4, read_only_args=[a])


@cute.jit
def ld_v4_sys(a: Int64):
    """16-byte relaxed system-scope load (polling memory written by peer GPUs)."""
    return cute.arch.inline_ptx("ld.relaxed.sys.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                write_only_types=I4, read_only_args=[a])


@cute.jit
def ld_b32(a: Int64) -> Int32:
    return cute.arch.inline_ptx("ld.global.b32 {$w0}, [{$r0}];", write_only_types=[Int32], read_only_args=[a])


@cute.jit
def ld_b32_cg(a: Int64) -> Int32:
    return cute.arch.inline_ptx("ld.global.cg.b32 {$w0}, [{$r0}];", write_only_types=[Int32], read_only_args=[a])


@cute.jit
def ld_acquire_gpu(a: Int64) -> Int32:
    return cute.arch.inline_ptx("ld.acquire.gpu.global.b32 {$w0}, [{$r0}];", write_only_types=[Int32], read_only_args=[a])


@cute.jit
def ld_relaxed_gpu(a: Int64) -> Int32:
    return cute.arch.inline_ptx("ld.relaxed.gpu.global.b32 {$w0}, [{$r0}];", write_only_types=[Int32], read_only_args=[a])


@cute.jit
def ld_f32(a: Int64) -> Float32:
    return cute.arch.inline_ptx("ld.global.f32 {$w0}, [{$r0}];", write_only_types=[Float32], read_only_args=[a])


@cute.jit
def ld_relaxed_gpu_f32(a: Int64) -> Float32:
    return cute.arch.inline_ptx("ld.relaxed.gpu.global.f32 {$w0}, [{$r0}];", write_only_types=[Float32],
                                read_only_args=[a])


@cute.jit
def st_f32_relaxed_gpu(a: Int64, v: Float32):
    cute.arch.inline_ptx("st.relaxed.gpu.global.f32 [{$r0}], {$r1};", read_only_args=[a, v])


@cute.jit
def ld_f32_cg(a: Int64) -> Float32:
    return cute.arch.inline_ptx("ld.global.cg.f32 {$w0}, [{$r0}];", write_only_types=[Float32], read_only_args=[a])


@cute.jit
def st_v4(a: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32):
    cute.arch.inline_ptx("st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", read_only_args=[a, w0, w1, w2, w3])


@cute.jit
def st_v4_sys(a: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32):
    cute.arch.inline_ptx("st.relaxed.sys.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                         read_only_args=[a, w0, w1, w2, w3])


@cute.jit
def st_b32(a: Int64, v: Int32):
    cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};", read_only_args=[a, v])


@cute.jit
def st_f32(a: Int64, v: Float32):
    cute.arch.inline_ptx("st.global.f32 [{$r0}], {$r1};", read_only_args=[a, v])


@cute.jit
def st_b16(a: Int64, v: Int32):
    cute.arch.inline_ptx("{ .reg .b16 h; cvt.u16.u32 h, {$r1}; st.global.b16 [{$r0}], h; }", read_only_args=[a, v])


@cute.jit
def st_b8(a: Int64, v: Int32):
    cute.arch.inline_ptx("{ .reg .b16 h; cvt.u16.u32 h, {$r1}; st.global.b8 [{$r0}], h; }", read_only_args=[a, v])


@cute.jit
def st_release_gpu(a: Int64, v: Int32):
    cute.arch.inline_ptx("st.release.gpu.global.b32 [{$r0}], {$r1};", read_only_args=[a, v])


@cute.jit
def red_add_f32(a: Int64, v: Float32):
    cute.arch.inline_ptx("red.relaxed.gpu.global.add.f32 [{$r0}], {$r1};", read_only_args=[a, v])


@cute.jit
def red_add_v4_f32(a: Int64, v0: Float32, v1: Float32, v2: Float32, v3: Float32):
    cute.arch.inline_ptx("red.relaxed.gpu.global.add.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                         read_only_args=[a, v0, v1, v2, v3])


@cute.jit
def red_add_v2_f32(a: Int64, v0: Float32, v1: Float32):
    cute.arch.inline_ptx("red.relaxed.gpu.global.add.v2.f32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[a, v0, v1])


@cute.jit
def atom_add_gpu(a: Int64, v: Int32) -> Int32:
    return cute.arch.inline_ptx("atom.acq_rel.gpu.global.add.s32 {$w0}, [{$r0}], {$r1};",
                                write_only_types=[Int32], read_only_args=[a, v])


@cute.jit
def red_add_release_gpu(a: Int64, v: Int32):
    cute.arch.inline_ptx("red.release.gpu.global.add.s32 [{$r0}], {$r1};", read_only_args=[a, v])


@cute.jit
def prefetch_l2(a: Int64):
    cute.arch.inline_ptx("prefetch.global.L2 [{$r0}];", read_only_args=[a])


@cute.jit
def bulk_prefetch_l2(a: Int64, nbytes: Int32):
    """cp.async.bulk.prefetch.L2: pull `nbytes` (multiple of 16, <= 64 KB: larger requests are dropped) of global
    memory into L2, no destination."""
    cute.arch.inline_ptx("{ .reg .u64 g; .reg .u32 n; cvta.to.global.u64 g, {$r0}; mov.u32 n, {$r1}; "
                         "cp.async.bulk.prefetch.L2.global [g], n; }", read_only_args=[a, nbytes])


PF_PIECE = 65536


@cute.jit
def prefetch_share(base: Int64, nbytes: Int64, part: Int32, nparts: Int32):
    """Issue the L2 prefetches of share `part` of `nparts` of [base, base + nbytes): 64 KB pieces part,
    part + nparts, ... (one thread). nbytes is a multiple of 16."""
    npc = Int32((nbytes + Int64(PF_PIECE - 1)) // Int64(PF_PIECE))
    for i in cutlass.range(part, npc, nparts, unroll=1):
        off = Int64(i) * Int64(PF_PIECE)
        rem = nbytes - off
        sz = Int32(PF_PIECE) if rem >= Int64(PF_PIECE) else Int32(rem)
        bulk_prefetch_l2(base + off, sz)


# ----------------------------------------------------------------------------- multicast (NVLS)
@cute.jit
def mc_st_v4(a: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32):
    """multimem.st of 16 bytes: the same bytes land at this offset on every GPU of the multicast group."""
    cute.arch.inline_ptx("multimem.st.relaxed.sys.global.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                         read_only_args=[a, w0, w1, w2, w3])


# ----------------------------------------------------------------------------- fences
@cute.jit
def fence_acq_rel_gpu():
    cute.arch.inline_ptx("fence.acq_rel.gpu;")


@cute.jit
def fence_acq_rel_sys():
    cute.arch.inline_ptx("fence.acq_rel.sys;")


@cute.jit
def fence_proxy_async():
    """Order generic-proxy shared-memory accesses before async-proxy (bulk copy / TMA) ones."""
    cute.arch.inline_ptx("fence.proxy.async.shared::cta;")


@cute.jit
def nanosleep(ns: Int32):
    cute.arch.inline_ptx("nanosleep.u32 {$r0};", read_only_args=[ns])


# ----------------------------------------------------------------------------- shared memory
@cute.jit
def lds_v4(a: Int32):
    return cute.arch.inline_ptx("ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                write_only_types=I4, read_only_args=[a])


@cute.jit
def lds_v2(a: Int32):
    return cute.arch.inline_ptx("ld.shared.v2.b32 {{$w0}, {$w1}}, [{$r0}];", write_only_types=[Int32] * 2, read_only_args=[a])


@cute.jit
def lds_b32(a: Int32) -> Int32:
    return cute.arch.inline_ptx("ld.shared.b32 {$w0}, [{$r0}];", write_only_types=[Int32], read_only_args=[a])


@cute.jit
def lds_f32(a: Int32) -> Float32:
    return cute.arch.inline_ptx("ld.shared.f32 {$w0}, [{$r0}];", write_only_types=[Float32], read_only_args=[a])


@cute.jit
def sts_v4(a: Int32, w0: Int32, w1: Int32, w2: Int32, w3: Int32):
    cute.arch.inline_ptx("st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", read_only_args=[a, w0, w1, w2, w3])


@cute.jit
def sts_v2(a: Int32, w0: Int32, w1: Int32):
    cute.arch.inline_ptx("st.shared.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[a, w0, w1])


@cute.jit
def sts_b32(a: Int32, v: Int32):
    cute.arch.inline_ptx("st.shared.b32 [{$r0}], {$r1};", read_only_args=[a, v])


@cute.jit
def sts_f32(a: Int32, v: Float32):
    cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};", read_only_args=[a, v])


@cute.jit
def sts_v4_f32(a: Int32, v0: Float32, v1: Float32, v2: Float32, v3: Float32):
    cute.arch.inline_ptx("st.shared.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", read_only_args=[a, v0, v1, v2, v3])


@cute.jit
def lds_v2_f32(a: Int32):
    return cute.arch.inline_ptx("ld.shared.v2.f32 {{$w0}, {$w1}}, [{$r0}];", write_only_types=[Float32] * 2,
                                read_only_args=[a])


@cute.jit
def lds_v4_f32(a: Int32):
    return cute.arch.inline_ptx("ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                write_only_types=[Float32] * 4, read_only_args=[a])


# ----------------------------------------------------------------------------- mbarrier + bulk copy
@cute.jit
def mbar_init(bar: Int32, count: Int32):
    cute.arch.inline_ptx("mbarrier.init.shared::cta.b64 [{$r0}], {$r1};", read_only_args=[bar, count])


@cute.jit
def mbar_init_fence():
    cute.arch.inline_ptx("fence.mbarrier_init.release.cluster;")


@cute.jit
def mbar_arrive_expect_tx(bar: Int32, nbytes: Int32):
    cute.arch.inline_ptx("mbarrier.arrive.expect_tx.shared::cta.b64 _, [{$r0}], {$r1};", read_only_args=[bar, nbytes])


@cute.jit
def mbar_arrive(bar: Int32):
    cute.arch.inline_ptx("mbarrier.arrive.shared::cta.b64 _, [{$r0}];", read_only_args=[bar])


@cute.jit
def mbar_wait(bar: Int32, phase: Int32):
    """Wait until the mbarrier phase with parity `phase` has completed. The suspend-time hint lets the hardware park
    the warp until the phase flips instead of re-issuing try_wait (spinning warps starve the shared-memory pipe the
    producer's bulk copies and barrier arrives go through)."""
    cute.arch.inline_ptx(
        "{ .reg .pred p; LAB_WAIT: mbarrier.try_wait.parity.shared::cta.b64 p, [{$r0}], {$r1}, 1000000; "
        "@!p bra LAB_WAIT; }",
        read_only_args=[bar, phase])


@cute.jit
def bulk_g2s(dst: Int32, src: Int64, nbytes: Int32, bar: Int32):
    """cp.async.bulk global -> shared (1-D TMA): `nbytes` (multiple of 16, 16-aligned) completing on `bar`."""
    cute.arch.inline_ptx(
        "{ .reg .u64 g; cvta.to.global.u64 g, {$r1}; "
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [g], {$r2}, [{$r3}]; }",
        read_only_args=[dst, src, nbytes, bar])


@cute.jit
def bulk_g2s_hint(dst: Int32, src: Int64, nbytes: Int32, bar: Int32, policy: Int64):
    cute.arch.inline_ptx(
        "{ .reg .u64 g; cvta.to.global.u64 g, {$r1}; "
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [{$r0}], [g], {$r2}, [{$r3}], {$r4}; }",
        read_only_args=[dst, src, nbytes, bar, policy])


@cute.jit
def evict_first_policy() -> Int64:
    return cute.arch.inline_ptx("createpolicy.fractional.L2::evict_first.b64 {$w0}, 1.0;", write_only_types=[Int64])


# ----------------------------------------------------------------------------- tensor core (warp-level)
@cute.jit
def mma_bf16(a0: Int32, a1: Int32, a2: Int32, a3: Int32, b0: Int32, b1: Int32,
             c0: Float32, c1: Float32, c2: Float32, c3: Float32):
    """mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32: D = A (16x16) * B (16x8) + C."""
    return cute.arch.inline_ptx(
        "{ .reg .f32 c<4>; mov.f32 c0, {$r6}; mov.f32 c1, {$r7}; mov.f32 c2, {$r8}; mov.f32 c3, {$r9}; "
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, "
        "{{$r0}, {$r1}, {$r2}, {$r3}}, {{$r4}, {$r5}}, {c0, c1, c2, c3}; }",
        write_only_types=[Float32] * 4, read_only_args=[a0, a1, a2, a3, b0, b1, c0, c1, c2, c3])


@cute.jit
def mma_e4m3(a0: Int32, a1: Int32, a2: Int32, a3: Int32, b0: Int32, b1: Int32,
             c0: Float32, c1: Float32, c2: Float32, c3: Float32):
    """mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32: D = A (16x32 FP8) * B (32x8 FP8) + C."""
    return cute.arch.inline_ptx(
        "{ .reg .f32 c<4>; mov.f32 c0, {$r6}; mov.f32 c1, {$r7}; mov.f32 c2, {$r8}; mov.f32 c3, {$r9}; "
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, "
        "{{$r0}, {$r1}, {$r2}, {$r3}}, {{$r4}, {$r5}}, {c0, c1, c2, c3}; }",
        write_only_types=[Float32] * 4, read_only_args=[a0, a1, a2, a3, b0, b1, c0, c1, c2, c3])


# ----------------------------------------------------------------------------- conversions
@cute.jit
def bf16x2_lo(w: Int32) -> Float32:
    return (w << 16).bitcast(Float32)


@cute.jit
def bf16x2_hi(w: Int32) -> Float32:
    return (w & -65536).bitcast(Float32)


@cute.jit
def pack_bf16x2(lo: Float32, hi: Float32) -> Int32:
    """Round-to-nearest-even of two FP32 to one bf16x2 word (lo in the low half)."""
    return cute.arch.inline_ptx("{ .reg .f32 l, h; mov.f32 l, {$r0}; mov.f32 h, {$r1}; cvt.rn.bf16x2.f32 {$w0}, h, l; }",
                                write_only_types=[Int32], read_only_args=[lo, hi])


@cute.jit
def pack_bf16x2_sat(lo: Float32, hi: Float32) -> Int32:
    """pack_bf16x2 with satfinite (overflow -> the largest finite bf16, as F2FP.SATFINITE)."""
    return cute.arch.inline_ptx("{ .reg .f32 l, h; mov.f32 l, {$r0}; mov.f32 h, {$r1}; "
                                "cvt.rn.satfinite.bf16x2.f32 {$w0}, h, l; }",
                                write_only_types=[Int32], read_only_args=[lo, hi])


@cute.jit
def round_bf16(x: Float32) -> Float32:
    """x rounded to BF16 (RNE), returned as FP32."""
    w = cute.arch.inline_ptx("{ .reg .f32 l; mov.f32 l, {$r0}; cvt.rn.bf16x2.f32 {$w0}, l, l; }", write_only_types=[Int32],
                             read_only_args=[x])
    return (w << 16).bitcast(Float32)


@cute.jit
def pack_e4m3x4(x0: Float32, x1: Float32, x2: Float32, x3: Float32) -> Int32:
    """Four FP32 -> four saturating RNE E4M3 bytes (x0 in the lowest byte)."""
    return cute.arch.inline_ptx(
        "{ .reg .b16 lo, hi; .reg .f32 x<4>; mov.f32 x0, {$r0}; mov.f32 x1, {$r1}; mov.f32 x2, {$r2}; mov.f32 x3, {$r3}; "
        "cvt.rn.satfinite.e4m3x2.f32 lo, x1, x0; cvt.rn.satfinite.e4m3x2.f32 hi, x3, x2; mov.b32 {$w0}, {lo, hi}; }",
        write_only_types=[Int32], read_only_args=[x0, x1, x2, x3])


@cute.jit
def e4m3x4_to_f32(w: Int32):
    """Four E4M3 bytes -> four FP32 (byte 0 first)."""
    h0, h1, h2, h3 = cute.arch.inline_ptx(
        "{ .reg .b16 lo, hi; .reg .b32 a, b; mov.b32 {lo, hi}, {$r0}; "
        "cvt.rn.f16x2.e4m3x2 a, lo; cvt.rn.f16x2.e4m3x2 b, hi; "
        "{ .reg .f16 f0, f1, f2, f3; mov.b32 {f0, f1}, a; mov.b32 {f2, f3}, b; "
        "cvt.f32.f16 {$w0}, f0; cvt.f32.f16 {$w1}, f1; cvt.f32.f16 {$w2}, f2; cvt.f32.f16 {$w3}, f3; } }",
        write_only_types=[Float32] * 4, read_only_args=[w])
    return h0, h1, h2, h3


@cute.jit
def no_neg_zero_bf16x2(w: Int32) -> Int32:
    """Replace a -0.0 half (0x8000) by +0.0 so the word can never carry the lamport sentinel."""
    lo = w & 0xFFFF
    hi = w & -65536
    lo = 0 if lo == 0x8000 else lo
    hi = 0 if hi == -2147483648 else hi
    return hi | lo


@cute.jit
def has_neg_zero_bf16x2(w: Int32) -> Int32:
    return (1 if (w & 0xFFFF) == 0x8000 else 0) | (1 if (w & -65536) == -2147483648 else 0)


SENTINEL_W = -2147450880          # 0x80008000: two BF16 -0.0 halves


# ----------------------------------------------------------------------------- warp helpers
@cute.jit
def shfl_xor_f32(v: Float32, mask: Int32) -> Float32:
    return cute.arch.inline_ptx("shfl.sync.bfly.b32 {$w0}, {$r0}, {$r1}, 31, -1;", write_only_types=[Float32],
                                read_only_args=[v, mask])


@cute.jit
def shfl_xor_i32(v: Int32, mask: Int32) -> Int32:
    return cute.arch.inline_ptx("shfl.sync.bfly.b32 {$w0}, {$r0}, {$r1}, 31, -1;", write_only_types=[Int32],
                                read_only_args=[v, mask])


@cute.jit
def shfl_idx_i32(v: Int32, src: Int32) -> Int32:
    return cute.arch.inline_ptx("shfl.sync.idx.b32 {$w0}, {$r0}, {$r1}, 31, -1;", write_only_types=[Int32],
                                read_only_args=[v, src])


@cute.jit
def shfl_idx_f32(v: Float32, src: Int32) -> Float32:
    return cute.arch.inline_ptx("shfl.sync.idx.b32 {$w0}, {$r0}, {$r1}, 31, -1;", write_only_types=[Float32],
                                read_only_args=[v, src])


@cute.jit
def warp_sum(v: Float32) -> Float32:
    for m in cutlass.range_constexpr(5):
        v = v + shfl_xor_f32(v, Int32(16 >> m))
    return v


@cute.jit
def warp_max(v: Float32) -> Float32:
    for m in cutlass.range_constexpr(5):
        v = cute.arch.fmax(v, shfl_xor_f32(v, Int32(16 >> m)))
    return v


@cute.jit
def smem_addr(ptr) -> Int32:
    return ptr.toint()


@cute.jit
def globaltimer() -> Int64:
    return cute.arch.globaltimer()


@cute.jit
def stamp(dbg: Int64, idx: Int32):
    """Debug: dbg[idx] = %globaltimer (ns)."""
    cute.arch.inline_ptx("{ .reg .u64 a; mov.u64 a, {$r0}; st.global.u64 [a], {$r1}; }",
                         read_only_args=[dbg + Int64(idx) * 8, globaltimer()])


# ----------------------------------------------------------------------------- more scalar helpers
@cute.jit
def ld_b64(a: Int64) -> Int64:
    return cute.arch.inline_ptx("ld.global.b64 {$w0}, [{$r0}];", write_only_types=[Int64], read_only_args=[a])


@cute.jit
def ld_b32_nc(a: Int64) -> Int32:
    return cute.arch.inline_ptx("ld.global.nc.b32 {$w0}, [{$r0}];", write_only_types=[Int32], read_only_args=[a])


@cute.jit
def ld_f32_nc(a: Int64) -> Float32:
    return cute.arch.inline_ptx("ld.global.nc.f32 {$w0}, [{$r0}];", write_only_types=[Float32], read_only_args=[a])


@cute.jit
def ld_u16_cg(a: Int64) -> Int32:
    """Zero-extended 16-bit global load, L2 only."""
    return cute.arch.inline_ptx("{ .reg .b16 h; ld.global.cg.b16 h, [{$r0}]; cvt.u32.u16 {$w0}, h; }",
                                write_only_types=[Int32], read_only_args=[a])


@cute.jit
def ld_b16(a: Int64) -> Int32:
    """Zero-extended 16-bit global load."""
    return cute.arch.inline_ptx("{ .reg .b16 h; ld.global.b16 h, [{$r0}]; cvt.u32.u16 {$w0}, h; }",
                                write_only_types=[Int32], read_only_args=[a])


@cute.jit
def ld_v2(a: Int64):
    return cute.arch.inline_ptx("ld.global.v2.b32 {{$w0}, {$w1}}, [{$r0}];", write_only_types=[Int32] * 2,
                                read_only_args=[a])


@cute.jit
def ld_v2_cg(a: Int64):
    return cute.arch.inline_ptx("ld.global.cg.v2.b32 {{$w0}, {$w1}}, [{$r0}];", write_only_types=[Int32] * 2,
                                read_only_args=[a])


@cute.jit
def ld_v4_f32_cg(a: Int64):
    return cute.arch.inline_ptx("ld.global.cg.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                write_only_types=[Float32] * 4, read_only_args=[a])


@cute.jit
def st_v2(a: Int64, w0: Int32, w1: Int32):
    cute.arch.inline_ptx("st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[a, w0, w1])


@cute.jit
def st_v4_f32(a: Int64, v0: Float32, v1: Float32, v2: Float32, v3: Float32):
    cute.arch.inline_ptx("st.global.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", read_only_args=[a, v0, v1, v2, v3])


@cute.jit
def st_v2_f32(a: Int64, v0: Float32, v1: Float32):
    cute.arch.inline_ptx("st.global.v2.f32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[a, v0, v1])


@cute.jit
def div_rn(a: Float32, b: Float32) -> Float32:
    """IEEE round-to-nearest division: the DSL lowers `/` to div.rn.f32 (no fast-math reciprocal)."""
    return a / b


@cute.jit
def ex2(x: Float32) -> Float32:
    return cute.arch.inline_ptx("ex2.approx.ftz.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x])


@cute.jit
def tanh_f32(x: Float32) -> Float32:
    return cute.math.tanh(x)


@cute.jit
def fmax(a: Float32, b: Float32) -> Float32:
    return cute.arch.fmax(a, b)


@cute.jit
def relu(a: Float32) -> Float32:
    return cute.arch.fmax(a, Float32(0.0))


@cute.jit
def f32_to_e4m3(x: Float32) -> Int32:
    """One FP32 -> saturating RNE E4M3 byte (in the low 8 bits)."""
    return cute.arch.inline_ptx(
        "{ .reg .b16 h; .reg .f32 x; mov.f32 x, {$r0}; cvt.rn.satfinite.e4m3x2.f32 h, x, x; cvt.u32.u16 {$w0}, h; "
        "and.b32 {$w0}, {$w0}, 255; }",
        write_only_types=[Int32], read_only_args=[x])


@cute.jit
def e4m3x2_to_f16x2(w: Int32) -> Int32:
    """Low 16 bits of w = two E4M3 bytes (lo byte -> low half) -> f16x2 (exact)."""
    return cute.arch.inline_ptx("{ .reg .b16 h; cvt.u16.u32 h, {$r0}; cvt.rn.f16x2.e4m3x2 {$w0}, h; }",
                                write_only_types=[Int32], read_only_args=[w])


@cute.jit
def e4m3x4_to_f16x2x2(w: Int32):
    """Four E4M3 bytes -> two f16x2 (bytes 0, 1 -> the first; bytes 2, 3 -> the second; exact)."""
    return cute.arch.inline_ptx("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, {$r0}; cvt.rn.f16x2.e4m3x2 {$w0}, lo; "
                                "cvt.rn.f16x2.e4m3x2 {$w1}, hi; }",
                                write_only_types=[Int32, Int32], read_only_args=[w])


@cute.jit
def ldmatrix_x4(a: Int32):
    """ldmatrix.m8n8.x4.b16: lane i supplies the shared row address of matrix i // 8, row i % 8."""
    return cute.arch.inline_ptx("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                write_only_types=[Int32] * 4, read_only_args=[a])


@cute.jit
def ldmatrix_x4_trans(a: Int32):
    """ldmatrix.m8n8.x4.trans.b16 (each 8x8 matrix delivered transposed)."""
    return cute.arch.inline_ptx(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Int32] * 4, read_only_args=[a])


@cute.jit
def pack_f16x2(lo: Float32, hi: Float32) -> Int32:
    return cute.arch.inline_ptx("{ .reg .f32 l, h; mov.f32 l, {$r0}; mov.f32 h, {$r1}; cvt.rn.f16x2.f32 {$w0}, h, l; }",
                                write_only_types=[Int32], read_only_args=[lo, hi])


@cute.jit
def f16x2_lo(w: Int32) -> Float32:
    return cute.arch.inline_ptx("{ .reg .b16 l, h; .reg .f16 f; mov.b32 {l, h}, {$r0}; mov.b16 f, l; cvt.f32.f16 {$w0}, f; }",
                                write_only_types=[Float32], read_only_args=[w])


@cute.jit
def f16x2_hi(w: Int32) -> Float32:
    return cute.arch.inline_ptx("{ .reg .b16 l, h; .reg .f16 f; mov.b32 {l, h}, {$r0}; mov.b16 f, h; cvt.f32.f16 {$w0}, f; }",
                                write_only_types=[Float32], read_only_args=[w])


@cute.jit
def mma_f16(a0: Int32, a1: Int32, a2: Int32, a3: Int32, b0: Int32, b1: Int32,
            c0: Float32, c1: Float32, c2: Float32, c3: Float32):
    """mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32."""
    return cute.arch.inline_ptx(
        "{ .reg .f32 c<4>; mov.f32 c0, {$r6}; mov.f32 c1, {$r7}; mov.f32 c2, {$r8}; mov.f32 c3, {$r9}; "
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, "
        "{{$r0}, {$r1}, {$r2}, {$r3}}, {{$r4}, {$r5}}, {c0, c1, c2, c3}; }",
        write_only_types=[Float32] * 4, read_only_args=[a0, a1, a2, a3, b0, b1, c0, c1, c2, c3])


@cute.jit
def lds_u8(a: Int32) -> Int32:
    return cute.arch.inline_ptx("{ .reg .b16 h; ld.shared.u8 h, [{$r0}]; cvt.u32.u16 {$w0}, h; }",
                                write_only_types=[Int32], read_only_args=[a])


@cute.jit
def sts_u16(a: Int32, v: Int32):
    cute.arch.inline_ptx("{ .reg .b16 h; cvt.u16.u32 h, {$r1}; st.shared.u16 [{$r0}], h; }", read_only_args=[a, v])


@cute.jit
def lds_u16(a: Int32) -> Int32:
    return cute.arch.inline_ptx("{ .reg .b16 h; ld.shared.u16 h, [{$r0}]; cvt.u32.u16 {$w0}, h; }",
                                write_only_types=[Int32], read_only_args=[a])


@cute.jit
def red_shared_add(a: Int32, v: Int32):
    cute.arch.inline_ptx("red.shared.add.u32 [{$r0}], {$r1};", read_only_args=[a, v])


@cute.jit
def shfl_up_i32(v: Int32, d: Int32) -> Int32:
    return cute.arch.inline_ptx("shfl.sync.up.b32 {$w0}, {$r0}, {$r1}, 0, -1;", write_only_types=[Int32],
                                read_only_args=[v, d])


@cute.jit
def shfl_down_i32(v: Int32, d: Int32) -> Int32:
    return cute.arch.inline_ptx("shfl.sync.down.b32 {$w0}, {$r0}, {$r1}, 31, -1;", write_only_types=[Int32],
                                read_only_args=[v, d])


@cute.jit
def warp_incl_scan(v: Int32, lane: Int32) -> Int32:
    """Inclusive prefix sum over the warp's lanes."""
    for d in cutlass.range_constexpr(5):
        o = shfl_up_i32(v, Int32(1 << d))
        if lane >= (1 << d):
            v = v + o
    return v


@cute.jit
def warp_sum_i32(v: Int32) -> Int32:
    for m in cutlass.range_constexpr(5):
        v = v + shfl_xor_i32(v, Int32(16 >> m))
    return v


@cute.jit
def ballot(p: Int32) -> Int32:
    """Warp ballot of (p != 0)."""
    return cute.arch.inline_ptx("{ .reg .pred q; setp.ne.s32 q, {$r0}, 0; vote.sync.ballot.b32 {$w0}, q, -1; }",
                                write_only_types=[Int32], read_only_args=[p])


@cute.jit
def popc(v: Int32) -> Int32:
    return cute.arch.inline_ptx("popc.b32 {$w0}, {$r0};", write_only_types=[Int32], read_only_args=[v])


@cute.jit
def lanemask_lt() -> Int32:
    return cute.arch.lanemask_lt()


# ----------------------------------------------------------------------------- constant-free variants
# The DSL passes compile-time constant operands of inline PTX as immediates; libNVVM rejects FP immediates there,
# so a zero accumulator / zero half is written inside the PTX instead of being passed in.
@cute.jit
def mma_e4m3_z(a0: Int32, a1: Int32, a2: Int32, a3: Int32, b0: Int32, b1: Int32):
    """mma_e4m3 with a zero accumulator."""
    return cute.arch.inline_ptx(
        "{ .reg .f32 z; mov.f32 z, 0f00000000; "
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, "
        "{{$r0}, {$r1}, {$r2}, {$r3}}, {{$r4}, {$r5}}, {z, z, z, z}; }",
        write_only_types=[Float32] * 4, read_only_args=[a0, a1, a2, a3, b0, b1])


@cute.jit
def mma_f16_z(a0: Int32, a1: Int32, a2: Int32, a3: Int32, b0: Int32, b1: Int32):
    """mma_f16 with a zero accumulator."""
    return cute.arch.inline_ptx(
        "{ .reg .f32 z; mov.f32 z, 0f00000000; "
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, "
        "{{$r0}, {$r1}, {$r2}, {$r3}}, {{$r4}, {$r5}}, {z, z, z, z}; }",
        write_only_types=[Float32] * 4, read_only_args=[a0, a1, a2, a3, b0, b1])


@cute.jit
def pack_e4m3x2(x0: Float32, x1: Float32) -> Int32:
    """Two FP32 -> two saturating RNE E4M3 bytes in the low 16 bits (x0 in the lowest byte)."""
    return cute.arch.inline_ptx(
        "{ .reg .b16 h; cvt.rn.satfinite.e4m3x2.f32 h, {$r1}, {$r0}; cvt.u32.u16 {$w0}, h; }",
        write_only_types=[Int32], read_only_args=[x0, x1])


@cute.jit
def bf16_bits_sat(x: Float32) -> Int32:
    """RNE satfinite BF16 of x, as the low 16 bits of an Int32."""
    w = cute.arch.inline_ptx("cvt.rn.satfinite.bf16x2.f32 {$w0}, {$r0}, {$r0};", write_only_types=[Int32],
                             read_only_args=[x])
    return w & 0xFFFF


@cute.jit
def bf16_bits(x: Float32) -> Int32:
    """RNE BF16 of x, as the low 16 bits of an Int32."""
    w = cute.arch.inline_ptx("cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r0};", write_only_types=[Int32], read_only_args=[x])
    return w & 0xFFFF


# ----------------------------------------------------------------------------- timeline probes (debug builds only)
# PROBE = (buffer address, kernel id) baked in at compile time; slot k*4 + {0: first CTA start (min), 1: first past
# the PDL wait (min), 2: last past the wait (max), 3: last CTA end (max)}, %globaltimer ns. Compiled out when None.
def probe(cfg, which):
    """Plain trace-time helper (no dynamic Python control flow): thread 0 of the CTA records the timestamp."""
    if cfg is None:
        return
    tidx, _, _ = cute.arch.thread_idx()
    addr = Int64(cfg[0] + (cfg[1] * 4 + which) * 8)
    t = cute.arch.globaltimer()
    op = "min" if which in (0, 1) else "max"
    cute.arch.inline_ptx("{ .reg .u64 a; .reg .pred p; mov.u64 a, {$r0}; setp.eq.u32 p, {$r2}, 0; "
                         "@p red.relaxed.gpu.global." + op + ".u64 [a], {$r1}; }", read_only_args=[addr, t, tidx])


@cute.jit
def match_any(v: Int32) -> Int32:
    """Mask of the warp's lanes holding the same value as this lane."""
    return cute.arch.inline_ptx("match.any.sync.b32 {$w0}, {$r0}, -1;", write_only_types=[Int32], read_only_args=[v])


@cute.jit
def red_shared_add_agg(hist: Int32, bin_: Int32, active: Int32):
    """Warp-aggregated shared histogram increment: lanes with active != 0 add 1 to hist[bin_]; lanes sharing a
    bin combine into one atomic issued by the lowest such lane (inactive lanes vote with bin -1)."""
    b = bin_ if active != 0 else Int32(-1)
    peers = match_any(b)
    lane = cute.arch.lane_idx()
    leader = (peers & lanemask_lt()) == 0
    if (active != 0) & leader:
        red_shared_add(hist + b * 4, popc(peers))


def mark(cfg, idx):
    """Debug: CTA (0, ...) thread 0 records %globaltimer into slot idx of the u64 buffer at cfg (an int address);
    compiled out when cfg is None."""
    if cfg is None:
        return
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    t = cute.arch.globaltimer()
    cute.arch.inline_ptx("{ .reg .u64 a; .reg .pred p; mov.u64 a, {$r0}; setp.eq.u32 p, {$r2}, 0; "
                         "@p st.global.u64 [a], {$r1}; }", read_only_args=[Int64(cfg + idx * 8), t, tidx | bidx])


# ----------------------------------------------------------------------------- from mtp_chain/mtpc/ptx.py
@cute.jit
def lds_b32x2_pred(a: Int32, pred) -> tuple:
    """(ld.shared.b32 [a], ld.shared.b32 [a + 16]) if pred else (0, 0), branch-free."""
    return cute.arch.inline_ptx(
        "{ .reg .pred p; setp.ne.b32 p, {$r1}, 0; mov.b32 {$w0}, 0; mov.b32 {$w1}, 0; "
        "@p ld.shared.b32 {$w0}, [{$r0}]; @p ld.shared.b32 {$w1}, [{$r0}+16]; }",
        write_only_types=[Int32, Int32], read_only_args=[a, Int32(1) if pred else Int32(0)])


@cute.jit
def cp_async16(dst: Int32, src: Int64, nbytes: Int32):
    """cp.async.cg 16 bytes global -> shared; nbytes = 16 copies, 0 zero-fills (src not read)."""
    cute.arch.inline_ptx("cp.async.cg.shared.global [{$r0}], [{$r1}], 16, {$r2};", read_only_args=[dst, src, nbytes])


@cute.jit
def cp_async_wait_all():
    cute.arch.inline_ptx("cp.async.wait_all;")
