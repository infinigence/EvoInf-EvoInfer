"""Shared PTX helpers, staging routine and scratch state of the two-kernel dense FFN (ffn_p.py, ffn_d.py)."""

import torch

import cutlass
import cutlass.cute as cute
import os

from cutlass import Boolean, Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import from_dlpack

HID = 6144
INTER = 1536
TK = 128
NTMAX = 112
LOG2E = 1.4426950408889634
UMMA_DESC_SW128_HI32 = 0x40004040  # SBO = 1024 B, version 1, SWIZZLE_128B (K-major tiles)
STAGE_STAMPS = os.environ.get("FFN_STAMPS", "0") == "1"
L2_EVICT_FIRST = os.environ.get("FFN_L2_EVICT_FIRST", "1") == "1"   # evict_first policy on the weight TMA loads
FLAG_REPLICAS = 4           # copies of the act_q tags: D CTA d polls copy d % FLAG_REPLICAS
POLL_NS = int(os.environ.get("FFN_POLL_NS", "64"))


def tmem_cols(n):
    """TMEM columns to allocate for an N-column fp32 accumulator (a power of two >= 32)."""
    c = 32
    while c < n:
        c *= 2
    return c


def _idesc(m, n):
    """tcgen05 instruction descriptor: kind::f8f6f4, E4M3 x E4M3 -> F32, both K-major, M x N."""
    return 0x10 | ((n >> 3) << 17) | ((m >> 4) << 24)


@cute.jit
def _umma_desc_lo(smem_addr: Int32) -> Int32:
    return (smem_addr >> Int32(4)) & Int32(0x3FFF)


@cute.jit
def _umma_f8(tmem_addr: Int32, a_lo: Int32, b_lo: Int32, idesc: Int32, accumulate: Int32):
    """tcgen05.mma.cta_group::1.kind::f8f6f4 D[tmem] (+)= A * B from low descriptor words (run under elect_one)."""
    cute.arch.inline_ptx(
        "{\n.reg .pred p;\n.reg .b64 da, db;\nsetp.ne.b32 p, {$r4}, 0;\n"
        "mov.b64 da, {{$r1}, {$r5}};\nmov.b64 db, {{$r2}, {$r5}};\n"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [{$r0}], da, db, {$r3}, p;\n}",
        read_only_args=[tmem_addr, a_lo, b_lo, idesc, accumulate, Int32(UMMA_DESC_SW128_HI32)],
    )


@cute.jit
def _tmem_cp_128x256b(taddr: Int32, s_lo: Int32):
    """tcgen05.cp.cta_group::1.128x256b: 128 rows x 32 B of a K-major SW128 SMEM tile (descriptor low word s_lo) ->
    TMEM lanes 0..127, 8 columns from taddr (run under elect_one)."""
    cute.arch.inline_ptx(
        "{\n.reg .b64 ds;\nmov.b64 ds, {{$r1}, {$r2}};\ntcgen05.cp.cta_group::1.128x256b [{$r0}], ds;\n}",
        read_only_args=[taddr, s_lo, Int32(UMMA_DESC_SW128_HI32)],
    )


@cute.jit
def _umma_f8_ta(tmem_d: Int32, tmem_a: Int32, b_lo: Int32, idesc: Int32, accumulate: Int32):
    """tcgen05.mma.cta_group::1.kind::f8f6f4 D[tmem_d] (+)= A[tmem_a] * B[smem] (A in tensor memory)."""
    cute.arch.inline_ptx(
        "{\n.reg .pred p;\n.reg .b64 db;\nsetp.ne.b32 p, {$r4}, 0;\n"
        "mov.b64 db, {{$r2}, {$r5}};\n"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [{$r0}], [{$r1}], db, {$r3}, p;\n}",
        read_only_args=[tmem_d, tmem_a, b_lo, idesc, accumulate, Int32(UMMA_DESC_SW128_HI32)],
    )


@cute.jit
def _wait(bar: cute.Pointer, phase: Int32):
    done = cute.arch.mbarrier_try_wait(bar, phase)
    while not done:
        done = cute.arch.mbarrier_try_wait(bar, phase)


@cute.jit
def _ld_cg_v8(gptr: cute.Pointer):
    return cute.arch.inline_ptx(
        "ld.global.cg.v8.b32 {{$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7}}, [{$r0}];",
        write_only_types=[Uint32] * 8, read_only_args=[gptr.toint()])


@cute.jit
def _ld_cg_v8_pred(gptr: cute.Pointer, pred: Boolean):
    """32-byte L2-only load if `pred`, else eight zero words."""
    return cute.arch.inline_ptx(
        "{\n.reg .pred p;\nsetp.ne.b32 p, {$r1}, 0;\n"
        "mov.b32 {$w0}, 0;\nmov.b32 {$w1}, 0;\nmov.b32 {$w2}, 0;\nmov.b32 {$w3}, 0;\n"
        "mov.b32 {$w4}, 0;\nmov.b32 {$w5}, 0;\nmov.b32 {$w6}, 0;\nmov.b32 {$w7}, 0;\n"
        "@p ld.global.cg.v8.b32 {{$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7}}, [{$r0}];\n}",
        write_only_types=[Uint32] * 8,
        read_only_args=[gptr.toint(), Int32(pred)],
    )


@cute.jit
def _ld_acquire_gpu(gptr: cute.Pointer) -> Int32:
    return cute.arch.inline_ptx("ld.acquire.gpu.global.b32 {$w0}, [{$r0}];", write_only_types=[Int32],
                                read_only_args=[gptr.toint()])


@cute.jit
def _ld_acquire_gpu_v8(gptr: cute.Pointer):
    return cute.arch.inline_ptx(
        "ld.acquire.gpu.global.v8.b32 {{$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7}}, [{$r0}];",
        write_only_types=[Int32] * 8, read_only_args=[gptr.toint()])


@cute.jit
def _st_release_gpu(gptr: cute.Pointer, v: Int32):
    cute.arch.inline_ptx("st.release.gpu.global.b32 [{$r0}], {$r1};", read_only_args=[gptr.toint(), v])


@cute.jit
def _ld_relaxed_gpu_v8(gptr: cute.Pointer):
    return cute.arch.inline_ptx(
        "ld.relaxed.gpu.global.v8.b32 {{$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7}}, [{$r0}];",
        write_only_types=[Int32] * 8, read_only_args=[gptr.toint()])


@cute.jit
def _poll_tags(flags: cute.Pointer, tag: Int32, rdy: cute.Pointer, sleep_ns: cutlass.Constexpr):
    """One warp: lane j < 12 polls the 8 int32 tags at flags + 32 j (one 128-byte line per chunk) until they all equal
    `tag`, then (acquire fence) arrives on the SMEM mbarrier rdy[j]; lanes stop polling as soon as their chunk is in."""
    lane = cute.arch.lane_idx()
    done = lane >= Int32(12)
    while cute.arch.vote_any_sync(not done):
        if not done:
            f = _ld_relaxed_gpu_v8((flags + lane * 32).align(32))
            if ((f[0] == tag) & (f[1] == tag) & (f[2] == tag) & (f[3] == tag) & (f[4] == tag) & (f[5] == tag)
                    & (f[6] == tag) & (f[7] == tag)):
                cute.arch.inline_ptx("fence.acq_rel.gpu;")
                cute.arch.mbarrier_arrive(rdy + lane)
                done = Boolean(True)
        if cutlass.const_expr(sleep_ns > 0):
            cute.arch.inline_ptx("nanosleep.u32 {$r0};", read_only_args=[Int32(sleep_ns)])


@cute.jit
def _red_release_gpu_add(gptr: cute.Pointer, v: Int32):
    cute.arch.inline_ptx("red.release.gpu.global.add.s32 [{$r0}], {$r1};", read_only_args=[gptr.toint(), v])


@cute.jit
def _fence_proxy_async_global():
    cute.arch.inline_ptx("fence.proxy.async.global;")


@cute.jit
def _st_global_b32(gptr: cute.Pointer, v: Int32):
    cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};", read_only_args=[gptr.toint(), v])


@cute.jit
def _st_global_v4(gptr: cute.Pointer, w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
    cute.arch.inline_ptx("st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                         read_only_args=[gptr.toint(), w0, w1, w2, w3])


@cute.jit
def _st_shared_v4(sptr: cute.Pointer, w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
    cute.arch.inline_ptx("st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                         read_only_args=[sptr.toint(), w0, w1, w2, w3])


@cute.jit
def _ld_shared_v4(sptr: cute.Pointer):
    return cute.arch.inline_ptx(
        "ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Uint32, Uint32, Uint32, Uint32], read_only_args=[sptr.toint()])


@cute.jit
def _bulk_s2s_cluster(sdst_local: cute.Pointer, ssrc: cute.Pointer, nbytes: Int32, peer: Int32,
                      mbar_local: cute.Pointer):
    """Bulk copy our SMEM `ssrc` -> `peer`'s SMEM at the offset of `sdst_local`, completing on peer's `mbar_local`."""
    dptr = cute.arch.map_dsmem_ptr(sdst_local, peer)
    mptr = cute.arch.map_dsmem_ptr(mbar_local, peer)
    cute.arch.inline_ptx(
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",
        read_only_args=[dptr.toint(), ssrc.toint(), nbytes, mptr.toint()],
    )


@cute.jit
def _st_async_v4f(sptr_local: cute.Pointer, peer: Int32, f0: Float32, f1: Float32, f2: Float32, f3: Float32,
                  mbar_local: cute.Pointer):
    """16-byte store into `peer`'s SMEM (the offset of our `sptr_local`) completing 16 bytes of transaction count on
    the peer's copy of `mbar_local`."""
    dptr = cute.arch.map_dsmem_ptr(sptr_local, peer)
    mptr = cute.arch.map_dsmem_ptr(mbar_local, peer)
    cute.arch.inline_ptx(
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}}, [{$r5}];",
        read_only_args=[dptr.toint(), f0, f1, f2, f3, mptr.toint()],
    )


@cute.jit
def _tmem_ld16(taddr: Int32):
    """tcgen05.ld.sync.aligned.32x32b.x16 + wait::ld: 16 consecutive fp32 columns of this thread's TMEM lane (the warp's
    32-lane quadrant must be encoded in taddr's lane field)."""
    return cute.arch.inline_ptx(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {{$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7}, "
        "{$w8}, {$w9}, {$w10}, {$w11}, {$w12}, {$w13}, {$w14}, {$w15}}, [{$r0}];\ntcgen05.wait::ld.sync.aligned;",
        write_only_types=[Float32] * 16, read_only_args=[taddr])


@cute.jit
def _st_shared_v4f(sptr: cute.Pointer, f0: Float32, f1: Float32, f2: Float32, f3: Float32):
    cute.arch.inline_ptx("st.shared.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                         read_only_args=[sptr.toint(), f0, f1, f2, f3])


@cute.jit
def _ld_shared_v4f(sptr: cute.Pointer):
    return cute.arch.inline_ptx(
        "ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Float32] * 4, read_only_args=[sptr.toint()])


@cute.jit
def _st_shared_b8(sptr: cute.Pointer, v: Uint32):
    cute.arch.inline_ptx("st.shared.b8 [{$r0}], {$r1};", read_only_args=[sptr.toint(), v])


@cute.jit
def _remote_arrive(mbar_local: cute.Pointer, peer: Int32):
    mptr = cute.arch.map_dsmem_ptr(mbar_local, peer)
    cute.arch.inline_ptx("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [{$r0}];",
                         read_only_args=[mptr.toint()])


@cute.jit
def _wait_cluster_acquire(bar: cute.Pointer, phase: Int32):
    done = cute.arch.inline_ptx(
        "{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [{$r0}], {$r1};\n"
        "selp.u32 {$w0}, 1, 0, p;\n}", write_only_types=[Int32], read_only_args=[bar.toint(), phase])
    while done == Int32(0):
        done = cute.arch.inline_ptx(
            "{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [{$r0}], {$r1};\n"
            "selp.u32 {$w0}, 1, 0, p;\n}", write_only_types=[Int32], read_only_args=[bar.toint(), phase])


@cute.jit
def _u2f(w: Uint32) -> Float32:
    return cute.arch.inline_ptx("mov.b32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[w])


@cute.jit
def _bf16_round(x: Float32) -> Float32:
    """x rounded to BF16 (round to nearest even), returned as f32."""
    return cute.arch.inline_ptx(
        "{\n.reg .b16 h, z;\nmov.b16 z, 0;\ncvt.rn.bf16.f32 h, {$r0};\nmov.b32 {$w0}, {z, h};\n}",
        write_only_types=[Float32], read_only_args=[x])


@cute.jit
def _st_shared_b32(sptr: cute.Pointer, v: Uint32):
    cute.arch.inline_ptx("st.shared.b32 [{$r0}], {$r1};", read_only_args=[sptr.toint(), v])


@cute.jit
def _rcp_approx(x: Float32) -> Float32:
    return cute.arch.inline_ptx("rcp.approx.ftz.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x])


@cute.jit
def _cvt_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32) -> Uint32:
    """Four floats -> four E4M3 bytes (round to nearest even, saturate to +-448), byte 0 = a."""
    return cute.arch.inline_ptx(
        "{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0};\n"
        "cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2};\nmov.b32 {$w0}, {lo, hi};\n}",
        write_only_types=[Uint32], read_only_args=[a, b, c, d])


@cute.jit
def _bf16x2_to_f32(w: Uint32):
    lo = cute.arch.inline_ptx("shl.b32 {$w0}, {$r0}, 16;", write_only_types=[Float32], read_only_args=[w])
    hi = cute.arch.inline_ptx("and.b32 {$w0}, {$r0}, 0xffff0000;", write_only_types=[Float32], read_only_args=[w])
    return lo, hi


# FMUL2: the quantization's fp32 products as packed mul.rn.f32x2 (FMUL2 with inv broadcast; two RN products, bit-identical
# to two FMULs): per bf16x2 word shl + and + FMUL2 + F2FP instead of shl + and + 2 FMUL + F2FP
FMUL2 = os.environ.get("FFN_FMUL2", "1") == "1"


@cute.jit
def _quant2w(w0: Uint32, w1: Uint32, inv: Float32) -> Uint32:
    """Two bf16x2 words (4 bf16, element 0 = low half of w0) * inv -> one word of 4 E4M3 bytes (saturating)."""
    return cute.arch.inline_ptx(
        "{\n.reg .b32 l0, h0, l1, h1;\n.reg .b64 p0, p1, sc;\n.reg .b16 c0, c1;\n"
        "shl.b32 l0, {$r0}, 16;\nand.b32 h0, {$r0}, 0xffff0000;\n"
        "shl.b32 l1, {$r1}, 16;\nand.b32 h1, {$r1}, 0xffff0000;\n"
        "mov.b64 p0, {l0, h0};\nmov.b64 p1, {l1, h1};\nmov.b64 sc, {{$r2}, {$r2}};\n"
        "mul.rn.f32x2 p0, p0, sc;\nmul.rn.f32x2 p1, p1, sc;\n"
        "mov.b64 {l0, h0}, p0;\nmov.b64 {l1, h1}, p1;\n"
        "cvt.rn.satfinite.e4m3x2.f32 c0, h0, l0;\ncvt.rn.satfinite.e4m3x2.f32 c1, h1, l1;\n"
        "mov.b32 {$w0}, {c0, c1};\n}",
        write_only_types=[Uint32], read_only_args=[w0, w1, inv])


@cute.jit
def _quant16(w, inv: Float32):
    """Eight bf16x2 words (16 bf16) * inv -> four words of E4M3."""
    if cutlass.const_expr(FMUL2):
        return (_quant2w(w[0], w[1], inv), _quant2w(w[2], w[3], inv), _quant2w(w[4], w[5], inv),
                _quant2w(w[6], w[7], inv))
    f = []
    for x in cutlass.range_constexpr(8):
        lo, hi = _bf16x2_to_f32(w[x])
        f.append(lo * inv)
        f.append(hi * inv)
    return (_cvt_e4m3x4(f[0], f[1], f[2], f[3]), _cvt_e4m3x4(f[4], f[5], f[6], f[7]),
            _cvt_e4m3x4(f[8], f[9], f[10], f[11]), _cvt_e4m3x4(f[12], f[13], f[14], f[15]))


@cute.jit
def _f2add(a0: Float32, a1: Float32, b0: Float32, b1: Float32):
    """(a0 + b0, a1 + b1) as one add.rn.f32x2 (FADD2)."""
    return cute.arch.inline_ptx(
        "{\n.reg .b64 x, y;\nmov.b64 x, {{$r0}, {$r1}};\nmov.b64 y, {{$r2}, {$r3}};\nadd.rn.f32x2 x, x, y;\n"
        "mov.b64 {{$w0}, {$w1}}, x;\n}", write_only_types=[Float32, Float32], read_only_args=[a0, a1, b0, b1])


@cute.jit
def _f2mul(a0: Float32, a1: Float32, b0: Float32, b1: Float32):
    """(a0 * b0, a1 * b1) as one mul.rn.f32x2 (FMUL2)."""
    return cute.arch.inline_ptx(
        "{\n.reg .b64 x, y;\nmov.b64 x, {{$r0}, {$r1}};\nmov.b64 y, {{$r2}, {$r3}};\nmul.rn.f32x2 x, x, y;\n"
        "mov.b64 {{$w0}, {$w1}}, x;\n}", write_only_types=[Float32, Float32], read_only_args=[a0, a1, b0, b1])


@cute.jit
def _f2mul_nl2e(a0: Float32, a1: Float32):
    """(a0 * -fp32(LOG2E), a1 * -fp32(LOG2E)) (= -(a * LOG2E), bit-identical to the scalar -a * LOG2E)."""
    return cute.arch.inline_ptx(
        "{\n.reg .b64 x, y;\n.reg .f32 c;\nmov.b32 c, 0xbfb8aa3b;\nmov.b64 x, {{$r0}, {$r1}};\nmov.b64 y, {c, c};\n"
        "mul.rn.f32x2 x, x, y;\nmov.b64 {{$w0}, {$w1}}, x;\n}", write_only_types=[Float32, Float32], read_only_args=[a0, a1])


@cute.jit
def _f2add1(a0: Float32, a1: Float32):
    """(1 + a0, 1 + a1) as one add.rn.f32x2."""
    return cute.arch.inline_ptx(
        "{\n.reg .b64 x, y;\n.reg .f32 c;\nmov.b32 c, 0x3f800000;\nmov.b64 x, {{$r0}, {$r1}};\nmov.b64 y, {c, c};\n"
        "add.rn.f32x2 x, y, x;\nmov.b64 {{$w0}, {$w1}}, x;\n}", write_only_types=[Float32, Float32], read_only_args=[a0, a1])


@cute.jit
def _f2bf16r(a0: Float32, a1: Float32):
    """(a0, a1) each rounded to BF16 (RNE) and returned as f32: one cvt.rn.bf16x2.f32 + shl / and."""
    return cute.arch.inline_ptx(
        "{\n.reg .b32 h;\ncvt.rn.bf16x2.f32 h, {$r1}, {$r0};\nshl.b32 {$w0}, h, 16;\nand.b32 {$w1}, h, 0xffff0000;\n}",
        write_only_types=[Float32, Float32], read_only_args=[a0, a1])


@cute.jit
def _swz(row: Int32, b16: Int32) -> Int32:
    """Byte offset of 16-byte group b16 (0..7) of row `row` in a K-major SW128 [rows x 128 B] tile."""
    return (row // 8) * 1024 + (row % 8) * 128 + ((b16 ^ (row % 8)) * 16)


@cute.jit
def _load_chunk(src: cute.Pointer, pitch: cutlass.Constexpr, st: Int32, M: cutlass.Constexpr, NT: cutlass.Constexpr,
                NTHREADS: cutlass.Constexpr):
    """This thread's items of a global [M rows x 128 B] chunk (row pitch `pitch` bytes): item i = (row i // 4, 32-byte
    segment i % 4) belongs to thread i % NTHREADS; rows >= M read as zeros.  Returns the 8-word tuples."""
    R = (NT * 4 + NTHREADS - 1) // NTHREADS
    vals = []
    for r in cutlass.range_constexpr(R):
        it = st + r * NTHREADS
        row = it // 4
        seg = it % 4
        vals.append(_ld_cg_v8_pred((src + (row * pitch + seg * 32)).align(32), row < M))
    return vals


@cute.jit
def _store_chunk(vals, sdst: cute.Pointer, st: Int32, NT: cutlass.Constexpr, NTHREADS: cutlass.Constexpr):
    """Write _load_chunk's items into the SMEM K-major SW128 [NT x 128 B] tile at sdst."""
    R = (NT * 4 + NTHREADS - 1) // NTHREADS
    for r in cutlass.range_constexpr(R):
        it = st + r * NTHREADS
        row = it // 4
        seg = it % 4
        v = vals[r]
        if row < NT:
            _st_shared_v4((sdst + _swz(row, 2 * seg)).align(16), v[0], v[1], v[2], v[3])
            _st_shared_v4((sdst + _swz(row, 2 * seg + 1)).align(16), v[4], v[5], v[6], v[7])


@cute.jit
def _load_chunk_bf16(src: cute.Pointer, pitch: cutlass.Constexpr, st: Int32, M: cutlass.Constexpr,
                     NT: cutlass.Constexpr, NTHREADS: cutlass.Constexpr):
    """This thread's items of a global bf16 [M rows x 128 elements] chunk (`src` a bf16 pointer, row pitch `pitch`
    ELEMENTS): item i = (row i // 8, 16-element group i % 8, 32 bytes) belongs to thread i % NTHREADS; rows >= M read as
    zeros."""
    R = (NT * 8 + NTHREADS - 1) // NTHREADS
    vals = []
    for r in cutlass.range_constexpr(R):
        it = st + r * NTHREADS
        row = it // 8
        g = it % 8
        vals.append(_ld_cg_v8_pred((src + (row * pitch + g * 16)).align(32), row < M))
    return vals


@cute.jit
def _store_chunk_q(vals, inv: Float32, sdst: cute.Pointer, st: Int32, NT: cutlass.Constexpr,
                   NTHREADS: cutlass.Constexpr):
    """Quantize _load_chunk_bf16's items (x * inv -> E4M3, saturating) into the SMEM K-major SW128 [NT x 128 B] tile."""
    R = (NT * 8 + NTHREADS - 1) // NTHREADS
    for r in cutlass.range_constexpr(R):
        it = st + r * NTHREADS
        row = it // 8
        g = it % 8
        if row < NT:
            q0, q1, q2, q3 = _quant16(vals[r], inv)
            _st_shared_v4((sdst + _swz(row, g)).align(16), q0, q1, q2, q3)


@cute.jit
def _stage12_q(src0: cute.Pointer, pitch: cutlass.Constexpr, inv: Float32, sB: cute.Pointer, BSTAGE: cutlass.Constexpr,
               SB: cutlass.Constexpr, st: Int32, bfull: cute.Pointer, bempty: cute.Pointer, M: cutlass.Constexpr,
               NT: cutlass.Constexpr, NTHREADS: cutlass.Constexpr, DEPTH: cutlass.Constexpr, mStamp: cute.Tensor,
               stamp_base: Int32):
    """_stage12 for a bf16 source quantized on the fly (chunk c: bf16 [M x 128] at src0 + 128 c elements, row pitch
    `pitch` elements)."""
    inflight = []
    for step in cutlass.range_constexpr(12 + DEPTH):
        if cutlass.const_expr(step < 12):
            inflight.append(_load_chunk_bf16(src0 + step * TK, pitch, st, M, NT, NTHREADS))
        if cutlass.const_expr(step >= DEPTH):
            kc = step - DEPTH
            vals = inflight.pop(0)
            s = kc % SB
            if cutlass.const_expr(kc >= SB):
                _wait(bempty + s, Int32(((kc // SB) - 1) & 1))
            _store_chunk_q(vals, inv, sB + s * BSTAGE, st, NT, NTHREADS)
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(bfull + s)
            if cutlass.const_expr(STAGE_STAMPS):
                if st == 0:
                    if cutlass.const_expr(kc == 0):
                        mStamp[stamp_base] = cute.arch.globaltimer()
                    if cutlass.const_expr(kc == 11):
                        mStamp[stamp_base + 1] = cute.arch.globaltimer()


@cute.jit
def _stage_all(src0: cute.Pointer, pitch: cutlass.Constexpr, inv: Float32, QUANT: cutlass.Constexpr,
               sStage0: cute.Pointer, STAGE_PITCH: cutlass.Constexpr, st: Int32, free_bar: cute.Pointer,
               bfull: cute.Pointer, M: cutlass.Constexpr, NT: cutlass.Constexpr, NTHREADS: cutlass.Constexpr,
               DEPTH: cutlass.Constexpr):
    """Stage the 12 B chunks of one phase into 12 SMEM stages (stage c at sStage0 + c * STAGE_PITCH bytes, K-major
    SW128 [NT x 128 B]; bfull[c] counts one arrive per staging warp).  Stage c may only be written once free_bar[c]
    completed phase 0 (its weight chunk has been copied to tensor memory).  QUANT: chunk c is bf16 [M x 128] at
    src0 + 128 c elements (row pitch `pitch` elements), quantized with `inv`; else E4M3 bytes [M x 128] at src0 + 128 c.
    DEPTH chunks' loads are in flight."""
    inflight = []
    for step in cutlass.range_constexpr(12 + DEPTH):
        if cutlass.const_expr(step < 12):
            if cutlass.const_expr(QUANT):
                inflight.append(_load_chunk_bf16(src0 + step * TK, pitch, st, M, NT, NTHREADS))
            else:
                inflight.append(_load_chunk(src0 + step * TK, pitch, st, M, NT, NTHREADS))
        if cutlass.const_expr(step >= DEPTH):
            kc = step - DEPTH
            vals = inflight.pop(0)
            _wait(free_bar + kc, Int32(0))
            if cutlass.const_expr(QUANT):
                _store_chunk_q(vals, inv, sStage0 + kc * STAGE_PITCH, st, NT, NTHREADS)
            else:
                _store_chunk(vals, sStage0 + kc * STAGE_PITCH, st, NT, NTHREADS)
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(bfull + kc)


@cute.jit
def _stage_all_g(src0: cute.Pointer, pitch: cutlass.Constexpr, inv: Float32, sStage0: cute.Pointer,
                 STAGE_PITCH: cutlass.Constexpr, st: Int32, free_bar: cute.Pointer, bfull: cute.Pointer,
                 M: cutlass.Constexpr, NT: cutlass.Constexpr, NTHREADS: cutlass.Constexpr, DG: cutlass.Constexpr,
                 G: cutlass.Constexpr):
    """_stage_all (QUANT) in groups of G chunks: the G chunks of a group are quantized and stored back to back (G
    independent dependency chains per thread for the scheduler to interleave), then ONE proxy fence and G arrives.
    DG groups' loads are in flight."""
    NG = 12 // G
    inflight = []
    for step in cutlass.range_constexpr(NG + DG):
        if cutlass.const_expr(step < NG):
            for j in cutlass.range_constexpr(G):
                inflight.append(_load_chunk_bf16(src0 + (step * G + j) * TK, pitch, st, M, NT, NTHREADS))
        if cutlass.const_expr(step >= DG):
            g = step - DG
            vals = [inflight.pop(0) for _ in range(G)]
            for j in cutlass.range_constexpr(G):
                _wait(free_bar + g * G + j, Int32(0))
            for j in cutlass.range_constexpr(G):
                _store_chunk_q(vals[j], inv, sStage0 + (g * G + j) * STAGE_PITCH, st, NT, NTHREADS)
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                for j in cutlass.range_constexpr(G):
                    cute.arch.mbarrier_arrive(bfull + g * G + j)


@cute.jit
def _stage_bg(src0: cute.Pointer, pitch: cutlass.Constexpr, inv: Float32, sStage0: cute.Pointer,
              STAGE_PITCH: cutlass.Constexpr, t: Int32, free_bar: cute.Pointer, bround: cute.Pointer,
              M: cutlass.Constexpr, NT: cutlass.Constexpr, G: cutlass.Constexpr, NTHR: cutlass.Constexpr,
              DEPTH_R: cutlass.Constexpr):
    """Balanced rounds: the 12 chunks are staged in 12 / G rounds of G chunks; round r's G x NT rows x 8 16-element
    groups are spread over all NTHR staging threads (thread t: group t % 8, rows t // 8 + (NTHR / 8) j of the round; the
    last item step is partial when G * NT is not a multiple of NTHR / 8), quantized back to back, then ONE proxy fence
    and one arrive per warp on bround[r].  DEPTH_R rounds' loads are in flight."""
    RPS = NTHR // 8                       # rows per item step
    NR = 12 // G
    RR = G * NT                           # rows per round
    KI = (RR + RPS - 1) // RPS            # item steps per round (the last one partial if RR % RPS)
    grp = t % 8
    r8 = t // 8
    inflight = []
    for step in cutlass.range_constexpr(NR + DEPTH_R):
        if cutlass.const_expr(step < NR):
            vals = []
            for j in cutlass.range_constexpr(KI):
                R = r8 + RPS * j                     # row of the round's [G * NT] rows
                c = step * G + R // NT
                row = R % NT
                ok = row < M
                if cutlass.const_expr(RPS * (j + 1) > RR):
                    ok = ok & (R < RR)
                vals.append(_ld_cg_v8_pred((src0 + (c * TK + row * pitch + grp * 16)).align(32), ok))
            inflight.append(vals)
        if cutlass.const_expr(step >= DEPTH_R):
            rr = step - DEPTH_R
            vals = inflight.pop(0)
            for j in cutlass.range_constexpr(G):
                _wait(free_bar + rr * G + j, Int32(0))
            for j in cutlass.range_constexpr(KI):
                R = r8 + RPS * j
                c = rr * G + R // NT
                row = R % NT
                q0, q1, q2, q3 = _quant16(vals[j], inv)
                if cutlass.const_expr(RPS * (j + 1) > RR):
                    if R < RR:
                        _st_shared_v4((sStage0 + c * STAGE_PITCH + _swz(row, grp)).align(16), q0, q1, q2, q3)
                else:
                    _st_shared_v4((sStage0 + c * STAGE_PITCH + _swz(row, grp)).align(16), q0, q1, q2, q3)
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(bround + rr)


@cute.jit
def _l2_evict_first() -> Int64:
    """64-bit L2 cache policy for the weight TMA loads: evict_first (streamed once, never re-read)."""
    return cute.arch.inline_ptx("createpolicy.fractional.L2::evict_first.b64 {$w0}, 1.0;", write_only_types=[Int64])


@cute.jit
def _stage12(src0: cute.Pointer, pitch: cutlass.Constexpr, sB: cute.Pointer, BSTAGE: cutlass.Constexpr,
             SB: cutlass.Constexpr, st: Int32, bfull: cute.Pointer, bempty: cute.Pointer, M: cutlass.Constexpr,
             NT: cutlass.Constexpr, NTHREADS: cutlass.Constexpr, DEPTH: cutlass.Constexpr, cnt0: cute.Pointer,
             cnt_stride: cutlass.Constexpr, target: cutlass.Constexpr, mStamp: cute.Tensor, stamp_base: Int32,
             tag: Int32 = Int32(0)):
    """Stage the 12 B chunks of one phase (chunk c: global [M x 128 B] at src0 + 128 c, row pitch `pitch`) into the
    SB-deep SMEM B ring (stage c % SB; bfull counts one arrive per staging warp), DEPTH chunks' loads in flight.
    target > 0: chunk c may only be read once the counter at cnt0 + c * cnt_stride reaches target (lane c of every
    warp polls counter c with acquire loads; the warp ballots).  target < 0: chunk c is ready once the 8 int32 flags at
    cnt0 + 8 c (one 32-byte sector) all hold `tag` (lane c polls them with one acquire load).  After the ballot shows a
    chunk ready, bar.warp.sync orders the polling lane's acquire before every lane's loads of the chunk."""
    lane = st % 32
    seen = Boolean(True)
    if cutlass.const_expr(target != 0):
        seen = lane >= Int32(12)
    ready = Int32(0)
    inflight = []
    for step in cutlass.range_constexpr(12 + DEPTH):
        if cutlass.const_expr(step < 12):
            if cutlass.const_expr(target != 0):
                while (ready & Int32(1 << step)) == Int32(0):
                    if not seen:
                        if cutlass.const_expr(target > 0):
                            seen = _ld_acquire_gpu(cnt0 + lane * cnt_stride) >= Int32(target)
                        elif cutlass.const_expr(target == -2):
                            seen = cute.arch.mbarrier_test_wait(cnt0 + lane, Int32(0))
                        else:
                            f = _ld_acquire_gpu_v8((cnt0 + lane * 8).align(32))
                            seen = ((f[0] == tag) & (f[1] == tag) & (f[2] == tag) & (f[3] == tag) & (f[4] == tag)
                                    & (f[5] == tag) & (f[6] == tag) & (f[7] == tag))
                    ready = Int32(cute.arch.vote_ballot_sync(seen))
                cute.arch.sync_warp()
            inflight.append(_load_chunk(src0 + step * TK, pitch, st, M, NT, NTHREADS))
        if cutlass.const_expr(step >= DEPTH):
            kc = step - DEPTH
            vals = inflight.pop(0)
            s = kc % SB
            if cutlass.const_expr(kc >= SB):
                _wait(bempty + s, Int32(((kc // SB) - 1) & 1))
            _store_chunk(vals, sB + s * BSTAGE, st, NT, NTHREADS)
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(bfull + s)
            if cutlass.const_expr(STAGE_STAMPS):
                if st == 0:
                    if cutlass.const_expr(kc == 0):
                        mStamp[stamp_base] = cute.arch.globaltimer()
                    if cutlass.const_expr(kc == 11):
                        mStamp[stamp_base + 1] = cute.arch.globaltimer()


def t(x, dynamic=False, align=16):
    ct = from_dlpack(x, assumed_align=align)
    return ct.mark_layout_dynamic() if dynamic else ct


class State:
    """Scratch shared by kernels P and D on one device."""

    def __init__(self, device):
        self.xq = torch.zeros((NTMAX * HID,), dtype=torch.uint8, device=device)     # X_q [M rows x 6144] E4M3
        self.aq = torch.zeros((NTMAX * INTER,), dtype=torch.uint8, device=device)   # act_q [M rows x 1536] E4M3
        self.cnt = torch.zeros((48 * 32,), dtype=torch.int32, device=device)        # X_q chunk counters (P)
        # act_q block tags (P -> D): [FLAG_REPLICAS][12 chunks][32] int32, producers 0..7 of a chunk in the first 32 B of
        # its own 128-byte line
        self.flags = torch.zeros((FLAG_REPLICAS * 12 * 32,), dtype=torch.int32, device=device)
        self.calls = 0
        self.flags_pending = False
        # profiling stamps (FFN_STAMPS=1): one slot per P/D call, 16 slots round robin
        self.stamps_p = torch.zeros((16, 96 * 64), dtype=torch.int64, device=device)
        self.stamps_d = torch.zeros((16, 48 * 64), dtype=torch.int64, device=device)
        self.slot = 0


_STATES = {}


def state(device):
    key = (device.type, device.index)
    if key not in _STATES:
        _STATES[key] = State(device)
    return _STATES[key]
