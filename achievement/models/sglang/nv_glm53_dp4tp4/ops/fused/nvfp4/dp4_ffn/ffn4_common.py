import os

import torch

import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import from_dlpack

HID = 6144                  # hidden size (gate|up K, down N)
INTER = 12288               # intermediate size (whole: --moe-dense-tp-size 1)
TK = 128                    # K bytes (= FP8 elements) per k-chunk
KC1 = HID // TK             # 48 k-chunks of gate|up
KC2 = INTER // TK           # 96 k-chunks of down
T1 = INTER // 64            # 192 gate|up tiles (64 gate + 64 up rows = 64 intermediate columns)
T2 = HID // 128             # 48 down tiles (128 output columns)
NTMAX = 256                 # max tokens (MMA N)
GMAX = 192                  # max persistent grid (the workspace slots are sized for it)
NCOPY = 8                   # max stacked copies of X_q / act_q
W_STAGE = 128 * TK          # 16 KB weight chunk
FLAG_STRIDE = 32            # int32 words between flags (one 128-byte line each)
LOG2E = 1.4426950408889634
UMMA_DESC_SW128_HI32 = 0x40004040  # SBO = 1024 B, version 1, SWIZZLE_128B (K-major tiles)
SMEM_LIMIT = 232448
DUMP = os.environ.get("FFN_DUMP", "0") == "1"
SILU_FAST = os.environ.get("FFN_SILU_FAST", "1") == "1"    # branch-free division (silu_mul_bf16_fast)
SILU2 = os.environ.get("FFN_SILU2", "1") == "1"             # ... two at a time, f32x2-packed (silu_mul_bf16_fast2)
# fast2: x clamped to >= -88 instead of the x < -87 -> 0 select (d = 1 + expf(-x) stays finite; x >= -87 bit-identical,
# below that a |q| < 2^-120 result instead of 0 -- its e4m3 is +-0 either way)
SILU_CLAMP = os.environ.get("FFN_SILU_CLAMP", "1") == "1"

# flag regions (int32 words / FLAG_STRIDE)
XQ_FLAGS = 0                # [KC1] X_q chunk counters (gate|up kernel)
P1_FLAGS = KC1              # [T1] partial-tile flags (gate|up kernel)
D_CNT = KC1 + T1            # [T2] down-tile segment counters (down kernel)
NFLAGS = KC1 + T1 + T2


def nt_of(m):
    """Tokens as MMA N: M rounded up to 16 (the epilogues work in 16-token pieces)."""
    return max(16, (m + 15) // 16 * 16)


def tmem_cols(n):
    c = 32
    while c < n:
        c *= 2
    return c


def idesc(m, n):
    """tcgen05 instruction descriptor: kind::f8f6f4, E4M3 x E4M3 -> F32, both K-major, M x N."""
    return 0x10 | ((n >> 3) << 17) | ((m >> 4) << 24)


@cute.jit
def umma_desc_lo(smem_addr: Int32) -> Int32:
    return (smem_addr >> Int32(4)) & Int32(0x3FFF)


@cute.jit
def umma_f8(tmem_addr: Int32, a_lo: Int32, b_lo: Int32, idesc_: Int32, accumulate: Int32):
    """tcgen05.mma.cta_group::1.kind::f8f6f4 D[tmem] (+)= A * B from low descriptor words (run under elect_one)."""
    cute.arch.inline_ptx(
        "{\n.reg .pred p;\n.reg .b64 da, db;\nsetp.ne.b32 p, {$r4}, 0;\n"
        "mov.b64 da, {{$r1}, {$r5}};\nmov.b64 db, {{$r2}, {$r5}};\n"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [{$r0}], da, db, {$r3}, p;\n}",
        read_only_args=[tmem_addr, a_lo, b_lo, idesc_, accumulate, Int32(UMMA_DESC_SW128_HI32)],
    )


@cute.jit
def umma_f8_ta(tmem_d: Int32, tmem_a: Int32, b_lo: Int32, idesc_: Int32, accumulate: Int32):
    """tcgen05.mma.cta_group::1.kind::f8f6f4 D[tmem_d] (+)= A[tmem_a] * B[smem] (A in tensor memory)."""
    cute.arch.inline_ptx(
        "{\n.reg .pred p;\n.reg .b64 db;\nsetp.ne.b32 p, {$r4}, 0;\n"
        "mov.b64 db, {{$r2}, {$r5}};\n"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [{$r0}], [{$r1}], db, {$r3}, p;\n}",
        read_only_args=[tmem_d, tmem_a, b_lo, idesc_, accumulate, Int32(UMMA_DESC_SW128_HI32)],
    )


@cute.jit
def tmem_cp_128x256b(taddr: Int32, s_lo: Int32):
    """tcgen05.cp.cta_group::1.128x256b: 128 rows x 32 B of a K-major SW128 SMEM tile (descriptor low word s_lo) ->
    TMEM lanes 0..127, 8 columns from taddr (run under elect_one)."""
    cute.arch.inline_ptx(
        "{\n.reg .b64 ds;\nmov.b64 ds, {{$r1}, {$r2}};\ntcgen05.cp.cta_group::1.128x256b [{$r0}], ds;\n}",
        read_only_args=[taddr, s_lo, Int32(UMMA_DESC_SW128_HI32)],
    )


@cute.jit
def try_wait_hint(bar: cute.Pointer, phase: Int32, ns: cutlass.Constexpr) -> Boolean:
    """mbarrier.try_wait.parity with a suspend-time hint: sleeps up to ~ns ns for the phase, then returns."""
    r = cute.arch.inline_ptx(
        "{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [{$r0}], {$r1}, " + str(ns) + ";\n"
        "selp.u32 {$w0}, 1, 0, p;\n}", write_only_types=[Int32], read_only_args=[bar.toint(), phase])
    return r != Int32(0)


@cute.jit
def wait_bar(bar: cute.Pointer, phase: Int32):
    done = cute.arch.mbarrier_try_wait(bar, phase)
    while not done:
        done = cute.arch.mbarrier_try_wait(bar, phase)


@cute.jit
def tc_fence_before():
    cute.arch.inline_ptx("tcgen05.fence::before_thread_sync;")


@cute.jit
def tc_fence_after():
    cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;")


@cute.jit
def l2_evict_normal() -> Int64:
    return cute.arch.inline_ptx("createpolicy.fractional.L2::evict_normal.b64 {$w0}, 1.0;", write_only_types=[Int64])


def tma_prefetch(atom, src, pol):
    """cute.prefetch with an explicit L2 cache policy (cute.prefetch passes a zero policy)."""
    from cutlass._mlir.dialects import cute as _cute_ir
    from cutlass.cute.typing import AddressSpace
    from cutlass.cute.core import make_ptr
    from cutlass import Int16
    bar = make_ptr(Int64, 0, AddressSpace.smem)
    value = atom._unpack(tma_bar_ptr=bar, mcast_mask=Int16(0), cache_policy=pol)
    return _cute_ir.prefetch(value, [src.value])


@cute.jit
def l2_evict_first() -> Int64:
    """64-bit L2 cache policy for the weight TMA loads: evict_first (streamed once per call)."""
    return cute.arch.inline_ptx("createpolicy.fractional.L2::evict_first.b64 {$w0}, 1.0;", write_only_types=[Int64])


@cute.jit
def ld_cg_v8(gptr: cute.Pointer):
    return cute.arch.inline_ptx(
        "ld.global.cg.v8.b32 {{$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7}}, [{$r0}];",
        write_only_types=[Uint32] * 8, read_only_args=[gptr.toint()])


@cute.jit
def ld_cg_v4f(gptr: cute.Pointer):
    return cute.arch.inline_ptx(
        "ld.global.cg.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Float32] * 4, read_only_args=[gptr.toint()])


@cute.jit
def ld_cg_v4f_pred(gptr: cute.Pointer, pred: Boolean):
    """16-byte L2 load if `pred`, else four zeros."""
    return cute.arch.inline_ptx(
        "{\n.reg .pred p;\nsetp.ne.b32 p, {$r1}, 0;\n"
        "mov.f32 {$w0}, 0f00000000;\nmov.f32 {$w1}, 0f00000000;\nmov.f32 {$w2}, 0f00000000;\nmov.f32 {$w3}, 0f00000000;\n"
        "@p ld.global.cg.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];\n}",
        write_only_types=[Float32] * 4, read_only_args=[gptr.toint(), Int32(pred)])


@cute.jit
def ld_shared_v4f_pred(sptr: cute.Pointer, pred: Boolean):
    """16-byte shared load if `pred`, else four zeros."""
    return cute.arch.inline_ptx(
        "{\n.reg .pred p;\nsetp.ne.b32 p, {$r1}, 0;\n"
        "mov.f32 {$w0}, 0f00000000;\nmov.f32 {$w1}, 0f00000000;\nmov.f32 {$w2}, 0f00000000;\nmov.f32 {$w3}, 0f00000000;\n"
        "@p ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];\n}",
        write_only_types=[Float32] * 4, read_only_args=[sptr.toint(), Int32(pred)])


@cute.jit
def bulk_g2s(sdst: cute.Pointer, gsrc: cute.Pointer, nbytes: Int32, mbar: cute.Pointer):
    """cp.async.bulk global -> this CTA's shared memory, completing nbytes of transaction count on mbar."""
    cute.arch.inline_ptx(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",
        read_only_args=[sdst.toint(), gsrc.toint(), nbytes, mbar.toint()])


@cute.jit
def sel_f32(pred: Boolean, a: Float32, b: Float32) -> Float32:
    """pred ? a : b."""
    return cute.arch.inline_ptx(
        "{\n.reg .pred p;\nsetp.ne.b32 p, {$r0}, 0;\nselp.f32 {$w0}, {$r1}, {$r2}, p;\n}",
        write_only_types=[Float32], read_only_args=[Int32(pred), a, b])


@cute.jit
def ld_acquire_gpu(gptr: cute.Pointer) -> Int32:
    return cute.arch.inline_ptx("ld.acquire.gpu.global.b32 {$w0}, [{$r0}];", write_only_types=[Int32],
                                read_only_args=[gptr.toint()])


@cute.jit
def st_release_gpu(gptr: cute.Pointer, v: Int32):
    cute.arch.inline_ptx("st.release.gpu.global.b32 [{$r0}], {$r1};", read_only_args=[gptr.toint(), v])


@cute.jit
def red_release_gpu_add(gptr: cute.Pointer, v: Int32):
    cute.arch.inline_ptx("red.release.gpu.global.add.s32 [{$r0}], {$r1};", read_only_args=[gptr.toint(), v])


@cute.jit
def atom_add_acq_rel_gpu(gptr: cute.Pointer, v: Int32) -> Int32:
    return cute.arch.inline_ptx("atom.acq_rel.gpu.global.add.s32 {$w0}, [{$r0}], {$r1};", write_only_types=[Int32],
                                read_only_args=[gptr.toint(), v])


@cute.jit
def fence_proxy_async_global():
    cute.arch.inline_ptx("fence.proxy.async.global;")


@cute.jit
def fence_acq_rel_gpu():
    cute.arch.inline_ptx("fence.acq_rel.gpu;")


@cute.jit
def fence_acq_rel_cta():
    cute.arch.inline_ptx("fence.acq_rel.cta;")


@cute.jit
def ld_volatile_shared_b32(sptr: cute.Pointer) -> Uint32:
    return cute.arch.inline_ptx("ld.volatile.shared.b32 {$w0}, [{$r0}];", write_only_types=[Uint32],
                                read_only_args=[sptr.toint()])


@cute.jit
def st_global_b32(gptr: cute.Pointer, v: Int32):
    cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};", read_only_args=[gptr.toint(), v])


@cute.jit
def st_global_b16(gptr: cute.Pointer, v: Uint32):
    cute.arch.inline_ptx("{\n.reg .b16 h;\ncvt.u16.u32 h, {$r1};\nst.global.b16 [{$r0}], h;\n}",
                         read_only_args=[gptr.toint(), v])


@cute.jit
def st_global_bf16(gptr: cute.Pointer, x: Float32):
    """x rounded to BF16 (RNE) -> 2 bytes at gptr."""
    cute.arch.inline_ptx("{\n.reg .b16 h;\ncvt.rn.bf16.f32 h, {$r1};\nst.global.b16 [{$r0}], h;\n}",
                         read_only_args=[gptr.toint(), x])


@cute.jit
def st_global_v4(gptr: cute.Pointer, w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
    cute.arch.inline_ptx("st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                         read_only_args=[gptr.toint(), w0, w1, w2, w3])


@cute.jit
def st_global_v4f(gptr: cute.Pointer, f0: Float32, f1: Float32, f2: Float32, f3: Float32):
    cute.arch.inline_ptx("st.global.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                         read_only_args=[gptr.toint(), f0, f1, f2, f3])


@cute.jit
def st_shared_v4(sptr: cute.Pointer, w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
    cute.arch.inline_ptx("st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                         read_only_args=[sptr.toint(), w0, w1, w2, w3])


@cute.jit
def ld_shared_v4(sptr: cute.Pointer):
    return cute.arch.inline_ptx(
        "ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Uint32, Uint32, Uint32, Uint32], read_only_args=[sptr.toint()])


@cute.jit
def st_shared_b32(sptr: cute.Pointer, v: Uint32):
    cute.arch.inline_ptx("st.shared.b32 [{$r0}], {$r1};", read_only_args=[sptr.toint(), v])


@cute.jit
def ld_shared_b32(sptr: cute.Pointer) -> Uint32:
    return cute.arch.inline_ptx("ld.shared.b32 {$w0}, [{$r0}];", write_only_types=[Uint32],
                                read_only_args=[sptr.toint()])


@cute.jit
def st_shared_b64(sptr: cute.Pointer, v: Int64):
    cute.arch.inline_ptx("st.shared.b64 [{$r0}], {$r1};", read_only_args=[sptr.toint(), v])


@cute.jit
def ld_shared_b64(sptr: cute.Pointer) -> Int64:
    return cute.arch.inline_ptx("ld.shared.b64 {$w0}, [{$r0}];", write_only_types=[Int64], read_only_args=[sptr.toint()])


@cute.jit
def st_shared_bf16(sptr: cute.Pointer, x: Float32):
    """x rounded to BF16 (RNE) -> 2 bytes of shared memory."""
    cute.arch.inline_ptx("{\n.reg .b16 h;\ncvt.rn.bf16.f32 h, {$r1};\nst.shared.b16 [{$r0}], h;\n}",
                         read_only_args=[sptr.toint(), x])


@cute.jit
def st_shared_b8(sptr: cute.Pointer, v: Uint32):
    cute.arch.inline_ptx("st.shared.b8 [{$r0}], {$r1};", read_only_args=[sptr.toint(), v])


@cute.jit
def remote_arrive(mbar_local: cute.Pointer, peer: Int32):
    """mbarrier.arrive (release, cluster scope) on `peer`'s copy of our local barrier `mbar_local`."""
    mptr = cute.arch.map_dsmem_ptr(mbar_local, peer)
    cute.arch.inline_ptx("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [{$r0}];",
                         read_only_args=[mptr.toint()])


@cute.jit
def wait_bar_cluster(bar: cute.Pointer, phase: Int32):
    """Wait on a local mbarrier phase with cluster-scope acquire (arrivals from a peer CTA)."""
    done = cute.arch.inline_ptx(
        "{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [{$r0}], {$r1};\n"
        "selp.u32 {$w0}, 1, 0, p;\n}", write_only_types=[Int32], read_only_args=[bar.toint(), phase])
    while done == Int32(0):
        done = cute.arch.inline_ptx(
            "{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [{$r0}], {$r1};\n"
            "selp.u32 {$w0}, 1, 0, p;\n}", write_only_types=[Int32], read_only_args=[bar.toint(), phase])


@cute.jit
def st_async_v4f(sptr_local: cute.Pointer, peer: Int32, f0: Float32, f1: Float32, f2: Float32, f3: Float32,
                 mbar_local: cute.Pointer):
    """16-byte store into `peer`'s SMEM (at the offset of our `sptr_local`), completing 16 bytes of transaction count
    on the peer's copy of `mbar_local`."""
    dptr = cute.arch.map_dsmem_ptr(sptr_local, peer)
    mptr = cute.arch.map_dsmem_ptr(mbar_local, peer)
    cute.arch.inline_ptx(
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}}, [{$r5}];",
        read_only_args=[dptr.toint(), f0, f1, f2, f3, mptr.toint()])


@cute.jit
def st_async_v4u(sptr_local: cute.Pointer, peer: Int32, w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32,
                 mbar_local: cute.Pointer):
    """st_async_v4f of four 32-bit words."""
    dptr = cute.arch.map_dsmem_ptr(sptr_local, peer)
    mptr = cute.arch.map_dsmem_ptr(mbar_local, peer)
    cute.arch.inline_ptx(
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}}, [{$r5}];",
        read_only_args=[dptr.toint(), w0, w1, w2, w3, mptr.toint()])


@cute.jit
def bf16lo(w: Uint32) -> Float32:
    """The low BF16 of a bf16x2 word as f32."""
    return cute.arch.inline_ptx("shl.b32 {$w0}, {$r0}, 16;", write_only_types=[Float32], read_only_args=[w])


@cute.jit
def bf16hi(w: Uint32) -> Float32:
    """The high BF16 of a bf16x2 word as f32."""
    return cute.arch.inline_ptx("and.b32 {$w0}, {$r0}, 0xffff0000;", write_only_types=[Float32], read_only_args=[w])


@cute.jit
def ld_shared_v4f(sptr: cute.Pointer):
    return cute.arch.inline_ptx("ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                write_only_types=[Float32] * 4, read_only_args=[sptr.toint()])


@cute.jit
def tmem_ld16(taddr: Int32):
    """tcgen05.ld.sync.aligned.32x32b.x16 + wait::ld: 16 consecutive fp32 columns of this thread's TMEM lane (the
    warp's 32-lane quadrant must be encoded in taddr's lane field)."""
    return cute.arch.inline_ptx(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {{$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7}, "
        "{$w8}, {$w9}, {$w10}, {$w11}, {$w12}, {$w13}, {$w14}, {$w15}}, [{$r0}];\ntcgen05.wait::ld.sync.aligned;",
        write_only_types=[Float32] * 16, read_only_args=[taddr])


@cute.jit
def tmem_ld16_nowait(taddr: Int32):
    """tcgen05.ld.32x32b.x16 WITHOUT the wait: the 16 values are only valid after tmem_wait16."""
    return cute.arch.inline_ptx(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {{$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7}, "
        "{$w8}, {$w9}, {$w10}, {$w11}, {$w12}, {$w13}, {$w14}, {$w15}}, [{$r0}];",
        write_only_types=[Float32] * 16, read_only_args=[taddr])


@cute.jit
def tmem_wait16(v):
    """tcgen05.wait::ld, then the 16 in-flight values of a tmem_ld16_nowait re-emitted (uses depend on the wait)."""
    return cute.arch.inline_ptx(
        "tcgen05.wait::ld.sync.aligned;\n" + "".join(f"mov.b32 {{$w{i}}}, {{$r{i}}};\n" for i in range(16)),
        write_only_types=[Float32] * 16, read_only_args=list(v))


def _tmem_ld16x4_ptx():
    ptx = ""
    for k in range(4):
        regs = ", ".join("{$w%d}" % (16 * k + i) for i in range(16))
        ptx += "tcgen05.ld.sync.aligned.32x32b.x16.b32 {" + regs + "}, [{$r%d}];\n" % k
    return ptx + "tcgen05.wait::ld.sync.aligned;"


_TMEM_LD16X4 = _tmem_ld16x4_ptx()


@cute.jit
def tmem_ld16x4(a0: Int32, a1: Int32, a2: Int32, a3: Int32):
    """Four tcgen05.ld.32x32b.x16 (16 fp32 columns each at a0..a3) in flight, then ONE wait::ld: 64 values."""
    return cute.arch.inline_ptx(_TMEM_LD16X4, write_only_types=[Float32] * 64, read_only_args=[a0, a1, a2, a3])


@cute.jit
def tmem_st16(taddr: Int32, v):
    """tcgen05.st.32x32b.x16: 16 fp32 values -> 16 consecutive columns of this thread's TMEM lane."""
    cute.arch.inline_ptx(
        "tcgen05.st.sync.aligned.32x32b.x16.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}, {$r5}, {$r6}, {$r7}, {$r8}, "
        "{$r9}, {$r10}, {$r11}, {$r12}, {$r13}, {$r14}, {$r15}, {$r16}};",
        read_only_args=[taddr] + list(v))


@cute.jit
def tmem_wait_st():
    cute.arch.inline_ptx("tcgen05.wait::st.sync.aligned;")


@cute.jit
def shfl_xor_f32(v: Float32, m: Int32) -> Float32:
    return cute.arch.inline_ptx("shfl.sync.bfly.b32 {$w0}, {$r0}, {$r1}, 0x1f, 0xffffffff;",
                                write_only_types=[Float32], read_only_args=[v, m])


@cute.jit
def rcp_full(x: Float32) -> Float32:
    """1 / x as Triton's static_quant_fp8 computes its scale reciprocal (div.full.f32)."""
    return cute.arch.inline_ptx("div.full.f32 {$w0}, 0f3F800000, {$r0};", write_only_types=[Float32],
                                read_only_args=[x])


@cute.jit
def silu_mul_bf16(x: Float32, y: Float32) -> Float32:
    """bf16(x / (1 + expf(-x)) * y), returned as f32: SGLang's silu_and_mul as built for Blackwell (precise: nvcc's
    inline expf with its final multiply fused into the + 1, an IEEE division), instruction for instruction."""
    return cute.arch.inline_ptx(
        "{\n.reg .f32 t, j, f, r, sc, e, d, q, p;\n.reg .b32 b;\n.reg .b16 h, z;\n"
        "fma.rn.f32 t, {$r0}, 0fBBBB989D, 0f3F000000;\n"
        "cvt.sat.f32.f32 t, t;\n"
        "fma.rm.f32 j, t, 0f437C0000, 0f4B400001;\n"
        "add.rn.f32 f, j, 0fCB40007F;\n"
        "neg.f32 f, f;\n"
        "fma.rn.f32 r, {$r0}, 0fBFB8AA3B, f;\n"
        "fma.rn.f32 r, {$r0}, 0fB2A57060, r;\n"
        "mov.b32 b, j;\nshl.b32 b, b, 23;\nmov.b32 sc, b;\n"
        "ex2.approx.ftz.f32 e, r;\n"
        "fma.rn.f32 d, e, sc, 0f3F800000;\n"
        "div.rn.f32 q, {$r0}, d;\n"
        "mul.rn.f32 p, {$r1}, q;\n"
        "cvt.rn.bf16.f32 h, p;\nmov.b16 z, 0;\nmov.b32 {$w0}, {z, h};\n}",
        write_only_types=[Float32], read_only_args=[x, y])


_SILU_D = (
    # d = 1 + expf(-x): nvcc's inline expf, its final multiply fused with the + 1
    "fma.rn.f32 t, {$r0}, 0fBBBB989D, 0f3F000000;\n"
    "cvt.sat.f32.f32 t, t;\n"
    "fma.rm.f32 j, t, 0f437C0000, 0f4B400001;\n"
    "add.rn.f32 f, j, 0fCB40007F;\n"
    "neg.f32 f, f;\n"
    "fma.rn.f32 r, {$r0}, 0fBFB8AA3B, f;\n"
    "fma.rn.f32 r, {$r0}, 0fB2A57060, r;\n"
    "mov.b32 b, j;\nshl.b32 b, b, 23;\nmov.b32 sc, b;\n"
    "ex2.approx.ftz.f32 e, r;\n"
    "fma.rn.f32 d, e, sc, 0f3F800000;\n")


@cute.jit
def silu_mul_bf16_fast(x: Float32, y: Float32) -> Float32:
    """silu_mul_bf16 without the division's slow path: the fast path of IEEE division as the baseline's SASS runs it
    (MUFU.RCP, two Newton FMAs, quotient, residual, correction) -- the correctly rounded quotient whenever the slow
    path is not needed, which for d = 1 + expf(-x) in [1, 2^126) is every bf16 x >= -87 (checked exhaustively over
    all 65536 bf16 values: dev/t_silu.py).  x < -87: d overflows the reciprocal; the quotient is then a |q| < 2^-125
    whose e4m3 is +-0 whatever the up value, so 0 is returned."""
    return cute.arch.inline_ptx(
        "{\n.reg .f32 t, j, f, r, sc, e, d, nd, rc, ee, r2, q, rem, q2, p;\n.reg .b32 b;\n.reg .b16 h, z;\n"
        ".reg .pred big;\n"
        + _SILU_D +
        "neg.f32 nd, d;\n"
        "rcp.approx.ftz.f32 rc, d;\n"
        "fma.rn.f32 ee, nd, rc, 0f3F800000;\n"
        "fma.rn.f32 r2, rc, ee, rc;\n"
        "fma.rn.f32 q, {$r0}, r2, 0f00000000;\n"
        "fma.rn.f32 rem, nd, q, {$r0};\n"
        "fma.rn.f32 q2, r2, rem, q;\n"
        "setp.lt.f32 big, {$r0}, 0fC2AE0000;\n"
        "selp.f32 q2, 0f00000000, q2, big;\n"
        "mul.rn.f32 p, {$r1}, q2;\n"
        "cvt.rn.bf16.f32 h, p;\nmov.b16 z, 0;\nmov.b32 {$w0}, {z, h};\n}",
        write_only_types=[Float32], read_only_args=[x, y])


if SILU_CLAMP:
    _X2_IN = "max.f32 x0, {$r0}, 0fC2B00000;\nmax.f32 x1, {$r1}, 0fC2B00000;\nmov.b64 X, {x0, x1};\n"
    _X2_SEL = ""
else:
    _X2_IN = "mov.f32 x0, {$r0};\nmov.f32 x1, {$r1};\nmov.b64 X, {x0, x1};\n"
    _X2_SEL = ("setp.lt.f32 g0, x0, 0fC2AE0000;\nselp.f32 q0, 0f00000000, q0, g0;\n"
               "setp.lt.f32 g1, x1, 0fC2AE0000;\nselp.f32 q1, 0f00000000, q1, g1;\n")


@cute.jit
def silu_mul_bf16_fast2(x0: Float32, x1: Float32, y0: Float32, y1: Float32):
    """silu_mul_bf16_fast of two (x, y) pairs with the FMAs / adds / multiplies packed as f32x2 (FFMA2 and friends):
    the same IEEE operations lane by lane, so bit-identical (dev/t_silu2.py checks every bf16 x); the saturating FMA,
    the shifts, MUFUs, compares and conversions stay scalar."""
    return cute.arch.inline_ptx(
        "{\n.reg .b64 X, Y, T, J, F, NF, R, SC, E, D, ND, RC, EE, R2, Q, REM, Q2, P;\n"
        ".reg .f32 t0, t1, j0, j1, r0, r1, e0, e1, d0, d1, c0, c1, q0, q1, p0, p1;\n"
        ".reg .b32 b0, b1;\n.reg .b16 h0, h1, z;\n.reg .pred g0, g1;\n.reg .f32 x0, x1;\n"
        ".reg .b64 K00000000, K3F800000, K437C0000, K4B400001, KB2A57060, KBF800000, KBFB8AA3B, K4B40007F;\n"
        "mov.b64 K00000000, {0f00000000, 0f00000000};\n"
        "mov.b64 K3F800000, {0f3F800000, 0f3F800000};\n"
        "mov.b64 K437C0000, {0f437C0000, 0f437C0000};\n"
        "mov.b64 K4B400001, {0f4B400001, 0f4B400001};\n"
        "mov.b64 KB2A57060, {0fB2A57060, 0fB2A57060};\n"
        "mov.b64 KBF800000, {0fBF800000, 0fBF800000};\n"
        "mov.b64 KBFB8AA3B, {0fBFB8AA3B, 0fBFB8AA3B};\n"
        "mov.b64 K4B40007F, {0f4B40007F, 0f4B40007F};\n"
        + _X2_IN +
        # d = 1 + expf(-x) as in _SILU_D
        "fma.rn.f32 t0, x0, 0fBBBB989D, 0f3F000000;\ncvt.sat.f32.f32 t0, t0;\n"
        "fma.rn.f32 t1, x1, 0fBBBB989D, 0f3F000000;\ncvt.sat.f32.f32 t1, t1;\n"
        "mov.b64 T, {t0, t1};\n"
        "fma.rm.f32x2 J, T, K437C0000, K4B400001;\n"
        # -(j - 12583039) as one exact FMA (both integers < 2^24; only the sign of a zero result can differ from the
        # scalar neg(add), and r = x (-log2 e) + that zero then only differs when x = +-0, where e = ex2(+-0) = 1)
        "fma.rn.f32x2 NF, J, KBF800000, K4B40007F;\n"
        "fma.rn.f32x2 R, X, KBFB8AA3B, NF;\n"
        "fma.rn.f32x2 R, X, KB2A57060, R;\n"
        "mov.b64 {j0, j1}, J;\nmov.b32 b0, j0;\nshl.b32 b0, b0, 23;\nmov.b32 b1, j1;\nshl.b32 b1, b1, 23;\n"
        "mov.b64 SC, {b0, b1};\n"
        "mov.b64 {r0, r1}, R;\nex2.approx.ftz.f32 e0, r0;\nex2.approx.ftz.f32 e1, r1;\nmov.b64 E, {e0, e1};\n"
        "fma.rn.f32x2 D, E, SC, K3F800000;\n"
        # IEEE division fast path, as silu_mul_bf16_fast
        "mul.rn.f32x2 ND, D, KBF800000;\n"
        "mov.b64 {d0, d1}, D;\nrcp.approx.ftz.f32 c0, d0;\nrcp.approx.ftz.f32 c1, d1;\nmov.b64 RC, {c0, c1};\n"
        "fma.rn.f32x2 EE, ND, RC, K3F800000;\n"
        "fma.rn.f32x2 R2, RC, EE, RC;\n"
        "fma.rn.f32x2 Q, X, R2, K00000000;\n"
        "fma.rn.f32x2 REM, ND, Q, X;\n"
        "fma.rn.f32x2 Q2, R2, REM, Q;\n"
        "mov.b64 {q0, q1}, Q2;\n"
        + _X2_SEL +
        "mov.b64 Q2, {q0, q1};\nmov.b64 Y, {{$r2}, {$r3}};\n"
        "mul.rn.f32x2 P, Y, Q2;\n"
        "mov.b64 {p0, p1}, P;\n"
        "mov.f32 c0, 0f00000000;\ncvt.rn.bf16x2.f32 {$w0}, p0, c0;\ncvt.rn.bf16x2.f32 {$w1}, p1, c0;\n}",
        write_only_types=[Float32, Float32], read_only_args=[x0, x1, y0, y1])


@cute.jit
def rcp_approx(x: Float32) -> Float32:
    return cute.arch.inline_ptx("rcp.approx.ftz.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x])


@cute.jit
def cvt_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32) -> Uint32:
    """Four floats -> four E4M3 bytes (round to nearest even, saturate to +-448), byte 0 = a."""
    return cute.arch.inline_ptx(
        "{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0};\n"
        "cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2};\nmov.b32 {$w0}, {lo, hi};\n}",
        write_only_types=[Uint32], read_only_args=[a, b, c, d])


@cute.jit
def quant2w(w0: Uint32, w1: Uint32, inv: Float32) -> Uint32:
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
def quant16(w, inv: Float32):
    """Eight bf16x2 words (16 bf16) * inv -> four words of E4M3."""
    return (quant2w(w[0], w[1], inv), quant2w(w[2], w[3], inv), quant2w(w[4], w[5], inv), quant2w(w[6], w[7], inv))


@cute.jit
def f2add(a0: Float32, a1: Float32, b0: Float32, b1: Float32):
    """(a0 + b0, a1 + b1) as one add.rn.f32x2."""
    return cute.arch.inline_ptx(
        "{\n.reg .b64 x, y;\nmov.b64 x, {{$r0}, {$r1}};\nmov.b64 y, {{$r2}, {$r3}};\nadd.rn.f32x2 x, x, y;\n"
        "mov.b64 {{$w0}, {$w1}}, x;\n}", write_only_types=[Float32, Float32], read_only_args=[a0, a1, b0, b1])


@cute.jit
def f2mul(a0: Float32, a1: Float32, b0: Float32, b1: Float32):
    """(a0 * b0, a1 * b1) as one mul.rn.f32x2."""
    return cute.arch.inline_ptx(
        "{\n.reg .b64 x, y;\nmov.b64 x, {{$r0}, {$r1}};\nmov.b64 y, {{$r2}, {$r3}};\nmul.rn.f32x2 x, x, y;\n"
        "mov.b64 {{$w0}, {$w1}}, x;\n}", write_only_types=[Float32, Float32], read_only_args=[a0, a1, b0, b1])


@cute.jit
def f2mul_nl2e(a0: Float32, a1: Float32):
    """(a0 * -fp32(LOG2E), a1 * -fp32(LOG2E))."""
    return cute.arch.inline_ptx(
        "{\n.reg .b64 x, y;\n.reg .f32 c;\nmov.b32 c, 0xbfb8aa3b;\nmov.b64 x, {{$r0}, {$r1}};\nmov.b64 y, {c, c};\n"
        "mul.rn.f32x2 x, x, y;\nmov.b64 {{$w0}, {$w1}}, x;\n}", write_only_types=[Float32, Float32],
        read_only_args=[a0, a1])


@cute.jit
def f2add1(a0: Float32, a1: Float32):
    """(1 + a0, 1 + a1) as one add.rn.f32x2."""
    return cute.arch.inline_ptx(
        "{\n.reg .b64 x, y;\n.reg .f32 c;\nmov.b32 c, 0x3f800000;\nmov.b64 x, {{$r0}, {$r1}};\nmov.b64 y, {c, c};\n"
        "add.rn.f32x2 x, y, x;\nmov.b64 {{$w0}, {$w1}}, x;\n}", write_only_types=[Float32, Float32],
        read_only_args=[a0, a1])


@cute.jit
def f2bf16r(a0: Float32, a1: Float32):
    """(a0, a1) each rounded to BF16 (RNE) and returned as f32."""
    return cute.arch.inline_ptx(
        "{\n.reg .b32 h;\ncvt.rn.bf16x2.f32 h, {$r1}, {$r0};\nshl.b32 {$w0}, h, 16;\nand.b32 {$w1}, h, 0xffff0000;\n}",
        write_only_types=[Float32, Float32], read_only_args=[a0, a1])


@cute.jit
def f2bf16pack(a0: Float32, a1: Float32) -> Uint32:
    """(a0, a1) -> one bf16x2 word (RNE), a0 in the low half."""
    return cute.arch.inline_ptx("cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};", write_only_types=[Uint32],
                                read_only_args=[a0, a1])


@cute.jit
def swiglu_q2(g0: Float32, g1: Float32, u0: Float32, u1: Float32, sc1: Float32, inv2: Float32):
    """Two SwiGLU outputs, pre-quantization: bf16(silu(bf16(g sc1)) bf16(u sc1)) * inv2, bit for bit the baseline's
    bmm_fp8 epilogue -> silu_and_mul -> static_quant_fp8 chain."""
    ga, gb = f2mul(g0, g1, sc1, sc1)
    ua, ub = f2mul(u0, u1, sc1, sc1)
    gr0, gr1 = f2bf16r(ga, gb)
    ur0, ur1 = f2bf16r(ua, ub)
    if cutlass.const_expr(SILU_FAST and SILU2):
        r0, r1 = silu_mul_bf16_fast2(gr0, gr1, ur0, ur1)
    elif cutlass.const_expr(SILU_FAST):
        r0 = silu_mul_bf16_fast(gr0, ur0)
        r1 = silu_mul_bf16_fast(gr1, ur1)
    else:
        r0 = silu_mul_bf16(gr0, ur0)
        r1 = silu_mul_bf16(gr1, ur1)
    return f2mul(r0, r1, inv2, inv2)


@cute.jit
def bf16r1(a: Float32) -> Float32:
    """a rounded to BF16 (RNE), returned as f32 (one F2FP with a zero low half)."""
    # (bf16x2 with a zero partner: ptxas merges two single cvt.rn.bf16.f32 into one pack + two unpacks)
    return cute.arch.inline_ptx("{\n.reg .f32 z;\nmov.f32 z, 0f00000000;\ncvt.rn.bf16x2.f32 {$w0}, {$r0}, z;\n}",
                                write_only_types=[Float32], read_only_args=[a])


@cute.jit
def swiglu_q2b(g0: Float32, g1: Float32, u0: Float32, u1: Float32, sc1: Float32, inv2: Float32):
    """swiglu_q2 with the BF16 roundings of g sc1 / u sc1 done one value at a time (bit-identical, fewer
    instructions than the bf16x2 pack + unpack)."""
    ga, gb = f2mul(g0, g1, sc1, sc1)
    ua, ub = f2mul(u0, u1, sc1, sc1)
    r0, r1 = silu_mul_bf16_fast2(bf16r1(ga), bf16r1(gb), bf16r1(ua), bf16r1(ub))
    return f2mul(r0, r1, inv2, inv2)


@cute.jit
def tmem_ld_gu16(taddr: Int32):
    """Gate lanes (+0) and up lanes (+16) of the warp's quadrant, 16 columns from taddr, with the 16x256b shape:
    tcgen05.ld.16x256b.x2 twice + one wait.  Thread t: regs 0..7 = gate, 8..15 = up, each [lane t/4: cols 2(t%4),
    2(t%4)+1 | lane t/4+8: same | lane t/4: cols 8+2(t%4), +1 | lane t/4+8: same] (dev/t_tmem16.py)."""
    return cute.arch.inline_ptx(
        "tcgen05.ld.sync.aligned.16x256b.x2.b32 {{$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7}}, [{$r0}];\n"
        "tcgen05.ld.sync.aligned.16x256b.x2.b32 {{$w8}, {$w9}, {$w10}, {$w11}, {$w12}, {$w13}, {$w14}, {$w15}}, "
        "[{$r1}];\ntcgen05.wait::ld.sync.aligned;",
        write_only_types=[Float32] * 16, read_only_args=[taddr, taddr + (16 << 16)])


@cute.jit
def tmem_ld_gu16x2(ta: Int32, tb: Int32):
    """tmem_ld_gu16 of two column blocks (ta, tb) under one wait: 32 registers (block a gate / up, block b ...)."""
    return cute.arch.inline_ptx(
        "tcgen05.ld.sync.aligned.16x256b.x2.b32 {{$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7}}, [{$r0}];\n"
        "tcgen05.ld.sync.aligned.16x256b.x2.b32 {{$w8}, {$w9}, {$w10}, {$w11}, {$w12}, {$w13}, {$w14}, {$w15}}, "
        "[{$r1}];\n"
        "tcgen05.ld.sync.aligned.16x256b.x2.b32 {{$w16}, {$w17}, {$w18}, {$w19}, {$w20}, {$w21}, {$w22}, {$w23}}, "
        "[{$r2}];\n"
        "tcgen05.ld.sync.aligned.16x256b.x2.b32 {{$w24}, {$w25}, {$w26}, {$w27}, {$w28}, {$w29}, {$w30}, {$w31}}, "
        "[{$r3}];\ntcgen05.wait::ld.sync.aligned;",
        write_only_types=[Float32] * 32, read_only_args=[ta, ta + (16 << 16), tb, tb + (16 << 16)])


@cute.jit
def st_e4m3_gu16(sa: Int32, q0: Float32, q1: Float32, q2: Float32, q3: Float32, q4: Float32, q5: Float32,
                 q6: Float32, q7: Float32):
    """Eight outputs of a tmem_ld_gu16 block -> E4M3 bytes of sAct [tok][64] at sa + {0, 64, 8, 72, 512, 576, 520,
    584} (tokens c, c+1, c+8, c+9 x columns cl, cl+8)."""
    cute.arch.inline_ptx(
        "{\n.reg .b16 h, k;\n"
        "cvt.rn.satfinite.e4m3x2.f32 h, {$r2}, {$r1};\nst.shared.b8 [{$r0}], h;\nshr.b16 k, h, 8;\n"
        "st.shared.b8 [{$r0}+64], k;\n"
        "cvt.rn.satfinite.e4m3x2.f32 h, {$r4}, {$r3};\nst.shared.b8 [{$r0}+8], h;\nshr.b16 k, h, 8;\n"
        "st.shared.b8 [{$r0}+72], k;\n"
        "cvt.rn.satfinite.e4m3x2.f32 h, {$r6}, {$r5};\nst.shared.b8 [{$r0}+512], h;\nshr.b16 k, h, 8;\n"
        "st.shared.b8 [{$r0}+576], k;\n"
        "cvt.rn.satfinite.e4m3x2.f32 h, {$r8}, {$r7};\nst.shared.b8 [{$r0}+520], h;\nshr.b16 k, h, 8;\n"
        "st.shared.b8 [{$r0}+584], k;\n}",
        read_only_args=[sa, q0, q1, q2, q3, q4, q5, q6, q7])


@cute.jit
def publish_acc(taddr: Int32, wsp: cute.Pointer, r: Int32, pfirst: Int32, NPC: cutlass.Constexpr, NP: cutlass.Constexpr,
                GRP: cutlass.Constexpr = 4):
    """Accumulator pieces p = pfirst .. pfirst + NPC - 1 (< NP) of this thread's row -> workspace [NT / 4][128][4]:
    four (GRP = 2: two) pieces' TMEM loads in flight per wait (out-of-range pieces re-read piece NP - 1 and are not
    stored)."""
    for j0 in cutlass.range_constexpr(0, NPC, GRP):
        ps = [pfirst + j0 + j for j in range(4)]
        pcs = [cutlass.min(pp, NP - 1) for pp in ps]
        if cutlass.const_expr(GRP == 4):
            v = tmem_ld16x4(taddr + 16 * pcs[0], taddr + 16 * pcs[1], taddr + 16 * pcs[2], taddr + 16 * pcs[3])
        else:
            # (the two loads of tmem_ld16x4 with the same piece twice: an x4 load of pieces a, b, a, b)
            v = tmem_ld16x4(taddr + 16 * pcs[0], taddr + 16 * pcs[1], taddr + 16 * pcs[0], taddr + 16 * pcs[1])
        for j in cutlass.range_constexpr(GRP):
            if cutlass.const_expr(j0 + j < NPC):
                if ps[j] < NP:
                    for jj in cutlass.range_constexpr(4):
                        st_global_v4f((wsp + ((4 * ps[j] + jj) * 128 + r) * 4).align(16), v[16 * j + 4 * jj],
                                         v[16 * j + 4 * jj + 1], v[16 * j + 4 * jj + 2], v[16 * j + 4 * jj + 3])


@cute.jit
def preload_acc(paddr: Int32, psrc: cute.Pointer, r: Int32, pfirst: Int32, NPC: cutlass.Constexpr,
             NP: cutlass.Constexpr, GRP: cutlass.Constexpr = 4):
    """Workspace pieces p = pfirst .. pfirst + NPC - 1 (< NP) of this thread's row -> TMEM (then wait::st): the loads
    of four (GRP = 2: two) pieces in flight before their TMEM stores."""
    for j0 in cutlass.range_constexpr(0, NPC, GRP):
        ws = []
        for j in cutlass.range_constexpr(GRP):
            if cutlass.const_expr(j0 + j < NPC):
                p = pfirst + j0 + j
                for jj in cutlass.range_constexpr(4):
                    ws.append(ld_cg_v4f_pred((psrc + ((4 * p + jj) * 128 + r) * 4).align(16), p < NP))
        for j in cutlass.range_constexpr(GRP):
            if cutlass.const_expr(j0 + j < NPC):
                p = pfirst + j0 + j
                if p < NP:
                    w = []
                    for jj in cutlass.range_constexpr(4):
                        for x in cutlass.range_constexpr(4):
                            w.append(ws[4 * j + jj][x])
                    tmem_st16(paddr + 16 * p, w)
    tmem_wait_st()


def t(x, dynamic=False, align=16):
    ct = from_dlpack(x, assumed_align=align)
    return ct.mark_layout_dynamic() if dynamic else ct


class State:
    """Scratch shared by the two kernels on one device."""

    def __init__(self, device):
        # X_q [M, 6144] / act_q [M, 12288] E4M3 (the fused kernel stacks up to NCOPY copies of NT rows; copy 0 = [:M])
        self.xq = torch.zeros((NCOPY * NTMAX, HID), dtype=torch.uint8, device=device)
        self.aq = torch.zeros((NCOPY * NTMAX, INTER), dtype=torch.uint8, device=device)
        self.ws1 = torch.zeros((T1, 128 * NTMAX), dtype=torch.float32, device=device)     # gate|up split-tile partials
        self.ws2 = torch.zeros((2 * GMAX, 128 * NTMAX), dtype=torch.float32, device=device)  # down segment partials
        self.flags = torch.zeros((NFLAGS * FLAG_STRIDE,), dtype=torch.int32, device=device)
        self.stamps = torch.zeros((2, 160 * 48), dtype=torch.int64, device=device)   # FFN_STAMPS=1 profiling
        # FFN_DUMP=1 debugging: the gate|up kernel's projected = bf16(acc s1_in s1_w) [M, 24576]
        self.dbg = torch.zeros((NTMAX if DUMP else 1, 2 * INTER if DUMP else 8), dtype=torch.bfloat16, device=device)


_STATES = {}


def state(device):
    key = (device.type, device.index)
    if key not in _STATES:
        _STATES[key] = State(device)
    return _STATES[key]
