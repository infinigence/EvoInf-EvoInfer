"""Bit-exact replica of FlashInfer's RopeQuantizeKernel<interleave = true> as mla_quantize_and_rope_for_fp8 runs it
(quant scales 1.0; SASS: FMUL.FTZ / FFMA.FTZ, F2FP.SATFINITE.E4M3), plus the KV row store (set_mla_kv_buffer).

    q8[m, h]      = e4m3(absorbed[m, h, 0:512]) | e4m3(rope(query[m, h, 192:256]))
    kv[slot[m]]   = e4m3(key_latent[m, 0:512])  | e4m3(rope(latent[m, 512:576]))
    rope pair j (elements 2j, 2j + 1), c = cos_sin[pos, j], s = cos_sin[pos, 32 + j]:
        y[2j]     = fma(x[2j], c, -(x[2j + 1] * s))
        y[2j + 1] = fma(x[2j], s, x[2j + 1] * c)

One CTA (256 threads) per row.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import fp, ptx


@cute.jit
def rope_pair(xe: Float32, xo: Float32, c: Float32, s: Float32):
    ye = fp.fma_ftz(xe, c, -fp.mul_ftz(xo, s))
    yo = fp.fma_ftz(xe, s, fp.mul_ftz(xo, c))
    return ye, yo


@cute.jit
def e4m3x2(lo: Float32, hi: Float32) -> Int32:
    """Two FP32 -> two satfinite RNE E4M3 bytes (lo in the low byte), as the low 16 bits."""
    return cute.arch.inline_ptx(
        "{ .reg .b16 h; .reg .f32 a, b; mov.f32 a, {$r0}; mov.f32 b, {$r1}; cvt.rn.satfinite.e4m3x2.f32 h, b, a; "
        "cvt.u32.u16 {$w0}, h; }", write_only_types=[Int32], read_only_args=[lo, hi])


class RopeQuant:
    """absorbed [M, 8, 512] (row stride lda), query [M, 2048] (stride ldq), key_latent [M, 512] (stride ldk),
    latent rope = qkv[:, 2560:2576] (qkv row stride ldl, pointer at column 2560), positions / slots int64 [M],
    cos_sin FP32 [*, 64]; q8 [M, 8, 576]; kv pool rows of 576 bytes."""

    @cute.jit
    def __call__(self, dummy: cute.Tensor, absorbed: Int64, lda: Int32, query: Int64, ldq: Int32, klat: Int64,
                 ldk: Int32, krope: Int64, ldl: Int32, pos: Int64, slots: Int64, cos_sin: Int64, q8: Int64,
                 kv: Int64, M: Int32, stream):
        self.kernel(absorbed, lda, query, ldq, klat, ldk, krope, ldl, pos, slots, cos_sin, q8, kv).launch(
            grid=[M, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, absorbed: Int64, lda: Int32, query: Int64, ldq: Int32, klat: Int64, ldk: Int32, krope: Int64,
               ldl: Int32, pos: Int64, slots: Int64, cos_sin: Int64, q8: Int64, kv: Int64):
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        p = ptx.ld_b64(pos + Int64(m) * 8)
        slot = ptx.ld_b64(slots + Int64(m) * 8)
        qrow = q8 + Int64(m) * (8 * 576)
        krow = kv + slot * 576
        # ---- q nope: thread t = head t // 32, elements 16 (t % 32) .. + 15
        h = t // 32
        e0 = (t % 32) * 16
        src = absorbed + (Int64(m) * Int64(lda) + Int64(h * 512 + e0)) * 2
        a0, a1, a2, a3 = ptx.ld_v4(src)
        b0, b1, b2, b3 = ptx.ld_v4(src + 16)
        ws = [a0, a1, a2, a3, b0, b1, b2, b3]
        o = []
        for i in cutlass.range_constexpr(4):
            lo = e4m3x2(ptx.bf16x2_lo(ws[2 * i]), ptx.bf16x2_hi(ws[2 * i]))
            hi = e4m3x2(ptx.bf16x2_lo(ws[2 * i + 1]), ptx.bf16x2_hi(ws[2 * i + 1]))
            o.append(lo | (hi << 16))
        ptx.st_v4(qrow + Int64(h * 576 + e0), o[0], o[1], o[2], o[3])
        # ---- q rope: thread t = head t // 32, pair j = t % 32
        j = t % 32
        c = ptx.ld_f32(cos_sin + (p * 64 + Int64(j)) * 4)
        s = ptx.ld_f32(cos_sin + (p * 64 + Int64(32 + j)) * 4)
        w = ptx.ld_b32(query + (Int64(m) * Int64(ldq) + Int64(h * 256 + 192 + 2 * j)) * 2)
        ye, yo = rope_pair(ptx.bf16x2_lo(w), ptx.bf16x2_hi(w), c, s)
        ptx.st_b16(qrow + Int64(h * 576 + 512 + 2 * j), e4m3x2(ye, yo))
        # ---- k nope: thread t = elements 2t, 2t + 1
        wk = ptx.ld_b32(klat + (Int64(m) * Int64(ldk) + Int64(2 * t)) * 2)
        ptx.st_b16(krow + Int64(2 * t), e4m3x2(ptx.bf16x2_lo(wk), ptx.bf16x2_hi(wk)))
        # ---- k rope: threads 0..31 = pair t
        if t < 32:
            wr = ptx.ld_b32(krope + (Int64(m) * Int64(ldl) + Int64(2 * t)) * 2)
            ke, ko = rope_pair(ptx.bf16x2_lo(wr), ptx.bf16x2_hi(wr), c, s)
            ptx.st_b16(krow + Int64(512 + 2 * t), e4m3x2(ke, ko))
