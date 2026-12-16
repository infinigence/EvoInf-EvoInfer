"""    LatentNorms   per row m (one 256-thread CTA): u [M, 2624], BF16 in the default path (ordered qkv split sum) ->
                    ql[m]  = bf16(rmsnorm(q_a) * q_a_norm)                            (Q-B's input)
                    kv[loc[m]] = the flashmla_kv FP8 row of k = bf16(rmsnorm(kv_a) * kv_a_norm), k_pe = rope(k_rope):
                             bytes [0, 512) e4m3(k / s_t) per 128-tile t, [512, 528) the 4 FP32 s_t = amax_t / 448,
                             [528, 656) the 64 BF16 RoPE'd k_pe values -- SGLang's quantize_k_cache_separate +
                             set_mla_kv_buffer (slot 0, the reserved padding slot, is never written)
                  BF16 u is rearmed to -0.0 after all row readers finish. For M <= 16 the qkv GEMM sanitizes
                  negative zero and this kernel polls each word before its final PDL completion wait. Larger
                  widths wait for the producer first. The optional FP32 reduction input is rounded and re-zeroed.
"""
from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64

from . import norm

KV_ROW = 656                                    # the pool row: 512 e4m3 + 4 fp32 scales + 64 bf16
FP8_MAX = 448.0
# four FP32 -> one word of four E4M3 bytes (byte i = value i), saturating
PACK4_E4M3 = ("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0};\n"
              "cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2};\nmov.b32 {$w0}, {lo, hi};\n}")
PACK_BF16X2 = "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};"        # lo half = $r0


def fake_flat(dtype, n=None, align=16):
    n = cute.sym_int() if n is None else n
    return cute.runtime.make_fake_compact_tensor(dtype, (n,), stride_order=(0,), assumed_align=align)


def compile_obj(obj, *fakes):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(obj, *fakes, stream, options='--enable-tvm-ffi')


@cute.jit
def _f32_bits(x: Float32) -> Int32:
    return cute.arch.inline_ptx("mov.b32 {$w0}, {$r0};", write_only_types=[Int32], read_only_args=[x])


@cute.jit
def _has_sent2(w: Int32) -> Int32:
    """1 if either BF16 half of w is -0.0 (the Lamport sentinel)."""
    lo = w & Int32(0xFFFF)
    hi = (w >> Int32(16)) & Int32(0xFFFF)
    r = Int32(0)
    if (lo == Int32(0x8000)) | (hi == Int32(0x8000)):
        r = Int32(1)
    return r


@cute.jit
def _poll_v4(a: Int64):
    """One 16-byte chunk (8 BF16) polled until no -0.0 is left; the last load is the data."""
    w0, w1, w2, w3 = cute.arch.inline_ptx("ld.relaxed.gpu.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                          write_only_types=[Int32] * 4, read_only_args=[a])
    while (_has_sent2(w0) | _has_sent2(w1) | _has_sent2(w2) | _has_sent2(w3)) != Int32(0):
        w0, w1, w2, w3 = cute.arch.inline_ptx("ld.relaxed.gpu.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                              write_only_types=[Int32] * 4, read_only_args=[a])
    return w0, w1, w2, w3


@cute.jit
def _bf16_lo(w: Int32) -> Float32:
    return (w << Int32(16)).bitcast(Float32)


@cute.jit
def _bf16_hi(w: Int32) -> Float32:
    return (w & Int32(-65536)).bitcast(Float32)


@cute.jit
def _unpack8(q4, x):
    for i in cutlass.range_constexpr(4):
        x[2 * i] = _bf16_lo(q4[i]).to(BFloat16)
        x[2 * i + 1] = _bf16_hi(q4[i]).to(BFloat16)


class LatentNorms:
    def __init__(self, eps: float, q_lora: int = 2048, kv_lora: int = 512, rope: int = 64, bf16_in: bool = False,
                 kv_prefetch: bool = False, poll: bool = False):
        self.poll = bool(poll)
        assert not poll or bf16_in
        # bf16_in: u is the qkv GEMM's BF16 output; rearm it to -0.0 after every reader finishes.
        # kv_prefetch: CTA m first issues L2 prefetches of the pool rows of row m's seed (the attention's KV, a graph
        # input -- no producer in this call: the step's own row is not in the seed), well ahead of the attention
        self.kv_prefetch = bool(kv_prefetch)
        assert q_lora == 256 * 8 and kv_lora == 64 * 8 and rope == 64
        self.eps, self.q_lora, self.kv_lora, self.rope = float(eps), q_lora, kv_lora, rope
        self.width = q_lora + kv_lora + rope
        self.bf16_in = bool(bf16_in)

    @cute.jit
    def __call__(self, u: cute.Tensor, qn: cute.Tensor, kn: cute.Tensor, cs: cute.Tensor, pos: cute.Tensor,
                 loc: cute.Tensor, ql: cute.Tensor, kv: cute.Tensor, sel: cute.Tensor, rows: Int32, stream):
        self.kernel(u, qn, kn, cs, pos, loc, ql, kv, sel).launch(
            grid=[rows, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, u: cute.Tensor, qn: cute.Tensor, kn: cute.Tensor, cs: cute.Tensor, pos: cute.Tensor,
               loc: cute.Tensor, ql: cute.Tensor, kv: cute.Tensor, sel: cute.Tensor):
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.kv_prefetch):
            kvp = kv.iterator.toint()
            for i in cutlass.range_constexpr(2048 // 256):
                v = sel[m * 2048 + t + 256 * i]
                if v >= Int32(0):
                    cute.arch.inline_ptx("{ .reg .u64 g; cvta.to.global.u64 g, {$r0}; "
                                         "cp.async.bulk.prefetch.L2.global [g], 656; }",
                                         read_only_args=[kvp + v.to(Int64) * Int64(KV_ROW)])
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        buf_q = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        buf_k = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        is_k = t < 64
        tk = t if is_k else (t & 63)
        jr = (t - 64) & 31                                   # rope pair of threads 64 .. 95
        # norm weights, the row's slot / position and its cos / sin have no producer in this chain: before the wait
        wqv = cute.make_rmem_tensor((8,), BFloat16)
        cute.autovec_copy(cute.make_tensor((qn.iterator + t * 8).align(16), cute.make_layout((8,))), wqv)
        wkv = cute.make_rmem_tensor((8,), BFloat16)
        cute.autovec_copy(cute.make_tensor((kn.iterator + tk * 8).align(16), cute.make_layout((8,))), wkv)
        slot = loc[m].to(Int64)
        p = pos[m].to(Int32)
        cosv = cs[p * self.rope + jr]
        sinv = cs[p * self.rope + self.rope // 2 + jr]
        if cutlass.const_expr(not self.poll):
            cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        ubase = m * self.width
        xq = cute.make_rmem_tensor((8,), BFloat16)
        xk = cute.make_rmem_tensor((8,), BFloat16)
        xr32 = cute.make_rmem_tensor((2,), Float32)
        ub = u.iterator.toint()
        aq = ub + ((ubase + t * 8) * 2).to(Int64)
        ak = ub + ((ubase + self.q_lora + tk * 8) * 2).to(Int64)
        ar = ub + ((ubase + self.q_lora + self.kv_lora + 2 * jr) * 2).to(Int64)
        if cutlass.const_expr(self.poll):
            # every chunk until no BF16 -0.0 is left (relaxed gpu-scope loads: the qkv GEMM's stores on this GPU)
            q4 = _poll_v4(aq)
            k4 = _poll_v4(ak)
            r1 = cute.arch.inline_ptx("ld.relaxed.gpu.global.b32 {$w0}, [{$r0}];", write_only_types=[Int32],
                                      read_only_args=[ar])
            while _has_sent2(r1) != Int32(0):
                r1 = cute.arch.inline_ptx("ld.relaxed.gpu.global.b32 {$w0}, [{$r0}];", write_only_types=[Int32],
                                          read_only_args=[ar])
            _unpack8(q4, xq)
            _unpack8(k4, xk)
            xr32[0] = _bf16_lo(r1)
            xr32[1] = _bf16_hi(r1)
        elif cutlass.const_expr(self.bf16_in):
            cute.autovec_copy(cute.make_tensor((u.iterator + (ubase + t * 8)).align(16), cute.make_layout((8,))), xq)
            cute.autovec_copy(cute.make_tensor((u.iterator + (ubase + self.q_lora + tk * 8)).align(16),
                                               cute.make_layout((8,))), xk)
            xr16 = cute.make_rmem_tensor((2,), BFloat16)
            cute.autovec_copy(cute.make_tensor((u.iterator + (ubase + self.q_lora + self.kv_lora + 2 * jr)).align(4),
                                               cute.make_layout((2,))), xr16)
            xr32[0] = xr16[0].to(Float32)
            xr32[1] = xr16[1].to(Float32)
        else:
            zero8 = cute.make_rmem_tensor((8,), Float32)
            zero8.fill(0.0)
            xq32 = cute.make_rmem_tensor((8,), Float32)
            uq = cute.make_tensor((u.iterator + (ubase + t * 8)).align(32), cute.make_layout((8,)))
            cute.autovec_copy(uq, xq32)
            xk32 = cute.make_rmem_tensor((8,), Float32)
            uk = cute.make_tensor((u.iterator + (ubase + self.q_lora + tk * 8)).align(32), cute.make_layout((8,)))
            cute.autovec_copy(uk, xk32)
            ur = cute.make_tensor((u.iterator + (ubase + self.q_lora + self.kv_lora + 2 * jr)).align(8),
                                  cute.make_layout((2,)))
            cute.autovec_copy(ur, xr32)
            for c in cutlass.range_constexpr(8):
                xq[c] = xq32[c].to(BFloat16)
                xk[c] = xk32[c].to(BFloat16)
            cute.autovec_copy(zero8, uq)                     # re-arm u for the next call's split-K reds
            if is_k:
                cute.autovec_copy(zero8, uk)
            if (t >= 64) & (t < 96):
                zero2 = cute.make_rmem_tensor((2,), Float32)
                zero2.fill(0.0)
                cute.autovec_copy(zero2, ur)
        sq = norm.sumsq8([xq[c].to(Float32) for c in range(8)])
        sk = norm.sumsq8([xk[c].to(Float32) for c in range(8)])
        sk = sk if is_k else Float32(0.0)
        wq = cute.arch.warp_reduction(sq, operator.add)
        wk = cute.arch.warp_reduction(sk, operator.add)
        if lane == 0:
            buf_q[warp] = wq
            buf_k[warp] = wk
        cute.arch.barrier()
        if cutlass.const_expr(self.bf16_in):
            sw = Int32(-2147450880)
            cute.arch.inline_ptx("st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                                 read_only_args=[aq, sw, sw, sw, sw])
            if is_k:
                cute.arch.inline_ptx("st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                                     read_only_args=[ak, sw, sw, sw, sw])
            if (t >= 64) & (t < 96):
                cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};", read_only_args=[ar, sw])
        # sgl_kernel rmsnorm (FlashInfer RMSNormKernel): q 256 threads / 8 warps, kv 64 threads / 2 warps
        totq = norm.cross_warps(buf_q, 8, lane)
        totk = norm.cross_warps(buf_k, 2, lane)
        rq = norm.rstd(totq, self.q_lora, Float32(self.eps))
        rk = norm.rstd(totk, self.kv_lora, Float32(self.eps))
        yq = cute.make_rmem_tensor((8,), BFloat16)
        for c in cutlass.range_constexpr(8):
            yq[c] = ((xq[c].to(Float32) * rq) * wqv[c].to(Float32)).to(BFloat16)
        cute.autovec_copy(yq, cute.make_tensor((ql.iterator + (m * self.q_lora + t * 8)).align(16),
                                               cute.make_layout((8,))))
        rowb = slot * Int64(KV_ROW)                          # byte offset of the pool row (64-bit: pools > 2 GB)
        kvb = kv.iterator
        write = slot != Int64(0)                             # slot 0: SGLang's reserved padding slot, never written
        # ---- k latent: bf16 rmsnorm output, then the 128-tile quantization (threads 16 t' .. 16 t' + 15: tile t')
        yk = cute.make_rmem_tensor((8,), Float32)
        amax = Float32(0.0)
        for c in cutlass.range_constexpr(8):
            yk[c] = ((xk[c].to(Float32) * rk) * wkv[c].to(Float32)).to(BFloat16).to(Float32)
            amax = cute.arch.fmax(amax, cute.math.absf(yk[c]))
        for o in cutlass.range_constexpr(4):                 # max over the 16 threads of the tile (half-warp)
            amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << o))
        s_t = amax / Float32(FP8_MAX)                       # IEEE division (fastmath off), as SGLang's
        inv = Float32(1.0) / s_t
        if is_k:
            w0 = Int32(0)
            w1 = Int32(0)
            if amax > Float32(0.0):
                w0 = cute.arch.inline_ptx(PACK4_E4M3, write_only_types=[Int32], read_only_args=[
                    yk[0] * inv, yk[1] * inv, yk[2] * inv, yk[3] * inv])
                w1 = cute.arch.inline_ptx(PACK4_E4M3, write_only_types=[Int32], read_only_args=[
                    yk[4] * inv, yk[5] * inv, yk[6] * inv, yk[7] * inv])
            if write:
                cute.arch.inline_ptx("st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};",
                                     read_only_args=[(kvb + (rowb + Int64(tk * 8))).toint(), w0, w1])
                if (t & 15) == 0:
                    cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};", read_only_args=[
                        (kvb + (rowb + Int64(512 + 4 * (t // 16)))).toint(), _f32_bits(s_t)])
        # ---- k rope: interleaved pairs (non-NeoX), bf16 out
        if (t >= 64) & (t < 96):
            x0 = xr32[0].to(BFloat16).to(Float32)
            x1 = xr32[1].to(BFloat16).to(Float32)
            if write:
                pr = cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32], read_only_args=[
                    x0 * cosv - x1 * sinv, x1 * cosv + x0 * sinv])
                cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};", read_only_args=[
                    (kvb + (rowb + Int64(528 + 4 * jr))).toint(), pr])
        if cutlass.const_expr(self.poll):
            cute.arch.griddepcontrol_wait()                  # the chain's transitive completion
