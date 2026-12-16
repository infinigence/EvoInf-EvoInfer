"""Per-row elementwise stages of the block (CuTe-DSL, SIMT):

FrontKernel (after the q_a | kv_a | wk | gates GEMM, one CTA per row):
  * q latent RMSNorm -> BF16 q_lat (the Q-B / wq_b GEMM input)
  * kv latent RMSNorm -> BF16 -> FP8 and k rope (interleaved pairs, FP32) -> FP8: the packed MLA KV row at the row's slot
  * index key: LayerNorm (FP32) + rope of the first 64 dims, rounded to BF16, one FP32 scale max(1e-4, amax) / 448, FP8,
    stored in the paged index cache at the row's slot (SGLang fused_k_indexer_norm_rope_store's arithmetic)
  * zeroes the row's selection state (histograms + counters) for the score pass / select of this call

PrepKernel (after the w_kc absorption GEMM, one CTA per row):
  * index query: rope of the first 64 dims, per-head FP32 scale max(1e-4, amax) / 448, FP8 rows [m * 32 + h, 128];
    gates[m, h] = gate_w * gate_scale * scale (SGLang fused_q_indexer_rope_first_quant's arithmetic)
  * MLA query: FP8(absorbed) | FP8(rope(q_rope)), scale 1, written in the lane-packed B-fragment order of the
    attention kernel's mma.sync m16n8k32 (packed_act_index)
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Int64

from . import fp
from .common import WARP, FP8_MAX

# u (the first GEMM's output) columns
Q_LORA, KV_LORA, ROPE = 2048, 512, 64
U_IK = Q_LORA + KV_LORA + ROPE          # 2624: index key (128)
U_GW = U_IK + 128                       # 2752: gate weights (32)
U_WIDTH = U_GW + 32                     # 2784
V_WIDTH = 8 * 256 + 32 * 128            # 6144: q_b (8 heads x 192 nope | 64 rope) | wq_b (32 heads x 128)
KV_ROW = 576
PAGE = 64
PAGE_BYTES = PAGE * 132

# per-row selection state (Int32): level-0 histogram (4096 bins of key >> 20) | [out | cand counters, b0, ..] |
# coarse histogram (64 bins of key >> 26, the sums of 64 consecutive level-0 bins)
HB0 = 4096
ST_BASE = HB0
ST_OUT, ST_CAND, ST_B0 = 0, 1, 2
ST_COARSE = HB0 + 16
STATE_STRIDE = HB0 + 16 + 64


@cute.jit
def packed_act_index(row: Int32, k: Int32) -> Int32:
    """Byte index of element (row, k) of an 8-row FP8 B operand of mma.sync m16n8k32, stored in lane order."""
    kk = k & 31
    lane = ((kk & 15) >> 2) + 4 * row
    return ((k >> 5) * WARP + lane) * 8 + (kk & 3) + 4 * (kk >> 4)


class FrontKernel:
    THREADS = 256

    def __init__(self, eps: float, ln_eps: float):
        self.eps, self.ln_eps = float(eps), float(ln_eps)

    @cute.jit
    def __call__(self, u: cute.Tensor, nw: cute.Tensor, lnw: cute.Tensor, lnb: cute.Tensor, cos_sin: cute.Tensor,
                 pos: cute.Tensor, slots: cute.Tensor, ql: cute.Tensor, kv8: cute.Tensor, ix8: cute.Tensor,
                 ixf: cute.Tensor, state: cute.Tensor, M: Int32, stream):
        self.kernel(u, nw, lnw, lnb, cos_sin, pos, slots, ql, kv8, ix8, ixf, state).launch(
            grid=[M, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, u: cute.Tensor, nw: cute.Tensor, lnw: cute.Tensor, lnb: cute.Tensor, cos_sin: cute.Tensor,
               pos: cute.Tensor, slots: cute.Tensor, ql: cute.Tensor, kv8: cute.Tensor, ix8: cute.Tensor,
               ixf: cute.Tensor, state: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = cutlass.utils.SmemAllocator()
        buf_q = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        buf_k = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        p = pos[m].to(Int32)
        slot = slots[m]
        # ---- before the PDL wait: nothing here depends on the predecessor (qkvw). The selection state was last read
        # by the previous call's finish, which completed before this grid could launch (qkvw triggers only after its
        # own wait); the norm weights / rope table are inputs.
        z4 = cute.make_rmem_tensor((4,), Int32)
        z4.fill(0)
        for i in cutlass.range_constexpr((STATE_STRIDE // 4 + self.THREADS - 1) // self.THREADS):
            j = i * self.THREADS + tid
            if j < STATE_STRIDE // 4:
                cute.autovec_copy(z4, cute.make_tensor((state.iterator + (m * STATE_STRIDE + j * 4)).align(16),
                                                       cute.make_layout((4,))))
        wq = cute.make_rmem_tensor((8,), Float32)
        cute.autovec_copy(cute.make_tensor((nw.iterator + tid * 8).align(16), cute.make_layout((8,))), wq)
        wk0 = nw[Q_LORA + tid * 2]
        wk1 = nw[Q_LORA + tid * 2 + 1]
        rc = cos_sin[p * ROPE + (lane & 31)]
        rs = cos_sin[p * ROPE + 32 + (lane & 31)]
        lw = cute.make_rmem_tensor((4,), Float32)
        lb = cute.make_rmem_tensor((4,), Float32)
        cute.autovec_copy(cute.make_tensor((lnw.iterator + lane * 4).align(16), cute.make_layout((4,))), lw)
        cute.autovec_copy(cute.make_tensor((lnb.iterator + lane * 4).align(16), cute.make_layout((4,))), lb)
        ci = (lane & 15) * 2
        fxr = cos_sin[p * ROPE + ci]
        fxi = cos_sin[p * ROPE + 32 + ci]
        fyr = cos_sin[p * ROPE + ci + 1]
        fyi = cos_sin[p * ROPE + 32 + ci + 1]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        ubase = m * U_WIDTH
        if warp == 0:
            sqs = []
            for b in cutlass.range_constexpr(Q_LORA // 256):
                xb = cute.make_rmem_tensor((8,), BFloat16)
                cute.autovec_copy(cute.make_tensor((u.iterator + (ubase + b * 256 + lane * 8)).align(16),
                                                   cute.make_layout((8,))), xb)
                for v in cutlass.range_constexpr(8):
                    xf = xb[v].to(Float32)
                    sqs.append(fp.mul(xf, xf))
            sq = fp.bfly_sum(fp.chain_sum(sqs))
            if lane == 0:
                buf_q[0] = fp.rsqrt_approx_ftz(fp.fma_imm2(sq, 1.0 / Q_LORA, self.eps))
        if warp == 1:
            sks = []
            for b in cutlass.range_constexpr(KV_LORA // 256):
                xb = cute.make_rmem_tensor((8,), BFloat16)
                cute.autovec_copy(cute.make_tensor((u.iterator + (ubase + Q_LORA + b * 256 + lane * 8)).align(16),
                                                   cute.make_layout((8,))), xb)
                for v in cutlass.range_constexpr(8):
                    xf = xb[v].to(Float32)
                    sks.append(fp.mul(xf, xf))
            sk = fp.bfly_sum(fp.chain_sum(sks))
            if lane == 0:
                buf_k[0] = fp.rsqrt_approx_ftz(fp.fma_imm2(sk, 1.0 / KV_LORA, self.eps))
        # ---- index key: warp 2, lane l owns dims 4l .. 4l + 3 (sglang fused_k_indexer_norm_rope_store's SASS:
        # LayerNorm with the mean folded into fma(sum, -1/128, x), an FMA chain of the centred squares, butterflies
        # 16..1, rsqrt.approx, fma(c * rstd, gamma, beta); rope; BF16 rounding; div.rn / rcp.rn act quant)
        if warp == 2:
            xv = cute.make_rmem_tensor((4,), BFloat16)
            cute.autovec_copy(cute.make_tensor((u.iterator + (ubase + U_IK + lane * 4)).align(8), cute.make_layout((4,))), xv)
            d0 = xv[0].to(Float32)
            d1 = xv[1].to(Float32)
            d2 = xv[2].to(Float32)
            d3 = xv[3].to(Float32)
            s1 = fp.bfly_sum(fp.add(fp.add(fp.add(fp.add_imm(d0, 0.0), d1), d2), d3), masks=(16, 8, 4, 2, 1))
            c0 = fp.fma_imm(s1, -1.0 / 128, d0)
            c1 = fp.fma_imm(s1, -1.0 / 128, d1)
            c2 = fp.fma_imm(s1, -1.0 / 128, d2)
            c3 = fp.fma_imm(s1, -1.0 / 128, d3)
            s2 = fp.bfly_sum(fp.fma(c3, c3, fp.fma(c2, c2, fp.fma(c1, c1, fp.mul(c0, c0)))), masks=(16, 8, 4, 2, 1))
            inv_std = fp.rsqrt_approx(fp.fma_imm2(s2, 1.0 / 128, self.ln_eps))
            d0 = fp.fma(fp.mul(c0, inv_std), lw[0], lb[0])
            d1 = fp.fma(fp.mul(c1, inv_std), lw[1], lb[1])
            d2 = fp.fma(fp.mul(c2, inv_std), lw[2], lb[2])
            d3 = fp.fma(fp.mul(c3, inv_std), lw[3], lb[3])
            if lane < 16:
                r0, r1 = fp.rope_pair(d0, d1, fxr, fxi)
                r2, r3 = fp.rope_pair(d2, d3, fyr, fyi)
                d0, d1, d2, d3 = r0, r1, r2, r3
            d0 = d0.to(BFloat16).to(Float32)
            d1 = d1.to(BFloat16).to(Float32)
            d2 = d2.to(BFloat16).to(Float32)
            d3 = d3.to(BFloat16).to(Float32)
            amax = cute.arch.fmax(cute.arch.fmax(cute.math.absf(d0), cute.math.absf(d1)),
                                  cute.arch.fmax(cute.math.absf(d2), cute.math.absf(d3)))
            amax = cute.arch.warp_redux_sync(amax, "fmax")
            scale, inv = fp.fp8_scale(amax)
            pg = (slot >> 6).to(Int32)
            rw = (slot & 63).to(Int32)
            kq = cute.make_rmem_tensor((4,), Float8E4M3FN)
            kq[0] = fp.mul(d0, inv).to(Float8E4M3FN)
            kq[1] = fp.mul(d1, inv).to(Float8E4M3FN)
            kq[2] = fp.mul(d2, inv).to(Float8E4M3FN)
            kq[3] = fp.mul(d3, inv).to(Float8E4M3FN)
            cute.autovec_copy(kq, cute.make_tensor((ix8.iterator + (pg * PAGE_BYTES + rw * 128 + lane * 4)).align(4),
                                                   cute.make_layout((4,))))
            if lane == 0:
                ixf[pg * (PAGE_BYTES // 4) + PAGE * 32 + rw] = scale
        cute.arch.barrier()
        rq = buf_q[0]
        rk = buf_k[0]
        # ---- q latent: thread t owns columns 8t .. 8t + 7; y = bf16((x * rstd) * w)
        xq = cute.make_rmem_tensor((8,), BFloat16)
        cute.autovec_copy(cute.make_tensor((u.iterator + (ubase + tid * 8)).align(16), cute.make_layout((8,))), xq)
        yq = cute.make_rmem_tensor((8,), BFloat16)
        for i in cutlass.range_constexpr(8):
            yq[i] = fp.mul(fp.mul(xq[i].to(Float32), rq), wq[i]).to(BFloat16)
        cute.autovec_copy(yq, cute.make_tensor((ql.iterator + (m * Q_LORA + tid * 8)).align(16), cute.make_layout((8,))))
        # ---- kv latent: thread t owns columns 2t, 2t + 1 -> FP8(bf16 key latent) (FlashInfer mla_rope_quantize_fp8,
        # quant scale 1)
        xk0 = u[ubase + Q_LORA + tid * 2].to(Float32)
        xk1 = u[ubase + Q_LORA + tid * 2 + 1].to(Float32)
        kvrow = kv8.iterator + slot * KV_ROW
        kvp = cute.make_rmem_tensor((2,), Float8E4M3FN)
        kvp[0] = fp.mul(fp.mul(xk0, rk), wk0).to(BFloat16).to(Float32).to(Float8E4M3FN)
        kvp[1] = fp.mul(fp.mul(xk1, rk), wk1).to(BFloat16).to(Float32).to(Float8E4M3FN)
        cute.autovec_copy(kvp, cute.make_tensor((kvrow + tid * 2).align(2), cute.make_layout((2,))))
        # ---- k rope: warp 0, lane j owns the pair (2j, 2j + 1) (FlashInfer's .ftz rotation)
        if warp == 0:
            xr = u[ubase + Q_LORA + KV_LORA + lane * 2].to(Float32)
            xi = u[ubase + Q_LORA + KV_LORA + lane * 2 + 1].to(Float32)
            e0, e1 = fp.rope_pair_ftz(xr, xi, rc, rs)
            rp = cute.make_rmem_tensor((2,), Float8E4M3FN)
            rp[0] = e0.to(Float8E4M3FN)
            rp[1] = e1.to(Float8E4M3FN)
            cute.autovec_copy(rp, cute.make_tensor((kvrow + KV_LORA + lane * 2).align(2), cute.make_layout((2,))))


class PrepKernel:
    THREADS = 256
    H = 8

    def __init__(self, gate_scale: float):
        self.gate_scale = float(gate_scale)

    @cute.jit
    def __call__(self, u: cute.Tensor, v: cute.Tensor, absorbed: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
                 iq8: cute.Tensor, gates: cute.Tensor, q8p: cute.Tensor, M: Int32, stream):
        self.kernel(u, v, absorbed, cos_sin, pos, iq8, gates, q8p).launch(
            grid=[M, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, u: cute.Tensor, v: cute.Tensor, absorbed: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor,
               iq8: cute.Tensor, gates: cute.Tensor, q8p: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        p = pos[m].to(Int32)
        cb = p * ROPE
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        # ---- index query: warp w owns heads w, w + 8, w + 16, w + 24; lane l owns dims 4l .. 4l + 3
        for hh in cutlass.range_constexpr(4):
            h = warp + hh * 8
            xv = cute.make_rmem_tensor((4,), BFloat16)
            cute.autovec_copy(cute.make_tensor((v.iterator + (m * V_WIDTH + 2048 + h * 128 + lane * 4)).align(8),
                                               cute.make_layout((4,))), xv)
            d = cute.make_rmem_tensor((4,), Float32)
            for i in cutlass.range_constexpr(4):
                d[i] = xv[i].to(Float32)
            if lane < 16:
                fxr = cos_sin[cb + lane * 2]
                fxi = cos_sin[cb + 32 + lane * 2]
                fyr = cos_sin[cb + lane * 2 + 1]
                fyi = cos_sin[cb + 32 + lane * 2 + 1]
                x_r, x_i, y_r, y_i = d[0], d[1], d[2], d[3]
                d[0] = x_r * fxr - x_i * fxi
                d[1] = x_r * fxi + x_i * fxr
                d[2] = y_r * fyr - y_i * fyi
                d[3] = y_r * fyi + y_i * fyr
            amax = Float32(0.0)
            for i in cutlass.range_constexpr(4):
                amax = cute.arch.fmax(amax, cute.math.absf(d[i]))
            amax = cute.arch.warp_redux_sync(amax, "fmax")
            amax = amax if amax > Float32(1e-4) else Float32(1e-4)
            scale = amax / Float32(FP8_MAX)
            inv = Float32(1.0) / scale
            qq = cute.make_rmem_tensor((4,), Float8E4M3FN)
            for i in cutlass.range_constexpr(4):
                qq[i] = (d[i] * inv).to(Float8E4M3FN)
            cute.autovec_copy(qq, cute.make_tensor((iq8.iterator + ((m * 32 + h) * 128 + lane * 4)).align(4),
                                                   cute.make_layout((4,))))
            if lane == 0:
                gw = u[m * U_WIDTH + U_GW + h].to(Float32)
                gates[m * 32 + h] = gw * Float32(self.gate_scale) * scale
        # ---- MLA query: FP8(absorbed) | FP8(rope(q_rope)), lane-packed per row
        for i in cutlass.range_constexpr((self.H * KV_ROW) // self.THREADS):
            e = i * self.THREADS + tid
            h = e // KV_ROW
            t = e - h * KV_ROW
            val = Float32(0.0)
            if t < KV_LORA:
                val = absorbed[(m * self.H + h) * KV_LORA + t].to(Float32)
            else:
                rc = t - KV_LORA
                j = rc >> 1
                qb = m * V_WIDTH + h * 256 + 192 + j * 2
                xr = v[qb].to(Float32)
                xi = v[qb + 1].to(Float32)
                c = cos_sin[cb + j]
                s = cos_sin[cb + 32 + j]
                val = (xr * c - xi * s) if (rc & 1) == 0 else (xr * s + xi * c)
            q8p[m * (self.H * KV_ROW) + packed_act_index(h, t)] = val.to(Float8E4M3FN)


class PrepRole:
    """PrepKernel's work as 'role' warps inside the w_kc GEMM launch (the absorbed FP8 MLA query itself is written by
    that GEMM's epilogue). Role warp (m, half), half in {0, 1}:
      * index query heads half * 16 .. + 15 of row m: rope of the first 64 dims, per-head FP32 scale
        max(1e-4, amax) / 448, FP8 rows [m * 32 + h, 128], gates[m, h] = gate_w * gate_scale * scale;
      * MLA query rope of heads half * 4 .. + 3: FP8(rope(q_rope)) into the lane-packed query (dims 512..575).
    All of a warp's loads are issued before its arithmetic (one round trip)."""
    H = 8
    HPW = 16                                             # index heads per role warp

    def __init__(self, gate_scale: float, warps: int, plain: bool = False):
        self.gate_scale, self.WARPS = float(gate_scale), warps
        self.plain = bool(plain)                         # plain MLA query rows [M, 8, 576] (the union MLA)

    def nctas(self, M):
        return (M * 2 + self.WARPS - 1) // self.WARPS

    @cute.jit
    def run(self, rc: Int32, M: Int32, warp: Int32, lane: Int32, v: cute.Tensor, u: cute.Tensor, cos_sin: cute.Tensor,
            pos: cute.Tensor, iq8: cute.Tensor, gates: cute.Tensor, q8p: cute.Tensor):
        """Includes this CTA's PDL wait: positions, the rope table (inputs) and the gate weights (u: qkvw's output, 3
        grids back) are loaded before it, the Q-B output v after it."""
        item = rc * self.WARPS + warp
        m = item // 2
        half = item - m * 2
        mm = m if item < M * 2 else Int32(0)
        p = pos[mm].to(Int32)
        cb = p * ROPE
        fxr = cos_sin[cb + (lane & 15) * 2]
        fxi = cos_sin[cb + 32 + (lane & 15) * 2]
        fyr = cos_sin[cb + (lane & 15) * 2 + 1]
        fyi = cos_sin[cb + 32 + (lane & 15) * 2 + 1]
        c1 = cos_sin[cb + lane]
        s1 = cos_sin[cb + 32 + lane]
        gw = Float32(0.0)
        if lane < self.HPW:
            gw = u[mm * U_WIDTH + U_GW + half * self.HPW + lane].to(Float32)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if item < M * 2:
            # ---- loads: 16 heads x 4 dims (8 bytes) of the index query, 4 heads x 1 pair of q_rope
            xs = []
            for hh in cutlass.range_constexpr(self.HPW):
                h = half * self.HPW + hh
                xv = cute.make_rmem_tensor((4,), BFloat16)
                cute.autovec_copy(cute.make_tensor((v.iterator + (m * V_WIDTH + 2048 + h * 128 + lane * 4)).align(8),
                                                   cute.make_layout((4,))), xv)
                xs.append(xv)
            qr = []
            for hq in cutlass.range_constexpr(4):
                h = half * 4 + hq
                qv = cute.make_rmem_tensor((2,), BFloat16)
                cute.autovec_copy(cute.make_tensor((v.iterator + (m * V_WIDTH + h * 256 + 192 + lane * 2)).align(4),
                                                   cute.make_layout((2,))), qv)
                qr.append(qv)
            # ---- index query: rope (lanes < 16), per-head amax, FP8 rows, scales
            scales = []
            for hh in cutlass.range_constexpr(self.HPW):
                h = half * self.HPW + hh
                d0 = xs[hh][0].to(Float32)
                d1 = xs[hh][1].to(Float32)
                d2 = xs[hh][2].to(Float32)
                d3 = xs[hh][3].to(Float32)
                if lane < 16:
                    r0 = d0 * fxr - d1 * fxi
                    r1 = d0 * fxi + d1 * fxr
                    r2 = d2 * fyr - d3 * fyi
                    r3 = d2 * fyi + d3 * fyr
                    d0, d1, d2, d3 = r0, r1, r2, r3
                amax = cute.arch.fmax(cute.arch.fmax(cute.math.absf(d0), cute.math.absf(d1)),
                                      cute.arch.fmax(cute.math.absf(d2), cute.math.absf(d3)))
                amax = cute.arch.warp_redux_sync(amax, "fmax")
                amax = amax if amax > Float32(1e-4) else Float32(1e-4)
                scale = amax / Float32(FP8_MAX)
                inv = Float32(1.0) / scale
                qq = cute.make_rmem_tensor((4,), Float8E4M3FN)
                qq[0] = (d0 * inv).to(Float8E4M3FN)
                qq[1] = (d1 * inv).to(Float8E4M3FN)
                qq[2] = (d2 * inv).to(Float8E4M3FN)
                qq[3] = (d3 * inv).to(Float8E4M3FN)
                cute.autovec_copy(qq, cute.make_tensor((iq8.iterator + ((m * 32 + h) * 128 + lane * 4)).align(4),
                                                       cute.make_layout((4,))))
                scales.append(scale)
            sc_mine = Float32(0.0)
            for hh in cutlass.range_constexpr(self.HPW):
                if lane == hh:
                    sc_mine = scales[hh]
            if lane < self.HPW:
                gates[m * 32 + half * self.HPW + lane] = gw * Float32(self.gate_scale) * sc_mine
            # ---- MLA query rope: lane = pair j of the 64 rope dims, 4 heads
            for hq in cutlass.range_constexpr(4):
                h = half * 4 + hq
                xr = qr[hq][0].to(Float32)
                xi = qr[hq][1].to(Float32)
                if cutlass.const_expr(self.plain):
                    q8p[m * (self.H * KV_ROW) + h * KV_ROW + KV_LORA + lane * 2] = (xr * c1 - xi * s1).to(Float8E4M3FN)
                    q8p[m * (self.H * KV_ROW) + h * KV_ROW + KV_LORA + lane * 2 + 1] = (xr * s1 + xi * c1).to(Float8E4M3FN)
                else:
                    q8p[m * (self.H * KV_ROW) + packed_act_index(h, KV_LORA + lane * 2)] = (xr * c1 - xi * s1).to(Float8E4M3FN)
                    q8p[m * (self.H * KV_ROW) + packed_act_index(h, KV_LORA + lane * 2 + 1)] = (xr * s1 + xi * c1).to(Float8E4M3FN)


class PrepEpi:
    """PrepRole's work fused into the Q-B | wq_b GEMM's split-K reduction (GemmSwapAB(prep=...), v4 push form): the
    owner of row m, columns c4 .. c4 + 3 of output tile `tile` (a warp = one row's 128 columns, lane l = columns
    4 l .. 4 l + 3) with their reduced FP32 sums:
      * tile >= 16 (wq_b head h = tile - 16): the index query -- BF16 rounding (as v held it), rope of the first 64
        dims (lanes < 16), per-head amax over the warp, scale max(1e-4, amax) / 448, FP8 row iq8[m * 32 + h],
        gates[m * 32 + h] = gate_w * gate_scale * scale (v's wq_b part is not stored: nothing else reads it);
      * tile < 16 (q_b head tile // 2): v as BF16; on the odd tiles lanes >= 16 hold q_rope pairs: FP8(rope(q_rope))
        into the MLA query (dims 512..575, plain or lane-packed).
    The owner rows' rope rows and gate weights are staged in shared memory (stage) by the epilogue warps before the
    GEMM's PDL wait. rt = (positions, cos_sin, u, iq8, gates, q8p)."""
    H = 8

    def __init__(self, gate_scale: float, plain: bool):
        self.gate_scale = float(gate_scale)
        self.plain = bool(plain)

    @cute.jit
    def stage(self, sR: cute.Tensor, RM: cutlass.Constexpr[int], m0: Int32, m1: Int32, tile: Int32, tid: Int32, rt):
        """Rows [m0, m1) (<= RM): their rope-table rows into sR[r * 64 ..] and (wq_b tiles) their gate weight of
        head tile - 16 into sR[RM * 64 + r]; 128 threads, 16-byte loads."""
        pos, cos_sin, u = rt[0], rt[1], rt[2]
        if (tile >= 16) | ((tile & 1) == 1):
            for e in cutlass.range(tid, (m1 - m0) * 16, 128):
                r = e // 16
                q = e - r * 16
                v = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((cos_sin.iterator + (pos[m0 + r].to(Int32) * ROPE + q * 4)).align(16),
                                                   cute.make_layout((4,))), v)
                cute.autovec_copy(v, cute.make_tensor((sR.iterator + (r * 64 + q * 4)).align(16), cute.make_layout((4,))))
        if tile >= 16:
            for r in cutlass.range(tid, m1 - m0, 128):
                sR[RM * 64 + r] = u[(m0 + r) * U_WIDTH + U_GW + (tile - 16)].to(Float32)

    @cute.jit
    def store(self, tile: Int32, m: Int32, mr: Int32, c4: Int32, v4: cute.Tensor, Y: cute.Tensor,
              ld_y: cutlass.Constexpr[int], prt):
        rt, sR, RM = prt
        iq8, gates, q8p = rt[3], rt[4], rt[5]
        lane = c4 >> 2
        rb = mr * 64
        d0 = v4[0].to(BFloat16).to(Float32)
        d1 = v4[1].to(BFloat16).to(Float32)
        d2 = v4[2].to(BFloat16).to(Float32)
        d3 = v4[3].to(BFloat16).to(Float32)
        if tile >= 16:
            # sglang fused_q_indexer_rope_first_quant's SASS: rope, then the div.rn / rcp.rn act quant;
            # gates = (w * gate_scale) * scale
            h = tile - 16
            if lane < 16:
                fxr = sR[rb + lane * 2]
                fxi = sR[rb + 32 + lane * 2]
                fyr = sR[rb + lane * 2 + 1]
                fyi = sR[rb + 32 + lane * 2 + 1]
                r0, r1 = fp.rope_pair(d0, d1, fxr, fxi)
                r2, r3 = fp.rope_pair(d2, d3, fyr, fyi)
                d0, d1, d2, d3 = r0, r1, r2, r3
            amax = cute.arch.fmax(cute.arch.fmax(cute.math.absf(d0), cute.math.absf(d1)),
                                  cute.arch.fmax(cute.math.absf(d2), cute.math.absf(d3)))
            amax = cute.arch.warp_redux_sync(amax, "fmax")
            scale, inv = fp.fp8_scale(amax)
            qq = cute.make_rmem_tensor((4,), Float8E4M3FN)
            qq[0] = fp.mul(d0, inv).to(Float8E4M3FN)
            qq[1] = fp.mul(d1, inv).to(Float8E4M3FN)
            qq[2] = fp.mul(d2, inv).to(Float8E4M3FN)
            qq[3] = fp.mul(d3, inv).to(Float8E4M3FN)
            cute.autovec_copy(qq, cute.make_tensor((iq8.iterator + ((m * 32 + h) * 128 + c4)).align(4),
                                                   cute.make_layout((4,))))
            if lane == 0:
                gates[m * 32 + h] = fp.mul(fp.mul_imm(sR[RM * 64 + mr], self.gate_scale), scale)
        else:
            yv = cute.make_rmem_tensor((4,), BFloat16)
            for k in cutlass.range_constexpr(4):
                yv[k] = v4[k].to(BFloat16)
            cute.autovec_copy(yv, cute.make_tensor((Y.iterator + (m * ld_y + tile * 128 + c4)).align(8),
                                                   cute.make_layout((4,))))
            if ((tile & 1) == 1) & (lane >= 16):
                # q_rope dims t .. t + 3 of head tile // 2: pairs j, j + 1
                hq = tile >> 1
                t = c4 - 64
                j = t >> 1
                ca = sR[rb + j]
                sa = sR[rb + 32 + j]
                cc = sR[rb + j + 1]
                sc = sR[rb + 32 + j + 1]
                qv = cute.make_rmem_tensor((4,), Float8E4M3FN)
                e0, e1 = fp.rope_pair_ftz(d0, d1, ca, sa)          # FlashInfer mla_rope_quantize_fp8 (.ftz)
                e2, e3 = fp.rope_pair_ftz(d2, d3, cc, sc)
                qv[0] = e0.to(Float8E4M3FN)
                qv[1] = e1.to(Float8E4M3FN)
                qv[2] = e2.to(Float8E4M3FN)
                qv[3] = e3.to(Float8E4M3FN)
                if cutlass.const_expr(self.plain):
                    cute.autovec_copy(qv, cute.make_tensor(
                        (q8p.iterator + (m * (self.H * KV_ROW) + hq * KV_ROW + KV_LORA + t)).align(4),
                        cute.make_layout((4,))))
                else:
                    for k in cutlass.range_constexpr(4):
                        q8p[m * (self.H * KV_ROW) + packed_act_index(hq, KV_LORA + t + k)] = qv[k]
