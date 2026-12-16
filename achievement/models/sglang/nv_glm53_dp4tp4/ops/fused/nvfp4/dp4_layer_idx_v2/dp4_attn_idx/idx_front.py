"""Per-row elementwise stages of the block (CuTe-DSL, SIMT), DP4 TP4 layout (attention TP 1: 64 heads, flashmla_kv FP8
KV rows of 656 bytes).

FrontKernel (after the q_a | kv_a | wk | gates GEMM, one CTA per row):
  * q latent RMSNorm -> BF16 q_lat (the Q-B / wq_b GEMM input)
  * kv latent RMSNorm -> BF16 -> per 128-value tile: scale = amax / 448, E4M3(clamp(x / scale)); k rope (interleaved
    pairs, FP32) -> BF16: the 656-byte MLA KV row at the row's slot (512 E4M3 | 4 FP32 scales | 64 BF16), skipped for
    slot 0 (SGLang's reserved padding slot, set_mla_kv_buffer's reserved_skip_index)
  * index key: LayerNorm (FP32) + rope of the first 64 dims, rounded to BF16, one FP32 scale max(1e-4, amax) / 448, FP8,
    stored in the paged index cache at the row's slot (SGLang fused_k_indexer_norm_rope_store's arithmetic)
  * zeroes the row's selection state (histograms + counters) for the score pass / select of this call

PrepEpi (fused into the Q-B | wq_b GEMM's split-K reduction):
  * index query: rope of the first 64 dims, per-head FP32 scale max(1e-4, amax) / 448, FP8 rows [m * 32 + h, 128];
    gates[m, h] = gate_w * gate_scale * scale (SGLang fused_q_indexer_rope_first_quant's arithmetic)
  * the q_b output (BF16) for the w_kc absorption GEMM, and the MLA query rope part rope(q_rope) as BF16 rows
    [m * 64 + h, 64]
"""
from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Int64

from .idx_common import WARP, FP8_MAX, rope_pair

# u (the first GEMM's output) columns
Q_LORA, KV_LORA, ROPE = 2048, 512, 64
HEADS = 64
U_IK = Q_LORA + KV_LORA + ROPE          # 2624: index key (128)
U_GW = U_IK + 128                       # 2752: gate weights (32)
U_WIDTH = U_GW + 32                     # 2784
QB_WIDTH = HEADS * 256                  # 16384: q_b (64 heads x 192 nope | 64 rope)
Q_TILES = QB_WIDTH // 128               # 128 output tiles of q_b (head h: tiles 2h, 2h + 1)
V_WIDTH = QB_WIDTH + 32 * 128           # 20480: q_b | wq_b (32 index heads x 128)
KV_ROW = 656                            # 512 E4M3 | 4 x FP32 scales | 64 x BF16 rope
KV_SCALES = 512
KV_ROPE = 528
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
        buf_a = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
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
        # ---- q latent RMSNorm: thread t owns columns 8t .. 8t + 7
        xq = cute.make_rmem_tensor((8,), BFloat16)
        cute.autovec_copy(cute.make_tensor((u.iterator + (ubase + tid * 8)).align(16), cute.make_layout((8,))), xq)
        sq = Float32(0.0)
        for i in cutlass.range_constexpr(8):
            v = xq[i].to(Float32)
            sq = sq + v * v
        # ---- kv latent: thread t owns columns 2t, 2t + 1
        xk0 = u[ubase + Q_LORA + tid * 2].to(Float32)
        xk1 = u[ubase + Q_LORA + tid * 2 + 1].to(Float32)
        sk = xk0 * xk0 + xk1 * xk1
        wsq = cute.arch.warp_reduction(sq, operator.add)
        wsk = cute.arch.warp_reduction(sk, operator.add)
        if lane == 0:
            buf_q[warp] = wsq
            buf_k[warp] = wsk
        cute.arch.barrier()
        tq = Float32(0.0)
        tk = Float32(0.0)
        for w in cutlass.range_constexpr(self.THREADS // WARP):
            tq = tq + buf_q[w]
            tk = tk + buf_k[w]
        rq = cute.math.rsqrt(tq / Float32(float(Q_LORA)) + Float32(self.eps))
        rk = cute.math.rsqrt(tk / Float32(float(KV_LORA)) + Float32(self.eps))
        yq = cute.make_rmem_tensor((8,), BFloat16)
        for i in cutlass.range_constexpr(8):
            yq[i] = ((xq[i].to(Float32) * rq) * wq[i]).to(BFloat16)
        cute.autovec_copy(yq, cute.make_tensor((ql.iterator + (m * Q_LORA + tid * 8)).align(16), cute.make_layout((8,))))
        # ---- the MLA KV row: k_nope = BF16(RMSNorm), per 128-column tile (warps 2t, 2t + 1) scale = amax / 448
        y0 = ((xk0 * rk) * wk0).to(BFloat16).to(Float32)
        y1 = ((xk1 * rk) * wk1).to(BFloat16).to(Float32)
        am = cute.arch.fmax(cute.math.absf(y0), cute.math.absf(y1))
        am = cute.arch.warp_redux_sync(am, "fmax")
        if lane == 0:
            buf_a[warp] = am
        cute.arch.barrier()
        tile = warp >> 1
        amax = cute.arch.fmax(buf_a[2 * tile], buf_a[2 * tile + 1])
        scale = amax / Float32(FP8_MAX)
        kvrow = kv8.iterator + slot * KV_ROW
        if slot != 0:
            kvp = cute.make_rmem_tensor((2,), Float8E4M3FN)
            if amax > Float32(0.0):
                inv = Float32(1.0) / scale
                q0 = y0 * inv
                q1 = y1 * inv
                q0 = cute.arch.fmax(cute.arch.fmin(q0, Float32(FP8_MAX)), Float32(-FP8_MAX))
                q1 = cute.arch.fmax(cute.arch.fmin(q1, Float32(FP8_MAX)), Float32(-FP8_MAX))
                kvp[0] = q0.to(Float8E4M3FN)
                kvp[1] = q1.to(Float8E4M3FN)
            else:
                kvp[0] = Float32(0.0).to(Float8E4M3FN)
                kvp[1] = Float32(0.0).to(Float8E4M3FN)
            cute.autovec_copy(kvp, cute.make_tensor((kvrow + tid * 2).align(2), cute.make_layout((2,))))
            if (tid & 63) == 0:
                kvf = cute.make_tensor(cute.recast_ptr((kvrow + KV_SCALES + tile * 4).align(4), dtype=Float32),
                                       cute.make_layout((1,)))
                kvf[0] = scale
            # ---- k rope: warp 0, lane j owns the pair (2j, 2j + 1); BF16
            if warp == 0:
                xr = u[ubase + Q_LORA + KV_LORA + lane * 2].to(Float32)
                xi = u[ubase + Q_LORA + KV_LORA + lane * 2 + 1].to(Float32)
                rp = cute.make_rmem_tensor((2,), BFloat16)
                rp[0] = (xr * rc - xi * rs).to(BFloat16)
                rp[1] = (xr * rs + xi * rc).to(BFloat16)
                kvb = cute.make_tensor(cute.recast_ptr((kvrow + KV_ROPE + lane * 4).align(4), dtype=BFloat16),
                                       cute.make_layout((2,)))
                cute.autovec_copy(rp, kvb)
        # ---- index key: warp 1, lane l owns dims 4l .. 4l + 3
        if warp == 1:
            xv = cute.make_rmem_tensor((4,), BFloat16)
            cute.autovec_copy(cute.make_tensor((u.iterator + (ubase + U_IK + lane * 4)).align(8), cute.make_layout((4,))), xv)
            d = cute.make_rmem_tensor((4,), Float32)
            s1 = Float32(0.0)
            for i in cutlass.range_constexpr(4):
                d[i] = xv[i].to(Float32)
                s1 = s1 + d[i]
            mean = cute.arch.warp_reduction(s1, operator.add) / Float32(128.0)
            s2 = Float32(0.0)
            for i in cutlass.range_constexpr(4):
                cc = d[i] - mean
                s2 = s2 + cc * cc
            inv_std = cute.math.rsqrt(cute.arch.warp_reduction(s2, operator.add) / Float32(128.0) + Float32(self.ln_eps))
            for i in cutlass.range_constexpr(4):
                d[i] = (d[i] - mean) * inv_std * lw[i] + lb[i]
            if lane < 16:
                x_r, x_i, y_r, y_i = d[0], d[1], d[2], d[3]
                d[0] = x_r * fxr - x_i * fxi
                d[1] = x_r * fxi + x_i * fxr
                d[2] = y_r * fyr - y_i * fyi
                d[3] = y_r * fyi + y_i * fyr
            amx = Float32(0.0)
            for i in cutlass.range_constexpr(4):
                d[i] = d[i].to(BFloat16).to(Float32)
                amx = cute.arch.fmax(amx, cute.math.absf(d[i]))
            amx = cute.arch.warp_redux_sync(amx, "fmax")
            amx = amx if amx > Float32(1e-4) else Float32(1e-4)
            isc = amx / Float32(FP8_MAX)
            iinv = Float32(1.0) / isc
            pg = (slot >> 6).to(Int32)
            rw = (slot & 63).to(Int32)
            kq = cute.make_rmem_tensor((4,), Float8E4M3FN)
            for i in cutlass.range_constexpr(4):
                kq[i] = (d[i] * iinv).to(Float8E4M3FN)
            cute.autovec_copy(kq, cute.make_tensor((ix8.iterator + (pg * PAGE_BYTES + rw * 128 + lane * 4)).align(4),
                                                   cute.make_layout((4,))))
            if lane == 0:
                ixf[pg * (PAGE_BYTES // 4) + PAGE * 32 + rw] = isc


class PrepEpi:
    """The index query / gates / MLA query rope fused into the Q-B | wq_b GEMM's split-K reduction (GemmSwapAB(prep=...),
    v4 push form): the owner of row m, columns c4 .. c4 + 3 of output tile `tile` (a warp = one row's 128 columns, lane
    l = columns 4 l .. 4 l + 3) with their reduced FP32 sums:
      * tile >= Q_TILES (wq_b head h = tile - Q_TILES): the index query -- BF16 rounding (as v held it), rope of the
        first 64 dims (lanes < 16), per-head amax over the warp, scale max(1e-4, amax) / 448, FP8 row iq8[m * 32 + h],
        gates[m * 32 + h] = gate_w * gate_scale * scale (v's wq_b part is not stored: nothing else reads it);
      * tile < Q_TILES (q_b head tile // 2): v as BF16; on the odd tiles lanes >= 16 hold q_rope pairs: rope(q_rope)
        as BF16 into the MLA query rope rows qr[m * 64 + head, 64].
    The owner rows' rope rows and gate weights are staged in shared memory (stage) by the epilogue warps before the
    GEMM's PDL wait. rt = (positions, cos_sin, u, iq8, gates, qr)."""

    def __init__(self, gate_scale: float, tile_off: int = 0):
        self.gate_scale = float(gate_scale)
        # tile_off: the GEMM's tile 0 is output tile tile_off of q_b | wq_b (Q_TILES: a GEMM of the wq_b rows alone)
        self.tile_off = int(tile_off)

    @cute.jit
    def stage(self, sR: cute.Tensor, RM: cutlass.Constexpr[int], m0: Int32, m1: Int32, tile: Int32, tid: Int32, rt):
        """Rows [m0, m1) (<= RM): their rope-table rows into sR[r * 64 ..] and (wq_b tiles) their gate weight of
        head tile - Q_TILES into sR[RM * 64 + r]; 128 threads, 16-byte loads (before the GEMM's PDL wait: the positions
        and the table are inputs, u two grids back)."""
        pos, cos_sin, u = rt[0], rt[1], rt[2]
        tile = tile + self.tile_off
        if (tile >= Q_TILES) | ((tile & 1) == 1):
            for e in cutlass.range(tid, (m1 - m0) * 16, 128):
                r = e // 16
                q = e - r * 16
                v = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((cos_sin.iterator + (pos[m0 + r].to(Int32) * ROPE + q * 4)).align(16),
                                                   cute.make_layout((4,))), v)
                cute.autovec_copy(v, cute.make_tensor((sR.iterator + (r * 64 + q * 4)).align(16), cute.make_layout((4,))))
        if tile >= Q_TILES:
            for r in cutlass.range(tid, m1 - m0, 128):
                sR[RM * 64 + r] = u[(m0 + r) * U_WIDTH + U_GW + (tile - Q_TILES)].to(Float32)

    @cute.jit
    def store(self, tile: Int32, m: Int32, mr: Int32, c4: Int32, v4: cute.Tensor, Y: cute.Tensor,
              ld_y: cutlass.Constexpr[int], prt):
        rt, sR, RM = prt
        iq8, gates, qr = rt[3], rt[4], rt[5]
        tile = tile + self.tile_off
        lane = c4 >> 2
        rb = mr * 64                                         # the row's staged rope-table row (cos | sin)
        d0 = v4[0].to(BFloat16).to(Float32)
        d1 = v4[1].to(BFloat16).to(Float32)
        d2 = v4[2].to(BFloat16).to(Float32)
        d3 = v4[3].to(BFloat16).to(Float32)
        if tile >= Q_TILES:
            h = tile - Q_TILES
            if lane < 16:
                fxr = sR[rb + lane * 2]
                fxi = sR[rb + 32 + lane * 2]
                fyr = sR[rb + lane * 2 + 1]
                fyi = sR[rb + 32 + lane * 2 + 1]
                r0, r1 = rope_pair(d0, d1, fxr, fxi)
                r2, r3 = rope_pair(d2, d3, fyr, fyi)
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
            cute.autovec_copy(qq, cute.make_tensor((iq8.iterator + ((m * 32 + h) * 128 + c4)).align(4),
                                                   cute.make_layout((4,))))
            if lane == 0:
                gates[m * 32 + h] = sR[RM * 64 + mr] * Float32(self.gate_scale) * scale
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
                qv = cute.make_rmem_tensor((4,), BFloat16)
                qv[0] = (d0 * ca - d1 * sa).to(BFloat16)
                qv[1] = (d0 * sa + d1 * ca).to(BFloat16)
                qv[2] = (d2 * cc - d3 * sc).to(BFloat16)
                qv[3] = (d2 * sc + d3 * cc).to(BFloat16)
                cute.autovec_copy(qv, cute.make_tensor((qr.iterator + ((m * HEADS + hq) * ROPE + t)).align(8),
                                                       cute.make_layout((4,))))


class QPrepKernel:
    """After the plain Q-B | wq_b GEMM (BF16 v, all 160 tiles), one CTA per row m, 256 threads:
      * warps 0-3, the index query (PrepEpi's arithmetic, bitwise): warp w takes index heads w, w + 4, .. (8 heads),
        lane l columns 4 l .. 4 l + 3 of the head: rope of the first 64 dims (lanes < 16), per-head amax over the warp,
        scale max(1e-4, amax) / 448, FP8 row iq8[m * 32 + h], gates[m * 32 + h] = gate_w * gate_scale * scale;
      * warps 4-7, the MLA query rope: warp w - 4 takes heads 16 (w - 4) .. + 15, lane l the pair (2 l, 2 l + 1) of
        q_rope (frequency l) -> BF16 qr[m * 64 + h, 64]."""
    THREADS = 256

    def __init__(self, gate_scale: float):
        self.gate_scale = float(gate_scale)

    @cute.jit
    def __call__(self, v: cute.Tensor, u: cute.Tensor, pos: cute.Tensor, cos_sin: cute.Tensor, iq8: cute.Tensor,
                 gates: cute.Tensor, qr: cute.Tensor, M: Int32, stream):
        self.kernel(v, u, pos, cos_sin, iq8, gates, qr).launch(grid=[M, 1, 1], block=[self.THREADS, 1, 1],
                                                              stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, v: cute.Tensor, u: cute.Tensor, pos: cute.Tensor, cos_sin: cute.Tensor, iq8: cute.Tensor,
               gates: cute.Tensor, qr: cute.Tensor):
        m, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        p = pos[m].to(Int32)
        rb = p * ROPE
        # before the PDL wait: the rope table and positions are inputs; u was written 3 grids back
        fxr = cos_sin[rb + (lane & 15) * 2]
        fxi = cos_sin[rb + 32 + (lane & 15) * 2]
        fyr = cos_sin[rb + (lane & 15) * 2 + 1]
        fyi = cos_sin[rb + 32 + (lane & 15) * 2 + 1]
        ca = cos_sin[rb + lane]
        sa = cos_sin[rb + 32 + lane]
        gw = Float32(0.0)
        if warp < 4:
            gw = u[m * U_WIDTH + U_GW + warp + 4 * (lane & 7)].to(Float32)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        vb = m * V_WIDTH
        # every load of the warp first (the output stores could alias v for the compiler, which then keeps each
        # head's load behind the previous head's stores: one memory latency per head)
        if warp < 4:
            xa = []
            for hh in cutlass.range_constexpr(8):
                h = warp + 4 * hh
                x4 = cute.make_rmem_tensor((4,), BFloat16)
                cute.autovec_copy(cute.make_tensor((v.iterator + (vb + QB_WIDTH + h * 128 + lane * 4)).align(8),
                                                   cute.make_layout((4,))), x4)
                xa.append(x4)
            for hh in cutlass.range_constexpr(8):
                h = warp + 4 * hh
                x4 = xa[hh]
                d0 = x4[0].to(Float32)
                d1 = x4[1].to(Float32)
                d2 = x4[2].to(Float32)
                d3 = x4[3].to(Float32)
                if lane < 16:
                    r0, r1 = rope_pair(d0, d1, fxr, fxi)
                    r2, r3 = rope_pair(d2, d3, fyr, fyi)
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
                g = cute.arch.shuffle_sync(gw, hh)                 # lane hh holds head warp + 4 hh's gate weight
                if lane == 0:
                    gates[m * 32 + h] = g * Float32(self.gate_scale) * scale
        else:
            xb = []
            for hh in cutlass.range_constexpr(16):
                h = (warp - 4) * 16 + hh
                x2 = cute.make_rmem_tensor((2,), BFloat16)
                cute.autovec_copy(cute.make_tensor((v.iterator + (vb + h * 256 + 192 + lane * 2)).align(4),
                                                   cute.make_layout((2,))), x2)
                xb.append(x2)
            for hh in cutlass.range_constexpr(16):
                h = (warp - 4) * 16 + hh
                x2 = xb[hh]
                d0 = x2[0].to(Float32)
                d1 = x2[1].to(Float32)
                qv = cute.make_rmem_tensor((2,), BFloat16)
                qv[0] = (d0 * ca - d1 * sa).to(BFloat16)
                qv[1] = (d0 * sa + d1 * ca).to(BFloat16)
                cute.autovec_copy(qv, cute.make_tensor((qr.iterator + ((m * HEADS + h) * ROPE + lane * 2)).align(4),
                                                       cute.make_layout((2,))))


class QPrepSelKernel:
    """QPrepKernel for a batch whose every row selects all its keys (W * 64 <= 2048: no index scores are needed, the
    selection is each row's whole causal prefix): one CTA per row m, 256 threads, after the Q-B GEMM (v holds q_b only):
      * warps 0-3: row m's selection, every slot of positions 0 .. pos (in order: page id * 64 + pos % 64), then -1
        (the top-k finish's arithmetic for rows of <= 2048 keys; it reads only inputs: before the PDL wait);
      * warps 4-7: the MLA query rope as QPrepKernel's (BF16 qr[m * 64 + h, 64])."""
    THREADS = 256

    def __init__(self, early: bool = False):
        # early: the dependents (the w_kc GEMM, then waiting for this grid: it no longer reads q_b before its PDL
        # wait) launch at this grid's start, so their weight loads run under the Q-B GEMM
        self.early = bool(early)

    @cute.jit
    def __call__(self, v: cute.Tensor, pos: cute.Tensor, cos_sin: cute.Tensor, qr: cute.Tensor, bt: cute.Tensor,
                 sel: cute.Tensor, M: Int32, W: Int32, stream):
        self.kernel(v, pos, cos_sin, qr, bt, sel, W).launch(grid=[M, 1, 1], block=[self.THREADS, 1, 1],
                                                            stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, v: cute.Tensor, pos: cute.Tensor, cos_sin: cute.Tensor, qr: cute.Tensor, bt: cute.Tensor,
               sel: cute.Tensor, W: Int32):
        m, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        p = pos[m].to(Int32)
        rb = p * ROPE
        if cutlass.const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()
        if warp < 4:
            # the selection: positions 0 .. p of request b = m // 6 (block table, positions: inputs)
            b = m // 6
            L = p + 1
            for i in cutlass.range_constexpr(2048 // 128):
                j = i * 128 + tid
                val = Int32(-1)
                if j < L:
                    val = bt[b * W + (j >> 6)] * 64 + (j & 63)
                sel[m * 2048 + j] = val
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(not self.early):
                cute.arch.griddepcontrol_launch_dependents()
        else:
            c0 = cos_sin[rb + lane]
            s0 = cos_sin[rb + 32 + lane]
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(not self.early):
                cute.arch.griddepcontrol_launch_dependents()
            vb = m * V_WIDTH
            xb = []
            for hh in cutlass.range_constexpr(16):
                h = (warp - 4) * 16 + hh
                x2 = cute.make_rmem_tensor((2,), BFloat16)
                cute.autovec_copy(cute.make_tensor((v.iterator + (vb + h * 256 + 192 + lane * 2)).align(4),
                                                   cute.make_layout((2,))), x2)
                xb.append(x2)
            for hh in cutlass.range_constexpr(16):
                h = (warp - 4) * 16 + hh
                x2 = xb[hh]
                d0 = x2[0].to(Float32)
                d1 = x2[1].to(Float32)
                qv = cute.make_rmem_tensor((2,), BFloat16)
                qv[0] = (d0 * c0 - d1 * s0).to(BFloat16)
                qv[1] = (d0 * s0 + d1 * c0).to(BFloat16)
                cute.autovec_copy(qv, cute.make_tensor((qr.iterator + ((m * HEADS + h) * ROPE + lane * 2)).align(4),
                                                       cute.make_layout((2,))))


LD_ACQ_GPU = "ld.acquire.gpu.global.b32 {$w0}, [{$r0}];"
NANOSLEEP_64 = "nanosleep.u32 64;"


class QQuantKernel:
    """The sparse MLA's query: per (row, head) the absorbed query's 512 values (BF16) -> E4M3 with one scale
    qs = amax / 448 (1 when the head is all zero); qcq[m, h] = qs * softmax_scale * log2(e), qcq[m, 64 + h] = 1 / qs.
    One CTA per row, warp w takes heads w, w + 8, ..; lane l dims 16 l .. 16 l + 15."""
    THREADS = 256

    def __init__(self, softmax_scale: float, ctr_target: int = 0, rope: bool = False):
        self.c2 = float(softmax_scale) * 1.4426950408889634
        # ctr_target > 0 (call_ctr): the absorbed query is consumed once the w_kc GEMM's done counter reaches
        # ctr_target (acquire) -- BEFORE this grid's PDL wait, which the GEMM only passes after the top-k finish
        self.ctr_target = int(ctr_target)
        # rope (call_rope): also the MLA query rope part qr[m * 64 + h, 64] = rope(q_rope) of v's q_b columns
        # (QPrepKernel's arithmetic, bitwise) -- the partitioned Q-B GEMM (kernel.py Q2P), whose q_b part runs on the
        # side stream; the plain form (ctr_target 0), after its PDL wait (the w_kc GEMM is the preceding grid)
        self.rope = bool(rope)

    @cute.jit
    def __call__(self, qabs: cute.Tensor, q8: cute.Tensor, qcq: cute.Tensor, M: Int32, stream):
        self.kernel(qabs, q8, qcq, qabs, qabs, qabs, qabs, qabs).launch(grid=[M, 1, 1], block=[self.THREADS, 1, 1],
                                                                       stream=stream, use_pdl=True)

    @cute.jit
    def call_ctr(self, qabs: cute.Tensor, q8: cute.Tensor, qcq: cute.Tensor, cnt: cute.Tensor, M: Int32, stream):
        self.kernel(qabs, q8, qcq, cnt, qabs, cnt, cnt, qabs).launch(grid=[M, 1, 1], block=[self.THREADS, 1, 1],
                                                                     stream=stream, use_pdl=True)

    @cute.jit
    def call_rope(self, qabs: cute.Tensor, q8: cute.Tensor, qcq: cute.Tensor, cnt: cute.Tensor, vq: cute.Tensor,
                  pos: cute.Tensor, cos_sin: cute.Tensor, qr: cute.Tensor, M: Int32, stream):
        self.kernel(qabs, q8, qcq, cnt, vq, pos, cos_sin, qr).launch(grid=[M, 1, 1], block=[self.THREADS, 1, 1],
                                                                    stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, qabs: cute.Tensor, q8: cute.Tensor, qcq: cute.Tensor, cnt: cute.Tensor, vq: cute.Tensor,
               pos: cute.Tensor, cos_sin: cute.Tensor, qr: cute.Tensor):
        m, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        ca = Float32(0.0)
        sa = Float32(0.0)
        if cutlass.const_expr(self.rope):
            # the rope table row of the row's position (inputs: before any wait); lane l: frequency l
            rb = pos[m].to(Int32) * ROPE
            ca = cos_sin[rb + lane]
            sa = cos_sin[rb + 32 + lane]
        if cutlass.const_expr(self.ctr_target > 0):
            if (warp == 0) & (lane == 0):
                a = cnt.iterator.toint()
                v = cute.arch.inline_ptx(LD_ACQ_GPU, write_only_types=[Int32], read_only_args=[a])
                while v < self.ctr_target:
                    cute.arch.inline_ptx(NANOSLEEP_64)
                    v = cute.arch.inline_ptx(LD_ACQ_GPU, write_only_types=[Int32], read_only_args=[a])
            cute.arch.barrier()
        else:
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        xs = []
        for hh in cutlass.range_constexpr(HEADS // 8):
            h = warp + 8 * hh
            xv = cute.make_rmem_tensor((16,), BFloat16)
            cute.autovec_copy(cute.make_tensor((qabs.iterator + ((m * HEADS + h) * KV_LORA + lane * 16)).align(16),
                                               cute.make_layout((16,))), xv)
            xs.append(xv)
        for hh in cutlass.range_constexpr(HEADS // 8):
            h = warp + 8 * hh
            xv = xs[hh]
            am = Float32(0.0)
            for i in cutlass.range_constexpr(16):
                am = cute.arch.fmax(am, cute.math.absf(xv[i].to(Float32)))
            am = cute.arch.warp_redux_sync(am, "fmax")
            qs = am / Float32(FP8_MAX) if am > Float32(0.0) else Float32(1.0)
            inv = Float32(1.0) / qs
            qv = cute.make_rmem_tensor((16,), Float8E4M3FN)
            for i in cutlass.range_constexpr(16):
                qv[i] = (xv[i].to(Float32) * inv).to(Float8E4M3FN)
            cute.autovec_copy(qv, cute.make_tensor((q8.iterator + ((m * HEADS + h) * KV_LORA + lane * 16)).align(16),
                                                   cute.make_layout((16,))))
            if lane == 0:
                qcq[m * 2 * HEADS + h] = qs * Float32(self.c2)
                qcq[m * 2 * HEADS + HEADS + h] = inv
        if cutlass.const_expr(self.rope):
            # warp w: heads 8 w .. 8 w + 7, lane l the pair (2 l, 2 l + 1) of q_rope (QPrepKernel's warps 4-7)
            vb = m * V_WIDTH
            xb = []
            for hh in cutlass.range_constexpr(8):
                h = warp * 8 + hh
                x2 = cute.make_rmem_tensor((2,), BFloat16)
                cute.autovec_copy(cute.make_tensor((vq.iterator + (vb + h * 256 + 192 + lane * 2)).align(4),
                                                   cute.make_layout((2,))), x2)
                xb.append(x2)
            for hh in cutlass.range_constexpr(8):
                h = warp * 8 + hh
                x2 = xb[hh]
                d0 = x2[0].to(Float32)
                d1 = x2[1].to(Float32)
                qv = cute.make_rmem_tensor((2,), BFloat16)
                qv[0] = (d0 * ca - d1 * sa).to(BFloat16)
                qv[1] = (d0 * sa + d1 * ca).to(BFloat16)
                cute.autovec_copy(qv, cute.make_tensor((qr.iterator + ((m * HEADS + h) * ROPE + lane * 2)).align(4),
                                                       cute.make_layout((2,))))
        if cutlass.const_expr(self.ctr_target > 0):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
