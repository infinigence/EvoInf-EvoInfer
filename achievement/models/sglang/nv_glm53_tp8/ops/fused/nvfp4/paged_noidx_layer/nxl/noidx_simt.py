"""SIMT / warp-MMA kernels of the attention block (everything that is not a weight-streaming GEMM).

    LatentNorms   per row: q_a RMSNorm -> q latent (BF16), kv_a RMSNorm -> FP8 latent, k rope RoPE -> FP8, both written
                  into the paged pool at out_cache_loc[m] (64-bit byte offsets: a 4M-slot pool is > 2 GB)
    QRope         per row: the 8 heads' q rope (64 dims) RoPE'd -> FP8 into the attention query q8[m, h, 512:576]
    AttnChunk     per (row, chunk of TOK selection entries): gather the selected packed FP8 rows, FP8 mma.sync logits
                  (16 tokens x 8 heads tiles), chunk-local softmax, P x V with P as three FP8 digits, FP32 partial
                  [8 heads x 512] + per-head (max, sum) -- the split-K form of the sparse MLA
    AttnMerge     per (row, head): the fixed-order combine of the row's chunk partials -> compressed BF16 [M, 8, 512]

A selection entry is a physical pool slot; an entry < 0 is padding (masked; its row is read from slot 0, which
exists, and never contributes). Nothing assumes the rows of the batch are one request or that slot = position.
"""
from __future__ import annotations

import operator
import os

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Float8E4M3FN, Int32, Int64
from cutlass.cute.nvgpu import warp as _warp
import cutlass.cute.nvgpu.cpasync as cpasync
from cutlass.cute.experimental import iket as _iket

IKET = False
PRE_LN = os.environ.get('NOIDX_PRE_LN', '1') == '1'

WARP = 32
FP8_MAX = 448.0
NEG_BIG = -3.0e38
MMA_ROWS_A, MMA_ROWS_B, MMA_K = 16, 8, 32          # mma.sync.aligned.m16n8k32 FP8: A rows, B rows (N), K bytes
KV_ROW = 576                                       # packed FP8 MLA row: 512 latent + 64 rope bytes
KV_WORDS = KV_ROW // 4

# ldmatrix.x4 of four 8x8 b16 matrices: lane l addresses token l % 16 at K byte 16 * (l // 16) of a 16-token x
# 32-byte tile -> the four words are the FP8 MMA A fragment (a0..a3) of that tile
LDSM_X4_B16 = "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
# transposing 8-bit ldmatrix: thread t supplies the 16-byte row t of a 32 x 16 byte tile (tokens x latent bytes) and
# receives the tile transposed as the FP8 MMA A fragment (16 latent dims x 32 tokens)
LDSM_T_B8 = "ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"


def fp8_mma_op():
    return _warp.MmaFP8Op(Float8E4M3FN, Float32, (MMA_ROWS_A, MMA_ROWS_B, MMA_K))


@cute.jit
def packed_act_index(row: Int32, k: Int32) -> Int32:
    """Byte index of B-operand element (row n, k) in the lane-packed layout of mma.sync m16n8k32: chunk k // 32 holds
    32 lanes x 8 bytes; lane = (k % 16) // 4 + 4 * row; byte = k % 4 + 4 * ((k % 32) // 16)."""
    kk = k & 31
    lane = ((kk & 15) >> 2) + 4 * row
    return ((k >> 5) * WARP + lane) * 8 + (kk & 3) + 4 * (kk >> 4)


def _lane_rows(thr):
    """(row0, row1, k0, k1) of this lane's A fragment: rows {row0, row1} x columns {k0..k0+3, k1..k1+3}."""
    ida = thr.partition_A(cute.make_identity_tensor((MMA_ROWS_A, MMA_K)))
    c0 = ida[((0, 0, 0), 0, 0)]
    c1 = ida[((0, 1, 0), 0, 0)]
    c2 = ida[((0, 0, 1), 0, 0)]
    return c0[0], c1[0], c0[1], c2[1]


def fake_flat(dtype, n=None, align=16):
    n = cute.sym_int() if n is None else n
    return cute.runtime.make_fake_compact_tensor(dtype, (n,), stride_order=(0,), assumed_align=align)


def compile_obj(obj, *fakes):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(obj, *fakes, stream, options='--enable-tvm-ffi')


# ---------------------------------------------------------------------------------------------------- LatentNorms
class LatentNorms:
    """u [M, 2624] FP32 (q_a | kv_a | k rope, the split-K sum of gemm_qkv) -> ql [M, 2048] BF16 = rmsnorm(q_a) * q_norm,
    and the pool row kv[loc[m]] = fp8(bf16(rmsnorm(kv_a) * k_norm)) | fp8(rope(k_rope, pos[m])); u is rounded to BF16
    first (the baseline's linear outputs BF16). u's only reader: it ZEROES every element it read, so the next call's
    red.global split-K starts from zeros. One 256-thread block per row."""

    def __init__(self, eps: float, q_lora: int = 2048, kv_lora: int = 512, rope: int = 64):
        assert q_lora == 256 * 8 and kv_lora == 64 * 8 and rope == 64
        self.eps, self.q_lora, self.kv_lora, self.rope = float(eps), q_lora, kv_lora, rope
        self.width = q_lora + kv_lora + rope

    @cute.jit
    def __call__(self, u: cute.Tensor, qn: cute.Tensor, kn: cute.Tensor, cs: cute.Tensor, pos: cute.Tensor,
                 loc: cute.Tensor, ql: cute.Tensor, kv32: cute.Tensor, rows: Int32, stream):
        self.kernel(u, qn, kn, cs, pos, loc, ql, kv32).launch(grid=[rows, 1, 1], block=[256, 1, 1], stream=stream,
                                                             use_pdl=True)

    @cute.kernel
    def kernel(self, u: cute.Tensor, qn: cute.Tensor, kn: cute.Tensor, cs: cute.Tensor, pos: cute.Tensor,
               loc: cute.Tensor, ql: cute.Tensor, kv32: cute.Tensor):
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        buf_q = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        buf_k = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        is_k = t < 64
        tk = t if is_k else (t & 63)
        jr = (t - 64) & 31                                   # rope pair of threads 64 .. 95
        if cutlass.const_expr(PRE_LN):
            # the norm weights, the row's slot / position and its cos / sin have no producer in this chain (weights /
            # graph inputs): load them before the PDL wait, so only u's load and the stores follow it (they were three
            # dependent round trips after it)
            wqv = cute.make_rmem_tensor((8,), BFloat16)
            cute.autovec_copy(cute.make_tensor((qn.iterator + t * 8).align(16), cute.make_layout((8,))), wqv)
            wkv = cute.make_rmem_tensor((8,), BFloat16)
            cute.autovec_copy(cute.make_tensor((kn.iterator + tk * 8).align(16), cute.make_layout((8,))), wkv)
            slot = loc[m].to(Int64)
            p = pos[m].to(Int32)
            cosv = cs[p * self.rope + jr]
            sinv = cs[p * self.rope + self.rope // 2 + jr]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        ubase = m * self.width
        zero8 = cute.make_rmem_tensor((8,), Float32)
        zero8.fill(0.0)
        # q: thread t owns columns 8t .. 8t + 7
        xq32 = cute.make_rmem_tensor((8,), Float32)
        uq = cute.make_tensor((u.iterator + (ubase + t * 8)).align(32), cute.make_layout((8,)))
        cute.autovec_copy(uq, xq32)
        # k: threads 0..63 own k columns 8t .. 8t + 7
        xk32 = cute.make_rmem_tensor((8,), Float32)
        uk = cute.make_tensor((u.iterator + (ubase + self.q_lora + tk * 8)).align(32), cute.make_layout((8,)))
        cute.autovec_copy(uk, xk32)
        if cutlass.const_expr(PRE_LN):
            # the rope pair's u loads go out with the others (one round trip for the whole row)
            ur = cute.make_tensor((u.iterator + (ubase + self.q_lora + self.kv_lora + 2 * jr)).align(8),
                                  cute.make_layout((2,)))
            xr32 = cute.make_rmem_tensor((2,), Float32)
            cute.autovec_copy(ur, xr32)
        xq = cute.make_rmem_tensor((8,), BFloat16)
        sq = Float32(0.0)
        for c in cutlass.range_constexpr(8):
            xq[c] = xq32[c].to(BFloat16)
            v = xq[c].to(Float32)
            sq = sq + v * v
        xk = cute.make_rmem_tensor((8,), BFloat16)
        for c in cutlass.range_constexpr(8):
            xk[c] = xk32[c].to(BFloat16)
        cute.autovec_copy(zero8, uq)                      # re-arm u for the next call's split-K reds
        if is_k:
            cute.autovec_copy(zero8, uk)
        sk = Float32(0.0)
        for c in cutlass.range_constexpr(8):
            v = xk[c].to(Float32)
            sk = sk + v * v
        sk = sk if is_k else Float32(0.0)
        wq = cute.arch.warp_reduction(sq, operator.add)
        wk = cute.arch.warp_reduction(sk, operator.add)
        if lane == 0:
            buf_q[warp] = wq
            buf_k[warp] = wk
        cute.arch.barrier()
        totq = Float32(0.0)
        for w in cutlass.range_constexpr(8):
            totq = totq + buf_q[w]
        totk = buf_k[0] + buf_k[1]
        rq = cute.math.rsqrt(totq / Float32(float(self.q_lora)) + Float32(self.eps))
        rk = cute.math.rsqrt(totk / Float32(float(self.kv_lora)) + Float32(self.eps))
        if cutlass.const_expr(not PRE_LN):
            wqv = cute.make_rmem_tensor((8,), BFloat16)
            cute.autovec_copy(cute.make_tensor((qn.iterator + t * 8).align(16), cute.make_layout((8,))), wqv)
        yq = cute.make_rmem_tensor((8,), BFloat16)
        for c in cutlass.range_constexpr(8):
            yq[c] = ((xq[c].to(Float32) * rq) * wqv[c].to(Float32)).to(BFloat16)
        cute.autovec_copy(yq, cute.make_tensor((ql.iterator + (m * self.q_lora + t * 8)).align(16),
                                               cute.make_layout((8,))))
        if cutlass.const_expr(not PRE_LN):
            slot = loc[m].to(Int64)
        rowb = slot * Int64(KV_ROW)                          # byte offset of the pool row (64-bit: pools > 2 GB)
        kvb = cute.recast_ptr(kv32.iterator, dtype=Float8E4M3FN)
        if cutlass.const_expr(not PRE_LN):
            wkv = cute.make_rmem_tensor((8,), BFloat16)
        if is_k:
            if cutlass.const_expr(not PRE_LN):
                cute.autovec_copy(cute.make_tensor((kn.iterator + tk * 8).align(16), cute.make_layout((8,))), wkv)
            yk = cute.make_rmem_tensor((8,), Float8E4M3FN)
            for c in cutlass.range_constexpr(8):
                yk[c] = ((xk[c].to(Float32) * rk) * wkv[c].to(Float32)).to(BFloat16).to(Float32).to(Float8E4M3FN)
            cute.autovec_copy(yk, cute.make_tensor((kvb + (rowb + Int64(tk * 8))).align(8),
                                                   cute.make_layout((8,))))
        if cutlass.const_expr(PRE_LN):
            if (t >= 64) & (t < 96):
                x0 = xr32[0].to(BFloat16).to(Float32)
                x1 = xr32[1].to(BFloat16).to(Float32)
                zero2 = cute.make_rmem_tensor((2,), Float32)
                zero2.fill(0.0)
                cute.autovec_copy(zero2, ur)
                yr = cute.make_rmem_tensor((2,), Float8E4M3FN)
                yr[0] = (x0 * cosv - x1 * sinv).to(Float8E4M3FN)
                yr[1] = (x1 * cosv + x0 * sinv).to(Float8E4M3FN)
                cute.autovec_copy(yr, cute.make_tensor((kvb + (rowb + Int64(self.kv_lora + 2 * jr))).align(2),
                                                       cute.make_layout((2,))))
        else:
            if (t >= 64) & (t < 96):
                jo = t - 64                                       # rope pair (2j, 2j + 1), interleaved (non-NeoX)
                po = pos[m].to(Int32)
                x0o = u[ubase + self.q_lora + self.kv_lora + 2 * jo].to(BFloat16).to(Float32)
                x1o = u[ubase + self.q_lora + self.kv_lora + 2 * jo + 1].to(BFloat16).to(Float32)
                u[ubase + self.q_lora + self.kv_lora + 2 * jo] = Float32(0.0)
                u[ubase + self.q_lora + self.kv_lora + 2 * jo + 1] = Float32(0.0)
                cvo = cs[po * self.rope + jo]
                svo = cs[po * self.rope + self.rope // 2 + jo]
                yro = cute.make_rmem_tensor((2,), Float8E4M3FN)
                yro[0] = (x0o * cvo - x1o * svo).to(Float8E4M3FN)
                yro[1] = (x1o * cvo + x0o * svo).to(Float8E4M3FN)
                cute.autovec_copy(yro, cute.make_tensor((kvb + (rowb + Int64(self.kv_lora + 2 * jo))).align(2),
                                                       cute.make_layout((2,))))


# ---------------------------------------------------------------------------------------------------------- QRope
class QRope:
    """q [M, H * 256] BF16 (per head: 192 nope | 64 rope) -> q8[m, h, 512 + d] = fp8(rope(q_rope[m, h], pos[m]))."""

    def __init__(self, H: int = 8, head: int = 256, nope: int = 192, rope: int = 64, latent: int = 512):
        assert H * (rope // 2) == 256
        self.H, self.head, self.nope, self.rope, self.latent = H, head, nope, rope, latent

    @cute.jit
    def __call__(self, q: cute.Tensor, cs: cute.Tensor, pos: cute.Tensor, q8: cute.Tensor, rows: Int32, stream):
        self.kernel(q, cs, pos, q8).launch(grid=[rows, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, q: cute.Tensor, cs: cute.Tensor, pos: cute.Tensor, q8: cute.Tensor):
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        t, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        h = t // (self.rope // 2)
        j = t - h * (self.rope // 2)
        p = pos[m].to(Int32)
        src = m * (self.H * self.head) + h * self.head + self.nope + 2 * j
        xv = cute.make_rmem_tensor((2,), BFloat16)
        cute.autovec_copy(cute.make_tensor((q.iterator + src).align(4), cute.make_layout((2,))), xv)
        x0 = xv[0].to(Float32)
        x1 = xv[1].to(Float32)
        cosv = cs[p * self.rope + j]
        sinv = cs[p * self.rope + self.rope // 2 + j]
        yr = cute.make_rmem_tensor((2,), Float8E4M3FN)
        yr[0] = (x0 * cosv - x1 * sinv).to(Float8E4M3FN)
        yr[1] = (x1 * cosv + x0 * sinv).to(Float8E4M3FN)
        dst = (m * self.H + h) * KV_ROW + self.latent + 2 * j
        cute.autovec_copy(yr, cute.make_tensor((q8.iterator + dst).align(2), cute.make_layout((2,))))


# ------------------------------------------------------------------------------------------------------ AttnChunk
class AttnChunk:
    """One block per (row m, chunk c of `tok` selection entries); see the module docstring. 512 threads at tok 128.

    partial [M, nb, H, 512] FP32 = sum_j exp(l_j - mx) * 448 * V_j over the chunk's valid entries, stats [M, nb, H, 2] =
    (mx, 448 * sum_j exp(l_j - mx)); l_j = softmax_scale * (q8[m, h] . kv8[sel[m, j]]). An all-padding chunk writes
    (NEG_BIG, 0) and a zero partial.
    """

    def __init__(self, H: int, topk: int, scale: float, tok: int = 128, digits: int = 3, pitch_pad: int = 4,
                 min_blocks: int = 0, dsm: bool = True, pregather: bool = False, spin: bool = False,
                 own_n: int = 0):
        assert H == MMA_ROWS_B and tok in (64, 128, 256) and topk % tok == 0 and digits in (1, 2, 3)
        # dsm: the row's nb CTAs form one thread-block cluster; partials stay in shared memory and the merge reads them
        # over DSMEM (CTA r merges head r // 2, dims 256 (r % 2) ..), no global partials / atomics. Else: last arriver.
        self.dsm = bool(dsm)
        # pregather: the selection and the chunk's pool rows are loaded before griddepcontrol.wait (the selection is a
        # graph input; the rows written this call are complete when this grid launches -- see kernel.py's gemm_qb note)
        self.pregather = bool(pregather)
        # own_n (with pregather, rows per request): this call's own pool rows may still be in flight when the grid
        # launches (gemm_qk writes them / fires its trigger early): the pieces of the request's own verify slots
        # (loc[b n .. b n + n - 1], graph inputs) are re-loaded after griddepcontrol.wait, in the Q load's round trip
        self.own_n = int(own_n) if pregather else 0
        # spin (not dsm): the row's nb CTAs meet at an epoch barrier on cnt[m] and CTA r merges head r // 2, dims
        # 256 (r % 2) .. from the global partials -- only valid when every CTA of the grid is co-resident (the caller
        # checks rows * nb against the CTA slots); else the last-arriving CTA merges the whole row alone
        self.spin = bool(spin) and not self.dsm
        self.min_blocks = min_blocks
        self.H, self.topk, self.scale, self.tok, self.digits = H, topk, float(scale), tok, digits
        self.latent = 512
        self.nb = topk // tok
        self.R = tok // MMA_K                                  # 32-token chunks (P x V K chunks)
        self.TT = tok // MMA_ROWS_A                            # 16-token logits tiles
        self.KB = KV_ROW // MMA_K                              # 18 K chunks of the logits dot product
        self.warps = tok // 8                                  # two warps per 16-token tile
        self.threads = self.warps * WARP
        self.KH = self.warps // self.TT                        # 2: K halves per token tile
        assert self.KH == 2 and self.KB % self.KH == 0 and self.warps >= H
        self.kper = self.KB // self.KH
        self.pitch_w = KV_WORDS + pitch_pad                    # 148 words: conflict-free ldmatrix phases
        self.ppr = KV_ROW // 16                                # 36 sixteen-byte pieces per row
        self.pieces = tok * self.ppr
        assert self.pieces % self.threads == 0
        self.iters = self.pieces // self.threads
        self.dtiles = self.latent // MMA_ROWS_A                # 32 latent tiles
        assert self.dtiles % self.warps == 0
        self.dper = self.dtiles // self.warps
        self.per_lane = tok // WARP
        self.q_bytes = self.KB * WARP * 8                      # 4608: the lane-packed FP8 query of one row
        keys_b = tok * self.pitch_w * 4
        lg_b = H * tok * 4
        pr_b = digits * self.R * 256
        lp_b = self.TT * WARP * 4 * 4
        self.smem_bytes = keys_b + lg_b + pr_b + lp_b + self.q_bytes + 1024
        # dsm merge, push form: CTA r of the row's cluster owns (head r // 2, dims 256 (r % 2) .. + 255); every CTA
        # stages, per owner, its 256 partial floats + (mx, l) (SLOT floats, 16-byte multiple) and pushes them into the
        # owner's inbox (st.async, completing on the owner's mbarrier)
        self.SLOT = 256 + 4
        if self.dsm:
            assert self.nb == 16 and H * self.latent // self.nb == 256 and self.threads == 512
            assert self.nb * self.SLOT <= tok * self.pitch_w               # stage aliases the (dead) key rows
            self.smem_bytes += self.nb * self.SLOT * 4 + H * 2 * 4 + 64

    @cute.jit
    def __call__(self, q8: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, partial: cute.Tensor,
                 stats: cute.Tensor, cnt: cute.Tensor, out: cute.Tensor, loc: cute.Tensor, rows: Int32, stream):
        tm = cute.make_tiled_mma(fp8_mma_op())
        cl = [self.nb, 1, 1] if self.dsm else None
        if cutlass.const_expr(self.min_blocks > 0):
            self.kernel(q8, kv32, sel, partial, stats, cnt, out, loc, tm).launch(
                grid=[rows * self.nb, 1, 1], block=[self.threads, 1, 1], smem=self.smem_bytes, stream=stream,
                use_pdl=True, min_blocks_per_mp=self.min_blocks, preferred_smem_carveout=100, cluster=cl)
        else:
            self.kernel(q8, kv32, sel, partial, stats, cnt, out, loc, tm).launch(
                grid=[rows * self.nb, 1, 1], block=[self.threads, 1, 1], smem=self.smem_bytes, stream=stream,
                use_pdl=True, cluster=cl)

    @cute.kernel
    def kernel(self, q8: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, partial: cute.Tensor,
               stats: cute.Tensor, cnt: cute.Tensor, out: cute.Tensor, loc: cute.Tensor, tm: cute.TiledMma):
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // self.nb
        blk = bidx - m * self.nb
        base = blk * self.tok
        smem = cutlass.utils.SmemAllocator()
        keys = smem.allocate_tensor(Int32, cute.make_layout((self.tok * self.pitch_w,)), byte_alignment=16)
        lg = smem.allocate_tensor(Float32, cute.make_layout((self.H * self.tok,)), byte_alignment=16)
        probs = smem.allocate_tensor(Float8E4M3FN, cute.make_layout((self.digits * self.R * 256,)), byte_alignment=16)
        lpart = smem.allocate_tensor(Float32, cute.make_layout((self.TT * WARP * 4,)), byte_alignment=16)
        qsm = smem.allocate_tensor(Float8E4M3FN, cute.make_layout((self.q_bytes,)), byte_alignment=16)
        last = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        if cutlass.const_expr(self.dsm):
            # stage aliases the key rows: written only after every warp's last P x V read of them (CTA barrier)
            stage = cute.make_tensor(cute.recast_ptr(keys.iterator, dtype=Float32), cute.make_layout((self.nb * self.SLOT,)))
            ssm = smem.allocate_tensor(Float32, cute.make_layout((self.H * 2,)), byte_alignment=16)
            inbox = smem.allocate_tensor(Float32, cute.make_layout((self.nb * self.SLOT,)), byte_alignment=16)
            ibar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
            if t == 0:
                cute.arch.mbarrier_init(ibar.iterator, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(ibar.iterator, self.nb * self.SLOT * 4)
            cute.arch.mbarrier_init_fence()
            cute.arch.cluster_arrive_relaxed()                 # waited before the first push: every inbox is armed

        # everything below reads producer data (the query; the cache rows unless pregather): wait first
        if cutlass.const_expr(not self.pregather):
            if cutlass.const_expr(IKET):
                _iket.range_push("ac_wait")
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(IKET):
                _iket.range_pop()
        if cutlass.const_expr(IKET):
            _iket.range_push("ac_work")
        if cutlass.const_expr(not self.pregather):
            cute.arch.griddepcontrol_launch_dependents()
        # ---- gather the chunk's rows: piece q = t + i * threads is 16 bytes (q % 36) of entry base + q // 36
        wvs = []
        dofs = []
        if cutlass.const_expr(self.own_n > 0):
            req0 = (m // Int32(self.own_n)) * Int32(self.own_n)
            owns = [loc[req0 + Int32(j)].to(Int32) for j in range(self.own_n)]     # slots < 2^27 (KEY_BITS)
        own_mask = Int32(0)                                    # bit i: piece i belongs to one of the request's own slots
        for i in cutlass.range_constexpr(self.iters):
            piece = t + i * self.threads
            tl = piece // self.ppr
            pc = piece - tl * self.ppr
            s = sel[m * self.topk + base + tl]
            sv = s if s >= 0 else Int32(0)
            src = cute.make_tensor((kv32.iterator + (sv.to(Int64) * Int64(KV_WORDS) + Int64(pc * 4))).align(16),
                                   cute.make_layout((4,)))
            wv = cute.make_rmem_tensor((4,), Int32)
            cute.autovec_copy(src, wv)
            wvs.append(wv)
            dofs.append(tl * self.pitch_w + pc * 4)
            if cutlass.const_expr(self.own_n > 0):
                isown = sv == owns[0]
                for j in cutlass.range_constexpr(1, self.own_n):
                    isown = isown | (sv == owns[j])
                isown = isown & (s >= 0)
                own_mask = own_mask | (isown.to(Int32) << Int32(i))
        if cutlass.const_expr(self.pregather):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(self.own_n > 0):
                # this call's own rows are complete now (their writer, the previous grid, has completed): re-load them
                if own_mask != Int32(0):
                    for i in cutlass.range_constexpr(self.iters):
                        if ((own_mask >> Int32(i)) & Int32(1)) != Int32(0):
                            piece = t + i * self.threads
                            tl = piece // self.ppr
                            pc = piece - tl * self.ppr
                            sv = sel[m * self.topk + base + tl]          # >= 0: own_mask holds valid entries only
                            src = cute.make_tensor((kv32.iterator + (sv.to(Int64) * Int64(KV_WORDS)
                                                                     + Int64(pc * 4))).align(16), cute.make_layout((4,)))
                            cute.autovec_copy(src, wvs[i])
        # the row's query into the lane-packed B layout: thread t moves 8 bytes (two 4-byte k groups)
        for i in cutlass.range_constexpr((self.q_bytes // 8 + self.threads - 1) // self.threads):
            qi = t + i * self.threads
            if qi < self.q_bytes // 8:
                hq = qi // (KV_ROW // 8)
                k0 = (qi - hq * (KV_ROW // 8)) * 8
                qv = cute.make_rmem_tensor((8,), Float8E4M3FN)
                cute.autovec_copy(cute.make_tensor((q8.iterator + ((m * self.H + hq) * KV_ROW + k0)).align(8),
                                                   cute.make_layout((8,))), qv)
                for j in cutlass.range_constexpr(2):
                    a4 = cute.make_rmem_tensor((4,), Float8E4M3FN)
                    for c in cutlass.range_constexpr(4):
                        a4[c] = qv[4 * j + c]
                    off = packed_act_index(hq, k0 + 4 * j)
                    cute.autovec_copy(a4, cute.make_tensor((qsm.iterator + off).align(4), cute.make_layout((4,))))
        thr = tm.get_slice(lane)
        row0, row1, k0_, k1_ = _lane_rows(thr)
        tile = warp // self.KH
        khalf = warp - tile * self.KH
        j0 = tile * MMA_ROWS_A + row0
        j1 = tile * MMA_ROWS_A + row1
        ok0 = sel[m * self.topk + base + j0] >= 0
        ok1 = sel[m * self.topk + base + j1] >= 0
        for i in cutlass.range_constexpr(self.iters):
            dst = cute.make_tensor((keys.iterator + dofs[i]).align(16), cute.make_layout((4,)))
            cute.autovec_copy(wvs[i], dst)
        cute.arch.barrier()

        # ---- logits: warp = (token tile, K half); A = staged key rows via ldmatrix.x4, B = the packed query
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        fref = qsm.iterator
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(partial.iterator,
                                                                 cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        arow = (tile * MMA_ROWS_A + (lane & 15)) * self.pitch_w + (lane >> 4) * 4
        for jj in cutlass.range_constexpr(self.kper):
            kb = khalf * self.kper + jj
            rbq = tm.make_fragment_B(thr.partition_B(cute.make_tensor(fref, cute.make_layout((MMA_ROWS_B, MMA_K)))))
            cute.autovec_copy(cute.make_tensor((qsm.iterator + (kb * WARP + lane) * 8).align(8),
                                               cute.make_layout(((4, 2), 1, 1))), rbq)
            addr = (keys.iterator + (arow + kb * 8)).toint()
            w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_X4_B16, write_only_types=[Int32, Int32, Int32, Int32],
                                                  read_only_args=[addr])
            ra32 = cute.make_rmem_tensor((4,), Int32)
            ra32[0] = w0
            ra32[1] = w1
            ra32[2] = w2
            ra32[3] = w3
            ra = cute.make_tensor(cute.recast_ptr(ra32.iterator, dtype=Float8E4M3FN),
                                  cute.make_layout(((4, 2, 2), 1, 1)))
            cute.gemm(tm, rC, ra, rbq, rC)
        t00 = rC[((0, 0), 0, 0)]
        t10 = rC[((1, 0), 0, 0)]
        t01 = rC[((0, 1), 0, 0)]
        t11 = rC[((1, 1), 0, 0)]
        if khalf == 1:                                         # fixed-order combine of the two K halves
            base4 = (tile * WARP + lane) * 4
            lpart[base4 + 0] = t00
            lpart[base4 + 1] = t10
            lpart[base4 + 2] = t01
            lpart[base4 + 3] = t11
        cute.arch.barrier()
        sc = Float32(self.scale)
        neg = Float32(NEG_BIG)
        if khalf == 0:
            base4 = (tile * WARP + lane) * 4
            t00 = t00 + lpart[base4 + 0]
            t10 = t10 + lpart[base4 + 1]
            t01 = t01 + lpart[base4 + 2]
            t11 = t11 + lpart[base4 + 3]
            lg[h0 * self.tok + j0] = (t00 * sc) if ok0 else neg
            lg[h1 * self.tok + j0] = (t10 * sc) if ok0 else neg
            lg[h0 * self.tok + j1] = (t01 * sc) if ok1 else neg
            lg[h1 * self.tok + j1] = (t11 * sc) if ok1 else neg
        cute.arch.barrier()

        # ---- chunk-local softmax, one warp per head; the FP8 digits of e * 448 in the packed B layout
        if warp < self.H:
            h = warp
            xs = []
            xmax = neg
            for c in cutlass.range_constexpr(self.per_lane):
                x = lg[h * self.tok + lane + c * WARP]
                xs.append(x)
                xmax = x if x > xmax else xmax
            wmax = cute.arch.warp_redux_sync(xmax, "fmax")
            es = []
            esum = Float32(0.0)
            for c in cutlass.range_constexpr(self.per_lane):
                e = cute.math.exp(xs[c] - wmax)
                e = e if xs[c] > Float32(-1.0e38) else Float32(0.0)
                es.append(e)
                esum = esum + e
            tot = cute.arch.warp_reduction(esum, operator.add) * Float32(FP8_MAX)
            if lane == 0:
                if cutlass.const_expr(self.dsm):
                    ssm[h * 2] = wmax
                    ssm[h * 2 + 1] = tot
                else:
                    stats[((m * self.nb + blk) * self.H + h) * 2] = wmax
                    stats[((m * self.nb + blk) * self.H + h) * 2 + 1] = tot
            for c in cutlass.range_constexpr(self.per_lane):
                rem = es[c] * Float32(FP8_MAX)
                at = packed_act_index(h, lane + c * WARP)
                for dg in cutlass.range_constexpr(self.digits):
                    a8 = rem.to(Float8E4M3FN)
                    probs[dg * (self.R * 256) + at] = a8
                    rem = (rem - a8.to(Float32)) * Float32(16.0)
        cute.arch.barrier()

        # ---- P x V: warp w owns latent tiles w, w + warps, ...; A = the staged rows transposed (LDSM_T_B8)
        pbase = (m * self.nb + blk) * self.H * self.latent
        held = []                                              # dsm: (value, head, dim) until the keys are dead
        for i in cutlass.range_constexpr(self.dper):
            dt = warp + i * self.warps
            rCs = []
            for dg in cutlass.range_constexpr(self.digits):
                rc = tm.make_fragment_C(thr.partition_C(cute.make_tensor(partial.iterator,
                                                                         cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
                rc.fill(0.0)
                rCs.append(rc)
            for kb in cutlass.range_constexpr(self.R):
                addr = (keys.iterator + ((kb * WARP + lane) * self.pitch_w + dt * 4)).toint()
                w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32],
                                                      read_only_args=[addr])
                ra32 = cute.make_rmem_tensor((4,), Int32)
                ra32[0] = w0
                ra32[1] = w1
                ra32[2] = w2
                ra32[3] = w3
                ra = cute.make_tensor(cute.recast_ptr(ra32.iterator, dtype=Float8E4M3FN),
                                      cute.make_layout(((4, 2, 2), 1, 1)))
                for dg in cutlass.range_constexpr(self.digits):
                    rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(fref, cute.make_layout((MMA_ROWS_B, MMA_K)))))
                    srcB = cute.make_tensor((probs.iterator + (dg * (self.R * 256) + (kb * WARP + lane) * 8)).align(8),
                                            cute.make_layout(((4, 2), 1, 1)))
                    cute.autovec_copy(srcB, rb)
                    cute.gemm(tm, rCs[dg], ra, rb, rCs[dg])
            for a in cutlass.range_constexpr(2):
                for bb in cutlass.range_constexpr(2):
                    val = rCs[0][((a, bb), 0, 0)]
                    for dg in cutlass.range_constexpr(1, self.digits):
                        val = val + rCs[dg][((a, bb), 0, 0)] * Float32(1.0 / 16.0 ** dg)
                    hh = h0 if a == 0 else h1
                    dd = dt * MMA_ROWS_A + (row0 if bb == 0 else row1)
                    if cutlass.const_expr(self.dsm):
                        held.append((val, hh, dd))
                    else:
                        partial[pbase + hh * self.latent + dd] = val
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("ac_merge")
        if cutlass.const_expr(self.dsm):
            cute.arch.barrier()                                # every warp's reads of the key rows are done
            for (val, hh, dd) in held:
                stage[(hh * 2 + dd // 256) * self.SLOT + dd % 256] = val
            if t < 2 * self.nb:                                # (mx, l) of head o // 2 into slot o
                stage[(t // 2) * self.SLOT + 256 + t % 2] = ssm[(t // 4) * 2 + t % 2]
            self.dsm_merge(t, m, blk, stage, inbox, ibar, out)
        elif cutlass.const_expr(self.spin):
            self.spin_merge(t, m, blk, partial, stats, cnt, out)
        else:
            self.last_merge(t, m, partial, stats, cnt, out, last)
        if cutlass.const_expr(IKET):
            _iket.range_pop()

    @cute.jit
    def dsm_merge(self, t, m, blk, stage, inbox, ibar, out):
        """Push merge: this CTA's slot o of `stage` (head o // 2, dims 256 (o % 2) .., + its (mx, l)) goes to CTA o's
        inbox slot blk by st.async (16-byte register-sourced remote stores); the owner waits on its mbarrier for all
        nb slots (no cluster barrier after the work: nothing reads a peer's shared memory, and a CTA cannot exit
        before every store into it has landed), then merges its 256 dims locally:
        out = sum_c w_c P_c / sum_c w_c l_c, w_c = exp(mx_c - MX), BF16."""
        cute.arch.barrier()                                    # stage complete (local generic writes)
        cute.arch.cluster_wait()                               # every peer's inbox mbarrier is armed
        # st.async: register-sourced 16-byte remote stores completing on the owner's mbarrier -- no source buffer whose
        # lifetime would need a cluster barrier before exit (a bulk copy from shared memory would)
        CH = self.SLOT // 4                                    # 16-byte chunks per slot
        lbar = ibar.iterator.toint()
        lin = (inbox.iterator + blk * self.SLOT).toint()
        for i in cutlass.range_constexpr((self.nb * CH + self.threads - 1) // self.threads):
            q = t + i * self.threads
            if q < self.nb * CH:
                o = q // CH                                    # owner rank
                ch = q - o * CH
                v = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((stage.iterator + (o * self.SLOT + ch * 4)).align(16),
                                                   cute.make_layout((4,))), v)
                dst = cute.arch.inline_ptx("mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};", write_only_types=[Int32],
                                           read_only_args=[lin + ch * 16, o])
                bar = cute.arch.inline_ptx("mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};", write_only_types=[Int32],
                                           read_only_args=[lbar, o])
                cute.arch.inline_ptx("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 "
                                     "[{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}}, [{$r5}];",
                                     read_only_args=[dst, v[0], v[1], v[2], v[3], bar])
        cute.arch.mbarrier_wait(ibar.iterator, 0)              # all nb slots of this CTA's inbox landed
        hm = blk // 2
        if t < 256:
            mx = Float32(NEG_BIG)
            for c in cutlass.range_constexpr(self.nb):
                v = inbox[c * self.SLOT + 256]
                mx = v if v > mx else mx
            den = Float32(0.0)
            acc = Float32(0.0)
            for c in cutlass.range_constexpr(self.nb):
                mv = inbox[c * self.SLOT + 256]
                w = cute.math.exp(mv - mx)
                w = w if mv > Float32(-1.0e38) else Float32(0.0)
                den = den + w * inbox[c * self.SLOT + 257]
                acc = acc + w * inbox[c * self.SLOT + t]
            out[(m * self.H + hm) * self.latent + (blk % 2) * 256 + t] = (acc / den).to(BFloat16)

    @cute.jit
    def spin_merge(self, t, m, blk, partial, stats, cnt, out):
        """Epoch barrier on cnt[m] (it only grows, by nb per call: this call's target is the next multiple of nb above
        the value read before arriving), then CTA blk merges (head blk // 2, dims 256 (blk % 2) .. + 255): thread
        t < 64 owns 4 dims, all nb partials' float4s in flight."""
        cute.arch.barrier()                                    # every partial / stats store of this CTA is issued
        if t == 0:
            caddr = (cnt.iterator + m).toint()
            entry = cute.arch.inline_ptx("ld.relaxed.gpu.global.s32 {$w0}, [{$r0}];", write_only_types=[Int32],
                                         read_only_args=[caddr])
            target = (entry // Int32(self.nb) + 1) * Int32(self.nb)
            cute.arch.inline_ptx("red.release.gpu.global.add.s32 [{$r0}], 1;", read_only_args=[caddr])
            seen = cute.arch.inline_ptx("ld.acquire.gpu.global.s32 {$w0}, [{$r0}];", write_only_types=[Int32],
                                        read_only_args=[caddr])
            while seen < target:
                cute.arch.inline_ptx("nanosleep.u32 8;")
                seen = cute.arch.inline_ptx("ld.acquire.gpu.global.s32 {$w0}, [{$r0}];", write_only_types=[Int32],
                                            read_only_args=[caddr])
            cute.arch.fence_acq_rel_gpu()                      # (L1 invalidate) the peers' partials come from L2
        cute.arch.barrier()
        if t < 64:
            hm = blk // 2
            d0 = (blk % 2) * 256 + t * 4
            sts = []
            mx = Float32(NEG_BIG)
            for c in cutlass.range_constexpr(self.nb):
                v = stats[((m * self.nb + c) * self.H + hm) * 2]
                sts.append(v)
                mx = v if v > mx else mx
            pvs = []
            for c in cutlass.range_constexpr(self.nb):
                pv = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((partial.iterator + (((m * self.nb + c) * self.H + hm) * self.latent
                                                                       + d0)).align(16), cute.make_layout((4,))), pv)
                pvs.append(pv)
            den = Float32(0.0)
            acc = cute.make_rmem_tensor((4,), Float32)
            acc.fill(0.0)
            for c in cutlass.range_constexpr(self.nb):
                w = cute.math.exp(sts[c] - mx)
                w = w if sts[c] > Float32(-1.0e38) else Float32(0.0)
                den = den + w * stats[((m * self.nb + c) * self.H + hm) * 2 + 1]
                for i in cutlass.range_constexpr(4):
                    acc[i] = acc[i] + w * pvs[c][i]
            inv = Float32(1.0) / den
            o4 = cute.make_rmem_tensor((4,), BFloat16)
            for i in cutlass.range_constexpr(4):
                o4[i] = (acc[i] * inv).to(BFloat16)
            cute.autovec_copy(o4, cute.make_tensor((out.iterator + ((m * self.H + hm) * self.latent + d0)).align(8),
                                                   cute.make_layout((4,))))

    @cute.jit
    def last_merge(self, t, m, partial, stats, cnt, out, last):
        neg = Float32(NEG_BIG)
        # ---- fused merge: the row's last CTA combines its nb partials
        cute.arch.barrier()                                    # every partial / stats store of this CTA is issued
        if t == 0:
            cute.arch.fence_acq_rel_gpu()                      # release them at gpu scope (cumulative over the barrier)
            old = cute.arch.atomic_add(cnt.iterator + m, Int32(1), sem="acq_rel", scope="gpu")
            last[0] = old
        cute.arch.barrier()
        if last[0] == Int32(self.nb - 1):                      # block-uniform: this CTA arrived last for row m
            cute.arch.fence_acq_rel_gpu()                      # acquire the other CTAs' stores
            hm = t // (self.latent // 8)                       # 512 threads = 8 heads x 64 threads x 8 dims
            d0 = (t - hm * (self.latent // 8)) * 8
            sts = []
            mx = neg
            for c in cutlass.range_constexpr(self.nb):
                v = stats[((m * self.nb + c) * self.H + hm) * 2]
                sts.append(v)
                mx = v if v > mx else mx
            pvs = []
            for c in cutlass.range_constexpr(self.nb):
                pv = cute.make_rmem_tensor((8,), Float32)
                cute.autovec_copy(cute.make_tensor((partial.iterator + (((m * self.nb + c) * self.H + hm) * self.latent
                                                                       + d0)).align(16), cute.make_layout((8,))), pv)
                pvs.append(pv)
            den = Float32(0.0)
            acc = cute.make_rmem_tensor((8,), Float32)
            acc.fill(0.0)
            for c in cutlass.range_constexpr(self.nb):
                w = cute.math.exp(sts[c] - mx)
                w = w if sts[c] > Float32(-1.0e38) else Float32(0.0)
                den = den + w * stats[((m * self.nb + c) * self.H + hm) * 2 + 1]
                for i in cutlass.range_constexpr(8):
                    acc[i] = acc[i] + w * pvs[c][i]
            inv = Float32(1.0) / den
            o8 = cute.make_rmem_tensor((8,), BFloat16)
            for i in cutlass.range_constexpr(8):
                o8[i] = (acc[i] * inv).to(BFloat16)
            cute.autovec_copy(o8, cute.make_tensor((out.iterator + ((m * self.H + hm) * self.latent + d0)).align(16),
                                                   cute.make_layout((8,))))
            if t == 0:
                cnt[m] = Int32(0)                              # re-arm (the next call's CTAs run after this grid)


# ------------------------------------------------------------------------------------------------------ AttnMerge
class AttnMerge:
    """compressed[m, h, :] = sum_c exp(mx_c - MX) partial_c / sum_c exp(mx_c - MX) s_c, BF16. One 128-thread block per
    (row, head), 4 consecutive latent dims per thread, chunks in fixed order."""

    def __init__(self, H: int, nb: int, latent: int = 512):
        assert latent == 512
        self.H, self.nb, self.latent = H, nb, latent

    @cute.jit
    def __call__(self, partial: cute.Tensor, stats: cute.Tensor, out: cute.Tensor, rows: Int32, stream):
        self.kernel(partial, stats, out).launch(grid=[rows * self.H, 1, 1], block=[128, 1, 1], stream=stream,
                                                use_pdl=True)

    @cute.kernel
    def kernel(self, partial: cute.Tensor, stats: cute.Tensor, out: cute.Tensor):
        if cutlass.const_expr(IKET):
            _iket.range_push("mg_wait")
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mg_work")
        cute.arch.griddepcontrol_launch_dependents()
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        m = bidx // self.H
        h = bidx - m * self.H
        neg = Float32(NEG_BIG)
        sts = []
        sms = []
        mx = neg
        for b in cutlass.range_constexpr(self.nb):
            at = ((m * self.nb + b) * self.H + h) * 2
            v = stats[at]
            sts.append(v)
            sms.append(stats[at + 1])
            mx = v if v > mx else mx
        ws = []
        den = Float32(0.0)
        for b in cutlass.range_constexpr(self.nb):
            w = cute.math.exp(sts[b] - mx)
            w = w if sts[b] > Float32(-1.0e38) else Float32(0.0)
            ws.append(w)
            den = den + w * sms[b]
        acc = cute.make_rmem_tensor((4,), Float32)
        acc.fill(0.0)
        for b in cutlass.range_constexpr(self.nb):
            v4 = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((partial.iterator + (((m * self.nb + b) * self.H + h) * self.latent
                                                                    + t * 4)).align(16), cute.make_layout((4,))), v4)
            for i in cutlass.range_constexpr(4):
                acc[i] = acc[i] + ws[b] * v4[i]
        inv = Float32(1.0) / den
        o4 = cute.make_rmem_tensor((4,), BFloat16)
        for i in cutlass.range_constexpr(4):
            o4[i] = (acc[i] * inv).to(BFloat16)
        cute.autovec_copy(o4, cute.make_tensor((out.iterator + ((m * self.H + h) * self.latent + t * 4)).align(8),
                                               cute.make_layout((4,))))
        if cutlass.const_expr(IKET):
            _iket.range_pop()


HASH_MUL = 0x9E3779B1


def union_cap(n, tok=128, topk=2048):
    return n * topk + tok                                 # per-request stride of ukeys / umask: room for a sub-tile tail


@cute.jit
def _block_excl_scan(v: Int32, buf: cute.Tensor, buf2: cute.Tensor, nwarps: cutlass.Constexpr[int]):
    """Exclusive prefix sum of `v` over the block (and the block total). buf / buf2: >= 32 Int32 smem slots each."""
    lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
    x = v
    for sh in cutlass.range_constexpr(5):
        y = cute.arch.shuffle_sync_up(x, offset=1 << sh, mask_and_clamp=0)
        x = x + (y if lane >= (1 << sh) else Int32(0))
    if lane == 31:
        buf[warp] = x
    cute.arch.barrier()
    if warp == 0:
        w = buf[lane] if lane < nwarps else Int32(0)
        for sh in cutlass.range_constexpr(5):
            y = cute.arch.shuffle_sync_up(w, offset=1 << sh, mask_and_clamp=0)
            w = w + (y if lane >= (1 << sh) else Int32(0))
        buf2[lane] = w
    cute.arch.barrier()
    pre = buf2[warp - 1] if warp > 0 else Int32(0)
    return pre + x - v, buf2[nwarps - 1]


class UnionBuild:

    KEY_BITS = 27                                         # slots < 2^27 (asserted on the host)

    def __init__(self, n: int, topk: int = 2048, ts: int = 16384, threads: int = 1024, tok: int = 128,
                 l2pf: bool = False):
        assert ts % (threads // WARP * WARP) == 0 and n * topk <= ts * 3 // 4 and (n * topk) % threads == 0
        assert n <= 32 - self.KEY_BITS
        self.n, self.topk, self.ts, self.threads, self.tok = n, topk, ts, threads, tok
        self.l2pf = l2pf                                  # prefetch.global.L2 of every union row after writing it
        self.warps = threads // WARP
        self.cap = union_cap(n, tok, topk)
        self.per = ts // threads                          # table words initialized per thread
        self.wrange = ts // self.warps                    # table words scanned per warp
        self.smem_bytes = ts * 4 + 512

    @cute.jit
    def __call__(self, sel: cute.Tensor, kv8: cute.Tensor, ukeys: cute.Tensor, umask: cute.Tensor,
                 ucnt: cute.Tensor, B: Int32, stream):
        self.kernel(sel, kv8, ukeys, umask, ucnt).launch(grid=[B, 1, 1], block=[self.threads, 1, 1],
                                                         smem=self.smem_bytes, stream=stream)

    @cute.kernel
    def kernel(self, sel: cute.Tensor, kv8: cute.Tensor, ukeys: cute.Tensor, umask: cute.Tensor,
               ucnt: cute.Tensor):
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        tab = smem.allocate_tensor(Int32, cute.make_layout((self.ts,)), byte_alignment=16)
        sb1 = smem.allocate_tensor(Int32, cute.make_layout((32,)), byte_alignment=16)
        sb2 = smem.allocate_tensor(Int32, cute.make_layout((32,)), byte_alignment=16)
        ents = []
        for i in cutlass.range_constexpr(self.n * self.topk // self.threads):
            ents.append(sel[b * (self.n * self.topk) + t + i * self.threads])
        for i in cutlass.range_constexpr(self.per):
            tab[t + i * self.threads] = Int32(-1)
        cute.arch.barrier()
        hmask = cutlass.Uint32(self.ts - 1)
        shift = 32 - (self.ts.bit_length() - 1)
        kmask = Int32((1 << self.KEY_BITS) - 1)
        for i in cutlass.range_constexpr(self.n * self.topk // self.threads):
            r = (t + i * self.threads) // self.topk
            sv = ents[i]
            if sv >= 0:
                bit = Int32(1) << (r + self.KEY_BITS)
                h = ((sv.to(cutlass.Uint32) * cutlass.Uint32(HASH_MUL)) >> shift) & hmask
                pending = Int32(1)
                while pending != Int32(0):
                    old = cute.arch.atomic_cas(tab.iterator + h.to(Int32), cmp=Int32(-1), val=sv | bit)
                    if old == Int32(-1):
                        pending = Int32(0)
                    elif (old & kmask) == sv:
                        cute.arch.atomic_or(tab.iterator + h.to(Int32), bit)
                        pending = Int32(0)
                    else:
                        h = (h + cutlass.Uint32(1)) & hmask
        cute.arch.barrier()
        # ---- compaction, pass 1: per-warp counts of occupied words (lane-consecutive reads: conflict-free)
        wbase = warp * self.wrange
        cnt = Int32(0)
        for k in cutlass.range_constexpr(self.wrange // WARP):
            occ = tab[wbase + k * WARP + lane] != Int32(-1)
            cnt = cnt + cute.arch.popc(cute.arch.vote_ballot_sync(occ))
        off, total = _block_excl_scan(cnt if lane == 0 else Int32(0), sb1, sb2, self.warps)
        woff = cute.arch.shuffle_sync(off, 0)             # this warp's first output index (lane 0's exclusive sum)
        # ---- pass 2: write the occupied words in table order
        base = b * self.cap
        below = (Int32(1) << lane) - Int32(1)
        for k in cutlass.range_constexpr(self.wrange // WARP):
            wd = tab[wbase + k * WARP + lane]
            occ = wd != Int32(-1)
            bal = cute.arch.vote_ballot_sync(occ)
            if occ:
                o = woff + cute.arch.popc(bal & below)
                ukeys[base + o] = wd                         # packed: slot | row bits << KEY_BITS
                umask[base + o] = (wd.to(cutlass.Uint32) >> self.KEY_BITS).to(Int32)
                if cutlass.const_expr(self.l2pf):
                    ra = kv8.iterator.toint() + (wd & kmask).to(Int64) * Int64(KV_ROW)
                    for ln in cutlass.range_constexpr(5):
                        cute.arch.inline_ptx("prefetch.global.L2 [{$r0}];", read_only_args=[ra + Int64(ln * 128)])
            woff = woff + cute.arch.popc(bal)
        if t == 0:
            ucnt[b] = total


class AttnUnion:
    """K_b CTAs per request; see the section comment. partial [B, K_b, n * H, 512] FP32 (= 448 * sum_k e_k V_k over
    the CTA's entries, e_k = exp(l_k - mx)), stats [B, K_b, n * H, 2] = (mx, 448 * sum_k e_k)."""

    def __init__(self, n: int, kb: int, H: int, scale: float, tok: int = 128, digits: int = 1, topk: int = 2048,
                 pitch_pad: int = 4):
        assert H == MMA_ROWS_B and tok == 128 and 1 <= n <= 8 and digits in (1, 2, 3)
        self.n, self.kb, self.H, self.scale, self.tok, self.digits = n, kb, H, float(scale), tok, digits
        self.latent = 512
        self.Q = n * H
        self.cap = union_cap(n, tok, topk)
        self.slice_max = (n * topk + kb - 1) // kb + 1    # entries of one CTA's slice, at most
        self.R = tok // MMA_K                             # 4: 32-key chunks of a sub-tile (P x V K chunks)
        self.TT = tok // MMA_ROWS_A                       # 8: 16-key logits tiles
        self.KB = KV_ROW // MMA_K                         # 18 logits K chunks
        self.warps, self.threads = 16, 512
        assert self.TT * 2 == self.warps                  # warp w: key tile w // 2, rows of parity w % 2
        self.pitch_w = KV_WORDS + pitch_pad
        self.ppr = KV_ROW // 16
        self.iters = tok * self.ppr // self.threads       # 9 sixteen-byte pieces per thread per sub-tile
        self.dper = (self.latent // MMA_ROWS_A) // self.warps    # 2 latent tiles per warp in P x V
        self.qper = (self.Q + self.warps - 1) // self.warps      # queries per warp in the softmax (<= 3)
        self.q_bytes = self.KB * WARP * 8                 # 4608: one row's lane-packed FP8 query
        self.keys_w = tok * self.pitch_w
        kb_ = 2 * self.keys_w * 4
        self.idx_n = self.slice_max + tok                # slot / mask staging, padded by one sub-tile
        self.smem_bytes = (kb_ + n * self.q_bytes + self.Q * tok * 4 + digits * n * self.R * 256
                           + 2 * self.idx_n * 4 + self.Q * 4 + 1024)
        assert self.smem_bytes <= 227 * 1024, self.smem_bytes

    @cute.jit
    def __call__(self, q8: cute.Tensor, kv32: cute.Tensor, ukeys: cute.Tensor, umask: cute.Tensor,
                 ucnt: cute.Tensor, partial: cute.Tensor, stats: cute.Tensor, B: Int32, stream):
        tm = cute.make_tiled_mma(fp8_mma_op())
        self.kernel(q8, kv32, ukeys, umask, ucnt, partial, stats, tm).launch(
            grid=[self.kb, B, 1], block=[self.threads, 1, 1], smem=self.smem_bytes, stream=stream, use_pdl=True)

    @cute.jit
    def issue_gather(self, keys, boff, j, t, kv32, sidx, nent, atom):
        """cp.async the rows of sub-tile j (entries j * tok .. of the slice) into the keys buffer at word `boff`."""
        for i in cutlass.range_constexpr(self.iters):
            piece = t + i * self.threads
            tl = piece // self.ppr
            pc = piece - tl * self.ppr
            e = j * self.tok + tl
            s = sidx[e] if e < nent else Int32(0)
            src = cute.make_tensor((kv32.iterator + (s.to(Int64) * Int64(KV_WORDS) + Int64(pc * 4))).align(16),
                                   cute.make_layout((4,)))
            dst = cute.make_tensor((keys.iterator + (boff + tl * self.pitch_w + pc * 4)).align(16),
                                   cute.make_layout((4,)))
            cute.copy(atom, src, dst)
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def kernel(self, q8: cute.Tensor, kv32: cute.Tensor, ukeys: cute.Tensor, umask: cute.Tensor,
               ucnt: cute.Tensor, partial: cute.Tensor, stats: cute.Tensor, tm: cute.TiledMma):
        t, _, _ = cute.arch.thread_idx()
        c, b, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        smem = cutlass.utils.SmemAllocator()
        keys = smem.allocate_tensor(Int32, cute.make_layout((2 * self.keys_w,)), byte_alignment=16)
        qsm = smem.allocate_tensor(Float8E4M3FN, cute.make_layout((self.n * self.q_bytes,)), byte_alignment=16)
        lg = smem.allocate_tensor(Float32, cute.make_layout((self.Q * self.tok,)), byte_alignment=16)
        probs = smem.allocate_tensor(Float8E4M3FN, cute.make_layout((self.digits * self.n * self.R * 256,)),
                                     byte_alignment=16)
        sidx = smem.allocate_tensor(Int32, cute.make_layout((self.idx_n,)), byte_alignment=16)
        smsk = smem.allocate_tensor(Int32, cute.make_layout((self.idx_n,)), byte_alignment=16)
        alpha = smem.allocate_tensor(Float32, cute.make_layout((self.Q,)), byte_alignment=16)
        atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), Int32,
                                   num_bits_per_copy=128)

        # ---- this CTA's slice of the request's union (UnionBuild completed before this grid: event edge)
        U = ucnt[b]
        lo = (c * U) // self.kb
        hi = ((c + 1) * U) // self.kb
        nent = hi - lo
        ubase = b * self.cap + lo
        for i in cutlass.range_constexpr((self.idx_n + self.threads - 1) // self.threads):
            e = t + i * self.threads
            if e < self.idx_n:
                okv = e < nent
                sidx[e] = (ukeys[ubase + e] & Int32((1 << UnionBuild.KEY_BITS) - 1)) if okv else Int32(0)
                smsk[e] = umask[ubase + e] if okv else Int32(0)
        cute.arch.barrier()
        nsub = (nent + (self.tok - 1)) // self.tok
        # the first sub-tile's rows before the PDL wait: the pool rows this call wrote are complete (every grid of the
        # chain waits before it triggers), and cp.async.cg reads L2
        if nsub > 0:
            self.issue_gather(keys, Int32(0), Int32(0), t, kv32, sidx, nent, atom)
        cute.arch.griddepcontrol_wait()                       # the query q8 is the producer's data
        cute.arch.griddepcontrol_launch_dependents()
        # ---- the request's n queries into the lane-packed B layout (row r at qsm + r * q_bytes)
        for i in cutlass.range_constexpr((self.n * self.q_bytes // 8 + self.threads - 1) // self.threads):
            qi = t + i * self.threads
            if qi < self.n * self.q_bytes // 8:
                hq = qi // (KV_ROW // 8)                      # query index r * H + h
                k0 = (qi - hq * (KV_ROW // 8)) * 8
                rq = hq // self.H
                hh = hq - rq * self.H
                qv = cute.make_rmem_tensor((8,), Float8E4M3FN)
                cute.autovec_copy(cute.make_tensor((q8.iterator + ((b * self.Q + hq) * KV_ROW + k0)).align(8),
                                                   cute.make_layout((8,))), qv)
                for jj in cutlass.range_constexpr(2):
                    a4 = cute.make_rmem_tensor((4,), Float8E4M3FN)
                    for cc in cutlass.range_constexpr(4):
                        a4[cc] = qv[4 * jj + cc]
                    off = rq * self.q_bytes + packed_act_index(hh, k0 + 4 * jj)
                    cute.autovec_copy(a4, cute.make_tensor((qsm.iterator + off).align(4), cute.make_layout((4,))))

        thr = tm.get_slice(lane)
        row0, row1, k0_, k1_ = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        h0 = idc[((0, 0), 0, 0)][1]
        h1 = idc[((1, 1), 0, 0)][1]
        tile = warp // 2
        rpar = warp - tile * 2                                # this warp's rows in the logits phase: r = rpar mod 2
        j0 = tile * MMA_ROWS_A + row0
        j1 = tile * MMA_ROWS_A + row1
        sc = Float32(self.scale)
        neg = Float32(NEG_BIG)
        frag_ref = cute.make_tensor(qsm.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))
        c_ref = cute.make_tensor(partial.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
        # P x V accumulators: latent tile warp + 16 i, row r -> O[i * n + r]
        Os = []
        for i in cutlass.range_constexpr(self.dper * self.n):
            oc = tm.make_fragment_C(thr.partition_C(c_ref))
            oc.fill(0.0)
            Os.append(oc)
        # online-softmax state of the queries this warp owns (q = warp + 16 k), replicated in every lane
        ms = cute.make_rmem_tensor((self.qper,), Float32)
        ls = cute.make_rmem_tensor((self.qper,), Float32)
        for k in cutlass.range_constexpr(self.qper):
            ms[k] = neg
            ls[k] = Float32(0.0)

        for j in cutlass.range(nsub, unroll=1):
            par = j % 2
            if j + 1 < nsub:                                  # prefetch the next sub-tile into the other buffer
                self.issue_gather(keys, (1 - par) * self.keys_w, j + 1, t, kv32, sidx, nent, atom)
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()                               # sub-tile j's rows landed (every thread's pieces)
            kbase = keys.iterator + par * self.keys_w
            # ---- logits: warp = (key tile, row parity): full-K dot products of its rows, masked + scaled into lg
            arow = (tile * MMA_ROWS_A + (lane & 15)) * self.pitch_w + (lane >> 4) * 4
            e0 = j * self.tok + j0
            e1 = j * self.tok + j1
            mk0 = smsk[e0] if e0 < nent else Int32(0)
            mk1 = smsk[e1] if e1 < nent else Int32(0)
            for rr in cutlass.range_constexpr((self.n + 1) // 2):
                r = 2 * rr + rpar
                if r < self.n:
                    rc = tm.make_fragment_C(thr.partition_C(c_ref))
                    rc.fill(0.0)
                    for kbk in cutlass.range_constexpr(self.KB):
                        addr = (kbase + (arow + kbk * 8)).toint()
                        w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_X4_B16, write_only_types=[Int32, Int32, Int32, Int32],
                                                              read_only_args=[addr])
                        ra32 = cute.make_rmem_tensor((4,), Int32)
                        ra32[0] = w0
                        ra32[1] = w1
                        ra32[2] = w2
                        ra32[3] = w3
                        ra = cute.make_tensor(cute.recast_ptr(ra32.iterator, dtype=Float8E4M3FN),
                                              cute.make_layout(((4, 2, 2), 1, 1)))
                        rb = tm.make_fragment_B(thr.partition_B(frag_ref))
                        cute.autovec_copy(cute.make_tensor((qsm.iterator + (r * self.q_bytes + (kbk * WARP + lane) * 8)).align(8),
                                                           cute.make_layout(((4, 2), 1, 1))), rb)
                        cute.gemm(tm, rc, ra, rb, rc)
                    ok0 = ((mk0 >> r) & 1) != 0
                    ok1 = ((mk1 >> r) & 1) != 0
                    qb0 = (r * self.H + h0) * self.tok
                    qb1 = (r * self.H + h1) * self.tok
                    lg[qb0 + j0] = (rc[((0, 0), 0, 0)] * sc) if ok0 else neg
                    lg[qb1 + j0] = (rc[((1, 0), 0, 0)] * sc) if ok0 else neg
                    lg[qb0 + j1] = (rc[((0, 1), 0, 0)] * sc) if ok1 else neg
                    lg[qb1 + j1] = (rc[((1, 1), 0, 0)] * sc) if ok1 else neg
            cute.arch.barrier()
            # ---- online softmax: warp owns queries warp + 16 k; P digits of e * 448 in the packed B layout
            for k in cutlass.range_constexpr(self.qper):
                q = warp + self.warps * k
                if q < self.Q:
                    rq = q // self.H
                    hq = q - rq * self.H
                    xs = []
                    xmax = neg
                    for cc in cutlass.range_constexpr(self.tok // WARP):
                        xv = lg[q * self.tok + lane + cc * WARP]
                        xs.append(xv)
                        xmax = xv if xv > xmax else xmax
                    tmax = cute.arch.warp_redux_sync(xmax, "fmax")
                    mnew = tmax if tmax > ms[k] else ms[k]
                    al = cute.math.exp(ms[k] - mnew)
                    esum = Float32(0.0)
                    for cc in cutlass.range_constexpr(self.tok // WARP):
                        ev = cute.math.exp(xs[cc] - mnew)
                        ev = ev if xs[cc] > Float32(-1.0e38) else Float32(0.0)
                        esum = esum + ev
                        rem = ev * Float32(FP8_MAX)
                        at = rq * (self.R * 256) + packed_act_index(hq, lane + cc * WARP)
                        for dg in cutlass.range_constexpr(self.digits):
                            a8 = rem.to(Float8E4M3FN)
                            probs[dg * (self.n * self.R * 256) + at] = a8
                            rem = (rem - a8.to(Float32)) * Float32(16.0)
                    ls[k] = ls[k] * al + cute.arch.warp_reduction(esum, operator.add)
                    ms[k] = mnew
                    if lane == 0:
                        alpha[q] = al
            cute.arch.barrier()
            # ---- P x V: warp owns latent tiles warp + 16 i, all n rows; rescale, then accumulate the 4 key chunks
            for i in cutlass.range_constexpr(self.dper):
                for r in cutlass.range_constexpr(self.n):
                    a0 = alpha[r * self.H + h0]
                    a1 = alpha[r * self.H + h1]
                    oc = Os[i * self.n + r]
                    oc[((0, 0), 0, 0)] = oc[((0, 0), 0, 0)] * a0
                    oc[((0, 1), 0, 0)] = oc[((0, 1), 0, 0)] * a0
                    oc[((1, 0), 0, 0)] = oc[((1, 0), 0, 0)] * a1
                    oc[((1, 1), 0, 0)] = oc[((1, 1), 0, 0)] * a1
            for i in cutlass.range_constexpr(self.dper):
                dt = warp + i * self.warps
                for kc in cutlass.range_constexpr(self.R):
                    addr = (kbase + ((kc * WARP + lane) * self.pitch_w + dt * 4)).toint()
                    w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32],
                                                          read_only_args=[addr])
                    ra32 = cute.make_rmem_tensor((4,), Int32)
                    ra32[0] = w0
                    ra32[1] = w1
                    ra32[2] = w2
                    ra32[3] = w3
                    ra = cute.make_tensor(cute.recast_ptr(ra32.iterator, dtype=Float8E4M3FN),
                                          cute.make_layout(((4, 2, 2), 1, 1)))
                    for r in cutlass.range_constexpr(self.n):
                        for dg in cutlass.range_constexpr(self.digits):
                            rb = tm.make_fragment_B(thr.partition_B(frag_ref))
                            src = probs.iterator + (dg * (self.n * self.R * 256) + r * (self.R * 256)
                                                    + (kc * WARP + lane) * 8)
                            cute.autovec_copy(cute.make_tensor(src.align(8), cute.make_layout(((4, 2), 1, 1))), rb)
                            if cutlass.const_expr(dg == 0):
                                cute.gemm(tm, Os[i * self.n + r], ra, rb, Os[i * self.n + r])
                            else:
                                # digit dg carries (e * 448 - previous digits) * 16^dg: accumulate scaled
                                rd = tm.make_fragment_C(thr.partition_C(c_ref))
                                rd.fill(0.0)
                                cute.gemm(tm, rd, ra, rb, rd)
                                oc = Os[i * self.n + r]
                                for xi in cutlass.range_constexpr(4):
                                    oc[xi] = oc[xi] + rd[xi] * Float32(1.0 / 16.0 ** dg)
            cute.arch.barrier()                               # buffer `par` and probs / alpha / lg free for reuse

        # ---- the CTA's partial and statistics
        pbase = (b * self.kb + c) * self.Q
        for i in cutlass.range_constexpr(self.dper):
            dt = warp + i * self.warps
            for r in cutlass.range_constexpr(self.n):
                oc = Os[i * self.n + r]
                for a in cutlass.range_constexpr(2):
                    for bb in cutlass.range_constexpr(2):
                        hh = h0 if a == 0 else h1
                        dd = dt * MMA_ROWS_A + (row0 if bb == 0 else row1)
                        partial[(pbase + r * self.H + hh) * self.latent + dd] = oc[((a, bb), 0, 0)]
        if lane == 0:
            for k in cutlass.range_constexpr(self.qper):
                q = warp + self.warps * k
                if q < self.Q:
                    stats[(pbase + q) * 2] = ms[k]
                    stats[(pbase + q) * 2 + 1] = ls[k] * Float32(FP8_MAX)


class UnionMerge:
    """compressed[m, h] = sum_c w_c partial[b, c, r * H + h] / sum_c w_c s_c with w_c = exp(mx_c - MX), m = b n + r.
    One 128-thread block per (row, head), 4 latent dims per thread, the request's K_b CTAs in fixed order."""

    def __init__(self, n: int, kb: int, H: int = 8, latent: int = 512):
        self.n, self.kb, self.H, self.latent = n, kb, H, latent
        self.Q = n * H

    @cute.jit
    def __call__(self, partial: cute.Tensor, stats: cute.Tensor, out: cute.Tensor, rows: Int32, stream):
        self.kernel(partial, stats, out).launch(grid=[rows * self.H, 1, 1], block=[128, 1, 1], stream=stream,
                                                use_pdl=True)

    @cute.kernel
    def kernel(self, partial: cute.Tensor, stats: cute.Tensor, out: cute.Tensor):
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        m = bidx // self.H
        h = bidx - m * self.H
        b = m // self.n
        q = (m - b * self.n) * self.H + h
        neg = Float32(NEG_BIG)
        sts = []
        sms = []
        mx = neg
        for cc in cutlass.range_constexpr(self.kb):
            at = ((b * self.kb + cc) * self.Q + q) * 2
            v = stats[at]
            sts.append(v)
            sms.append(stats[at + 1])
            mx = v if v > mx else mx
        acc = cute.make_rmem_tensor((4,), Float32)
        acc.fill(0.0)
        den = Float32(0.0)
        for cc in cutlass.range_constexpr(self.kb):
            w = cute.math.exp(sts[cc] - mx)
            w = w if sts[cc] > Float32(-1.0e38) else Float32(0.0)
            den = den + w * sms[cc]
            v4 = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((partial.iterator + (((b * self.kb + cc) * self.Q + q) * self.latent
                                                                    + t * 4)).align(16), cute.make_layout((4,))), v4)
            for i in cutlass.range_constexpr(4):
                acc[i] = acc[i] + w * v4[i]
        inv = Float32(1.0) / den
        o4 = cute.make_rmem_tensor((4,), BFloat16)
        for i in cutlass.range_constexpr(4):
            o4[i] = (acc[i] * inv).to(BFloat16)
        cute.autovec_copy(o4, cute.make_tensor((out.iterator + ((m * self.H + h) * self.latent + t * 4)).align(8),
                                               cute.make_layout((4,))))
