"""Sparse FP8 MLA decode over the handed physical selection, implemented with tcgen05.

Arithmetic replica of FlashInfer's trtllm-gen sparse MLA as the reference calls it
(trtllm_batch_decode_with_kv_cache_mla: E4M3 query [B, 8 heads, 576], the per-row
top-2048 physical slot list with -1 padding, seq_lens = min(position + 1, 2048)):

  * the row's numTokens = min(position + 1, 2048) leading selection entries are processed
    in 128-token tiles by numCtasUsed = min(numTiles, numCtasKv) KV-split CTAs; a -1 entry
    inside numTokens is an all-zero KV row (the cubin's TMA gather OOB fill), entries past
    numTokens are masked to -FLT_MAX. KV contents are read only at the selection's slots.
  * S = K . Q^T and O += V^T P with tcgen05 kind::f8f6f4 (K order 0 .. 575), P in E4M3,
    softmax statistics, corrections and the deterministic split merge as decoded from SASS.
"""
from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import ptx

KV_ROW = 576
TOPK = 2048
TOK = 128
BLOCKS = 5
BLOCK_BYTES = TOK * 128                 # one 128-byte column block of a token tile: 16 KB
KBUF = BLOCKS * BLOCK_BYTES             # 80 KB
QBLOCK = 8 * 128                        # one 128-byte column block of Q (8 heads): 1 KB
NEG_FLT_MAX = -3.4028234663852886e38
LOG2_448 = 8.8073549270629882812        # float(log2(448)), the cubin's immediate
INV_448 = 0.0022321429569274187088      # float(1 / 448), the cubin's immediate
DESC_HI = 0x40004040                    # SBO 1024 B, version 1, SWIZZLE_128B
LBO_K = 0x10000                         # K-major: LBO 16 B
ID_QK = 0x08020010                      # E4M3 x E4M3 -> F32, M 128, N 8, A / B K-major
ID_PV = 0x08028010                      # the same with A MN-major (V^T)
FENCE_BEFORE = "tcgen05.fence::before_thread_sync;"
FENCE_AFTER = "tcgen05.fence::after_thread_sync;"
UMMA_F8 = ("{\n.reg .pred p;\n.reg .b64 da, db;\n"
           "mov.b64 da, {{$r1}, %s};\nmov.b64 db, {{$r2}, %s};\n"
           "setp.ne.b32 p, {$r3}, 0;\n"
           "tcgen05.mma.cta_group::1.kind::f8f6f4 [{$r0}], da, db, %s, p;\n}")


def num_sms():
    return 148


def constants(scale: float):
    """The kernels' FP32 constants (device buffer contents): c, -c, log2 448, 1/448, 448, -FLT_MAX, 0, 1."""
    import torch
    c = torch.tensor([float(scale) * math.log2(math.e)], dtype=torch.float32).item()    # (float)(scale * M_LOG2E)
    return torch.tensor([c, -c, LOG2_448, INV_448, 448.0, NEG_FLT_MAX, 0.0, 1.0], dtype=torch.float32)


def plan(B: int, max_seq_len_kv: int, sms: int = 148):
    """(hv_dims_per_cta, numCtasKv) the trtllm-gen launcher picks for B decode rows (8 heads, Q len 1)."""
    win = min(max_seq_len_kv, TOPK)
    max_kv = max(1, (win + 2 * TOK - 1) // (2 * TOK))
    kv = min(max_kv, max(1, sms // B))                         # first pass: headDimPerCtaV 512, numCtasY 1
    hv = 512
    dsv3 = B == 1
    corr = 1 if dsv3 else 2
    total = kv * B
    if total * corr <= sms:
        hv = 128 if total * 2 * corr <= sms else 256
        kv = min(max_kv, max(1, sms // ((512 // hv) * B)))    # second pass with numCtasY = 512 / hv
    return hv, kv


@cute.jit
def umma(tmem: Int32, a_lo: Int32, b_lo: Int32, acc: Int32, idesc: cutlass.Constexpr[int]):
    cute.arch.inline_ptx(UMMA_F8 % (hex(DESC_HI), hex(DESC_HI), hex(idesc)), read_only_args=[tmem, a_lo, b_lo, acc])


@cute.jit
def sw128(lin: Int32) -> Int32:
    return lin ^ ((lin & Int32(0x380)) >> 3)


@cute.jit
def fma_ftz(a: Float32, b: Float32, c: Float32) -> Float32:
    return cute.arch.inline_ptx("fma.rn.ftz.f32 {$w0}, {$r0}, {$r1}, {$r2};", write_only_types=[Float32],
                                read_only_args=[a, b, c])


@cute.jit
def mul_ftz(a: Float32, b: Float32) -> Float32:
    return cute.arch.inline_ptx("mul.rn.ftz.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32],
                                read_only_args=[a, b])


@cute.jit
def add_ftz(a: Float32, b: Float32) -> Float32:
    return cute.arch.inline_ptx("add.rn.ftz.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32],
                                read_only_args=[a, b])


@cute.jit
def sub_ftz(a: Float32, b: Float32) -> Float32:
    return cute.arch.inline_ptx("sub.rn.ftz.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32],
                                read_only_args=[a, b])


@cute.jit
def max_ftz(a: Float32, b: Float32) -> Float32:
    return cute.arch.inline_ptx("max.ftz.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b])


@cute.jit
def ex2_ftz(x: Float32) -> Float32:
    return cute.arch.inline_ptx("ex2.approx.ftz.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x])


@cute.jit
def rcp_ftz(x: Float32) -> Float32:
    return cute.arch.inline_ptx("rcp.approx.ftz.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x])


@cute.jit
def ld_tmem_16x256b(taddr: Int32):
    """tcgen05.ld 16x256b x1: thread t gets (lane t/4, cols 2(t%4), +1) and (lane t/4 + 8, same cols)."""
    return cute.arch.inline_ptx(
        "tcgen05.ld.sync.aligned.16x256b.x1.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Float32] * 4, read_only_args=[taddr])


@cute.jit
def ld_tmem_32x32b_x8(taddr: Int32):
    """tcgen05.ld 32x32b x8: thread t gets lane t, columns 0..7."""
    return cute.arch.inline_ptx(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {{$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7}}, [{$r0}];",
        write_only_types=[Float32] * 8, read_only_args=[taddr])


@cute.jit
def st_tmem_32x32b_x8(taddr: Int32, v0: Float32, v1: Float32, v2: Float32, v3: Float32, v4: Float32, v5: Float32,
                      v6: Float32, v7: Float32):
    cute.arch.inline_ptx(
        "tcgen05.st.sync.aligned.32x32b.x8.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}, {$r5}, {$r6}, {$r7}, {$r8}};",
        read_only_args=[taddr, v0, v1, v2, v3, v4, v5, v6, v7])


@cute.jit
def tmem_wait_ld():
    cute.arch.inline_ptx("tcgen05.wait::ld.sync.aligned;")


@cute.jit
def tmem_wait_st():
    cute.arch.inline_ptx("tcgen05.wait::st.sync.aligned;")


class MlaSplit:
    """One CTA per (KV split, HV slice, row): the split's partial O (bf16) and (m, l) stats.

    part  [B, nhv, kv, 8 heads, hv dims] bf16;  stats [B, nhv, kv, 8, 2] f32  (only splits < numCtasUsed written)."""

    THREADS = 192           # warps 0..3: softmax / gather / epilogue; warp 4: MMA + TMEM owner; warp 5: idle helper

    def __init__(self, hv: int, kv: int, scale: float, debug: bool = False, fuse: bool = False, pf: bool = False):
        assert hv in (128, 256, 512)
        assert not (debug and pf)
        self.debug = debug
        self.pf = pf            # dbg = an L2 prefetch table [n, (addr, bytes) x n] (later kernels' weights)
        self.fuse = fuse        # Q staged from the bf16 absorbed query + RoPE (xrope arithmetic); last CTA merges
        self.hv, self.kv = hv, kv
        self.nblk = hv // 128
        self.nhv = 512 // hv
        self.c = float(scale) * 1.4426950408889634              # scale * log2(e) as the launcher passes it (fp32)
        self.smem_bytes = 2 * KBUF + BLOCKS * QBLOCK + 1024 + 4096 + 2048 + 512 + 512

    @cute.jit
    def __call__(self, dummy: cute.Tensor, q8: Int64, kv8: Int64, sel: Int64, seqlen: Int64, part: Int64,
                 stats: Int64, cvals: Int64, dbg: Int64, query: Int64, cos_sin: Int64, cnt: Int64, out: Int64,
                 B: Int32, stream):
        """fuse: q8 = the absorbed query [B, 8, 512] BF16, query = q_b's output [B, 2048] (rope at head h,
        192 .. 255), cos_sin FP32 [*, 64]; cnt Int32 [B * nhv] zeros (re-armed); out [B, 8, 512] BF16."""
        self.kernel(q8, kv8, sel, seqlen, part, stats, cvals, dbg, query, cos_sin, cnt, out).launch(
            grid=[self.kv, self.nhv, B], block=[self.THREADS, 1, 1], smem=self.smem_bytes, stream=stream,
            use_pdl=True)

    @cute.jit
    def gather(self, tile: Int32, buf: Int32, b: Int32, ntok: Int32, sel: Int64, kv8: Int64, kbase: Int32, sidx,
               t: Int32):
        """All threads: issue the cp.async gather of `tile`'s 128 KV rows into K buffer `buf` (-1 entries
        zero-fill) and commit it as one group. The index array of `buf` is reused: the barrier below orders it after
        the previous reads of that buffer's indices (issued two tiles ago)."""
        if t < TOK:
            e = tile * TOK + t
            ix = Int32(-1)
            if e < ntok:
                ix = ptx.ld_b32(sel + Int64(b * TOPK + e) * 4)
            sidx[buf * TOK + t] = ix
        cute.arch.barrier()
        kb = kbase + buf * KBUF
        for i in cutlass.range_constexpr((TOK * 36) // self.THREADS):
            pc = t + i * self.THREADS
            r = pc // 36
            ch = pc - r * 36
            ix = sidx[buf * TOK + r]
            nb = Int32(16) if ix >= 0 else Int32(0)
            ixc = ix if ix >= 0 else Int32(0)
            off = (ch // 8) * BLOCK_BYTES + sw128(r * 128 + (ch % 8) * 16)
            ptx.cp_async16(kb + off, kv8 + Int64(ixc) * KV_ROW + Int64(ch * 16), nb)
        cute.arch.inline_ptx("cp.async.commit_group;")

    @cute.kernel
    def kernel(self, q8: Int64, kv8: Int64, sel: Int64, seqlen: Int64, part: Int64, stats: Int64, cvals: Int64,
               dbg: Int64, query: Int64, cos_sin: Int64, cnt: Int64, out: Int64):
        t, _, _ = cute.arch.thread_idx()
        ck, hy, b = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        smem = cutlass.utils.SmemAllocator()
        rK = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2 * KBUF,)), byte_alignment=1024)   # 2 buffers
        rQ = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((BLOCKS * QBLOCK,)), byte_alignment=1024)
        rP = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1024,)), byte_alignment=1024)
        sidx = smem.allocate_tensor(Int32, cute.make_layout((2 * TOK,)), byte_alignment=16)
        smax = smem.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)       # ordered-int max
        scorr = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        sl = smem.allocate_tensor(Float32, cute.make_layout((4 * 8,)), byte_alignment=16)    # [warp][head]
        bars = smem.allocate_tensor(cutlass.Int64, cute.make_layout((4,)), byte_alignment=8)
        tmem_base = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        sflag = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        sst = smem.allocate_tensor(Float32, cute.make_layout((8 * 8 * 2,)), byte_alignment=16)   # merge stats
        bar_s = bars.iterator
        bar_o = bars.iterator + 1
        kbase = rK.iterator.toint()
        qbase = rQ.iterator.toint()
        pbase = rP.iterator.toint()

        # ---- the row's split geometry (graph inputs only)
        L = Int32(ptx.ld_b64(seqlen + Int64(b) * 8)) + 1      # seq_len = position + 1 (int64 positions)
        ntok = L if L < TOPK else Int32(TOPK)
        ntiles = (ntok + (TOK - 1)) // TOK
        nused = ntiles if ntiles < self.kv else Int32(self.kv)
        tpc = (ntok + nused * TOK - 1) // (nused * TOK)
        t0 = ck * tpc
        t1 = t0 + tpc
        t1 = t1 if t1 < ntiles else ntiles
        active = ck < nused

        if t == 0:
            cute.arch.mbarrier_init(bar_s, 1)
            cute.arch.mbarrier_init(bar_o, 1)
        cute.arch.mbarrier_init_fence()
        if warp == 4:
            cute.arch.alloc_tmem(64, tmem_base.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        cval = ptx.ld_f32(cvals)                                   # c = scale * log2(e)
        cneg = ptx.ld_f32(cvals + 4)                               # -c
        k_log2_448 = ptx.ld_f32(cvals + 8)
        k_inv_448 = ptx.ld_f32(cvals + 12)
        k_negmax = ptx.ld_f32(cvals + 20)
        k_one = ptx.ld_f32(cvals + 28)
        # ---- Q: 8 heads x 576 bytes -> 5 SW128 K-major blocks of 8 rows
        if cutlass.const_expr(self.fuse):
            from . import xrope
            pos_b = ptx.ld_b64(seqlen + Int64(b) * 8)
            for i in cutlass.range_constexpr((8 * 36 + self.THREADS - 1) // self.THREADS):
                qi = t + i * self.THREADS
                if qi < 8 * 36:
                    h = qi // 36
                    ch = qi - h * 36
                    wq = [Int32(0), Int32(0), Int32(0), Int32(0)]
                    if ch < 32:                               # nope: e4m3 of 16 absorbed values
                        src = q8 + Int64((b * 8 + h) * 512 + ch * 16) * 2
                        a0, a1, a2, a3 = ptx.ld_v4(src)
                        a4, a5, a6, a7 = ptx.ld_v4(src + 16)
                        aw = [a0, a1, a2, a3, a4, a5, a6, a7]
                        for e in cutlass.range_constexpr(4):
                            lo = xrope.e4m3x2(ptx.bf16x2_lo(aw[2 * e]), ptx.bf16x2_hi(aw[2 * e]))
                            hi = xrope.e4m3x2(ptx.bf16x2_lo(aw[2 * e + 1]), ptx.bf16x2_hi(aw[2 * e + 1]))
                            wq[e] = lo | (hi << 16)
                    else:                                     # rope: pairs j = 8 (ch - 32) .. + 7
                        j0 = (ch - 32) * 8
                        src = query + Int64(b * 2048 + h * 256 + 192 + 2 * j0) * 2
                        r0, r1, r2, r3 = ptx.ld_v4(src)
                        r4, r5, r6, r7 = ptx.ld_v4(src + 16)
                        rw = [r0, r1, r2, r3, r4, r5, r6, r7]
                        bs = []
                        for jj in cutlass.range_constexpr(8):
                            c = ptx.ld_f32(cos_sin + (pos_b * 64 + Int64(j0 + jj)) * 4)
                            sn = ptx.ld_f32(cos_sin + (pos_b * 64 + Int64(32 + j0 + jj)) * 4)
                            ye, yo = xrope.rope_pair(ptx.bf16x2_lo(rw[jj]), ptx.bf16x2_hi(rw[jj]), c, sn)
                            bs.append(xrope.e4m3x2(ye, yo))
                        for e in cutlass.range_constexpr(4):
                            wq[e] = bs[2 * e] | (bs[2 * e + 1] << 16)
                    off = (ch // 8) * QBLOCK + sw128(h * 128 + (ch % 8) * 16)
                    ptx.sts_v4(qbase + off, wq[0], wq[1], wq[2], wq[3])
        else:
            for i in cutlass.range_constexpr((8 * 36 + self.THREADS - 1) // self.THREADS):
                qi = t + i * self.THREADS
                if qi < 8 * 36:
                    h = qi // 36
                    ch = qi - h * 36
                    w0, w1, w2, w3 = ptx.ld_v4(q8 + Int64((b * 8 + h) * KV_ROW + ch * 16))
                    off = (ch // 8) * QBLOCK + sw128(h * 128 + (ch % 8) * 16)
                    ptx.sts_v4(qbase + off, w0, w1, w2, w3)
        cute.arch.barrier()
        if cutlass.const_expr(self.pf):
            if t == 0:
                nrg = Int32(ptx.ld_b64(dbg))
                part_i = (b * self.nhv + hy) * self.kv + ck
                nparts = cute.arch.grid_dim()[0] * cute.arch.grid_dim()[1] * cute.arch.grid_dim()[2]
                for rg in cutlass.range(nrg, unroll=1):
                    ptx.prefetch_share(ptx.ld_b64(dbg + Int64(8 + 16 * rg)), ptx.ld_b64(dbg + Int64(16 + 16 * rg)),
                                       part_i, nparts)
        tmem = tmem_base[0]
        s_tmem = tmem                                              # S: columns 0 .. 7
        o_tmem = tmem + Int32(32)                                  # O^T block k: columns 32 + 8 k
        m0 = k_negmax
        m1 = k_negmax
        l0 = ptx.ld_f32(cvals + 24)
        l1 = l0
        tl = lane // 4
        h0 = (t % 4) * 2
        ph = Int32(0)
        if active:
            # tile t0's gather (buffer 0); every iteration issues the NEXT tile's gather into the other buffer
            # before processing its own (cp.async groups: wait_group 1 leaves only the newest in flight)
            self.gather(t0, Int32(0), b, ntok, sel, kv8, kbase, sidx, t)
            for tile in cutlass.range(t0, t1, unroll=1):
                buf = (tile - t0) % 2
                if tile + 1 < t1:
                    self.gather(tile + 1, 1 - buf, b, ntok, sel, kv8, kbase, sidx, t)
                    cute.arch.inline_ptx("cp.async.wait_group 1;")
                else:
                    cute.arch.inline_ptx("cp.async.wait_group 0;")
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.barrier()
                kcur = kbase + buf * KBUF
                # ---- S = K . Q^T
                if warp == 4:
                    cute.arch.inline_ptx(FENCE_AFTER)
                    with cute.arch.elect_one():
                        kd = ((kcur & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
                        qd = ((qbase & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
                        for bb in cutlass.range_constexpr(BLOCKS):
                            for ks in cutlass.range_constexpr(4 if bb < BLOCKS - 1 else 2):
                                umma(s_tmem, kd + (bb * BLOCK_BYTES + ks * 32) // 16, qd + (bb * QBLOCK + ks * 32) // 16,
                                     Int32(0 if (bb == 0 and ks == 0) else 1), ID_QK)
                        cute.arch.inline_ptx("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [{$r0}];",
                                             read_only_args=[bar_s.toint()])
                if warp < 4:
                    cute.arch.mbarrier_wait(bar_s, ph)
                    cute.arch.inline_ptx(FENCE_AFTER)
                    lb = (warp * 32) << 16
                    s0, s1, s2, s3 = ld_tmem_16x256b(s_tmem + Int32(lb))
                    s4, s5, s6, s7 = ld_tmem_16x256b(s_tmem + Int32(lb + (16 << 16)))
                    tmem_wait_ld()
                    sv = [s0, s1, s2, s3, s4, s5, s6, s7]
                    if cutlass.const_expr(self.debug):
                        if (ck == 0) & (hy == 0) & (b == 0) & (tile == t0):
                            for k in cutlass.range_constexpr(4):
                                tk = warp * 32 + tl + 8 * k
                                ptx.st_f32(dbg + Int64(tk * 8 + h0) * 4, sv[2 * k])
                                ptx.st_f32(dbg + Int64(tk * 8 + h0 + 1) * 4, sv[2 * k + 1])
                    g0 = tile * TOK + warp * 32 + tl
                    for k in cutlass.range_constexpr(4):
                        if g0 + 8 * k >= ntok:
                            sv[2 * k] = k_negmax
                            sv[2 * k + 1] = k_negmax
                    mx0 = max_ftz(max_ftz(max_ftz(max_ftz(m0, sv[0]), sv[2]), sv[4]), sv[6])
                    mx1 = max_ftz(max_ftz(max_ftz(max_ftz(m1, sv[1]), sv[3]), sv[5]), sv[7])
                    for d in cutlass.range_constexpr(3):                 # lanes of the same heads: bits 2..4
                        mx0 = max_ftz(mx0, ptx.shfl_xor_f32(mx0, Int32(16 >> d)))
                        mx1 = max_ftz(mx1, ptx.shfl_xor_f32(mx1, Int32(16 >> d)))
                    if t < 8:
                        smax[t] = Int32(0)
                    cute.arch.barrier(barrier_id=1, number_of_threads=128)
                    if lane < 4:
                        k0 = mx0.bitcast(Int32)
                        k1 = mx1.bitcast(Int32)
                        k0 = k0 ^ (Int32(-1) if k0 < 0 else Int32(-2147483648))
                        k1 = k1 ^ (Int32(-1) if k1 < 0 else Int32(-2147483648))
                        cute.arch.inline_ptx("red.shared.max.u32 [{$r0}], {$r1};",
                                             read_only_args=[smax.iterator.toint() + h0 * 4, k0])
                        cute.arch.inline_ptx("red.shared.max.u32 [{$r0}], {$r1};",
                                             read_only_args=[smax.iterator.toint() + (h0 + 1) * 4, k1])
                    cute.arch.barrier(barrier_id=1, number_of_threads=128)
                    q0 = smax[h0]
                    q1 = smax[h0 + 1]
                    q0 = q0 ^ (Int32(-2147483648) if q0 < 0 else Int32(-1))
                    q1 = q1 ^ (Int32(-2147483648) if q1 < 0 else Int32(-1))
                    n0 = q0.bitcast(Float32)
                    n1 = q1.bitcast(Float32)
                    zero = ptx.ld_f32(cvals + 24)
                    mm0 = n0 if n0 != k_negmax else zero
                    mm1 = n1 if n1 != k_negmax else zero
                    base0 = fma_ftz(mm0, cneg, k_log2_448)
                    base1 = fma_ftz(mm1, cneg, k_log2_448)
                    pv = []
                    for k in cutlass.range_constexpr(4):
                        pv.append(ex2_ftz(fma_ftz(sv[2 * k], cval, base0)))
                        pv.append(ex2_ftz(fma_ftz(sv[2 * k + 1], cval, base1)))
                    d0 = sub_ftz(m0, n0)
                    d1 = sub_ftz(m1, n1)
                    c0 = k_one
                    c1 = k_one
                    if (d0 != zero) | (d1 != zero):
                        c0 = ex2_ftz(mul_ftz(cval, d0))
                        c1 = ex2_ftz(mul_ftz(cval, d1))
                    l0 = add_ftz(add_ftz(add_ftz(fma_ftz(c0, l0, pv[0]), pv[2]), pv[4]), pv[6])
                    l1 = add_ftz(add_ftz(add_ftz(fma_ftz(c1, l1, pv[1]), pv[3]), pv[5]), pv[7])
                    m0 = n0
                    m1 = n1
                    if t < 4:
                        scorr[h0] = c0
                        scorr[h0 + 1] = c1
                    # P^T [head][token] FP8, K-major SW128 (8 rows x 128 bytes)
                    for k in cutlass.range_constexpr(4):
                        tok = warp * 32 + tl + 8 * k
                        ba = ptx.f32_to_e4m3(pv[2 * k])
                        bb_ = ptx.f32_to_e4m3(pv[2 * k + 1])
                        cute.arch.inline_ptx("{ .reg .b16 h; cvt.u16.u32 h, {$r1}; st.shared.b8 [{$r0}], h; }",
                                             read_only_args=[pbase + sw128(h0 * 128 + tok), ba])
                        cute.arch.inline_ptx("{ .reg .b16 h; cvt.u16.u32 h, {$r1}; st.shared.b8 [{$r0}], h; }",
                                             read_only_args=[pbase + sw128((h0 + 1) * 128 + tok), bb_])
                    cute.arch.barrier(barrier_id=1, number_of_threads=128)
                    if cutlass.const_expr(self.debug):
                        if (ck == 0) & (hy == 0) & (b == 0) & (tile == t0):
                            for i in cutlass.range_constexpr(2):
                                pw = ptx.lds_b32(pbase + (t + 128 * i) * 4)
                                ptx.st_b32(dbg + Int64(4096 + (t + 128 * i) * 4), pw)
                    # ---- O *= corr (not for the CTA's first tile: its PV overwrites O)
                    if tile > t0:
                        cs = [scorr[0], scorr[1], scorr[2], scorr[3], scorr[4], scorr[5], scorr[6], scorr[7]]
                        allone = Int32(1)
                        for h in cutlass.range_constexpr(8):
                            allone = allone & (Int32(1) if cs[h] == k_one else Int32(0))
                        if allone == Int32(0):
                            for kb in cutlass.range_constexpr(self.nblk):
                                ta = o_tmem + Int32(kb * 8) + Int32((warp * 32) << 16)
                                o0, o1, o2, o3, o4, o5, o6, o7 = ld_tmem_32x32b_x8(ta)
                                tmem_wait_ld()
                                st_tmem_32x32b_x8(ta, mul_ftz(o0, cs[0]), mul_ftz(o1, cs[1]), mul_ftz(o2, cs[2]),
                                                  mul_ftz(o3, cs[3]), mul_ftz(o4, cs[4]), mul_ftz(o5, cs[5]),
                                                  mul_ftz(o6, cs[6]), mul_ftz(o7, cs[7]))
                            tmem_wait_st()
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.inline_ptx(FENCE_BEFORE)
                cute.arch.barrier()
                # ---- O^T += V^T P^T
                if warp == 4:
                    cute.arch.inline_ptx(FENCE_AFTER)
                    with cute.arch.elect_one():
                        vd = (kcur & Int32(0x3FFFF)) >> 4
                        pd = ((pbase & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
                        acc0 = Int32(1) if tile > t0 else Int32(0)
                        for kb in cutlass.range_constexpr(self.nblk):
                            blk = hy * self.nblk + kb
                            for ks in cutlass.range_constexpr(4):
                                umma(o_tmem + Int32(kb * 8), vd + (blk * BLOCK_BYTES + ks * 4096) // 16,
                                     pd + (ks * 32) // 16, acc0 if ks == 0 else Int32(1), ID_PV)
                        cute.arch.inline_ptx("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [{$r0}];",
                                             read_only_args=[bar_o.toint()])
                cute.arch.mbarrier_wait(bar_o, ph)
                cute.arch.inline_ptx(FENCE_AFTER)
                if cutlass.const_expr(self.debug):
                    if (ck == 0) & (hy == 0) & (b == 0) & (tile == t0) & (warp < 4):
                        for kb in cutlass.range_constexpr(self.nblk):
                            ta = o_tmem + Int32(kb * 8) + Int32((warp * 32) << 16)
                            o0, o1, o2, o3, o4, o5, o6, o7 = ld_tmem_32x32b_x8(ta)
                            tmem_wait_ld()
                            os_ = [o0, o1, o2, o3, o4, o5, o6, o7]
                            dim = kb * 128 + warp * 32 + lane
                            for h in cutlass.range_constexpr(8):
                                ptx.st_f32(dbg + Int64(8192 + (h * 512 + dim) * 4), os_[h])
                ph = ph ^ 1
            # ---- epilogue: l over the CTA's threads, stats, partial O
            if warp < 4:
                for d in cutlass.range_constexpr(3):
                    l0 = add_ftz(l0, ptx.shfl_xor_f32(l0, Int32(16 >> d)))
                    l1 = add_ftz(l1, ptx.shfl_xor_f32(l1, Int32(16 >> d)))
                if lane < 4:
                    sl[warp * 8 + h0] = l0
                    sl[warp * 8 + h0 + 1] = l1
                cute.arch.barrier(barrier_id=1, number_of_threads=128)
                # m of head t: lane t // 2 holds heads 2 (t // 2), + 1 (every warp holds the same values)
                ma = ptx.shfl_idx_f32(m0, Int32(lane // 2))
                mb = ptx.shfl_idx_f32(m1, Int32(lane // 2))
                if t < 8:
                    lt = add_ftz(add_ftz(add_ftz(sl[t], sl[8 + t]), sl[16 + t]), sl[24 + t])
                    mt = ma if (t % 2) == 0 else mb
                    sb = stats + Int64((((b * self.nhv + hy) * self.kv + ck) * 8 + t) * 2) * 4
                    ptx.st_f32(sb, mt)
                    ptx.st_f32(sb + 4, lt)
                # partial: thread (w, lane) = dim 32 w + lane of each 128-dim block, 8 heads
                for kb in cutlass.range_constexpr(self.nblk):
                    ta = o_tmem + Int32(kb * 8) + Int32((warp * 32) << 16)
                    o0, o1, o2, o3, o4, o5, o6, o7 = ld_tmem_32x32b_x8(ta)
                    tmem_wait_ld()
                    os = [o0, o1, o2, o3, o4, o5, o6, o7]
                    if t1 <= t0:                    # a split past the row's tiles: neutral (O 0, l 0, m -FLT_MAX)
                        for h in cutlass.range_constexpr(8):
                            os[h] = ptx.ld_f32(cvals + 24)
                    dim = kb * 128 + warp * 32 + lane
                    for h in cutlass.range_constexpr(8):
                        pa = part + Int64(((((b * self.nhv + hy) * self.kv + ck) * 8 + h) * self.hv + dim) * 2)
                        ptx.st_b16(pa, ptx.bf16_bits(mul_ftz(os[h], k_inv_448)))
        cute.arch.barrier()
        if warp == 4:
            cute.arch.dealloc_tmem(cute.arch.retrieve_tmem_ptr(Float32, alignment=16,
                                                                ptr_to_buffer_holding_addr=tmem_base.iterator), 64)
        if cutlass.const_expr(self.fuse):
            # the last of the row's kv CTAs (of this HV slice) merges the splits in order (MlaMerge's arithmetic)
            ptx.fence_acq_rel_gpu()
            cute.arch.barrier()
            if t == 0:
                ca = cnt + Int64(b * self.nhv + hy) * 4
                old = ptx.atom_add_gpu(ca, Int32(1))
                last = Int32(1) if old == Int32(self.kv - 1) else Int32(0)
                if last == 1:
                    ptx.st_b32(ca, Int32(0))
                sflag[0] = last
            cute.arch.barrier()
            if sflag[0] == 1:
                ptx.fence_acq_rel_gpu()
                k448 = ptx.ld_f32(cvals + 16)
                # stage the row's split stats and partials (all loads in flight together; rK is free now)
                gbase = (b * self.nhv + hy) * self.kv
                for i in cutlass.range_constexpr((8 * 8 * 2 + self.THREADS - 1) // self.THREADS):
                    q = t + i * self.THREADS
                    if q < nused * 16:
                        sst[q] = ptx.ld_f32_cg(stats + Int64(gbase * 16 + q) * 4)
                nvec = nused * (8 * self.hv // 8)                       # 16-byte vectors of the used splits
                pbase_g = part + Int64(gbase * 8 * self.hv) * 2
                for i in cutlass.range((8 * 8 * self.hv // 8 + self.THREADS - 1) // self.THREADS, unroll=4):
                    q = t + i * self.THREADS
                    if q < nvec:
                        ptx.cp_async16(kbase + q * 16, pbase_g + Int64(q) * 16, Int32(16))
                ptx.cp_async_wait_all()
                cute.arch.barrier()
                for it in cutlass.range((8 * self.hv + self.THREADS - 1) // self.THREADS, unroll=1):
                    idx = t + it * self.THREADS
                    if idx < 8 * self.hv:
                        h = idx // self.hv
                        dd = idx - h * self.hv
                        m = k_negmax
                        l = ptx.ld_f32(cvals + 24)
                        o = l
                        for i in cutlass.range(nused, unroll=1):
                            mi = sst[i * 16 + h * 2]
                            li = sst[i * 16 + h * 2 + 1]
                            oi = ptx.bf16x2_lo(ptx.lds_u16(kbase + ((i * 8 + h) * self.hv + dd) * 2))
                            mn = max_ftz(mi, m)
                            si = ex2_ftz(mul_ftz(sub_ftz(mi, mn), cval))
                            sa = ex2_ftz(mul_ftz(sub_ftz(m, mn), cval))
                            l = fma_ftz(sa, l, mul_ftz(li, si))
                            o = fma_ftz(oi, si, mul_ftz(o, sa))
                            m = mn
                        r = mul_ftz(rcp_ftz(l), k448) if l > 0.0 else ptx.ld_f32(cvals + 24)
                        ptx.st_b16(out + Int64((b * 8 + h) * 512 + hy * self.hv + dd) * 2,
                                   ptx.bf16_bits(mul_ftz(o, r)))


class MlaMerge:
    """out[b, h, d] = bf16 merge of the row's numCtasUsed split partials (see the module docstring).
    grid (B * 8 * 512 / 256): 256 threads, one (row, head, dim) each."""

    def __init__(self, hv: int, kv: int):
        self.hv, self.kv = hv, kv
        self.nhv = 512 // hv

    @cute.jit
    def __call__(self, dummy: cute.Tensor, seqlen: Int64, part: Int64, stats: Int64, cvals: Int64, out: Int64,
                 B: Int32, stream):
        self.kernel(seqlen, part, stats, cvals, out).launch(grid=[B * 16, 1, 1], block=[256, 1, 1], stream=stream,
                                                            use_pdl=True)

    @cute.kernel
    def kernel(self, seqlen: Int64, part: Int64, stats: Int64, cvals: Int64, out: Int64):
        t, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        idx = bx * 256 + t
        b = idx // 4096
        rem = idx - b * 4096
        h = rem // 512
        d = rem - h * 512
        hy = d // self.hv
        dd = d - hy * self.hv
        cval = ptx.ld_f32(cvals)
        k448 = ptx.ld_f32(cvals + 16)
        L = Int32(ptx.ld_b64(seqlen + Int64(b) * 8)) + 1
        ntok = L if L < TOPK else Int32(TOPK)
        ntiles = (ntok + (TOK - 1)) // TOK
        nused = ntiles if ntiles < self.kv else Int32(self.kv)
        m = ptx.ld_f32(cvals + 20)
        l = ptx.ld_f32(cvals + 24)
        o = l
        for i in cutlass.range(nused, unroll=1):
            sb = stats + Int64((((b * self.nhv + hy) * self.kv + i) * 8 + h) * 2) * 4
            mi = ptx.ld_f32(sb)
            li = ptx.ld_f32(sb + 4)
            oi = ptx.bf16x2_lo(ptx.ld_b16(part + Int64(((((b * self.nhv + hy) * self.kv + i) * 8 + h) * self.hv + dd) * 2)))
            mn = max_ftz(mi, m)
            si = ex2_ftz(mul_ftz(sub_ftz(mi, mn), cval))
            sa = ex2_ftz(mul_ftz(sub_ftz(m, mn), cval))
            l = fma_ftz(sa, l, mul_ftz(li, si))
            o = fma_ftz(oi, si, mul_ftz(o, sa))
            m = mn
        r = mul_ftz(rcp_ftz(l), k448) if l > 0.0 else ptx.ld_f32(cvals + 24)
        ptx.st_b16(out + Int64(idx) * 2, ptx.bf16_bits(mul_ftz(o, r)))
