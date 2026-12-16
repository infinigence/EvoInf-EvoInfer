"""The sparse MLA over a request's union of selected slots, on tcgen05 (FP8 MMA, TMEM accumulators).

    AttnUnionTC   K_b CTAs per request (grid (K_b, B)); CTA c owns the union entries [c U / K_b, (c + 1) U / K_b) of
                  request b (UnionBuild's packed words: slot | row bits << 27) and all NQ >= n * 8 queries of the
                  request (row r, head h -> query r * 8 + h; padded queries are zero and never stored).

Per 128-key sub-tile (double-buffered cp.async gather of the packed FP8 rows):
    S^T [128 keys x NQ] = K . Q^T             tcgen05, A = the key tile (K-major SW128), B = Q (K-major SW128)
    softmax                                   keys on TMEM lanes: column (query) max across the 4 lane quadrants,
                                              (key, row) membership mask, online max / sum, O^T rescale in TMEM
    O^T [4 x 128 latent x NQ] += V^T . P^T    tcgen05, A = the SAME key tile viewed MN-major (latent contiguous),
                                              B = P^T (FP8, e * 448, K-major SW128)
The key tile layout is shared by both views: an SW128 atom is 8 keys x 128 latent bytes, 16-byte chunks XOR-swizzled
by the key index -- a K-major atom of the key x byte matrix and an MN-major atom of the byte x key matrix alike.
Byte (key k, column x) of a key buffer sits at block x // 128 (16 KB each), row k (128 B), chunk (x % 128) // 16
swizzled by k % 8. The MMAs are issued as inline PTX from descriptor words built from per-iteration base addresses
(the bases are reloaded from shared memory every sub-tile, so the ~90 distinct descriptors are never held live).

Output: partial [B, K_b, Q, 512] FP32 (= 448 sum_k e_k V_k), stats [B, K_b, Q, 2] = (mx, 448 sum_k e_k) -- the
UnionMerge format. An empty slice writes zeros and mx = NEG_BIG.
"""
from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
from cutlass import Float32, Float8E4M3FN, Int32, Int64
from cutlass.cute.experimental import iket as _iket
from cutlass.cute.nvgpu import tcgen05

IKET = False

KV_ROW, KV_WORDS = 576, 144
FP8_MAX = 448.0
NEG_BIG = -3.0e38
KEY_BITS = 27
TOK = 128                                       # keys per sub-tile (= the MMA M)
BLOCKS = 5                                      # 128-byte column blocks of a 576-byte row (the last half used)
BLOCK_BYTES = TOK * 128                         # 16 KB: one column block of a key buffer
KBUF = BLOCKS * BLOCK_BYTES                     # 80 KB: one key buffer
FENCE_BEFORE = "tcgen05.fence::before_thread_sync;"
FENCE_AFTER = "tcgen05.fence::after_thread_sync;"
DESC_HI = 0x40004040                            # smem descriptor bits 32..63: SBO 1024 B, version 1, SWIZZLE_128B
LBO_K = 0x10000                                 # K-major descriptors: LBO = 16 B (encoded 1); MN-major: 0
# one tcgen05.mma (cta_group::1, kind::f8f6f4) from two descriptor low words; $r0 tmem addr, $r1 / $r2 the A / B
# descriptor low words (start address >> 4 | LBO << 16), $r3 accumulate (0: overwrite)
UMMA_F8 = ("{\n.reg .pred p;\n.reg .b64 da, db;\n"
           "mov.b64 da, {{$r1}, %s};\nmov.b64 db, {{$r2}, %s};\n"
           "setp.ne.b32 p, {$r3}, 0;\n"
           "tcgen05.mma.cta_group::1.kind::f8f6f4 [{$r0}], da, db, %s, p;\n}")


def idesc_f8(N: int, a_mn: bool) -> int:
    """tcgen05 instruction descriptor: E4M3 x E4M3 -> F32, M = 128, N, A K-major (or MN-major), B K-major."""
    return (1 << 4) | (int(a_mn) << 15) | ((N >> 3) << 17) | ((128 >> 4) << 24)


@cute.jit
def umma(tmem: Int32, a_lo: Int32, b_lo: Int32, acc: Int32, idesc: cutlass.Constexpr[int]):
    cute.arch.inline_ptx(UMMA_F8 % (hex(DESC_HI), hex(DESC_HI), hex(idesc)), read_only_args=[tmem, a_lo, b_lo, acc])


@cute.jit
def sw128(lin: Int32) -> Int32:
    """Swizzle<3,4,3> (the 128-byte swizzle) of a byte offset from a 1 KB-aligned base: the 16-byte chunk index
    (bits 4..6) XOR the 128-byte row index mod 8 (bits 7..9)."""
    return lin ^ ((lin & Int32(0x380)) >> 3)


def nq_for(n: int, H: int = 8) -> int:
    q = n * H
    return 16 if q <= 16 else 32 if q <= 32 else 48 if q <= 48 else 64


class AttnUnionTC:
    def __init__(self, n: int, kb: int, H: int, scale: float, cap: int, topk: int = 2048, threads: int = 512):
        assert threads == 512 and H == 8
        self.n, self.kb, self.H, self.scale, self.cap = n, kb, H, float(scale), cap
        self.Q = n * H
        self.NQ = nq_for(n, H)
        assert self.Q <= self.NQ <= 64
        self.cpw = 16 if self.NQ >= 48 else self.NQ // 4         # columns per softmax thread group
        self.groups = self.NQ // self.cpw                        # softmax column groups (4 warps each)
        assert self.groups * 4 <= threads // 32
        self.threads = threads
        self.slice_max = (n * topk + kb - 1) // kb + 1
        self.idx_n = self.slice_max + TOK
        self.ppr = KV_ROW // 16                                   # 36 sixteen-byte pieces per row
        self.iters = TOK * self.ppr // threads                    # 9 per thread per sub-tile
        self.q_chunks = self.NQ * self.ppr
        cols = 5 * self.NQ
        self.tmem_cols = 32
        while self.tmem_cols < cols:
            self.tmem_cols *= 2
        self.q_bytes = BLOCKS * self.NQ * 128
        self.p_bytes = self.NQ * 128
        self.smem_bytes = (2 * KBUF + self.q_bytes + self.p_bytes + self.idx_n * 4 + 2 * 4 * self.NQ * 4
                           + 64 + 3 * 1024)
        assert self.smem_bytes <= 232448 - 1024, self.smem_bytes
        self.id_qk = idesc_f8(self.NQ, False)
        self.id_pv = idesc_f8(self.NQ, True)

    @cute.jit
    def __call__(self, q8: cute.Tensor, kv32: cute.Tensor, ukeys: cute.Tensor, ucnt: cute.Tensor,
                 partial: cute.Tensor, stats: cute.Tensor, B: Int32, stream):
        self.kernel(q8, kv32, ukeys, ucnt, partial, stats).launch(
            grid=[self.kb, B, 1], block=[self.threads, 1, 1], smem=self.smem_bytes, stream=stream, use_pdl=True,
            min_blocks_per_mp=1)

    @cute.kernel
    def kernel(self, q8: cute.Tensor, kv32: cute.Tensor, ukeys: cute.Tensor, ucnt: cute.Tensor,
               partial: cute.Tensor, stats: cute.Tensor):
        f8 = Float8E4M3FN
        if cutlass.const_expr(IKET):
            _iket.range_push("au_life")
            _iket.range_push("au_pre")
        t, _, _ = cute.arch.thread_idx()
        c, b, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        smem = cutlass.utils.SmemAllocator()
        rK = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2 * KBUF,)), byte_alignment=1024)
        rQ = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((self.q_bytes,)), byte_alignment=1024)
        rP = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((self.p_bytes,)), byte_alignment=1024)
        sP8 = cute.make_tensor(cute.recast_ptr(rP.iterator, dtype=f8), cute.make_layout((self.p_bytes,)))
        sidx = smem.allocate_tensor(Int32, cute.make_layout((self.idx_n,)), byte_alignment=16)
        red = smem.allocate_tensor(Float32, cute.make_layout((4 * self.NQ,)), byte_alignment=16)
        red2 = smem.allocate_tensor(Float32, cute.make_layout((4 * self.NQ,)), byte_alignment=16)
        bars = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
        tmem_base = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        bar_s = bars.iterator
        bar_o = bars.iterator + 1

        if t == 0:
            cute.arch.mbarrier_init(bar_s, 1)
            cute.arch.mbarrier_init(bar_o, 1)
            # descriptor bases (start address >> 4 | LBO), reloaded from here by the MMA warp every sub-tile
            tmem_base[1] = ((rK.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
            tmem_base[2] = ((rQ.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
            tmem_base[3] = ((rP.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
        cute.arch.mbarrier_init_fence()
        if warp == 0:
            cute.arch.alloc_tmem(self.tmem_cols, tmem_base.iterator)
            cute.arch.relinquish_tmem_alloc_permit()

        # ---- this CTA's slice (UnionBuild is complete: graph edge)
        U = ucnt[b]
        lo = (c * U) // self.kb
        hi = ((c + 1) * U) // self.kb
        nent = hi - lo
        ubase = b * self.cap + lo
        for i in cutlass.range_constexpr((self.idx_n + self.threads - 1) // self.threads):
            e = t + i * self.threads
            if e < self.idx_n:
                wv = Int32(0)
                if e < nent:
                    wv = ukeys[ubase + e]
                sidx[e] = wv
        cute.arch.barrier()
        nsub = (nent + (TOK - 1)) // TOK
        kmask = Int32((1 << KEY_BITS) - 1)
        atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), Int32,
                                   num_bits_per_copy=128)
        if nsub > 0:
            self.issue_gather(rK, Int32(0), Int32(0), t, sidx, kv32, kmask, atom)

        # ---- the query (producer data: after the PDL wait)
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("au_pdl")
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("au_q")
        cute.arch.griddepcontrol_launch_dependents()
        for i in cutlass.range_constexpr((self.q_chunks + self.threads - 1) // self.threads):
            qi = t + i * self.threads
            if qi < self.q_chunks:
                q = qi // self.ppr
                x0 = (qi - q * self.ppr) * 16
                v = cute.make_rmem_tensor((4,), Int32)
                v.fill(0)
                if q < self.Q:
                    cute.autovec_copy(cute.make_tensor(
                        cute.recast_ptr(q8.iterator + ((b * self.Q + q) * KV_ROW + x0), dtype=Int32).align(16),
                        cute.make_layout((4,))), v)
                # Q block x0 // 128 (NQ rows x 128 B), row q, chunk (x0 % 128) // 16
                off = sw128((x0 // 128) * (self.NQ * 128) + q * 128 + (x0 % 128))
                cute.autovec_copy(v, cute.make_tensor(cute.recast_ptr(rQ.iterator + off, dtype=Int32).align(16),
                                                      cute.make_layout((4,))))
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier()
        tm_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_base.iterator)
        tmem = tm_ptr.toint()

        # ---- softmax role: column group g (warps 4g .. 4g + 3), thread t128 = lane quadrant * 32 + lane = key / latent
        g = warp // 4
        t128 = t - g * 128
        is_sm = g < self.groups
        gq = g if is_sm else Int32(0)
        qd = t128 // 32
        ld_atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(self.cpw)), Float32)
        st_atom = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(self.cpw)), Float32)
        # TMEM views: stage s (0 = S^T, 1..4 = O^T latent tiles), lanes = keys / latent dims, columns = queries
        tile_l = cute.make_layout((TOK, self.cpw), stride=(65536, 1))
        tS_g = cute.make_tensor(tm_ptr + gq * self.cpw, tile_l)
        ld_tiled = tcgen05.make_tmem_copy(ld_atom, tS_g)
        ld_thr = ld_tiled.get_slice(t128)
        st_tiled = tcgen05.make_tmem_copy(st_atom, tS_g)
        st_thr = st_tiled.get_slice(t128)
        cS = cute.make_identity_tensor((TOK, self.cpw))
        tCrd = ld_thr.partition_D(cS)
        rS = cute.make_fragment_like(tCrd, Float32)
        rO = cute.make_fragment_like(tCrd, Float32)
        ms = cute.make_rmem_tensor((self.cpw,), Float32)
        ls = cute.make_rmem_tensor((self.cpw,), Float32)
        for i in cutlass.range_constexpr(self.cpw):
            ms[i] = Float32(NEG_BIG)
            ls[i] = Float32(0.0)
        sc = Float32(self.scale)
        neg = Float32(NEG_BIG)
        if cutlass.const_expr(IKET):
            _iket.range_pop()

        for j in cutlass.range(nsub, unroll=1):
            par = j % 2
            if cutlass.const_expr(IKET):
                _iket.range_push("au_gwait")
            cute.arch.cp_async_wait_group(0)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier()                                    # sub-tile j's rows landed
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("au_mma_s")
            if warp == 0:                                          # ---- S^T = K . Q^T
                cute.arch.inline_ptx(FENCE_AFTER)
                kdesc = tmem_base[1] + par * (KBUF // 16)
                qdesc = tmem_base[2]
                with cute.arch.elect_one():
                    for bb in cutlass.range_constexpr(BLOCKS):
                        for ks in cutlass.range_constexpr(4 if bb < BLOCKS - 1 else 2):
                            umma(tmem, kdesc + (bb * BLOCK_BYTES + ks * 32) // 16,
                                 qdesc + (bb * self.NQ * 128 + ks * 32) // 16,
                                 Int32(0 if (bb == 0 and ks == 0) else 1), self.id_qk)
                    tcgen05.commit(bar_s)
            cute.arch.mbarrier_wait(bar_s, par)                     # S^T(j) ready; PV(j - 1) complete
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("au_sm")
            if j + 1 < nsub:                                       # the other buffer is free: prefetch j + 1
                self.issue_gather(rK, (1 - par) * Int32(KBUF), (j + 1) * TOK, t, sidx, kv32, kmask, atom)
            if is_sm:
                if cutlass.const_expr(IKET):
                    _iket.range_push("sm_ld")
                cute.copy(ld_tiled, ld_thr.partition_S(tS_g), rS)
                cute.arch.fence_view_async_tmem_load()
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
                    _iket.range_push("sm_max")
                e = j * TOK + t128
                wd = sidx[e]
                ok_key = e < nent
                for i in cutlass.range_constexpr(self.cpw):
                    q = gq * self.cpw + tCrd[i][1]
                    r = q // self.H
                    okq = ok_key & (q < self.Q) & (((wd >> (r + KEY_BITS)) & 1) != 0)
                    sv = (rS[i] * sc) if okq else neg
                    rS[i] = sv
                    cm = cute.arch.warp_redux_sync(sv, "fmax")
                    if lane == 0:
                        red[qd * self.NQ + gq * self.cpw + i] = cm
                cute.arch.barrier(barrier_id=1 + gq, number_of_threads=128)
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
                    _iket.range_push("sm_exp")
                need = Int32(0)
                for i in cutlass.range_constexpr(self.cpw):
                    col = gq * self.cpw + i
                    tmx = red[col]
                    for qq in cutlass.range_constexpr(1, 4):
                        x = red[qq * self.NQ + col]
                        tmx = x if x > tmx else tmx
                    mo = ms[i]
                    mn = tmx if tmx > mo else mo
                    al = cute.math.exp(mo - mn)
                    need = need | (Int32(1) if al < Float32(1.0) else Int32(0))
                    ms[i] = mn
                    ev = cute.math.exp(rS[i] - mn)
                    ev = ev if rS[i] > Float32(-1.0e38) else Float32(0.0)
                    ls[i] = ls[i] * al + ev
                    rO[i] = al                                     # alpha, consumed by the rescale below
                    q = gq * self.cpw + tCrd[i][1]
                    # P^T: row q (128 B), key t128 -> chunk t128 // 16 swizzled by q % 8
                    sP8[sw128(q * 128 + t128)] = (ev * Float32(FP8_MAX)).to(f8)
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
                    _iket.range_push("sm_resc")
                if (need != Int32(0)) & (j > 0):
                    alpha = cute.make_fragment_like(tCrd, Float32)
                    for i in cutlass.range_constexpr(self.cpw):
                        alpha[i] = rO[i]
                    for tt in cutlass.range_constexpr(4):
                        tO_g = cute.make_tensor(tm_ptr + ((1 + tt) * self.NQ + gq * self.cpw), tile_l)
                        cute.copy(ld_tiled, ld_thr.partition_S(tO_g), rO)
                        cute.arch.fence_view_async_tmem_load()
                        for i in cutlass.range_constexpr(self.cpw):
                            rO[i] = rO[i] * alpha[i]
                        cute.copy(st_tiled, rO, st_thr.partition_D(tO_g))
                    cute.arch.fence_view_async_tmem_store()
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("au_pv")
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.inline_ptx(FENCE_BEFORE)
            cute.arch.barrier()                                    # P^T and the rescaled O^T are ready
            if warp == 0:                                          # ---- O^T += V^T . P^T
                cute.arch.inline_ptx(FENCE_AFTER)
                vdesc = (tmem_base[1] - Int32(LBO_K)) + par * (KBUF // 16)
                pdesc = tmem_base[3]
                acc0 = Int32(1) if j > 0 else Int32(0)
                with cute.arch.elect_one():
                    for tt in cutlass.range_constexpr(4):
                        for ks in cutlass.range_constexpr(TOK // 32):
                            # V^T tile tt (latent 128 tt ..), keys 32 ks ..: block tt, rows 32 ks .. (32 x 128 B)
                            umma(tmem + (1 + tt) * self.NQ, vdesc + (tt * BLOCK_BYTES + ks * 32 * 128) // 16,
                                 pdesc + (ks * 32) // 16, acc0 if ks == 0 else Int32(1), self.id_pv)
                    if j == nsub - 1:
                        tcgen05.commit(bar_o)
            if cutlass.const_expr(IKET):
                _iket.range_pop()

        # ---- epilogue: O^T and the statistics of this CTA's slice
        if cutlass.const_expr(IKET):
            _iket.range_push("au_owait")
        if nsub > 0:
            cute.arch.mbarrier_wait(bar_o, 0)
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("au_epi")
        pbase = (b * self.kb + c) * self.Q
        if is_sm:
            for i in cutlass.range_constexpr(self.cpw):
                s_ = cute.arch.warp_reduction(ls[i], operator.add)
                if lane == 0:
                    red2[qd * self.NQ + gq * self.cpw + i] = s_
            cute.arch.barrier(barrier_id=1 + gq, number_of_threads=128)
            for tt in cutlass.range_constexpr(4):
                if nsub > 0:
                    tO_g = cute.make_tensor(tm_ptr + ((1 + tt) * self.NQ + gq * self.cpw), tile_l)
                    cute.copy(ld_tiled, ld_thr.partition_S(tO_g), rO)
                    cute.arch.fence_view_async_tmem_load()
                else:
                    rO.fill(0.0)
                d = tt * TOK + t128
                for i in cutlass.range_constexpr(self.cpw):
                    q = gq * self.cpw + tCrd[i][1]
                    if q < self.Q:
                        partial[(pbase + q) * 512 + d] = rO[i]
            if t128 < self.cpw:
                q = gq * self.cpw + t128
                if q < self.Q:
                    tot = red2[q] + red2[self.NQ + q] + red2[2 * self.NQ + q] + red2[3 * self.NQ + q]
                    mq = Float32(NEG_BIG)
                    for i in cutlass.range_constexpr(self.cpw):
                        if t128 == i:
                            mq = ms[i]
                    stats[(pbase + q) * 2] = mq
                    stats[(pbase + q) * 2 + 1] = tot * Float32(FP8_MAX)
        cute.arch.barrier()
        if warp == 0:
            cute.arch.dealloc_tmem(tm_ptr, self.tmem_cols)
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_pop()

    @cute.jit
    def issue_gather(self, rK, boff, e0, t, sidx, kv32, kmask, atom):
        """cp.async the packed rows of slice entries e0 .. e0 + TOK - 1 into the key buffer at byte offset boff:
        piece t + i * threads = 16-byte chunk pc of key tl, at block x // 128, row tl, chunk (x % 128) // 16."""
        for i in cutlass.range_constexpr(self.iters):
            piece = t + i * self.threads
            tl = piece // self.ppr
            pc = piece - tl * self.ppr
            x0 = pc * 16
            off = sw128((x0 // 128) * BLOCK_BYTES + tl * 128 + (x0 % 128))
            s = sidx[e0 + tl] & kmask
            src = cute.make_tensor((kv32.iterator + (s.to(Int64) * Int64(KV_WORDS) + Int64(pc * 4))).align(16),
                                   cute.make_layout((4,)))
            dst = cute.make_tensor(cute.recast_ptr(rK.iterator + (boff + off), dtype=Int32).align(16),
                                   cute.make_layout((4,)))
            cute.copy(atom, src, dst)
        cute.arch.cp_async_commit_group()
