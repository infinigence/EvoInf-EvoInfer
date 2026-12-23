"""The folded proposal over this rank's vocabulary shard: 7 markov steps with sampling (CuTe DSL, mma.sync).

Rank r owns vocabulary columns [20480 r, 20480 (r + 1)) of the base logits (its lm_head shard's output, BF16
[rows, 20480], no all-gather). Step s (kernel ``Step``, grid = 160 CTAs x 128 vocab rows, 256 threads):

  1. (s > 0) every CTA polls the exchange slots of step s - 1 (one tagged 8-byte entry per rank and request:
     f32 best score | idx (18 bits) + tag (14 bits)); the global token of request b is the highest score, lowest
     global index on ties; CTA 0 writes it to draft_tokens[b, s - 1]. prev[b] = that token (s = 0: block_ids[b, 0]).
  2. bias[v, b] = sum_k w2[v, k] w1[prev_b, k] on tensor cores (A = w2 tile [128 x 256] via ldmatrix from shared
     memory, B = the w1 rows of the bs prev tokens [48 x 256] in shared memory), f32 accumulate.
  3. step[b, v] = bf16(f32(base[7 b + s, v]) + f32(bf16(bias)))  (SGLang: F.linear -> BF16, then a BF16 add);
     written with one multicast store per 16 bytes into every rank's corrected_logits[b, s, 20480 r + v].
  4. the sampling score sc = step / T_b - ln(noise[s, b, 20480 r + v]) (greedy rows: step), per request the CTA's
     best (score, local v); a 64-bit packed atomic max per request collects the rank's best; the last CTA
     multicasts the rank's bs entries (tag = 7 epoch + s + 1) into every rank's exchange slot [s][rank][b] and bumps
     the logits flag (its own CTAs' multicast stores are complete).

``Finish`` (1 CTA) reads step 6's exchange -> draft_tokens[:, 6], waits for the logits flag (7 bumps per rank per
call), and advances the epoch word.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import ptx
from .comm import WORLD, wait_flag

VOCAB_LOCAL = 20480
VROWS = 128                 # vocab rows per CTA
NCTA = VOCAB_LOCAL // VROWS  # 160
RANK_K = 256
MAX_BS = 44
NB = 48                     # padded requests (6 n-tiles)
GAMMA = 7
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
TAG_SHIFT = 18
IDX_MASK = (1 << TAG_SHIFT) - 1
NEG = float("-inf")


@cute.jit
def _select_tokens(slots: Int64, s: Int32, epoch: Int32, bs: Int32, tidx: Int32, prev: Int32, tokens: Int64,
                   write: Int32):
    """Threads b < bs: poll the eight ranks' entries of step s for request b, pick the global best, store it to
    shared prev[b] (int32) and, if write, to tokens[b, s] (int64)."""
    if tidx < bs:
        tag = (epoch * GAMMA + s) % 0x3FFF + 1
        base = slots + (Int64(s * WORLD) * MAX_BS + Int64(tidx)) * 8
        # the eight entries' loads in flight together; re-poll only while one still carries an old tag
        e = []
        for r in cutlass.range_constexpr(WORLD):
            e.append(ptx.ld_b64_relaxed_sys_2x32(base + Int64(r * MAX_BS) * 8))
        ok = Int32(1)
        for r in cutlass.range_constexpr(WORLD):
            ok = ok & Int32(((e[r][1] >> TAG_SHIFT) & 0x3FFF) == tag)
        t0 = ptx.globaltimer()
        while ok == 0:
            ptx.nanosleep(32)
            e2 = []
            for r in cutlass.range_constexpr(WORLD):
                e2.append(ptx.ld_b64_relaxed_sys_2x32(base + Int64(r * MAX_BS) * 8))
            e = e2
            ok = Int32(1)
            for r in cutlass.range_constexpr(WORLD):
                ok = ok & Int32(((e[r][1] >> TAG_SHIFT) & 0x3FFF) == tag)
            if ptx.globaltimer() - t0 > Int64(4_000_000_000):
                ok = Int32(1)
        best = Float32(NEG)
        bidx = Int32(0x7FFFFFFF)
        for r in cutlass.range_constexpr(WORLD):
            val = ptx.bits_f32(e[r][0])
            gidx = (e[r][1] & IDX_MASK) + r * VOCAB_LOCAL
            better = (val > best) | ((val == best) & (gidx < bidx))
            best = val if better else best
            bidx = gidx if better else bidx
        ptx.sts_b32(prev + tidx * 4, bidx)
        if write != 0:
            ptx.st_b64(tokens + Int64(tidx * GAMMA + s) * 8, bidx, Int32(0))


class Step:
    threads = 256

    @cute.jit
    def __call__(self, dummy: cute.Tensor, s: Int32, epoch_ptr: Int64, slots_local: Int64, slots_mc: Int64,
                 block_ids: Int64, tokens: Int64, w1: Int64, w2: Int64, base: Int64, noise: Int64, temps: Int64,
                 greedy: Int64, logits_mc: Int64, best: Int64, counter: Int64, flag_mc: Int64, rank: Int32,
                 bs: Int32, stream):
        self.kernel(s, epoch_ptr, slots_local, slots_mc, block_ids, tokens, w1, w2, base, noise, temps, greedy,
                    logits_mc, best, counter, flag_mc, rank, bs).launch(
            grid=[NCTA, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, s: Int32, epoch_ptr: Int64, slots_local: Int64, slots_mc: Int64, block_ids: Int64,
               tokens: Int64, w1: Int64, w2: Int64, base: Int64, noise: Int64, temps: Int64, greedy: Int64,
               logits_mc: Int64, best: Int64, counter: Int64, flag_mc: Int64, rank: Int32, bs: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        g = lane // 4
        c = lane % 4
        smem = cutlass.utils.SmemAllocator()
        sw2 = smem.allocate_array(cutlass.Int8, VROWS * (RANK_K * 2 + 16), byte_alignment=128).toint()  # [128][528 B]
        sw1 = smem.allocate_array(cutlass.Int8, NB * (RANK_K * 2 + 16), byte_alignment=128).toint()     # [48][528 B]
        sstep = smem.allocate_array(cutlass.Int8, NB * VROWS * 2, byte_alignment=16).toint()            # [48][128] bf16
        prev = smem.allocate_array(Int32, NB, byte_alignment=16).toint()
        red = smem.allocate_array(Int32, NB * 2 * 8, byte_alignment=16).toint()                      # [8 warps][48][2]
        W2S = RANK_K * 2 + 16          # 528-byte shared row stride (ldmatrix conflict-free)
        v0 = cta * VROWS
        # ---- the w2 tile (independent of the previous kernels): before the PDL wait
        w2b = w2 + (Int64(rank) * VOCAB_LOCAL + Int64(v0)) * (RANK_K * 2)
        for k in cutlass.range_constexpr(16):          # 128 rows x 32 chunks = 4096 chunks / 256 threads
            idx = k * self.threads + tidx
            r = idx // 32
            ch = idx % 32
            ptx.cp_async_16(sw2 + r * W2S + ch * 16, w2b + Int64(r) * (RANK_K * 2) + Int64(ch) * 16)
        ptx.cp_async_commit()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        epoch = ptx.ld_b32(epoch_ptr)
        # ---- prev tokens
        if s == 0:
            if tidx < bs:
                ptx.sts_b32(prev + tidx * 4, Int32(ptx.ld_b64(block_ids + Int64(tidx) * (GAMMA * 8))))
        else:
            _select_tokens(slots_local, s - 1, epoch, bs, tidx, prev, tokens, Int32(1) if cta == 0 else Int32(0))
        if tidx >= bs:
            if tidx < NB:
                ptx.sts_b32(prev + tidx * 4, Int32(0))
        cute.arch.barrier()
        # ---- the w1 rows of the prev tokens: [48][256] bf16 (rows >= bs: token 0, unused)
        for k in cutlass.range_constexpr(6):           # 48 rows x 32 chunks = 1536 / 256
            idx = k * self.threads + tidx
            r = idx // 32
            ch = idx % 32
            tok = ptx.lds_b32(prev + r * 4)
            ptx.cp_async_16(sw1 + r * W2S + ch * 16, w1 + Int64(tok) * (RANK_K * 2) + Int64(ch) * 16)
        ptx.cp_async_commit()
        ptx.cp_async_wait(0)
        cute.arch.barrier()
        # ---- bias = w2 @ w1^T: warp w: vocab rows 16w..16w+15 (A), all 6 n-tiles of requests (B)
        acc = cute.make_rmem_tensor(cute.make_layout(24), Float32)
        for e in cutlass.range_constexpr(24):
            acc[e] = Float32(0.0)
        mi = lane // 8
        rr = lane % 8
        for ks in cutlass.range_constexpr(16):
            # A: rows 16w + rr (+8 for mi odd), k 16ks + 8 * (mi // 2)
            arow = warp * 16 + rr + 8 * (mi % 2)
            a0, a1, a2, a3 = ptx.ldmatrix_x4(sw2 + arow * W2S + (16 * ks + 8 * (mi // 2)) * 2)
            for np_ in cutlass.range_constexpr(3):     # n-tile pairs: requests 16np_ .. 16np_ + 15
                brow = np_ * 16 + rr + 8 * (mi // 2)   # matrices: (nt 2np_, k lo), (2np_, k hi), (2np_+1, lo), (hi)
                b0, b1, b2, b3 = ptx.ldmatrix_x4(sw1 + brow * W2S + (16 * ks + 8 * (mi % 2)) * 2)
                n0 = 2 * np_
                n1 = 2 * np_ + 1
                r0 = ptx.mma_bf16(a0, a1, a2, a3, b0, b1, acc[n0 * 4], acc[n0 * 4 + 1], acc[n0 * 4 + 2],
                                  acc[n0 * 4 + 3])
                r1 = ptx.mma_bf16(a0, a1, a2, a3, b2, b3, acc[n1 * 4], acc[n1 * 4 + 1], acc[n1 * 4 + 2],
                                  acc[n1 * 4 + 3])
                for e in cutlass.range_constexpr(4):
                    acc[n0 * 4 + e] = r0[e]
                    acc[n1 * 4 + e] = r1[e]
        # ---- step = bf16(base + bf16(bias)); per-request best score over this thread's vocab rows
        # thread holds vocab rows vr0 = 16w + g, vr1 = vr0 + 8; requests 8nt + 2c, 8nt + 2c + 1 per n-tile
        vr0 = warp * 16 + g
        vr1 = vr0 + 8
        bestv = cute.make_rmem_tensor(cute.make_layout(12), Float32)     # per (nt, c-pair element): best score
        besti = cute.make_rmem_tensor(cute.make_layout(12), Int32)
        # every load first: per (nt, e) the request's temperature and greedy flag, per (nt, e, h) base and noise
        # (requests >= bs read request 0's row: harmless, the results are discarded)
        tl = []
        gl = []
        bl = []
        nl = []
        for nt in cutlass.range_constexpr(6):
            for e in cutlass.range_constexpr(2):
                b = nt * 8 + c * 2 + e
                bc = b if b < bs else Int32(0)
                tl.append(ptx.ld_f32(temps + Int64(bc) * 4))
                gl.append(ptx.ld_u8(greedy + Int64(bc)))
                lrow = Int64(bc * GAMMA + s)
                for h in cutlass.range_constexpr(2):
                    vr = vr0 if h == 0 else vr1
                    bl.append(ptx.ld_u16(base + (lrow * VOCAB_LOCAL + Int64(v0 + vr)) * 2))
                    nl.append(ptx.ld_f32(noise + ((Int64(s) * Int64(bs) + Int64(bc)) * 163840
                                                  + Int64(rank) * VOCAB_LOCAL + Int64(v0 + vr)) * 4))
        for nt in cutlass.range_constexpr(6):
            for e in cutlass.range_constexpr(2):
                b = nt * 8 + c * 2 + e
                q = nt * 2 + e
                bv = Float32(NEG)
                bi = Int32(0x7FFFFFFF)
                if b < bs:
                    t_inv = Float32(1.0) / tl[q]
                    grd = gl[q]
                    for h in cutlass.range_constexpr(2):
                        vr = vr0 if h == 0 else vr1
                        bias = ptx.round_bf16(acc[nt * 4 + h * 2 + e])
                        bb = ptx.bf16_lo(bl[q * 2 + h])
                        stp = ptx.round_bf16(bb + bias)
                        ptx.sts_u16(sstep + (b * VROWS + vr) * 2, ptx.bf16_bits(stp))
                        sc = stp
                        if grd == 0:
                            sc = stp * t_inv - ptx.lg2(nl[q * 2 + h]) * Float32(LN2)
                        gi = v0 + vr
                        better = (sc > bv) | ((sc == bv) & (gi < bi))
                        bv = sc if better else bv
                        bi = gi if better else bi
                bestv[q] = bv
                besti[q] = bi
        cute.arch.barrier()
        # ---- multicast the step tile: 48 rows x 256 bytes = 768 chunks of 16 B / 256 threads = 3 each
        for k in cutlass.range_constexpr(3):
            idx = k * self.threads + tidx
            b = idx // 16
            ch = idx % 16
            if b < bs:
                w = ptx.lds_v4_b32(sstep + b * (VROWS * 2) + ch * 16)
                dst = logits_mc + ((Int64(b) * GAMMA + Int64(s)) * 163840 + Int64(rank) * VOCAB_LOCAL + Int64(v0)
                                   + Int64(ch * 8)) * 2
                ptx.multimem_st_v4(dst, w[0], w[1], w[2], w[3])
        # ---- per-request best over the CTA: quad lanes share requests; reduce over g (xor 4, 8, 16), then warps
        for nt in cutlass.range_constexpr(6):
            for e in cutlass.range_constexpr(2):
                bv = bestv[nt * 2 + e]
                bi = besti[nt * 2 + e]
                for msk in (4, 8, 16):
                    ov = ptx.shfl_xor_f32(bv, Int32(msk))
                    oi = ptx.shfl_xor_b32(bi, Int32(msk))
                    better = (ov > bv) | ((ov == bv) & (oi < bi))
                    bv = ov if better else bv
                    bi = oi if better else bi
                if g == 0:
                    b = nt * 8 + c * 2 + e
                    ptx.sts_f32(red + (warp * NB + b) * 8, bv)
                    ptx.sts_b32(red + (warp * NB + b) * 8 + 4, bi)
        cute.arch.barrier()
        if tidx < bs:
            bv = Float32(NEG)
            bi = Int32(0x7FFFFFFF)
            for w in cutlass.range_constexpr(8):
                ov = ptx.lds_f32(red + (w * NB + tidx) * 8)
                oi = ptx.lds_b32(red + (w * NB + tidx) * 8 + 4)
                better = (ov > bv) | ((ov == bv) & (oi < bi))
                bv = ov if better else bv
                bi = oi if better else bi
            # packed 64-bit max: key = orderable(score) << 32 | (0xFFFFFFFF - idx)
            # orderable f32 (unsigned): negative -> ~bits, non-negative -> bits | sign
            fb = ptx.f32_bits(bv)
            key_hi = (fb ^ Int32(-1)) if fb < 0 else (fb | Int32(-2147483648))
            key_lo = Int32(-1) - bi
            ptx.atom_max_u64(best + Int64(tidx) * 8, key_lo, key_hi)
        # ---- the last CTA publishes the rank's bests and bumps the logits flag
        cute.arch.barrier()
        if tidx == 0:
            old = ptx.atom_add_acq_rel_gpu_u32(counter, Int32(1))
            ptx.sts_b32(prev, old)
        cute.arch.barrier()
        old = ptx.lds_b32(prev)
        if old == NCTA - 1:
            ptx.fence_acq_rel_gpu()
            if tidx < bs:
                e = ptx.ld_v2_b32(best + Int64(tidx) * 8)
                key_hi = e[1]
                fb = (key_hi ^ Int32(-2147483648)) if key_hi < 0 else (key_hi ^ Int32(-1))
                idx = Int32(-1) - e[0]                 # the local vocabulary index (the receiver adds r * 20480)
                tag = (epoch * GAMMA + s) % 0x3FFF + 1
                ptx.multimem_st_b64(slots_mc + (Int64(s * WORLD + rank) * MAX_BS + Int64(tidx)) * 8, fb,
                                    (tag << TAG_SHIFT) | idx)
                # re-arm the packed max for the next step (this kernel's atomics are all done: counter chain)
                ptx.st_b64(best + Int64(tidx) * 8, Int32(0), Int32(0))
            if tidx == 0:
                ptx.st_b32_relaxed_gpu(counter, Int32(0))
                ptx.fence_acq_rel_sys()
                ptx.multimem_red_add_release_sys_u32(flag_mc, Int32(1))


class Finish:
    """draft_tokens[:, 6] from step 6's exchange; wait for every rank's 7 logits bumps; advance the epoch."""
    threads = 64

    @cute.jit
    def __call__(self, dummy: cute.Tensor, epoch_ptr: Int64, slots_local: Int64, tokens: Int64, flag_local: Int64,
                 bs: Int32, stream):
        self.kernel(epoch_ptr, slots_local, tokens, flag_local, bs).launch(grid=[1, 1, 1], block=[self.threads, 1, 1],
                                                                          stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, epoch_ptr: Int64, slots_local: Int64, tokens: Int64, flag_local: Int64, bs: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        smem = cutlass.utils.SmemAllocator()
        prev = smem.allocate_array(Int32, NB, byte_alignment=16).toint()
        cute.arch.griddepcontrol_wait()
        epoch = ptx.ld_b32(epoch_ptr)
        _select_tokens(slots_local, Int32(GAMMA - 1), epoch, bs, tidx, prev, tokens, Int32(1))
        if tidx == 0:
            wait_flag(flag_local, (epoch + 1) * WORLD * GAMMA)
        cute.arch.barrier()
        if tidx == 0:
            ptx.st_b32(epoch_ptr, epoch + 1)
        cute.arch.griddepcontrol_launch_dependents()


# ------------------------------------------------------------------------------------- the persistent variant
P_ROWS = 160                      # vocab rows per CTA (10 m-tiles, one warp each)
P_NCTA = VOCAB_LOCAL // P_ROWS    # 128 CTAs: one per SM, all resident (the per-step exchange needs every CTA)
P_WARPS = P_ROWS // 16
P_THREADS = P_WARPS * 32          # 320


class StepAll:
    def __init__(self, trace: bool = False):
        # trace (K3D_TRACE): per step s, CTA 0's thread 0 stamps %globaltimer into trace[8 s + k]: k = 0 after the
        # previous step's tokens are known (poll done), 1 after the w1 rows landed, 2 after the step logits are in
        # smem (MMA + epilogue), 3 after the per-request atomics; the last CTA stamps k = 4 right after its publish
        self.trace = trace

    @cute.jit
    def _stamp(self, trace: Int64, s: Int32, k: cutlass.Constexpr[int]):
        if cutlass.const_expr(self.trace):
            t = ptx.globaltimer()
            ptx.st_b64(trace + Int64(s) * 64 + k * 8, Int32(t & 0xFFFFFFFF), Int32(t >> 32))

    """All 7 markov steps in one persistent kernel: the w2 tile stays in shared memory, every token-independent load
    of a step (base, noise, temperature, greedy flag) is issued before the step's exchange poll, and the exchange
    runs inside the kernel: per step the CTA's bests go into best[s][b] (packed 64-bit max), the last CTA of the
    step (counter[s], acq_rel) multicasts the rank's tagged entries, re-arms best[s] / counter[s] and bumps the
    logits flag (7 bumps per call, as the per-step kernels). Finish is unchanged."""
    threads = P_THREADS

    @cute.jit
    def __call__(self, dummy: cute.Tensor, epoch_ptr: Int64, slots_local: Int64, slots_mc: Int64, block_ids: Int64,
                 tokens: Int64, w1: Int64, w2: Int64, base: Int64, noise: Int64, temps: Int64, greedy: Int64,
                 logits_mc: Int64, best: Int64, counters: Int64, flag_mc: Int64, rank: Int32, bs: Int32,
                 trace: Int64, stream):
        self.kernel(epoch_ptr, slots_local, slots_mc, block_ids, tokens, w1, w2, base, noise, temps, greedy,
                    logits_mc, best, counters, flag_mc, rank, bs, trace).launch(
            grid=[P_NCTA, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, epoch_ptr: Int64, slots_local: Int64, slots_mc: Int64, block_ids: Int64, tokens: Int64,
               w1: Int64, w2: Int64, base: Int64, noise: Int64, temps: Int64, greedy: Int64, logits_mc: Int64,
               best: Int64, counters: Int64, flag_mc: Int64, rank: Int32, bs: Int32, trace: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        g = lane // 4
        c = lane % 4
        smem = cutlass.utils.SmemAllocator()
        W2S = RANK_K * 2 + 16
        sw2 = smem.allocate_array(cutlass.Int8, P_ROWS * W2S, byte_alignment=128).toint()      # [160][528 B]
        sw1 = smem.allocate_array(cutlass.Int8, NB * W2S, byte_alignment=128).toint()          # [48][528 B]
        sstep = smem.allocate_array(cutlass.Int8, NB * P_ROWS * 2, byte_alignment=16).toint()  # [48][160] bf16
        prev = smem.allocate_array(Int32, NB, byte_alignment=16).toint()
        red = smem.allocate_array(Int32, NB * 2 * P_WARPS, byte_alignment=16).toint()          # [warps][48][2]
        stg = smem.allocate_array(Float32, NB * 2, byte_alignment=16).toint()                  # 1/T, greedy per request
        word = smem.allocate_array(Int32, 4, byte_alignment=16).toint()
        v0 = cta * P_ROWS
        # ---- the w2 tile (weights: before the PDL wait); 160 rows x 32 chunks = 5120 chunks / 320 threads = 16
        w2b = w2 + (Int64(rank) * VOCAB_LOCAL + Int64(v0)) * (RANK_K * 2)
        for k in cutlass.range_constexpr(16):
            idx = k * self.threads + tidx
            r = idx // 32
            ch = idx % 32
            ptx.cp_async_16(sw2 + r * W2S + ch * 16, w2b + Int64(r) * (RANK_K * 2) + Int64(ch) * 16)
        ptx.cp_async_commit()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        epoch = ptx.ld_b32(epoch_ptr)
        if tidx < NB:
            bc = tidx if tidx < bs else Int32(0)
            ptx.sts_f32(stg + tidx * 8, Float32(1.0) / ptx.ld_f32(temps + Int64(bc) * 4))
            ptx.sts_b32(stg + tidx * 8 + 4, ptx.ld_u8(greedy + Int64(bc)))
        vr0 = warp * 16 + g
        vr1 = vr0 + 8
        mi = lane // 8
        rr = lane % 8
        for s in cutlass.range(GAMMA):
            # ---- token-independent loads of this step first: base (bf16) and noise (f32) of the thread's
            # (request, vocab row) pairs
            bl = []
            nl = []
            for nt in cutlass.range_constexpr(6):
                for e in cutlass.range_constexpr(2):
                    b = nt * 8 + c * 2 + e
                    bc = b if b < bs else Int32(0)
                    lrow = Int64(bc * GAMMA + s)
                    for h in cutlass.range_constexpr(2):
                        vr = vr0 if h == 0 else vr1
                        bl.append(ptx.ld_u16(base + (lrow * VOCAB_LOCAL + Int64(v0 + vr)) * 2))
                        nl.append(ptx.ld_f32(noise + ((Int64(s) * Int64(bs) + Int64(bc)) * 163840
                                                      + Int64(rank) * VOCAB_LOCAL + Int64(v0 + vr)) * 4))
            # ---- prev tokens
            if s == 0:
                if tidx < bs:
                    ptx.sts_b32(prev + tidx * 4, Int32(ptx.ld_b64(block_ids + Int64(tidx) * (GAMMA * 8))))
            else:
                _select_tokens(slots_local, s - 1, epoch, bs, tidx, prev, tokens, Int32(1) if cta == 0 else Int32(0))
            if tidx >= bs:
                if tidx < NB:
                    ptx.sts_b32(prev + tidx * 4, Int32(0))
            cute.arch.barrier()
            if tidx == 0:
                if cta == 0:
                    self._stamp(trace, s, 0)
            # ---- the w1 rows of the prev tokens: 48 x 32 chunks = 1536 / 320 threads
            for k in cutlass.range_constexpr(5):
                idx = k * self.threads + tidx
                if idx < NB * 32:
                    r = idx // 32
                    ch = idx % 32
                    tok = ptx.lds_b32(prev + r * 4)
                    ptx.cp_async_16(sw1 + r * W2S + ch * 16, w1 + Int64(tok) * (RANK_K * 2) + Int64(ch) * 16)
            ptx.cp_async_commit()
            ptx.cp_async_wait(0)
            cute.arch.barrier()
            if tidx == 0:
                if cta == 0:
                    self._stamp(trace, s, 1)
            # ---- bias = w2 @ w1^T: warp w: vocab rows 16w..16w+15 (A), the 6 n-tiles of requests (B)
            acc = cute.make_rmem_tensor(cute.make_layout(24), Float32)
            for e in cutlass.range_constexpr(24):
                acc[e] = Float32(0.0)
            for ks in cutlass.range_constexpr(16):
                arow = warp * 16 + rr + 8 * (mi % 2)
                a0, a1, a2, a3 = ptx.ldmatrix_x4(sw2 + arow * W2S + (16 * ks + 8 * (mi // 2)) * 2)
                for np_ in cutlass.range_constexpr(3):
                    brow = np_ * 16 + rr + 8 * (mi // 2)
                    b0, b1, b2, b3 = ptx.ldmatrix_x4(sw1 + brow * W2S + (16 * ks + 8 * (mi % 2)) * 2)
                    n0 = 2 * np_
                    n1 = 2 * np_ + 1
                    r0 = ptx.mma_bf16(a0, a1, a2, a3, b0, b1, acc[n0 * 4], acc[n0 * 4 + 1], acc[n0 * 4 + 2],
                                      acc[n0 * 4 + 3])
                    r1 = ptx.mma_bf16(a0, a1, a2, a3, b2, b3, acc[n1 * 4], acc[n1 * 4 + 1], acc[n1 * 4 + 2],
                                      acc[n1 * 4 + 3])
                    for e in cutlass.range_constexpr(4):
                        acc[n0 * 4 + e] = r0[e]
                        acc[n1 * 4 + e] = r1[e]
            # ---- step = bf16(base + bf16(bias)); per-request best score over the thread's vocab rows
            bestv = cute.make_rmem_tensor(cute.make_layout(12), Float32)
            besti = cute.make_rmem_tensor(cute.make_layout(12), Int32)
            for nt in cutlass.range_constexpr(6):
                for e in cutlass.range_constexpr(2):
                    b = nt * 8 + c * 2 + e
                    q = nt * 2 + e
                    bv = Float32(NEG)
                    bi = Int32(0x7FFFFFFF)
                    if b < bs:
                        t_inv = ptx.lds_f32(stg + b * 8)
                        grd = ptx.lds_b32(stg + b * 8 + 4)
                        for h in cutlass.range_constexpr(2):
                            vr = vr0 if h == 0 else vr1
                            bias = ptx.round_bf16(acc[nt * 4 + h * 2 + e])
                            bb = ptx.bf16_lo(bl[q * 2 + h])
                            stp = ptx.round_bf16(bb + bias)
                            ptx.sts_u16(sstep + (b * P_ROWS + vr) * 2, ptx.bf16_bits(stp))
                            sc = stp
                            if grd == 0:
                                sc = stp * t_inv - ptx.lg2(nl[q * 2 + h]) * Float32(LN2)
                            gi = v0 + vr
                            better = (sc > bv) | ((sc == bv) & (gi < bi))
                            bv = sc if better else bv
                            bi = gi if better else bi
                    bestv[q] = bv
                    besti[q] = bi
            cute.arch.barrier()
            if tidx == 0:
                if cta == 0:
                    self._stamp(trace, s, 2)
            # ---- multicast the step tile: bs rows x 320 bytes (20 chunks) into every rank's logits
            for k in cutlass.range_constexpr(3):
                idx = k * self.threads + tidx
                b = idx // 20
                ch = idx % 20
                if b < bs:
                    w = ptx.lds_v4_b32(sstep + b * (P_ROWS * 2) + ch * 16)
                    dst = logits_mc + ((Int64(b) * GAMMA + Int64(s)) * 163840 + Int64(rank) * VOCAB_LOCAL + Int64(v0)
                                       + Int64(ch * 8)) * 2
                    ptx.multimem_st_v4(dst, w[0], w[1], w[2], w[3])
            # ---- per-request best over the CTA
            for nt in cutlass.range_constexpr(6):
                for e in cutlass.range_constexpr(2):
                    bv = bestv[nt * 2 + e]
                    bi = besti[nt * 2 + e]
                    for msk in (4, 8, 16):
                        ov = ptx.shfl_xor_f32(bv, Int32(msk))
                        oi = ptx.shfl_xor_b32(bi, Int32(msk))
                        better = (ov > bv) | ((ov == bv) & (oi < bi))
                        bv = ov if better else bv
                        bi = oi if better else bi
                    if g == 0:
                        b = nt * 8 + c * 2 + e
                        ptx.sts_f32(red + (warp * NB + b) * 8, bv)
                        ptx.sts_b32(red + (warp * NB + b) * 8 + 4, bi)
            cute.arch.barrier()
            bslot = best + Int64(s) * (NB * 8)
            if tidx < bs:
                bv = Float32(NEG)
                bi = Int32(0x7FFFFFFF)
                for w in cutlass.range_constexpr(P_WARPS):
                    ov = ptx.lds_f32(red + (w * NB + tidx) * 8)
                    oi = ptx.lds_b32(red + (w * NB + tidx) * 8 + 4)
                    better = (ov > bv) | ((ov == bv) & (oi < bi))
                    bv = ov if better else bv
                    bi = oi if better else bi
                fb = ptx.f32_bits(bv)
                key_hi = (fb ^ Int32(-1)) if fb < 0 else (fb | Int32(-2147483648))
                key_lo = Int32(-1) - bi
                ptx.atom_max_u64(bslot + Int64(tidx) * 8, key_lo, key_hi)
            cute.arch.barrier()
            if tidx == 0:
                if cta == 0:
                    self._stamp(trace, s, 3)
                old = ptx.atom_add_acq_rel_gpu_u32(counters + Int64(s) * 4, Int32(1))
                ptx.sts_b32(word, old)
            cute.arch.barrier()
            old = ptx.lds_b32(word)
            if old == P_NCTA - 1:
                ptx.fence_acq_rel_gpu()
                if tidx < bs:
                    e = ptx.ld_v2_b32(bslot + Int64(tidx) * 8)
                    key_hi = e[1]
                    fb = (key_hi ^ Int32(-2147483648)) if key_hi < 0 else (key_hi ^ Int32(-1))
                    idx = Int32(-1) - e[0]
                    tag = (epoch * GAMMA + s) % 0x3FFF + 1
                    ptx.multimem_st_b64(slots_mc + (Int64(s * WORLD + rank) * MAX_BS + Int64(tidx)) * 8, fb,
                                        (tag << TAG_SHIFT) | idx)
                    ptx.st_b64(bslot + Int64(tidx) * 8, Int32(0), Int32(0))
                if tidx == 0:
                    ptx.st_b32_relaxed_gpu(counters + Int64(s) * 4, Int32(0))
                    ptx.fence_acq_rel_sys()
                    ptx.multimem_red_add_release_sys_u32(flag_mc, Int32(1))
                    self._stamp(trace, s, 4)
            cute.arch.barrier()
