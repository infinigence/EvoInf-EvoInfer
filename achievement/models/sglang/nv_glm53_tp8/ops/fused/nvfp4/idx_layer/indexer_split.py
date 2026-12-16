"""Each rank scores only the index-cache pages g with g % world == rank (attn_full.kernels.IndexScoresT5Q, vrank) and
selects its slice's top-min(2048, live) tokens (TopKRSFused, vrank) as LOCAL, VIRTUAL indices. CandMerge -- one CTA per
row -- maps them back to real positions, pushes (position, key) pairs into every rank's candidate buffer with NVLS
multicast stores (one 16-byte store per two entries), polls the eight slots of its row in its own buffer (Lamport: the
data is its own flag -- an index word of -2 / a key word of 0 means "not written yet"; score keys are never 0), and
selects the exact top-2048 of the <= 16384 candidates by key with a four-level 8-bit radix select, ties at the cut taken
in slot order. Every rank holds the same eight lists in the same order and runs the same algorithm, so the selection is
bitwise identical everywhere. A globally forced row (positions[m] + 1 <= 2048) is the identity selection (what the
sparse-MLA kernel assumes for such a row) and exchanges nothing.

Buffer reuse across calls is safe for the seams' reason (allreduce_norm): rank j writes my slot j at call k + 1 only after
it passed the MoE seam of call k, which needs my MoE push of call k, which this rank issues (stream order) only after its
merge kernel of call k -- the kernel that read AND refilled the slot -- has completed.
"""
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
from cutlass import Int32, Int64

from .allreduce_norm import (ld_v4_u32_relaxed, ld_v4_u32_relaxed_pred, st_v4_u32_relaxed, multimem_st_v4_addr, nanosleep,
                            globaltimer, _ptr)
from .attn_full import kernels as K

MAXR = 16                                 # rows a candidate buffer holds (M <= 9 in the engine)
SENT_IDX = -2                             # the "not written" index word (valid entries hold -1 or a position)
SENT64 = 0xFFFFFFFE                       # (key = 0) << 32 | (idx = -2) as the int64 fill of an (idx, key) pair
NONE_IDX = 0x1FFFFFFF                     # tagged mode: the index word's low 29 bits all set = no candidate
TAG64 = (1 << 32) | 0x7FFFFFFF            # tagged mode's initial fill: both words carry parity 1 (the first call expects 0)


@cute.jit
def _fp16_to_f32(hb: cutlass.Uint32) -> cutlass.Float32:
    """The fp32 value of the fp16 bit pattern `hb` (finite; subnormals exact)."""
    U = cutlass.Uint32
    e16 = (hb >> U(10)) & U(0x1F)
    man = hb & U(0x3FF)
    sgn = (hb & U(0x8000)) << U(16)
    normal = (sgn | ((e16 + U(112)) << U(23)) | (man << U(13))).bitcast(Int32).bitcast(cutlass.Float32)
    sub = man.bitcast(Int32).to(cutlass.Float32) * cutlass.Float32(5.9604644775390625e-08)   # 2^-24
    sub = (cutlass.Float32(0.0) - sub) if (hb & U(0x8000)) != U(0) else sub
    return normal if e16 != U(0) else sub


@cute.jit
def _ordered16_to_f32(okey: cutlass.Uint32) -> cutlass.Float32:
    """SGLang's to_val: the fp32 value of an ordered fp16 key (the +/-inf keys as +/-65536, NaN space saturated)."""
    U = cutlass.Uint32
    hb = (okey ^ U(0x8000)) if (okey & U(0x8000)) != U(0) else ((~okey) & U(0xFFFF))
    v = _fp16_to_f32(hb)
    v = cutlass.Float32(-65536.0) if okey == U(0x03FF) else v
    v = cutlass.Float32(65536.0) if okey == U(0xFC00) else v
    return v


@cute.jit
def coarse_bin_keys(cut: cutlass.Uint32):
    """SGLang topk_v2's threshold bin of the exact 2048th-largest score (its ordered uint32 key `cut`): the ordered keys of
    the bin's fp32 lower bound and of the next bin's (coarse_bin_lower_bound<10>), and 1 when the emulation applies
    (the cut is a normal, finite fp16 value whose bins' edges are finite -- else 0: the exact select stands)."""
    U = cutlass.Uint32
    # the fp32 bits of the cut score (score_key's inverse: positive = key without the top bit; negative = the two's
    # complement of (key ^ 0x80000000) with the sign bit set)
    bits = (cut ^ U(0x80000000)) if (cut & U(0x80000000)) != U(0) else ((U(0) - (cut ^ U(0x80000000))) | U(0x80000000))
    a = bits & U(0x7FFFFFFF)
    sign = (bits >> U(16)) & U(0x8000)
    # fp32 -> fp16, round to nearest even (normal results only)
    h = ((a - U(0x38000000)) + U(0x0FFF) + ((a >> U(13)) & U(1))) >> U(13)
    ok = (a >= U(0x38800000)) & (a < U(0x477FF000))                 # 2^-14 <= |x| < 65520: a normal finite fp16
    k16 = (~(h | sign)) & U(0xFFFF) if sign != U(0) else ((h | sign) | U(0x8000))
    b = k16 >> U(6)
    key_lo16 = b << U(6)
    key_hi16 = (b + U(1)) << U(6)
    # the finite band [0x0401, 0xFBFF] for the lower edge and its predecessor; the upper edge may touch 0xFC00 (+inf)
    ok = ok & (key_lo16 >= U(0x0401)) & (key_hi16 <= U(0xFC00))
    v_lo = cutlass.Float32(0.5) * (_ordered16_to_f32(key_lo16) + _ordered16_to_f32(key_lo16 - U(1)))
    v_hi = cutlass.Float32(0.5) * (_ordered16_to_f32(key_hi16) + _ordered16_to_f32(key_hi16 - U(1)))
    key_lo = K.score_key(v_lo)
    key_hi = K.score_key(v_hi)
    return key_lo, key_hi, (Int32(1) if ok else Int32(0))


class CandMerge:
    """One CTA (1024 threads) per row: push this rank's candidates, poll the W slots, radix-select the top-k."""
    THREADS = 1024

    def __init__(self, M: int, topk: int, cap: int, world: int, rank: int, maxr: int = MAXR, pdl: bool = True,
                 sleep_ns: int = 32, candk: int = 2048, threads: int = 1024, timing: bool = False, exchange: bool = True,
                 tagged: bool = False, skip_count: bool = False, kv_pf: int = 0, pushed: bool = False):
        assert topk == 2048 and world == 8 and M <= maxr and candk % 2 == 0
        self.pushed = bool(pushed)
        assert not (self.pushed and tagged)
        self.kv_pf = int(kv_pf)
        self.skip_count = bool(skip_count)
        self.tagged = bool(tagged)
        assert threads in (256, 512, 1024) and (world * candk) % threads == 0
        self.M, self.topk, self.cap, self.W, self.rank, self.MAXR = M, topk, cap, world, rank, maxr
        self.candk, self.THREADS = candk, threads
        self.pdl, self.sleep_ns = bool(pdl), int(sleep_ns)
        # timing (diagnostic build): thread 0 of row m stores %globaltimer stamps at stamps[8 m + k]: 0 entry, 1 after the
        # PDL wait, 2 push issued, 3 every slot read valid, 4 count done (before the select), 5 end
        self.timing = bool(timing)
        self.exchange = bool(exchange)
        self.EPT = world * candk // self.THREADS                # entries per thread
        self.CPS = candk // 2                                    # 16-byte chunks (two entries) per slot row
        self.NCH = self.EPT // 2                                 # chunks per thread: chunk i of thread t is chunk t + i * THREADS of the
        #                                                          W * CPS chunks of the row (slot t // CPS + i * THREADS // CPS, in-slot
        #                                                          chunk t % CPS); THREADS == CPS gives the one-chunk-per-slot mapping
        assert self.EPT % 2 == 0 and self.THREADS % self.CPS == 0 and (world * self.CPS) % self.THREADS == 0
        self.SPT = self.THREADS // self.CPS                      # slot stride between a thread's chunks
        self.SLOT = maxr * candk * 2                             # Int32 words between two ranks' slots

    @cute.jit
    def __call__(self, sel_local: cute.Pointer, keys: cute.Pointer, pos: cute.Pointer, slots: cute.Pointer,
                 slots_mc: cute.Pointer, sel_out: cute.Pointer, stamps: cute.Pointer, epoch: cute.Pointer, kv: cute.Pointer,
                 stream: cuda.CUstream):
        self.kernel(sel_local, keys, pos, slots, slots_mc, sel_out, stamps, epoch, kv).launch(
            grid=[self.M, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=self.pdl)

    @cute.jit
    def _stamp(self, stamps: cute.Pointer, m: Int32, k: cutlass.Constexpr[int], tid: Int32):
        if cutlass.const_expr(self.timing):
            if tid == 0:
                stt = cute.make_tensor(stamps, cute.make_layout((self.M * 8,)))
                stt[m * 8 + k] = globaltimer()

    @cute.kernel
    def kernel(self, sel_local: cute.Pointer, keys: cute.Pointer, pos: cute.Pointer, slots: cute.Pointer,
               slots_mc: cute.Pointer, sel_out: cute.Pointer, stamps: cute.Pointer, epoch: cute.Pointer, kv: cute.Pointer):
        tid, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        self._stamp(stamps, m, 0, tid)
        smem = cutlass.utils.SmemAllocator()
        # Match the fused selector's 8/12/12 radix split: 256 bins for the
        # score high byte, then two 4096-bin mantissa regions.
        hist = smem.allocate_tensor(Int32, cute.make_layout((self.HIST_INTS,)), byte_alignment=16)
        st = smem.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
        pb0 = smem.allocate_tensor(Int32, cute.make_layout((32,)), byte_alignment=16)
        pb1 = smem.allocate_tensor(Int32, cute.make_layout((32,)), byte_alignment=16)
        post = cute.make_tensor(pos, cute.make_layout((self.M,)))
        p = post[m].to(Int32)                                   # the graph input
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()                     # the select's sel_local (and the pass's keys) are complete
            cute.arch.griddepcontrol_launch_dependents()
        self._stamp(stamps, m, 1, tid)
        self.body(tid, m, lane, warp, p, hist, st, pb0, pb1, sel_local, keys, slots, slots_mc.toint(), sel_out, stamps, epoch, kv)

    HIST_INTS = 256 + 4096 + 4096                                # shared-memory ints of the radix histograms

    @cute.jit
    def body(self, tid: Int32, m: Int32, lane: Int32, warp: Int32, p: Int32, hist: cute.Tensor, st: cute.Tensor,
             pb0: cute.Tensor, pb1: cute.Tensor, sel_local: cute.Pointer, keys: cute.Pointer, slots: cute.Pointer,
             mc_base: Int64, sel_out: cute.Pointer, stamps: cute.Pointer, epoch: cute.Pointer, kv: cute.Pointer):
        """The merge of row m by this 1024-thread block (also called by the fused select's last block of the row, TopKRSFused
        merge): `p` the row's REAL position, `hist` HIST_INTS shared ints, `st` 8, `pb0` / `pb1` 32 each; `mc_base` the multicast
        byte address of the candidate buffer."""
        U = cutlass.Uint32
        W = cutlass.const_expr(self.W)
        TK = cutlass.const_expr(self.topk)
        CK = cutlass.const_expr(self.candk)
        TH = cutlass.const_expr(self.THREADS)
        selt = cute.make_tensor(sel_local, cute.make_layout((self.M * self.candk,)))
        keyt = cute.make_tensor(keys, cute.make_layout((self.M * self.cap,)))
        outt = cute.make_tensor(sel_out, cute.make_layout((self.M * TK,)))
        ept = cute.make_tensor(epoch, cute.make_layout((self.MAXR,)))
        par = Int32(0)
        if cutlass.const_expr(self.tagged):
            par = ept[m] & Int32(1)                             # this call's parity of row m (read before any barrier)
        if p + 1 <= Int32(TK):
            # forced row: every token of the prefix, in token order (the identity the MLA assumes); nothing to exchange
            for j in cutlass.range_constexpr(TK // TH):
                slot = tid + j * TH
                outt[m * TK + slot] = slot if slot <= p else Int32(-1)
        else:
            NCH = cutlass.const_expr(self.NCH)
            CPS = cutlass.const_expr(self.CPS)
            # ---- push this rank's chunk tid (entries 2 tid, 2 tid + 1) of row m: (real position, key), one multicast store
            #      (pushed: the select did it)
            if cutlass.const_expr(not self.pushed):
              if tid < Int32(CPS):
                  j0 = 2 * tid
                  v0 = selt[m * CK + j0]
                  v1 = selt[m * CK + j0 + 1]
                  r0 = ((v0 >> 6) * Int32(W) + Int32(self.rank)) * 64 + (v0 & 63) if v0 >= 0 else Int32(-1)
                  r1 = ((v1 >> 6) * Int32(W) + Int32(self.rank)) * 64 + (v1 & 63) if v1 >= 0 else Int32(-1)
                  k0 = keyt[m * self.cap + (v0 if v0 >= 0 else Int32(0))] if v0 >= 0 else Int32(1)
                  k1 = keyt[m * self.cap + (v1 if v1 >= 0 else Int32(0))] if v1 >= 0 else Int32(1)
                  k0 = k0 if k0 != 0 else Int32(1)                # a key word of 0 is the sentinel (never a finite score's key)
                  k1 = k1 if k1 != 0 else Int32(1)
                  if cutlass.const_expr(self.tagged):
                      r0 = (r0 & Int32(NONE_IDX)) | ((k0 & 1) << 29) | (par << 30)
                      r1 = (r1 & Int32(NONE_IDX)) | ((k1 & 1) << 29) | (par << 30)
                      k0 = (k0 & Int32(~1)) | par
                      k1 = (k1 & Int32(~1)) | par
                  poff = m * CK * 2 + j0 * 2                      # Int32 word offset of the pushed chunk inside the slot
                  if cutlass.const_expr(self.exchange):
                      multimem_st_v4_addr(mc_base + (Int32(self.rank) * self.SLOT + poff).to(Int64) * Int64(4), r0, k0, r1, k1)
            self._stamp(stamps, m, 2, tid)
            # ---- poll this thread's NCH chunks (chunk i: slot s0 + i * SPT, in-slot chunk tid % CPS) until no word is the sentinel
            s0 = tid // Int32(CPS)
            roff = m * CK * 2 + (tid - s0 * Int32(CPS)) * 4   # Int32 word offset of the chunk inside a slot
            vals = cute.make_rmem_tensor((NCH * 4,), Int32)
            pend = Int32(0)
            for i in cutlass.range_constexpr(NCH):
                v = ld_v4_u32_relaxed(slots + ((s0 + i * self.SPT) * self.SLOT + roff))
                bad = Int32(0)
                for q in cutlass.range_constexpr(4):
                    vals[i * 4 + q] = v[q]
                    if cutlass.const_expr(self.tagged):
                        if cutlass.const_expr(q % 2 == 0):
                            bad = bad | (Int32(1) if ((v[q] >> 30) & 1) != par else Int32(0))
                        else:
                            bad = bad | (Int32(1) if (v[q] & 1) != par else Int32(0))
                    elif cutlass.const_expr(q % 2 == 0):
                        bad = bad | (Int32(1) if v[q] == Int32(SENT_IDX) else Int32(0))
                    else:
                        bad = bad | (Int32(1) if v[q] == Int32(0) else Int32(0))
                pend = pend | (bad << i)
            while pend != 0:
                nanosleep(self.sleep_ns)
                nv = []
                for i in cutlass.range_constexpr(NCH):
                    nv.append(ld_v4_u32_relaxed_pred(slots + ((s0 + i * self.SPT) * self.SLOT + roff), (pend >> i) & 1))
                for i in cutlass.range_constexpr(NCH):
                    if ((pend >> i) & 1) != 0:
                        bad = Int32(0)
                        for q in cutlass.range_constexpr(4):
                            vals[i * 4 + q] = nv[i][q]
                            if cutlass.const_expr(self.tagged):
                                if cutlass.const_expr(q % 2 == 0):
                                    bad = bad | (Int32(1) if ((nv[i][q] >> 30) & 1) != par else Int32(0))
                                else:
                                    bad = bad | (Int32(1) if (nv[i][q] & 1) != par else Int32(0))
                            elif cutlass.const_expr(q % 2 == 0):
                                bad = bad | (Int32(1) if nv[i][q] == Int32(SENT_IDX) else Int32(0))
                            else:
                                bad = bad | (Int32(1) if nv[i][q] == Int32(0) else Int32(0))
                        if bad == 0:
                            pend = pend & ~Int32(1 << i)
            if cutlass.const_expr(self.timing):
                cute.arch.barrier()                             # stamp 3 = the whole CTA's slots read valid
            self._stamp(stamps, m, 3, tid)
            if cutlass.const_expr(self.tagged):
                # decode: the index word's low 29 bits (all set = none -> -1), the key's bit 0 from the index word's bit 29
                for e in cutlass.range_constexpr(self.EPT):
                    wi = vals[2 * e]
                    wk = vals[2 * e + 1]
                    idx = wi & Int32(NONE_IDX)
                    vals[2 * e] = Int32(-1) if idx == Int32(NONE_IDX) else idx
                    vals[2 * e + 1] = (wk & Int32(~1)) | ((wi >> 29) & 1)
            elif cutlass.const_expr(self.exchange):
                # ---- refill the consumed chunks with the sentinel (this thread read them)
                for i in cutlass.range_constexpr(NCH):
                    st_v4_u32_relaxed(slots + ((s0 + i * self.SPT) * self.SLOT + roff), Int32(SENT_IDX), Int32(0), Int32(SENT_IDX), Int32(0))
            if cutlass.const_expr(self.kv_pf > 0):
                # ---- L2 prefetch of this thread's candidates' KV rows (576 bytes at kv + 576 * position): the MLA gathers them later
                for e in cutlass.range_constexpr(self.EPT):
                    pe_ = vals[2 * e]
                    if pe_ >= 0:
                        rowb = (kv + pe_ * Int32(K.KV_ROW_WORDS)).toint()
                        for l in cutlass.range_constexpr(self.kv_pf):
                            cute.arch.inline_ptx("prefetch.global.L2 [{$r0}];", read_only_args=[rowb + Int64(l * 128)])
            # ---- how many valid candidates in all (block total); skipped when every list is provably full (skip_count)
            full = False
            if cutlass.const_expr(self.skip_count):
                full = (p + 1) // Int32(W) - Int32(128) >= Int32(CK)
            pre_v = Int32(0)
            total = Int32(W * CK)
            if not full:
                nval = Int32(0)
                for e in cutlass.range_constexpr(self.EPT):
                    nval = nval + (Int32(1) if vals[2 * e] >= 0 else Int32(0))
                pre_v = K._block_prefix(nval, pb0)
                if tid == TH - 1:
                    st[7] = pre_v + nval
                cute.arch.barrier()
                total = st[7]
            self._stamp(stamps, m, 4, tid)
            if total <= Int32(TK):
                # every candidate is selected (any order); -1 past the count
                out = m * TK + pre_v
                for e in cutlass.range_constexpr(self.EPT):
                    if vals[2 * e] >= 0:
                        outt[out] = vals[2 * e]
                        out = out + 1
                for j in cutlass.range_constexpr(TK // TH):
                    slot = tid + j * TH
                    if slot >= total:
                        outt[m * TK + slot] = Int32(-1)
            else:
                # ---- the exact 2048th-largest key (a four-level 8-bit radix select, descending), then SGLang's top-k
                # semantics (the baseline's inline kernel at every context beyond the fused operator's 128K): the fp16
                # coarse bin (10 bits) holding that key is the "threshold bin"; every candidate strictly above the bin
                # is selected; of the candidates INSIDE the bin only the first 2048 in position order are kept (the
                # kernel's capped tie buffer), and the remaining slots are filled by the exact top of those by
                # (score desc, position asc). Without an overflow this IS the exact top-k with ascending-position ties.
                cut, need_eq, eqcount = self._select(vals, 0, Int32(0), Int32(TK), hist, st, lane, warp, pb0)
                key_lo, key_hi, emul = coarse_bin_keys(cut)
                abovem = Int32(0)
                tiem = Int32(0)
                for e in cutlass.range_constexpr(self.EPT):
                    k = vals[2 * e + 1].bitcast(U)
                    ok = vals[2 * e] >= 0
                    if ok & (k >= key_hi):
                        abovem = abovem | Int32(1 << e)
                    if ok & (k >= key_lo) & (k < key_hi):
                        tiem = tiem | Int32(1 << e)
                na = cute.arch.popc(abovem).to(Int32)
                ne = cute.arch.popc(tiem).to(Int32)
                packed = K._block_prefix(na + (ne << 16), pb1)
                if tid == TH - 1:
                    st[6] = packed + na + (ne << 16)
                cute.arch.barrier()
                tot = st[6]
                A = tot & Int32(0xFFFF)
                E = tot >> 16
                cute.arch.barrier()
                gtm = Int32(0)
                eqm = Int32(0)
                need_t = need_eq
                eqc = eqcount
                cut3 = cut
                if (emul != 0) & (E > Int32(TK)):
                    # the bin overflows the kernel's buffer: keep its 2048 earliest-position candidates ...
                    cut2, _, _ = self._select(vals, 1, tiem, Int32(TK), hist, st, lane, warp, pb0)
                    keptm = Int32(0)
                    for e in cutlass.range_constexpr(self.EPT):
                        k2 = (~vals[2 * e]).bitcast(U)
                        if (((tiem >> e) & 1) != 0) & (k2 >= cut2):
                            keptm = keptm | Int32(1 << e)
                    # ... and fill the TK - A remaining slots with their exact top by key
                    cut3, need_t, eqc = self._select(vals, 2, keptm, Int32(TK) - A, hist, st, lane, warp, pb0)
                    for e in cutlass.range_constexpr(self.EPT):
                        k = vals[2 * e + 1].bitcast(U)
                        if (((keptm >> e) & 1) != 0) & (k > cut3):
                            gtm = gtm | Int32(1 << e)
                        if (((keptm >> e) & 1) != 0) & (k == cut3):
                            eqm = eqm | Int32(1 << e)
                    gtm = gtm | abovem
                else:
                    for e in cutlass.range_constexpr(self.EPT):
                        k = vals[2 * e + 1].bitcast(U)
                        ok = vals[2 * e] >= 0
                        if ok & (k > cut):
                            gtm = gtm | Int32(1 << e)
                        if ok & (k == cut):
                            eqm = eqm | Int32(1 << e)
                takem = eqm
                if eqc > need_t:                                # block-uniform: more ties at the cut than slots
                    cut4, _, _ = self._select(vals, 1, eqm, need_t, hist, st, lane, warp, pb0)
                    takem = Int32(0)
                    for e in cutlass.range_constexpr(self.EPT):
                        k2 = (~vals[2 * e]).bitcast(U)
                        if (((eqm >> e) & 1) != 0) & (k2 >= cut4):   # positions are distinct: exactly need_t entries
                            takem = takem | Int32(1 << e)
                ngt = cute.arch.popc(gtm).to(Int32)
                ntk = cute.arch.popc(takem).to(Int32)
                packed = K._block_prefix(ngt + (ntk << 16), pb0)
                pg = packed & Int32(0xFFFF)
                pt = packed >> 16
                out_g = m * TK + pg
                out_e = m * TK + (Int32(TK) - need_t) + pt
                for e in cutlass.range_constexpr(self.EPT):
                    if ((gtm >> e) & 1) != 0:
                        outt[out_g] = vals[2 * e]
                        out_g = out_g + 1
                    else:
                        if ((takem >> e) & 1) != 0:
                            outt[out_e] = vals[2 * e]
                            out_e = out_e + 1
            if cutlass.const_expr(self.tagged):
                if tid == 0:
                    ept[m] = par + 1                            # the row's next call expects the other parity (every thread read `par`
                    #                                             before the count prefix's barrier, which thread 0 has passed)
        if cutlass.const_expr(self.timing):
            cute.arch.barrier()
        self._stamp(stamps, m, 5, tid)

    @cute.jit
    def _select(self, vals: cute.Tensor, mode: cutlass.Constexpr[int], eqm: Int32, need0: Int32, hist: cute.Tensor,
                st: cute.Tensor, lane: Int32, warp: Int32, pbuf: cute.Tensor):
        """Three-level 8/12/12 radix select (descending) over this CTA's candidates.

        The 8-bit high byte and two 12-bit low regions cover the same ordered
        32-bit key as the original four 8-bit levels, while the 4K-bin levels
        are distributed over all 1024 threads for their decision.
        """
        U = cutlass.Uint32
        TH = cutlass.const_expr(self.THREADS)
        prefix = U(0)
        need = need0
        eqcount = Int32(0)
        BINS = (256, 4096, 4096)
        BITS = (8, 12, 12)
        OFF = (0, 256, 4352)
        for L in cutlass.range_constexpr(3):
            bits = BITS[L]
            bins = BINS[L]
            off = OFF[L]
            shift = 32 - bits - (8 if L > 0 else 0) - (12 if L > 1 else 0)
            per = max(1, bins // TH)
            # Clear this level's histogram.  Inactive threads on the 256-bin
            # level simply skip their out-of-range bins.
            for j in cutlass.range_constexpr(per):
                b = cute.arch.thread_idx()[0] * per + j
                if b < bins:
                    hist[off + b] = 0
            cute.arch.barrier()
            for e in cutlass.range_constexpr(self.EPT):
                if cutlass.const_expr(mode == 1):
                    k = (~vals[2 * e]).bitcast(U)
                    ok = (vals[2 * e] >= 0) & (((eqm >> e) & 1) != 0)
                elif cutlass.const_expr(mode == 2):
                    k = vals[2 * e + 1].bitcast(U)
                    ok = (vals[2 * e] >= 0) & (((eqm >> e) & 1) != 0)
                else:
                    k = vals[2 * e + 1].bitcast(U)
                    ok = vals[2 * e] >= 0
                if cutlass.const_expr(L > 0):
                    ok = ok & ((k >> U(shift + bits)) == prefix)
                if ok:
                    dig = ((k >> U(shift)) & U((1 << bits) - 1)).bitcast(Int32)
                    cute.arch.atomic_add(hist.iterator + off + dig, Int32(1), sem="relaxed", scope="cta")
            cute.arch.barrier()
            # Each thread owns a descending range of bins.  A block prefix
            # supplies the number above this range and identifies the crossing
            # thread, so the 4K-bin decisions do not serialize in warp 0.
            # A 256-thread merge owns 16 bins per 4K level; keep the scan
            # statically wide and mask the inactive tail for the 256-bin level.
            cnt = cute.make_rmem_tensor((16,), Int32)
            s_ = Int32(0)
            tid = cute.arch.thread_idx()[0]
            active = tid * per < bins
            for i in cutlass.range_constexpr(16):
                b = bins - 1 - tid * per - i
                v = hist[off + b] if active & (i < per) else Int32(0)
                cnt[i] = v
                s_ = s_ + v
            above = K._block_prefix(s_, pbuf)
            if active & (above < need) & (above + s_ >= need):
                run = above
                found = Int32(0)
                dsel = Int32(0)
                nsel = Int32(0)
                csel = Int32(0)
                for i in cutlass.range_constexpr(16):
                    b = bins - 1 - tid * per - i
                    hit = (found == 0) & (i < per) & (run + cnt[i] >= need)
                    dsel = b if hit else dsel
                    nsel = (need - run) if hit else nsel
                    csel = cnt[i] if hit else csel
                    found = Int32(1) if hit else found
                    run = run + cnt[i]
                st[0] = dsel
                st[1] = nsel
                st[2] = csel
            cute.arch.barrier()
            prefix = (prefix << U(bits)) | st[0].bitcast(U)
            need = st[1]
            eqcount = st[2]
            cute.arch.barrier()                                  # st is read before the next level
        return prefix, need, eqcount


class CandBuffers:
    """The symmetric candidate buffer of one rank: [world, MAXR, topk, 2] Int32 (index, key), multicast-mapped and
    sentinel-filled; slot r is written only by rank r (multimem.st at push_base(r))."""

    def __init__(self, group, device, world: int, topk: int = 2048, maxr: int = MAXR, candk: int = 2048,
                 timing: bool = False, threads: int = 0, tagged: bool = False, skip_count: bool = False, kv_pf: int = 0,
                 pushed: bool = False):
        self.group, self.device, self.world, self.topk, self.maxr, self.candk = group, device, world, topk, maxr, candk
        self.pushed = bool(pushed)                      # the select pushes the candidates (CandMerge pushed)
        self.threads = int(threads) if threads else (512 if candk == 1024 else 1024)     # the merge CTA (0 = the ledger's choice per candk)
        self.tagged, self.skip_count, self.kv_pf = bool(tagged), bool(skip_count), int(kv_pf)
        self.rank = dist.get_rank(group)
        self.timing = bool(timing)
        n = world * maxr * candk * 2
        self.buf = symm_mem.empty(n, dtype=torch.int32, device=device)
        self.buf.view(torch.int64).fill_(TAG64 if self.tagged else SENT64)
        self.epoch = torch.zeros(maxr, dtype=torch.int32, device=device)      # tagged mode: per-row call parity words
        self.h = symm_mem.rendezvous(self.buf, group)
        if self.h.multicast_ptr == 0:
            raise RuntimeError("symmetric memory without NVLS multicast support")
        # the diagnostic stamps (CandMerge timing) or a never-dereferenced dummy
        self.stamps = torch.zeros(8 * maxr, dtype=torch.int64, device=device)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        self.compiled = {}

    def merge(self, M: int, sel_local: torch.Tensor, keys: torch.Tensor, positions: torch.Tensor, cap_slice: int,
              sel_out: torch.Tensor, kv_words: torch.Tensor, pushed: bool | None = None) -> None:
        """Launch CandMerge for M rows on the current stream (compiled once per M); kv_words = the KV cache as Int32 words (kv_pf)."""
        stream = cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        args = (_ptr(Int32, sel_local, 4), _ptr(Int32, keys, 16), _ptr(Int64, positions, 8), _ptr(Int32, self.buf, 16),
                _ptr(Int32, self.h.multicast_ptr, 16), _ptr(Int32, sel_out, 4), _ptr(Int64, self.stamps, 8),
                _ptr(Int32, self.epoch, 4), _ptr(Int32, kv_words, 16), stream)
        pushed = self.pushed if pushed is None else bool(pushed)
        fn = self.compiled.get((M, pushed))
        if fn is None:
            fn = cute.compile(CandMerge(M, self.topk, cap_slice, self.world, self.rank, maxr=self.maxr, candk=self.candk,
                                        threads=self.threads, timing=self.timing, tagged=self.tagged, skip_count=self.skip_count,
                                        kv_pf=self.kv_pf, pushed=pushed), *args)
            self.compiled[(M, pushed)] = fn
        fn(*args)
