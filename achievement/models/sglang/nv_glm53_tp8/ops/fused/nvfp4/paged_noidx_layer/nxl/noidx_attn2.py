"""Sparse MLA over a request's union of selected slots: warp-specialized tcgen05 pipeline with a TMA-gather4 producer.

    AttnUnionWS   grid (K_b, B); CTA c owns the union entries [c U / K_b, (c + 1) U / K_b) of request b (UnionBuild's
                  packed words: slot | row bits << 27) and the request's Q = n * 8 queries (row r, head h -> r * 8 + h).
"""
from __future__ import annotations

import math
import os

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Float8E4M3FN, Int32, Int64
from cutlass.base_dsl import dsl_user_op
from cutlass._mlir.dialects import cute_nvgpu as _ir
from cutlass.cute.experimental import iket as _iket
from cutlass.cute.nvgpu import cpasync as _cp
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.nvgpu.cpasync.copy import CopyBulkTensorTileG2SNonExecTrait

from .noidx_attn import (DESC_HI, FENCE_AFTER, FENCE_BEFORE, KEY_BITS, KV_ROW, LBO_K, NEG_BIG, TOK, idesc_f8, nq_for,
                        sw128, umma)

IKET = False
PART_BF16 = os.environ.get("NOIDX_WS_BF16", "1") == "1"
# softmax on raw logits: max with FMNMX before scaling, exp2 as one ex2.approx.ftz (no denormal fix-up) of
# fma(s, c2, -moff), masked logits underflow to exactly 0 (no select after the exp), FP8 conversion in pairs
SM_DIET = os.environ.get("NOIDX_SM_DIET", "1") == "1"
# slice staging with one load per entry whose address depends only on U (the padding positions load the slice's
# first entry themselves) -- the separate pad load made the entry loads a third dependent round trip
STAGE1 = os.environ.get("NOIDX_STAGE1", "1") == "1"
MERGE_G = int(os.environ.get("NOIDX_MERGE_G", "8"))
EX2_FTZ = "ex2.approx.ftz.f32 {$w0}, {$r0};"
# four FP32 -> one word of four E4M3 bytes (byte i = value i), two paired conversions
PACK4_E4M3 = ("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0};\n"
              "cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2};\nmov.b32 {$w0}, {lo, hi};\n}")

BLOCKS = 5
BLOCK_BYTES = TOK * 128                         # 16 KB: one 128-byte column block of a 128-key tile
KBUF = BLOCKS * BLOCK_BYTES                     # 80 KB
QROWS = 64                                      # the S MMA's M (queries, zero-padded)
QBLOCK = QROWS * 128                            # 8 KB: one column block of the Q tile
LOG2E = 1.4426950408889634
LOG2_448 = math.log2(448.0)
GATHER4 = ('cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes '
           '[{$r0}], [{$r1}, {{$r2}, {$r3}, {$r4}, {$r5}, {$r6}}], [{$r7}];')
NANOSLEEP = "nanosleep.u32 8;"
LD_RELAXED = "ld.relaxed.gpu.global.s32 {$w0}, [{$r0}];"
LD_ACQUIRE = "ld.acquire.gpu.global.s32 {$w0}, [{$r0}];"


@dsl_user_op
def gather4_atom(data, *, loc=None, ip=None):
    """A 2D gather4 TMA descriptor over the pool viewed (576 bytes, slots): 4 rows x 128 bytes per transfer into a
    128-byte-swizzled destination (the K tile's SW128 layout, 4 consecutive key rows)."""
    sw = cute.make_swizzle(3, 4, 3)
    shared = cute.make_composed_layout(sw, 0, cute.make_layout((128, 4), stride=(1, 128)))
    indices = cute.make_layout(data.shape, stride=(0, 1), loc=loc, ip=ip)
    vmap = cute.composition(cute.make_identity_layout(data.shape, loc=loc, ip=ip), (128, 4), loc=loc, ip=ip)
    atom, _ = _ir.atom_make_non_exec_2d_gather4_tma_load(
        data.value, indices, shared.value, vmap, _ir.GatherScatterTmaLoadEnum.sm_100, num_multicast=1, loc=loc, ip=ip)
    return cute.CopyAtom(_cp.CopyBulkTensorTileG2SOp(), CopyBulkTensorTileG2SNonExecTrait(atom))


@dsl_user_op
def desc_address(atom, *, loc=None, ip=None):
    pointer_type = cute.make_ptr(Int32, 0, cute.AddressSpace.generic, assumed_align=64, loc=loc, ip=ip).type
    executable = _ir.atom_make_exec_tma(atom._trait.value, loc=loc, ip=ip)
    pointer = _ir.get_tma_desc_addr(pointer_type, executable, loc=loc, ip=ip)
    return pointer.toint(loc=loc, ip=ip)


class AttnUnionWS:
    def __init__(self, n: int, kb: int, H: int, scale: float, cap: int, topk: int = 2048, own: bool = False):
        assert H == 8 and 1 <= n <= 5
        self.n, self.kb, self.H, self.cap = n, kb, H, cap
        # own: this call's own pool rows may still be in flight when the grid launches (gemm_qk writes them / fires its
        # trigger early): the pre-wait gathers (sub-tiles 0, 1) defer every 4-key group holding one of the request's
        # verify slots (loc[b n .. b n + n - 1]) until after the producer's own griddepcontrol.wait; later sub-tiles
        # are issued after the softmax warps' wait (empty barrier chain) anyway
        self.own = bool(own)
        self.Q = n * H
        self.NQ = nq_for(n, H)                    # the PV MMA's N (P^T rows)
        assert self.Q <= self.NQ <= QROWS
        self.c2 = float(scale) * LOG2E            # scores in the exp2 domain
        self.slice_max = (n * topk + kb - 1) // kb + 1
        self.idx_n = self.slice_max + 2 * TOK
        self.nwords = (self.idx_n + 31) // 32
        self.threads = 20 * 32                             # 640 threads: 96-register cap (672 rounds to 768: 80)
        self.nprodw = 3                                    # producer warps (16 .. 18), one issuing lane each
        self.mmaw = 16 + self.nprodw                       # the MMA / TMEM warp
        self.groups = [(TOK // 4 * w) // self.nprodw for w in range(self.nprodw + 1)]   # 4-key groups per warp
        self.q_chunks = QROWS * (KV_ROW // 16)   # 16-byte pieces of the Q tile (zero rows included)
        # TMEM: S double buffer (2 x 128 cols), then the four O^T tiles (NQ cols each)
        self.s_cols = 128
        self.o_base = 2 * self.s_cols
        cols = self.o_base + 4 * self.NQ
        self.tmem_cols = 32
        while self.tmem_cols < cols:
            self.tmem_cols *= 2
        self.p_bytes = self.NQ * 128
        assert kb * self.Q * 2 * 4 <= 2 * KBUF                # the merge stages the request's stats in the K buffers
        self.smem_bytes = (2 * KBUF + BLOCKS * QBLOCK + self.p_bytes + self.idx_n * 4 + self.n * self.nwords * 4
                           + QROWS * 8 * 4 * 2
                           + QROWS * 4 + 16 * 8 + 64 + 4 * 1024)
        assert self.smem_bytes <= 232448 - 1024, self.smem_bytes
        self.id_qk = (1 << 4) | ((TOK >> 3) << 17) | ((QROWS >> 4) << 24)     # M 64, N 128, both K-major
        self.id_pv = idesc_f8(self.NQ, True)

    @cute.jit
    def issue(self, sidx, kmask, daddr, dst0, bar, j, grp):
        """The 5 gather4 transfers (one per 128-byte column block) of 4-key group grp of sub-tile j."""
        e0 = j * TOK + grp * 4
        r0 = sidx[e0] & kmask
        r1 = sidx[e0 + 1] & kmask
        r2 = sidx[e0 + 2] & kmask
        r3 = sidx[e0 + 3] & kmask
        dst = dst0 + grp * Int32(512)
        for bb in cutlass.range_constexpr(BLOCKS):
            cute.arch.inline_ptx(GATHER4, read_only_args=[
                dst + Int32(bb * BLOCK_BYTES), daddr, Int32(bb * 128), r0, r1, r2, r3, bar.toint()])

    @cute.jit
    def valid(self, nent, j):
        """Valid entries of sub-tile j of a slice of nent entries."""
        v = nent - j * TOK
        return v if v < TOK else Int32(TOK)

    @cute.jit
    def __call__(self, q8: cute.Tensor, kv8: cute.Tensor, slots: Int32, ukeys: cute.Tensor, ucnt: cute.Tensor,
                 partial: cute.Tensor, stats: cute.Tensor, cnt: cute.Tensor, out: cute.Tensor, loc: cute.Tensor, B: Int32,
                 stream):
        data = cute.make_tensor(kv8.iterator, cute.make_layout((KV_ROW, slots), stride=(1, KV_ROW)))
        atom = gather4_atom(data)
        self.kernel(atom, q8, ukeys, ucnt, partial, stats, cnt, out, loc).launch(
            grid=[self.kb, B, 1], block=[self.threads, 1, 1], smem=self.smem_bytes, stream=stream, use_pdl=True,
            min_blocks_per_mp=1)

    @cute.kernel
    def kernel(self, atom: cute.CopyAtom, q8: cute.Tensor, ukeys: cute.Tensor, ucnt: cute.Tensor,
               partial: cute.Tensor, stats: cute.Tensor, cnt: cute.Tensor, out: cute.Tensor, loc: cute.Tensor):
        f8 = Float8E4M3FN
        t, _, _ = cute.arch.thread_idx()
        c, b, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        smem = cutlass.utils.SmemAllocator()
        rK = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2 * KBUF,)), byte_alignment=1024)
        rQ = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((BLOCKS * QBLOCK,)), byte_alignment=1024)
        rP = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((self.p_bytes,)), byte_alignment=1024)
        sidx = smem.allocate_tensor(Int32, cute.make_layout((self.idx_n,)), byte_alignment=16)
        # rbits[r * nwords + e // 32] bit e % 32: row r of the request selected slice entry e (UnionBuild's row bits)
        rbits = smem.allocate_tensor(Int32, cute.make_layout((self.n * self.nwords,)), byte_alignment=16)
        red = smem.allocate_tensor(Float32, cute.make_layout((QROWS * 8,)), byte_alignment=16)
        red2 = smem.allocate_tensor(Float32, cute.make_layout((QROWS * 8,)), byte_alignment=16)
        alpha_s = smem.allocate_tensor(Float32, cute.make_layout((QROWS,)), byte_alignment=16)
        bars = smem.allocate_tensor(cutlass.Int64, cute.make_layout((16,)), byte_alignment=8)
        # own_w[e // 32] bit e % 32: staged entry e (< 2 TOK, the pre-wait sub-tiles) is one of the request's own slots
        own_w = smem.allocate_tensor(Int32, cute.make_layout((2 * TOK // 32,)), byte_alignment=16)
        tmem_base = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        full = bars.iterator                 # [2]
        empty = bars.iterator + 2            # [2]
        s_full = bars.iterator + 4           # [2]
        p_full = bars.iterator + 6
        o_done = bars.iterator + 7
        s_free = bars.iterator + 8           # [2]: S buffer par read out by every softmax warp

        if t == 0:
            for i in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(full + i, self.nprodw)
                cute.arch.mbarrier_init(empty + i, 1)
                cute.arch.mbarrier_init(s_full + i, 1)
                cute.arch.mbarrier_init(s_free + i, 1)
            cute.arch.mbarrier_init(p_full, 16)
            cute.arch.mbarrier_init(o_done, 1)
            tmem_base[1] = ((rK.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
            tmem_base[2] = ((rQ.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
            tmem_base[3] = ((rP.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
        cute.arch.mbarrier_init_fence()
        if warp == self.mmaw:
            cute.arch.alloc_tmem(self.tmem_cols, tmem_base.iterator)
            cute.arch.relinquish_tmem_alloc_permit()

        # ---- this CTA's slice of the union (UnionBuild is complete: graph edge)
        U = ucnt[b]
        lo = (c * U) // self.kb
        hi = ((c + 1) * U) // self.kb
        nent = hi - lo
        ubase = b * self.cap + lo
        if cutlass.const_expr(self.own):
            owns = [loc[b * Int32(self.n) + Int32(r)] for r in range(self.n)]
        # padding entries (past the slice) gather a valid row of the slice, not slot 0: every CTA's padding rows on one
        # page made an L2 hot spot (a partial sub-tile's gather issue took 4 us instead of 1, iket_run_017); their row
        # bits are 0, so they are masked, and finite (P x V multiplies them by P = 0)
        pad = Int32(0)
        if cutlass.const_expr(not STAGE1):
            if nent > 0:
                pad = ukeys[ubase] & Int32((1 << KEY_BITS) - 1)
        for i in cutlass.range_constexpr((self.nwords * 32 + self.threads - 1) // self.threads):
            e = t + i * self.threads                          # whole warps per 32-entry word (threads % 32 == 0)
            if e < self.nwords * 32:
                if cutlass.const_expr(STAGE1):
                    # past the slice: the slice's first entry without its row bits (nent = 0 gathers nothing)
                    raw = ukeys[ubase + (e if e < nent else Int32(0))]
                    wv = raw if e < nent else (raw & Int32((1 << KEY_BITS) - 1))
                else:
                    wv = pad
                    if e < nent:
                        wv = ukeys[ubase + e]
                if e < self.idx_n:
                    sidx[e] = wv
                for r in cutlass.range_constexpr(self.n):
                    bits = cute.arch.vote_ballot_sync(((wv >> (KEY_BITS + r)) & 1) != 0)
                    if lane == 0:
                        rbits[r * self.nwords + e // 32] = bits
                if cutlass.const_expr(self.own and i * self.threads < 2 * TOK):
                    sl64 = (wv & Int32((1 << KEY_BITS) - 1)).to(Int64)
                    isown = sl64 == owns[0]
                    for r in cutlass.range_constexpr(1, self.n):
                        isown = isown | (sl64 == owns[r])
                    obits = cute.arch.vote_ballot_sync(isown)
                    if (lane == 0) & (e < 2 * TOK):
                        own_w[e // 32] = obits
        nsub = (nent + (TOK - 1)) // TOK
        cute.arch.barrier()                    # sidx, barrier inits, TMEM address
        kmask = Int32((1 << KEY_BITS) - 1)

        if warp >= 16 and warp < self.mmaw:
            # ================================================================ producers: TMA gather4
            pw = warp - 16
            daddr = desc_address(atom)
            for j in cutlass.range(nsub, unroll=1):
                par = j % 2
                if cutlass.const_expr(IKET):
                    _iket.range_push("pr_empty")
                if j >= 2:
                    cute.arch.mbarrier_wait(empty + par, ((j - 2) // 2) % 2)
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
                    _iket.range_push("pr_issue")
                if lane == 0:
                    g0 = Int32(self.groups[0])
                    g1 = Int32(self.groups[1])
                    for w in cutlass.range_constexpr(1, self.nprodw):
                        if pw == w:
                            g0 = Int32(self.groups[w])
                            g1 = Int32(self.groups[w + 1])
                    # only the 32-key chunks holding valid entries (P x V reads no other key rows)
                    gmax = ((self.valid(nent, j) + 31) // 32) * 8
                    g1 = g1 if g1 < gmax else gmax
                    g0 = g0 if g0 < g1 else g1
                    cute.arch.mbarrier_arrive_and_expect_tx(full + par, (g1 - g0) * Int32(BLOCKS * 512))
                    dst0 = rK.iterator.toint() + par * Int32(KBUF)
                    if cutlass.const_expr(self.own):
                        if j < 2:
                            # pre-wait: the groups holding own slots wait for the previous grid (their rows' writer);
                            # the arrival above already expects their bytes, so the phase cannot complete early
                            ndef = Int32(0)
                            for grp in cutlass.range(g0, g1, 1, unroll=1):
                                e0 = j * TOK + grp * 4
                                if ((own_w[e0 >> 5] >> (e0 & 31)) & Int32(15)) == Int32(0):
                                    self.issue(sidx, kmask, daddr, dst0, full + par, j, grp)
                                else:
                                    ndef = ndef + 1
                            if ndef > 0:
                                cute.arch.griddepcontrol_wait()
                                for grp in cutlass.range(g0, g1, 1, unroll=1):
                                    e0 = j * TOK + grp * 4
                                    if ((own_w[e0 >> 5] >> (e0 & 31)) & Int32(15)) != Int32(0):
                                        self.issue(sidx, kmask, daddr, dst0, full + par, j, grp)
                        else:
                            for grp in cutlass.range(g0, g1, 1, unroll=1):
                                self.issue(sidx, kmask, daddr, dst0, full + par, j, grp)
                    else:
                        for grp in cutlass.range(g0, g1, 1, unroll=1):
                            self.issue(sidx, kmask, daddr, dst0, full + par, j, grp)
                cute.arch.sync_warp()
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
        elif warp == self.mmaw:
            tmem = tmem_base[0]
            cute.arch.barrier(barrier_id=2, number_of_threads=32 * 17)      # Q staged by the softmax warps
            for j in cutlass.range(nsub, unroll=1):
                par = j % 2
                if cutlass.const_expr(IKET):
                    _iket.range_push("mm_full")
                cute.arch.mbarrier_wait(full + par, (j // 2) % 2)
                if j >= 2:
                    cute.arch.mbarrier_wait(s_free + par, ((j - 2) // 2) % 2)
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
                cute.arch.inline_ptx(FENCE_AFTER)
                kdesc = tmem_base[1] + par * (KBUF // 16)
                qdesc = tmem_base[2]
                with cute.arch.elect_one():
                    for bb in cutlass.range_constexpr(BLOCKS):
                        for ks in cutlass.range_constexpr(4 if bb < BLOCKS - 1 else 2):
                            umma(tmem + par * self.s_cols, qdesc + (bb * QBLOCK + ks * 32) // 16,
                                 kdesc + (bb * BLOCK_BYTES + ks * 32) // 16,
                                 Int32(0 if (bb == 0 and ks == 0) else 1), self.id_qk)
                    tcgen05.commit(s_full + par)
        else:
            # ================================================================ softmax warps 0 .. 15
            qd = warp % 4
            cb = warp // 4
            qq = qd * 16 + lane // 4 + 8 * (lane % 2)
            kp = (lane // 2) % 2
            okq = qq < self.Q
            rr = qq // self.H if okq else Int32(0)          # its verify row within the request
            # ---- the query tile (producer data: after the PDL wait); rows >= Q are zero
            if cutlass.const_expr(IKET):
                _iket.range_push("sm_setup")
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            for i in cutlass.range_constexpr((self.q_chunks + 511) // 512):
                qi = t + i * 512
                if qi < self.q_chunks:
                    q = qi // (KV_ROW // 16)
                    x0 = (qi - q * (KV_ROW // 16)) * 16
                    v = cute.make_rmem_tensor((4,), Int32)
                    v.fill(0)
                    if q < self.Q:
                        cute.autovec_copy(cute.make_tensor(
                            cute.recast_ptr(q8.iterator + ((b * self.Q + q) * KV_ROW + x0), dtype=Int32).align(16),
                            cute.make_layout((4,))), v)
                    off = sw128((x0 // 128) * QBLOCK + q * 128 + (x0 % 128))
                    cute.autovec_copy(v, cute.make_tensor(cute.recast_ptr(rQ.iterator + off, dtype=Int32).align(16),
                                                          cute.make_layout((4,))))
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(barrier_id=2, number_of_threads=32 * 17)     # releases the MMA warp
            tm_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_base.iterator)
            # TMEM copies: S as 16x64b (32 columns = one key block, 16 values per thread); O^T as 32x32b, 16 columns
            ld32 = cute.make_copy_atom(tcgen05.copy.Ld16x64bOp(tcgen05.copy.Repetition(16)), Float32)
            s32_l = cute.make_layout((128, 32), stride=(65536, 1))
            tS0_32 = cute.make_tensor(tm_ptr, s32_l)
            # both S buffers as one static layout (lane, (col, key block, buffer)): runtime (cb, par) offsets stay
            # multiples of 32 columns (the 16x64b load needs a provably 8-byte-aligned TMEM address)
            s_all = cute.make_tensor(tm_ptr, cute.make_layout((128, (32, 4, 2)), stride=(65536, (1, 32, self.s_cols))))
            ld32_tiled = tcgen05.make_tmem_copy(ld32, tS0_32)
            ld32_thr = ld32_tiled.get_slice(t % 128)
            rS = cute.make_fragment_like(ld32_thr.partition_D(cute.make_identity_tensor((128, 32))), Float32)
            ld16 = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)), Float32)
            s_l = cute.make_layout((128, 16), stride=(65536, 1))
            tS0 = cute.make_tensor(tm_ptr + cb * 16, s_l)
            ld_tiled = tcgen05.make_tmem_copy(ld16, tS0)
            ld_thr = ld_tiled.get_slice(t % 128)
            rO = cute.make_fragment_like(ld_thr.partition_D(cute.make_identity_tensor((128, 16))), Float32)
            st16 = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), Float32)
            st_tiled = tcgen05.make_tmem_copy(st16, tS0)
            st_thr = st_tiled.get_slice(t % 128)
            NCH = self.NQ // 16                              # 16-column chunks of an O^T tile
            obase = self.o_base + cb * self.NQ                # O^T tile cb (this warp's rescale / epilogue tile)
            m_run = Float32(NEG_BIG)
            l_run = Float32(0.0)
            neg = Float32(NEG_BIG)
            c2 = Float32(self.c2)
            slot = cb * 2 + kp                               # this thread's slot among the 8 holders of query qq
            sh = rr + KEY_BITS
            if cutlass.const_expr(IKET):
                _iket.range_pop()
            for j in cutlass.range(nsub, unroll=1):
                par = j % 2
                if cutlass.const_expr(IKET):
                    _iket.range_push("sm_sfull")
                cute.arch.mbarrier_wait(s_full + par, (j // 2) % 2)
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
                    _iket.range_push("sm_max")
                tS = s_all[(None, (None, cb, par))]           # (128, 32) at column 128 par + 32 cb
                cute.copy(ld32_tiled, ld32_thr.partition_S(tS), rS)
                cute.arch.fence_view_async_tmem_load()
                # membership of the 32 keys j * 128 + 32 cb + i for this thread's row: one bitmap word
                mword = rbits[rr * self.nwords + j * (TOK // 32) + cb]
                mword = (mword >> kp) if okq else Int32(0)    # bit 2 i: key 32 cb + kp + 2 i
                lmax = neg
                if cutlass.const_expr(SM_DIET):
                    # raw logits (c2 > 0: the max commutes with the scaling, applied in the exp's fma)
                    for i in cutlass.range_constexpr(16):
                        ok = ((mword >> (2 * i)) & 1) != 0
                        sv = rS[i] if ok else neg
                        rS[i] = sv
                        lmax = cute.arch.fmax(lmax, sv)
                else:
                    for i in cutlass.range_constexpr(16):
                        ok = ((mword >> (2 * i)) & 1) != 0
                        sv = (rS[i] * c2) if ok else neg
                        rS[i] = sv
                        lmax = sv if sv > lmax else lmax
                red[qq * 8 + slot] = lmax
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
                    _iket.range_push("sm_xchg")
                cute.arch.barrier(barrier_id=1, number_of_threads=512)
                if t == 0:                                     # every warp's S(j) loads are complete
                    cute.arch.inline_ptx(FENCE_BEFORE)
                    cute.arch.mbarrier_arrive(s_free + par)
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
                    _iket.range_push("sm_exp")
                pm = cute.make_rmem_tensor((8,), Float32)
                cute.autovec_copy(cute.make_tensor((red.iterator + qq * 8).align(16), cute.make_layout((8,))), pm)
                tmx = m_run
                if cutlass.const_expr(SM_DIET):
                    for i in cutlass.range_constexpr(8):
                        tmx = cute.arch.fmax(tmx, pm[i])
                    # m_run / tmx are raw logits: alpha = 2^((m_run - tmx) c2) (0 while m_run is NEG_BIG)
                    al = cute.arch.inline_ptx(EX2_FTZ, write_only_types=[Float32],
                                              read_only_args=[(m_run - tmx) * c2])
                    m_run = tmx
                    # the exponent base; while every key so far is masked (tmx = NEG_BIG) it stays far above the
                    # masked logits, so fma(NEG_BIG, c2, -moff) ~ -2.7e37 and the ftz exp2 is exactly 0
                    moff = cute.arch.fmax(tmx, Float32(-1.0e30)) * c2 - Float32(LOG2_448)
                    ev = cute.make_rmem_tensor((16,), Float32)
                    psum = Float32(0.0)
                    for i in cutlass.range_constexpr(16):
                        ev[i] = cute.arch.inline_ptx(EX2_FTZ, write_only_types=[Float32],
                                                     read_only_args=[rS[i] * c2 - moff])
                        psum = psum + ev[i]                    # unquantized (the quantized P only feeds the MMA)
                    l_run = l_run * al + psum
                    if slot == 0:
                        alpha_s[qq] = al
                    w0 = cute.arch.inline_ptx(PACK4_E4M3, write_only_types=[Int32],
                                              read_only_args=[ev[0], ev[1], ev[2], ev[3]])
                    w1 = cute.arch.inline_ptx(PACK4_E4M3, write_only_types=[Int32],
                                              read_only_args=[ev[4], ev[5], ev[6], ev[7]])
                    w2 = cute.arch.inline_ptx(PACK4_E4M3, write_only_types=[Int32],
                                              read_only_args=[ev[8], ev[9], ev[10], ev[11]])
                    w3 = cute.arch.inline_ptx(PACK4_E4M3, write_only_types=[Int32],
                                              read_only_args=[ev[12], ev[13], ev[14], ev[15]])
                else:
                    for i in cutlass.range_constexpr(8):
                        tmx = pm[i] if pm[i] > tmx else tmx
                    al = cute.math.exp2(m_run - tmx)
                    m_run = tmx
                    moff = tmx - Float32(LOG2_448)
                    pv8 = cute.make_rmem_tensor((16,), f8)
                    psum = Float32(0.0)
                    for i in cutlass.range_constexpr(16):
                        ev = cute.math.exp2(rS[i] - moff)
                        ev = ev if rS[i] > Float32(-1.0e38) else Float32(0.0)
                        pv8[i] = ev.to(f8)
                        psum = psum + ev                       # unquantized (the quantized P only feeds the MMA)
                    l_run = l_run * al + psum
                    if slot == 0:
                        alpha_s[qq] = al
                    pw = cute.make_tensor(cute.recast_ptr(pv8.iterator, dtype=Int32), cute.make_layout((4,)))
                    w0, w1, w2, w3 = pw[0], pw[1], pw[2], pw[3]
                # P^T row qq, keys 32 cb .. + 31: this thread holds parity kp, its partner (lane ^ 2) the other. Even
                # (kp 0) stores keys 0..15 of the block, odd keys 16..31: swap halves with the partner, interleave bytes
                sa = w2 if kp == 0 else w0
                sb = w3 if kp == 0 else w1
                ra = cute.arch.shuffle_sync_bfly(sa, offset=2)
                rb = cute.arch.shuffle_sync_bfly(sb, offset=2)
                ea = w0 if kp == 0 else ra                     # even-key bytes (4 + 4 of the 8 keys stored)
                eb = w1 if kp == 0 else rb
                oa = ra if kp == 0 else w2                     # odd-key bytes
                ob = rb if kp == 0 else w3
                st4 = cute.make_rmem_tensor((4,), Int32)
                st4[0] = cute.arch.inline_ptx("prmt.b32 {$w0}, {$r0}, {$r1}, 0x5140;", write_only_types=[Int32],
                                              read_only_args=[ea, oa])
                st4[1] = cute.arch.inline_ptx("prmt.b32 {$w0}, {$r0}, {$r1}, 0x7362;", write_only_types=[Int32],
                                              read_only_args=[ea, oa])
                st4[2] = cute.arch.inline_ptx("prmt.b32 {$w0}, {$r0}, {$r1}, 0x5140;", write_only_types=[Int32],
                                              read_only_args=[eb, ob])
                st4[3] = cute.arch.inline_ptx("prmt.b32 {$w0}, {$r0}, {$r1}, 0x7362;", write_only_types=[Int32],
                                              read_only_args=[eb, ob])
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
                    _iket.range_push("sm_odone")
                if j >= 1:
                    cute.arch.mbarrier_wait(o_done, (j - 1) % 2)          # PV(j - 1) done: P free, O stable
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
                    _iket.range_push("sm_resc")
                if qq < self.NQ:
                    off = sw128(qq * 128 + cb * 32 + kp * 16)
                    cute.autovec_copy(st4, cute.make_tensor(cute.recast_ptr(rP.iterator + off, dtype=Int32).align(16),
                                                            cute.make_layout((4,))))
                cute.arch.barrier(barrier_id=1, number_of_threads=512)   # alpha_s visible
                if j >= 1:
                    # O^T tile cb, lanes of quadrant qd: every column q scaled by alpha_s[q]
                    for ch in cutlass.range_constexpr(NCH):
                        tOc = cute.make_tensor(tm_ptr + (obase + ch * 16), s_l)
                        cute.copy(ld_tiled, ld_thr.partition_S(tOc), rO)
                        cute.arch.fence_view_async_tmem_load()
                        for i in cutlass.range_constexpr(16):
                            rO[i] = rO[i] * alpha_s[ch * 16 + i]
                        cute.copy(st_tiled, rO, st_thr.partition_D(tOc))
                    cute.arch.fence_view_async_tmem_store()
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.inline_ptx(FENCE_BEFORE)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(p_full)
                if warp == 0:                                  # PV(j) once every warp's P(j) / O rescale is done
                    cute.arch.mbarrier_wait(p_full, j % 2)
                    cute.arch.inline_ptx(FENCE_AFTER)
                    vdesc = (tmem_base[1] - Int32(LBO_K)) + par * (KBUF // 16)
                    pdesc = tmem_base[3]
                    tmem = tmem_base[0]
                    acc0 = Int32(1) if j > 0 else Int32(0)
                    with cute.arch.elect_one():
                        nks = (self.valid(nent, j) + 31) // 32         # K chunks holding valid keys (>= 1)
                        for tt in cutlass.range_constexpr(4):
                            for ks in cutlass.range_constexpr(TOK // 32):
                                if ks < nks:
                                    umma(tmem + (self.o_base + tt * self.NQ),
                                         vdesc + (tt * BLOCK_BYTES + ks * 4096) // 16, pdesc + (ks * 32) // 16,
                                         acc0 if ks == 0 else Int32(1), self.id_pv)
                        tcgen05.commit(empty + par)
                        tcgen05.commit(o_done)
                if cutlass.const_expr(IKET):
                    _iket.range_pop()

            # ---- epilogue: wait for the last PV, write the CTA's partial and statistics
            if cutlass.const_expr(IKET):
                _iket.range_push("sm_epi")
            if nsub > 0:
                cute.arch.mbarrier_wait(o_done, (nsub - 1) % 2)
            red2[qq * 8 + slot] = l_run
            pbase = (b * self.kb + c) * self.Q
            d = cb * 128 + (t % 128)
            for ch in cutlass.range_constexpr(NCH):
                if nsub > 0:
                    tOc = cute.make_tensor(tm_ptr + (obase + ch * 16), s_l)
                    cute.copy(ld_tiled, ld_thr.partition_S(tOc), rO)
                    cute.arch.fence_view_async_tmem_load()
                else:
                    rO.fill(0.0)
                for i in cutlass.range_constexpr(16):
                    if cutlass.const_expr(ch * 16 + i < self.Q):
                        if cutlass.const_expr(PART_BF16):
                            partial[(pbase + ch * 16 + i) * 512 + d] = rO[i].to(cutlass.BFloat16)
                        else:
                            partial[(pbase + ch * 16 + i) * 512 + d] = rO[i]
            cute.arch.barrier(barrier_id=1, number_of_threads=512)
            if (slot == 0) & okq:
                ps = cute.make_rmem_tensor((8,), Float32)
                cute.autovec_copy(cute.make_tensor((red2.iterator + qq * 8).align(16), cute.make_layout((8,))), ps)
                tot = Float32(0.0)
                for i in cutlass.range_constexpr(8):
                    tot = tot + ps[i]
                if cutlass.const_expr(SM_DIET):
                    # raw logit max -> natural-log domain; an all-masked query keeps NEG_BIG (the merge drops it)
                    mst = m_run * Float32(self.c2 / LOG2E)
                    stats[(pbase + qq) * 2] = mst if m_run > Float32(-1.0e30) else Float32(NEG_BIG)
                else:
                    stats[(pbase + qq) * 2] = m_run * Float32(1.0 / LOG2E)
                stats[(pbase + qq) * 2 + 1] = tot
            if cutlass.const_expr(IKET):
                _iket.range_pop()
        cute.arch.barrier()                                        # every partial / stats store of this CTA issued
        if warp == self.mmaw:
            tm_ptr2 = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_base.iterator)
            cute.arch.dealloc_tmem(tm_ptr2, self.tmem_cols)
        # ================================================================ fused merge
        # ---- request barrier, epoch form: cnt[b] only grows (by K_b per call); this call's target is the next
        # multiple of K_b above the value read before this CTA's own arrival (at most K_b - 1 others can have arrived
        # by then, and every CTA of the previous call arrived before this grid launched). No re-arm, no second
        # atomic; red.release after the CTA barrier publishes the whole CTA's stores (release is cumulative).
        if cutlass.const_expr(IKET):
            _iket.range_push("mg_bar")
        if t == 0:
            caddr = (cnt.iterator + b).toint()
            entry = cute.arch.inline_ptx(LD_RELAXED, write_only_types=[Int32], read_only_args=[caddr])
            target = (entry // Int32(self.kb) + 1) * Int32(self.kb)
            cute.arch.inline_ptx("red.release.gpu.global.add.s32 [{$r0}], 1;", read_only_args=[caddr])
            seen = cute.arch.inline_ptx(LD_ACQUIRE, write_only_types=[Int32], read_only_args=[caddr])
            while seen < target:
                cute.arch.inline_ptx(NANOSLEEP)
                seen = cute.arch.inline_ptx(LD_ACQUIRE, write_only_types=[Int32], read_only_args=[caddr])
        cute.arch.barrier()
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mg_work")
        # ---- the request's statistics into shared memory (the K buffers are free): sst[(c * Q + q) * 2 + {0, 1}]
        sst = cute.make_tensor(cute.recast_ptr(rK.iterator, dtype=Float32), cute.make_layout((self.kb * self.Q * 2,)))
        for i in cutlass.range_constexpr((self.kb * self.Q * 2 + self.threads - 1) // self.threads):
            e = t + i * self.threads
            if e < self.kb * self.Q * 2:
                sst[e] = stats[b * (self.kb * self.Q * 2) + e]
        cute.arch.barrier()
        # ---- this CTA's share of the request's Q x 128 float4 outputs
        UN = self.Q * 128
        u0 = (c * UN) // self.kb
        u1 = ((c + 1) * UN) // self.kb
        G8 = MERGE_G
        for u in cutlass.range(u0 + t, u1, self.threads, unroll=1):
            q = u // 128
            d4 = u - q * 128
            mx = Float32(NEG_BIG)
            for c2 in cutlass.range_constexpr(self.kb):
                v = sst[(c2 * self.Q + q) * 2]
                mx = v if v > mx else mx
            den = Float32(0.0)
            acc = cute.make_rmem_tensor((4,), Float32)
            acc.fill(0.0)
            for g0 in cutlass.range_constexpr(0, self.kb, G8):
                pvs = []
                for c2 in cutlass.range_constexpr(g0, min(g0 + G8, self.kb)):
                    if cutlass.const_expr(PART_BF16):
                        pv = cute.make_rmem_tensor((4,), cutlass.BFloat16)
                        ps = cute.make_tensor((partial.iterator + (((b * self.kb + c2) * self.Q + q) * 512
                                                                     + d4 * 4)).align(8), cute.make_layout((4,)))
                    else:
                        pv = cute.make_rmem_tensor((4,), Float32)
                        ps = cute.make_tensor((partial.iterator + (((b * self.kb + c2) * self.Q + q) * 512
                                                                     + d4 * 4)).align(16), cute.make_layout((4,)))
                    cute.autovec_copy(ps, pv)
                    pvs.append(pv)
                for c2 in cutlass.range_constexpr(g0, min(g0 + G8, self.kb)):
                    mv = sst[(c2 * self.Q + q) * 2]
                    w = cute.math.exp(mv - mx)
                    w = w if mv > Float32(-1.0e38) else Float32(0.0)
                    den = den + w * sst[(c2 * self.Q + q) * 2 + 1]
                    for i in cutlass.range_constexpr(4):
                        acc[i] = acc[i] + w * pvs[c2 - g0][i].to(Float32)
            inv = Float32(1.0) / den
            o4 = cute.make_rmem_tensor((4,), cutlass.BFloat16)
            for i in cutlass.range_constexpr(4):
                o4[i] = (acc[i] * inv).to(cutlass.BFloat16)
            cute.autovec_copy(o4, cute.make_tensor((out.iterator + ((b * self.Q + q) * 512 + d4 * 4)).align(8),
                                                   cute.make_layout((4,))))
        if cutlass.const_expr(IKET):
            _iket.range_pop()
