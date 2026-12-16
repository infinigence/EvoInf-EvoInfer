"""Request-level sparse MLA over the union of a request's rows' selections (tcgen05 FP8 UMMA, TMA gather4, TMEM).

    compp BF16 [M, 8, 512] = softmax_j(scale <q8[m, h], kv8[sel[m, j]]>) . kv8[sel[m, j], :512]
"""
from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float8E4M3FN, Float16, Float32, Int32, Int64, Uint32, Uint64
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass._mlir.dialects import cute as _cir
from cutlass._mlir.dialects import cute_nvgpu as _nv

from .common import WARP

TOPK = 2048
T = 128                        # union entries per tile
STG = 2                        # KV stages
LAT, RB, ROW = 512, 64, 576
NEG = -3.0e38
LOG2E = 1.4426950408889634
TAU = 4.0                      # rescale O^T only when a logit exceeds its reference by more than TAU (log2 units)
BETA = 4.0
MREF0 = -1.0e30                # initial references (finite: 2^(NEG - MREF0) = 0 for masked logits)
HT = 4096                      # hash table entries (aliased on KV stage 1, dead once the list is built)
HT_BITS = 12
PROBES = 32
LAT_STAGE = 128 * LAT          # 65536 bytes: 4 blocks of [128 rows x 128 B]
ROPE_STAGE = 128 * RB          # 8192 bytes
H1 = 0x9E3779B1                # bucket hash multiplier
H2 = 0x85EBCA77                # table hash multiplier
PF_ROW = "{ .reg .u64 g; cvta.to.global.u64 g, {$r0}; cp.async.bulk.prefetch.L2.global [g], 576; }"
LD_V2_GPU = "ld.relaxed.gpu.global.v2.b32 {{$w0}, {$w1}}, [{$r0}];"


IKET = False
import os as _os  # noqa: E402
SPLIT = int(_os.environ.get("ATTN_UNION_SPLIT", "1"))  # the softmax split over two warpgroups (n >= 2)


@cute.jit
def _push(name: cutlass.Constexpr[str]):
    if cutlass.const_expr(IKET):
        cute.experimental.iket.range_push(name)


@cute.jit
def _pop():
    if cutlass.const_expr(IKET):
        cute.experimental.iket.range_pop()


@cute.jit
def _pushf(name: cutlass.Constexpr[str]):
    if cutlass.const_expr(IKET == 2):
        cute.experimental.iket.range_push(name)


@cute.jit
def _popf():
    if cutlass.const_expr(IKET == 2):
        cute.experimental.iket.range_pop()


@cute.jit
def _push3(name: cutlass.Constexpr[str]):
    if cutlass.const_expr(IKET == 3):
        cute.experimental.iket.range_push(name)


@cute.jit
def _pop3():
    if cutlass.const_expr(IKET == 3):
        cute.experimental.iket.range_pop()


G4 = ("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
      "[{$r0}], [{$r1}, {{$r2}, {$r3}, {$r4}, {$r5}, {$r6}}], [{$r7}];")


@cute.jit
def tma_desc_addr(atom: cute.CopyAtom) -> Int64:
    """Generic address of a TMA atom's descriptor (a kernel parameter), for hand-written TMA instructions."""
    ty = _cir.PtrType.get(_nv.TmaDescriptorTiledType.get(), _cir.AddressSpace.generic, 64)
    return _nv.get_tma_desc_addr(ty, _nv.atom_make_exec_tma(atom._trait.value)).toint()


@cute.jit
def gather4(dst: Int32, desc: Int64, col: Int32, r0: Int32, r1: Int32, r2: Int32, r3: Int32, mbar: Int32):
    """Rows r0..r3 x one box of the descriptor's 2-D tensor (starting at column col) into dst (4 box rows)."""
    cute.arch.inline_ptx(G4, read_only_args=[dst, desc, col, r0, r1, r2, r3, mbar])


BAR_OR = ("{ .reg .pred p, q; setp.ne.s32 p, {$r0}, 0; barrier.cta.red.or.pred q, {$r1}, {$r2}, p; "
          "selp.s32 {$w0}, 1, 0, q; }")


@cute.jit
def bar_or(v: Int32, bid: cutlass.Constexpr[int], nthr: cutlass.Constexpr[int]) -> Int32:
    """Named barrier bid over nthr threads that also ORs v != 0 over them (every thread gets the result)."""
    return cute.arch.inline_ptx(BAR_OR, write_only_types=[Int32], read_only_args=[v, Int32(bid), Int32(nthr)])


@cute.jit
def warp_incl(v: Int32, lane: Int32) -> Int32:
    x = v
    for k in cutlass.range_constexpr(5):
        y = cute.arch.shuffle_sync_up(x, offset=1 << k, mask=-1, mask_and_clamp=0)
        if lane >= (1 << k):
            x = x + y
    return x


class MlaUnion:
    # warps 0-3 gather (cp.async), 4-7 softmax group 0 (TMEM lanes 0..127), 8 logits MMA, 9 values MMA, 10-13 softmax
    # group 1 (n >= 2: the query rows split between the groups, each its own columns); warps 0-7 build, all combine
    BT = 256                   # build threads
    SW0 = 4                    # first softmax warp
    MW = 8                     # MMA warp

    def __init__(self, n: int, C: int, softmax_scale: float, diag: int = 0, pf: bool = True, q_late: bool = False):
        assert 1 <= n <= 5 and 1 <= C <= 16
        # q_late: the query is the predecessor's output (the w_kc GEMM in the finish launch): its TMA after the wait
        self.q_late = bool(q_late)
        # DIAGNOSTIC bitmask (wrong output): 1 no gather copies, 2 no softmax math, 4 no cross-CTA arrival wait,
        # 8 no partial stores, 16 one logits MMA per tile, 32 one values block per tile, 64 build only,
        # 128 build + combine (no tiles), 256 no build (no tiles)
        self.diag = diag
        self.pf = pf                             # L2 prefetch of every new union row at insert time
        self.n, self.NQ, self.C = n, 8 * n, C
        # softmax groups: group g owns query rows [RG[g], RG[g + 1]) (columns 8 RG[g] ..)
        self.NSG = 2 if (n >= 2 and SPLIT) else 1
        self.RG = (0, (n + 1) // 2, n) if self.NSG == 2 else (0, n)
        self.THREADS = 320 + 128 * (self.NSG - 1)
        self.c2 = float(softmax_scale) * LOG2E
        self.cap = n * TOPK                      # list entries one CTA may need (every entry of the request)
        self.OS = 2 * self.NQ                    # TMEM: S^T x 2 at columns [0, 2 NQ), O^T x 4 dim blocks after
        self.PER = TOPK // (4 * self.BT)         # 4-entry vectors per row per build thread
        self.WSTG = n * self.PER * 4 * WARP      # staged inserts per build warp (worst case: all in the bucket)
        cols = 6 * self.NQ
        self.tmem_cols = 32
        while self.tmem_cols < cols:
            self.tmem_cols *= 2

    @cute.jit
    def __call__(self, q8: cute.Tensor, kv8: cute.Tensor, sel: cute.Tensor, compp: cute.Tensor, ulist: cute.Tensor,
                 part: cute.Tensor, stat: cute.Tensor, ctr: cute.Tensor, B: Int32, stream):
        F8 = Float8E4M3FN
        K = cute.nvgpu.OperandMajorMode.K
        MN = cute.nvgpu.OperandMajorMode.MN
        NQ = self.NQ
        ms = sm100_utils.make_trivial_tiled_mma(F8, K, K, Float32, tcgen05.CtaGroup.ONE, (128, NQ))
        mo = sm100_utils.make_trivial_tiled_mma(F8, MN, K, Float32, tcgen05.CtaGroup.ONE, (128, NQ))
        sKVl = sm100_utils.make_smem_layout_a(ms, (128, NQ, LAT), F8, STG)
        sKVr = sm100_utils.make_smem_layout_a(ms, (128, NQ, RB), F8, STG)
        sQl = sm100_utils.make_smem_layout_b(ms, (128, NQ, LAT), F8, 1)
        sQr = sm100_utils.make_smem_layout_b(ms, (128, NQ, RB), F8, 1)
        sPl = sm100_utils.make_smem_layout_b(mo, (128, NQ, T), F8, 2)
        vA = sm100_utils.make_smem_layout_a(mo, (128, NQ, T), F8, 1)
        m8 = q8.shape[0] // ROW
        mQl = cute.make_tensor(q8.iterator, cute.make_layout((m8, LAT), stride=(ROW, 1)))
        mQr = cute.make_tensor(q8.iterator + LAT, cute.make_layout((m8, RB), stride=(ROW, 1)))
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tq_l, tqt_l = cute.nvgpu.make_tiled_tma_atom_B(op, mQl, cute.select(sQl, mode=[0, 1, 2]), (128, NQ, LAT), ms)
        tq_r, tqt_r = cute.nvgpu.make_tiled_tma_atom_B(op, mQr, cute.select(sQr, mode=[0, 1, 2]), (128, NQ, RB), ms)
        nsl = kv8.shape[0] // ROW
        gkv = cute.make_tensor(kv8.iterator, cute.make_layout((ROW, nsl), stride=(1, ROW)))
        gkr = cute.make_tensor(kv8.iterator + LAT, cute.make_layout((RB, nsl), stride=(1, ROW)))
        lay_l = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 1), stride=(1, 128)))
        lay_r = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((64, 1), stride=(1, 64)))
        g_l, _ = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), gkv, lay_l, (128, 1))
        g_r, _ = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), gkr, lay_r, (64, 1))
        self.kernel(kv8, sel, compp, ulist, part, stat, ctr, ms, mo, sKVl, sKVr, sQl, sQr, sPl, vA, tq_l, tqt_l, tq_r,
                    tqt_r, g_l, g_r).launch(grid=[B * self.C, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, kv8: cute.Tensor, sel: cute.Tensor, compp: cute.Tensor, ulist: cute.Tensor, part: cute.Tensor,
               stat: cute.Tensor, ctr: cute.Tensor, ms: cute.TiledMma, mo: cute.TiledMma, sKVl: cute.ComposedLayout,
               sKVr: cute.ComposedLayout, sQl: cute.ComposedLayout, sQr: cute.ComposedLayout,
               sPl: cute.ComposedLayout, vA: cute.ComposedLayout, tq_l: cute.CopyAtom, tqt_l: cute.Tensor,
               tq_r: cute.CopyAtom, tqt_r: cute.Tensor, g_l: cute.CopyAtom, g_r: cute.CopyAtom):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        n, NQ, C, NT, BT, PER = self.n, self.NQ, self.C, self.THREADS, self.BT, self.PER
        b = bid // C
        kc = bid - b * C
        cap = self.cap
        lbase = Int64(bid) * Int64(cap)

        @cute.struct
        class SharedStorage:
            kvfull: cute.struct.MemRange[cutlass.Int64, STG]
            kvfree: cute.struct.MemRange[cutlass.Int64, STG]
            sfull: cute.struct.MemRange[cutlass.Int64, 2]
            sfree: cute.struct.MemRange[cutlass.Int64, 2]
            pfull: cute.struct.MemRange[cutlass.Int64, 2]
            vdone: cute.struct.MemRange[cutlass.Int64, 1]
            odone: cute.struct.MemRange[cutlass.Int64, 1]
            qfull: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_hold: Int32
            cnt: cute.struct.Align[cute.struct.MemRange[Int32, 16], 16]
            wsum: cute.struct.Align[cute.struct.MemRange[Int32, 8], 16]
            red: cute.struct.Align[cute.struct.MemRange[Float32, NQ * 4], 16]
            mrs: cute.struct.Align[cute.struct.MemRange[Float32, NQ], 16]
            alph: cute.struct.Align[cute.struct.MemRange[Float32, NQ], 16]
            lsum: cute.struct.Align[cute.struct.MemRange[Float32, NQ * 4], 16]
            kvl: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, STG * LAT_STAGE], 1024]
            kvr: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, STG * ROPE_STAGE], 1024]
            ql: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, NQ * LAT], 1024]
            qr: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, NQ * RB], 1024]
            p: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, 2 * NQ * T], 1024]

        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        kvfull = st.kvfull.data_ptr()
        kvfree = st.kvfree.data_ptr()
        sfull = st.sfull.data_ptr()
        sfree = st.sfree.data_ptr()
        pfull = st.pfull.data_ptr()
        vdone = st.vdone.data_ptr()
        odone = st.odone.data_ptr()
        qfull = st.qfull.data_ptr()
        cnt = st.cnt.get_tensor(cute.make_layout((16,)))
        wsum = st.wsum.get_tensor(cute.make_layout((8,)))
        red = st.red.get_tensor(cute.make_layout((NQ * 4,)))
        mrs = st.mrs.get_tensor(cute.make_layout((NQ,)))
        alph = st.alph.get_tensor(cute.make_layout((NQ,)))
        lsum = st.lsum.get_tensor(cute.make_layout((NQ * 4,)))
        tKVl = st.kvl.get_tensor(sKVl.outer, swizzle=sKVl.inner)
        tKVr = st.kvr.get_tensor(sKVr.outer, swizzle=sKVr.inner)
        tQl = st.ql.get_tensor(sQl.outer, swizzle=sQl.inner)
        tQr = st.qr.get_tensor(sQr.outer, swizzle=sQr.inner)
        tP = st.p.get_tensor(sPl.outer, swizzle=sPl.inner)
        pbytes = st.p.get_tensor(cute.make_layout((2 * NQ * T,)))             # P^T stages as raw bytes
        # build-time aliases: the hash table (keys | masks) in KV latent stage 1, the staged inserts in stage 0
        hk = cute.make_tensor(cute.recast_ptr(st.kvl.data_ptr() + LAT_STAGE, dtype=Int32), cute.make_layout((HT,)))
        hm = cute.make_tensor(cute.recast_ptr(st.kvl.data_ptr() + (LAT_STAGE + 4 * HT), dtype=Int32),
                              cute.make_layout((HT,)))
        stage_ins = cute.make_tensor(cute.recast_ptr(st.kvl.data_ptr(), dtype=Int32),
                                     cute.make_layout((8 * self.WSTG,)))
        # stats of the request's C CTAs for the combine (KV stage 0, dead by then)
        sst = cute.make_tensor(cute.recast_ptr(st.kvl.data_ptr(), dtype=Float32), cute.make_layout((C * NQ * 2,)))

        if tid == 0:
            for s in cutlass.range_constexpr(STG):
                cute.arch.mbarrier_init(kvfull + s, 128)        # one arrival per gather thread (+ the TMA bytes)
                cute.arch.mbarrier_init(kvfree + s, 1)
            for s in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(sfull + s, 1)
                cute.arch.mbarrier_init(sfree + s, 4 * self.NSG)
                cute.arch.mbarrier_init(pfull + s, 4 * self.NSG)
            cute.arch.mbarrier_init(vdone, 1)
            cute.arch.mbarrier_init(odone, 1)
            cute.arch.mbarrier_init(qfull, 1)
            cnt[0] = 0
            cnt[1] = 0
            cute.arch.mbarrier_init_fence()
        if warp == self.MW:
            cute.arch.alloc_tmem(Int32(self.tmem_cols), st.tmem_hold)
            cute.arch.relinquish_tmem_alloc_permit()
        for i in cutlass.range(tid, HT, NT):
            hk[i] = Int32(-1)
            hm[i] = Int32(0)
        cute.arch.barrier()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_hold)
        if cutlass.const_expr(self.q_late):
            _push("u_wait")
            cute.arch.griddepcontrol_wait()              # the selection and the query are the predecessor's output
            cute.arch.griddepcontrol_launch_dependents()
            _pop()
        if warp == self.MW:
            # the query (else written >= 3 grids back by the w_kc GEMM, before the PDL wait)
            thr_s = ms.get_slice(0)
            gQl = cute.local_tile(tqt_l, (NQ, LAT), (None, None))
            gQr = cute.local_tile(tqt_r, (NQ, RB), (None, None))
            tQsl, tQgl = cpasync.tma_partition(tq_l, 0, cute.make_layout(1), cute.group_modes(tQl, 0, 3),
                                               cute.group_modes(thr_s.partition_B(gQl), 0, 3))
            tQsr, tQgr = cpasync.tma_partition(tq_r, 0, cute.make_layout(1), cute.group_modes(tQr, 0, 3),
                                               cute.group_modes(thr_s.partition_B(gQr), 0, 3))
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(qfull, NQ * ROW)
            cute.copy(tq_l, tQgl[None, b, 0], tQsl[None, 0], tma_bar_ptr=qfull)
            cute.copy(tq_r, tQgr[None, b, 0], tQsr[None, 0], tma_bar_ptr=qfull)
        if cutlass.const_expr(not self.q_late):
            _push("u_wait")
            cute.arch.griddepcontrol_wait()              # the selection is the predecessor's output
            cute.arch.griddepcontrol_launch_dependents()
            _pop()
        _push("u_build")

        # ---------------- build: the request's selections -> this bucket's (slot, rows) list
        if warp < 8 and cutlass.const_expr(not (self.diag & 256)):
            _pushf("u_load")
            vals = []
            for r in cutlass.range_constexpr(n):
                for i in cutlass.range_constexpr(PER):
                    v = cute.make_rmem_tensor((4,), Int32)
                    cute.autovec_copy(cute.make_tensor(
                        (sel.iterator + ((b * n + r) * TOPK + (i * BT + tid) * 4)).align(16), cute.make_layout((4,))), v)
                    vals.append(v)
            _popf()
            _pushf("u_ins")
            # this thread's entries of the bucket, staged densely per warp as slot << 3 | row, then inserted 32 at a
            # time (one atomic round per 32 entries instead of one per entry position)
            mine = Int32(0)
            for r in cutlass.range_constexpr(n):
                for i in cutlass.range_constexpr(PER):
                    for e in cutlass.range_constexpr(4):
                        sv = vals[r * PER + i][e]
                        if self.in_bucket(sv, kc):
                            mine = mine + 1
            incl = warp_incl(mine, lane)
            wtot = cute.arch.shuffle_sync(incl, WARP - 1)
            o = warp * self.WSTG + incl - mine
            for r in cutlass.range_constexpr(n):
                for i in cutlass.range_constexpr(PER):
                    for e in cutlass.range_constexpr(4):
                        sv = vals[r * PER + i][e]
                        if self.in_bucket(sv, kc):
                            stage_ins[o] = (sv << 3) | r
                            o = o + 1
            cute.arch.sync_warp()
            for idx in cutlass.range(lane, wtot, WARP):
                ev = stage_ins[warp * self.WSTG + idx]
                self.insert(ev >> 3, ev & 7, hk, hm, cnt, ulist, lbase, kv8.iterator.toint())
            _popf()
        cute.arch.barrier()
        _pushf("u_cmp")
        EPT = HT // BT
        U = Int32(0)
        if warp < 8:
            c0 = Int32(0)
            for i in cutlass.range_constexpr(EPT):
                if hk[tid * EPT + i] >= 0:
                    c0 = c0 + 1
            incl2 = warp_incl(c0, lane)
            if lane == WARP - 1:
                wsum[warp] = incl2
            cute.arch.barrier(barrier_id=2, number_of_threads=BT)
            woff = Int32(0)
            for w in cutlass.range_constexpr(BT // WARP):
                x = wsum[w]
                if w < warp:
                    woff = woff + x
            off = woff + incl2 - c0
            for i in cutlass.range_constexpr(EPT):
                key = hk[tid * EPT + i]
                if key >= 0:
                    ulist[lbase + off] = (Int64(hm[tid * EPT + i]) << 32) | Int64(key)
                    off = off + 1
        cute.arch.barrier()                              # list written; the hash table region is free again
        for w in cutlass.range_constexpr(BT // WARP):
            U = U + wsum[w]
        nov = cnt[1]
        ntot = U + nov
        ntiles = (ntot + T - 1) // T
        if cutlass.const_expr(self.diag & (64 | 128 | 256)):
            ntiles = Int32(0)
        _popf()
        _pop()

        _push("u_loop")
        if warp < self.SW0:
            self.producer(ntiles, ntot, U, lane, warp, ulist, lbase, st.kvl.data_ptr(), st.kvr.data_ptr(), kvfull,
                          kvfree, g_l, g_r)
        elif warp == self.MW:
            self.mma(ntiles, ms, mo, tKVl, tKVr, tQl, tQr, tP, vA, st.kvl.data_ptr(), tmem_ptr, kvfull, kvfree, sfull,
                     sfree, pfull, vdone, odone, qfull, 0)
        elif warp == self.MW + 1:
            self.mma(ntiles, ms, mo, tKVl, tKVr, tQl, tQr, tP, vA, st.kvl.data_ptr(), tmem_ptr, kvfull, kvfree, sfull,
                     sfree, pfull, vdone, odone, qfull, 1)
        else:
            # softmax group g (warps 4-7: g = 0, warps 10-13: g = 1); thread = TMEM lane 32 (warp % 4) + lane
            t = (warp % 4) * WARP + lane
            for g in cutlass.range_constexpr(self.NSG):
                if (warp > self.MW) == (g == 1):
                    self.softmax(g, ntiles, ntot, U, t, lane, warp % 4, ms, tmem_ptr, ulist, lbase, red, mrs, alph,
                                 lsum, pbytes, part, stat, bid, sfull, sfree, pfull, vdone, odone)
        _pop()
        cute.arch.barrier()

        # ---------------- combine: all C CTAs of the request have written their partials
        _push("u_arr")
        if tid == 0 and cutlass.const_expr(not (self.diag & (4 | 64 | 256))):
            cute.arch.atomic_add(ctr.iterator + b, Int32(1), sem="release", scope="gpu")
            seen = cute.arch.load(ctr.iterator + b, Int32, sem="acquire", scope="gpu")
            while seen < C:
                seen = cute.arch.load(ctr.iterator + b, Int32, sem="acquire", scope="gpu")
        cute.arch.barrier()
        _pop()
        _push("u_comb")
        sbase = b * C * NQ * 2
        for i in cutlass.range(tid, C * NQ * 2, NT):
            sst[i] = cute.arch.load(stat.iterator + (sbase + i), Float32, sem="relaxed", scope="gpu")
        cute.arch.barrier()
        NO4 = NQ * (LAT // 4)
        o0 = (kc * NO4) // C
        o1 = ((kc + 1) * NO4) // C
        zero = Float32(0.0)
        if cutlass.const_expr(self.diag & (64 | 256)):
            o1 = o0
        for oo in cutlass.range(o0 + tid, o1, NT):
            q = oo // (LAT // 4)
            d = (oo - q * (LAT // 4)) * 4
            mx = Float32(NEG)
            for c in cutlass.range_constexpr(C):
                if sst[(c * NQ + q) * 2 + 1] > zero:
                    mx = cute.arch.fmax(mx, sst[(c * NQ + q) * 2])
            vs = []
            for c in cutlass.range_constexpr(C):
                vs.append(cute.arch.inline_ptx(
                    LD_V2_GPU, write_only_types=[Int32, Int32],
                    read_only_args=[(part.iterator + ((Int64(b * C + c) * NQ + q) * LAT + d)).toint()]))
            tot = Float32(0.0)
            a0 = Float32(0.0)
            a1 = Float32(0.0)
            a2 = Float32(0.0)
            a3 = Float32(0.0)
            for c in cutlass.range_constexpr(C):
                lc = sst[(c * NQ + q) * 2 + 1]
                alive = lc > zero
                wgt = (lc * cute.math.exp2(sst[(c * NQ + q) * 2] - mx)) if alive else zero
                tot = tot + wgt
                w0, w1 = vs[c]
                h4 = cute.make_rmem_tensor((2,), Int32)
                h4[0] = w0
                h4[1] = w1
                hv = cute.make_tensor(cute.recast_ptr(h4.iterator, dtype=Float16), cute.make_layout((4,)))
                a0 = a0 + wgt * hv[0].to(Float32)
                a1 = a1 + wgt * hv[1].to(Float32)
                a2 = a2 + wgt * hv[2].to(Float32)
                a3 = a3 + wgt * hv[3].to(Float32)
            inv = Float32(1.0) / tot
            ov = cute.make_rmem_tensor((4,), BFloat16)
            ov[0] = (a0 * inv).to(BFloat16)
            ov[1] = (a1 * inv).to(BFloat16)
            ov[2] = (a2 * inv).to(BFloat16)
            ov[3] = (a3 * inv).to(BFloat16)
            cute.autovec_copy(ov, cute.make_tensor((compp.iterator + ((b * NQ + q) * LAT + d)).align(8),
                                                   cute.make_layout((4,))))
        cute.arch.barrier()
        _pop()
        if tid == 0:
            dep = cute.arch.atomic_add(ctr.iterator + (128 + b), Int32(1), sem="relaxed", scope="gpu")
            if dep == C - 1:                            # every CTA of the request is past the arrival wait
                cute.arch.store(ctr.iterator + b, Int32(0), sem="relaxed", scope="gpu")
                cute.arch.store(ctr.iterator + (128 + b), Int32(0), sem="relaxed", scope="gpu")
        if warp == self.MW:
            cute.arch.dealloc_tmem(tmem_ptr, Int32(self.tmem_cols))

    @cute.jit
    def in_bucket(self, s: Int32, kc: Int32):
        """Slot s (>= 0) belongs to this CTA's bucket of the request's union."""
        hu = s.to(Uint32) * Uint32(H1)
        return (s >= 0) & (((hu.to(Uint64) * Uint64(self.C)) >> Uint64(32)).to(Int32) == kc)

    @cute.jit
    def insert(self, s: Int32, r: Int32, hk: cute.Tensor, hm: cute.Tensor, cnt: cute.Tensor, ulist: cute.Tensor,
               lbase: Int64, kvg: Int64):
        """Slot s selected by row r into the shared table (linear probing); after PROBES full entries its own
        single-row entry goes to the far end of the CTA's list. The thread that creates a slot's entry starts the
        L2 prefetch of its KV row (the gather loop then hits L2)."""
        idx = ((s.to(Uint32) * Uint32(H2)) >> Uint32(32 - HT_BITS)).to(Int32)
        go = Int32(1)
        pr = Int32(0)
        while go != 0:
            old = cute.arch.atomic_cas(hk.iterator + idx, cmp=Int32(-1), val=s, sem="relaxed", scope="cta")
            if (old == Int32(-1)) | (old == s):
                cute.arch.atomic_or(hm.iterator + idx, Int32(1) << r, sem="relaxed", scope="cta")
                go = Int32(0)
                if cutlass.const_expr(self.pf):
                    if old == Int32(-1):
                        cute.arch.inline_ptx(PF_ROW, read_only_args=[kvg + Int64(s) * Int64(ROW)])
            else:
                idx = (idx + 1) & (HT - 1)
                pr = pr + 1
                if pr >= PROBES:
                    o = cute.arch.atomic_add(cnt.iterator + 1, Int32(1), sem="relaxed", scope="cta")
                    ulist[lbase + (self.cap - 1 - o)] = (Int64(1) << (Int64(r) + 32)) | Int64(s)
                    go = Int32(0)

    @cute.jit
    def entry(self, e: Int32, ntot: Int32, U: Int32, ulist: cute.Tensor, lbase: Int64) -> Int64:
        """List entry e of the CTA (table entries first, then the overflow entries from the far end); 0 past the end."""
        v = Int64(0)
        if e < ntot:
            v = ulist[lbase + (e if e < U else (self.cap - 1 - (e - U)))]
        return v

    @cute.jit
    def producer(self, ntiles: Int32, ntot: Int32, U: Int32, lane: Int32, pw: Int32, ulist: cute.Tensor, lbase: Int64,
                 kvl: cute.Pointer, kvr: cute.Pointer, kvfull: cute.Pointer, kvfree: cute.Pointer, g_l: cute.CopyAtom,
                 g_r: cute.CopyAtom):
        """Per tile, TMA tile::gather4 of the tile's KV rows straight into the 128B- (latent) / 64B-swizzled (rope)
        K-major stage: lane l of gather warp pw takes the 4-row group 8 pw + (l >> 2) and its latent box l & 3 (128
        bytes), plus the rope box when l & 3 == 0 -- 160 TMA instructions per tile, spread over the 128 threads (one
        issuing warp is issue-bound). Thread (0, 0) arms the stage's transaction bytes with its arrival."""
        kvl_a = kvl.toint()
        kvr_a = kvr.toint()
        dl = tma_desc_addr(g_l)
        dr = tma_desc_addr(g_r)
        gr = pw * 8 + (lane >> 2)
        cb = lane & 3
        nxt = cute.make_rmem_tensor((4,), Int64)
        for g in cutlass.range_constexpr(4):
            nxt[g] = self.entry(4 * gr + g, ntot, U, ulist, lbase)
        for j in cutlass.range(ntiles):
            stg = j % STG
            sl = cute.make_rmem_tensor((4,), Int32)
            for g in cutlass.range_constexpr(4):
                sl[g] = (nxt[g] & Int64(0xFFFFFFFF)).to(Int32)
            for g in cutlass.range_constexpr(4):        # the next tile's entries (L2) while this stage frees up
                nxt[g] = self.entry((j + 1) * T + 4 * gr + g, ntot, U, ulist, lbase)
            _pushf("p_free")
            _push3("p_free")
            cute.arch.mbarrier_wait(kvfree + stg, ((j // STG) & 1) ^ 1)
            _pop3()
            _popf()
            if cutlass.const_expr(self.diag & 1):
                cute.arch.mbarrier_arrive(kvfull + stg)
            else:
                if (lane == 0) & (pw == 0):
                    cute.arch.mbarrier_arrive_and_expect_tx(kvfull + stg, T * ROW)
                else:
                    cute.arch.mbarrier_arrive(kvfull + stg)
                mb = (kvfull + stg).toint()
                gather4(kvl_a + stg * LAT_STAGE + cb * (128 * 128) + gr * (4 * 128), dl, cb * 128, sl[0], sl[1], sl[2],
                        sl[3], mb)
                if cb == 0:
                    gather4(kvr_a + stg * ROPE_STAGE + gr * (4 * RB), dr, Int32(0), sl[0], sl[1], sl[2], sl[3], mb)

    @cute.jit
    def mma(self, ntiles: Int32, ms: cute.TiledMma, mo: cute.TiledMma, tKVl: cute.Tensor, tKVr: cute.Tensor,
            tQl: cute.Tensor, tQr: cute.Tensor, tP: cute.Tensor, vA: cute.ComposedLayout, kvl: cute.Pointer,
            tmem_ptr: cute.Pointer, kvfull: cute.Pointer, kvfree: cute.Pointer, sfull: cute.Pointer,
            sfree: cute.Pointer, pfull: cute.Pointer, vdone: cute.Pointer, odone: cute.Pointer, qfull: cute.Pointer,
            role: cutlass.Constexpr[int]):
        """role 0: the logits issuer (warp MW), role 1: the values issuer (warp MW + 1); separate warps so that the
        logits of tile j + 1 overlap the softmax of tile j while the values wait for its probabilities."""
        NQ = self.NQ
        acc_s = ms.get_slice(0).make_fragment_C(ms.partition_shape_C((128, NQ))).layout
        acc_o = mo.get_slice(0).make_fragment_C(mo.partition_shape_C((128, NQ))).layout
        tCrA_l = ms.make_fragment_A(tKVl)
        tCrA_r = ms.make_fragment_A(tKVr)
        tCrB_l = ms.make_fragment_B(tQl)
        tCrB_r = ms.make_fragment_B(tQr)
        tCrP = mo.make_fragment_B(tP)
        # V^T of dim block c: the latent stage memory at c * 16 KB read MN-major (stage stride 64 KB)
        vlay = cute.make_layout(((128, 32), 1, 4, STG), stride=((1, 128), 0, 4096, LAT_STAGE))
        tCrV = []
        for c in cutlass.range_constexpr(4):
            tV = cute.make_tensor(cute.recast_ptr(kvl + c * (128 * 128), swizzle_=vA.inner, dtype=Float8E4M3FN), vlay)
            tCrV.append(mo.make_fragment_A(tV))
        if cutlass.const_expr(role == 0):
            # logits issuer: S^T of tile j as soon as its rows landed and an S buffer is free
            cute.arch.mbarrier_wait(qfull, 0)
            for j in cutlass.range(ntiles):
                stg = j % STG
                sb = j % 2
                _pushf("m_kv")
                _push3("m_kv")
                cute.arch.mbarrier_wait(kvfull + stg, (j // STG) & 1)
                _pop3()
                _popf()
                _pushf("m_sfree")
                _push3("m_sfree")
                cute.arch.mbarrier_wait(sfree + sb, ((j // 2) & 1) ^ 1)
                _pop3()
                _popf()
                acc = cute.make_tensor(tmem_ptr + sb * NQ, acc_s)
                ms.set(tcgen05.Field.ACCUMULATE, False)
                for kk in cutlass.range_constexpr(LAT // 32 if not (self.diag & 16) else 1):
                    cute.gemm(ms, acc, tCrA_l[None, None, kk, stg], tCrB_l[None, None, kk, 0], acc)
                    ms.set(tcgen05.Field.ACCUMULATE, True)
                for kk in cutlass.range_constexpr(RB // 32 if not (self.diag & 16) else 0):
                    cute.gemm(ms, acc, tCrA_r[None, None, kk, stg], tCrB_r[None, None, kk, 0], acc)
                with cute.arch.elect_one():
                    tcgen05.commit(sfull + sb)
        else:
            # values issuer: O^T += V^T . P^T of tile j once its probabilities are in shared memory (frees its stage)
            for j in cutlass.range(ntiles):
                self.values(j, mo, tCrV, tCrP, acc_o, tmem_ptr, kvfree, pfull, vdone)
            with cute.arch.elect_one():
                tcgen05.commit(odone)                    # every MMA of the CTA is complete (the logits precede)

    @cute.jit
    def values(self, jj: Int32, mo: cute.TiledMma, tCrV, tCrP: cute.Tensor, acc_o: cute.Layout,
               tmem_ptr: cute.Pointer, kvfree: cute.Pointer, pfull: cute.Pointer, vdone: cute.Pointer):
        """O^T[c] += V^T[c] . P^T of tile jj, then release its KV stage (and signal the softmax)."""
        NQ = self.NQ
        stg = jj % STG
        pb = jj % 2
        _pushf("m_pfull")
        _push3("v_pfull")
        cute.arch.mbarrier_wait(pfull + pb, (jj // 2) & 1)
        _pop3()
        _popf()
        for c in cutlass.range_constexpr(4 if not (self.diag & 32) else 1):
            acc = cute.make_tensor(tmem_ptr + (self.OS + c * NQ), acc_o)
            for kk in cutlass.range_constexpr(T // 32):
                if cutlass.const_expr(kk == 0):
                    mo.set(tcgen05.Field.ACCUMULATE, jj > 0)
                else:
                    mo.set(tcgen05.Field.ACCUMULATE, True)
                cute.gemm(mo, acc, tCrV[c][None, None, kk, stg], tCrP[None, None, kk, pb], acc)
        with cute.arch.elect_one():
            tcgen05.commit(kvfree + stg)
            tcgen05.commit(vdone)

    @cute.jit
    def ld_logits(self, tmem_ptr: cute.Pointer, col: Int32, acc8: cute.Layout, ld8: cute.CopyAtom, t: Int32):
        """8 consecutive accumulator columns of TMEM lane t (this thread's slot), FP32."""
        a8 = cute.make_tensor(tmem_ptr + col, acc8)
        thr = tcgen05.make_tmem_copy(ld8, a8).get_slice(t)
        tR = cute.make_rmem_tensor(thr.partition_D(cute.make_identity_tensor(a8.shape)).shape, Float32)
        cute.copy(thr, thr.partition_S(a8), tR)
        cute.arch.fence_view_async_tmem_load()
        return tR

    @cute.jit
    def softmax(self, g: cutlass.Constexpr[int], ntiles: Int32, ntot: Int32, U: Int32, t: Int32, lane: Int32, wq: Int32,
                ms: cute.TiledMma, tmem_ptr: cute.Pointer, ulist: cute.Tensor, lbase: Int64, red: cute.Tensor,
                mrs: cute.Tensor, alph: cute.Tensor, lsum: cute.Tensor, pbytes: cute.Tensor, part: cute.Tensor,
                stat: cute.Tensor, bid: Int32, sfull: cute.Pointer, sfree: cute.Pointer, pfull: cute.Pointer,
                vdone: cute.Pointer, odone: cute.Pointer):
        """Thread t = slot t of each tile (TMEM lane t); softmax group g handles the query rows [RG[g], RG[g + 1])
        (columns q0 .. q1) with its own named barrier (1 + 2 g); wq = the warp's TMEM lane quarter. The per-column
        reference maxima only move when some logit exceeds its reference by more than TAU: a thread-local test + one
        OR barrier over the group per tile; only then the exact per-column tile maxima are exchanged (and O^T / the
        sums rescaled). References start at MREF0 (finite), masked logits are NEG, so P = 2^(x - mref) needs no
        branch."""
        NQ = self.NQ
        r0, r1 = self.RG[g], self.RG[g + 1]
        q0 = 8 * r0
        NG = 8 * (r1 - r0)                             # this group's columns q0 .. q0 + NG
        BAR = 1 + 2 * g
        m8 = sm100_utils.make_trivial_tiled_mma(Float8E4M3FN, cute.nvgpu.OperandMajorMode.K,
                                               cute.nvgpu.OperandMajorMode.K, Float32, tcgen05.CtaGroup.ONE, (128, 8))
        acc8 = m8.get_slice(0).make_fragment_C(m8.partition_shape_C((128, 8))).layout
        ld8 = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(8)), Float32)
        st8 = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(8)), Float32)
        c2 = Float32(self.c2)
        neg = Float32(NEG)
        zero = Float32(0.0)
        lacc = cute.make_rmem_tensor((NG,), Float32)
        mref = cute.make_rmem_tensor((NG,), Float32)
        for qq in cutlass.range_constexpr(NG):
            lacc[qq] = zero
            mref[qq] = Float32(MREF0)
        xs = cute.make_rmem_tensor((NG,), Float32)
        mk_next = self.entry(t, ntot, U, ulist, lbase)
        for j in cutlass.range(ntiles if not (self.diag & 2) else 0):
            sb = j % 2
            mk = (mk_next >> 32).to(Int32)
            mk_next = self.entry((j + 1) * T + t, ntot, U, ulist, lbase)
            _pushf("s_wait")
            _push3("s_wait")
            cute.arch.mbarrier_wait(sfull + sb, (j // 2) & 1)
            _pop3()
            _popf()
            _push3("s_tile")
            _pushf("s_ld")
            for r in cutlass.range_constexpr(r0, r1):
                a8 = cute.make_tensor(tmem_ptr + (sb * NQ + r * 8), acc8)
                thr = tcgen05.make_tmem_copy(ld8, a8).get_slice(t)
                tR = cute.make_rmem_tensor(thr.partition_D(cute.make_identity_tensor(a8.shape)).shape, Float32)
                cute.copy(thr, thr.partition_S(a8), tR)
                for i in cutlass.range_constexpr(8):
                    xs[(r - r0) * 8 + i] = tR[i]
            cute.arch.fence_view_async_tmem_load()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(sfree + sb)             # S (this group's columns) is in registers
            _popf()
            _pushf("s_chk")
            over = Int32(0)
            for r in cutlass.range_constexpr(r0, r1):
                ok = ((mk >> r) & 1) != 0
                for h in cutlass.range_constexpr(8):
                    qq = (r - r0) * 8 + h
                    x = Float32(cutlass.select_(ok, xs[qq] * c2, neg))
                    xs[qq] = x
                    if x > mref[qq] + Float32(TAU):
                        over = Int32(1)
            _popf()
            _pushf("s_or")
            anyo = bar_or(over, BAR, 128)
            _popf()
            if anyo != 0:
                _pushf("s_xchg")
                # some logit exceeds its reference by more than TAU: exact per-column tile maxima, new references;
                # thread t publishes column t's rescale factor (t in the group's columns)
                for qq in cutlass.range_constexpr(NG):
                    wm = cute.arch.warp_redux_sync(xs[qq], "fmax")
                    if lane == 0:
                        red[(q0 + qq) * 4 + wq] = wm
                cute.arch.barrier(barrier_id=BAR, number_of_threads=128)
                anyr = Int32(0)
                for qq in cutlass.range_constexpr(NG):
                    q = q0 + qq
                    r4 = cute.make_rmem_tensor((4,), Float32)
                    cute.autovec_copy(cute.make_tensor((red.iterator + q * 4).align(16), cute.make_layout((4,))), r4)
                    tm = cute.arch.fmax(cute.arch.fmax(r4[0], r4[1]), cute.arch.fmax(r4[2], r4[3]))
                    al = Float32(1.0)
                    if tm > mref[qq] + Float32(TAU):
                        al = cute.math.exp2(mref[qq] - tm)
                        if mref[qq] > Float32(MREF0 * 0.5):
                            anyr = Int32(1)
                        mref[qq] = tm
                    lacc[qq] = lacc[qq] * al
                    if t == q:
                        alph[q] = al
                cute.arch.barrier(barrier_id=BAR, number_of_threads=128)    # red / alph published
                if anyr != 0:
                    if j > 0:
                        # O^T holds tiles < j: wait for tile j - 1's values, rescale the changed columns in TMEM
                        cute.arch.mbarrier_wait(vdone, (j - 1) & 1)
                        for c in cutlass.range_constexpr(4):
                            for r in cutlass.range_constexpr(r0, r1):
                                ao = cute.make_tensor(tmem_ptr + (self.OS + c * NQ + r * 8), acc8)
                                tho = tcgen05.make_tmem_copy(ld8, ao).get_slice(t)
                                tso = tcgen05.make_tmem_copy(st8, ao).get_slice(t)
                                rO = cute.make_rmem_tensor(tho.partition_D(cute.make_identity_tensor(ao.shape)).shape,
                                                           Float32)
                                cute.copy(tho, tho.partition_S(ao), rO)
                                for i in cutlass.range_constexpr(8):
                                    rO[i] = rO[i] * alph[r * 8 + i]
                                cute.copy(tso, rO, tso.partition_D(ao))
                        cute.arch.fence_view_async_tmem_store()
                _popf()
            _pushf("s_p")
            pb = sb
            for qq in cutlass.range_constexpr(NG):
                q = q0 + qq
                p = cute.math.exp2(xs[qq] - mref[qq] + Float32(BETA))
                lacc[qq] = lacc[qq] + p
                pbytes[pb * NQ * T + q * T + (t ^ ((q & 7) << 4))] = p.to(Float8E4M3FN)
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(pfull + pb)
            _pop3()
            _popf()
        if cutlass.const_expr(self.diag & 2):
            for j in cutlass.range(ntiles):
                cute.arch.mbarrier_wait(sfull + j % 2, (j // 2) & 1)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(sfree + j % 2)
                    cute.arch.mbarrier_arrive(pfull + j % 2)
        _push("s_odone")
        cute.arch.mbarrier_wait(odone, 0)
        _pop()
        _push("s_epi")
        # ---- partial sums over the CTA's slots, the reference maxima; the partial O normalized by its own sum,
        # stored as FP16 (a weighted average of FP8 values: |O| <= 448)
        for qq in cutlass.range_constexpr(NG):
            ws = cute.arch.warp_reduction(lacc[qq], operator.add)
            if lane == 0:
                lsum[(q0 + qq) * 4 + wq] = ws
        if t == 0:
            for qq in cutlass.range_constexpr(NG):
                mrs[q0 + qq] = mref[qq]
        cute.arch.barrier(barrier_id=BAR, number_of_threads=128)
        if t < NG:
            q = q0 + t
            l4 = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((lsum.iterator + q * 4).align(16), cute.make_layout((4,))), l4)
            lt = (l4[0] + l4[1]) + (l4[2] + l4[3])
            stat[(bid * NQ + q) * 2] = mrs[q]
            stat[(bid * NQ + q) * 2 + 1] = lt
            alph[q] = (Float32(1.0) / lt) if lt > zero else zero
        cute.arch.barrier(barrier_id=BAR, number_of_threads=128)
        for c in cutlass.range_constexpr(4):
            for r in cutlass.range_constexpr(r0, r1):
                af = cute.make_tensor(tmem_ptr + (self.OS + c * NQ + r * 8), acc8)
                thf = tcgen05.make_tmem_copy(ld8, af).get_slice(t)
                rF = cute.make_rmem_tensor(thf.partition_D(cute.make_identity_tensor(af.shape)).shape, Float32)
                for i in cutlass.range_constexpr(8):
                    rF[i] = zero
                if ntiles > 0:
                    cute.copy(thf, thf.partition_S(af), rF)
                for i in cutlass.range_constexpr(8 if not (self.diag & 8) else 0):
                    q = r * 8 + i
                    part[(Int64(bid) * NQ + q) * LAT + c * 128 + t] = (rF[i] * alph[q]).to(Float16)
        cute.arch.fence_view_async_tmem_load()
        _pop()
