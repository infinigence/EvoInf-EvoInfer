"""Sparse MLA over each row's selected slots of the flashmla_kv FP8 pool, 64 heads per row (tcgen05 FP8 UMMA, cp.async
row gather, TMEM), the per-128-value tile scales of the cache applied exactly; persistent stream-K over all rows' key
tiles.

    compp BF16 [M, 64, 512] = softmax_j(scale <q[m, h], kv[sel[m, j]]>) . kv[sel[m, j], :512]

The 656-byte row is 512 E4M3 latent values in four 128-value tiles, each divided by its own FP32 scale s_t, the four
scales, and 64 BF16 RoPE values. The query arrives quantized (idx_front.QQuantKernel: q8 = E4M3(q / qs_h) per head,
qc_h = qs_h * scale * log2(e), 1 / qs_h) next to its BF16 rope part. With keys on the MMA M side (S^T = K . Q^T,
M = 128 keys, N = 64 heads), every tile of 128 keys yields five partial logit sums, each one MMA chain into one of FOUR
rotating TMEM accumulator slots: P_t = K8_t . Q8_t for the four latent tiles (FP8) and R = Krope . Qrope (BF16). The
softmax warps drain them in order, applying the key's scales as a per-TMEM-lane factor:
y = s_0 P_0 + s_1 P_1 + s_2 P_2 + s_3 P_3 + R / qs_h, logit = qc_h y (log2 units).
The values: O^T_t[d, h] = sum_k V8^T[d, k] (s_t[k] P[k, h]) -- the per-key scale folds into four probability operands
P'_t = E4M3(p s_t / sigma_t) (FP8 MMA, A = the same latent stage read MN-major, B = P'_t MN-major: a key's heads are
contiguous, so a thread stores its key's 32 heads as two 16-byte vectors), sigma_t a running reference (O^T_t rescaled
when it grows), p = 2^(logit - mref + BETA) with a lazily raised per-head reference.

Work split (stream-K): row m has nt(m) = ceil(min(pos + 1, 2048) / 128) tiles; the tiles of all rows, row-major, are
split into G (= SMs) contiguous ranges by COST: a row costs 4 nt(m) + BSEG quarter-tiles (BSEG: its segment overhead --
query load, epilogue), tile (m, i) sits at cost position pos = 4 pre[m] + BSEG (m + 1) + 4 i of the total
T = 4 TT + BSEG M and belongs to CTA floor(pos G' / T) with G' = min(G, T / 4) (so rows of one tile, e.g. SGLang's
padding requests, spread over the CTAs instead of piling up in one; and a row's consecutive tiles are never more than
one CTA apart -- with fewer tiles + rows than SMs, e.g. B = 1, every CTA in a row's owner range owns one of its tiles). A CTA's range covers whole rows (written
directly) and at its ends parts of rows (segments): a segment writes its normalized partial O (FP16) and (mref, l) per
head to its slot (2 per CTA: the CTA's first segment, any later one); MlaCombine (the next launch) merges every split
row's segments.

Roles (16 warps): 0-3 gather the latent with TMA tile::gather4 (thread = one 4-key group x 128-byte block; keys past
the row's count read slot 0 and are masked) and the scales with cp.async (thread = key), two latent stages ahead;
7 gathers the rope (TMA gather4, its own barrier: the single rope stage does not hold the latent gather back); 4 issues the MMAs (after a proxy fence: cp.async writes are generic-proxy); 5 loads each
segment's query (TMA, two qc buffers); 8-11 / 12-15 are the softmax groups (heads 0-31 / 32-63; thread = key = TMEM lane). setmaxnreg moves
registers from warpgroups 0-1 (80) to the softmax warpgroups (176).
TMEM: [0, 256) the four S accumulator slots (64 columns each), [256, 512) O^T in four 128-dim blocks.
Partial p = 5 j + q of local tile j (q: t0, t1, t2, t3, rope) uses slot p % 4 (full / free barriers, parity
(p // 4) & 1); the MMA order per tile is t0, t1, t2, t3, rope(j), PV(j).
"""
from __future__ import annotations

import operator
import os

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float16, Float8E4M3FN, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05

from .idx_common import WARP, e4m3x4, l2_prefetch_ktiles

TOPK = 2048
H = 64                         # heads per row
T = 128                        # keys per tile
LAT, RB, ROW = 512, 64, 656
NEG = -3.0e38
TAU = float(os.environ.get("MLA_TAU", "4.0"))   # raise a head's reference only when a logit exceeds it by more than
BETA = 4.0                     # P' = E4M3(2^(x - mref + BETA) ...): headroom below the reference
MREF0 = -1.0e30
LAT_STAGE = T * LAT            # 65536 bytes: 4 blocks of [128 keys x 128 B]
SIG_HEAD = 2.0                 # sigma_t = 2 x the largest scale seen (P' <= 2^(TAU + BETA) / 2 = 128 < 448)
NG = 16                        # heads per softmax group
DRAIN_GROUPS = ((0, 1), (2, 3), (4,))   # the softmax's partial drains sharing one TMEM-load wait
NGRP = H // NG                 # softmax groups (4 warps each: the 4 TMEM lane quarters)
# per softmax group in `red`: per-warp maxima (head i at 4 i + wq) | per-warp scale maxima (tile q at 4 q + wq) |
# mref | alpha (rescale factors) | beta (value-scale rescales)
R_MX, R_SM = 0, 4 * NG
R_MR = R_SM + 16
R_AL = R_MR + NG
R_BE = R_AL + NG
R_SG = R_BE + 4                # the published value-scale references: sigma_c | 1 / sigma_c
RED_G = (R_SG + 8 + 15) // 16 * 16
MAXM = 256                     # rows per call the prefix scan supports
BSEG = 4
                               # -> mixed-bs40-pad3 410 / 393 / 368 / 367 / 367 us)
NSEGMAX = 18                   # segments of one row (16 tiles over >= 1 tile per CTA: <= 17)
NFAST = 3                      # MlaCombine(nfast)'s all-loads-at-once path: rows of <= NFAST segments
Q_TX = H * LAT + H * RB * 2 + 2 * H * 4          # the query's bytes per segment: q8 | rope | qc, 1 / qs
IKET = int(os.environ.get("MLA_IKET", "0"))
MLA_REORDER = int(os.environ.get("MLA_REORDER", "1"))   # QK and PV MMAs issued by two warps (else one: QK(j), PV(j))

CP16 = ("{ .reg .u64 g; cvta.to.global.u64 g, {$r1}; "
        "cp.async.cg.shared.global.L2::128B [{$r0}], [g], 16, {$r2}; }")
CP_ARRIVE = "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [{$r0}];"
BULK = ("{ .reg .u64 g; cvta.to.global.u64 g, {$r1}; "
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [g], {$r2}, [{$r3}]; }")
LD_V2_GPU = "ld.relaxed.gpu.global.v2.b32 {{$w0}, {$w1}}, [{$r0}];"
LD_V2F_GPU = "ld.relaxed.gpu.global.v2.f32 {{$w0}, {$w1}}, [{$r0}];"
BAR_OR = ("{ .reg .pred p, q; setp.ne.s32 p, {$r0}, 0; barrier.cta.red.or.pred q, {$r1}, {$r2}, p; "
          "selp.s32 {$w0}, 1, 0, q; }")


@cute.jit
def _push(name: cutlass.Constexpr[str]):
    if cutlass.const_expr(IKET):
        cute.experimental.iket.range_push(name)


@cute.jit
def _pop():
    if cutlass.const_expr(IKET):
        cute.experimental.iket.range_pop()


@cute.jit
def cp16(dst: Int32, src: Int64, nbytes: Int32):
    """cp.async of 16 bytes global -> shared (nbytes = 16, or 0: zero fill)."""
    cute.arch.inline_ptx(CP16, read_only_args=[dst, src, nbytes])


@cute.jit
def cp_arrive(mbar: Int32):
    """Arrive (no increment of the pending count) on mbar once this thread's prior cp.async operations completed."""
    cute.arch.inline_ptx(CP_ARRIVE, read_only_args=[mbar])


G4 = ("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
      "[{$r0}], [{$r1}, {{$r2}, {$r3}, {$r4}, {$r5}, {$r6}}], [{$r7}];")


@cute.jit
def tma_desc_addr(atom: cute.CopyAtom) -> Int64:
    """Generic address of a TMA atom's descriptor (a kernel parameter), for hand-written TMA instructions."""
    from cutlass._mlir.dialects import cute as _cir
    from cutlass._mlir.dialects import cute_nvgpu as _nv
    ty = _cir.PtrType.get(_nv.TmaDescriptorTiledType.get(), _cir.AddressSpace.generic, 64)
    return _nv.get_tma_desc_addr(ty, _nv.atom_make_exec_tma(atom._trait.value)).toint()


@cute.jit
def gather4(dst: Int32, desc: Int64, col: Int32, r0: Int32, r1: Int32, r2: Int32, r3: Int32, mbar: Int32):
    """Rows r0..r3 x one box of the descriptor's 2-D tensor (starting at column col) into dst (4 box rows)."""
    cute.arch.inline_ptx(G4, read_only_args=[dst, desc, col, r0, r1, r2, r3, mbar])


@cute.jit
def bulk_g2s(dst: Int32, src: Int64, nbytes: Int32, mbar: Int32):
    cute.arch.inline_ptx(BULK, read_only_args=[dst, src, nbytes, mbar])


@cute.jit
def bar_or(v: Int32, bid: Int32, nthr: cutlass.Constexpr[int]) -> Int32:
    """Named barrier bid over nthr threads that also ORs v != 0 over them (every thread gets the result)."""
    return cute.arch.inline_ptx(BAR_OR, write_only_types=[Int32], read_only_args=[v, bid, Int32(nthr)])


@cute.jit
def pick4(v: cute.Tensor, i: Int32) -> Float32:
    """v[i] of a 4-element register tensor at a runtime index (selects: no local-memory indexing)."""
    r = v[0]
    r = v[1] if i == 1 else r
    r = v[2] if i == 2 else r
    r = v[3] if i == 3 else r
    return r


@cute.jit
def warp_incl(v: Int32, lane: Int32) -> Int32:
    x = v
    for k in cutlass.range_constexpr(5):
        y = cute.arch.shuffle_sync_up(x, offset=1 << k, mask=-1, mask_and_clamp=0)
        if lane >= (1 << k):
            x = x + y
    return x


def _atom_qk():
    K = cute.nvgpu.OperandMajorMode.K
    return sm100_utils.make_trivial_tiled_mma(Float8E4M3FN, K, K, Float32, tcgen05.CtaGroup.ONE, (128, H))


def _atom_rope():
    K = cute.nvgpu.OperandMajorMode.K
    return sm100_utils.make_trivial_tiled_mma(BFloat16, K, K, Float32, tcgen05.CtaGroup.ONE, (128, H))


def _atom_pv():
    MN = cute.nvgpu.OperandMajorMode.MN
    return sm100_utils.make_trivial_tiled_mma(Float8E4M3FN, MN, MN, Float32, tcgen05.CtaGroup.ONE, (128, H))


@cute.jit
def walk_start(pre: cute.Tensor, m0: Int32, w0: Int32):
    """A CTA's walk over its range of the row-major tile sequence starts at row m0: (row, tile in row, its tiles)."""
    return m0, w0 - pre[m0], pre[m0 + 1] - pre[m0]


@cute.jit
def walk_next(pre: cute.Tensor, m: Int32, i: Int32, nt: Int32, M: Int32):
    i = i + 1
    if i == nt:
        m = m + 1
        i = Int32(0)
        if m < M:
            nt = pre[m + 1] - pre[m]
    return m, i, nt


class MlaStreamK:
    NGW = 4                    # latent + scale gather warps (0 .. 3)
    MW = 4                     # MMA warp
    QW = 5                     # query loader warp
    RW = 7                     # rope gather warp
    PW = 6                     # the PV-issuing warp (MLA_REORDER: the QK partials from MW, the PV MMAs from PW)
    SW0 = 8                    # first softmax warp (groups of 4 warps: 8-11, 12-15, 16-19, 20-23)
    NSW = 4 * NGRP             # softmax warps
    THREADS = (8 + 4 * NGRP) * WARP
    REG_LO, REG_HI = 32, 104   # setmaxnreg: warpgroups 0-1 / the softmax warpgroups (2 x 32 + 4 x 104 = 480 = 6 x 80:
                               # the launch allocation of 80 per thread, 61440 registers -- a larger sum deadlocks)

    def __init__(self, G: int, pf=(0, 0, 0, 0)):
        self.G = int(G)
        # pf = (NT, KB, KS, NCH): warp 6 (no role) L2-prefetches the leading NCH 64 KB chunks of every split-K CTA's
        # k-range of the o_proj weight (tile_weights layout, NT tiles x KB k-blocks, KS-way split-K) before the PDL
        # wait -- the weights are inputs; HBM is mostly idle through the MLA at small widths (NCH 0: no prefetch)
        self.pf = tuple(int(v) for v in pf)

    @cute.jit
    def __call__(self, q8: cute.Tensor, qr: cute.Tensor, qcq: cute.Tensor, kv8: cute.Tensor, sel: cute.Tensor,
                 pos: cute.Tensor, compp: cute.Tensor, part: cute.Tensor, pstat: cute.Tensor, M: Int32, stream):
        self.call_pf(q8, qr, qcq, kv8, sel, pos, compp, part, pstat, q8, M, stream)

    @cute.jit
    def call_pf(self, q8: cute.Tensor, qr: cute.Tensor, qcq: cute.Tensor, kv8: cute.Tensor, sel: cute.Tensor,
                pos: cute.Tensor, compp: cute.Tensor, part: cute.Tensor, pstat: cute.Tensor, pfw: cute.Tensor, M: Int32,
                stream):
        F8 = Float8E4M3FN
        K = cute.nvgpu.OperandMajorMode.K
        MN = cute.nvgpu.OperandMajorMode.MN
        ms = sm100_utils.make_trivial_tiled_mma(F8, K, K, Float32, tcgen05.CtaGroup.ONE, (128, H))
        mr = sm100_utils.make_trivial_tiled_mma(BFloat16, K, K, Float32, tcgen05.CtaGroup.ONE, (128, H))
        mo = sm100_utils.make_trivial_tiled_mma(F8, MN, MN, Float32, tcgen05.CtaGroup.ONE, (128, H))
        mo2 = sm100_utils.make_trivial_tiled_mma(F8, MN, MN, Float32, tcgen05.CtaGroup.ONE, (128, H))   # tail PV
        # the MMA role's own atoms (their accumulate state is set inside the MMA warp's branch: shared atoms would
        # carry that state into the other roles' branches), the peeled first tile's and the tail PV's
        ms0 = sm100_utils.make_trivial_tiled_mma(F8, K, K, Float32, tcgen05.CtaGroup.ONE, (128, H))
        mr0 = sm100_utils.make_trivial_tiled_mma(BFloat16, K, K, Float32, tcgen05.CtaGroup.ONE, (128, H))
        msM = sm100_utils.make_trivial_tiled_mma(F8, K, K, Float32, tcgen05.CtaGroup.ONE, (128, H))
        mrM = sm100_utils.make_trivial_tiled_mma(BFloat16, K, K, Float32, tcgen05.CtaGroup.ONE, (128, H))
        moM = sm100_utils.make_trivial_tiled_mma(F8, MN, MN, Float32, tcgen05.CtaGroup.ONE, (128, H))
        sKl = sm100_utils.make_smem_layout_a(ms, (128, H, LAT), F8, 2)
        sQl = sm100_utils.make_smem_layout_b(ms, (128, H, LAT), F8, 1)
        sKr = sm100_utils.make_smem_layout_a(mr, (128, H, RB), BFloat16, 1)
        sQr = sm100_utils.make_smem_layout_b(mr, (128, H, RB), BFloat16, 1)
        sP = sm100_utils.make_smem_layout_b(mo, (128, H, T), F8, 4)
        vA = sm100_utils.make_smem_layout_a(mo, (128, H, T), F8, 1)
        # the KV pool as 2-D bytes [slots, 656]: 128-byte boxes with the 128B swizzle (latent blocks, rope)
        nsl = kv8.shape[0] // ROW
        gkv = cute.make_tensor(kv8.iterator, cute.make_layout((ROW, nsl), stride=(1, ROW)))
        lay_g = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 1), stride=(1, 128)))
        g_l, _ = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), gkv, lay_g, (128, 1))
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        mQl = cute.make_tensor(q8.iterator, cute.make_layout((M * H, LAT), stride=(LAT, 1)))
        mQr = cute.make_tensor(qr.iterator, cute.make_layout((M * H, RB), stride=(RB, 1)))
        tq_l, tqt_l = cute.nvgpu.make_tiled_tma_atom_B(op, mQl, cute.select(sQl, mode=[0, 1, 2]), (128, H, LAT), ms)
        tq_r, tqt_r = cute.nvgpu.make_tiled_tma_atom_B(op, mQr, cute.select(sQr, mode=[0, 1, 2]), (128, H, RB), mr)
        self.kernel(qcq, kv8, sel, pos, compp, part, pstat, pfw, M, ms, mr, mo, mo2, ms0, mr0, msM, mrM, moM, sKl, sQl,
                    sKr, sQr, sP, vA, tq_l, tqt_l, tq_r, tqt_r, g_l).launch(
            grid=[self.G, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1)

    @cute.kernel
    def kernel(self, qcq: cute.Tensor, kv8: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor,
               part: cute.Tensor, pstat: cute.Tensor, pfw: cute.Tensor, M: Int32, ms: cute.TiledMma,
               mr: cute.TiledMma, mo: cute.TiledMma, mo2: cute.TiledMma, ms0: cute.TiledMma, mr0: cute.TiledMma,
               msM: cute.TiledMma, mrM: cute.TiledMma, moM: cute.TiledMma, sKl: cute.ComposedLayout, sQl: cute.ComposedLayout,
               sKr: cute.ComposedLayout, sQr: cute.ComposedLayout, sP: cute.ComposedLayout, vA: cute.ComposedLayout,
               tq_l: cute.CopyAtom, tqt_l: cute.Tensor, tq_r: cute.CopyAtom, tqt_r: cute.Tensor, g_l: cute.CopyAtom):
        tid, _, _ = cute.arch.thread_idx()
        c, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        G = self.G

        @cute.struct
        class SharedStorage:
            kvfull: cute.struct.MemRange[cutlass.Int64, 2]
            kvfree: cute.struct.MemRange[cutlass.Int64, 2]
            rfree: cute.struct.MemRange[cutlass.Int64, 1]
            rfull: cute.struct.MemRange[cutlass.Int64, 1]
            afull: cute.struct.MemRange[cutlass.Int64, 4]
            afree: cute.struct.MemRange[cutlass.Int64, 4]
            pfull: cute.struct.MemRange[cutlass.Int64, 1]
            pfree: cute.struct.MemRange[cutlass.Int64, 1]
            qfull: cute.struct.MemRange[cutlass.Int64, 2]
            qfree: cute.struct.MemRange[cutlass.Int64, 1]
            qcfree: cute.struct.MemRange[cutlass.Int64, 2]
            ofree: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_hold: Int32
            flags: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]
            pre: cute.struct.Align[cute.struct.MemRange[Int32, MAXM + 4], 16]       # first global tile of each row
            qc: cute.struct.Align[cute.struct.MemRange[Float32, 2 * 2 * H], 16]     # 2 buffers: qc_h | 1 / qs_h
            red: cute.struct.Align[cute.struct.MemRange[Float32, NGRP * RED_G], 16]  # per softmax group
            ksc: cute.struct.Align[cute.struct.MemRange[Float32, 2 * T * 4], 128]   # the tile keys' 4 scales
            kl: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, 2 * LAT_STAGE], 1024]
            ql: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, H * LAT], 1024]
            kr: cute.struct.Align[cute.struct.MemRange[BFloat16, T * RB], 1024]
            qr: cute.struct.Align[cute.struct.MemRange[BFloat16, H * RB], 1024]
            p: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, 4 * H * T], 1024]

        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        kvfull = st.kvfull.data_ptr()
        kvfree = st.kvfree.data_ptr()
        rfree = st.rfree.data_ptr()
        rfull = st.rfull.data_ptr()
        afull = st.afull.data_ptr()
        afree = st.afree.data_ptr()
        pfull = st.pfull.data_ptr()
        pfree = st.pfree.data_ptr()
        qfull = st.qfull.data_ptr()
        qfree = st.qfree.data_ptr()
        qcfree = st.qcfree.data_ptr()
        ofree = st.ofree.data_ptr()
        flags = st.flags.get_tensor(cute.make_layout((4,)))
        pre = st.pre.get_tensor(cute.make_layout((MAXM + 4,)))
        qc = st.qc.get_tensor(cute.make_layout((4 * H,)))
        red = st.red.get_tensor(cute.make_layout((NGRP * RED_G,)))
        sc = st.ksc.get_tensor(cute.make_layout((2 * T * 4,)))
        tKl = st.kl.get_tensor(sKl.outer, swizzle=sKl.inner)
        tQl = st.ql.get_tensor(sQl.outer, swizzle=sQl.inner)
        tKr = st.kr.get_tensor(sKr.outer, swizzle=sKr.inner)
        tQr = st.qr.get_tensor(sQr.outer, swizzle=sQr.inner)
        tP = st.p.get_tensor(sP.outer, swizzle=sP.inner)

        if tid == 0:
            for s in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(kvfull + s, 32 * self.NGW + 1)   # the scales' cp.async arrivals + the TMA
                cute.arch.mbarrier_init(kvfree + s, 1)
                cute.arch.mbarrier_init(qfull + s, 1)
                cute.arch.mbarrier_init(qcfree + s, self.NSW)   # one arrival per softmax warp
            cute.arch.mbarrier_init(rfree, 1)
            cute.arch.mbarrier_init(rfull, 1)                   # the rope's TMA bytes
            for s in cutlass.range_constexpr(4):
                cute.arch.mbarrier_init(afull + s, 1)
                cute.arch.mbarrier_init(afree + s, self.NSW)
            cute.arch.mbarrier_init(pfull, self.NSW)
            cute.arch.mbarrier_init(pfree, 1)
            cute.arch.mbarrier_init(qfree, 1)
            cute.arch.mbarrier_init(ofree, self.NSW)
            cute.arch.mbarrier_init_fence()
        if warp == self.MW:
            cute.arch.alloc_tmem(Int32(512), st.tmem_hold)
            cute.arch.relinquish_tmem_alloc_permit()
        if cutlass.const_expr(self.pf[3] > 0):
            if warp == 6:
                l2_prefetch_ktiles(pfw, self.pf[0], self.pf[1], self.pf[2], self.pf[3], lane * G + c, G * WARP)
        # ---- tiles per row (the positions are inputs: before the PDL wait), their prefix, this CTA's range
        if warp == 0:
            run = Int32(0)
            for k in cutlass.range_constexpr(MAXM // WARP):
                r = k * WARP + lane
                nt = Int32(0)
                if r < M:
                    pr = pos[r].to(Int32) + 1
                    pr = pr if pr < TOPK else Int32(TOPK)
                    nt = (pr + T - 1) // T
                incl = warp_incl(nt, lane)
                if r < M:
                    pre[r + 1] = run + incl
                run = run + cute.arch.shuffle_sync(incl, WARP - 1)
            if lane == 0:
                pre[0] = Int32(0)
        cute.arch.barrier()
        TT = pre[M]
        CT = 4 * TT + BSEG * M                                  # the cost total
        # the CTAs sharing the cost: at most CT / 4, so consecutive tiles of a row are <= 1 CTA apart (every CTA in a
        # row's owner range owns one of its tiles: MlaCombine merges exactly those); fewer tiles + rows than G (B = 1,
        # B = 2 with a padding request) leave the CTAs past Geff empty
        Geff = Int32(G) if Int32(G) < CT // 4 else CT // 4
        if warp == 0:
            # this CTA's cost bounds [B0, B1) -> its first tile w0 / end tile w1: the rows whose last tile lies below a
            # bound are all before it (monotonic), then the first tile at or past it in the next row
            B0 = (c * CT + Geff - 1) // Geff
            B1 = ((c + 1) * CT + Geff - 1) // Geff
            n0 = Int32(0)
            n1 = Int32(0)
            for k in cutlass.range_constexpr(MAXM // WARP):
                r = k * WARP + lane
                below0 = Int32(0)
                below1 = Int32(0)
                if r < M:
                    plast = 4 * pre[r + 1] + BSEG * (r + 1) - 4
                    below0 = Int32(1) if plast < B0 else Int32(0)
                    below1 = Int32(1) if plast < B1 else Int32(0)
                n0 = n0 + cute.arch.warp_reduction(below0, operator.add)
                n1 = n1 + cute.arch.warp_reduction(below1, operator.add)
            if lane == 0:
                v0 = TT
                if n0 < M:
                    i0 = (B0 - (4 * pre[n0] + BSEG * (n0 + 1)) + 3) // 4
                    v0 = pre[n0] + (i0 if i0 > 0 else Int32(0))
                v1 = TT
                if n1 < M:
                    i1 = (B1 - (4 * pre[n1] + BSEG * (n1 + 1)) + 3) // 4
                    v1 = pre[n1] + (i1 if i1 > 0 else Int32(0))
                flags[0] = n0
                flags[1] = v0
                flags[2] = v1
        cute.arch.barrier()
        m0 = flags[0]
        w0 = flags[1]
        w1 = flags[2]
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_hold)
        cute.arch.griddepcontrol_wait()                         # the query and the selection: predecessors' outputs
        cute.arch.griddepcontrol_launch_dependents()

        if warp < self.SW0:
            # warpgroups 0-1 (gather, MMA, query): fewer registers; the softmax warpgroups get them (setmaxnreg is per
            # warpgroup, so each warpgroup executes one and the same instruction)
            cute.arch.setmaxregister_decrease(self.REG_LO)
            if w1 > w0:
                if warp < self.NGW:
                    _push("gather")
                    self.producer(m0, w0, w1, M, warp, lane, pre, sel, pos, kv8, st.kl.data_ptr(), st.ksc.data_ptr(),
                                  kvfull, kvfree, g_l)
                    _pop()
                elif warp == self.RW:
                    self.rope_producer(m0, w0, w1, M, lane, pre, sel, pos, st.kr.data_ptr(), rfull, rfree, g_l)
                elif warp == self.MW:
                    _push("mma")
                    self.mma(m0, w0, w1, M, pre, msM if MLA_REORDER else ms, mrM if MLA_REORDER else mr,
                             moM if MLA_REORDER else mo, tKl, tQl, tKr, tQr, tP, vA, st.kl.data_ptr(), tmem_ptr,
                             kvfull, kvfree, rfull, rfree, afull, afree, pfull, pfree, qfull, qfree, ofree, mo2, ms0,
                             mr0)
                    _pop()
                elif warp == self.PW:
                    if cutlass.const_expr(MLA_REORDER != 0):
                        acc_lp = moM.get_slice(0).make_fragment_C(moM.partition_shape_C((128, H))).layout
                        self.mma_pv(m0, w0, w1, M, pre, moM, tP, vA, st.kl.data_ptr(), tmem_ptr, acc_lp, kvfree, pfull,
                                    pfree, ofree)
                elif warp == self.QW:
                    self.qloader(m0, w0, w1, lane, pre, qcq, tq_l, tqt_l, tq_r, tqt_r, tQl, tQr, ms, mr,
                                 st.qc.data_ptr(), qfull, qfree, qcfree)
        else:
            cute.arch.setmaxregister_increase(self.REG_HI)
            if w1 > w0:
                g = (warp - self.SW0) // 4
                t = (warp % 4) * WARP + lane
                self.softmax(g, c, m0, w0, w1, M, CT, t, lane, warp % 4, pre, pos, tmem_ptr, sc, qc, red,
                             st.p.data_ptr(), compp, part, pstat, kvfull, afull, afree, pfull, pfree, qfull,
                             qcfree, ofree)
        cute.arch.barrier()
        if warp == self.MW:
            cute.arch.dealloc_tmem(tmem_ptr, Int32(512))

    # ------------------------------------------------------------------------------------------------ query
    @cute.jit
    def qloader(self, m0: Int32, w0: Int32, w1: Int32, lane: Int32, pre: cute.Tensor, qcq: cute.Tensor,
                tq_l: cute.CopyAtom, tqt_l: cute.Tensor, tq_r: cute.CopyAtom, tqt_r: cute.Tensor, tQl: cute.Tensor,
                tQr: cute.Tensor, ms: cute.TiledMma, mr: cute.TiledMma, qcp: cute.Pointer, qfull: cute.Pointer,
                qfree: cute.Pointer, qcfree: cute.Pointer):
        """Per segment s (row m): once the previous segment's QK MMAs completed (qfree) and qc buffer s & 1 is free,
        the row's q8 (4 swizzled k-blocks) and rope (TMA) and its qc / 1 / qs (bulk copy) onto qfull[s & 1]."""
        thr_s = ms.get_slice(0)
        thr_r = mr.get_slice(0)
        gQl = cute.local_tile(tqt_l, (H, LAT), (None, None))
        gQr = cute.local_tile(tqt_r, (H, RB), (None, None))
        tQsl, tQgl = cpasync.tma_partition(tq_l, 0, cute.make_layout(1), cute.group_modes(tQl, 0, 3),
                                           cute.group_modes(thr_s.partition_B(gQl), 0, 3))
        tQsr, tQgr = cpasync.tma_partition(tq_r, 0, cute.make_layout(1), cute.group_modes(tQr, 0, 3),
                                           cute.group_modes(thr_r.partition_B(gQr), 0, 3))
        m = m0
        s = Int32(0)
        g = w0
        while g < w1:
            ib = w0 - pre[m] if s == 0 else Int32(0)
            nleft = pre[m + 1] - pre[m] - ib
            if s > 0:
                cute.arch.mbarrier_wait(qfree, (s - 1) & 1)
            if s >= 2:
                cute.arch.mbarrier_wait(qcfree + (s & 1), ((s // 2) - 1) & 1)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(qfull + (s & 1), Q_TX)
            cute.copy(tq_l, tQgl[None, m, 0], tQsl[None, 0], tma_bar_ptr=qfull + (s & 1))
            cute.copy(tq_r, tQgr[None, m, 0], tQsr[None, 0], tma_bar_ptr=qfull + (s & 1))
            if lane == 0:
                bulk_g2s((qcp + (s & 1) * 2 * H).toint(), (qcq.iterator + m * 2 * H).toint(), Int32(2 * H * 4),
                         (qfull + (s & 1)).toint())
            g = g + nleft
            m = m + 1
            s = s + 1

    # ------------------------------------------------------------------------------------------------ gather
    @cute.jit
    def producer(self, m0: Int32, w0: Int32, w1: Int32, M: Int32, pw: Int32, lane: Int32, pre: cute.Tensor,
                 sel: cute.Tensor, pos: cute.Tensor, kv8: cute.Tensor, kl: cute.Pointer, ksp: cute.Pointer,
                 kvfull: cute.Pointer, kvfree: cute.Pointer, g_l: cute.CopyAtom):
        """Latent gather warp pw (0 .. 3): per tile, thread (pw, lane) = op o = 32 pw + lane issues the TMA tile::gather4
        of 4-key group o >> 2, latent block o & 3 (4 x 128 B, 128B swizzle) into the K-major stage, and copies key o's
        4 scales (cp.async, 16 B). A key past the row's count (or a -1 entry) reads slot 0 (its scales zero-filled:
        the softmax masks it). Thread (0, 0) arms the stage's TMA bytes."""
        kla = kl.toint()
        ksa = ksp.toint()
        kvg = kv8.iterator.toint()
        dl = tma_desc_addr(g_l)
        o = pw * WARP + lane
        grp = o >> 2
        cbk = o & 3
        m, i, nt = walk_start(pre, m0, w0)
        for g in cutlass.range(w0, w1):
            j = g - w0
            stg = j % 2
            pc = pos[m].to(Int32) + 1
            cnt_m = pc if pc < TOPK else Int32(TOPK)
            g4 = cute.make_rmem_tensor((4,), Int32)
            cute.autovec_copy(cute.make_tensor((sel.iterator + (m * TOPK + i * T + grp * 4)).align(16),
                                               cute.make_layout((4,))), g4)
            for q in cutlass.range_constexpr(4):
                okq = (i * T + grp * 4 + q < cnt_m) & (g4[q] >= 0)
                g4[q] = g4[q] if okq else Int32(0)
            e = i * T + o
            sv = Int32(-1)
            if e < cnt_m:
                sv = sel[m * TOPK + e]
            _push("g_kvfree")
            cute.arch.mbarrier_wait(kvfree + stg, ((j // 2) & 1) ^ 1)
            _pop()
            _push("g_issue")
            mb = (kvfull + stg).toint()
            if o == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(kvfull + stg, T * LAT)
            gather4(kla + stg * LAT_STAGE + cbk * (T * 128) + grp * 512, dl, cbk * 128, g4[0], g4[1], g4[2], g4[3], mb)
            ok = sv >= 0
            src = Int64(kvg) + Int64(sv if ok else Int32(0)) * ROW + LAT
            cp16(ksa + (stg * T + o) * 16, src, Int32(16) if ok else Int32(0))
            cp_arrive(mb)
            _pop()
            m, i, nt = walk_next(pre, m, i, nt, M)

    @cute.jit
    def rope_producer(self, m0: Int32, w0: Int32, w1: Int32, M: Int32, lane: Int32, pre: cute.Tensor,
                      sel: cute.Tensor, pos: cute.Tensor, krp: cute.Pointer, rfull: cute.Pointer, rfree: cute.Pointer,
                      g_l: cute.CopyAtom):
        """The rope warp: per tile, once the previous tile's rope MMA completed (rfree), lane l issues the TMA gather4 of
        keys 4 l .. 4 l + 3's rope (128 B at byte 528, 128B swizzle) into the single rope stage (rfull)."""
        kra = krp.toint()
        dl = tma_desc_addr(g_l)
        m, i, nt = walk_start(pre, m0, w0)
        for g in cutlass.range(w0, w1):
            j = g - w0
            pc = pos[m].to(Int32) + 1
            cnt_m = pc if pc < TOPK else Int32(TOPK)
            g4 = cute.make_rmem_tensor((4,), Int32)
            cute.autovec_copy(cute.make_tensor((sel.iterator + (m * TOPK + i * T + lane * 4)).align(16),
                                               cute.make_layout((4,))), g4)
            for q in cutlass.range_constexpr(4):
                okq = (i * T + lane * 4 + q < cnt_m) & (g4[q] >= 0)
                g4[q] = g4[q] if okq else Int32(0)
            cute.arch.mbarrier_wait(rfree, (j & 1) ^ 1)
            if lane == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(rfull, T * RB * 2)
            cute.arch.sync_warp()
            gather4(kra + lane * 512, dl, Int32(LAT + 16), g4[0], g4[1], g4[2], g4[3], rfull.toint())
            m, i, nt = walk_next(pre, m, i, nt, M)

    # ------------------------------------------------------------------------------------------------ MMA
    @cute.jit
    def mma(self, m0: Int32, w0: Int32, w1: Int32, M: Int32, pre: cute.Tensor, ms: cute.TiledMma, mr: cute.TiledMma,
            mo: cute.TiledMma, tKl: cute.Tensor, tQl: cute.Tensor, tKr: cute.Tensor, tQr: cute.Tensor, tP: cute.Tensor,
            vA: cute.ComposedLayout, kl: cute.Pointer, tmem_ptr: cute.Pointer, kvfull: cute.Pointer,
            kvfree: cute.Pointer, rfull: cute.Pointer, rfree: cute.Pointer, afull: cute.Pointer, afree: cute.Pointer,
            pfull: cute.Pointer, pfree: cute.Pointer, qfull: cute.Pointer, qfree: cute.Pointer, ofree: cute.Pointer,
            mo2: cute.TiledMma, ms0: cute.TiledMma, mr0: cute.TiledMma):
        """Per local tile j: t0, t1, t2, t3 (latent), rope(j), PV(j) -- each partial waits for its ring slot to be
        drained, PV(j) for the probabilities of tile j (and, as the first PV of a segment after the CTA's first, for
        the softmax to have read the previous segment's O^T: ofree). A segment's first QK waits for its query
        (qfull), its last (rope) frees the query buffer (qfree). The gathered stage is made visible to the tensor core
        (async proxy) by a proxy fence after its cp.async completion is observed."""
        acc_l = ms.get_slice(0).make_fragment_C(ms.partition_shape_C((128, H))).layout
        tCrA = ms.make_fragment_A(tKl)
        tCrB = ms.make_fragment_B(tQl)
        tCrAr = mr.make_fragment_A(tKr)
        tCrBr = mr.make_fragment_B(tQr)
        tCrP = mo.make_fragment_B(tP)
        # V^T of dim block c: the latent stage at c * 16 KB read MN-major (stage stride 64 KB)
        vlay = cute.make_layout(((128, 32), 1, 4, 2), stride=((1, 128), 0, 4096, LAT_STAGE))
        tCrV = []
        for cblk in cutlass.range_constexpr(4):
            tV = cute.make_tensor(cute.recast_ptr(kl + cblk * (T * 128), swizzle_=vA.inner, dtype=Float8E4M3FN), vlay)
            tCrV.append(mo.make_fragment_A(tV))
        m, i, nt = walk_start(pre, m0, w0)
        s = Int32(0)
        if cutlass.const_expr(MLA_REORDER):
            # two MMA-issuing warps: this one (QK) issues every tile's five partials as soon as the tile's stage has
            # landed and the softmax has drained each slot's previous partial; the PV warp (mma_pv) issues PV(j) at
            # P(j) -- the softmax no longer waits for QK(j + 1) to be issued behind PV(j)
            for g in cutlass.range(w0, w1):
                j = g - w0
                first = Int32(1) if (g == w0) | (i == 0) else Int32(0)
                last = Int32(1) if (g == w1 - 1) | (i == nt - 1) else Int32(0)
                if first != 0:
                    _push("m_qfull")
                    cute.arch.mbarrier_wait(qfull + (s & 1), (s // 2) & 1)
                    _pop()
                self.qk_latent(j, ms, tCrA, tCrB, acc_l, tmem_ptr, kvfull, afull, afree)
                self.qk_rope(j, last, mr, tCrAr, tCrBr, acc_l, tmem_ptr, rfull, rfree, afull, afree, qfree)
                if last != 0:
                    s = s + 1
                m, i, nt = walk_next(pre, m, i, nt, M)
        else:
            for g in cutlass.range(w0, w1):
                j = g - w0
                stg = j % 2
                first = Int32(1) if (g == w0) | (i == 0) else Int32(0)
                last = Int32(1) if (g == w1 - 1) | (i == nt - 1) else Int32(0)
                if first != 0:
                    _push("m_qfull")
                    cute.arch.mbarrier_wait(qfull + (s & 1), (s // 2) & 1)
                    _pop()
                _push("m_kvfull")
                cute.arch.mbarrier_wait(kvfull + stg, (j // 2) & 1)
                _pop()
                cute.arch.fence_view_async_shared()             # cp.async (generic proxy) -> tcgen05.mma reads
                for q in cutlass.range_constexpr(5):
                    pi = j * 5 + q
                    slot = pi % 4
                    # a latent partial's slot held tile j - 1's partial q + 1 (drained before the softmax arrived on
                    # pfull(j - 1), which PV(j - 1) waited for): free for j > 0 without a wait; the rope partial's
                    # slot is t0(j)'s (drained by the softmax of tile j)
                    if (q == 4) | (j == 0):
                        _push("m_afree")
                        cute.arch.mbarrier_wait(afree + slot, ((pi // 4) & 1) ^ 1)
                        _pop()
                    acc = cute.make_tensor(tmem_ptr + slot * H, acc_l)
                    if cutlass.const_expr(q == 4):
                        _push("m_rfull")
                        cute.arch.mbarrier_wait(rfull, j & 1)
                        _pop()
                        cute.arch.fence_view_async_shared()     # cp.async (generic proxy) -> tcgen05.mma reads
                        for kk in cutlass.range_constexpr(RB // 16):
                            mr.set(tcgen05.Field.ACCUMULATE, kk > 0)
                            cute.gemm(mr, acc, tCrAr[None, None, kk, 0], tCrBr[None, None, kk, 0], acc)
                        with cute.arch.elect_one():
                            tcgen05.commit(rfree)
                            tcgen05.commit(afull + slot)
                            if last != 0:
                                tcgen05.commit(qfree)           # every QK MMA of the segment is complete
                    else:
                        for kk in cutlass.range_constexpr(4):
                            ms.set(tcgen05.Field.ACCUMULATE, kk > 0)
                            cute.gemm(ms, acc, tCrA[None, None, q * 4 + kk, stg], tCrB[None, None, q * 4 + kk, 0],
                                      acc)
                        with cute.arch.elect_one():
                            tcgen05.commit(afull + slot)
                # PV(j) right after tile j's own softmax (not after QK(j + 1)): the latent stage is released as soon
                # as possible, so the gather of tile j + 2 overlaps the softmax instead of waiting for tile j + 1's
                # data. A segment's first PV after the CTA's first also waits for the softmax to have read the
                # previous segment's O^T (ofree).
                if (first != 0) & (s > 0):
                    cute.arch.mbarrier_wait(ofree, (s - 1) & 1)
                self.pv(j, first, mo, tCrV, tCrP, acc_l, tmem_ptr, kvfree, pfull, pfree)
                if last != 0:
                    s = s + 1
                m, i, nt = walk_next(pre, m, i, nt, M)

    @cute.jit
    def mma_pv(self, m0: Int32, w0: Int32, w1: Int32, M: Int32, pre: cute.Tensor, mo: cute.TiledMma,
               tP: cute.Tensor, vA: cute.ComposedLayout, kl: cute.Pointer, tmem_ptr: cute.Pointer, acc_l: cute.Layout,
               kvfree: cute.Pointer, pfull: cute.Pointer, pfree: cute.Pointer, ofree: cute.Pointer):
        """The PV warp (MLA_REORDER): per local tile j, PV(j) once the softmax stored P(j) (and, for a segment's first
        tile after the CTA's first segment, read the previous segment's O^T: ofree); frees the latent stage and P."""
        tCrP = mo.make_fragment_B(tP)
        vlay = cute.make_layout(((128, 32), 1, 4, 2), stride=((1, 128), 0, 4096, LAT_STAGE))
        tCrV = []
        for cblk in cutlass.range_constexpr(4):
            tV = cute.make_tensor(cute.recast_ptr(kl + cblk * (T * 128), swizzle_=vA.inner, dtype=Float8E4M3FN), vlay)
            tCrV.append(mo.make_fragment_A(tV))
        m, i, nt = walk_start(pre, m0, w0)
        s = Int32(0)
        for g in cutlass.range(w0, w1):
            j = g - w0
            first = Int32(1) if (g == w0) | (i == 0) else Int32(0)
            last = Int32(1) if (g == w1 - 1) | (i == nt - 1) else Int32(0)
            if (first != 0) & (s > 0):
                cute.arch.mbarrier_wait(ofree, (s - 1) & 1)
            self.pv(j, first, mo, tCrV, tCrP, acc_l, tmem_ptr, kvfree, pfull, pfree)
            if last != 0:
                s = s + 1
            m, i, nt = walk_next(pre, m, i, nt, M)

    @cute.jit
    def qk_latent(self, j: Int32, ms: cute.TiledMma, tCrA: cute.Tensor, tCrB: cute.Tensor, acc_l: cute.Layout,
                  tmem_ptr: cute.Pointer, kvfull: cute.Pointer, afull: cute.Pointer, afree: cute.Pointer):
        """Local tile j's four latent partials t0 .. t3 (FP8, K = 128 each), each into its ring slot once the softmax
        drained the slot's previous partial (afree; tile j - 1's partial q + 1)."""
        stg = j % 2
        _push("m_kvfull")
        cute.arch.mbarrier_wait(kvfull + stg, (j // 2) & 1)
        _pop()
        cute.arch.fence_view_async_shared()                     # cp.async (generic proxy) -> tcgen05.mma reads
        msl = _atom_qk()                                        # a local atom: its accumulate state stays here
        for q in cutlass.range_constexpr(4):
            pi = j * 5 + q
            slot = pi % 4
            _push("m_afree")
            cute.arch.mbarrier_wait(afree + slot, ((pi // 4) & 1) ^ 1)
            _pop()
            acc = cute.make_tensor(tmem_ptr + slot * H, acc_l)
            for kk in cutlass.range_constexpr(4):
                msl.set(tcgen05.Field.ACCUMULATE, kk > 0)
                cute.gemm(msl, acc, tCrA[None, None, q * 4 + kk, stg], tCrB[None, None, q * 4 + kk, 0], acc)
            with cute.arch.elect_one():
                tcgen05.commit(afull + slot)

    @cute.jit
    def qk_rope(self, j: Int32, last: Int32, mr: cute.TiledMma, tCrAr: cute.Tensor, tCrBr: cute.Tensor,
                acc_l: cute.Layout, tmem_ptr: cute.Pointer, rfull: cute.Pointer, rfree: cute.Pointer,
                afull: cute.Pointer, afree: cute.Pointer, qfree: cute.Pointer):
        """Local tile j's rope partial (BF16, K = 64) into t0(j)'s slot once drained; frees the rope stage and, at a
        segment's last tile, the query buffer."""
        pi = j * 5 + 4
        slot = pi % 4
        _push("m_afree")
        cute.arch.mbarrier_wait(afree + slot, ((pi // 4) & 1) ^ 1)
        _pop()
        acc = cute.make_tensor(tmem_ptr + slot * H, acc_l)
        _push("m_rfull")
        cute.arch.mbarrier_wait(rfull, j & 1)
        _pop()
        cute.arch.fence_view_async_shared()
        mrl = _atom_rope()
        for kk in cutlass.range_constexpr(RB // 16):
            mrl.set(tcgen05.Field.ACCUMULATE, kk > 0)
            cute.gemm(mrl, acc, tCrAr[None, None, kk, 0], tCrBr[None, None, kk, 0], acc)
        with cute.arch.elect_one():
            tcgen05.commit(rfree)
            tcgen05.commit(afull + slot)
            if last != 0:
                tcgen05.commit(qfree)                           # every QK MMA of the segment is complete

    @cute.jit
    def pv(self, jj: Int32, first: Int32, mo: cute.TiledMma, tCrV, tCrP: cute.Tensor, acc_l: cute.Layout,
           tmem_ptr: cute.Pointer, kvfree: cute.Pointer, pfull: cute.Pointer, pfree: cute.Pointer):
        """O^T_c += V^T_c . P'_c of local tile jj (O^T restarts at a segment's first tile), then release its latent
        stage and the probability operands."""
        stg2 = jj % 2
        _push("m_pfull")
        cute.arch.mbarrier_wait(pfull, jj & 1)
        _pop()
        mol = _atom_pv() if cutlass.const_expr(MLA_REORDER) else mo   # (reorder: a local atom, see qk_latent)
        for cblk in cutlass.range_constexpr(4):
            acc = cute.make_tensor(tmem_ptr + (4 * H + cblk * H), acc_l)
            for kk in cutlass.range_constexpr(T // 32):
                if cutlass.const_expr(kk == 0):
                    mol.set(tcgen05.Field.ACCUMULATE, first == 0)
                else:
                    mol.set(tcgen05.Field.ACCUMULATE, True)
                cute.gemm(mol, acc, tCrV[cblk][None, None, kk, stg2], tCrP[None, None, kk, cblk], acc)
        with cute.arch.elect_one():
            tcgen05.commit(kvfree + stg2)
            tcgen05.commit(pfree)

    # ------------------------------------------------------------------------------------------------ softmax
    @cute.jit
    def softmax(self, g: Int32, c: Int32, m0: Int32, w0: Int32, w1: Int32, M: Int32, TT: Int32,
                t: Int32, lane: Int32, wq: Int32, pre: cute.Tensor, pos: cute.Tensor, tmem_ptr: cute.Pointer,
                sc: cute.Tensor, qc: cute.Tensor, red: cute.Tensor, pp8: cute.Pointer, compp: cute.Tensor,
                part: cute.Tensor, pstat: cute.Tensor, kvfull: cute.Pointer,
                afull: cute.Pointer, afree: cute.Pointer, pfull: cute.Pointer, pfree: cute.Pointer,
                qfull: cute.Pointer, qcfree: cute.Pointer, ofree: cute.Pointer):
        """Thread t = key t of each tile (TMEM lane t); group g owns heads 32 g .. 32 g + 31 (TMEM columns), with its
        own named barrier 1 + g and its own value-scale references sigma_t. The per-head references (mref) and the
        rare rescale factors live in shared memory (the group's slice of red): every thread of the group computes the
        same values, thread i < 32 publishes head i's. At a segment's last tile: the epilogue (final row or partial)."""
        HC = 16                                                  # drain / rescale columns per TMEM load
        h0 = NG * g
        BAR = 1 + g
        m16 = sm100_utils.make_trivial_tiled_mma(Float8E4M3FN, cute.nvgpu.OperandMajorMode.K,
                                                cute.nvgpu.OperandMajorMode.K, Float32, tcgen05.CtaGroup.ONE, (128, HC))
        acc16 = m16.get_slice(0).make_fragment_C(m16.partition_shape_C((128, HC))).layout
        ld16 = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(HC)), Float32)
        st16 = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(HC)), Float32)
        neg = Float32(NEG)
        zero = Float32(0.0)
        rb = red.iterator + g * RED_G
        rmx = cute.make_tensor(rb, cute.make_layout((RED_G,)))
        pbase = pp8 + t * 64
        pch0 = (g ^ ((t >> 1) & 3)) << 4
        l0 = cute.make_rmem_tensor((NG,), Float32)
        l0.fill(0.0)
        lacc_v = l0.load()
        g0 = cute.make_rmem_tensor((8,), Float32)
        g0.fill(0.0)
        sg_v = g0.load()
        xs = cute.make_rmem_tensor((NG,), Float32)
        m, i, nt = walk_start(pre, m0, w0)
        s = Int32(0)
        cnt_m = Int32(0)
        for gt in cutlass.range(w0, w1):
            j = gt - w0
            stg = j % 2
            first = (gt == w0) | (i == 0)
            last = (gt == w1 - 1) | (i == nt - 1)
            lacc = cute.make_rmem_tensor((NG,), Float32)
            lacc.store(lacc_v)
            sg = cute.make_rmem_tensor((8,), Float32)
            sg.store(sg_v)
            if first:
                # a new segment: the row's count, reset the references and sums; its query constants
                pc = pos[m].to(Int32) + 1
                cnt_m = pc if pc < TOPK else Int32(TOPK)
                cute.arch.barrier(barrier_id=BAR, number_of_threads=128)    # the previous segment's reads of rmx
                if t < NG:
                    rmx[R_MR + t] = Float32(MREF0)
                if t < 8:
                    rmx[R_SG + t] = zero
                for ii in cutlass.range_constexpr(NG):
                    lacc[ii] = zero
                for q in cutlass.range_constexpr(8):
                    sg[q] = zero
                cute.arch.mbarrier_wait(qfull + (s & 1), (s // 2) & 1)
                cute.arch.barrier(barrier_id=BAR, number_of_threads=128)
            qcb = qc.iterator + (s & 1) * 2 * H
            _push("s_kvfull")
            cute.arch.mbarrier_wait(kvfull + stg, (j // 2) & 1)
            _pop()
            s4 = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((sc.iterator + (stg * T + t) * 4).align(16), cute.make_layout((4,))), s4)
            ok = i * T + t < cnt_m
            # ---- drain the five partials in order: y = s0 P0 + s1 P1 + s2 P2 + s3 P3 + R / qs, in groups (t0, t1),
            # (t2, t3), (rope): a group's TMEM loads are all in flight before ONE tcgen05.wait::ld (3 exposed load
            # latencies per tile instead of 5)
            for grp in cutlass.range_constexpr(len(DRAIN_GROUPS)):
                qs_ = DRAIN_GROUPS[grp]
                tRs = []
                for q in qs_:
                    pi = j * 5 + q
                    slot = pi % 4
                    _push("s_afull")
                    cute.arch.mbarrier_wait(afull + slot, (pi // 4) & 1)
                    _pop()
                    a = cute.make_tensor(tmem_ptr + (slot * H + h0), acc16)
                    thr = tcgen05.make_tmem_copy(ld16, a).get_slice(t)
                    tR = cute.make_rmem_tensor(thr.partition_D(cute.make_identity_tensor(a.shape)).shape, Float32)
                    cute.copy(thr, thr.partition_S(a), tR)
                    tRs.append(tR)
                cute.arch.fence_view_async_tmem_load()
                cute.arch.sync_warp()
                if lane == 0:
                    for q in qs_:
                        cute.arch.mbarrier_arrive(afree + (j * 5 + q) % 4)
                for qi_ in cutlass.range_constexpr(len(qs_)):
                    q = qs_[qi_]
                    tR = tRs[qi_]
                    if cutlass.const_expr(q == 4):
                        for i4 in cutlass.range_constexpr(HC // 4):
                            qi = cute.make_rmem_tensor((4,), Float32)
                            cute.autovec_copy(cute.make_tensor((qcb + (H + h0 + i4 * 4)).align(16),
                                                               cute.make_layout((4,))), qi)
                            for u in cutlass.range_constexpr(4):
                                ii = i4 * 4 + u
                                xs[ii] = xs[ii] + tR[i4 * 4 + u] * qi[u]
                    else:
                        sq = s4[q]
                        for i2 in cutlass.range_constexpr(HC // 2):
                            ii = 2 * i2
                            if cutlass.const_expr(q == 0):
                                xs[ii], xs[ii + 1] = cute.arch.mul_packed_f32x2((tR[2 * i2], tR[2 * i2 + 1]), (sq, sq))
                            else:
                                xs[ii], xs[ii + 1] = cute.arch.fma_packed_f32x2((tR[2 * i2], tR[2 * i2 + 1]), (sq, sq),
                                                                                (xs[ii], xs[ii + 1]))
            # ---- logits (log2 units), the lazy reference check (and the value-scale references)
            _push("s_logit")
            over = Int32(0)
            for i4 in cutlass.range_constexpr(NG // 4):
                q4 = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((qcb + (h0 + i4 * 4)).align(16), cute.make_layout((4,))), q4)
                r4 = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((rb + (R_MR + i4 * 4)).align(16), cute.make_layout((4,))), r4)
                for u in cutlass.range_constexpr(4):
                    ii = i4 * 4 + u
                    x = Float32(cutlass.select_(ok, xs[ii] * q4[u], neg))
                    xs[ii] = x
                    if x > r4[u] + Float32(TAU):
                        over = Int32(1)
            for q in cutlass.range_constexpr(4):
                if ok & (s4[q] > sg[q]):
                    over = Int32(1)
            anyo = bar_or(over, BAR, 128)
            _pop()
            if anyo != 0:
                # exact per-head tile maxima and per-tile scale maxima of the group; new references
                for ii in cutlass.range_constexpr(NG):
                    wm = cute.arch.warp_redux_sync(xs[ii], "fmax")
                    if lane == 0:
                        rmx[R_MX + ii * 4 + wq] = wm
                for q in cutlass.range_constexpr(4):
                    sq = s4[q] if ok else zero
                    wm = cute.arch.warp_redux_sync(sq, "fmax")
                    if lane == 0:
                        rmx[R_SM + q * 4 + wq] = wm
                cute.arch.barrier(barrier_id=BAR, number_of_threads=128)
                # thread t < NG decides head t (its new reference and rescale factor), thread NG + q the value-scale
                # reference of block q; each is the only reader and writer of its slots here (the old references were
                # last read by the logit check, before bar_or), then everyone reloads the published values
                rz = Int32(0)
                if t < NG:
                    r4 = cute.make_rmem_tensor((4,), Float32)
                    cute.autovec_copy(cute.make_tensor((rb + (R_MX + t * 4)).align(16), cute.make_layout((4,))), r4)
                    tm = cute.arch.fmax(cute.arch.fmax(r4[0], r4[1]), cute.arch.fmax(r4[2], r4[3]))
                    mo_ = rmx[R_MR + t]
                    al = Float32(1.0)
                    nm = mo_
                    if tm > mo_ + Float32(TAU):
                        al = cute.math.exp2(mo_ - tm)
                        nm = tm
                        if mo_ > Float32(MREF0 * 0.5):
                            rz = Int32(1)
                    rmx[R_AL + t] = al
                    rmx[R_MR + t] = nm
                elif t < NG + 4:
                    q = t - NG
                    r4 = cute.make_rmem_tensor((4,), Float32)
                    cute.autovec_copy(cute.make_tensor((rb + (R_SM + q * 4)).align(16), cute.make_layout((4,))), r4)
                    tsg = cute.arch.fmax(cute.arch.fmax(r4[0], r4[1]), cute.arch.fmax(r4[2], r4[3]))
                    sgq = rmx[R_SG + q]                                     # the current sigma_q, 1 / sigma_q
                    inv = rmx[R_SG + 4 + q]
                    be = Float32(1.0)
                    ns = sgq
                    if tsg > sgq:
                        ns = tsg * Float32(SIG_HEAD)
                        if sgq > zero:
                            rz = Int32(1)
                        be = sgq / ns
                        inv = Float32(1.0) / ns
                    rmx[R_BE + q] = be
                    rmx[R_SG + q] = ns
                    rmx[R_SG + 4 + q] = inv
                anyr = bar_or(rz, BAR, 128)                                 # mref / alpha / beta / sigma published
                for i4 in cutlass.range_constexpr(NG // 4):
                    a4 = cute.make_rmem_tensor((4,), Float32)
                    cute.autovec_copy(cute.make_tensor((rb + (R_AL + i4 * 4)).align(16), cute.make_layout((4,))), a4)
                    for u in cutlass.range_constexpr(4):
                        lacc[i4 * 4 + u] = lacc[i4 * 4 + u] * a4[u]
                for h in cutlass.range_constexpr(2):
                    g4 = cute.make_rmem_tensor((4,), Float32)
                    cute.autovec_copy(cute.make_tensor((rb + (R_SG + h * 4)).align(16), cute.make_layout((4,))), g4)
                    for u in cutlass.range_constexpr(4):
                        sg[h * 4 + u] = g4[u]
                if anyr != 0:
                    if not first:
                        # O^T holds the segment's tiles < j: wait for tile j - 1's values, rescale this group's
                        # columns in TMEM
                        cute.arch.mbarrier_wait(pfree, (j - 1) & 1)
                        for cblk in cutlass.range(4):
                            bc = rmx[R_BE + cblk]
                            for hb in cutlass.range(NG // HC):
                                ao = cute.make_tensor(tmem_ptr + (4 * H + cblk * H + h0 + hb * HC), acc16)
                                tho = tcgen05.make_tmem_copy(ld16, ao).get_slice(t)
                                tso = tcgen05.make_tmem_copy(st16, ao).get_slice(t)
                                rO = cute.make_rmem_tensor(tho.partition_D(cute.make_identity_tensor(ao.shape)).shape,
                                                           Float32)
                                cute.copy(tho, tho.partition_S(ao), rO)
                                for ii in cutlass.range_constexpr(HC):
                                    rO[ii] = rO[ii] * (rmx[R_AL + hb * HC + ii] * bc)
                                cute.copy(tso, rO, tso.partition_D(ao))
                        cute.arch.fence_view_async_tmem_store()
            # ---- probabilities; the four scaled FP8 operands P'_c[k, h] = p s_c / sigma_c
            _push("s_exp")
            for i4 in cutlass.range_constexpr(NG // 4):
                r4 = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((rb + (R_MR + i4 * 4)).align(16), cute.make_layout((4,))), r4)
                for u in cutlass.range_constexpr(4):
                    ii = i4 * 4 + u
                    pv = cute.math.exp2(xs[ii] - r4[u] + Float32(BETA))
                    lacc[ii] = lacc[ii] + pv
                    xs[ii] = pv
            _pop()
            _push("s_pfree")
            if j > 0:
                cute.arch.mbarrier_wait(pfree, (j - 1) & 1)          # PV(j - 1) has read the operands
            _pop()
            _push("s_pstore")
            for cblk in cutlass.range_constexpr(4):
                f = s4[cblk] * sg[4 + cblk]
                w4 = cute.make_rmem_tensor((NG // 4,), Int32)
                for k4 in cutlass.range_constexpr(NG // 4):
                    a0, a1 = cute.arch.mul_packed_f32x2((xs[4 * k4], xs[4 * k4 + 1]), (f, f))
                    a2, a3 = cute.arch.mul_packed_f32x2((xs[4 * k4 + 2], xs[4 * k4 + 3]), (f, f))
                    w4[k4] = e4m3x4(a0, a1, a2, a3)
                cute.autovec_copy(w4, cute.make_tensor(cute.recast_ptr(pbase + (cblk * (H * T) + pch0),
                                                                       dtype=Int32).align(16),
                                                       cute.make_layout((NG // 4,))))
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(pfull)
            _pop()
            if last:
                self.epilogue(g, c, m, j, s, TT, w0, t, lane, wq, pre, tmem_ptr, rb, rmx, lacc, sg, compp, part,
                              pstat, pfree, qcfree, ofree, acc16, ld16)
                s = s + 1
            lacc_v = lacc.load()
            sg_v = sg.load()
            m, i, nt = walk_next(pre, m, i, nt, M)

    @cute.jit
    def epilogue(self, g: Int32, c: Int32, m: Int32, j: Int32, s: Int32, TT: Int32, w0: Int32, t: Int32,
                 lane: Int32, wq: Int32, pre: cute.Tensor, tmem_ptr: cute.Pointer, rb, rmx: cute.Tensor,
                 lacc: cute.Tensor, sg: cute.Tensor, compp: cute.Tensor, part: cute.Tensor,
                 pstat: cute.Tensor, pfree: cute.Pointer, qcfree: cute.Pointer,
                 ofree: cute.Pointer, acc16: cute.Layout, ld16: cute.CopyAtom):
        """The segment (row m) ends at local tile j: the row sums of the group's heads; the normalized O (thread t =
        dim t of each 128-dim block) as the final BF16 row when the row lies in this CTA alone, else as FP16 partial +
        (mref, l) into this CTA's slot (merged by MlaCombine after the launch)."""
        G = self.G
        HC = 16
        h0 = NG * g
        BAR = 1 + g
        zero = Float32(0.0)
        cute.arch.barrier(barrier_id=BAR, number_of_threads=128)
        for ii in cutlass.range_constexpr(NG):
            ws = cute.arch.warp_reduction(lacc[ii], operator.add)
            if lane == 0:
                rmx[R_MX + ii * 4 + wq] = ws
        cute.arch.barrier(barrier_id=BAR, number_of_threads=128)
        lt = Float32(0.0)
        if t < NG:
            r4 = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((rb + (R_MX + t * 4)).align(16), cute.make_layout((4,))), r4)
            lt = (r4[0] + r4[1]) + (r4[2] + r4[3])
            rmx[R_AL + t] = (Float32(1.0) / lt) if lt > zero else zero
        cute.arch.barrier(barrier_id=BAR, number_of_threads=128)
        # (TT here is the cost total T of the partition) the owners of the row's first / last tile
        pm = pre[m]
        pf = 4 * pm + BSEG * (m + 1)
        Geff = Int32(G) if Int32(G) < TT // 4 else TT // 4
        c_first = (pf * Geff) // TT
        c_last = ((pf + 4 * (pre[m + 1] - pm - 1)) * Geff) // TT
        whole = c_first == c_last
        slot = c * 2 + (Int32(1) if w0 < pm else Int32(0))
        _push("s_final")
        cute.arch.mbarrier_wait(pfree, j & 1)                    # every PV MMA of the segment is complete
        sg4 = cute.make_rmem_tensor((4,), Float32)
        for q in cutlass.range_constexpr(4):
            sg4[q] = sg[q]
        for cblk in cutlass.range(4):
            sgc = pick4(sg4, cblk)
            for hb in cutlass.range(NG // HC):
                af = cute.make_tensor(tmem_ptr + (4 * H + cblk * H + h0 + hb * HC), acc16)
                thf = tcgen05.make_tmem_copy(ld16, af).get_slice(t)
                rF = cute.make_rmem_tensor(thf.partition_D(cute.make_identity_tensor(af.shape)).shape, Float32)
                cute.copy(thf, thf.partition_S(af), rF)
                cute.arch.fence_view_async_tmem_load()
                for ii in cutlass.range_constexpr(HC):
                    hh = h0 + hb * HC + ii
                    v = rF[ii] * (sgc * rmx[R_AL + hb * HC + ii])
                    if whole:
                        compp[(m * H + hh) * LAT + cblk * 128 + t] = v.to(BFloat16)
                    else:
                        part[(Int64(slot) * H + hh) * LAT + cblk * 128 + t] = v.to(Float16)
        if (not whole) & (t < NG):
            pstat[(slot * H + h0 + t) * 2] = rmx[R_MR + t]
            pstat[(slot * H + h0 + t) * 2 + 1] = lt
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(ofree)                     # O^T read: the next segment's PV may restart it
            cute.arch.mbarrier_arrive(qcfree + (s & 1))
        _pop()


class MlaCombine:
    """Merge the split rows of MlaStreamK(G) (the rows whose tiles span several CTAs' ranges): CTA (m, hg) takes row m,
    heads 8 hg .. 8 hg + 7; per head the segment weights w_s = l_s 2^(mref_s - max) / sum, then O = sum_s w_s O_s
    (FP16 partials, in segment order) as BF16 into compp. Rows that lie in one CTA's range were written by the MLA.
    Thread t: head 8 hg + t // 16, 16-byte chunks (t % 16) + 16 k (k < 4) of its 512 dims (coalesced 256-byte runs)."""
    THREADS = 128
    HPC = 8                    # heads per CTA

    def __init__(self, G: int, rst: bool = False, nfast: bool = False):
        self.G = int(G)
        self.rst = bool(rst)          # call_rst: also re-zero the w_kc GEMM's done counter
        self.nfast = bool(nfast)

    @cute.jit
    def __call__(self, pos: cute.Tensor, compp: cute.Tensor, part: cute.Tensor, pstat: cute.Tensor, M: Int32, stream):
        self.kernel(pos, compp, part, pstat, pos, M).launch(grid=[M, H // self.HPC, 1],
                                                                       block=[self.THREADS, 1, 1], stream=stream,
                                                                       use_pdl=True)

    @cute.jit
    def call_rst(self, pos: cute.Tensor, compp: cute.Tensor, part: cute.Tensor, pstat: cute.Tensor, cnt: cute.Tensor,
                 M: Int32, stream):
        """... and re-zeroes cnt[0] (the w_kc GEMM's done counter: every query-quantization CTA of the call, two
        grids back, has consumed it)."""
        self.kernel(pos, compp, part, pstat, cnt, M).launch(grid=[M, H // self.HPC, 1],
                                                                       block=[self.THREADS, 1, 1], stream=stream,
                                                                       use_pdl=True)

    @cute.kernel
    def kernel(self, pos: cute.Tensor, compp: cute.Tensor, part: cute.Tensor, pstat: cute.Tensor, cnt: cute.Tensor,
               M: Int32):
        tid, _, _ = cute.arch.thread_idx()
        m, hg, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        G = self.G

        @cute.struct
        class SharedStorage:
            red: cute.struct.Align[cute.struct.MemRange[Int32, 8], 16]

        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        red = st.red.get_tensor(cute.make_layout((8,)))
        # the stream-K partition (the MLA's formulas): tiles of rows < m and of all rows (positions: inputs)
        sb = Int32(0)
        sa = Int32(0)
        for r in cutlass.range(tid, M, self.THREADS):
            pr = pos[r].to(Int32) + 1
            pr = pr if pr < TOPK else Int32(TOPK)
            nt = (pr + T - 1) // T
            sa = sa + nt
            if r < m:
                sb = sb + nt
        sb = cute.arch.warp_reduction(sb, operator.add)
        sa = cute.arch.warp_reduction(sa, operator.add)
        if lane == 0:
            red[warp] = sb
            red[4 + warp] = sa
        cute.arch.barrier()
        pm = (red[0] + red[1]) + (red[2] + red[3])
        TT = (red[4] + red[5]) + (red[6] + red[7])
        prm = pos[m].to(Int32) + 1
        prm = prm if prm < TOPK else Int32(TOPK)
        ntm = (prm + T - 1) // T
        CT = 4 * TT + BSEG * M                                   # MlaStreamK's cost partition (owners of tiles)
        Geff = Int32(G) if Int32(G) < CT // 4 else CT // 4       # (MlaStreamK's: <= 1 CTA between a row's tiles)
        pf = 4 * pm + BSEG * (m + 1)
        c_first = (pf * Geff) // CT
        c_last = ((pf + 4 * (ntm - 1)) * Geff) // CT
        # c_first's segment of row m is its first one (slot 0) unless c_first also owns the tile before row m
        first_slot1 = Int32(0)
        if m > 0:
            if ((pf - BSEG - 4) * Geff) // CT == c_first:
                first_slot1 = Int32(1)
        cute.arch.griddepcontrol_wait()                          # the MLA's partials
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.rst):
            if (m == 0) & (hg == 0) & (tid == 0):
                cnt[0] = Int32(0)
        if c_first != c_last:
            ns = c_last - c_first + 1
            h = hg * self.HPC + tid // 16
            q = tid % 16
            if cutlass.const_expr(self.nfast):
                if ns <= NFAST:
                    # the fast path (a row split over <= NFAST CTAs, every row at bs >= 9): all segments' (mref, l) and
                    # the first half of their FP16 partials are loaded at once (predicated slots: ONE L2 latency instead
                    # of 3 ns dependent ones), the second half before the first half's arithmetic; the same formulas
                    # and summation orders as the general loop below (bitwise its output)
                    sls = []
                    for u in cutlass.range_constexpr(NFAST):
                        sls.append((c_first + Int32(u)) * 2 + (first_slot1 if u == 0 else Int32(0)))
                    pvs = []
                    for u in cutlass.range_constexpr(NFAST):
                        pv = cute.make_rmem_tensor((2,), Float32)
                        pv[0] = Float32(NEG)
                        pv[1] = Float32(0.0)
                        if Int32(u) < ns:
                            cute.autovec_copy(cute.make_tensor((pstat.iterator + (sls[u] * H + h) * 2).align(8),
                                                               cute.make_layout((2,))), pv)
                        pvs.append(pv)
                    hvs = [[None, None], [None, None]]
                    for hp in cutlass.range_constexpr(2):
                        hl = []
                        for u in cutlass.range_constexpr(NFAST):
                            hv = cute.make_rmem_tensor((16,), Float16)
                            if Int32(u) < ns:
                                for k2 in cutlass.range_constexpr(2):
                                    k = 2 * hp + k2
                                    cute.autovec_copy(
                                        cute.make_tensor((part.iterator + ((Int64(sls[u]) * H + h) * LAT
                                                                           + (q + 16 * k) * 8)).align(16),
                                                         cute.make_layout((8,))),
                                        cute.make_tensor(hv.iterator + 8 * k2, cute.make_layout((8,))))
                            hl.append(hv)
                        hvs[hp] = hl
                    mx = Float32(NEG)
                    for u in cutlass.range_constexpr(NFAST):
                        mx = cute.arch.fmax(mx, pvs[u][0])
                    den = Float32(0.0)
                    for u in cutlass.range_constexpr(NFAST):
                        if Int32(u) < ns:
                            den = den + pvs[u][1] * cute.math.exp2(pvs[u][0] - mx)
                    rden = Float32(1.0) / den
                    for hp in cutlass.range_constexpr(2):
                        acc = cute.make_rmem_tensor((16,), Float32)
                        for k in cutlass.range_constexpr(16):
                            acc[k] = Float32(0.0)
                        for u in cutlass.range_constexpr(NFAST):
                            if Int32(u) < ns:
                                w = pvs[u][1] * cute.math.exp2(pvs[u][0] - mx) * rden
                                for k in cutlass.range_constexpr(16):
                                    acc[k] = acc[k] + w * hvs[hp][u][k].to(Float32)
                        ov = cute.make_rmem_tensor((16,), BFloat16)
                        for k in cutlass.range_constexpr(16):
                            ov[k] = acc[k].to(BFloat16)
                        for k2 in cutlass.range_constexpr(2):
                            k = 2 * hp + k2
                            cute.autovec_copy(cute.make_tensor(ov.iterator + 8 * k2, cute.make_layout((8,))),
                                              cute.make_tensor((compp.iterator + ((m * H + h) * LAT + (q + 16 * k) * 8)).align(16),
                                                               cute.make_layout((8,))))
                else:
                    self.merge_loop(ns, c_first, first_slot1, h, q, m, compp, part, pstat)
            else:
                self.merge_loop(ns, c_first, first_slot1, h, q, m, compp, part, pstat)

    @cute.jit
    def merge_loop(self, ns: Int32, c_first: Int32, first_slot1: Int32, h: Int32, q: Int32, m: Int32,
                   compp: cute.Tensor, part: cute.Tensor, pstat: cute.Tensor):
        """The general merge of a row split over ns segments (segment by segment)."""
        if True:
            mx = Float32(NEG)
            for si in cutlass.range(ns):
                cc = c_first + si
                sl = cc * 2 + (first_slot1 if cc == c_first else Int32(0))
                mx = cute.arch.fmax(mx, pstat[(sl * H + h) * 2])
            den = Float32(0.0)
            for si in cutlass.range(ns):
                cc = c_first + si
                sl = cc * 2 + (first_slot1 if cc == c_first else Int32(0))
                den = den + pstat[(sl * H + h) * 2 + 1] * cute.math.exp2(pstat[(sl * H + h) * 2] - mx)
            rden = Float32(1.0) / den
            acc = cute.make_rmem_tensor((32,), Float32)
            for k in cutlass.range_constexpr(32):
                acc[k] = Float32(0.0)
            hv = cute.make_rmem_tensor((32,), Float16)
            for si in cutlass.range(ns):
                cc = c_first + si
                sl = cc * 2 + (first_slot1 if cc == c_first else Int32(0))
                w = pstat[(sl * H + h) * 2 + 1] * cute.math.exp2(pstat[(sl * H + h) * 2] - mx) * rden
                for k in cutlass.range_constexpr(4):
                    cute.autovec_copy(cute.make_tensor((part.iterator + ((Int64(sl) * H + h) * LAT + (q + 16 * k) * 8)).align(16),
                                                       cute.make_layout((8,))),
                                      cute.make_tensor(hv.iterator + 8 * k, cute.make_layout((8,))))
                for k in cutlass.range_constexpr(32):
                    acc[k] = acc[k] + w * hv[k].to(Float32)
            ov = cute.make_rmem_tensor((32,), BFloat16)
            for k in cutlass.range_constexpr(32):
                ov[k] = acc[k].to(BFloat16)
            for k in cutlass.range_constexpr(4):
                cute.autovec_copy(cute.make_tensor(ov.iterator + 8 * k, cute.make_layout((8,))),
                                  cute.make_tensor((compp.iterator + ((m * H + h) * LAT + (q + 16 * k) * 8)).align(16),
                                                   cute.make_layout((8,))))


class MlaCombineF:
    """MlaCombine for small widths (every row split into many segments, the merge on the critical path): every
    segment's (mref, l) loaded at once, then the FP16 partials in groups of 6 segments with all loads in flight (one
    L2 latency per group instead of three per segment). Merge the split rows of MlaStreamK(G) (the rows whose tiles span several CTAs' ranges): CTA (m, hg) takes row m,
    heads 8 hg .. 8 hg + 7; per head the segment weights w_s = l_s 2^(mref_s - max) / sum, then O = sum_s w_s O_s
    (FP16 partials, in segment order) as BF16 into compp. Rows that lie in one CTA's range were written by the MLA.
    Thread t: head 8 hg + t // 16, 16-byte chunks (t % 16) + 16 k (k < 4) of its 512 dims (coalesced 256-byte runs)."""
    THREADS = 128
    HPC = 8                    # heads per CTA

    def __init__(self, G: int, rst: bool = False):
        self.G = int(G)
        self.rst = bool(rst)          # call_rst: also re-zero the w_kc GEMM's done counter

    @cute.jit
    def __call__(self, pos: cute.Tensor, compp: cute.Tensor, part: cute.Tensor, pstat: cute.Tensor, M: Int32, stream):
        self.kernel(pos, compp, part, pstat, pos, M).launch(grid=[M, H // self.HPC, 1],
                                                                       block=[self.THREADS, 1, 1], stream=stream,
                                                                       use_pdl=True)

    @cute.jit
    def call_rst(self, pos: cute.Tensor, compp: cute.Tensor, part: cute.Tensor, pstat: cute.Tensor, cnt: cute.Tensor,
                 M: Int32, stream):
        """... and re-zeroes cnt[0] (the w_kc GEMM's done counter: every query-quantization CTA of the call, two
        grids back, has consumed it)."""
        self.kernel(pos, compp, part, pstat, cnt, M).launch(grid=[M, H // self.HPC, 1],
                                                                       block=[self.THREADS, 1, 1], stream=stream,
                                                                       use_pdl=True)

    @cute.kernel
    def kernel(self, pos: cute.Tensor, compp: cute.Tensor, part: cute.Tensor, pstat: cute.Tensor, cnt: cute.Tensor,
               M: Int32):
        tid, _, _ = cute.arch.thread_idx()
        m, hg, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        G = self.G

        @cute.struct
        class SharedStorage:
            red: cute.struct.Align[cute.struct.MemRange[Int32, 8], 16]

        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        red = st.red.get_tensor(cute.make_layout((8,)))
        # the stream-K partition (the MLA's formulas): tiles of rows < m and of all rows (positions: inputs)
        sb = Int32(0)
        sa = Int32(0)
        for r in cutlass.range(tid, M, self.THREADS):
            pr = pos[r].to(Int32) + 1
            pr = pr if pr < TOPK else Int32(TOPK)
            nt = (pr + T - 1) // T
            sa = sa + nt
            if r < m:
                sb = sb + nt
        sb = cute.arch.warp_reduction(sb, operator.add)
        sa = cute.arch.warp_reduction(sa, operator.add)
        if lane == 0:
            red[warp] = sb
            red[4 + warp] = sa
        cute.arch.barrier()
        pm = (red[0] + red[1]) + (red[2] + red[3])
        TT = (red[4] + red[5]) + (red[6] + red[7])
        prm = pos[m].to(Int32) + 1
        prm = prm if prm < TOPK else Int32(TOPK)
        ntm = (prm + T - 1) // T
        CT = 4 * TT + BSEG * M                                   # MlaStreamK's cost partition (owners of tiles)
        Geff = Int32(G) if Int32(G) < CT // 4 else CT // 4       # (MlaStreamK's: <= 1 CTA between a row's tiles)
        pf = 4 * pm + BSEG * (m + 1)
        c_first = (pf * Geff) // CT
        c_last = ((pf + 4 * (ntm - 1)) * Geff) // CT
        # c_first's segment of row m is its first one (slot 0) unless c_first also owns the tile before row m
        first_slot1 = Int32(0)
        if m > 0:
            if ((pf - BSEG - 4) * Geff) // CT == c_first:
                first_slot1 = Int32(1)
        cute.arch.griddepcontrol_wait()                          # the MLA's partials
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.rst):
            if (m == 0) & (hg == 0) & (tid == 0):
                cnt[0] = Int32(0)
        if c_first != c_last:
            ns = c_last - c_first + 1
            h = hg * self.HPC + tid // 16
            q = tid % 16
            # every segment's (mref, l) in registers first (NSEGMAX predicated slots: one load latency, not 3 ns
            # dependent ones), then the FP16 partials in groups of CG segments with all their loads in flight
            mr = []
            lr = []
            mx = Float32(NEG)
            for si in cutlass.range_constexpr(NSEGMAX):
                pv = cute.make_rmem_tensor((2,), Float32)
                pv[0] = Float32(NEG)
                pv[1] = Float32(0.0)
                if Int32(si) < ns:
                    cc = c_first + Int32(si)
                    sl = cc * 2 + (first_slot1 if cc == c_first else Int32(0))
                    cute.autovec_copy(cute.make_tensor((pstat.iterator + (sl * H + h) * 2).align(8),
                                                       cute.make_layout((2,))), pv)
                mr.append(pv[0])
                lr.append(pv[1])
                mx = cute.arch.fmax(mx, pv[0])
            den = Float32(0.0)
            ws = []
            for si in cutlass.range_constexpr(NSEGMAX):
                e = lr[si] * cute.math.exp2(mr[si] - mx)
                ws.append(e)
                den = den + e
            rden = Float32(1.0) / den
            acc = cute.make_rmem_tensor((32,), Float32)
            for k in cutlass.range_constexpr(32):
                acc[k] = Float32(0.0)
            CG = 6
            for g0 in cutlass.range_constexpr(0, NSEGMAX, CG):
                if Int32(g0) < ns:
                    hvs = []
                    for u in cutlass.range_constexpr(CG):
                        si = g0 + u
                        hv = cute.make_rmem_tensor((32,), Float16)
                        if Int32(si) < ns:
                            cc = c_first + Int32(si)
                            sl = cc * 2 + (first_slot1 if cc == c_first else Int32(0))
                            for k in cutlass.range_constexpr(4):
                                cute.autovec_copy(cute.make_tensor((part.iterator + ((Int64(sl) * H + h) * LAT + (q + 16 * k) * 8)).align(16),
                                                                   cute.make_layout((8,))),
                                                  cute.make_tensor(hv.iterator + 8 * k, cute.make_layout((8,))))
                        hvs.append(hv)
                    for u in cutlass.range_constexpr(CG):
                        si = g0 + u
                        if Int32(si) < ns:                # (an unloaded register block may hold any bits)
                            w = ws[si] * rden
                            for k in cutlass.range_constexpr(32):
                                acc[k] = acc[k] + w * hvs[u][k].to(Float32)
            ov = cute.make_rmem_tensor((32,), BFloat16)
            for k in cutlass.range_constexpr(32):
                ov[k] = acc[k].to(BFloat16)
            for k in cutlass.range_constexpr(4):
                cute.autovec_copy(cute.make_tensor(ov.iterator + 8 * k, cute.make_layout((8,))),
                                  cute.make_tensor((compp.iterator + ((m * H + h) * LAT + (q + 16 * k) * 8)).align(16),
                                                   cute.make_layout((8,))))
