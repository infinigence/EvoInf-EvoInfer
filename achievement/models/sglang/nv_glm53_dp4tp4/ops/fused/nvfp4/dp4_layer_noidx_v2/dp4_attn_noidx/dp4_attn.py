"""The sparse MLA of one verify row: warp-specialized tcgen05 pipeline over the row's selected slots.

    AttnRow   grid (ns, M): CTA (s, m) owns stages [s T / ns, (s + 1) T / ns) of row m's T = 2048 / 64 selection
              stages (64 keys each) and all 64 heads of the row (query q = head q). Inputs per call:
                qy      BF16 [M, 64, 576]: q_abs = q_nope W_kc (512) | rope(q_pe) (64)   (the kc GEMM's output)
                shadow  [slots, 512] e4m3: the selected keys' latent at the layer scale sigma_g (KVPrep)
                kv      the pool [slots, 656]: the RoPE part (BF16, bytes 528 .. 655) is read in place
                sel     int32 [M, 2048] physical slots, -1 = padding (masked, anywhere in the row)

Output: ns == 1: out [M, 64, 512] BF16 = O directly. ns > 1: partial [M, ns, 64, 512] BF16 (unnormalized, 448 sum e V8)
and stats [M, ns, 64, 2] = (max logit, 448 sum e); the last-arriving CTA of the row (acq_rel counter, re-armed to 0)
merges: out = sigma_g sum_c w_c part_c / sum_c w_c l_c, w_c = exp(m_c - M).
"""
from __future__ import annotations

import math
import os

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.experimental import iket as _iket
from cutlass.cute.nvgpu import tcgen05
from cutlass._mlir.dialects import cute_nvgpu as _cnv
from cutlass.base_dsl import dsl_user_op
from cutlass.cute.nvgpu import cpasync as _cpa
from cutlass.cute.nvgpu.cpasync.copy import CopyBulkTensorTileG2SNonExecTrait

IKET = False
NOGATHER = False                                # diagnostics only: producers skip the copies (wrong output)
NOMMA = False                                   # diagnostics only: no tcgen05.mma (commits only; wrong output)
NOMATH = False                                  # diagnostics only: softmax skips the max / exp / pack math
NOQSETUP = False                                # diagnostics only: no Q load / conversion (wrong output)
NOMERGE = False                                 # diagnostics only: the last arriver skips the merge (wrong output)
QCG = os.environ.get('DP4_ATTN_QCG', '0') == '1'   # diagnostics: the Q loads bypass L1 (ld.global.cg)

KEYS = 64                                       # keys per stage
QTMEM = os.environ.get('DP4_ATTN_QTMEM', '1') == '1'
NST = 5 if QTMEM else 4                         # ring stages
NSB = 2 if QTMEM else 4                         # S buffers (TMEM NSB x 64 + O^T 256 [+ Q8 128] = 512 columns)
NPS = 2 if QTMEM else 4                         # P slots (NPS / 2 buffers x 2 halves): P(j) waits for PV(j - NPS) only
QT_COLS = 128                                   # QTMEM: 64 queries x 512 e4m3, K-major: 32 columns per 128 K elements
TAU = 3.0                                       # lazy rescale headroom (log2 units): P' = 448 2^-TAU 2^(s - m_ref)
TOPK = 2048
HEADS = 64
LAT = 512
QW = 576                                        # qy row per head: 512 q_abs + 64 rope (BF16)
SH_ROW = 512                                    # shadow row bytes
KV_ROW = 656                                    # pool row bytes; the rope at 528
ROPE_OFF = 528
BLOCKS = 5
BLK = KEYS * 128                                # 8 KB: one 128-byte column block of a stage
KBUF = BLOCKS * BLK                             # 40 KB: one stage
QBLOCK = HEADS * 128                            # 8 KB: one column block of the Q tile
QBLOCKS = 1 if QTMEM else BLOCKS                # Q blocks in shared memory (QTMEM: the BF16 rope block only)
SMW, CRW, PRW = 0, 4, 8                         # first softmax / correction / producer warp
NPROD = 4                                       # producer warps
MMAW = PRW + NPROD                              # the MMA warp
NEG_BIG = -3.0e38
LOG2E = 1.4426950408889634
LOG2_448 = math.log2(448.0)
RHO_FLOOR = 1e-20
FENCE_BEFORE = "tcgen05.fence::before_thread_sync;"
FENCE_AFTER = "tcgen05.fence::after_thread_sync;"
DESC_HI = 0x40004040                            # smem descriptor bits 32..63: SBO 1024 B, version 1, SWIZZLE_128B
LBO_K = 0x10000                                 # K-major descriptors: LBO field 1; MN-major: 0
UMMA = ("{\n.reg .pred p;\n.reg .b64 da, db;\n"
        "mov.b64 da, {{$r1}, %s};\nmov.b64 db, {{$r2}, %s};\n"
        "setp.ne.b32 p, {$r3}, 0;\n"
        "tcgen05.mma.cta_group::1.kind::%s [{$r0}], da, db, %s, p;\n}")
UMMA_TA = ("{\n.reg .pred p;\n.reg .b64 db;\n"
           "mov.b64 db, {{$r2}, %s};\n"
           "setp.ne.b32 p, {$r3}, 0;\n"
           "tcgen05.mma.cta_group::1.kind::%s [{$r0}], [{$r1}], db, %s, p;\n}")
EX2_FTZ = "ex2.approx.ftz.f32 {$w0}, {$r0};"
RCP_APPROX = "rcp.approx.ftz.f32 {$w0}, {$r0};"
Q_SCALES = ("{\n.reg .b32 bits, ex, mb, qb, rb;\n.reg .f32 m, nm, y0, e1, y1, q0, r, q1, p0, pr, p1;\n"
            "mov.b32 bits, {$r0};\nand.b32 ex, bits, 0x7F800000;\nand.b32 mb, bits, 0x007FFFFF;\n"
            "or.b32 mb, mb, 0x3F800000;\nmov.b32 m, mb;\nsub.s32 ex, ex, 0x3F800000;\nneg.f32 nm, m;\n"
            "rcp.approx.ftz.f32 y0, m;\nfma.rn.f32 e1, nm, y0, 0f3F800000;\nfma.rn.f32 y1, e1, y0, y0;\n"
            "mul.rn.f32 q0, y1, 0f43E00000;\nfma.rn.f32 r, nm, q0, 0f43E00000;\nfma.rn.f32 q1, r, y1, q0;\n"
            "mov.b32 qb, q1;\nsub.s32 qb, qb, ex;\nmov.b32 {$w0}, qb;\n"
            "mul.rn.f32 p0, m, 0f3B124925;\nfma.rn.f32 pr, p0, 0fC3E00000, m;\nfma.rn.f32 p1, pr, 0f3B124925, p0;\n"
            "mov.b32 rb, p1;\nadd.s32 rb, rb, ex;\nmov.b32 {$w1}, rb;\n}")
PACK4_E4M3 = ("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0};\n"
              "cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2};\nmov.b32 {$w0}, {lo, hi};\n}")
PACK_BF16X2 = "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};"
UNPACK_BF16X2 = "{\n.reg .b32 l, h;\nshl.b32 l, {$r0}, 16;\nand.b32 h, {$r0}, 0xFFFF0000;\nmov.b32 {$w0}, l;\nmov.b32 {$w1}, h;\n}"
LDG_V4_B32 = "ld.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
LDG_CG_V4_B32 = "ld.global.cg.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
CP_ASYNC = "cp.async.cg.shared.global [{$r0}], [{$r1}], 16;"
CP_ASYNC_ARRIVE = "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [{$r0}];"
PRMT_LO = "prmt.b32 {$w0}, {$r0}, {$r1}, 0x5140;"   # [a0 b0 a1 b1]
# on-the-fly re-quantization (otf): KVPrep's arithmetic -- one word of four E4M3 bytes x an f16x2 ratio -> four E4M3
# bytes (e4m3 -> f16 exact, one f16 rounding, satfinite), the ratio s_t / sigma_g rounded once to f16
SCALE4_E4M3 = ("{\n.reg .b16 b0, b1, c0, c1;\n.reg .b32 h0, h1;\n.reg .f16x2 f0, f1, r;\n"
               "mov.b32 {b0, b1}, {$r0};\nmov.b32 r, {$r1};\n"
               "cvt.rn.f16x2.e4m3x2 h0, b0;\ncvt.rn.f16x2.e4m3x2 h1, b1;\n"
               "mov.b32 f0, h0;\nmov.b32 f1, h1;\nmul.rn.f16x2 f0, f0, r;\nmul.rn.f16x2 f1, f1, r;\n"
               "cvt.rn.satfinite.e4m3x2.f16x2 c0, f0;\ncvt.rn.satfinite.e4m3x2.f16x2 c1, f1;\n"
               "mov.b32 {$w0}, {c0, c1};\n}")
PACK_F16X2_SAME = "{\n.reg .b16 h;\ncvt.rn.f16.f32 h, {$r0};\nmov.b32 {$w0}, {h, h};\n}"
LDG_NC_V4_F32 = "ld.global.nc.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
LDS_V4 = "ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
STS_V4 = "st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};"
GATHER4 = ('cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes '
           '[{$r0}], [{$r1}, {{$r2}, {$r3}, {$r4}, {$r5}, {$r6}}], [{$r7}];')


@dsl_user_op
def gather4_atom(data, *, loc=None, ip=None):
    """gather4 TMA atom over data = the (cols, rows) col-major view of a row-major [rows, cols] byte tensor: box 128
    bytes x 4 rows, SWIZZLE_128B (the K stage's layout: row k at k 128, chunk c at (c ^ k % 8) 16)."""
    shared = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0,
                                       cute.make_layout((128, 4), stride=(1, 128)))
    indices = cute.make_layout(data.shape, stride=(0, 1), loc=loc, ip=ip)
    vmap = cute.composition(cute.make_identity_layout(data.shape, loc=loc, ip=ip), (128, 4), loc=loc, ip=ip)
    atom, _ = _cnv.atom_make_non_exec_2d_gather4_tma_load(
        data.value, indices, shared.value, vmap, _cnv.GatherScatterTmaLoadEnum.sm_100, num_multicast=1, loc=loc,
        ip=ip)
    return cute.CopyAtom(_cpa.CopyBulkTensorTileG2SOp(), CopyBulkTensorTileG2SNonExecTrait(atom))


@dsl_user_op
def atom_desc_addr(atom, *, loc=None, ip=None):
    pointer_type = cute.make_ptr(Int32, 0, cute.AddressSpace.generic, assumed_align=64, loc=loc, ip=ip).type
    executable = _cnv.atom_make_exec_tma(atom._trait.value, loc=loc, ip=ip)
    return _cnv.get_tma_desc_addr(pointer_type, executable, loc=loc, ip=ip).toint(loc=loc, ip=ip)
PRMT_HI = "prmt.b32 {$w0}, {$r0}, {$r1}, 0x7362;"   # [a2 b2 a3 b3]


def idesc(kind: str, M: int, N: int, a_mn: bool = False) -> int:
    """tcgen05 instruction descriptor: D F32; A / B E4M3 (f8f6f4) or BF16 (f16); B K-major; A K- or MN-major."""
    d = (1 << 4) | (int(a_mn) << 15) | ((N >> 3) << 17) | ((M >> 4) << 24)
    if kind == "f16":
        d |= (1 << 7) | (1 << 10)
    return d


@cute.jit
def umma(tmem: Int32, a_lo: Int32, b_lo: Int32, acc: Int32, kind: cutlass.Constexpr[str],
         idsc: cutlass.Constexpr[int]):
    if cutlass.const_expr(not NOMMA):
        cute.arch.inline_ptx(UMMA % (hex(DESC_HI), hex(DESC_HI), kind, hex(idsc)), read_only_args=[tmem, a_lo, b_lo, acc])


@cute.jit
def umma_ta(tmem: Int32, a_tmem: Int32, b_lo: Int32, acc: Int32, kind: cutlass.Constexpr[str],
            idsc: cutlass.Constexpr[int]):
    """tcgen05.mma with the A operand in tensor memory (a_tmem: lane 0's address of its first column)."""
    if cutlass.const_expr(not NOMMA):
        cute.arch.inline_ptx(UMMA_TA % (hex(DESC_HI), kind, hex(idsc)), read_only_args=[tmem, a_tmem, b_lo, acc])


@cute.jit
def sw128(lin: Int32) -> Int32:
    return lin ^ ((lin & Int32(0x380)) >> 3)


@cute.jit
def bfind(x: Int32) -> Int32:
    """Position of the most significant set bit of x, -1 if x == 0."""
    return cute.arch.inline_ptx("bfind.u32 {$w0}, {$r0};", write_only_types=[Int32], read_only_args=[x])


class AttnRow:
    def __init__(self, ns: int, scale: float, pf_o: int = 0, pf_v: bool = False, o_rows: int = 6144,
                 o_k: int = 16384, o_splits: int = 2, v_bytes: int = 64 * 256 * 512 * 2, late_wait: bool = False,
                 pf_blk: int = 0, o_ksplit: int = 3, pmerge: bool = False, otf: bool = False, tma: bool = False,
                 qfast: bool = False, whole_rows: int = 0):
        """pf_o: bytes of every o_proj row-split stream (row n, split s: the bytes o_proj's split-K CTA reads first)
        prefetched into L2 by this kernel; pf_v: the whole w_vc too. The attention leaves DRAM mostly idle (its working
        set is L2-resident) while the two GEMMs after it are DRAM-bound."""
        assert pf_o % 16 == 0 and pf_o <= o_k * 2 // o_splits
        self.pf_o, self.pf_v = pf_o, pf_v
        # pf_blk: the first pf_blk 16 KB blocks of every (128-row tile, K split) stream of the BLOCKED o_proj weights
        # (dp4_gemm2.block_weight: tile t's k-block kt at (t KT + kt) 16 KB; split s starts at k-block s KT // ksplit),
        # block-major (every stream's first block, then every stream's second, ...)
        self.pf_blk, self.o_ksplit, self.o_k = pf_blk, o_ksplit, o_k
        # pmerge (ns > 1): every split CTA of a row merges 1 / ns of the row's output once the row's ns partials are
        # complete (a cumulative arrival counter per row: the call's target is the next multiple of ns above the
        # CTA's arrival index, never re-armed) -- instead of the last arriver merging all of it alone (1 MB of
        # partials at ns 16)
        self.pmerge = pmerge
        # otf: the producers gather the raw pool latent (and its 4 tile scales) instead of KVPrep's shadow rows and
        # re-quantize their chunks to sigma_g in shared memory one stage later (KVPrep's arithmetic, same bits): no
        # KVPrep, whose ~1 KB of HBM traffic per distinct selected slot slowed the projection GEMMs beside it
        self.otf = otf
        self.tma = tma
        assert not (otf and tma)
        self.qfast = qfast
        # late_wait (a second launch after an attention launch over other rows): the Q setup does not wait for the
        # preceding grid (whose own wait covered kc); every CTA waits for it just before exiting instead, so this grid
        # completes after it (the next kernel's PDL wait covers both launches)
        self.late_wait = late_wait
        self.o_rows, self.o_seg, self.o_splits, self.v_bytes = o_rows, o_k * 2 // o_splits, o_splits, v_bytes
        self.ns = ns
        self.whole_rows = whole_rows
        self.T = TOPK // KEYS                              # 32 stages per row
        assert 1 <= ns <= self.T
        self.tmax = self.T if whole_rows else (self.T + ns - 1) // ns
        self.ent = self.tmax * KEYS                        # entries per CTA (max)
        self.nwords = self.ent // 32
        self.scale = float(scale)
        self.threads = (MMAW + 1) * 32
        self.NQ = HEADS
        self.s_cols = KEYS                                 # one S buffer: M 64 x N 64
        self.o_base = NSB * self.s_cols                    # O^T: 4 latent tiles x 64 queries
        self.q_base = self.o_base + 4 * self.NQ            # QTMEM: the FP8 Q tile's 128 columns
        self.tmem_cols = 512
        assert (not QTMEM) or self.q_base + QT_COLS <= self.tmem_cols
        self.id_qk8 = idesc("f8f6f4", 64, KEYS)
        self.id_qk16 = idesc("f16", 64, KEYS)
        self.id_pv = idesc("f8f6f4", 128, self.NQ, a_mn=True)
        self.smem_bytes = (NST * KBUF + QBLOCKS * QBLOCK + NPS // 2 * self.NQ * 128 + self.nwords * 4 + 2 * 64 * 4
                           + 2 * 64 * 4 + 64 * 4 * 3 + 2 * 4 * 4 + 32 * 8 + 64 + 3 * 1024 + 256)
        if otf:
            self.smem_bytes += NST * KEYS * 16                   # the stages' tile-scale fields (otf)
        assert self.smem_bytes <= 232448, self.smem_bytes

    @cute.jit
    def __call__(self, qy: cute.Tensor, shadow: cute.Tensor, kv: cute.Tensor, slots: Int32, sel: cute.Tensor,
                 part: cute.Tensor, stats: cute.Tensor, cnt: cute.Tensor, out: cute.Tensor, epoch: cute.Tensor,
                 pfo: cute.Tensor, pfv: cute.Tensor, sigma_g: Float32, rows: Int32, m0: Int32, stream):
        a_sh = gather4_atom(cute.make_tensor(shadow.iterator, cute.make_layout((SH_ROW, slots), stride=(1, SH_ROW))))
        a_kv = gather4_atom(cute.make_tensor(kv.iterator, cute.make_layout((KV_ROW, slots), stride=(1, KV_ROW))))
        grid_shape = (self.ns, rows, 1)
        if cutlass.const_expr(self.whole_rows > 0):
            grid_shape = (1, self.whole_rows + (rows - self.whole_rows) * self.ns, 1)
        self.kernel(qy, shadow, kv, sel, part, stats, cnt, out, epoch, pfo, pfv, sigma_g, m0, a_sh, a_kv).launch(
            grid=grid_shape, block=[self.threads, 1, 1], smem=self.smem_bytes, stream=stream, use_pdl=True,
            min_blocks_per_mp=1)

    @cute.jit
    def issue_s(self, j, tmem_base, full, s_free, s_full):
        """S(j) = Q . K(j)^T into S buffer j % NSB once stage j's rows landed and S(j - NSB) was read out."""
        st = j % NST
        par = j % NSB
        if cutlass.const_expr(IKET):
            _iket.range_push("mm_full")
        cute.arch.mbarrier_wait(full + st, (j // NST) % 2)
        # consumer-side proxy fence: the producers' cp.async writes (generic proxy) -> the MMA (async proxy)
        cute.arch.fence_proxy("async.shared", space="cta")
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mm_sfree")
        if j >= NSB:
            cute.arch.mbarrier_wait(s_free + par, ((j - NSB) // NSB) % 2)
        if cutlass.const_expr(IKET):
            _iket.range_pop()
        cute.arch.inline_ptx(FENCE_AFTER)
        tmem = tmem_base[0]
        kdesc = tmem_base[1] + st * (KBUF // 16)
        qdesc = tmem_base[2]
        with cute.arch.elect_one():
            for bb in cutlass.range_constexpr(BLOCKS):
                for ks in cutlass.range_constexpr(4):
                    if cutlass.const_expr(bb < BLOCKS - 1):
                        if cutlass.const_expr(QTMEM):
                            # A = Q8 in tensor memory: block bb's 128 K elements at columns q_base + 32 bb, K step 8
                            umma_ta(tmem + par * self.s_cols, tmem + (self.q_base + bb * 32 + ks * 8),
                                    kdesc + (bb * BLK + ks * 32) // 16,
                                    Int32(0 if (bb == 0 and ks == 0) else 1), "f8f6f4", self.id_qk8)
                        else:
                            umma(tmem + par * self.s_cols, qdesc + (bb * QBLOCK + ks * 32) // 16,
                                 kdesc + (bb * BLK + ks * 32) // 16,
                                 Int32(0 if (bb == 0 and ks == 0) else 1), "f8f6f4", self.id_qk8)
                    else:
                        # the BF16 rope block: smem block QBLOCKS - 1 (QTMEM: the only Q block in shared memory)
                        umma(tmem + par * self.s_cols, qdesc + ((QBLOCKS - 1) * QBLOCK + ks * 32) // 16,
                             kdesc + (bb * BLK + ks * 32) // 16, Int32(1), "f16", self.id_qk16)
            tcgen05.commit(s_full + par)

    @cute.jit
    def prefetch_next(self, warp, lane, s, m, pfo, pfv):
        """L2 prefetches for the GEMMs after this kernel, split over the grid's CTAs and the 96 lanes of correction
        warps 5 .. 7 (idle until a rescale request): w_vc whole (pf_v), then the first pf_o bytes of every o_proj
        row-split stream (row n, split sp: bytes n K 2 + sp seg .. + pf_o)."""
        gx, gy, _ = cute.arch.grid_dim()
        nct = gx * gy
        cid = m * gx + s
        lt = (warp - Int32(CRW + 1)) * Int32(32) + lane          # 0 .. 95
        if cutlass.const_expr(self.pf_v):
            CH = 16384
            nch = (self.v_bytes + CH - 1) // CH
            vb = pfv.iterator.toint()
            for g in cutlass.range(cid * Int32(96) + lt, nch, nct * Int32(96), unroll=1):
                cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], {$r1};", read_only_args=[
                    vb + g.to(Int64) * Int64(CH), Int32(CH)])
        if cutlass.const_expr(self.pf_blk > 0):
            NT, KT, KS = self.o_rows // 128, self.o_k // 64, self.o_ksplit
            nseg = NT * KS
            ob = pfo.iterator.toint()
            for g in cutlass.range(cid * Int32(96) + lt, nseg * self.pf_blk, nct * Int32(96), unroll=1):
                b = g // Int32(nseg)
                seg = g - b * Int32(nseg)
                tile = seg // Int32(KS)
                sp = seg - tile * Int32(KS)
                kt = (sp * Int32(KT)) // Int32(KS) + b
                a = ob + (tile * Int32(KT) + kt).to(Int64) * Int64(16384)
                cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], {$r1};", read_only_args=[
                    a, Int32(16384)])
        if cutlass.const_expr(self.pf_o > 0):
            nseg = self.o_rows * self.o_splits
            ob = pfo.iterator.toint()
            for g in cutlass.range(cid * Int32(96) + lt, nseg, nct * Int32(96), unroll=1):
                n = g // Int32(self.o_splits)
                sp = g - n * Int32(self.o_splits)
                a = ob + (n.to(Int64) * Int64(self.o_splits) + sp.to(Int64)) * Int64(self.o_seg)
                cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], {$r1};", read_only_args=[
                    a, Int32(self.pf_o)])

    @cute.jit
    def produce(self, nsub, sel, sbase, dummy, kb, shb, kvb, c16, kr, full, empty, q_staged):
        """cp.async of the shadow rows (latent at sigma_g) + the pool's RoPE part, completion on full[st]."""
        for j in cutlass.range(nsub, unroll=1):
            st = j % NST
            if cutlass.const_expr(IKET):
                _iket.range_push("pr_empty")
            if j >= NST:
                cute.arch.mbarrier_wait(empty + st, ((j - NST) // NST) % 2)
            if cutlass.const_expr(QTMEM):
                if j == NST - 1:                     # slot NST - 1 staged the Q tile: free once it sits in TMEM
                    cute.arch.mbarrier_wait(q_staged, 0)
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("pr_issue")
            dst0 = kb + st * Int32(KBUF)
            sl = []
            for i in cutlass.range_constexpr(4):
                v = sel[sbase + j * KEYS + kr + Int32(16 * i)]
                sl.append((v if v >= Int32(0) else dummy).to(Int64))
            for i in cutlass.range_constexpr(0 if NOGATHER else 4):
                key = kr + Int32(16 * i)
                dsw = sw128(key * Int32(128) + c16)
                for bb in cutlass.range_constexpr(BLOCKS - 1):
                    cute.arch.inline_ptx(CP_ASYNC, read_only_args=[
                        dst0 + Int32(bb * BLK) + dsw,
                        shb + sl[i] * Int64(SH_ROW) + (c16 + Int32(bb * 128)).to(Int64)])
                cute.arch.inline_ptx(CP_ASYNC, read_only_args=[
                    dst0 + Int32((BLOCKS - 1) * BLK) + dsw,
                    kvb + sl[i] * Int64(KV_ROW) + (c16 + Int32(ROPE_OFF)).to(Int64)])
            cute.arch.inline_ptx(CP_ASYNC_ARRIVE, read_only_args=[(full + st).toint()])
            if cutlass.const_expr(IKET):
                _iket.range_pop()

    @cute.jit
    def produce_tma(self, nsub, sel, sbase, dummy, kb, full, empty, pw, lane, d_sh, d_kv, q_staged):
        """tma: producer warp pw gathers keys [16 pw, 16 pw + 16) of each stage: lane l < 16 loads key 16 pw + l's slot
        (masked: the first valid entry's), lanes 0 .. 3 gather keys 16 pw + 4 g .. + 3 (g = lane) by five gather4 (the
        four shadow column blocks and the pool's RoPE part) after lane 0 armed the stage's full barrier (10240 bytes)."""
        for j in cutlass.range(nsub, unroll=1):
            st = j % NST
            if j >= NST:
                cute.arch.mbarrier_wait(empty + st, ((j - NST) // NST) % 2)
            if cutlass.const_expr(QTMEM):
                if j == NST - 1:
                    cute.arch.mbarrier_wait(q_staged, 0)
            v = sel[sbase + j * KEYS + pw * Int32(16) + (lane & Int32(15))]
            v = v if v >= Int32(0) else dummy
            r0 = cute.arch.shuffle_sync(v, (lane & Int32(3)) * Int32(4))
            r1 = cute.arch.shuffle_sync(v, (lane & Int32(3)) * Int32(4) + Int32(1))
            r2 = cute.arch.shuffle_sync(v, (lane & Int32(3)) * Int32(4) + Int32(2))
            r3 = cute.arch.shuffle_sync(v, (lane & Int32(3)) * Int32(4) + Int32(3))
            if lane == Int32(0):
                cute.arch.mbarrier_arrive_and_expect_tx(full + st, 16 * BLOCKS * 128)
            cute.arch.sync_warp()
            if lane < Int32(4):
                dst = kb + st * Int32(KBUF) + (pw * Int32(16) + lane * Int32(4)) * Int32(128)
                for bb in cutlass.range_constexpr(BLOCKS - 1):
                    cute.arch.inline_ptx(GATHER4, read_only_args=[
                        dst + Int32(bb * BLK), d_sh, Int32(bb * 128), r0, r1, r2, r3, (full + st).toint()])
                cute.arch.inline_ptx(GATHER4, read_only_args=[
                    dst + Int32((BLOCKS - 1) * BLK), d_kv, Int32(ROPE_OFF), r0, r1, r2, r3, (full + st).toint()])

    @cute.jit
    def produce_otf(self, nsub, sel, sbase, dummy, kb, kvb, c16, kr, full, empty, sigma_g, sa, q_staged):
        """otf: per stage j, cp.async of the raw pool rows (latent at its tile scales + RoPE) and of the keys' 16-byte
        tile-scale fields (into the stage's scale area sa), one commit group per stage; two stages later (the group
        landed: its HBM latency hidden behind two stages' issue) this thread's chunks of stage j - 2 (its 4 keys x 4
        latent blocks, chunk c16 of each) are re-quantized in place to sigma_g (KVPrep's arithmetic: the same bits),
        fenced for the MMA, and full[(j - 2) % NST] arrived (128 producer threads). The selection entries of stage
        j + 1 are loaded during stage j (no dependent global load before each stage's issue)."""
        inv_sg = Float32(1.0) / sigma_g
        lane8 = c16 // Int32(16)                            # this thread's index among the key's 8 threads
        n0 = sel[sbase + kr]
        n1 = sel[sbase + kr + Int32(16)]
        n2 = sel[sbase + kr + Int32(32)]
        n3 = sel[sbase + kr + Int32(48)]
        for j in cutlass.range(nsub + 2, unroll=1):
            if j < nsub:
                st = j % NST
                c0, c1, c2, c3 = n0, n1, n2, n3
                jn = j + Int32(1) if j + Int32(1) < nsub else j
                n0 = sel[sbase + jn * KEYS + kr]
                n1 = sel[sbase + jn * KEYS + kr + Int32(16)]
                n2 = sel[sbase + jn * KEYS + kr + Int32(32)]
                n3 = sel[sbase + jn * KEYS + kr + Int32(48)]
                if j >= NST:
                    cute.arch.mbarrier_wait(empty + st, ((j - NST) // NST) % 2)
                if cutlass.const_expr(QTMEM):
                    if j == NST - 1:
                        cute.arch.mbarrier_wait(q_staged, 0)
                dst0 = kb + st * Int32(KBUF)
                sl = []
                for v in (c0, c1, c2, c3):
                    sl.append((v if v >= Int32(0) else dummy).to(Int64))
                for i in cutlass.range_constexpr(4):
                    key = kr + Int32(16 * i)
                    dsw = sw128(key * Int32(128) + c16)
                    rowa = kvb + sl[i] * Int64(KV_ROW)
                    for bb in cutlass.range_constexpr(BLOCKS - 1):
                        cute.arch.inline_ptx(CP_ASYNC, read_only_args=[
                            dst0 + Int32(bb * BLK) + dsw, rowa + (c16 + Int32(bb * 128)).to(Int64)])
                    cute.arch.inline_ptx(CP_ASYNC, read_only_args=[
                        dst0 + Int32((BLOCKS - 1) * BLK) + dsw, rowa + (c16 + Int32(ROPE_OFF)).to(Int64)])
                    if lane8 == Int32(i):                   # key kr + 16 i's scale field: by its i-th thread
                        cute.arch.inline_ptx(CP_ASYNC, read_only_args=[
                            sa + st * Int32(KEYS * 16) + key * Int32(16), rowa + Int64(512)])
            cute.arch.inline_ptx("cp.async.commit_group;")  # (an empty group past the last stage)
            if j >= 2:
                jp = j - 2
                sp = jp % NST
                cute.arch.inline_ptx("cp.async.wait_group 2;")
                cute.arch.sync_warp()                       # the warp's scale fields of stage j - 2 landed too
                dstp = kb + sp * Int32(KBUF)
                for i in cutlass.range_constexpr(4):
                    key = kr + Int32(16 * i)
                    dsw = sw128(key * Int32(128) + c16)
                    s0, s1, s2, s3 = cute.arch.inline_ptx(
                        "ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];", write_only_types=[Float32] * 4,
                        read_only_args=[sa + sp * Int32(KEYS * 16) + key * Int32(16)])
                    scs = (s0, s1, s2, s3)
                    for bb in cutlass.range_constexpr(BLOCKS - 1):
                        r2 = cute.arch.inline_ptx(PACK_F16X2_SAME, write_only_types=[Int32],
                                                  read_only_args=[scs[bb] * inv_sg])
                        a = dstp + Int32(bb * BLK) + dsw
                        w0, w1, w2, w3 = cute.arch.inline_ptx(LDS_V4, write_only_types=[Int32] * 4, read_only_args=[a])
                        o0 = cute.arch.inline_ptx(SCALE4_E4M3, write_only_types=[Int32], read_only_args=[w0, r2])
                        o1 = cute.arch.inline_ptx(SCALE4_E4M3, write_only_types=[Int32], read_only_args=[w1, r2])
                        o2 = cute.arch.inline_ptx(SCALE4_E4M3, write_only_types=[Int32], read_only_args=[w2, r2])
                        o3 = cute.arch.inline_ptx(SCALE4_E4M3, write_only_types=[Int32], read_only_args=[w3, r2])
                        cute.arch.inline_ptx(STS_V4, read_only_args=[a, o0, o1, o2, o3])
                cute.arch.fence_proxy("async.shared", space="cta")     # generic smem writes -> the MMA (async proxy)
                cute.arch.mbarrier_arrive(full + sp)

    @cute.jit
    def rescale(self, j, fl, tm_ptr, o_done, alpha_s, ld_tiled, ld_thr, st_tiled, st_thr, rOs, s_l):
        """This warp's TMEM lane quadrant of O^T: every 16-query chunk ch with fl[ch] == j scaled by alpha (slot
        j % NPS), after PV(j - 1) completed. The chunk's 4 latent tiles: every load first, one wait, then the stores."""
        jm = j - 1
        cute.arch.mbarrier_wait(o_done + (jm % NPS), (jm // NPS) % 2)
        cute.arch.inline_ptx(FENCE_AFTER)
        ps = j % NPS
        for ch in cutlass.range_constexpr(4):
            if fl[ch] == j:
                for tt in cutlass.range_constexpr(4):
                    tOc = cute.make_tensor(tm_ptr + (self.o_base + tt * self.NQ + ch * 16), s_l)
                    cute.copy(ld_tiled, ld_thr.partition_S(tOc), rOs[tt])
                av = cute.make_rmem_tensor((16,), Float32)
                cute.autovec_copy(cute.make_tensor((alpha_s.iterator + (ps * 64 + ch * 16)).align(16),
                                                   cute.make_layout((16,))), av)
                cute.arch.fence_view_async_tmem_load()
                for tt in cutlass.range_constexpr(4):
                    for i in cutlass.range_constexpr(16):
                        rOs[tt][i] = rOs[tt][i] * av[i]
                    tOc = cute.make_tensor(tm_ptr + (self.o_base + tt * self.NQ + ch * 16), s_l)
                    cute.copy(st_tiled, rOs[tt], st_thr.partition_D(tOc))
        cute.arch.fence_view_async_tmem_store()
        cute.arch.inline_ptx(FENCE_BEFORE)

    @cute.kernel
    def kernel(self, qy: cute.Tensor, shadow: cute.Tensor, kv: cute.Tensor, sel: cute.Tensor, part: cute.Tensor,
               stats: cute.Tensor, cnt: cute.Tensor, out: cute.Tensor, epoch: cute.Tensor, pfo: cute.Tensor,
               pfv: cute.Tensor, sigma_g: Float32, m0: Int32, a_sh: cute.CopyAtom, a_kv: cute.CopyAtom):
        t, _, _ = cute.arch.thread_idx()
        s, mr, _ = cute.arch.block_idx()
        m = m0 + mr                          # the row (qy / sel / out / cnt); mr: the launch's row (part / stats)
        split_count = Int32(self.ns)
        if cutlass.const_expr(self.whole_rows > 0):
            if mr < self.whole_rows:
                split_count = Int32(1)
            else:
                tail_index = mr - self.whole_rows
                s = tail_index % self.ns
                mr = tail_index // self.ns
                m = self.whole_rows + mr
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        smem = cutlass.utils.SmemAllocator()
        rK = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((NST * KBUF,)), byte_alignment=1024)
        rQ = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((QBLOCKS * QBLOCK,)), byte_alignment=1024)
        rP = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((NPS // 2 * self.NQ * 128,)), byte_alignment=1024)
        rSc = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((NST * KEYS * 16 if self.otf else 16,)),
                                   byte_alignment=16)                       # otf: the stages' tile-scale fields
        vbits = smem.allocate_tensor(Int32, cute.make_layout((self.nwords,)), byte_alignment=16)
        alpha_s = smem.allocate_tensor(Float32, cute.make_layout((NPS * 64,)), byte_alignment=16)
        c2s = smem.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)
        lsum = smem.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)
        mst = smem.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)
        fsc = smem.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)   # sigma_g / l per query
        flags = smem.allocate_tensor(Int32, cute.make_layout((NPS * 4,)), byte_alignment=16)
        rq_stage = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        bars = smem.allocate_tensor(cutlass.Int64, cute.make_layout((32,)), byte_alignment=8)
        tmem_base = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        misc = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        full = bars.iterator                 # [NST]: the stage's cp.async landed (128 producer threads)
        empty = bars.iterator + NST          # [NST]: PV of the stage done
        s_full = bars.iterator + 2 * NST     # [NSB]
        s_free = s_full + NSB                # [NSB]: S buffer read out by the 4 softmax warps
        o_done = s_free + NSB                # [NPS]: PV(j) done (j % NPS)
        p_full = o_done + NPS                # [NPS]: P(j), alpha, flags of slot j % NPS stored (the 4 softmax warps)
        rq = p_full + NPS                    # rescale request (warp 4 -> correction warps 5 .. 7), one outstanding
        cr_done = rq + 1                     # the request's rescale done (correction warps 5 .. 7)
        q_staged = cr_done + 1               # QTMEM: the Q tile left its staging slot (K slot NST - 1) for TMEM

        t0 = (s * Int32(self.T)) // Int32(self.ns)
        t1 = ((s + 1) * Int32(self.T)) // Int32(self.ns)
        if cutlass.const_expr(self.whole_rows > 0):
            if split_count == 1:
                t0 = Int32(0)
                t1 = Int32(self.T)
        e0 = t0 * Int32(KEYS)
        nrange = (t1 - t0) * Int32(KEYS)
        if t == 0:
            for i in cutlass.range_constexpr(NST):
                cute.arch.mbarrier_init(full + i, NPROD if self.tma else NPROD * 32)
                cute.arch.mbarrier_init(empty + i, 1)
            for i in cutlass.range_constexpr(NSB):
                cute.arch.mbarrier_init(s_full + i, 1)
                cute.arch.mbarrier_init(s_free + i, 4)
            for i in cutlass.range_constexpr(NPS):
                cute.arch.mbarrier_init(o_done + i, 1)
                cute.arch.mbarrier_init(p_full + i, 4)
            cute.arch.mbarrier_init(rq, 1)
            cute.arch.mbarrier_init(cr_done, 3)
            cute.arch.mbarrier_init(q_staged, 8)           # the 8 setup warps (lane 0 each)
            tmem_base[1] = ((rK.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
            tmem_base[2] = ((rQ.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
            tmem_base[3] = ((rP.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
            misc[2] = Int32(0)                             # last-arriver flag
            if (s == 0) & (m == 0):
                epoch[0] = epoch[0] + Int32(1)             # the call's KVPrep (complete: graph edge) used EPOCH + 1
        if t < NPS * 4:
            flags[t] = Int32(-1)
        cute.arch.mbarrier_init_fence()
        if warp == MMAW:
            cute.arch.alloc_tmem(self.tmem_cols, tmem_base.iterator)
            cute.arch.relinquish_tmem_alloc_permit()

        # ---- the CTA's valid-entry bitmap (the selection is a graph input: no producer, read before the PDL wait)
        sbase = m * Int32(TOPK) + e0
        for i in cutlass.range_constexpr((self.ent + self.threads - 1) // self.threads):
            e = t + i * self.threads                       # whole warps per 32-entry word (threads % 32 == 0)
            if e < self.ent:
                v = Int32(-1)
                if e < nrange:
                    v = sel[sbase + e]
                ok = v >= Int32(0)
                bits = cute.arch.vote_ballot_sync(ok)
                if lane == 0:
                    vbits[e // 32] = bits
        cute.arch.barrier()
        w_lo = Int32(0)
        if lane < Int32(self.nwords):
            w_lo = vbits[lane]
        nz_lo = cute.arch.vote_ballot_sync(w_lo != Int32(0))
        w_hi = Int32(0)
        nz_hi = Int32(0)
        if cutlass.const_expr(self.nwords > 32):
            if lane + Int32(32) < Int32(self.nwords):
                w_hi = vbits[lane + 32]
            nz_hi = cute.arch.vote_ballot_sync(w_hi != Int32(0))
        hi_any = nz_hi != Int32(0)
        lw = (bfind(nz_hi) + Int32(32)) if hi_any else bfind(nz_lo)            # -1: no valid entry
        lsrc = cute.arch.shuffle_sync(w_hi if hi_any else w_lo, lw & Int32(31))
        lastv = lw * Int32(32) + bfind(lsrc) if lw >= Int32(0) else Int32(-1)
        lo_any = nz_lo != Int32(0)
        fw = bfind(nz_lo & (Int32(0) - nz_lo)) if lo_any else (bfind(nz_hi & (Int32(0) - nz_hi)) + Int32(32))
        fsrc = cute.arch.shuffle_sync(w_lo if lo_any else w_hi, fw & Int32(31))
        first = fw * Int32(32) + bfind(fsrc & (Int32(0) - fsrc))
        nsub = (lastv + Int32(KEYS)) // Int32(KEYS)        # stages up to the last valid entry (0 if none)

        if warp >= PRW and warp < MMAW:
            # ================================================================ producers: cp.async gather
            # thread tp: keys tp // 8 + 16 i (i < 4) of the stage, 16-byte chunk tp % 8 of each of the 5 blocks;
            # masked entries gather the first valid entry's row (finite, KVPrep converted it this call)
            tp = t - Int32(PRW * 32)
            kb = rK.iterator.toint()
            shb = shadow.iterator.toint()
            kvb = kv.iterator.toint()
            c16 = (tp % Int32(8)) * Int32(16)
            kr = tp // Int32(8)
            dummy = Int32(0)
            if nsub > Int32(0):
                dummy = sel[sbase + first]
            if cutlass.const_expr(self.tma):
                self.produce_tma(nsub, sel, sbase, dummy, kb, full, empty, tp // Int32(32), cute.arch.lane_idx(),
                                 atom_desc_addr(a_sh), atom_desc_addr(a_kv), q_staged)
            elif cutlass.const_expr(self.otf):
                self.produce_otf(nsub, sel, sbase, dummy, kb, kvb, c16, kr, full, empty, sigma_g, rSc.iterator.toint(),
                                 q_staged)
            else:
                self.produce(nsub, sel, sbase, dummy, kb, shb, kvb, c16, kr, full, empty, q_staged)
        elif warp == MMAW:
            # ================================================================ S issuer, NSB stages ahead (PV: warp 4)
            cute.arch.barrier(barrier_id=2, number_of_threads=32 * 9)       # Q staged by warps 0 .. 7
            for j in cutlass.range(nsub, unroll=1):
                self.issue_s(j, tmem_base, full, s_free, s_full)
        else:
            # ================================================================ softmax (0 .. 3) / correction (4 .. 7)
            qd = warp % 4
            # ---- the query tile (producer data: after the PDL wait). Warp w (0 .. 7): heads 8 w .. 8 w + 7, two batches
            # of 4; lane l: latent 16 l .. 16 l + 15 (block l // 8, chunk l % 8), lanes < 8 also rope 8 l .. 8 l + 7
            if cutlass.const_expr(IKET):
                _iket.range_push("sm_pdl")
            if cutlass.const_expr(not self.late_wait):
                cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("sm_qsetup")
            inv_sg = Float32(1.0) / sigma_g
            # QTMEM: the FP8 latent words are staged in K slot NST - 1 (its first gather waits for q_staged), then
            # moved into tensor memory below; only the BF16 rope block stays in rQ
            if cutlass.const_expr(QTMEM):
                q8dst = rK.iterator + (NST - 1) * KBUF
            else:
                q8dst = rQ.iterator
            for hb in cutlass.range_constexpr(0 if NOQSETUP else 1):
                xvs, rvs = [], []
                for hh in cutlass.range_constexpr(8):              # every load first: one round trip
                    h = warp * 8 + hb * 4 + hh
                    qrow = (m * Int32(HEADS) + h) * Int32(QW)
                    rl = lane % 8                                  # lanes >= 8 load a copy (unused)
                    if cutlass.const_expr(QCG):
                        ga = qy.iterator.toint() + ((qrow + lane * 16).to(Int64) * Int64(2))
                        gr = qy.iterator.toint() + ((qrow + LAT + rl * 8).to(Int64) * Int64(2))
                        xw = list(cute.arch.inline_ptx(LDG_CG_V4_B32, write_only_types=[Int32] * 4, read_only_args=[ga]))
                        xw += list(cute.arch.inline_ptx(LDG_CG_V4_B32, write_only_types=[Int32] * 4,
                                                        read_only_args=[ga + Int64(16)]))
                        rw = list(cute.arch.inline_ptx(LDG_CG_V4_B32, write_only_types=[Int32] * 4, read_only_args=[gr]))
                        xvs.append(xw)
                        rvs.append(rw)
                    else:
                        xv = cute.make_rmem_tensor((16,), BFloat16)
                        cute.autovec_copy(cute.make_tensor((qy.iterator + (qrow + lane * 16)).align(32),
                                                           cute.make_layout((16,))), xv)
                        rv = cute.make_rmem_tensor((8,), BFloat16)
                        cute.autovec_copy(cute.make_tensor((qy.iterator + (qrow + LAT + rl * 8)).align(16),
                                                           cute.make_layout((8,))), rv)
                        xvs.append(xv)
                        rvs.append(rv)
                for hh in cutlass.range_constexpr(8):
                    h = warp * 8 + hb * 4 + hh
                    if cutlass.const_expr(QCG):
                        xv, rv = [], []
                        for e in cutlass.range_constexpr(8):
                            lo, hi = cute.arch.inline_ptx(UNPACK_BF16X2, write_only_types=[Float32, Float32],
                                                          read_only_args=[xvs[hh][e]])
                            xv += [lo, hi]
                        for e in cutlass.range_constexpr(4):
                            lo, hi = cute.arch.inline_ptx(UNPACK_BF16X2, write_only_types=[Float32, Float32],
                                                          read_only_args=[rvs[hh][e]])
                            rv += [lo, hi]
                    else:
                        xv = [xvs[hh][c].to(Float32) for c in range(16)]
                        rv = [rvs[hh][c].to(Float32) for c in range(8)]
                    if cutlass.const_expr(self.qfast):
                        # tree max (no 16-long fmax chain: the same maximum); the scales by Q_SCALES, bit-identical to
                        # the IEEE divisions without their slow-path branches (which split the 8 heads' code into basic
                        # blocks: no interleaving of the heads' latency chains)
                        tq = [cute.arch.fmax(cute.math.absf(xv[c]), cute.math.absf(xv[c + 8])) for c in range(8)]
                        for lv in cutlass.range_constexpr(3):
                            tq = [cute.arch.fmax(tq[c], tq[c + (4 >> lv)]) for c in range(4 >> lv)]
                        amax = cute.arch.warp_redux_sync(tq[0], "fmax")
                        amax = cute.arch.fmax(amax, Float32(RHO_FLOOR))
                        inv, rho = cute.arch.inline_ptx(Q_SCALES, write_only_types=[Float32, Float32],
                                                        read_only_args=[amax])
                    else:
                        amax = Float32(0.0)
                        for c in cutlass.range_constexpr(16):
                            amax = cute.arch.fmax(amax, cute.math.absf(xv[c]))
                        amax = cute.arch.warp_redux_sync(amax, "fmax")
                        amax = cute.arch.fmax(amax, Float32(RHO_FLOOR))
                        rho = amax / Float32(448.0)
                        inv = Float32(448.0) / amax
                    wq = cute.make_rmem_tensor((4,), Int32)
                    for c in cutlass.range_constexpr(4):
                        wq[c] = cute.arch.inline_ptx(PACK4_E4M3, write_only_types=[Int32], read_only_args=[
                            xv[4 * c] * inv, xv[4 * c + 1] * inv, xv[4 * c + 2] * inv, xv[4 * c + 3] * inv])
                    off = sw128((lane // 8) * Int32(QBLOCK) + h * Int32(128) + (lane % 8) * Int32(16))
                    cute.autovec_copy(wq, cute.make_tensor(cute.recast_ptr(q8dst + off, dtype=Int32).align(16),
                                                           cute.make_layout((4,))))
                    if lane < 8:
                        f = inv * inv_sg
                        wr = cute.make_rmem_tensor((4,), Int32)
                        for c in cutlass.range_constexpr(4):
                            wr[c] = cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32], read_only_args=[
                                rv[2 * c] * f, rv[2 * c + 1] * f])
                        offr = sw128(Int32((QBLOCKS - 1) * QBLOCK) + h * Int32(128) + lane * Int32(16))
                        cute.autovec_copy(wr, cute.make_tensor(
                            cute.recast_ptr(rQ.iterator + offr, dtype=Int32).align(16), cute.make_layout((4,))))
                    if lane == 0:
                        c2s[h] = rho * sigma_g * Float32(self.scale * LOG2E)
            cute.arch.fence_proxy("async.shared", space="cta")
            if cutlass.const_expr(QTMEM):
                cute.arch.barrier(barrier_id=3, number_of_threads=256)      # every warp's staging stores visible
                tm_ptr_q = cute.arch.retrieve_tmem_ptr(Float32, alignment=16,
                                                       ptr_to_buffer_holding_addr=tmem_base.iterator)
                st16q = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), Float32)
                s_l16 = cute.make_layout((128, 16), stride=(65536, 1))
                half = warp // 4
                hq = qd * 16 + (lane % 16)
                stg = rK.iterator.toint() + Int32((NST - 1) * KBUF)
                for c in cutlass.range_constexpr(4):
                    tQ = cute.make_tensor(tm_ptr_q + (half * Int32(64) + Int32(self.q_base + 16 * c)), s_l16)
                    stq_tiled = tcgen05.make_tmem_copy(st16q, tQ)
                    stq_thr = stq_tiled.get_slice(t % 128)
                    fq = cute.make_fragment_like(stq_thr.partition_S(cute.make_identity_tensor((128, 16))), Float32)
                    fqi = cute.recast_tensor(fq, Int32)
                    for e in cutlass.range_constexpr(4):
                        # 16-byte chunk x = 16 half + 4 c + e of the head's 512-byte row: block x // 8, chunk x % 8
                        a = stg + sw128((half * Int32(2) + Int32(c // 2)) * Int32(QBLOCK) + hq * Int32(128)
                                        + Int32(((4 * c + e) % 8) * 16))
                        w0, w1, w2, w3 = cute.arch.inline_ptx(LDS_V4, write_only_types=[Int32] * 4, read_only_args=[a])
                        fqi[4 * e] = w0
                        fqi[4 * e + 1] = w1
                        fqi[4 * e + 2] = w2
                        fqi[4 * e + 3] = w3
                    cute.copy(stq_tiled, fq, stq_thr.partition_D(tQ))
                cute.arch.fence_view_async_tmem_store()
                cute.arch.inline_ptx(FENCE_BEFORE)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(q_staged)                     # the staging slot may be gathered into
            cute.arch.barrier(barrier_id=2, number_of_threads=32 * 9)      # releases the MMA warp; c2s visible
            if cutlass.const_expr(IKET):
                _iket.range_pop()
            tm_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_base.iterator)
            # O^T as 32x32b, 16 columns (one 16-query chunk of one latent tile)
            ld16 = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)), Float32)
            s_l = cute.make_layout((128, 16), stride=(65536, 1))
            tO0 = cute.make_tensor(tm_ptr + self.o_base, s_l)
            ld_tiled = tcgen05.make_tmem_copy(ld16, tO0)
            ld_thr = ld_tiled.get_slice(t % 128)
            rO = cute.make_fragment_like(ld_thr.partition_D(cute.make_identity_tensor((128, 16))), Float32)
            st16 = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), Float32)
            st_tiled = tcgen05.make_tmem_copy(st16, tO0)
            st_thr = st_tiled.get_slice(t % 128)
            neg = Float32(NEG_BIG)
            qq = qd * 16 + lane // 4 + 8 * (lane % 2)
            kp = (lane // 2) % 2
            m_run = Float32(NEG_BIG)
            l_run = Float32(0.0)
            if warp < CRW:
                # ============================================================ softmax warp qd
                c2 = c2s[qq]
                # S as 16x64b x32 (64 columns = the whole stage, 32 values per thread: keys 2 i + kp)
                ld32 = cute.make_copy_atom(tcgen05.copy.Ld16x64bOp(tcgen05.copy.Repetition(32)), Float32)
                s64_l = cute.make_layout((128, 64), stride=(65536, 1))
                ld32_tiled = tcgen05.make_tmem_copy(ld32, cute.make_tensor(tm_ptr, s64_l))
                ld32_thr = ld32_tiled.get_slice(t % 128)
                rS = cute.make_fragment_like(ld32_thr.partition_D(cute.make_identity_tensor((128, 64))), Float32)
                s_all = cute.make_tensor(tm_ptr, cute.make_layout((128, (64, NSB)), stride=(65536, (1, self.s_cols))))
                for j in cutlass.range(nsub, unroll=1):
                    par = j % 2
                    sb = j % NSB
                    if cutlass.const_expr(IKET):
                        _iket.range_push("sm_sfull")
                    cute.arch.mbarrier_wait(s_full + sb, (j // NSB) % 2)
                    if cutlass.const_expr(IKET):
                        _iket.range_pop()
                        _iket.range_push("sm_ld")
                    cute.copy(ld32_tiled, ld32_thr.partition_S(s_all[(None, (None, sb))]), rS)
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.inline_ptx(FENCE_BEFORE)
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(s_free + sb)    # this warp's S(j) loads are complete
                    if cutlass.const_expr(IKET):
                        _iket.range_pop()
                        _iket.range_push("sm_math")
                    if cutlass.const_expr(NOMATH):
                        al = Float32(1.0)
                        moved = m_run < Float32(0.0)
                        m_run = Float32(1.0)
                        ow = cute.make_rmem_tensor((8,), Int32)
                        for k in cutlass.range_constexpr(8):
                            ow[k] = Int32(0x38383838)
                    else:
                        # membership of keys 64 j + 2 i + kp (i < 32): bit 2 (i % 16) + kp of word 2 j + i // 16
                        va = vbits[2 * j]
                        vb = vbits[2 * j + 1]
                        if (va & vb) != Int32(-1):                     # masked keys in the stage (rare)
                            wa = va >> kp
                            wb = vb >> kp
                            for i in cutlass.range_constexpr(32):
                                wv = wa if i < 16 else wb
                                ok = ((wv >> (2 * (i % 16))) & 1) != 0
                                rS[i] = rS[i] if ok else neg
                        # tree max (a 32-long fmax chain was ~128 cycles of pure latency per stage)
                        tr = cute.make_rmem_tensor((16,), Float32)
                        for i in cutlass.range_constexpr(16):
                            tr[i] = cute.arch.fmax(rS[i], rS[i + 16])
                        for lv in cutlass.range_constexpr(4):
                            for i in cutlass.range_constexpr(8 >> lv):
                                tr[i] = cute.arch.fmax(tr[i], tr[i + (8 >> lv)])
                        lmax = tr[0]
                        lmax = cute.arch.fmax(lmax, cute.arch.shuffle_sync_bfly(lmax, offset=2))
                        # lazy rescale (FA4): m_run is a stale reference, raised only when this stage's max exceeds it
                        # by more than TAU (log2 units); P' = 448 2^-TAU 2^((s - m_run) c2) <= 448 always
                        moved = (lmax - m_run) * c2 > Float32(TAU)
                        tmx = lmax if moved else m_run
                        # raw accumulator units (c2 > 0): alpha = 2^((m_run - tmx) c2) (1 when not moved, 0 while m_run
                        # is NEG_BIG)
                        al = cute.arch.inline_ptx(EX2_FTZ, write_only_types=[Float32],
                                                  read_only_args=[(m_run - tmx) * c2])
                        m_run = tmx
                        moff = cute.arch.fmax(tmx, Float32(-1.0e30)) * c2 - Float32(LOG2_448 - TAU)
                        for i in cutlass.range_constexpr(32):
                            rS[i] = cute.arch.inline_ptx(EX2_FTZ, write_only_types=[Float32],
                                                         read_only_args=[rS[i] * c2 - moff])
                        for i in cutlass.range_constexpr(16):              # tree sum
                            tr[i] = rS[i] + rS[i + 16]
                        for lv in cutlass.range_constexpr(4):
                            for i in cutlass.range_constexpr(8 >> lv):
                                tr[i] = tr[i] + tr[i + (8 >> lv)]
                        psum = tr[0]
                        l_run = l_run * al + psum
                        # FP8 words: wv[k] = keys kp + {8 k, 8 k + 2, 8 k + 4, 8 k + 6} (k < 8)
                        pw = cute.make_rmem_tensor((8,), Int32)
                        for k in cutlass.range_constexpr(8):
                            pw[k] = cute.arch.inline_ptx(PACK4_E4M3, write_only_types=[Int32], read_only_args=[
                                rS[4 * k], rS[4 * k + 1], rS[4 * k + 2], rS[4 * k + 3]])
                        # kp 0 stores keys 0 .. 31 (its evens, the partner's odds 1 .. 31 = partner words 0 .. 3), kp 1 keys
                        # 32 .. 63 (the partner's evens 32 .. 62 = partner words 4 .. 7, its odds)
                        ow = cute.make_rmem_tensor((8,), Int32)
                        for k in cutlass.range_constexpr(4):
                            snd = pw[4 + k] if kp == 0 else pw[k]
                            rcv = cute.arch.shuffle_sync_bfly(snd, offset=2)
                            ev = pw[k] if kp == 0 else rcv
                            od = rcv if kp == 0 else pw[4 + k]
                            ow[2 * k] = cute.arch.inline_ptx(PRMT_LO, write_only_types=[Int32], read_only_args=[ev, od])
                            ow[2 * k + 1] = cute.arch.inline_ptx(PRMT_HI, write_only_types=[Int32], read_only_args=[ev, od])
                    if cutlass.const_expr(IKET):
                        _iket.range_pop()
                        _iket.range_push("sm_odone")
                    ps = j % NPS
                    if j >= NPS:
                        cute.arch.mbarrier_wait(o_done + ps, ((j - NPS) // NPS) % 2)   # PV(j - NPS): P slot free
                    if cutlass.const_expr(IKET):
                        _iket.range_pop()
                    pb0 = rP.iterator.toint() + (ps // 2) * Int32(self.NQ * 128) + qq * Int32(128)
                    c0 = par * Int32(4) + kp * Int32(2)            # 16-byte chunk of the row (before the swizzle)
                    x7 = qq % Int32(8)
                    cute.arch.inline_ptx("st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", read_only_args=[
                        pb0 + ((c0 ^ x7) * Int32(16)), ow[0], ow[1], ow[2], ow[3]])
                    cute.arch.inline_ptx("st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", read_only_args=[
                        pb0 + (((c0 + Int32(1)) ^ x7) * Int32(16)), ow[4], ow[5], ow[6], ow[7]])
                    if kp == 0:
                        alpha_s[ps * 64 + qq] = al
                        if moved:
                            flags[ps * 4 + qd] = j                 # chunk qd rescales at stage j (benign race)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(p_full + ps)
                l_run = l_run + cute.arch.shuffle_sync_bfly(l_run, offset=2)
                if kp == 0:
                    lsum[qq] = l_run
                    mv = m_run * (c2 * Float32(1.0 / LOG2E))       # raw max -> natural-log logit units
                    mst[qq] = mv if m_run > Float32(-1.0e30) else Float32(NEG_BIG)
                    fsc[qq] = sigma_g / l_run if l_run > Float32(0.0) else Float32(0.0)   # one division per query
            else:
                # ============================================================ correction warps 4 + qd
                # warp 4: per stage wait P(j) (p_full), and when a chunk's max moved request the rescale from warps 5 .. 7
                # and do its own lane quadrant; then issue PV(j). Warps 5 .. 7: serve the requests until the stop request.
                rOs = [cute.make_fragment_like(rO) for _ in range(4)]
                if warp == CRW:
                    nreq = Int32(0)
                    for j in cutlass.range(nsub, unroll=1):
                        st = j % NST
                        ps = j % NPS
                        if cutlass.const_expr(IKET):
                            _iket.range_push("pv_pfull")
                        cute.arch.mbarrier_wait(p_full + ps, (j // NPS) % 2)
                        if cutlass.const_expr(IKET):
                            _iket.range_pop()
                        if j >= 1:
                            fl = cute.make_rmem_tensor((4,), Int32)
                            cute.autovec_copy(cute.make_tensor((flags.iterator + ps * 4).align(16),
                                                               cute.make_layout((4,))), fl)
                            if (fl[0] == j) | (fl[1] == j) | (fl[2] == j) | (fl[3] == j):
                                if cutlass.const_expr(IKET):
                                    _iket.range_push("cr_resc")
                                if lane == 0:
                                    rq_stage[nreq % 2] = j
                                    cute.arch.mbarrier_arrive(rq)
                                self.rescale(j, fl, tm_ptr, o_done, alpha_s, ld_tiled, ld_thr, st_tiled, st_thr, rOs, s_l)
                                cute.arch.mbarrier_wait(cr_done, nreq % 2)
                                nreq = nreq + 1
                                if cutlass.const_expr(IKET):
                                    _iket.range_pop()
                        cute.arch.inline_ptx(FENCE_AFTER)
                        vdesc = (tmem_base[1] - Int32(LBO_K)) + st * (KBUF // 16)
                        pdesc = tmem_base[3] + (ps // 2) * Int32(self.NQ * 128 // 16) + (ps % 2) * Int32(64 // 16)
                        tmem = tmem_base[0]
                        acc0 = Int32(1) if j > 0 else Int32(0)
                        with cute.arch.elect_one():
                            for tt in cutlass.range_constexpr(4):
                                for ks in cutlass.range_constexpr(KEYS // 32):
                                    umma(tmem + (self.o_base + tt * self.NQ), vdesc + (tt * BLK + ks * 4096) // 16,
                                         pdesc + (ks * 32) // 16, acc0 if ks == 0 else Int32(1), "f8f6f4", self.id_pv)
                            tcgen05.commit(empty + st)
                            tcgen05.commit(o_done + ps)
                    if lane == 0:                              # warps 5 .. 7: stop
                        rq_stage[nreq % 2] = Int32(-1)
                        cute.arch.mbarrier_arrive(rq)
                else:
                    if cutlass.const_expr(self.pf_o > 0 or self.pf_v or self.pf_blk > 0):
                        self.prefetch_next(warp, lane, s, mr, pfo, pfv)
                    k = Int32(0)
                    jr = Int32(0)
                    while jr >= Int32(0):
                        if cutlass.const_expr(IKET):
                            _iket.range_push("cr_wait")
                        cute.arch.mbarrier_wait(rq, k % 2)
                        if cutlass.const_expr(IKET):
                            _iket.range_pop()
                        jr = rq_stage[k % 2]
                        if jr >= Int32(0):
                            fl = cute.make_rmem_tensor((4,), Int32)
                            cute.autovec_copy(cute.make_tensor((flags.iterator + (jr % NPS) * 4).align(16),
                                                               cute.make_layout((4,))), fl)
                            self.rescale(jr, fl, tm_ptr, o_done, alpha_s, ld_tiled, ld_thr, st_tiled, st_thr, rOs, s_l)
                            cute.arch.sync_warp()
                            if lane == 0:
                                cute.arch.mbarrier_arrive(cr_done)
                        k = k + 1

            # ---- epilogue (warps 0 .. 7): O^T -> out (ns == 1) or the partial; warp w: latent tiles 2 (w // 4) + {0, 1}
            if cutlass.const_expr(IKET):
                _iket.range_push("sm_epi")
            cute.arch.barrier(barrier_id=1, number_of_threads=256)        # lsum / mst visible
            if nsub > 0:
                cute.arch.mbarrier_wait(o_done + ((nsub - 1) % NPS), ((nsub - 1) // NPS) % 2)
                cute.arch.inline_ptx(FENCE_AFTER)
            destination = out
            destination_row = m
            if split_count > 1:
                destination = part
                destination_row = mr * Int32(self.ns) + s
            for tq in cutlass.range_constexpr(2):
                tt = (warp // 4) * 2 + tq
                d = tt * 128 + qd * 32 + lane
                for ch in cutlass.range_constexpr(4):
                    if nsub > 0:
                        tOc = cute.make_tensor(tm_ptr + (self.o_base + tt * self.NQ + ch * 16), s_l)
                        cute.copy(ld_tiled, ld_thr.partition_S(tOc), rO)
                    fv = cute.make_rmem_tensor((16,), Float32)
                    if cutlass.const_expr(self.whole_rows > 0):
                        fv.fill(1.0)
                    if split_count == 1:
                        cute.autovec_copy(cute.make_tensor((fsc.iterator + ch * 16).align(16), cute.make_layout((16,))),
                                          fv)
                    if nsub > 0:
                        cute.arch.fence_view_async_tmem_load()
                    else:
                        rO.fill(0.0)
                    for i in cutlass.range_constexpr(16):
                        q = ch * 16 + i
                        if cutlass.const_expr(self.whole_rows == 0 and self.ns > 1):
                            part[((mr * Int32(self.ns) + s) * Int32(HEADS) + q) * Int32(LAT) + d] = rO[i].to(BFloat16)
                        else:
                            destination[(destination_row * Int32(HEADS) + q) * Int32(LAT) + d] = (rO[i] * fv[i]).to(BFloat16)
            if split_count > 1:
                if t < 64:
                    pb = ((mr * Int32(self.ns) + s) * Int32(HEADS) + t) * 2
                    stats[pb] = mst[t]
                    stats[pb + 1] = lsum[t]
            if cutlass.const_expr(IKET):
                _iket.range_pop()
        cute.arch.barrier()                                    # every partial / stats store of this CTA issued
        if cutlass.const_expr(self.late_wait):
            if t == 0:
                cute.arch.griddepcontrol_wait()                    # the preceding attention launch has completed
        if warp == MMAW:
            tm_ptr2 = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_base.iterator)
            cute.arch.dealloc_tmem(tm_ptr2, self.tmem_cols)
        if split_count > 1:
            # ================================================================ merge of the row
            k_lo = Int32(0)
            k_hi = Int32(HEADS * (LAT // 8))
            if cutlass.const_expr(self.pmerge):
                if t == 0:
                    old = cute.arch.atomic_add(cnt.iterator + m, Int32(1), sem="acq_rel", scope="gpu")
                    tgt = (old // Int32(self.ns) + Int32(1)) * Int32(self.ns)
                    v = cute.arch.inline_ptx("ld.acquire.gpu.global.s32 {$w0}, [{$r0}];", write_only_types=[Int32],
                                             read_only_args=[(cnt.iterator + m).toint()])
                    while (v - tgt) < Int32(0):
                        v = cute.arch.inline_ptx("ld.acquire.gpu.global.s32 {$w0}, [{$r0}];",
                                                 write_only_types=[Int32], read_only_args=[(cnt.iterator + m).toint()])
                    misc[2] = Int32(1)
                k_lo = (s * Int32(HEADS * (LAT // 8))) // Int32(self.ns)
                k_hi = ((s + Int32(1)) * Int32(HEADS * (LAT // 8))) // Int32(self.ns)
            else:
                # last-arriver merge of the row
                if t == 0:
                    old = cute.arch.atomic_add(cnt.iterator + m, Int32(1), sem="acq_rel", scope="gpu")
                    if old == Int32(self.ns - 1):
                        misc[2] = Int32(1)
                        cnt[m] = Int32(0)                          # re-armed: zero at rest
            cute.arch.barrier()
            if (misc[2] != Int32(0)) & (not NOMERGE):
                wsm = cute.make_tensor(cute.recast_ptr(rK.iterator, dtype=Float32), cute.make_layout((self.ns * 64,)))
                if t < 64:
                    mx = Float32(NEG_BIG)
                    for c in cutlass.range_constexpr(self.ns):
                        mx = cute.arch.fmax(mx, stats[((mr * Int32(self.ns) + c) * Int32(HEADS) + t) * 2])
                    den = Float32(0.0)
                    for c in cutlass.range_constexpr(self.ns):
                        pb = ((mr * Int32(self.ns) + c) * Int32(HEADS) + t) * 2
                        mv = stats[pb]
                        w = cute.math.exp(mv - mx) if mv > Float32(-1.0e30) else Float32(0.0)
                        den = den + w * stats[pb + 1]
                        wsm[c * 64 + t] = w
                    f = sigma_g / den if den > Float32(0.0) else Float32(0.0)
                    for c in cutlass.range_constexpr(self.ns):
                        wsm[c * 64 + t] = wsm[c * 64 + t] * f
                cute.arch.barrier()
                UF = max(1, 8 // self.ns)
                pbase = part.iterator.toint()
                obase = out.iterator.toint()
                for k0 in cutlass.range(k_lo + t, k_hi, self.threads * UF, unroll=1):
                    vals = []
                    for u in cutlass.range_constexpr(UF):
                        k = k0 + Int32(u * self.threads)
                        ok = k < k_hi
                        kk = k if ok else Int32(0)
                        q = kk // Int32(LAT // 8)
                        d8 = kk - q * Int32(LAT // 8)
                        per = []
                        for c in cutlass.range_constexpr(self.ns):
                            ga = pbase + ((((mr * Int32(self.ns) + c) * Int32(HEADS) + q) * Int32(LAT) + d8 * Int32(8))
                                          .to(Int64) * Int64(2))
                            per.append(cute.arch.inline_ptx(LDG_V4_B32, write_only_types=[Int32] * 4,
                                                            read_only_args=[ga]))
                        vals.append((ok, q, d8, per))
                    for u in cutlass.range_constexpr(UF):
                        ok, q, d8, per = vals[u]
                        if ok:
                            acc = cute.make_rmem_tensor((8,), Float32)
                            acc.fill(0.0)
                            for c in cutlass.range_constexpr(self.ns):
                                w = wsm[c * 64 + q]
                                for e in cutlass.range_constexpr(4):
                                    lo, hi = cute.arch.inline_ptx(UNPACK_BF16X2, write_only_types=[Float32, Float32],
                                                                  read_only_args=[per[c][e]])
                                    acc[2 * e] = acc[2 * e] + w * lo
                                    acc[2 * e + 1] = acc[2 * e + 1] + w * hi
                            ow = []
                            for e in cutlass.range_constexpr(4):
                                ow.append(cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32],
                                                               read_only_args=[acc[2 * e], acc[2 * e + 1]]))
                            oa = obase + (((m * Int32(HEADS) + q) * Int32(LAT) + d8 * Int32(8)).to(Int64) * Int64(2))
                            cute.arch.inline_ptx("st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                                                 read_only_args=[oa, ow[0], ow[1], ow[2], ow[3]])
