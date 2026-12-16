"""The sparse MLA in BF16 (FlashMLA's numerics) for the draft extend's rows: one row (64 heads) per CTA (or a split of
its 2048 selected slots), warp-specialized tcgen05 pipeline, and its K/V source, the BF16 shadow rows of the selected
slots (ShadowPrep).

    ShadowPrep  every distinct slot s of the call's selection: shadow[s] = bf16(e4m3 x bf16(tile scale)) of the pool
                row's latent (FlashMLA's dequantization, helpers.h fp8x2_to_bf16x2_with_scale), converted once per call
                (a warp's lanes claim 32 entries by an atomic exchange of the slot's tag with the call's epoch, then
                the warp converts each claimed slot: lane l the 16 elements 16 l .. 16 l + 15)
    AttnRow16   grid (ns, M): CTA (s, m) owns stages [s T / ns, (s + 1) T / ns) of row m's T = 2048 / 32 selection
                stages (32 keys each) and all 64 heads of the row (query q = head q). Inputs per call:
                qabs    BF16 [M, 64, 512]: q_nope W_kc            (the kc GEMM's output)
                qr      BF16 [M, 64, 64]: rope(q_pe)              (the query prep's output)
                shadow  [slots, 1024] BF16: the selected keys' latent, dequantized (ShadowPrep)
                kv      the pool [slots, 656]: the RoPE part (BF16, bytes 528 .. 655) is read in place
                sel     int32 [M, 2048] physical slots, -1 = padding (masked, anywhere in the row)

Every operand BF16, FP32 accumulation (kind::f16): S = q . k (one TMEM accumulator: 8 latent blocks + the rope block),
P = 2^((S - m_ref) c2) rounded to BF16 (c2 = softmax scale log2 e, m_ref the lazy max), O = sum P V / sum P (the sum of
the FP32 P). The same roundings as FlashMLA's sparse FP8 decode: BF16 q, k = bf16(k8 bf16(s_t)), BF16 P.

Warps (416 threads), FA4-style role split (one 16-query TMEM quadrant qd per softmax / correction warp):
    0 .. 3    softmax: warp qd, lane l: query qq = 16 qd + l // 4 + 8 (l % 2), the stage's 16 keys of parity
              kp = (l // 2) % 2 (16x64b x16 TMEM loads); the row max is one lane-pair shuffle
    4 .. 7    correction: warp 4 + qd rescales O^T lanes 32 qd .. + 31 (all 4 latent tiles) for the 16-query chunks
              whose max moved (exact: skipped when no max moved); with the softmax warps: Q setup and the epilogue
    8 .. 11   producers: cp.async (16 B, 8 threads per 128-byte key line) of 32-key stages into a 3-deep ring;
              completion tracked asynchronously (cp.async.mbarrier.arrive.noinc on the stage's full barrier)
    12        MMA: S(j) (M = 64 queries, N = 32 keys) into 4 TMEM buffers, running ahead of the softmax; PV(j) (O^T +=
              V^T P^T, M = 128 latent, N = 64 queries) is issued by correction warp 4 (two issuing threads, own commits)
K stage: byte (key k, element x) at block x // 64 (4 KB; blocks 0 .. 7 the BF16 latent, block 8 the BF16 rope), row k
(128 B), chunk (x % 64) // 8 swizzled by k % 8 (SW128) -- the K-major B operand of S and, viewed MN-major (LBO = one
block: the two 64-element halves of a 128-row latent tile), the A operand V^T of PV. Q: 64 rows x 1152 B (9 blocks of
64 x 128 B), the K-major A operand of S. P^T: 64 query rows x 128 B (SW128), stage parity par in bytes [64 par, 64 par +
64): the K-major B operand of PV (32 BF16 keys per stage).
"""
from __future__ import annotations

import os

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass._mlir.dialects import cute as _cir
from cutlass._mlir.dialects import cute_nvgpu as _nv

KEYS = 32                                       # keys per stage
NST = 3                                         # ring stages
NSB = 4                                         # S buffers (TMEM 4 x 32 + O^T 256 = 384 columns)
NPS = 4                                         # P slots (2 buffers x 2 halves): P(j) waits for PV(j - 4) only
# qt (Q in tensor memory): TMEM columns S 0 .. 95 (3 buffers of 128 lanes x 32), Q 96 .. 239 (4 latent pairs x 32 +
# the rope halves 16), O^T 256 .. 511; the softmax pairs' exchange buffer (2 stage parities x 4 warps x 32 lanes x 32
# FP32 partials)
QT_NSB = 3
QT_QCOL = 96
QT_QW = 4 * 32 + 16
QT_OCOL = 256
QT_XBUF = 2 * 4 * 32 * KEYS * 4
QT_XBUF2 = 2 * 4 * 32 * 16 * 4 + 2 * 4 * 32 * 4 + 64 * 4   # qt 2: 16 partials, the maxima, the end's l parts
TAU = 3.0                                       # lazy rescale headroom (log2 units): P' = 2^((s - m_ref) c2) <= 2^TAU
TOPK = 2048
HEADS = 64
LAT = 512
QW = 576                                        # Q row per head: 512 q_abs + 64 rope (BF16)
ROPE_W = 64                                     # qr row per head
SH_ROW = 1024                                   # shadow row bytes: 512 BF16
KV_ROW = 656                                    # pool row bytes; the rope at 528
ROPE_OFF = 528
BLOCKS = 9                                      # 8 latent blocks + 1 rope block of 64 BF16
BLK = KEYS * 128                                # 4 KB: one 128-byte column block of a stage
KBUF = BLOCKS * BLK                             # 36 KB: one stage
QBLOCK = HEADS * 128                            # 8 KB: one column block of the Q tile
SMW, CRW, PRW = 0, 4, 8                         # first softmax / correction / producer warp
NPROD = 4                                       # producer warps
MMAW = PRW + NPROD                              # the MMA warp
NEG_BIG = -3.0e38
LOG2E = 1.4426950408889634
FENCE_BEFORE = "tcgen05.fence::before_thread_sync;"
FENCE_AFTER = "tcgen05.fence::after_thread_sync;"
DESC_HI = 0x40004040                            # smem descriptor bits 32..63: SBO 1024 B, version 1, SWIZZLE_128B
LBO_K = 0x10000                                 # K-major descriptors: LBO field 1
LBO_V = (BLK // 16) << 16                       # the MN-major V^T descriptor: LBO = one column block (64 elements)
UMMA = ("{\n.reg .pred p;\n.reg .b64 da, db;\n"
        "mov.b64 da, {{$r1}, %s};\nmov.b64 db, {{$r2}, %s};\n"
        "setp.ne.b32 p, {$r3}, 0;\n"
        "tcgen05.mma.cta_group::1.kind::%s [{$r0}], da, db, %s, p;\n}")
# qt: the dual S MMA (FlashMLA's SM100_MMA_F16BF16_WS_TS_NOELECT): A = Q from tensor memory, B K-major in shared memory
UMMA_WS = ("{\n.reg .pred p;\n.reg .b64 db;\n"
           "mov.b64 db, {{$r2}, %s};\n"
           "setp.ne.b32 p, {$r3}, 0;\n"
           "tcgen05.mma.ws.cta_group::1.kind::f16 [{$r0}], [{$r1}], db, %s, p, 0;\n}")
DESC_HI_SW64 = 0x80004020                       # smem descriptor bits 32..63: SBO 512 B, version 1, SWIZZLE_64B
EX2_FTZ = "ex2.approx.ftz.f32 {$w0}, {$r0};"
PACK_BF16X2 = "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};"
UNPACK_BF16X2 = "{\n.reg .b32 l, h;\nshl.b32 l, {$r0}, 16;\nand.b32 h, {$r0}, 0xFFFF0000;\nmov.b32 {$w0}, l;\nmov.b32 {$w1}, h;\n}"
LDG_V4_B32 = "ld.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
CP_ASYNC = "cp.async.cg.shared.global [{$r0}], [{$r1}], 16;"
CP_ASYNC_ARRIVE = "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [{$r0}];"
STS_V4 = "st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};"
STS_V4_F32 = "st.shared.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};"
LDS_V4_F32 = "ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
# one word of four E4M3 bytes x an FP32 tile scale -> two words of BF16 pairs: FlashMLA's (sm100 V3.2 sparse decode)
# dequantization bf16(e4m3 * bf16(scale)): the scale rounded to BF16 first, then the product (exact in FP32: 4 x 8
# significant bits) rounded to BF16 -- the same bits as its BF16 multiply (dp4_attn_noidx/dp4_prep.py DQ4_BF16)
DQ4_BF16 = ("{\n.reg .b16 b0, b1, h0, h1, h2, h3, sb, z;\n.reg .b32 p0, p1;\n.reg .f32 f0, f1, f2, f3, sc;\n"
            "mov.b16 z, 0;\ncvt.rn.bf16.f32 sb, {$r1};\nmov.b32 sc, {z, sb};\n"
            "mov.b32 {b0, b1}, {$r0};\ncvt.rn.f16x2.e4m3x2 p0, b0;\ncvt.rn.f16x2.e4m3x2 p1, b1;\n"
            "mov.b32 {h0, h1}, p0;\nmov.b32 {h2, h3}, p1;\n"
            "cvt.f32.f16 f0, h0;\ncvt.f32.f16 f1, h1;\ncvt.f32.f16 f2, h2;\ncvt.f32.f16 f3, h3;\n"
            "mul.rn.f32 f0, f0, sc;\nmul.rn.f32 f1, f1, sc;\nmul.rn.f32 f2, f2, sc;\nmul.rn.f32 f3, f3, sc;\n"
            "cvt.rn.bf16x2.f32 {$w0}, f1, f0;\ncvt.rn.bf16x2.f32 {$w1}, f3, f2;\n}")
ATOM_EXCH = "atom.relaxed.gpu.global.exch.b32 {$w0}, [{$r0}], {$r1};"
LDG_F32 = "ld.global.f32 {$w0}, [{$r0}];"
# otf2: the FP8 staging of a stage (producer warp pw's 32 keys x 128 bytes at F8OFF + 4 KB pw, 16-byte chunks swizzled
# by key % 8) inside the stage's latent blocks 4 .. 7, overwritten in place by the BF16 rows
F8OFF = 4 * BLK
CP_ASYNC_CA4 = "cp.async.ca.shared.global [{$r0}], [{$r1}], 4;"
LDS_V4_B32 = "ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
LDS_F32 = "ld.shared.f32 {$w0}, [{$r0}];"
PROD_BAR = 3                                    # named barrier of the 4 producer warps (otf2)
# conv: the shadow rows converted inside the MLA by NCONV converter warps (no ShadowPrep launch), CONV_B stages per
# converter batch, CONV_U claimed slots converted per round (their loads in flight together)
NCONV = 3
CONV_B = int(os.environ.get("MLA_CONV_B", "2"))
CONV_U = int(os.environ.get("MLA_CONV_U", "8"))
INT_MAX = 0x7FFFFFFF
# DIAGNOSTIC (wrong output) bits: 1 the converters release each batch at once (no claim / conversion / poll), 2 no
# poll of the other claimers' slots, 4 no sort (the entries in the top-k's order)
CONV_DIAG = int(os.environ.get("MLA_CONV_DIAG", "0"))
ATOM_MAX_RLX = "atom.relaxed.gpu.global.max.s32 {$w0}, [{$r0}], {$r1};"
FENCE_ACQREL_GPU = "fence.acq_rel.gpu;"
ST_RLX_S32 = "st.relaxed.gpu.global.b32 [{$r0}], {$r1};"
LD_ACQ_S32 = "ld.acquire.gpu.global.b32 {$w0}, [{$r0}];"
STG_V4_C = "st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};"
# pf: a key's shadow row (1024 B) and its pool row's rope bytes (128 B at ROPE_OFF) prefetched into L2
PF_SHADOW = "cp.async.bulk.prefetch.L2.global [{$r0}], 1024;"
PF_ROPE = "cp.async.bulk.prefetch.L2.global [{$r0}], 128;"
# tg (TMA gather): the selected pool rows TMA-gathered raw (tile::gather4, 4 rows per op) into a raw ring and
# dequantized into the K stages by the 4 producer warps (FlashMLA's sm100 sparse decode structure: its raw KV
# producer warp + KVBlockDequantizer warpgroup), no ShadowPrep. The pool is a [slots, 164] uint32 tensor map; a box of
# TG_BOX words per row: 168 (672 B: the 656-byte row + 16 bytes of the TMA's out-of-bounds zero fill; rows 32 mod 128
# bytes apart: the dequant's LDS.64 pairs rows (4 b, 4 b + 2) and (4 b + 1, 4 b + 3) per wavefront) or 164 (656 B: the
# exact row, the 4 rows of an op packed, each op's destination 128-byte aligned)
TG_BOX = int(os.environ.get("MLA_TG_BOX", "168"))
TG_OP_BYTES = 2688                              # 4 rows per gather4 op (21 x 128 B): 4 x 672, or 4 x 656 + 64 padding
RAW_STAGE = (KEYS // 4) * TG_OP_BYTES           # 21.0 KB: one raw stage of 32 rows
G4 = ("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
      "[{$r0}], [{$r1}, {{$r2}, {$r3}, {$r4}, {$r5}, {$r6}}], [{$r7}];")
LDS_V2_B32 = "ld.shared.v2.b32 {{$w0}, {$w1}}, [{$r0}];"
# tg's dequant: MLA_TG_DQ "fm" -- FlashMLA's sequence (helpers.h fp8x2_to_bf16x2_with_scale): e4m3x2 -> f16x2 (exact)
# -> f32 -> bf16x2 (exact: every e4m3 value is a BF16 value), then one mul.rn.bf16x2 by the BF16 scale pair (the exact
# product rounded once: DQ4_BF16's bits, 10 instructions per 4 elements instead of 12 + the scale's conversion, which
# is hoisted per row and tile); "bf16" -- DQ4_BF16
TG_DQ = os.environ.get("MLA_TG_DQ", "fm")
DQ4_FM = ("{\n.reg .b16 b0, b1, h0, h1, h2, h3;\n.reg .b32 p0, p1, q0, q1;\n.reg .f32 f0, f1, f2, f3;\n"
          "mov.b32 {b0, b1}, {$r0};\ncvt.rn.f16x2.e4m3x2 p0, b0;\ncvt.rn.f16x2.e4m3x2 p1, b1;\n"
          "mov.b32 {h0, h1}, p0;\nmov.b32 {h2, h3}, p1;\n"
          "cvt.f32.f16 f0, h0;\ncvt.f32.f16 f1, h1;\ncvt.f32.f16 f2, h2;\ncvt.f32.f16 f3, h3;\n"
          "cvt.rn.bf16x2.f32 q0, f1, f0;\ncvt.rn.bf16x2.f32 q1, f3, f2;\n"
          "mul.rn.bf16x2 {$w0}, q0, {$r1};\nmul.rn.bf16x2 {$w1}, q1, {$r1};\n}")
BF16X2_OF_F32 = "{\n.reg .b16 sb;\ncvt.rn.bf16.f32 sb, {$r0};\nmov.b32 {$w0}, {sb, sb};\n}"


MLA_IKET = int(os.environ.get("MLA_IKET", "0"))


@cute.jit
def _ipush(name: cutlass.Constexpr[str], on: cutlass.Constexpr[bool]):
    if cutlass.const_expr(MLA_IKET and on):
        cute.experimental.iket.range_push(name)


@cute.jit
def _ipop(on: cutlass.Constexpr[bool]):
    if cutlass.const_expr(MLA_IKET and on):
        cute.experimental.iket.range_pop()


@cute.jit
def tg_raw_row(r: Int32) -> Int32:
    """Byte offset of raw row r (0 .. 31) within a raw stage."""
    if cutlass.const_expr(TG_BOX == 168):
        return r * Int32(TG_BOX * 4)
    else:
        return (r // Int32(4)) * Int32(TG_OP_BYTES) + (r % Int32(4)) * Int32(KV_ROW)


@cute.jit
def gather4(dst: Int32, desc: Int64, col: Int32, r0: Int32, r1: Int32, r2: Int32, r3: Int32, mbar: Int32):
    """Rows r0 .. r3 x one box of the descriptor's 2-D tensor (from column col) into dst (4 box rows)."""
    cute.arch.inline_ptx(G4, read_only_args=[dst, desc, col, r0, r1, r2, r3, mbar])


@cute.jit
def tma_desc_addr(atom: cute.CopyAtom) -> Int64:
    """Generic address of a TMA atom's descriptor (a kernel parameter), for hand-written TMA instructions."""
    ty = _cir.PtrType.get(_nv.TmaDescriptorTiledType.get(), _cir.AddressSpace.generic, 64)
    return _nv.get_tma_desc_addr(ty, _nv.atom_make_exec_tma(atom._trait.value)).toint()


def idesc(M: int, N: int, a_mn: bool = False) -> int:
    """tcgen05 instruction descriptor, kind::f16: D F32, A / B BF16, B K-major, A K- or MN-major."""
    return (1 << 4) | (1 << 7) | (1 << 10) | (int(a_mn) << 15) | ((N >> 3) << 17) | ((M >> 4) << 24)


@cute.jit
def umma(tmem: Int32, a_lo: Int32, b_lo: Int32, acc: Int32, idsc: cutlass.Constexpr[int]):
    cute.arch.inline_ptx(UMMA % (hex(DESC_HI), hex(DESC_HI), "f16", hex(idsc)), read_only_args=[tmem, a_lo, b_lo, acc])


@cute.jit
def umma_ws(tmem: Int32, a_tmem: Int32, b_lo: Int32, acc: Int32, idsc: cutlass.Constexpr[int],
            b_hi: cutlass.Constexpr[int]):
    cute.arch.inline_ptx(UMMA_WS % (hex(b_hi), hex(idsc)), read_only_args=[tmem, a_tmem, b_lo, acc])


@cute.jit
def tmem_st32(taddr: Int32, w):
    """tcgen05.st.32x32b.x32: the warp's 32 lanes x 32 columns from w[0 .. 31] (lane = the thread's lane)."""
    regs = ", ".join("{$r%d}" % (i + 1) for i in range(32))
    cute.arch.inline_ptx("tcgen05.st.sync.aligned.32x32b.x32.b32 [{$r0}], {" + regs + "};",
                         read_only_args=[taddr] + list(w))


@cute.jit
def tmem_st16(taddr: Int32, w):
    regs = ", ".join("{$r%d}" % (i + 1) for i in range(16))
    cute.arch.inline_ptx("tcgen05.st.sync.aligned.32x32b.x16.b32 [{$r0}], {" + regs + "};",
                         read_only_args=[taddr] + list(w))


@cute.jit
def sw128(lin: Int32) -> Int32:
    return lin ^ ((lin & Int32(0x380)) >> 3)


@cute.jit
def bfind(x: Int32) -> Int32:
    """Position of the most significant set bit of x, -1 if x == 0."""
    return cute.arch.inline_ptx("bfind.u32 {$w0}, {$r0};", write_only_types=[Int32], read_only_args=[x])


class AttnRow16:
    def __init__(self, ns: int, scale: float, late_wait: bool = False, otf: bool = True, pmerge: bool = False,
                 extmerge: bool = False, otf2: bool = False, sel_smem: bool = False, conv: bool = False,
                 last: bool = True, nst: int = NST, pf: int = 0, qt: int = 0, tg: bool = False, nraw: int = 2):
        # nst: the K / V ring's stages (NST); pf (shadow path): the producers prefetch stage j + pf's shadow rows and
        # rope bytes into L2 (cp.async.bulk.prefetch) while issuing stage j's loads -- its cp.async then hits L2
        self.nst = int(nst)
        self.pf = int(pf)
        self.tg = bool(tg) and not conv
        self.nraw = int(nraw)
        if self.tg:
            otf = False
            otf2 = False
            pf = 0
            self.pf = 0
        # qt (shadow path): Q in tensor memory, FlashMLA's dual GEMM (sm100 head64 decode): Q's latent block pairs
        # (2 p, 2 p + 1) and its rope halves as 128 lanes (lane h: head h's even half, lane 64 + h: its odd half,
        # 144 columns), S(j) by tcgen05.mma.ws M = 64, N = 2 x 32 (B rows 0 .. 31: the stage's keys in block 2 p /
        # rope dims 0 .. 31, rows 32 .. 63: block 2 p + 1 / rope dims 32 .. 63) -- the accumulator's lane h holds
        # head h's even-half partial S, lane 64 + h its odd-half partial; softmax warps w, w ^ 2 exchange their
        # partials in shared memory. No Q tile in shared memory (its 72 KB go to the ring) and no Q operand reads
        # from shared memory per stage (ncu_run_002: the tensor core's shared-memory path at 51.5 % of its peak)
        # qt 2: the pair exchanges only the 16 partials the peer keeps (each warp the full S of 16 keys) and the
        # 16-key maxima (two pair barriers per stage, half the exchange buffer: room for a 5-stage ring)
        self.qt = bool(qt) and not otf and not conv
        self.qtx = int(qt) if self.qt else 0
        self.nsb = QT_NSB if self.qt else NSB
        # conv (shadow path): no ShadowPrep -- NCONV converter warps of every CTA convert the shadow rows of the
        # slots this CTA claims first (tag[s] <- 2 ep by atom.max: ep the call's epoch, 2 ep + 1 once converted),
        # wait for the other claimers' slots of each stage, and release the stage to the producers (cv[j]); the
        # CTA's selection range is sorted by slot first, so the rows of a request meet their shared slots at about
        # the same time and the conversions spread over the whole row instead of piling up at its start.
        # last: this launch's last CTA to finish publishes the call's epoch (ectr[0] = ep, ectr[1] the arrivals)
        self.conv = bool(conv) and not otf
        self.last = bool(last)
        if self.conv:
            sel_smem = True
        self.pmerge = bool(pmerge) and ns > 1      # the split merge by every split CTA (1 / ns each), see the merge
        # extmerge: no merge here -- the splits' partials / stats only, MlaMerge16 merges after the grid (plans of
        # several waves: the in-kernel forms either spin on CTAs of a later wave or serialize on the last arriver)
        self.extmerge = bool(extmerge) and ns > 1
        self.otf = bool(otf)
        # otf2 (with otf): the producers' FP8 loads are asynchronous, one stage ahead (cp.async into the stage's back
        # half), and each producer dequantizes its own staged bytes in place after a producer-only barrier
        self.otf2 = bool(otf2) and self.otf
        # sel_smem: the CTA's selection entries staged in shared memory by the bitmap pass (the producers read their
        # stage's slot ids there instead of a dependent global load per stage)
        self.sel_smem = bool(sel_smem)
        # late_wait (a second launch after an attention launch over other rows): the Q setup does not wait for the
        # preceding grid (whose own wait covered kc); every CTA waits for it just before exiting instead, so this grid
        # completes after it (the next kernel's PDL wait covers both launches)
        self.late_wait = late_wait
        self.ns = ns
        self.T = TOPK // KEYS                              # 64 stages per row
        assert 1 <= ns <= self.T
        self.tmax = (self.T + ns - 1) // ns
        self.ent = self.tmax * KEYS                        # entries per CTA (max)
        self.nwords = self.ent // 32                       # one bitmap word per stage
        self.scale = float(scale)
        self.threads = (MMAW + 1 + (NCONV if self.conv else 0)) * 32
        self.sortn = 32                                    # conv: the bitonic sort's size (a power of 2 >= ent)
        while self.sortn < self.ent:
            self.sortn *= 2
        self.sidn = self.sortn if self.conv else self.ent
        self.NQ = HEADS
        self.s_cols = KEYS                                 # one S buffer: M 64 x N 32 (qt: 128 lanes x 32)
        self.o_base = QT_OCOL if self.qt else self.nsb * self.s_cols
        self.tmem_cols = 512
        self.id_qk = idesc(64, KEYS)
        self.id_ws = idesc(64, 2 * KEYS)                   # qt: the dual S (.ws, N = 2 x 32)
        self.id_pv = idesc(128, self.NQ, a_mn=True)
        if self.qt:
            assert self.nsb * self.s_cols <= QT_QCOL and QT_QCOL + QT_QW <= self.o_base
        self.smem_bytes = (self.nst * KBUF + (0 if self.qt else BLOCKS * QBLOCK) + NPS // 2 * self.NQ * 128
                           + ((QT_XBUF if self.qtx == 1 else QT_XBUF2) + 1024 if self.qt else 0) + self.nwords * 4
                           + 2 * 64 * 4
                           + 2 * 64 * 4 + 64 * 4 * 3 + 2 * 4 * 4 + 32 * 8 + 64 + 3 * 1024 + 256
                           + (self.nst * 4 * KEYS * 4 + 16 if self.otf2 else 0)
                           + (self.sidn * 4 + 16 if self.sel_smem else 0)
                           + (self.tmax * 8 + 64 if self.conv else 0)
                           + (self.nraw * RAW_STAGE + 128 if self.tg else 0))
        assert self.smem_bytes <= 232448, self.smem_bytes
        assert (2 * self.nst + 2 * self.nsb + 2 * NPS + 2 + (self.nst if self.otf2 else 0)
                + (2 * self.nraw if self.tg else 0) <= 32)     # the 32 barriers

    @cute.jit
    def __call__(self, qabs: cute.Tensor, qr: cute.Tensor, shadow: cute.Tensor, kv: cute.Tensor, sel: cute.Tensor,
                 part: cute.Tensor, stats: cute.Tensor, cnt: cute.Tensor, out: cute.Tensor, tag: cute.Tensor,
                 ectr: cute.Tensor, rows: Int32, m0: Int32, stream):
        # the pool as a [slots, 164] uint32 tensor map for the raw-row gather4 (tg; built for every mode: one kernel
        # parameter, unused otherwise): one box of TG_BOX words x 1 row, no swizzle
        slots = cute.size(kv.shape) // KV_ROW
        kv32 = cute.make_tensor(cute.recast_ptr(kv.iterator, dtype=cutlass.Uint32),
                                cute.make_layout((KV_ROW // 4, slots), stride=(1, KV_ROW // 4)))
        box_lay = cute.make_layout((TG_BOX, 1), stride=(1, TG_BOX))
        tma_atom, _ = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), kv32, box_lay, (TG_BOX, 1))
        self.kernel(qabs, qr, shadow, kv, sel, part, stats, cnt, out, tag, ectr, m0, tma_atom).launch(
            grid=[self.ns, rows, 1], block=[self.threads, 1, 1], smem=self.smem_bytes, stream=stream, use_pdl=True,
            min_blocks_per_mp=1)

    @cute.jit
    def sort_entries(self, sel: cute.Tensor, sbase: Int32, nrange: Int32, sids: cute.Tensor, t: Int32):
        """conv: sids[0 .. sortn) = the CTA's selection entries (invalid ones and the padding as INT_MAX) sorted
        ascending by an in-place bitonic network over every thread of the CTA (full-CTA barriers)."""
        for i in cutlass.range_constexpr((self.sortn + self.threads - 1) // self.threads):
            e = t + i * self.threads
            if e < self.sortn:
                v = Int32(INT_MAX)
                if e < nrange:
                    w = sel[sbase + e]
                    v = w if w >= Int32(0) else Int32(INT_MAX)
                sids[e] = v
        cute.arch.barrier()
        kk = 2 if not (CONV_DIAG & 4) else 2 * self.sortn
        while kk <= self.sortn:
            jj = kk // 2
            while jj >= 1:
                for pp in cutlass.range_constexpr((self.sortn // 2 + self.threads - 1) // self.threads):
                    i = t + pp * self.threads
                    if i < self.sortn // 2:
                        pos = Int32(2) * i - (i & Int32(jj - 1))
                        a = sids[pos]
                        b = sids[pos + jj]
                        up = (pos & Int32(kk)) == Int32(0)
                        lo = a if a < b else b
                        hi = b if a < b else a
                        sids[pos] = lo if up else hi
                        sids[pos + jj] = hi if up else lo
                cute.arch.barrier()
                jj //= 2
            kk *= 2

    @cute.jit
    def conv_round(self, msk: cute.Tensor, sls, shb: Int64, kvb: Int64, lane: Int32):
        """conv: up to CONV_U of the claimed slots (the lowest set bits of the warp-uniform masks msk over the warp's
        entries sls) converted into the shadow -- lane l the elements 16 l .. 16 l + 15 (tile scale l // 8), every
        load first -- and their bits cleared."""
        ss = []
        for u in cutlass.range_constexpr(CONV_U):
            src = Int32(-1)
            for k in cutlass.range_constexpr(CONV_B):
                mk = msk[k]
                take = (src < Int32(0)) & (mk != Int32(0))
                b = bfind(mk & (Int32(0) - mk))
                v = cute.arch.shuffle_sync(sls[k], b & Int32(31))
                src = v if take else src
                msk[k] = (mk & (mk - Int32(1))) if take else mk
            ss.append(src)
        vals = []
        for u in cutlass.range_constexpr(CONV_U):
            s_ = ss[u] if ss[u] >= Int32(0) else Int32(0)
            row = kvb + s_.to(Int64) * Int64(KV_ROW)
            w = cute.arch.inline_ptx(LDG_V4_B32, write_only_types=[Int32] * 4,
                                     read_only_args=[row + (lane * Int32(16)).to(Int64)])
            sc = cute.arch.inline_ptx(LDG_F32, write_only_types=[Float32],
                                      read_only_args=[row + (Int32(512) + (lane // Int32(8)) * Int32(4)).to(Int64)])
            vals.append((w, sc))
        for u in cutlass.range_constexpr(CONV_U):
            if ss[u] >= Int32(0):
                (w0, w1, w2, w3), sc = vals[u]
                o = []
                for wv in (w0, w1, w2, w3):
                    d0, d1 = cute.arch.inline_ptx(DQ4_BF16, write_only_types=[Int32, Int32], read_only_args=[wv, sc])
                    o.append(d0)
                    o.append(d1)
                dst = shb + ss[u].to(Int64) * Int64(SH_ROW) + (lane * Int32(32)).to(Int64)
                cute.arch.inline_ptx(STG_V4_C, read_only_args=[dst, o[0], o[1], o[2], o[3]])
                cute.arch.inline_ptx(STG_V4_C, read_only_args=[dst + Int64(16), o[4], o[5], o[6], o[7]])

    @cute.jit
    def converter(self, cw: Int32, lane: Int32, nsub: Int32, sids: cute.Tensor, tag: cute.Tensor, kv: cute.Tensor,
                  shadow: cute.Tensor, cv, ep2: Int32):
        """conv: converter warp cw's batches bi = cw, cw + NCONV, .. of CONV_B stages of the CTA's sorted entries:
        claim (atom.max tag <- 2 ep, relaxed; one fence after the batch's claims acquires the slots already done),
        convert the claimed slots, fence + mark them done (2 ep + 1), poll the other claimers' slots until done
        (ld.acquire, warp-uniform loop), then release every stage of the batch to the producers (cv[j])."""
        tg = tag.iterator.toint()
        kvb = kv.iterator.toint()
        shb = shadow.iterator.toint()
        msk = cute.make_rmem_tensor((CONV_B,), Int32)
        pend = cute.make_rmem_tensor((CONV_B,), Int32)
        nb = (nsub + Int32(CONV_B - 1)) // Int32(CONV_B)
        for bi in cutlass.range(cw, nb, NCONV, unroll=1):
            j0 = bi * Int32(CONV_B)
            if cutlass.const_expr(not (CONV_DIAG & 1)):
                self.conv_batch(j0, lane, nsub, sids, tg, kvb, shb, msk, pend, ep2)
            cute.arch.sync_warp()
            if lane == Int32(0):
                for k in cutlass.range_constexpr(CONV_B):
                    if j0 + Int32(k) < nsub:
                        cute.arch.mbarrier_arrive(cv + (j0 + Int32(k)))

    @cute.jit
    def conv_batch(self, j0: Int32, lane: Int32, nsub: Int32, sids: cute.Tensor, tg: Int64, kvb: Int64, shb: Int64,
                   msk: cute.Tensor, pend: cute.Tensor, ep2: Int32):
        """conv: one batch of CONV_B stages from stage j0: claims, conversion of the claimed slots, done marks, polls."""
        done = ep2 + Int32(1)
        sls = []
        for k in cutlass.range_constexpr(CONV_B):
            v = Int32(-1)
            if j0 + Int32(k) < nsub:
                v = sids[(j0 + Int32(k)) * Int32(KEYS) + lane]
            sls.append(v)
        olds = []
        for k in cutlass.range_constexpr(CONV_B):
            o = done
            if sls[k] >= Int32(0):
                o = cute.arch.inline_ptx(ATOM_MAX_RLX, write_only_types=[Int32],
                                         read_only_args=[tg + sls[k].to(Int64) * Int64(4), ep2])
            olds.append(o)
        cute.arch.inline_ptx(FENCE_ACQREL_GPU)
        anym = Int32(0)
        for k in cutlass.range_constexpr(CONV_B):
            msk[k] = cute.arch.vote_ballot_sync((sls[k] >= Int32(0)) & (olds[k] < ep2))
            anym = anym | msk[k]
        while anym != Int32(0):
            self.conv_round(msk, sls, shb, kvb, lane)
            anym = Int32(0)
            for k in cutlass.range_constexpr(CONV_B):
                anym = anym | msk[k]
        cute.arch.inline_ptx(FENCE_ACQREL_GPU)
        for k in cutlass.range_constexpr(CONV_B):
            if (sls[k] >= Int32(0)) & (olds[k] < ep2):
                cute.arch.inline_ptx(ST_RLX_S32, read_only_args=[tg + sls[k].to(Int64) * Int64(4), done])
        if cutlass.const_expr(not (CONV_DIAG & 2)):
            # the other claimers' slots of the batch (claimed but not yet done when this warp claimed): poll
            anyp = Int32(0)
            for k in cutlass.range_constexpr(CONV_B):
                pk = (sls[k] >= Int32(0)) & (olds[k] < done) & (olds[k] >= ep2)
                pend[k] = Int32(1) if pk else Int32(0)
                anyp = anyp | cute.arch.vote_ballot_sync(pk)
            while anyp != Int32(0):
                anyp = Int32(0)
                for k in cutlass.range_constexpr(CONV_B):
                    if pend[k] != Int32(0):
                        cur = cute.arch.inline_ptx(LD_ACQ_S32, write_only_types=[Int32],
                                                   read_only_args=[tg + sls[k].to(Int64) * Int64(4)])
                        pend[k] = Int32(1) if cur < done else Int32(0)
                    anyp = anyp | cute.arch.vote_ballot_sync(pend[k] != Int32(0))

    @cute.jit
    def tg_issue(self, v: Int32, dummy: Int32, desc: Int64, dst: Int32, bar, lane: Int32):
        """tg: warp PRW gathers one raw stage of 32 pool rows: lane l holds the stage's entry l (v; < 0: the dummy
        row), lane 0 arms the stage's barrier with the stage's bytes and issues the 8 gather4 ops (rows 4 i .. 4 i + 3
        of the stage, TG_BOX-word boxes) into dst + i TG_OP_BYTES."""
        row = v if v >= Int32(0) else dummy
        rws = []
        for i in cutlass.range_constexpr(KEYS):
            rws.append(cute.arch.shuffle_sync(row, Int32(i)))
        if lane == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(bar, KEYS * TG_BOX * 4)
            mb = bar.toint()
            for i in cutlass.range_constexpr(KEYS // 4):
                gather4(dst + Int32(i * TG_OP_BYTES), desc, Int32(0), rws[4 * i], rws[4 * i + 1], rws[4 * i + 2],
                        rws[4 * i + 3], mb)

    @cute.jit
    def issue_s(self, j, tmem_base, full, s_free, s_full):
        """S(j) = Q . K(j)^T into S buffer j % NSB once stage j's rows landed and S(j - NSB) was read out."""
        st = j % self.nst
        par = j % self.nsb
        _ipush("mma_wait_full", True)
        cute.arch.mbarrier_wait(full + st, (j // self.nst) % 2)
        _ipop(True)
        # consumer-side proxy fence: the producers' cp.async writes (generic proxy) -> the MMA (async proxy)
        cute.arch.fence_proxy("async.shared", space="cta")
        _ipush("mma_wait_sfree", True)
        if j >= self.nsb:
            cute.arch.mbarrier_wait(s_free + par, ((j - self.nsb) // self.nsb) % 2)
        _ipop(True)
        cute.arch.inline_ptx(FENCE_AFTER)
        tmem = tmem_base[0]
        kdesc = tmem_base[1] + st * (KBUF // 16)
        if cutlass.const_expr(self.qt):
            # the dual S: latent pair p (B rows 0 .. 31 block 2 p, rows 32 .. 63 block 2 p + 1: the next 4 KB, SBO
            # 1024), then the rope halves (block 8 as 64 rows x 64 B, SW64); A = Q's columns in tensor memory
            qa = tmem + Int32(QT_QCOL)
            with cute.arch.elect_one():
                for pp in cutlass.range_constexpr(4):
                    for ks in cutlass.range_constexpr(4):
                        umma_ws(tmem + par * self.s_cols, qa + Int32(32 * pp + 8 * ks),
                                kdesc + (2 * pp * BLK + ks * 32) // 16, Int32(0 if (pp == 0 and ks == 0) else 1),
                                self.id_ws, DESC_HI)
                for ks in cutlass.range_constexpr(2):
                    umma_ws(tmem + par * self.s_cols, qa + Int32(128 + 8 * ks),
                            kdesc + ((BLOCKS - 1) * BLK + ks * 32) // 16, Int32(1), self.id_ws, DESC_HI_SW64)
                tcgen05.commit(s_full + par)
        else:
            qdesc = tmem_base[2]
            with cute.arch.elect_one():
                for bb in cutlass.range_constexpr(BLOCKS):
                    for ks in cutlass.range_constexpr(4):             # 4 x K = 16 BF16 (32 B) per 128-byte row
                        umma(tmem + par * self.s_cols, qdesc + (bb * QBLOCK + ks * 32) // 16,
                             kdesc + (bb * BLK + ks * 32) // 16, Int32(0 if (bb == 0 and ks == 0) else 1), self.id_qk)
                tcgen05.commit(s_full + par)

    @cute.jit
    def otf2_issue(self, j, sel, sbase, kl, pw, dummy, kvb, kb, scb, xs, f8full):
        """otf2: stage j's cp.async of this producer (key kl, part pw): 8 FP8 chunks into the staging, the part's
        scale, 2 rope chunks into block 8; then the arrive (noinc) on the stage's f8full barrier."""
        st = j % self.nst
        v = sel[sbase + j * Int32(KEYS) + kl]
        row = kvb + (v if v >= Int32(0) else dummy).to(Int64) * Int64(KV_ROW)
        dst0 = kb + st * Int32(KBUF)
        stg = dst0 + Int32(F8OFF) + pw * Int32(BLK) + kl * Int32(128)
        src = row + (pw * Int32(128)).to(Int64)
        for c in cutlass.range_constexpr(8):
            cute.arch.inline_ptx(CP_ASYNC, read_only_args=[stg + (Int32(c * 16) ^ xs), src + Int64(c * 16)])
        cute.arch.inline_ptx(CP_ASYNC_CA4, read_only_args=[
            scb + (st * Int32(4 * KEYS) + pw * Int32(KEYS) + kl) * Int32(4), row + (Int32(512) + pw * Int32(4)).to(Int64)])
        for r in cutlass.range_constexpr(2):
            rc = pw * Int32(2) + Int32(r)
            cute.arch.inline_ptx(CP_ASYNC, read_only_args=[
                dst0 + Int32((BLOCKS - 1) * BLK) + sw128(kl * Int32(128) + rc * Int32(16)),
                row + (Int32(ROPE_OFF) + rc * Int32(16)).to(Int64)])
        cute.arch.inline_ptx(CP_ASYNC_ARRIVE, read_only_args=[(f8full + st).toint()])

    @cute.jit
    def q_to_tmem(self, qabs: cute.Tensor, qr: cute.Tensor, m: Int32, warp: Int32, lane: Int32,
                  tmem_base: cute.Tensor):
        """qt: row m's query into tensor memory (FlashMLA's dual layout), warps 0 .. 7: the warp's lane quarter
        l = 32 (warp % 4) + lane is head l % 64's half l // 64 -- latent pair p (columns QT_QCOL + 32 p ..): dims
        128 p + 64 half .. + 63 (warps 0 .. 3 pairs 0, 1 and the rope, warps 4 .. 7 pairs 2, 3), the rope (columns
        QT_QCOL + 128 ..): dims 32 half .. + 31. Column c holds the BF16 pair (2 c, 2 c + 1) of the run, as loaded."""
        qd4 = warp % Int32(4)
        ql = qd4 * Int32(32) + lane
        h = ql % Int32(64)
        hf = ql // Int32(64)
        taddr = tmem_base[0] + ((qd4 * Int32(32)) << Int32(16)) + Int32(QT_QCOL)
        qab = qabs.iterator.toint() + ((m * Int32(HEADS) + h) * Int32(LAT * 2)).to(Int64)
        qrb = qr.iterator.toint() + ((m * Int32(HEADS) + h) * Int32(ROPE_W * 2)).to(Int64)
        pb = (warp // Int32(4)) * Int32(2)
        lat = []
        for pi in cutlass.range_constexpr(2):
            src = qab + ((pb + Int32(pi)) * Int32(256) + hf * Int32(128)).to(Int64)
            ws = []
            for c in cutlass.range_constexpr(8):
                w4 = cute.arch.inline_ptx(LDG_V4_B32, write_only_types=[Int32] * 4,
                                          read_only_args=[src + Int64(16 * c)])
                for x in w4:
                    ws.append(x)
            lat.append(ws)
        if warp < Int32(4):
            srcr = qrb + (hf * Int32(64)).to(Int64)
            rw = []
            for c in cutlass.range_constexpr(4):
                w4 = cute.arch.inline_ptx(LDG_V4_B32, write_only_types=[Int32] * 4,
                                          read_only_args=[srcr + Int64(16 * c)])
                for x in w4:
                    rw.append(x)
            tmem_st16(taddr + Int32(128), rw)
        for pi in cutlass.range_constexpr(2):
            tmem_st32(taddr + (pb + Int32(pi)) * Int32(32), lat[pi])
        cute.arch.inline_ptx("tcgen05.wait::st.sync.aligned;")

    @cute.jit
    def softmax_qt(self, nsub: Int32, warp: Int32, lane: Int32, tm_ptr, s_full, s_free, o_done, p_full,
                   vbits: cute.Tensor, xbuf: cute.Tensor, rP: cute.Tensor, alpha_s: cute.Tensor, flags: cute.Tensor,
                   c2s: cute.Tensor, lsum: cute.Tensor, mst: cute.Tensor, fsc: cute.Tensor):
        """qt softmax, warp w (0 .. 3): lane = query q = 32 (w % 2) + lane's partial S over the 32 keys of the stage
        (w < 2: the even half, w >= 2: the odd half: TMEM lanes 32 w ..), the pair (w, w ^ 2) exchanges its partials
        in shared memory (one 64-thread barrier per stage; double-buffered by stage parity), then both warps hold
        the full S of their 32 queries x 32 keys and compute the same max / P / l (S = own + peer: commutative, the
        same bits in both); warp w stores P's keys 16 (w // 2) .. + 15, warps 0, 1 the per-query statistics."""
        q = (warp % Int32(2)) * Int32(32) + lane
        hk = warp // Int32(2)
        c2 = c2s[q]
        neg = Float32(NEG_BIG)
        ldS = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        sS_l = cute.make_layout((128, KEYS), stride=(65536, 1))
        ldS_tiled = tcgen05.make_tmem_copy(ldS, cute.make_tensor(tm_ptr, sS_l))
        ldS_thr = ldS_tiled.get_slice(warp * Int32(32) + lane)
        rS = cute.make_fragment_like(ldS_thr.partition_D(cute.make_identity_tensor((128, KEYS))), Float32)
        s_all = cute.make_tensor(tm_ptr, cute.make_layout((128, (KEYS, self.nsb)), stride=(65536, (1, self.s_cols))))
        xb = xbuf.iterator.toint()
        m_run = Float32(NEG_BIG)
        l_run = Float32(0.0)
        for j in cutlass.range(nsub, unroll=1):
            par = j % 2
            sb = j % self.nsb
            cute.arch.mbarrier_wait(s_full + sb, (j // self.nsb) % 2)
            cute.copy(ldS_tiled, ldS_thr.partition_S(s_all[(None, (None, sb))]), rS)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.inline_ptx(FENCE_BEFORE)
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(s_free + sb)        # this warp's S(j) loads are complete
            xo = xb + ((par * Int32(4) + warp) * Int32(8)) * Int32(512) + lane * Int32(16)
            for i4 in cutlass.range_constexpr(8):
                cute.arch.inline_ptx(STS_V4_F32, read_only_args=[
                    xo + Int32(512 * i4), rS[4 * i4], rS[4 * i4 + 1], rS[4 * i4 + 2], rS[4 * i4 + 3]])
            if warp % Int32(2) == Int32(0):
                cute.arch.barrier(barrier_id=4, number_of_threads=64)
            else:
                cute.arch.barrier(barrier_id=5, number_of_threads=64)
            xi = xb + ((par * Int32(4) + (warp ^ Int32(2))) * Int32(8)) * Int32(512) + lane * Int32(16)
            for i4 in cutlass.range_constexpr(8):
                v0, v1, v2, v3 = cute.arch.inline_ptx(LDS_V4_F32, write_only_types=[Float32] * 4,
                                                      read_only_args=[xi + Int32(512 * i4)])
                rS[4 * i4] = rS[4 * i4] + v0
                rS[4 * i4 + 1] = rS[4 * i4 + 1] + v1
                rS[4 * i4 + 2] = rS[4 * i4 + 2] + v2
                rS[4 * i4 + 3] = rS[4 * i4 + 3] + v3
            va = vbits[j]
            if va != Int32(-1):                               # masked keys in the stage (rare)
                for i in cutlass.range_constexpr(KEYS):
                    ok = ((va >> i) & 1) != 0
                    rS[i] = rS[i] if ok else neg
            tr = cute.make_rmem_tensor((16,), Float32)
            for i in cutlass.range_constexpr(16):
                tr[i] = cute.arch.fmax(rS[i], rS[i + 16])
            for lv in cutlass.range_constexpr(4):
                for i in cutlass.range_constexpr(8 >> lv):
                    tr[i] = cute.arch.fmax(tr[i], tr[i + (8 >> lv)])
            lmax = tr[0]
            moved = (lmax - m_run) * c2 > Float32(TAU)
            tmx = lmax if moved else m_run
            al = cute.arch.inline_ptx(EX2_FTZ, write_only_types=[Float32], read_only_args=[(m_run - tmx) * c2])
            m_run = tmx
            moff = cute.arch.fmax(tmx, Float32(-1.0e30)) * c2
            for i in cutlass.range_constexpr(KEYS):
                rS[i] = cute.arch.inline_ptx(EX2_FTZ, write_only_types=[Float32], read_only_args=[rS[i] * c2 - moff])
            for i in cutlass.range_constexpr(16):
                tr[i] = rS[i] + rS[i + 16]
            for lv in cutlass.range_constexpr(4):
                for i in cutlass.range_constexpr(8 >> lv):
                    tr[i] = tr[i] + tr[i + (8 >> lv)]
            l_run = l_run * al + tr[0]
            # P's BF16 words of keys 16 hk + 2 k, + 1 (k < 8)
            ow = cute.make_rmem_tensor((8,), Int32)
            for k in cutlass.range_constexpr(8):
                lo = rS[2 * k] if hk == Int32(0) else rS[16 + 2 * k]
                hi = rS[2 * k + 1] if hk == Int32(0) else rS[16 + 2 * k + 1]
                ow[k] = cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32], read_only_args=[lo, hi])
            ps = j % NPS
            if j >= NPS:
                cute.arch.mbarrier_wait(o_done + ps, ((j - NPS) // NPS) % 2)   # PV(j - NPS): P slot free
            pb0 = rP.iterator.toint() + (ps // 2) * Int32(self.NQ * 128) + q * Int32(128)
            c0 = par * Int32(4) + hk * Int32(2)                 # 16-byte chunk of the row (before the swizzle)
            x7 = q % Int32(8)
            cute.arch.inline_ptx(STS_V4, read_only_args=[pb0 + ((c0 ^ x7) * Int32(16)), ow[0], ow[1], ow[2], ow[3]])
            cute.arch.inline_ptx(STS_V4, read_only_args=[
                pb0 + (((c0 + Int32(1)) ^ x7) * Int32(16)), ow[4], ow[5], ow[6], ow[7]])
            if warp < Int32(2):
                alpha_s[ps * 64 + q] = al
                if moved:
                    flags[ps * 4 + q // Int32(16)] = j          # chunk q // 16 rescales at stage j (benign race)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(p_full + ps)
        if warp < Int32(2):
            lsum[q] = l_run
            mv = m_run * (c2 * Float32(1.0 / LOG2E))           # raw max -> natural-log logit units
            mst[q] = mv if m_run > Float32(-1.0e30) else Float32(NEG_BIG)
            fsc[q] = Float32(1.0) / l_run if l_run > Float32(0.0) else Float32(0.0)

    @cute.jit
    def pair_bar(self, warp: Int32):
        if warp % Int32(2) == Int32(0):
            cute.arch.barrier(barrier_id=4, number_of_threads=64)
        else:
            cute.arch.barrier(barrier_id=5, number_of_threads=64)

    @cute.jit
    def softmax_qt2(self, nsub: Int32, warp: Int32, lane: Int32, tm_ptr, s_full, s_free, o_done, p_full,
                    vbits: cute.Tensor, xbuf: cute.Tensor, rP: cute.Tensor, alpha_s: cute.Tensor, flags: cute.Tensor,
                    c2s: cute.Tensor, lsum: cute.Tensor, mst: cute.Tensor, fsc: cute.Tensor):
        """qt 2 softmax (FlashMLA's exchange), warp w (0 .. 3), query q = 32 (w % 2) + lane, keys 16 hk .. + 15 (hk =
        w // 2): the pair (w, w ^ 2) swaps the 16 partials the other keeps (barrier 1), each sums its keys' S and
        swaps the 16-key max (barrier 2): the same row max in both, so the same lazy-rescale decision, alpha and P
        reference; l per warp (the same alpha), summed by warps 0, 1 at the end. Buffers by stage parity:
        partials [par][w][4][32 lanes] float4, maxima [par][w][32], the end's l parts [64]."""
        q = (warp % Int32(2)) * Int32(32) + lane
        hk = warp // Int32(2)
        c2 = c2s[q]
        neg = Float32(NEG_BIG)
        ldS = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
        sS_l = cute.make_layout((128, KEYS), stride=(65536, 1))
        ldS_tiled = tcgen05.make_tmem_copy(ldS, cute.make_tensor(tm_ptr, sS_l))
        ldS_thr = ldS_tiled.get_slice(warp * Int32(32) + lane)
        rS = cute.make_fragment_like(ldS_thr.partition_D(cute.make_identity_tensor((128, KEYS))), Float32)
        s_all = cute.make_tensor(tm_ptr, cute.make_layout((128, (KEYS, self.nsb)), stride=(65536, (1, self.s_cols))))
        xb = xbuf.iterator.toint()
        mxb = xb + Int32(2 * 4 * 32 * 16 * 4)
        lpb = mxb + Int32(2 * 4 * 32 * 4)
        my = cute.make_rmem_tensor((16,), Float32)
        m_run = Float32(NEG_BIG)
        l_run = Float32(0.0)
        for j in cutlass.range(nsub, unroll=1):
            par = j % 2
            sb = j % self.nsb
            _ipush("sm_wait_s", True)
            cute.arch.mbarrier_wait(s_full + sb, (j // self.nsb) % 2)
            _ipop(True)
            _ipush("sm_stage", True)
            cute.copy(ldS_tiled, ldS_thr.partition_S(s_all[(None, (None, sb))]), rS)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.inline_ptx(FENCE_BEFORE)
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(s_free + sb)        # this warp's S(j) loads are complete
            # the peer's keys (16 (1 - hk) + i) out, this warp's keys (16 hk + i) kept
            xo = xb + ((par * Int32(4) + warp) * Int32(4)) * Int32(512) + lane * Int32(16)
            for i4 in cutlass.range_constexpr(4):
                o = []
                for e in cutlass.range_constexpr(4):
                    o.append(rS[16 + 4 * i4 + e] if hk == Int32(0) else rS[4 * i4 + e])
                cute.arch.inline_ptx(STS_V4_F32, read_only_args=[xo + Int32(512 * i4), o[0], o[1], o[2], o[3]])
            for i in cutlass.range_constexpr(16):
                my[i] = rS[i] if hk == Int32(0) else rS[16 + i]
            self.pair_bar(warp)
            xi = xb + ((par * Int32(4) + (warp ^ Int32(2))) * Int32(4)) * Int32(512) + lane * Int32(16)
            for i4 in cutlass.range_constexpr(4):
                v0, v1, v2, v3 = cute.arch.inline_ptx(LDS_V4_F32, write_only_types=[Float32] * 4,
                                                      read_only_args=[xi + Int32(512 * i4)])
                my[4 * i4] = my[4 * i4] + v0
                my[4 * i4 + 1] = my[4 * i4 + 1] + v1
                my[4 * i4 + 2] = my[4 * i4 + 2] + v2
                my[4 * i4 + 3] = my[4 * i4 + 3] + v3
            va = vbits[j]
            if va != Int32(-1):                               # masked keys in the stage (rare)
                wa = va >> (hk * Int32(16))
                for i in cutlass.range_constexpr(16):
                    ok = ((wa >> i) & 1) != 0
                    my[i] = my[i] if ok else neg
            tr = cute.make_rmem_tensor((8,), Float32)
            for i in cutlass.range_constexpr(8):
                tr[i] = cute.arch.fmax(my[i], my[i + 8])
            for lv in cutlass.range_constexpr(3):
                for i in cutlass.range_constexpr(4 >> lv):
                    tr[i] = cute.arch.fmax(tr[i], tr[i + (4 >> lv)])
            mo = mxb + ((par * Int32(4) + warp) * Int32(32) + lane) * Int32(4)
            cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};", read_only_args=[mo, tr[0]])
            self.pair_bar(warp)
            mi = mxb + ((par * Int32(4) + (warp ^ Int32(2))) * Int32(32) + lane) * Int32(4)
            lmax = cute.arch.fmax(tr[0], cute.arch.inline_ptx(LDS_F32, write_only_types=[Float32],
                                                               read_only_args=[mi]))
            moved = (lmax - m_run) * c2 > Float32(TAU)
            tmx = lmax if moved else m_run
            al = cute.arch.inline_ptx(EX2_FTZ, write_only_types=[Float32], read_only_args=[(m_run - tmx) * c2])
            m_run = tmx
            moff = cute.arch.fmax(tmx, Float32(-1.0e30)) * c2
            for i in cutlass.range_constexpr(16):
                my[i] = cute.arch.inline_ptx(EX2_FTZ, write_only_types=[Float32], read_only_args=[my[i] * c2 - moff])
            for i in cutlass.range_constexpr(8):
                tr[i] = my[i] + my[i + 8]
            for lv in cutlass.range_constexpr(3):
                for i in cutlass.range_constexpr(4 >> lv):
                    tr[i] = tr[i] + tr[i + (4 >> lv)]
            l_run = l_run * al + tr[0]
            ow = cute.make_rmem_tensor((8,), Int32)
            for k in cutlass.range_constexpr(8):
                ow[k] = cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32], read_only_args=[my[2 * k],
                                                                                                   my[2 * k + 1]])
            ps = j % NPS
            _ipop(True)
            _ipush("sm_wait_odone", True)
            if j >= NPS:
                cute.arch.mbarrier_wait(o_done + ps, ((j - NPS) // NPS) % 2)   # PV(j - NPS): P slot free
            _ipop(True)
            pb0 = rP.iterator.toint() + (ps // 2) * Int32(self.NQ * 128) + q * Int32(128)
            c0 = par * Int32(4) + hk * Int32(2)                 # 16-byte chunk of the row (before the swizzle)
            x7 = q % Int32(8)
            cute.arch.inline_ptx(STS_V4, read_only_args=[pb0 + ((c0 ^ x7) * Int32(16)), ow[0], ow[1], ow[2], ow[3]])
            cute.arch.inline_ptx(STS_V4, read_only_args=[
                pb0 + (((c0 + Int32(1)) ^ x7) * Int32(16)), ow[4], ow[5], ow[6], ow[7]])
            if warp < Int32(2):
                alpha_s[ps * 64 + q] = al
                if moved:
                    flags[ps * 4 + q // Int32(16)] = j          # chunk q // 16 rescales at stage j (benign race)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(p_full + ps)
        if warp >= Int32(2):
            cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};", read_only_args=[lpb + q * Int32(4), l_run])
        self.pair_bar(warp)
        if warp < Int32(2):
            lt = l_run + cute.arch.inline_ptx(LDS_F32, write_only_types=[Float32], read_only_args=[lpb + q * Int32(4)])
            lsum[q] = lt
            mv = m_run * (c2 * Float32(1.0 / LOG2E))           # raw max -> natural-log logit units
            mst[q] = mv if m_run > Float32(-1.0e30) else Float32(NEG_BIG)
            fsc[q] = Float32(1.0) / lt if lt > Float32(0.0) else Float32(0.0)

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
    def kernel(self, qabs: cute.Tensor, qr: cute.Tensor, shadow: cute.Tensor, kv: cute.Tensor, sel: cute.Tensor,
               part: cute.Tensor, stats: cute.Tensor, cnt: cute.Tensor, out: cute.Tensor, tag: cute.Tensor,
               ectr: cute.Tensor, m0: Int32, tma_atom: cute.CopyAtom):
        t, _, _ = cute.arch.thread_idx()
        s, mr, _ = cute.arch.block_idx()
        m = m0 + mr                          # the row (qy / sel / out / cnt); mr: the launch's row (part / stats)
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        smem = cutlass.utils.SmemAllocator()
        rK = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((self.nst * KBUF,)), byte_alignment=1024)
        if cutlass.const_expr(self.tg):
            rRaw = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((self.nraw * RAW_STAGE,)), byte_alignment=128)
        if cutlass.const_expr(not self.qt):
            rQ = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((BLOCKS * QBLOCK,)), byte_alignment=1024)
        rP = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((NPS // 2 * self.NQ * 128,)), byte_alignment=1024)
        if cutlass.const_expr(self.qt):
            xbuf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((QT_XBUF if self.qtx == 1 else QT_XBUF2,)),
                                        byte_alignment=1024)
        vbits = smem.allocate_tensor(Int32, cute.make_layout((self.nwords,)), byte_alignment=16)
        alpha_s = smem.allocate_tensor(Float32, cute.make_layout((NPS * 64,)), byte_alignment=16)
        c2s = smem.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)
        lsum = smem.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)
        mst = smem.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)
        fsc = smem.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)   # 1 / l per query
        flags = smem.allocate_tensor(Int32, cute.make_layout((NPS * 4,)), byte_alignment=16)
        rq_stage = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        bars = smem.allocate_tensor(cutlass.Int64, cute.make_layout((32,)), byte_alignment=8)
        tmem_base = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        misc = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        if cutlass.const_expr(self.otf2):
            f8sc = smem.allocate_tensor(Float32, cute.make_layout((self.nst * 4 * KEYS,)), byte_alignment=16)
        if cutlass.const_expr(self.sel_smem):
            sids = smem.allocate_tensor(Int32, cute.make_layout((self.sidn,)), byte_alignment=16)
        if cutlass.const_expr(self.conv):
            cvb = smem.allocate_tensor(cutlass.Int64, cute.make_layout((self.tmax,)), byte_alignment=8)
        full = bars.iterator                 # [nst]: the stage's cp.async landed (128 producer threads)
        empty = bars.iterator + self.nst     # [nst]: PV of the stage done
        s_full = bars.iterator + 2 * self.nst    # [NSB]
        s_free = s_full + self.nsb                # [NSB]: S buffer read out by the 4 softmax warps
        o_done = s_free + self.nsb                # [NPS]: PV(j) done (j % NPS)
        p_full = o_done + NPS                # [NPS]: P(j), alpha, flags of slot j % NPS stored (the 4 softmax warps)
        rq = p_full + NPS                    # rescale request (warp 4 -> correction warps 5 .. 7), one outstanding
        cr_done = rq + 1                     # the request's rescale done (correction warps 5 .. 7)
        f8full = cr_done + 1                 # [nst] (otf2): the stage's FP8 / scale / rope cp.async landed
        raw_full = cr_done + 1               # [nraw] (tg): the raw stage's gather4 landed (tx count)
        raw_empty = raw_full + self.nraw     # [nraw] (tg): the raw stage read by the 4 producer warps

        t0 = (s * Int32(self.T)) // Int32(self.ns)
        t1 = ((s + 1) * Int32(self.T)) // Int32(self.ns)
        e0 = t0 * Int32(KEYS)
        nrange = (t1 - t0) * Int32(KEYS)
        if t == 0:
            for i in cutlass.range_constexpr(self.nst):
                cute.arch.mbarrier_init(full + i, 64 if (self.otf and not self.otf2) else NPROD * 32)
                if cutlass.const_expr(self.otf2):
                    cute.arch.mbarrier_init(f8full + i, NPROD * 32)
                cute.arch.mbarrier_init(empty + i, 1)
            for i in cutlass.range_constexpr(self.nsb):
                cute.arch.mbarrier_init(s_full + i, 1)
                cute.arch.mbarrier_init(s_free + i, 4)
            for i in cutlass.range_constexpr(NPS):
                cute.arch.mbarrier_init(o_done + i, 1)
                cute.arch.mbarrier_init(p_full + i, 4)
            cute.arch.mbarrier_init(rq, 1)
            cute.arch.mbarrier_init(cr_done, 3)
            if cutlass.const_expr(self.tg):
                for i in cutlass.range_constexpr(self.nraw):
                    cute.arch.mbarrier_init(raw_full + i, 1)
                    cute.arch.mbarrier_init(raw_empty + i, NPROD)
            tmem_base[1] = ((rK.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
            if cutlass.const_expr(not self.qt):
                tmem_base[2] = ((rQ.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
            tmem_base[3] = ((rP.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
            misc[2] = Int32(0)                             # last-arriver flag
            if cutlass.const_expr(self.conv):
                for i in cutlass.range_constexpr(self.tmax):
                    cute.arch.mbarrier_init(cvb.iterator + i, 1)     # stage i released by its converter warp
        if t < NPS * 4:
            flags[t] = Int32(-1)
        cute.arch.mbarrier_init_fence()
        if warp == MMAW:
            cute.arch.alloc_tmem(self.tmem_cols, tmem_base.iterator)
            cute.arch.relinquish_tmem_alloc_permit()

        # ---- the CTA's valid-entry bitmap: the selection and the shadow are this call's (the top-k finish, ShadowPrep):
        # after the PDL wait (late_wait: the preceding attention launch passed its own wait before launching this one)
        if cutlass.const_expr(not self.late_wait):
            cute.arch.griddepcontrol_wait()
        sbase = m * Int32(TOPK) + e0
        if cutlass.const_expr(self.conv):
            # ---- conv: the call's epoch (published by the previous call's last MLA CTA, before this grid's
            # dependents launch), the CTA's entries sorted by slot (invalid entries last)
            if t == 0:
                misc[3] = ectr[0] + Int32(1)
            self.sort_entries(sel, sbase, nrange, sids, t)
        for i in cutlass.range_constexpr((self.ent + self.threads - 1) // self.threads):
            e = t + i * self.threads                       # whole warps per 32-entry word (threads % 32 == 0)
            if e < self.ent:
                v = Int32(-1)
                if cutlass.const_expr(self.conv):
                    cv_w = sids[e]
                    v = cv_w if cv_w != Int32(INT_MAX) else Int32(-1)
                    sids[e] = v
                else:
                    if e < nrange:
                        v = sel[sbase + e]
                    if cutlass.const_expr(self.sel_smem):
                        sids[e] = v
                ok = v >= Int32(0)
                bits = cute.arch.vote_ballot_sync(ok)
                if lane == 0:
                    vbits[e // 32] = bits
        cute.arch.barrier()
        # first / last valid entry from the bitmap, in every warp (ballots over its <= 64 words)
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
            if cutlass.const_expr(self.tg):
                # ================================================================ producers (tg): gather4 + dequant
                # warp PRW's lane 0 TMA-gathers each stage's 32 pool rows raw (8 gather4 ops of 4 rows) into raw stage
                # j % nraw, nraw stages ahead; the 4 warps then convert the landed raw stage into K stage j % nst:
                # thread tp -- group g = tp // 8 (rows gp, gp + 16 of the stage), lane i = tp % 8 -- converts the 8 FP8
                # elements 64 s + 8 i .. + 7 of each of the row's 8 steps s (one LDS.64, two DQ4, one STS.128 into SW128
                # block s) with the row's tile scales (one LDS.128), and copies 2 of the stage's 256 16-byte rope chunks
                # into block 8 (the dual SW64 layout under qt); every load of a stage first. FlashMLA's sm100 sparse
                # decode structure (its KVBlockDequantizer: 8 lanes per row, 64 elements per step).
                tp = t - Int32(PRW * 32)
                g = tp // Int32(8)
                i8 = tp % Int32(8)
                kb = rK.iterator.toint()
                rb = rRaw.iterator.toint()
                desc = tma_desc_addr(tma_atom)
                dummy = Int32(0)
                if nsub > Int32(0):
                    dummy = sel[sbase + first]
                # the group's rows: within each 4-row block the order 0, 2, 1, 3 (TG_BOX 168: rows 32 mod 128 bytes
                # apart -- the LDS.64 wavefront pairs (0, 2) and (1, 3) are then 64 apart: conflict-free)
                g4 = g & Int32(3)
                gp = (g & Int32(12)) | ((g4 & Int32(1)) << 1) | (g4 >> 1)
                if cutlass.const_expr(TG_BOX != 168):
                    gp = g
                rows2 = (gp, gp + Int32(16))
                rchunks = (tp, tp + Int32(128))
                if warp == PRW:
                    for r in cutlass.range_constexpr(self.nraw):
                        if Int32(r) < nsub:
                            vn = Int32(-1)
                            e = Int32(r * KEYS) + lane
                            if e < nrange:
                                vn = sel[sbase + e]
                            self.tg_issue(vn, dummy, desc, rb + Int32(r * RAW_STAGE), raw_full + r, lane)
                for j in cutlass.range(nsub, unroll=1):
                    st = j % self.nst
                    rs = j % self.nraw
                    jn = j + Int32(self.nraw)
                    vn = Int32(-1)
                    if warp == PRW:                               # the entry for the refill (its load latency hidden)
                        e = jn * Int32(KEYS) + lane
                        if (jn < nsub) & (e < nrange):
                            vn = sel[sbase + e]
                    _ipush("dq_wait_raw", True)
                    cute.arch.mbarrier_wait(raw_full + rs, (j // self.nraw) % 2)
                    _ipop(True)
                    _ipush("dq_wait_empty", True)
                    if j >= self.nst:
                        cute.arch.mbarrier_wait(empty + st, ((j - self.nst) // self.nst) % 2)
                    _ipop(True)
                    _ipush("dq_convert", True)
                    rbase = rb + rs * Int32(RAW_STAGE)
                    kbase = kb + st * Int32(KBUF)
                    scs = []
                    raws = []
                    for rr in cutlass.range_constexpr(2):
                        row = rbase + tg_raw_row(rows2[rr])
                        scs.append(cute.arch.inline_ptx(LDS_V4_F32, write_only_types=[Float32] * 4,
                                                        read_only_args=[row + Int32(512)]))
                        ws = []
                        for sidx in cutlass.range_constexpr(8):
                            ws.append(cute.arch.inline_ptx(LDS_V2_B32, write_only_types=[Int32, Int32],
                                                           read_only_args=[row + Int32(64 * sidx) + i8 * Int32(8)]))
                        raws.append(ws)
                    ropes = []
                    for rr in cutlass.range_constexpr(2):
                        q = rchunks[rr]
                        kq = q // Int32(8)
                        cq = q % Int32(8)
                        ropes.append(cute.arch.inline_ptx(LDS_V4_B32, write_only_types=[Int32] * 4, read_only_args=[
                            rbase + tg_raw_row(kq) + Int32(ROPE_OFF) + cq * Int32(16)]))
                    for rr in cutlass.range_constexpr(2):
                        key = rows2[rr]
                        sc4 = scs[rr]
                        if cutlass.const_expr(TG_DQ == "fm"):
                            sb2 = []
                            for ti in cutlass.range_constexpr(4):
                                sb2.append(cute.arch.inline_ptx(BF16X2_OF_F32, write_only_types=[Int32],
                                                                read_only_args=[sc4[ti]]))
                        for sidx in cutlass.range_constexpr(8):
                            w0, w1 = raws[rr][sidx]
                            if cutlass.const_expr(TG_DQ == "fm"):
                                sc = sb2[sidx // 2]
                                d0, d1 = cute.arch.inline_ptx(DQ4_FM, write_only_types=[Int32, Int32],
                                                              read_only_args=[w0, sc])
                                d2, d3 = cute.arch.inline_ptx(DQ4_FM, write_only_types=[Int32, Int32],
                                                              read_only_args=[w1, sc])
                            else:
                                sc = sc4[sidx // 2]
                                d0, d1 = cute.arch.inline_ptx(DQ4_BF16, write_only_types=[Int32, Int32],
                                                              read_only_args=[w0, sc])
                                d2, d3 = cute.arch.inline_ptx(DQ4_BF16, write_only_types=[Int32, Int32],
                                                              read_only_args=[w1, sc])
                            cute.arch.inline_ptx(STS_V4, read_only_args=[
                                kbase + Int32(sidx * BLK) + sw128(key * Int32(128) + i8 * Int32(16)), d0, d1, d2, d3])
                    for rr in cutlass.range_constexpr(2):
                        q = rchunks[rr]
                        kq = q // Int32(8)
                        cq = q % Int32(8)
                        r0, r1, r2, r3 = ropes[rr]
                        dsw = sw128(kq * Int32(128) + cq * Int32(16))
                        if cutlass.const_expr(self.qt):
                            rrw = kq + Int32(32) * (cq // Int32(4))
                            dsw = rrw * Int32(64) + (((cq % Int32(4)) ^ ((rrw >> 1) & Int32(3))) * Int32(16))
                        cute.arch.inline_ptx(STS_V4, read_only_args=[
                            kbase + Int32((BLOCKS - 1) * BLK) + dsw, r0, r1, r2, r3])
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.mbarrier_arrive(full + st)
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(raw_empty + rs)
                    _ipop(True)
                    if warp == PRW:
                        if jn < nsub:
                            _ipush("dq_issue", True)
                            cute.arch.mbarrier_wait(raw_empty + rs, (j // self.nraw) % 2)
                            self.tg_issue(vn, dummy, desc, rbase, raw_full + rs, lane)
                            _ipop(True)
            elif cutlass.const_expr(self.otf2):
                # ================================================================ producers: async FP8 staging + in place
                # warp pw = 4 x 32 lanes: lane kl = the stage's key, pw = its latent part (elements 128 pw .. + 127 =
                # scale tile pw = BF16 blocks 2 pw, 2 pw + 1) and rope chunks 2 pw, 2 pw + 1. Stage j + 1's cp.async
                # (128 FP8 bytes, the 4-byte scale, 32 rope bytes) is issued before stage j is dequantized; then every
                # producer reads its own staged bytes, the 4 warps sync (warps 2, 3 overwrite the staging), and each
                # converts bf16(e4m3 x bf16(scale)) (DQ4_BF16: ShadowPrep's bits) into its two SW128 blocks
                kb = rK.iterator.toint()
                kvb = kv.iterator.toint()
                scb = f8sc.iterator.toint()
                pw = warp - Int32(PRW)
                kl = lane
                xs = (kl & Int32(7)) * Int32(16)                 # the staging's chunk swizzle (c ^ kl % 8) * 16
                dummy = Int32(0)
                if nsub > Int32(0):
                    dummy = sel[sbase + first]
                ssrc = sel
                sb0 = sbase
                if cutlass.const_expr(self.sel_smem):
                    ssrc = sids
                    sb0 = Int32(0)
                if nsub > Int32(0):
                    self.otf2_issue(Int32(0), ssrc, sb0, kl, pw, dummy, kvb, kb, scb, xs, f8full)
                for j in cutlass.range(nsub, unroll=1):
                    st = j % self.nst
                    if j + Int32(1) < nsub:
                        if j + Int32(1) >= Int32(self.nst):
                            cute.arch.mbarrier_wait(empty + ((j + 1) % self.nst), ((j + 1 - self.nst) // self.nst) % 2)
                        self.otf2_issue(j + Int32(1), ssrc, sb0, kl, pw, dummy, kvb, kb, scb, xs, f8full)
                    cute.arch.mbarrier_wait(f8full + st, (j // self.nst) % 2)
                    stg = kb + st * Int32(KBUF) + Int32(F8OFF) + pw * Int32(BLK) + kl * Int32(128)
                    wv = []
                    for c in cutlass.range_constexpr(8):
                        wv.append(cute.arch.inline_ptx(LDS_V4_B32, write_only_types=[Int32] * 4, read_only_args=[
                            stg + ((Int32(c * 16)) ^ xs)]))
                    sc = cute.arch.inline_ptx(LDS_F32, write_only_types=[Float32], read_only_args=[
                        scb + (st * Int32(4 * KEYS) + pw * Int32(KEYS) + kl) * Int32(4)])
                    cute.arch.barrier(barrier_id=PROD_BAR, number_of_threads=NPROD * 32)
                    dst0 = kb + st * Int32(KBUF)
                    for c in cutlass.range_constexpr(8):
                        hb = c // 4                                  # block 2 pw + hb
                        i = c % 4                                    # 16 elements at 16 i of the block
                        o = []
                        for wd in wv[c]:
                            d0, d1 = cute.arch.inline_ptx(DQ4_BF16, write_only_types=[Int32, Int32],
                                                          read_only_args=[wd, sc])
                            o.append(d0)
                            o.append(d1)
                        bbase = dst0 + (Int32(2) * pw + Int32(hb)) * Int32(BLK)
                        cute.arch.inline_ptx(STS_V4, read_only_args=[
                            bbase + sw128(kl * Int32(128) + Int32(32 * i)), o[0], o[1], o[2], o[3]])
                        cute.arch.inline_ptx(STS_V4, read_only_args=[
                            bbase + sw128(kl * Int32(128) + Int32(32 * i + 16)), o[4], o[5], o[6], o[7]])
                    cute.arch.mbarrier_arrive(full + st)
            elif cutlass.const_expr(self.otf):
                # ================================================================ producers: FP8 rows -> BF16 K stages
                # the 4 producer warps in two pairs alternating stages (two stages' loads in flight); in a pair, thread tq
                # (0 .. 63): latent block bb = tq % 8 (and rope chunk bb) of keys tq // 8 + 8 u (u < 4) -- 64 FP8 bytes
                # + the block's tile scale + 16 rope bytes per key, every load first, then bf16(e4m3 x bf16(scale))
                # (DQ4_BF16) into the SW128 stage, one arrive per thread (64 per stage)
                kb = rK.iterator.toint()
                kvb = kv.iterator.toint()
                pair = (warp - Int32(PRW)) // Int32(2)
                tq = t - Int32(PRW * 32) - pair * Int32(64)
                bb = tq % Int32(8)
                kr = tq // Int32(8)
                dummy = Int32(0)
                if nsub > Int32(0):
                    dummy = sel[sbase + first]
                for j in cutlass.range(pair, nsub, 2, unroll=1):
                    st = j % self.nst
                    if cutlass.const_expr(not self.sel_smem):
                        if j >= self.nst:
                            cute.arch.mbarrier_wait(empty + st, ((j - self.nst) // self.nst) % 2)
                    dst0 = kb + st * Int32(KBUF)
                    rows = []
                    for u in cutlass.range_constexpr(4):
                        v = Int32(0)
                        if cutlass.const_expr(self.sel_smem):
                            v = sids[j * KEYS + kr + Int32(8 * u)]
                        else:
                            v = sel[sbase + j * KEYS + kr + Int32(8 * u)]
                        rows.append(kvb + (v if v >= Int32(0) else dummy).to(Int64) * Int64(KV_ROW))
                    lat = []
                    scs = []
                    rps = []
                    for u in cutlass.range_constexpr(4):
                        lu = []
                        for i in cutlass.range_constexpr(4):
                            lu.append(cute.arch.inline_ptx(LDG_V4_B32, write_only_types=[Int32] * 4, read_only_args=[
                                rows[u] + (bb * Int32(64) + Int32(16 * i)).to(Int64)]))
                        lat.append(lu)
                        scs.append(cute.arch.inline_ptx(LDG_F32, write_only_types=[Float32], read_only_args=[
                            rows[u] + (Int32(512) + (bb // Int32(2)) * Int32(4)).to(Int64)]))
                        rps.append(cute.arch.inline_ptx(LDG_V4_B32, write_only_types=[Int32] * 4, read_only_args=[
                            rows[u] + (Int32(ROPE_OFF) + bb * Int32(16)).to(Int64)]))
                    if cutlass.const_expr(self.sel_smem):
                        # (the loads above need no stage buffer: they were issued before this wait)
                        if j >= self.nst:
                            cute.arch.mbarrier_wait(empty + st, ((j - self.nst) // self.nst) % 2)
                    for u in cutlass.range_constexpr(4):
                        key = kr + Int32(8 * u)
                        for i in cutlass.range_constexpr(4):
                            w0, w1, w2, w3 = lat[u][i]
                            o = []
                            for wv in (w0, w1, w2, w3):
                                d0, d1 = cute.arch.inline_ptx(DQ4_BF16, write_only_types=[Int32, Int32],
                                                              read_only_args=[wv, scs[u]])
                                o.append(d0)
                                o.append(d1)
                            cute.arch.inline_ptx(STS_V4, read_only_args=[
                                dst0 + bb * Int32(BLK) + sw128(key * Int32(128) + Int32(32 * i)), o[0], o[1], o[2], o[3]])
                            cute.arch.inline_ptx(STS_V4, read_only_args=[
                                dst0 + bb * Int32(BLK) + sw128(key * Int32(128) + Int32(32 * i + 16)), o[4], o[5], o[6],
                                o[7]])
                        r0, r1, r2, r3 = rps[u]
                        cute.arch.inline_ptx(STS_V4, read_only_args=[
                            dst0 + Int32((BLOCKS - 1) * BLK) + sw128(key * Int32(128) + bb * Int32(16)), r0, r1, r2, r3])
                    cute.arch.mbarrier_arrive(full + st)
            else:
                # ================================================================ producers: cp.async gather
                # thread tp: keys tp // 8 + 16 i (i < 2) of the stage, 16-byte chunk tp % 8 of each of the 9 blocks;
                # masked entries gather the first valid entry's row (finite, KVPrep converted it this call)
                tp = t - Int32(PRW * 32)
                kb = rK.iterator.toint()
                shb = shadow.iterator.toint()
                kvb = kv.iterator.toint()
                c16 = (tp % Int32(8)) * Int32(16)
                kr = tp // Int32(8)
                dummy = Int32(0)
                if nsub > Int32(0):
                    if cutlass.const_expr(self.conv):
                        dummy = sids[first]
                    else:
                        dummy = sel[sbase + first]
                for j in cutlass.range(nsub, unroll=1):
                    st = j % self.nst
                    vp = Int32(-1)
                    if cutlass.const_expr(self.pf > 0):
                        # pf: warp 8's lane tp holds stage j + pf's key tp (loaded before the ring wait)
                        jp = j + Int32(self.pf)
                        if tp < Int32(KEYS):
                            if jp < nsub:
                                if cutlass.const_expr(self.sel_smem):
                                    vp = sids[jp * KEYS + tp]
                                else:
                                    vp = sel[sbase + jp * KEYS + tp]
                    if j >= self.nst:
                        cute.arch.mbarrier_wait(empty + st, ((j - self.nst) // self.nst) % 2)
                    dst0 = kb + st * Int32(KBUF)
                    sl = []
                    for i in cutlass.range_constexpr(2):
                        v = Int32(0)
                        if cutlass.const_expr(self.sel_smem):
                            v = sids[j * KEYS + kr + Int32(16 * i)]
                        else:
                            v = sel[sbase + j * KEYS + kr + Int32(16 * i)]
                        sl.append((v if v >= Int32(0) else dummy).to(Int64))
                    if cutlass.const_expr(self.conv):
                        cute.arch.mbarrier_wait(cvb.iterator + j, 0)    # the stage's shadow rows converted
                    for i in cutlass.range_constexpr(2):
                        key = kr + Int32(16 * i)
                        dsw = sw128(key * Int32(128) + c16)
                        for bb in cutlass.range_constexpr(BLOCKS - 1):
                            cute.arch.inline_ptx(CP_ASYNC, read_only_args=[
                                dst0 + Int32(bb * BLK) + dsw,
                                shb + sl[i] * Int64(SH_ROW) + (c16 + Int32(bb * 128)).to(Int64)])
                        rsw = dsw
                        if cutlass.const_expr(self.qt):
                            # the rope block as the dual S's B: 64 rows x 64 B (SW64), row key + 32 h holds the key's
                            # rope dims 32 h .. 32 h + 31 (h = chunk // 4), 16-byte chunk c % 4 swizzled by (row / 2) % 4
                            rr = key + Int32(32) * (c16 // Int32(64))
                            rsw = rr * Int32(64) + ((((c16 // Int32(16)) % Int32(4)) ^ ((rr >> 1) & Int32(3)))
                                                    * Int32(16))
                        cute.arch.inline_ptx(CP_ASYNC, read_only_args=[
                            dst0 + Int32((BLOCKS - 1) * BLK) + rsw,
                            kvb + sl[i] * Int64(KV_ROW) + (c16 + Int32(ROPE_OFF)).to(Int64)])
                    cute.arch.inline_ptx(CP_ASYNC_ARRIVE, read_only_args=[(full + st).toint()])
                    if cutlass.const_expr(self.pf > 0):
                        if vp >= Int32(0):
                            cute.arch.inline_ptx(PF_SHADOW, read_only_args=[shb + vp.to(Int64) * Int64(SH_ROW)])
                            cute.arch.inline_ptx(PF_ROPE, read_only_args=[
                                kvb + vp.to(Int64) * Int64(KV_ROW) + Int64(ROPE_OFF)])
        elif warp == MMAW:
            # ================================================================ S issuer, NSB stages ahead (PV: warp 4)
            cute.arch.barrier(barrier_id=2, number_of_threads=32 * 9)       # Q staged by warps 0 .. 7
            for j in cutlass.range(nsub, unroll=1):
                self.issue_s(j, tmem_base, full, s_free, s_full)
        elif warp > MMAW:
            # ================================================================ conv: converter warps
            if cutlass.const_expr(self.conv):
                self.converter(warp - Int32(MMAW + 1), lane, nsub, sids, tag, kv, shadow, cvb.iterator,
                               Int32(2) * misc[3])
        else:
            # ================================================================ softmax (0 .. 3) / correction (4 .. 7)
            qd = warp % 4
            # ---- the query tile (producer data: after the PDL wait), BF16 as handed: thread t of warps 0 .. 7 copies
            # 16-byte chunks f = t + 256 u of the 64 x 72 chunks (head f // 72, chunk f % 72 = block c // 8, column
            # chunk c % 8), every load first (one round trip)
            cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(self.qt):
                self.q_to_tmem(qabs, qr, m, warp, lane, tmem_base)
                if t < 64:
                    c2s[t] = Float32(self.scale * LOG2E)
                cute.arch.inline_ptx(FENCE_BEFORE)                     # the Q stores -> the MMA warp's S issues
            else:
                qab = qabs.iterator.toint() + (m * Int32(HEADS * LAT)).to(Int64) * Int64(2)
                qrb = qr.iterator.toint() + (m * Int32(HEADS * ROPE_W)).to(Int64) * Int64(2)
                NCHQ = HEADS * (QW // 8)                               # 4608 chunks
                vals = []
                for u in cutlass.range_constexpr(NCHQ // 256):
                    f = t + Int32(256 * u)
                    h = f // Int32(QW // 8)
                    c = f - h * Int32(QW // 8)
                    src = qab + ((h * Int32(LAT) + c * Int32(8)) * Int32(2)).to(Int64)
                    if c >= Int32(LAT // 8):
                        src = qrb + ((h * Int32(ROPE_W) + (c - Int32(LAT // 8)) * Int32(8)) * Int32(2)).to(Int64)
                    vals.append(cute.arch.inline_ptx(LDG_V4_B32, write_only_types=[Int32] * 4, read_only_args=[src]))
                rqb = rQ.iterator.toint()
                for u in cutlass.range_constexpr(NCHQ // 256):
                    f = t + Int32(256 * u)
                    h = f // Int32(QW // 8)
                    c = f - h * Int32(QW // 8)
                    off = sw128((c // Int32(8)) * Int32(QBLOCK) + h * Int32(128) + (c % Int32(8)) * Int32(16))
                    w0, w1, w2, w3 = vals[u]
                    cute.arch.inline_ptx(STS_V4, read_only_args=[rqb + off, w0, w1, w2, w3])
                if t < 64:
                    c2s[t] = Float32(self.scale * LOG2E)
                cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(barrier_id=2, number_of_threads=32 * 9)      # releases the MMA warp; c2s visible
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
                if cutlass.const_expr(self.qtx == 1):
                    self.softmax_qt(nsub, warp, lane, tm_ptr, s_full, s_free, o_done, p_full, vbits, xbuf, rP,
                                    alpha_s, flags, c2s, lsum, mst, fsc)
                elif cutlass.const_expr(self.qtx == 2):
                    self.softmax_qt2(nsub, warp, lane, tm_ptr, s_full, s_free, o_done, p_full, vbits, xbuf, rP,
                                     alpha_s, flags, c2s, lsum, mst, fsc)
                else:
                    # ======================================================== softmax warp qd
                    c2 = c2s[qq]
                    # S as 16x64b x16 (32 columns = the whole stage, 16 values per thread: keys 2 i + kp)
                    ldS = cute.make_copy_atom(tcgen05.copy.Ld16x64bOp(tcgen05.copy.Repetition(16)), Float32)
                    sS_l = cute.make_layout((128, KEYS), stride=(65536, 1))
                    ldS_tiled = tcgen05.make_tmem_copy(ldS, cute.make_tensor(tm_ptr, sS_l))
                    ldS_thr = ldS_tiled.get_slice(t % 128)
                    rS = cute.make_fragment_like(ldS_thr.partition_D(cute.make_identity_tensor((128, KEYS))), Float32)
                    s_all = cute.make_tensor(tm_ptr, cute.make_layout((128, (KEYS, self.nsb)), stride=(65536, (1, self.s_cols))))
                    for j in cutlass.range(nsub, unroll=1):
                        par = j % 2
                        sb = j % self.nsb
                        cute.arch.mbarrier_wait(s_full + sb, (j // self.nsb) % 2)
                        cute.copy(ldS_tiled, ldS_thr.partition_S(s_all[(None, (None, sb))]), rS)
                        cute.arch.fence_view_async_tmem_load()
                        cute.arch.inline_ptx(FENCE_BEFORE)
                        cute.arch.sync_warp()
                        if lane == 0:
                            cute.arch.mbarrier_arrive(s_free + sb)    # this warp's S(j) loads are complete
                        # membership of keys 32 j + 2 i + kp (i < 16): bit 2 i + kp of word j
                        va = vbits[j]
                        if va != Int32(-1):                           # masked keys in the stage (rare)
                            wa = va >> kp
                            for i in cutlass.range_constexpr(16):
                                ok = ((wa >> (2 * i)) & 1) != 0
                                rS[i] = rS[i] if ok else neg
                        # tree max (a 16-long fmax chain is pure latency)
                        tr = cute.make_rmem_tensor((8,), Float32)
                        for i in cutlass.range_constexpr(8):
                            tr[i] = cute.arch.fmax(rS[i], rS[i + 8])
                        for lv in cutlass.range_constexpr(3):
                            for i in cutlass.range_constexpr(4 >> lv):
                                tr[i] = cute.arch.fmax(tr[i], tr[i + (4 >> lv)])
                        lmax = tr[0]
                        lmax = cute.arch.fmax(lmax, cute.arch.shuffle_sync_bfly(lmax, offset=2))
                        # lazy rescale (FA4): m_run is a stale reference, raised only when this stage's max exceeds it
                        # by more than TAU (log2 units); P' = 2^((s - m_run) c2) <= 2^TAU always
                        moved = (lmax - m_run) * c2 > Float32(TAU)
                        tmx = lmax if moved else m_run
                        # alpha = 2^((m_run - tmx) c2) (1 when not moved, 0 while m_run is NEG_BIG)
                        al = cute.arch.inline_ptx(EX2_FTZ, write_only_types=[Float32],
                                                  read_only_args=[(m_run - tmx) * c2])
                        m_run = tmx
                        moff = cute.arch.fmax(tmx, Float32(-1.0e30)) * c2
                        for i in cutlass.range_constexpr(16):
                            rS[i] = cute.arch.inline_ptx(EX2_FTZ, write_only_types=[Float32],
                                                         read_only_args=[rS[i] * c2 - moff])
                        for i in cutlass.range_constexpr(8):              # tree sum
                            tr[i] = rS[i] + rS[i + 8]
                        for lv in cutlass.range_constexpr(3):
                            for i in cutlass.range_constexpr(4 >> lv):
                                tr[i] = tr[i] + tr[i + (4 >> lv)]
                        psum = tr[0]
                        l_run = l_run * al + psum
                        # BF16 words: word w = keys (2 w, 2 w + 1). kp 0 stores words 0 .. 7 (its keys 2 w, the partner's
                        # 2 w + 1: the partner's i = w), kp 1 words 8 .. 15 (the partner's i = 8 + k, its own i = 8 + k)
                        ow = cute.make_rmem_tensor((8,), Int32)
                        for k in cutlass.range_constexpr(8):
                            snd = rS[8 + k] if kp == 0 else rS[k]
                            rcv = cute.arch.shuffle_sync_bfly(snd, offset=2)
                            lo = rS[k] if kp == 0 else rcv
                            hi = rcv if kp == 0 else rS[8 + k]
                            ow[k] = cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32], read_only_args=[lo, hi])
                        ps = j % NPS
                        if j >= NPS:
                            cute.arch.mbarrier_wait(o_done + ps, ((j - NPS) // NPS) % 2)   # PV(j - NPS): P slot free
                        pb0 = rP.iterator.toint() + (ps // 2) * Int32(self.NQ * 128) + qq * Int32(128)
                        c0 = par * Int32(4) + kp * Int32(2)            # 16-byte chunk of the row (before the swizzle)
                        x7 = qq % Int32(8)
                        cute.arch.inline_ptx(STS_V4, read_only_args=[
                            pb0 + ((c0 ^ x7) * Int32(16)), ow[0], ow[1], ow[2], ow[3]])
                        cute.arch.inline_ptx(STS_V4, read_only_args=[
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
                        fsc[qq] = Float32(1.0) / l_run if l_run > Float32(0.0) else Float32(0.0)   # one division per query
            else:
                # ============================================================ correction warps 4 + qd
                # warp 4: per stage wait P(j) (p_full), and when a chunk's max moved request the rescale from warps 5 .. 7
                # and do its own lane quadrant; then issue PV(j). Warps 5 .. 7: serve the requests until the stop request.
                rOs = [cute.make_fragment_like(rO) for _ in range(4)]
                if warp == CRW:
                    nreq = Int32(0)
                    for j in cutlass.range(nsub, unroll=1):
                        st = j % self.nst
                        ps = j % NPS
                        _ipush("pv_wait_p", True)
                        cute.arch.mbarrier_wait(p_full + ps, (j // NPS) % 2)
                        _ipop(True)
                        if j >= 1:
                            fl = cute.make_rmem_tensor((4,), Int32)
                            cute.autovec_copy(cute.make_tensor((flags.iterator + ps * 4).align(16),
                                                               cute.make_layout((4,))), fl)
                            if (fl[0] == j) | (fl[1] == j) | (fl[2] == j) | (fl[3] == j):
                                if lane == 0:
                                    rq_stage[nreq % 2] = j
                                    cute.arch.mbarrier_arrive(rq)
                                self.rescale(j, fl, tm_ptr, o_done, alpha_s, ld_tiled, ld_thr, st_tiled, st_thr, rOs, s_l)
                                cute.arch.mbarrier_wait(cr_done, nreq % 2)
                                nreq = nreq + 1
                        cute.arch.inline_ptx(FENCE_AFTER)
                        vdesc = (tmem_base[1] - Int32(LBO_K) + Int32(LBO_V)) + st * (KBUF // 16)
                        pdesc = tmem_base[3] + (ps // 2) * Int32(self.NQ * 128 // 16) + (ps % 2) * Int32(64 // 16)
                        tmem = tmem_base[0]
                        acc0 = Int32(1) if j > 0 else Int32(0)
                        with cute.arch.elect_one():
                            for tt in cutlass.range_constexpr(4):
                                for ks in cutlass.range_constexpr(KEYS // 16):
                                    # V^T tile tt: blocks 2 tt, 2 tt + 1 (LBO), keys 16 ks .. + 15 (16 rows of 128 B)
                                    umma(tmem + (self.o_base + tt * self.NQ),
                                         vdesc + (2 * tt * BLK + ks * 16 * 128) // 16,
                                         pdesc + (ks * 32) // 16, acc0 if ks == 0 else Int32(1), self.id_pv)
                            tcgen05.commit(empty + st)
                            tcgen05.commit(o_done + ps)
                    if lane == 0:                              # warps 5 .. 7: stop
                        rq_stage[nreq % 2] = Int32(-1)
                        cute.arch.mbarrier_arrive(rq)
                else:
                    k = Int32(0)
                    jr = Int32(0)
                    while jr >= Int32(0):
                        cute.arch.mbarrier_wait(rq, k % 2)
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
            cute.arch.barrier(barrier_id=1, number_of_threads=256)        # lsum / mst visible
            if nsub > 0:
                cute.arch.mbarrier_wait(o_done + ((nsub - 1) % NPS), ((nsub - 1) // NPS) % 2)
                cute.arch.inline_ptx(FENCE_AFTER)
            for tq in cutlass.range_constexpr(2):
                tt = (warp // 4) * 2 + tq
                d = tt * 128 + qd * 32 + lane
                for ch in cutlass.range_constexpr(4):
                    if nsub > 0:
                        tOc = cute.make_tensor(tm_ptr + (self.o_base + tt * self.NQ + ch * 16), s_l)
                        cute.copy(ld_tiled, ld_thr.partition_S(tOc), rO)
                    fv = cute.make_rmem_tensor((16,), Float32)
                    if cutlass.const_expr(self.ns == 1):
                        cute.autovec_copy(cute.make_tensor((fsc.iterator + ch * 16).align(16), cute.make_layout((16,))),
                                          fv)
                    if nsub > 0:
                        cute.arch.fence_view_async_tmem_load()
                    else:
                        rO.fill(0.0)
                    for i in cutlass.range_constexpr(16):
                        q = ch * 16 + i
                        if cutlass.const_expr(self.ns == 1):
                            out[(m * Int32(HEADS) + q) * Int32(LAT) + d] = (rO[i] * fv[i]).to(BFloat16)
                        else:
                            part[((mr * Int32(self.ns) + s) * Int32(HEADS) + q) * Int32(LAT) + d] = rO[i]
            if cutlass.const_expr(self.ns > 1):
                if t < 64:
                    pb = ((mr * Int32(self.ns) + s) * Int32(HEADS) + t) * 2
                    stats[pb] = mst[t]
                    stats[pb + 1] = lsum[t]
        cute.arch.barrier()                                    # every partial / stats store of this CTA issued
        if cutlass.const_expr(self.late_wait):
            if t == 0:
                cute.arch.griddepcontrol_wait()                    # the preceding attention launch has completed
        if cutlass.const_expr(self.conv and self.last):
            # every converter of this CTA is done; the launch's last CTA publishes the call's epoch for the next call
            if t == 0:
                gx, gy, _ = cute.arch.grid_dim()
                old = cute.arch.atomic_add(ectr.iterator + 1, Int32(1), sem="acq_rel", scope="gpu")
                if old == gx * gy - Int32(1):
                    ectr[0] = misc[3]
                    ectr[1] = Int32(0)
        if warp == MMAW:
            tm_ptr2 = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_base.iterator)
            cute.arch.dealloc_tmem(tm_ptr2, self.tmem_cols)
        if cutlass.const_expr(self.ns > 1 and not self.extmerge):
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
                # the last arriver merges the whole row
                if t == 0:
                    old = cute.arch.atomic_add(cnt.iterator + m, Int32(1), sem="acq_rel", scope="gpu")
                    if old == Int32(self.ns - 1):
                        misc[2] = Int32(1)
                        cnt[m] = Int32(0)                      # re-armed: zero at rest
            cute.arch.barrier()
            if misc[2] != Int32(0):
                # per-query split weights w[c][q] = exp(m_c - M) / sum_c' exp(m_c' - M) l_c' (shared memory: the K ring
                # is free), then the partials in 16-byte chunks (8 BF16 of one query), UF chunks x ns splits of loads in
                # flight per thread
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
                    f = Float32(1.0) / den if den > Float32(0.0) else Float32(0.0)
                    for c in cutlass.range_constexpr(self.ns):
                        wsm[c * 64 + t] = wsm[c * 64 + t] * f
                cute.arch.barrier()
                UF = max(1, 8 // self.ns)
                NCH = HEADS * (LAT // 8)                       # 4096 chunks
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
                            # the split's FP32 partial (FlashMLA's o_accum): 8 dims = two 16-byte loads
                            ga = pbase + ((((mr * Int32(self.ns) + c) * Int32(HEADS) + q) * Int32(LAT) + d8 * Int32(8))
                                          .to(Int64) * Int64(4))
                            per.append((cute.arch.inline_ptx(LDG_V4_B32, write_only_types=[Int32] * 4, read_only_args=[ga]),
                                        cute.arch.inline_ptx(LDG_V4_B32, write_only_types=[Int32] * 4,
                                                             read_only_args=[ga + Int64(16)])))
                        vals.append((ok, q, d8, per))
                    for u in cutlass.range_constexpr(UF):
                        ok, q, d8, per = vals[u]
                        if ok:
                            acc = cute.make_rmem_tensor((8,), Float32)
                            acc.fill(0.0)
                            for c in cutlass.range_constexpr(self.ns):
                                w = wsm[c * 64 + q]
                                lo4, hi4 = per[c]
                                for e in cutlass.range_constexpr(4):
                                    acc[e] = acc[e] + w * lo4[e].bitcast(Float32)
                                    acc[4 + e] = acc[4 + e] + w * hi4[e].bitcast(Float32)
                            ow = []
                            for e in cutlass.range_constexpr(4):
                                ow.append(cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32],
                                                               read_only_args=[acc[2 * e], acc[2 * e + 1]]))
                            oa = obase + (((m * Int32(HEADS) + q) * Int32(LAT) + d8 * Int32(8)).to(Int64) * Int64(2))
                            cute.arch.inline_ptx("st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                                                 read_only_args=[oa, ow[0], ow[1], ow[2], ow[3]])


STG_V4 = "st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};"
# (SP_EVL) the shadow rows -- this call's scratch, re-read by AttnRow16 within the call -- stored with an L2 evict_last
# policy so they stay L2-resident for the MLA (ncu_run_002: AttnRow16 at 49 % L2 hits, 154 MB of DRAM reads at bs32)
STG_V4_HINT = "st.global.L2::cache_hint.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}}, {$r5};"
SP_EVL = int(os.environ.get("SP_EVL", "0"))
SP_UNROLL = 4                                   # claimed slots converted per round (their loads in flight together)
SP2_UNROLL = 8                                  # ShadowPrep2: rows converted per warp round


class ShadowPrep:
    """shadow[s] (512 BF16) = bf16(e4m3 x bf16(tile scale)) of pool row s's latent for every distinct slot s of the
    call's selection sel [M, 2048] (-1 = padding), each slot once per call: warp w's lanes take entries 32 i + lane
    of its share, claim their slots by tag[s] <- epoch (atomic exchange: the first claimer of the call converts it),
    then the warp converts the claimed slots SP_UNROLL at a time (lane l: elements 16 l .. 16 l + 15, tile scale
    l // 8). The call's epoch is ctr[0] + 1; the last CTA to finish stores it (tags start at 0: never an epoch)."""
    NT = 256

    def __init__(self, G: int, unroll: int = SP_UNROLL, order: int = 0):
        self.G = G
        self.U = int(unroll)           # claimed slots converted per round (their loads in flight together)
        # order 1: 32-entry group g -> row 6 (g / 64 mod B) + g / (64 B), chunk g mod 64: a request's 6 rows (which
        # share most slots) are claimed in successive rounds, not concurrently (same-slot atomics serialize in L2)
        self.order = int(order)

    @cute.jit
    def __call__(self, sel: cute.Tensor, kv: cute.Tensor, shadow: cute.Tensor, tag: cute.Tensor, ctr: cute.Tensor,
                 M: Int32, stream):
        self.kernel(sel, kv, shadow, tag, ctr, M).launch(grid=[self.G, 1, 1], block=[self.NT, 1, 1], stream=stream,
                                                         use_pdl=True)

    @cute.kernel
    def kernel(self, sel: cute.Tensor, kv: cute.Tensor, shadow: cute.Tensor, tag: cute.Tensor, ctr: cute.Tensor,
               M: Int32):
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        cute.arch.griddepcontrol_wait()                # the selection is the top-k finish's, the pool rows the front's
        cute.arch.griddepcontrol_launch_dependents()
        ep = ctr[0] + Int32(1)
        nw = Int32(self.G * (self.NT // 32))
        gw = b * Int32(self.NT // 32) + warp
        n = M * Int32(TOPK)
        pol = Int64(0)
        if cutlass.const_expr(SP_EVL):
            pol = cute.arch.inline_ptx("createpolicy.fractional.L2::evict_last.b64 {$w0}, 1.0;", write_only_types=[Int64])
        tg = tag.iterator.toint()
        kvb = kv.iterator.toint()
        shb = shadow.iterator.toint()
        nb = M // Int32(6)
        for base in cutlass.range(gw * Int32(32), n, nw * Int32(32), unroll=1):
            e = base + lane
            if cutlass.const_expr(self.order == 1):
                g = base // Int32(32)
                rb = g // Int32(64)
                orow = Int32(6) * (rb % nb) + rb // nb
                e = orow * Int32(TOPK) + (g - rb * Int32(64)) * Int32(32) + lane
            sl = Int32(-1)
            if e < n:
                sl = sel[e]
            claim = Int32(0)
            if sl >= Int32(0):
                old = cute.arch.inline_ptx(ATOM_EXCH, write_only_types=[Int32],
                                           read_only_args=[tg + sl.to(Int64) * Int64(4), ep])
                claim = Int32(1) if old != ep else Int32(0)
            mask = cute.arch.vote_ballot_sync(claim != Int32(0))
            while mask != Int32(0):
                ss = []
                for u in cutlass.range_constexpr(self.U):
                    src = Int32(-1)
                    if mask != Int32(0):
                        src = bfind(mask & (Int32(0) - mask))          # lowest claimed lane
                        mask = mask & (mask - Int32(1))
                    ss.append(cute.arch.shuffle_sync(sl, src & Int32(31)) if src >= Int32(0) else Int32(-1))
                vals = []
                for u in cutlass.range_constexpr(self.U):
                    s_ = ss[u] if ss[u] >= Int32(0) else Int32(0)
                    row = kvb + s_.to(Int64) * Int64(KV_ROW)
                    w = cute.arch.inline_ptx(LDG_V4_B32, write_only_types=[Int32] * 4,
                                             read_only_args=[row + (lane * Int32(16)).to(Int64)])
                    sc = cute.arch.inline_ptx(LDG_F32, write_only_types=[Float32],
                                              read_only_args=[row + (Int32(512) + (lane // Int32(8)) * Int32(4)).to(Int64)])
                    vals.append((w, sc))
                for u in cutlass.range_constexpr(self.U):
                    if ss[u] >= Int32(0):
                        (w0, w1, w2, w3), sc = vals[u]
                        o = []
                        for wv in (w0, w1, w2, w3):
                            d0, d1 = cute.arch.inline_ptx(DQ4_BF16, write_only_types=[Int32, Int32],
                                                          read_only_args=[wv, sc])
                            o.append(d0)
                            o.append(d1)
                        dst = shb + ss[u].to(Int64) * Int64(SH_ROW) + (lane * Int32(32)).to(Int64)
                        if cutlass.const_expr(SP_EVL):
                            cute.arch.inline_ptx(STG_V4_HINT, read_only_args=[dst, o[0], o[1], o[2], o[3], pol])
                            cute.arch.inline_ptx(STG_V4_HINT, read_only_args=[dst + Int64(16), o[4], o[5], o[6], o[7],
                                                                              pol])
                        else:
                            cute.arch.inline_ptx(STG_V4, read_only_args=[dst, o[0], o[1], o[2], o[3]])
                            cute.arch.inline_ptx(STG_V4, read_only_args=[dst + Int64(16), o[4], o[5], o[6], o[7]])
        cute.arch.barrier()
        if t == 0:
            old = cute.arch.atomic_add(ctr.iterator + 1, Int32(1), sem="acq_rel", scope="gpu")
            if old == Int32(self.G - 1):
                ctr[0] = ep
                ctr[1] = Int32(0)


RED_OR = "red.relaxed.gpu.global.or.b32 [{$r0}], {$r1};"
LD_RLX = "ld.relaxed.gpu.global.b32 {$w0}, [{$r0}];"
LD_ACQ = "ld.acquire.gpu.global.b32 {$w0}, [{$r0}];"
ATOM_ADD_AR = "atom.acq_rel.gpu.global.add.u32 {$w0}, [{$r0}], 1;"
RED_ADD_REL = "red.release.gpu.global.add.u32 [{$r0}], 1;"
ST_RLX = "st.relaxed.gpu.global.b32 [{$r0}], {$r1};"
SPB_UNROLL = 8                                  # ShadowPrepB: listed slots converted per warp round


class ShadowPrepB:
    NT = 256
    WARPS = NT // 32

    def __init__(self, G: int, unroll: int = SPB_UNROLL):
        self.G = G
        self.U = int(unroll)

    @cute.jit
    def __call__(self, sel: cute.Tensor, kv: cute.Tensor, shadow: cute.Tensor, bm: cute.Tensor, bar: cute.Tensor,
                 lst: cute.Tensor, M: Int32, nwords: Int32, stream):
        self.kernel(sel, kv, shadow, bm, bar, lst, M, nwords).launch(grid=[self.G, 1, 1], block=[self.NT, 1, 1],
                                                                     stream=stream, use_pdl=True)

    @cute.jit
    def grid_barrier(self, barb: Int64, t: Int32, reset_list: cutlass.Constexpr[bool]):
        """Sense-reversing grid barrier (this CTA's prior writes, ordered by the CTA barrier, before its acq_rel
        arrival; the last arriver re-arms the count and flips the generation with a release)."""
        cute.arch.barrier()
        if t == 0:
            gen = cute.arch.inline_ptx(LD_RLX, write_only_types=[Int32], read_only_args=[barb + Int64(4)])
            old = cute.arch.inline_ptx(ATOM_ADD_AR, write_only_types=[Int32], read_only_args=[barb])
            if old == Int32(self.G - 1):
                cute.arch.inline_ptx(ST_RLX, read_only_args=[barb, Int32(0)])
                if cutlass.const_expr(reset_list):
                    cute.arch.inline_ptx(ST_RLX, read_only_args=[barb + Int64(8), Int32(0)])
                cute.arch.inline_ptx(RED_ADD_REL, read_only_args=[barb + Int64(4)])
            else:
                g2 = cute.arch.inline_ptx(LD_ACQ, write_only_types=[Int32], read_only_args=[barb + Int64(4)])
                while g2 == gen:
                    g2 = cute.arch.inline_ptx(LD_ACQ, write_only_types=[Int32], read_only_args=[barb + Int64(4)])
        cute.arch.barrier()

    @cute.kernel
    def kernel(self, sel: cute.Tensor, kv: cute.Tensor, shadow: cute.Tensor, bm: cute.Tensor, bar: cute.Tensor,
               lst: cute.Tensor, M: Int32, nwords: Int32):
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        cute.arch.griddepcontrol_wait()                # the selection is the top-k finish's, the pool rows the front's
        cute.arch.griddepcontrol_launch_dependents()
        bmb = bm.iterator.toint()
        barb = bar.iterator.toint()
        lb = lst.iterator.toint()
        # ---- 1. marks
        n = M * Int32(TOPK)
        for e in cutlass.range(b * Int32(self.NT) + t, n, Int32(self.G * self.NT), unroll=1):
            s = sel[e]
            if s >= Int32(0):
                cute.arch.inline_ptx(RED_OR, read_only_args=[bmb + (s >> 5).to(Int64) * Int64(4),
                                                             Int32(1) << (s & Int32(31))])
        self.grid_barrier(barb, t, True)
        # ---- 2. scan (re-zeroing) + append to the global list
        nw = Int32(self.G * self.WARPS)
        gw = b * Int32(self.WARPS) + warp
        for base in cutlass.range(gw * Int32(32), nwords, nw * Int32(32), unroll=1):
            wi = base + lane
            wv = Int32(0)
            if wi < nwords:
                wv = cute.arch.inline_ptx(LD_RLX, write_only_types=[Int32],
                                          read_only_args=[bmb + wi.to(Int64) * Int64(4)])
                if wv != Int32(0):
                    cute.arch.inline_ptx(ST_RLX, read_only_args=[bmb + wi.to(Int64) * Int64(4), Int32(0)])
            c = cute.arch.popc(wv).to(Int32)
            incl = c
            for d in cutlass.range_constexpr(5):
                up = cute.arch.shuffle_sync_up(incl, offset=1 << d, mask=-1, mask_and_clamp=0)
                if lane >= (1 << d):
                    incl = incl + up
            tot = cute.arch.shuffle_sync(incl, 31)
            off = Int32(0)
            if tot > Int32(0):
                if lane == 0:
                    off = cute.arch.atomic_add(bar.iterator + 2, tot, sem="relaxed", scope="gpu")
                off = cute.arch.shuffle_sync(off, 0)
            k = off + incl - c
            x = wv.to(cutlass.Uint32)
            while x != cutlass.Uint32(0):
                low = x & (cutlass.Uint32(0) - x)                  # the lowest set bit
                cute.arch.inline_ptx(ST_RLX, read_only_args=[lb + k.to(Int64) * Int64(4),
                                                             wi * Int32(32) + bfind(low.to(Int32))])
                k = k + Int32(1)
                x = x & (x - cutlass.Uint32(1))
        self.grid_barrier(barb, t, False)
        # ---- 3. convert the list evenly
        kvb = kv.iterator.toint()
        shb = shadow.iterator.toint()
        nl = cute.arch.inline_ptx(LD_RLX, write_only_types=[Int32], read_only_args=[barb + Int64(8)])
        for i0 in cutlass.range(gw * Int32(self.U), nl, nw * Int32(self.U), unroll=1):
            ss = []
            for u in cutlass.range_constexpr(self.U):
                sv = Int32(-1)
                if i0 + Int32(u) < nl:
                    sv = cute.arch.inline_ptx(LD_RLX, write_only_types=[Int32],
                                              read_only_args=[lb + (i0 + Int32(u)).to(Int64) * Int64(4)])
                ss.append(sv)
            vals = []
            for u in cutlass.range_constexpr(self.U):
                s_ = ss[u] if ss[u] >= Int32(0) else Int32(0)
                row = kvb + s_.to(Int64) * Int64(KV_ROW)
                w = cute.arch.inline_ptx(LDG_V4_B32, write_only_types=[Int32] * 4,
                                         read_only_args=[row + (lane * Int32(16)).to(Int64)])
                sc = cute.arch.inline_ptx(LDG_F32, write_only_types=[Float32],
                                          read_only_args=[row + (Int32(512) + (lane // Int32(8)) * Int32(4)).to(Int64)])
                vals.append((w, sc))
            for u in cutlass.range_constexpr(self.U):
                if ss[u] >= Int32(0):
                    (w0, w1, w2, w3), sc = vals[u]
                    ob = []
                    for wv_ in (w0, w1, w2, w3):
                        d0, d1 = cute.arch.inline_ptx(DQ4_BF16, write_only_types=[Int32, Int32],
                                                      read_only_args=[wv_, sc])
                        ob.append(d0)
                        ob.append(d1)
                    dst = shb + ss[u].to(Int64) * Int64(SH_ROW) + (lane * Int32(32)).to(Int64)
                    cute.arch.inline_ptx(STG_V4, read_only_args=[dst, ob[0], ob[1], ob[2], ob[3]])
                    cute.arch.inline_ptx(STG_V4, read_only_args=[dst + Int64(16), ob[4], ob[5], ob[6], ob[7]])


@cute.jit
def ptx_sts(addr: Int32, v: Int32):
    cute.arch.inline_ptx("st.shared.b32 [{$r0}], {$r1};", read_only_args=[addr, v])


@cute.jit
def ptx_lds(addr: Int32) -> Int32:
    return cute.arch.inline_ptx("ld.shared.b32 {$w0}, [{$r0}];", write_only_types=[Int32], read_only_args=[addr])


class ShadowPrep2:
    """ShadowPrep without the per-entry atomics: one CTA per (request, part): the request's 6 rows share most of their
    selections (a row's keys are a superset-like neighbour of the previous row's), so CTA (b, p) converts the distinct
    slots of request b's rows among the slots s with hash(s) % P == p: it marks the slots of its share in a shared
    hash set (open addressing, insert by atomicCAS in shared memory -- no global atomics), then its warps convert the
    set's slots, SP2_UNROLL rows' loads in flight per warp. Slots shared between requests (samereq copies' prefixes)
    are converted by every request that selects them: the same bytes, written twice (benign)."""
    NT = 512
    HT = 4096                       # hash-set entries per CTA (>= the distinct slots of its share)
    MISS = -1

    def __init__(self, P: int):
        self.P = int(P)             # CTAs per request

    @cute.jit
    def __call__(self, sel: cute.Tensor, kv: cute.Tensor, shadow: cute.Tensor, B: Int32, stream):
        self.kernel(sel, kv, shadow).launch(grid=[self.P, B, 1], block=[self.NT, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, sel: cute.Tensor, kv: cute.Tensor, shadow: cute.Tensor):
        t, _, _ = cute.arch.thread_idx()
        p, b, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = cutlass.utils.SmemAllocator()
        hs = smem.allocate_tensor(Int32, cute.make_layout((self.HT,)), byte_alignment=16)
        cnt = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        lst = smem.allocate_tensor(Int32, cute.make_layout((self.HT,)), byte_alignment=16)
        for i in cutlass.range_constexpr(self.HT // self.NT):
            hs[t + i * self.NT] = Int32(self.MISS)
        if t == 0:
            cnt[0] = Int32(0)
        cute.arch.barrier()
        cute.arch.griddepcontrol_wait()                # the selection is the top-k finish's, the pool rows the front's
        cute.arch.griddepcontrol_launch_dependents()
        hb = hs.iterator.toint()
        base = b * Int32(6 * TOPK)
        for i in cutlass.range_constexpr(6 * TOPK // self.NT):
            v = sel[base + t + i * self.NT]
            if v >= Int32(0):
                hv = (v.to(cutlass.Uint32) * cutlass.Uint32(0x9E3779B1)) >> cutlass.Uint32(16)
                if (hv % cutlass.Uint32(self.P)).to(Int32) == p:
                    h = ((v.to(cutlass.Uint32) * cutlass.Uint32(0x85EBCA77)) >> cutlass.Uint32(20)).to(Int32)
                    done = Int32(0)
                    while done == Int32(0):
                        old = cute.arch.inline_ptx("atom.shared.cas.b32 {$w0}, [{$r0}], {$r1}, {$r2};",
                                                   write_only_types=[Int32],
                                                   read_only_args=[hb + h * Int32(4), Int32(self.MISS), v])
                        if old == Int32(self.MISS):
                            k = cute.arch.inline_ptx("atom.shared.add.u32 {$w0}, [{$r0}], 1;", write_only_types=[Int32],
                                                     read_only_args=[cnt.iterator.toint()])
                            lst[k] = v
                            done = Int32(1)
                        elif old == v:
                            done = Int32(1)
                        else:
                            h = (h + Int32(1)) & Int32(self.HT - 1)
        cute.arch.barrier()
        nd = cnt[0]
        kvb = kv.iterator.toint()
        shb = shadow.iterator.toint()
        for r0 in cutlass.range(warp * Int32(SP2_UNROLL), nd, Int32((self.NT // 32) * SP2_UNROLL), unroll=1):
            vals = []
            for u in cutlass.range_constexpr(SP2_UNROLL):
                ok = r0 + Int32(u) < nd
                s_ = lst[r0 + Int32(u)] if ok else lst[r0]
                row = kvb + s_.to(Int64) * Int64(KV_ROW)
                w = cute.arch.inline_ptx(LDG_V4_B32, write_only_types=[Int32] * 4,
                                         read_only_args=[row + (lane * Int32(16)).to(Int64)])
                sc = cute.arch.inline_ptx(LDG_F32, write_only_types=[Float32],
                                          read_only_args=[row + (Int32(512) + (lane // Int32(8)) * Int32(4)).to(Int64)])
                vals.append((ok, s_, w, sc))
            for u in cutlass.range_constexpr(SP2_UNROLL):
                ok, s_, (w0, w1, w2, w3), sc = vals[u]
                if ok:
                    o = []
                    for wv in (w0, w1, w2, w3):
                        d0, d1 = cute.arch.inline_ptx(DQ4_BF16, write_only_types=[Int32, Int32],
                                                      read_only_args=[wv, sc])
                        o.append(d0)
                        o.append(d1)
                    dst = shb + s_.to(Int64) * Int64(SH_ROW) + (lane * Int32(32)).to(Int64)
                    cute.arch.inline_ptx(STG_V4, read_only_args=[dst, o[0], o[1], o[2], o[3]])
                    cute.arch.inline_ptx(STG_V4, read_only_args=[dst + Int64(16), o[4], o[5], o[6], o[7]])


class MlaMerge16:
    """The external merge of AttnRow16(extmerge)'s split partials: grid (rows, HEADS // 8): CTA (r, g) merges heads
    8 g .. 8 g + 7 of row m0 + r over its ns splits -- the same arithmetic as AttnRow16's in-kernel merge (per head
    w_c = exp(m_c - max) / sum_c' exp(m_c' - max) l_c', out = bf16(sum_c w_c part_c), FP32 partials)."""
    NT = 256

    def __init__(self, ns: int):
        self.ns = int(ns)

    @cute.jit
    def __call__(self, part: cute.Tensor, stats: cute.Tensor, out: cute.Tensor, rows: Int32, m0: Int32, stream):
        self.kernel(part, stats, out, m0).launch(grid=[rows, HEADS // 8, 1], block=[self.NT, 1, 1], stream=stream,
                                                 use_pdl=True)

    @cute.kernel
    def kernel(self, part: cute.Tensor, stats: cute.Tensor, out: cute.Tensor, m0: Int32):
        t, _, _ = cute.arch.thread_idx()
        mr, g, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        wsm = smem.allocate_tensor(Float32, cute.make_layout((self.ns * 8,)), byte_alignment=16)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        m = m0 + mr
        if t < 8:
            h = g * Int32(8) + t
            mx = Float32(NEG_BIG)
            for c in cutlass.range_constexpr(self.ns):
                mx = cute.arch.fmax(mx, stats[((mr * Int32(self.ns) + c) * Int32(HEADS) + h) * 2])
            den = Float32(0.0)
            for c in cutlass.range_constexpr(self.ns):
                pb = ((mr * Int32(self.ns) + c) * Int32(HEADS) + h) * 2
                mv = stats[pb]
                w = cute.math.exp(mv - mx) if mv > Float32(-1.0e30) else Float32(0.0)
                den = den + w * stats[pb + 1]
                wsm[c * 8 + t] = w
            f = Float32(1.0) / den if den > Float32(0.0) else Float32(0.0)
            for c in cutlass.range_constexpr(self.ns):
                wsm[c * 8 + t] = wsm[c * 8 + t] * f
        cute.arch.barrier()
        # 8 heads x 512 dims = 512 chunks of 8 dims: thread t chunks t and t + 256
        pbase = part.iterator.toint()
        obase = out.iterator.toint()
        for u in cutlass.range_constexpr(2):
            k = t + Int32(256 * u)
            hl = k // Int32(LAT // 8)
            d8 = k - hl * Int32(LAT // 8)
            h = g * Int32(8) + hl
            per = []
            for c in cutlass.range_constexpr(self.ns):
                ga = pbase + ((((mr * Int32(self.ns) + c) * Int32(HEADS) + h) * Int32(LAT) + d8 * Int32(8))
                              .to(Int64) * Int64(4))
                per.append((cute.arch.inline_ptx(LDG_V4_B32, write_only_types=[Int32] * 4, read_only_args=[ga]),
                            cute.arch.inline_ptx(LDG_V4_B32, write_only_types=[Int32] * 4,
                                                 read_only_args=[ga + Int64(16)])))
            acc = cute.make_rmem_tensor((8,), Float32)
            acc.fill(0.0)
            for c in cutlass.range_constexpr(self.ns):
                w = wsm[c * 8 + hl]
                lo4, hi4 = per[c]
                for e in cutlass.range_constexpr(4):
                    acc[e] = acc[e] + w * lo4[e].bitcast(Float32)
                    acc[4 + e] = acc[4 + e] + w * hi4[e].bitcast(Float32)
            ow = []
            for e in cutlass.range_constexpr(4):
                ow.append(cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32],
                                               read_only_args=[acc[2 * e], acc[2 * e + 1]]))
            oa = obase + (((m * Int32(HEADS) + h) * Int32(LAT) + d8 * Int32(8)).to(Int64) * Int64(2))
            cute.arch.inline_ptx(STG_V4, read_only_args=[oa, ow[0], ow[1], ow[2], ow[3]])


class ShadowPrep3:
    """ShadowPrep with fewer dependent round trips per warp: a warp claims 128 entries per round (4 per lane: four
    independent sel loads + atomic exchanges in flight), compacts its claimed slots into a per-warp shared list
    (ballot prefix counts), then converts the list U slots per round (every row's loads in flight together) -- the same
    claims (tag[s] <- epoch), the same conversion, the same epoch hand-off as ShadowPrep."""
    NT = 256
    EPW = 128                       # entries per warp round
    U = 8                           # slots converted per round

    def __init__(self, G: int):
        self.G = G

    @cute.jit
    def __call__(self, sel: cute.Tensor, kv: cute.Tensor, shadow: cute.Tensor, tag: cute.Tensor, ctr: cute.Tensor,
                 M: Int32, stream):
        self.kernel(sel, kv, shadow, tag, ctr, M).launch(grid=[self.G, 1, 1], block=[self.NT, 1, 1], stream=stream,
                                                         use_pdl=True)

    @cute.kernel
    def kernel(self, sel: cute.Tensor, kv: cute.Tensor, shadow: cute.Tensor, tag: cute.Tensor, ctr: cute.Tensor,
               M: Int32):
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = cutlass.utils.SmemAllocator()
        lst = smem.allocate_tensor(Int32, cute.make_layout(((self.NT // 32) * self.EPW,)), byte_alignment=16)
        cute.arch.griddepcontrol_wait()                # the selection is the top-k finish's, the pool rows the front's
        cute.arch.griddepcontrol_launch_dependents()
        ep = ctr[0] + Int32(1)
        nw = Int32(self.G * (self.NT // 32))
        gw = b * Int32(self.NT // 32) + warp
        n = M * Int32(TOPK)
        tg = tag.iterator.toint()
        kvb = kv.iterator.toint()
        shb = shadow.iterator.toint()
        lb = warp * Int32(self.EPW)
        ltm = cute.arch.lanemask_lt()
        for base in cutlass.range(gw * Int32(self.EPW), n, nw * Int32(self.EPW), unroll=1):
            sls = []
            for k in cutlass.range_constexpr(self.EPW // 32):
                e = base + Int32(32 * k) + lane
                sl = Int32(-1)
                if e < n:
                    sl = sel[e]
                sls.append(sl)
            olds = []
            for k in cutlass.range_constexpr(self.EPW // 32):
                old = ep
                if sls[k] >= Int32(0):
                    old = cute.arch.inline_ptx(ATOM_EXCH, write_only_types=[Int32],
                                               read_only_args=[tg + sls[k].to(Int64) * Int64(4), ep])
                olds.append(old)
            tot = Int32(0)
            for k in cutlass.range_constexpr(self.EPW // 32):
                cl = (sls[k] >= Int32(0)) & (olds[k] != ep)
                mk = cute.arch.vote_ballot_sync(cl)
                if cl:
                    lst[lb + tot + cute.arch.popc(mk & ltm)] = sls[k]
                tot = tot + cute.arch.popc(mk)
            cute.arch.sync_warp()
            for r0 in cutlass.range(Int32(0), tot, Int32(self.U), unroll=1):
                vals = []
                for u in cutlass.range_constexpr(self.U):
                    ok = r0 + Int32(u) < tot
                    s_ = lst[lb + r0 + Int32(u)] if ok else lst[lb + r0]
                    row = kvb + s_.to(Int64) * Int64(KV_ROW)
                    w = cute.arch.inline_ptx(LDG_V4_B32, write_only_types=[Int32] * 4,
                                             read_only_args=[row + (lane * Int32(16)).to(Int64)])
                    sc = cute.arch.inline_ptx(LDG_F32, write_only_types=[Float32],
                                              read_only_args=[row + (Int32(512) + (lane // Int32(8)) * Int32(4)).to(Int64)])
                    vals.append((ok, s_, w, sc))
                for u in cutlass.range_constexpr(self.U):
                    ok, s_, (w0, w1, w2, w3), sc = vals[u]
                    if ok:
                        o = []
                        for wv in (w0, w1, w2, w3):
                            d0, d1 = cute.arch.inline_ptx(DQ4_BF16, write_only_types=[Int32, Int32],
                                                          read_only_args=[wv, sc])
                            o.append(d0)
                            o.append(d1)
                        dst = shb + s_.to(Int64) * Int64(SH_ROW) + (lane * Int32(32)).to(Int64)
                        cute.arch.inline_ptx(STG_V4, read_only_args=[dst, o[0], o[1], o[2], o[3]])
                        cute.arch.inline_ptx(STG_V4, read_only_args=[dst + Int64(16), o[4], o[5], o[6], o[7]])
            cute.arch.sync_warp()
        cute.arch.barrier()
        if t == 0:
            old = cute.arch.atomic_add(ctr.iterator + 1, Int32(1), sem="acq_rel", scope="gpu")
            if old == Int32(self.G - 1):
                ctr[0] = ep
                ctr[1] = Int32(0)
