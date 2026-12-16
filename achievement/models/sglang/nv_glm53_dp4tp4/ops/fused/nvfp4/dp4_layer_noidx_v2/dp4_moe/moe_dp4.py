"""moe_dp4 -- GLM-5.3-NVFP4's MoE block on rank 0 of the MoE's TP4 group (DP4 TP4 layout) for the gathered verify rows
of the four DP ranks (M = 24 .. 960), as ONE persistent CuTe-DSL kernel for Blackwell (sm_100a / sm_103a).

  warps 0-3   epilogue (TMEM lane quadrants 0-3)
  warp 4      tcgen05 MMA issue
  warp 5      TMA producer / queue scheduler; builds the unit table (smem) at its first routed item
  warp 6      aux: worker slot 0, then the flag publisher (DONE1 / F_BLK after each G1 / T epilogue) + resets
  warps 6-12  workers: token t = bidx + grid * (warp - 6) is quantized to NVFP4 (FlashInfer fp4_quantize semantics) at
              kernel entry, then routed once every router item has landed (sigmoid, bias-corrected top-8, weights
              x 2.5 rounded to bf16): a relaxed atomic on its expert's counter gives its rank, the (token, slot, weight)
              entry goes to the expert's list, its 384 scale bytes to the expert's 128-rank scale slot (128x4 layout)

Items (queue order; CTA b takes item b first, then indices from a global counter):
  RT  2 x NTT x KC_RT   router: 128 experts x 128-token tile x K chunk, BF16 tcgen05; fp32 red.add into the logits
  GU  8 x NTT x KS_GU   shared gate_up: 128 rows x token tile x K split, red.add into gup; the CTA landing a (tile,
                        gate|up pair)'s last partial computes act = bf16(silu(bf16 g) * bf16 u) and re-zeroes gup
  G1  8 / unit          unit = (expert, chunk of <= 128 tokens): 128 W13 rows (64 up/gate pairs) x K 6144, NVFP4;
                        B = the unit's token rows gathered by TMA tile::gather4 from the token-indexed NVFP4 rows,
                        SFB from the expert's scale slot; epilogue SwiGLU + dynamic NVFP4 requant into the unit's GEMM2
                        operand (stored as the smem image of a 128B-swizzled K-major stage: 1-D bulk loads)
  SD  48 x NTT          shared down: 128 hidden rows x token tile, K 512; bf16(shared) red.add'ed into the fp32 acc
  T   12 / unit         GEMM2 ticket (row-block major): unit x 512 W2 rows (4 tiles x 2 k-tiles); waits DONE1[u] == 8;
                        epilogue w_k * bf16(acc * s2) red.add'ed into the fp32 hidden accumulator
  FIN 12 x ceil(M / 64) row block x 64 tokens: hidden = bf16(acc), acc re-zeroed for the next call

Co-residency: grid = #SMs, one CTA per SM, cross-CTA flag spins -- no other kernel may run concurrently on another
stream (the engine runs the MoE block alone). Flag + logit sets alternate by a device-side call epoch (DEV_EPOCH).
"""
from __future__ import annotations

import ctypes
import os

import torch

import cutlass
import cutlass.cute as cute
import cutlass.cute.math as cmath
import cuda.bindings.driver as cuda
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.nvgpu.common import OperandMajorMode
import cutlass.utils as utils
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.runtime import make_ptr
from cutlass import Float32, Int32, Int64, Int8, Uint32, Uint64, Boolean, BFloat16, Float4E2M1FN, Float8E4M3FN

from .moedp4_ptx import tma_b2d_noarrive, mbar_arrive_expect_tx, ld_v4_b32_cg_addr, st_v4_b32_addr, f16x2_to_bf16x2_nz
from .moedp4_ptx import f32_bits as f32_bits_, st_u16, tma_w2d, ld_v4_f32_cg_pred, umma_fp4_stage_nc, red_add_v2_f16x2, ld_v4_f16_cg, st_f16, mul2_f32, red_add_v2_f16x2_bf2, e4m3_and_f32, st_u8_xor_lt, st_u8_off_lt, prmt_b32, red_add_v2_f16x2_bf
from .moedp4_ptx import (
    bits_f32, f32_to_bf16_bits, bf16_bits_to_f32, bf16_round, rcp_ftz, exp2_approx_ftz, cvt_e4m3_bits, cvt_e2m1x2,
    e4m3_bits_to_f32, silu_f32, pack_bf16x2, sel_i32, sel_f32, sel_u32,
    nanosleep, fence_proxy_async_global, fence_acquire_gpu, ld_v4_u32, ld_v4_u32_cg, ld_v4_f32_cg, ld_u32_cg,
    ld_relaxed_i32, ld_acquire_i32, st_u32, st_u32_pred, st_relaxed_u32, st_relaxed_u32_pred, st_v4_u32, st_v4_u32_pred, st_v2_u32_pred, st_u8_pred,
    red_add_f32, red_add_f32_pred, red_add_v4_f32, red_add_v4_f32_pred, st_f32, st_f32_pred, st_v2_u32,
    red_release_add_i32, red_relaxed_add_i32_pred, atom_add_relaxed_pred,
    atom_add_acqrel, make_policy_evict_first, smem_u32, ld_shared_i32, ld_shared_v2_i32, st_shared_i32,
    st_shared_v2_i32, spin_geq, wait_flag, tma_desc_addr, tma_fp4_stage, bulk_g2s, tma_bf16_stage, gather4,
    tma_a_expect, tma_b2d,
    prefetch_tensormap, tma_w_stage, tma_prefetch_w, tma_prefetch_box2, umma_fp4_stage, umma_bf16_stage, umma_commit, tmem_ld16, named_bar, top8_redux, quant16,
    IDESC_FP4, IDESC_BF16, atom_add_keep, atom_add_acqrel_pred, atom_add_shared, cp_async16, cp_async4, cp_async_arrive_noinc, fence_proxy_async_smem,
)

from ..call_phase import GL_ELEMS, XL_ELEMS, DEC_BYTES
from ..comm import ld_relaxed_gpu

# ----------------------------------------------------------------------------- shapes
HID = 6144
NE = 256
TOPK = 8
INTER = 512
W13R = 2 * INTER            # W13 rows per expert (up | gate, interleaved + shuffled)
MMAX = 960                  # largest M served (4 DP ranks x 40 requests x 6 rows)
NB = 128                    # tokens per unit (MMA N of the routed GEMMs): an expert with more gets more units
NCH = (MMAX + NB - 1) // NB  # 8: units (128-rank chunks) per expert at most
NUNIT_MAX = NE + (MMAX * TOPK) // NB    # 316 >= sum_e ceil(c_e / 128)
TT = 128                    # tokens per BF16 token tile (MMA N of RT / GU / SD)
KT1 = HID // 256            # 24 FP4 k-tiles of GEMM1
KT2 = INTER // 256          # 2 FP4 k-tiles of GEMM2
BKT = 64                    # BF16 k-tile (elements, 128 B rows)
NKB = HID // BKT            # 96 BF16 k-tiles over the hidden dim
SD_KT = INTER // BKT        # 8
G1_TILES = W13R // 128      # 8 W13 tiles per unit
T_TILES = int(os.environ.get("MOEDP4_T_TILES", "4"))   # W2 tiles (128 rows) per GEMM2 ticket
FIN_ILV = int(os.environ.get("MOEDP4_FIN_ILV", "0"))   # finalize items interleaved after the next row block's tickets
SD_MID = int(os.environ.get("MOEDP4_SD_MID", "1"))    # SD items queued in the middle of the G1 items (act is ready by
ACC16 = int(os.environ.get("MOEDP4_ACC16", "1"))   # the hidden accumulator in fp16 (SD init, f16x2 reds, FIN): half
                            # the L2 red bytes of fp32 (red throughput is byte-bound, dev/bench_red.py)
T4P = int(os.environ.get("MOEDP4_T4P", "1")) if ACC16 else 0   # GEMM2 epilogue: the 4 x 4 transposes on packed bf16x2
                            # pairs (cvt.rn.bf16x2 rounds 2 values; 3 SHFL + 2 PRMT + 3 SEL per 4 values): same bits
G1H = int(os.environ.get("MOEDP4_G1H", "1"))   # G1 epilogue: the gate lanes (bit 3) compute tokens 8-15 of each chunk for
                            # the up lanes' columns (one exchange shuffle per token pair): half the per-lane work
G1AD = int(os.environ.get("MOEDP4_G1AD", "1")) if G1H else 0   # G1 epilogue: per-chunk store bases + constant per-token
                            # offsets, hardware e4m3 decode, both e2m1 nibbles in one cvt (same bits)
FM2T = int(os.environ.get("MOEDP4_FM2T", "1"))   # GEMM2 epilogue: the s2 / w multiplies as mul.rn.f32x2 (FMUL2), same bits
G1P = int(os.environ.get("MOEDP4_G1P", "1"))   # units of >= 64 tokens: G1 items of 2 W13 tiles sharing the gathered B
G1P_MIN = int(os.environ.get("MOEDP4_G1P_MIN", "240"))   # ... only if that leaves >= G1P_MIN G1 items (few long items
                            # under-fill the 148 CTAs and delay every unit's GEMM2 tickets: zero / same at small M)
SD_MID_MIN = int(os.environ.get("MOEDP4_SD_MID_MIN", "100"))    # ... but not before this many units
SD_MID_NUM = int(os.environ.get("MOEDP4_SD_MID_NUM", "4"))     # SD after NUM / 8 of the units
SD_INIT = int(os.environ.get("MOEDP4_SD_INIT", "1"))    # SD items store bf16(shared) as the accumulator's initial value
                            # (tickets acquire their row block's SD flag before their reds); FIN does not re-zero
FIN_HELP = int(os.environ.get("MOEDP4_FIN_HELP", "1")) if SD_INIT else 0   # helper warps finalize half of each FIN item
FIN_DIST = int(os.environ.get("MOEDP4_FIN_DIST", "0"))  # finalize by the last contributor of each (token, row block)
                            # (8 tickets + T_TILES shared-down tiles), no FIN items: the tail after the last ticket
PF_ROUTE = int(os.environ.get("MOEDP4_PF_ROUTE", "0"))   # an expert's first token of the call: the routing warp
RT_PRE_M = int(os.environ.get("MOEDP4_RT_PRE_M", "192"))   # the small-width variant (RT_PRE, no PF_E) up to this
                            # many gathered rows (4 M: bs <= 8)
NARROW_STAGES = ((48, 8), (80, 7), (96, 6))
RT_PRE = int(os.environ.get("MOEDP4_RT_PRE", "0"))   # a CTA whose first queue item is a router or shared gate_up item
T_UNIT_MAJOR = int(os.environ.get("MOEDP4_T_UNIT_MAJOR", "1"))  # ticket order: unit-major (u, rb) | row-block-major


def ticket_ru(j, nu, ng=1):
    if ng > 1:
        rbg = N_RB // ng
        per = nu * rbg
        g = j // per
        rem = j - g * per
        u = rem // rbg
        return g * rbg + (rem - u * rbg), u
    if T_UNIT_MAJOR:
        u = j // N_RB
        return j - u * N_RB, u
    rb = j // nu
    return rb, j - rb * nu
N_RB = HID // (128 * T_TILES)   # 6 W2 row blocks
FPR = T_TILES // 4          # finalize column parts (512 columns, 4 per thread) per row block
FIN_TARGET = 8 + T_TILES    # contributions per (token, row block): 8 routed tickets + T_TILES shared-down tiles
N_HT = HID // 128           # 48 hidden tiles (SD)
FIN_TOK = 64                # tokens per finalize item
R_ROWS = 192                # the layer's Lamport receive buffer R: [4 sources][R_ROWS][HID] BF16 (kernel.py, comm6)
EP_W0 = 11                  # the early push's warps: workers 5 and 6 (idle once their token is routed)
EW_OWN = 6                  # early_rt: own tokens per CTA (workers 0 .. 5 of CTAs [0, ceil(mrank / 6)))
PF_KT = int(os.environ.get("MOEDP4_PF_KT", "0"))   # W13 k-tiles of every (expert, tile) L2-prefetched at kernel entry:
                            # the HBM is idle while the router / routing / table run (~20 us), and every G1 item then
                            # finds its first PF_KT k-tiles in L2
PF_RW = int(os.environ.get("MOEDP4_PF_RW", "0"))   # the router weight (3 MB: 2 x 96 boxes) L2-prefetched at entry
PF_E = int(os.environ.get("MOEDP4_PF_E", "8"))   # whole W13 (+ scales) of experts [0, PF_E) L2-prefetched at entry:
                            # the small units are consumed in expert order right after the big ones, while the startup
                            # (router, routing, table) leaves HBM idle for ~20 us

# ----------------------------------------------------------------------------- CTA organisation
STAGES = 6                  # smem stage ring: A 16 KB | B 16 KB | SFA 2 KB | SFB 2 KB per stage
RING = 4                    # item ring depth
ACC_SLOTS = 3               # TMEM accumulator slots of 128 columns
ACC_COLS = 128
SF_SLOTS = 4                # TMEM scale-factor slots (SFA 16 + SFB 16 columns), indexed by the FP4 stage count
SF_BASE = ACC_SLOTS * ACC_COLS
TMEM_COLS = 512
NUM_EPI_WARPS = 4
EPI_THREADS = 128
MMA_WARP = 4
TMA_WARP = 5
AUX_WARP = 6
WORK_WARP0 = 6              # workers: warps 6 .. 6 + NWORK - 1 (the aux warp is worker 0)
NWORK = 7                   # token t -> CTA t % grid, worker t // grid (M <= 7 x 148)
NWARPS = WORK_WARP0 + NWORK
GW0 = 7                     # gather warps 7 .. 10 (workers 1 .. 4 until their token is routed): G1's B rows + scales
NGW = 4                     # by cp.async from the token-indexed rows (TMA gather4 runs at ~1/6 of the tile rate)
THREADS = 32 * NWARPS
EPI_BAR = 2                 # named barrier of the epilogue warps
HELP_BAR = 3                # ... of the helper (gather) warps
END_BAR = 4                 # epilogue + helper warps before the TMEM dealloc

BYTES_A = 16384
BYTES_B = 16384
BYTES_SF = 2048
XQ_ROW = HID // 2           # 3072 B: a token's NVFP4 row (token-indexed, written by its quantizing worker)
XSF_ROW = HID // 16         # 384 B: its scales, token-major (4 bytes of 64-element group g at 4 g)
AQ_UNIT = KT2 * 128 * 128   # 32768 B: a unit's GEMM2 B operand (2 k-tiles x 128 rows x 128 B, smem image)
AQSF_UNIT = 128 * (INTER // 16)    # 4096 B
E13S = W13R * (HID // 16)   # W13 scale bytes per expert
E2S = HID * (INTER // 16)   # W2 scale bytes per expert

K_RT, K_GU, K_G1, K_SD, K_T, K_FIN, K_EXIT = 0, 1, 2, 3, 4, 5, 6

DEBUG_IKET = os.environ.get("MOEDP4_IKET", "0") == "1"
EARLY_TMA = int(os.environ.get("MOEDP4_EARLY_TMA", "1"))
ETMA_MAX_M = int(os.environ.get("MOEDP4_ETMA_MAX_M", "192"))   # ... up to this many gathered rows (bs <= 8: there it
ETMA_RT = int(os.environ.get("MOEDP4_ETMA_RT", "1"))
# ... the first item's weight boxes before the wait at all (0: only the scheduler's prologue, claim, decode and ring
# hand-off run before it -- the cold control path without any weight traffic during the seam)
ETMA_W = int(os.environ.get("MOEDP4_ETMA_W", "1"))
TBL_WARM2 = int(os.environ.get("MOEDP4_TBL_WARM2", "1"))   # the unit-table code's warm pass while the routing completes
ABL_NOSD = int(os.environ.get("MOEDP4_ABL_NOSD", "0"))   # timing-only (WRONG outputs): no SD items, no SD waits
ABL_T = int(os.environ.get("MOEDP4_ABL_T", "0"))   # timing-only (WRONG outputs): 1 T epilogue without reds, 2 without body
if DEBUG_IKET:
    import cutlass.cute.experimental.iket as iket


def ikp(name, payload=None):
    if DEBUG_IKET:
        if payload is None:
            iket.range_push(name)
        else:
            iket.range_push(name, payload)


def ikq():
    if DEBUG_IKET:
        iket.range_pop()

@cute.jit
def spin_geq_addr(addr: Int64, target: Int32):
    """Single-thread acquire spin until the int32 at the global address addr >= target."""
    v = cute.arch.inline_ptx("ld.acquire.gpu.global.s32 {$w0}, [{$r0}];", write_only_types=[Int32], read_only_args=[addr])
    while v < target:
        nanosleep(64)
        v = cute.arch.inline_ptx("ld.acquire.gpu.global.s32 {$w0}, [{$r0}];", write_only_types=[Int32],
                                 read_only_args=[addr])


@cute.jit
def mc_st_v4_i32(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32):
    """16 bytes to the same offset of every rank's buffer (NVLS multicast address)."""
    cute.arch.inline_ptx("multimem.st.relaxed.sys.global.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                         read_only_args=[addr, a, b, c, d])


@cute.jit
def ld_v4_sys_i32(addr: Int64):
    """16 bytes, relaxed at system scope (sees the peers' multicast stores)."""
    return cute.arch.inline_ptx("ld.relaxed.sys.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                write_only_types=[Int32] * 4, read_only_args=[addr])


@cute.jit
def has_neg1x4(a: Int32, b: Int32, c: Int32, d: Int32) -> Int32:
    """1 if any of the four words is -1 (the DEC sentinel)."""
    return sel_i32((a == Int32(-1)) | (b == Int32(-1)) | (c == Int32(-1)) | (d == Int32(-1)), Int32(1), Int32(0))


# ----------------------------------------------------------------------------- flag words (int32), per call set
F_NEXT = 0                  # queue counter (claims past the first item of each CTA)
F_ROUTER = 32               # router items landed
F_ROUTED = 64               # tokens routed (entries + scale scatter published)
F_SD = 128                  # + 32 rb: SD items done per W2 row block (T_TILES hidden tiles x NTT)
F_ACT = 512                 # + 32 tt: act column blocks done per token tile (4)
F_GUT = 768                 # + 32 (4 tt + p): GU partials landed per (token tile, gate|up pair) (2 x KS_GU)
F_BLK = 1792                # + 32 rb: GEMM2 tickets done per row block (nu)
F_START = 2176              # + 32 w: warps w of all CTAs that read the call epoch
F_ECNT = 2592               # + e: tokens routed to expert e (rank counter)
F_DONE1 = 2848              # + u: G1 tiles done per unit (8)
RSUB = int(os.environ.get("MOEDP4_RSUB", "16"))    # F_ROUTED sub-counters (1: the single word F_ROUTED)
F_RSUB = 3200               # + 32 k (k < RSUB <= 16): tokens routed by workers of CTAs b = k (mod RSUB)
RTSUB = int(os.environ.get("MOEDP4_RTSUB", "8"))   # F_ROUTER sub-counters (1: the single word F_ROUTER)
F_RTSUB = 3712              # + 32 k (k < RTSUB <= 8): router items j = k (mod RTSUB) landed
N_FLAGS = 4096
MPAD = 1024                 # token rows of the token-tile scratch (logits, gup, act, acc): 8 full 128-token tiles, so the
                            # BF16 epilogues store / red.add every column unconditionally (rows >= M carry zeros, never read)
KC_MAX = 16                 # router K chunks at most: K-chunk partial logits are plain-stored, the routing warps sum them
KC_EARLY = int(os.environ.get("MOEDP4_KC_EARLY", "8"))    # early_rt: the own rows' router K chunks (<= KC_MAX; 8:
LOGITS = MPAD * NE          # fp32 logits of one K-chunk partial


RT_GU1 = int(os.environ.get("MOEDP4_RT_GU1", "1"))


def plan_for(M: int):
    """Runtime plan for M rows: (NTT, RT k-tiles per item, N_RT, GU k-tiles per item, N_GU). The shared gate_up is
    never split along K: each output is one sequential fp32 accumulation over K = 6144 in MMA order, as the
    baseline's GEMMs (SGLang's TGV CuTe GEMM, cuBLAS) compute it -- its bf16 rounding then matches bit for bit
    (a split-K sum flips a few bf16 roundings, and rows dominated by an outlier activation then miss the check)."""
    ntt = (M + TT - 1) // TT
    divs = [d for d in range(1, NKB + 1) if NKB % d == 0]
    kc = max(d for d in divs if 2 * ntt * d <= 148 and d <= KC_MAX)
    if RT_GU1:
        # the router K split such that every router AND shared gate_up item starts in the first wave: the GU items
        # (35-us, L2-bound) head the shared-expert chain GU -> act -> SD -> tickets
        kc1 = [d for d in divs if 2 * ntt * d + 8 * ntt <= 148 and d <= KC_MAX]
        if kc1:
            kc = max(kc1)
    ks = 1
    return ntt, NKB // kc, 2 * ntt * kc, NKB // ks, 8 * ntt * ks


@cute.jit
def routed_word(bidx: Int32) -> Int32:
    """The F_ROUTED sub-counter a worker of CTA bidx releases."""
    r = Int32(F_ROUTED)
    if cutlass.const_expr(RSUB > 1):
        r = F_RSUB + 32 * (bidx % RSUB)
    return r


@cute.jit
def sum_sub(gF: cute.Tensor, base: cutlass.Constexpr[int], nsub: cutlass.Constexpr[int], lane: Int32) -> Int32:
    """Sum of the nsub sub-counters base + 32 k (acquire loads, one per lane k < nsub), in every lane."""
    v = Int32(0)
    if lane < nsub:
        v = ld_acquire_i32(gF.iterator + (base + 32 * lane))
    for d in cutlass.range_constexpr(5):
        v = v + cute.arch.shuffle_sync_bfly(v, offset=1 << d)
    return v


@cute.jit
def wait_sum(gF: cute.Tensor, base: cutlass.Constexpr[int], nsub: cutlass.Constexpr[int], target: Int32, lane: Int32):
    """The warp spins until the nsub sub-counters' sum >= target (acquire)."""
    v = sum_sub(gF, base, nsub, lane)
    while v < target:
        nanosleep(64)
        v = sum_sub(gF, base, nsub, lane)
    cute.arch.sync_warp()


ABL_Q = int(os.environ.get("MOEDP4_ABL_Q", "0"))   # timing-only (WRONG outputs): 1 no G1 items, 2 no T items


def g1_item(pos: Int32, npr: Int32):
    """G1 item pos -> j = unit << 4 | pair << 3 | first tile: the npr paired units' 4 two-tile items first, then
    8 one-tile items per unit."""
    isp = pos < 4 * npr
    p2 = pos - 4 * npr
    u = sel_i32(isp, pos >> 2, npr + (p2 >> 3))
    mt = sel_i32(isp, (pos & 3) << 1, p2 & 7)
    return (u << 4) | sel_i32(isp, Int32(8), Int32(0)) | mt


@cute.jit
def decode_item(idx: Int32, nu: Int32, npr: Int32, n_rt: Int32, n_gu: Int32, ntt: Int32, nfp: Int32,
                no_fin: cutlass.Constexpr = False):
    base_g1 = n_rt + n_gu
    base_sd = base_g1 + G1_TILES * nu - 4 * npr
    if cutlass.const_expr(ABL_Q == 1):
        base_sd = base_g1
    base_t = base_sd + N_HT * ntt
    if cutlass.const_expr(ABL_NOSD):
        base_t = base_sd
    base_end = base_t + N_RB * (nu + FPR * nfp)
    if cutlass.const_expr(FIN_DIST or ABL_Q == 3 or no_fin):
        base_end = base_t + N_RB * nu
    if cutlass.const_expr(ABL_Q == 2):
        base_end = base_t + N_RB * FPR * nfp
    kind = Int32(K_EXIT)
    j = Int32(0)
    if idx < n_rt:
        kind = Int32(K_RT)
        j = idx
    elif idx < base_g1:
        kind = Int32(K_GU)
        j = idx - n_rt
    elif cutlass.const_expr(SD_MID and not ABL_NOSD and not ABL_Q) and idx < base_t:
        # G1 [0, h) | SD | G1 [h, 8 nu), h = half the G1 items but not before SD_MID_MIN units (GU and act must be
        # done when the SD items are dequeued: few units -> short G1 phase -> SD at the end as before)
        hu = (nu * SD_MID_NUM) >> 3
        hu = sel_i32(hu < SD_MID_MIN, Int32(SD_MID_MIN), hu)
        hu = sel_i32(hu > nu, nu, hu)
        h = sel_i32(hu <= npr, 4 * hu, 4 * npr + G1_TILES * (hu - npr))     # G1 items of units [0, hu)
        pos = idx - base_g1
        if pos < h:
            kind = Int32(K_G1)
            j = g1_item(pos, npr)
        elif pos < h + N_HT * ntt:
            kind = Int32(K_SD)
            j = pos - h
        else:
            kind = Int32(K_G1)
            j = g1_item(pos - N_HT * ntt, npr)
    elif idx < base_sd:
        kind = Int32(K_G1)
        j = g1_item(idx - base_g1, npr)
    elif idx < base_t:
        kind = Int32(K_SD)
        j = idx - base_sd
    elif idx < base_end:
        # tickets row block by row block; the finalize items of row block r - 1 after the tickets of row block r
        # (by then r - 1's tickets are done), r's after the last row block's tickets:
        # T0 T1 F0 T2 F1 ... T5 F4 F5. T: j = rb * nu + unit; FIN: j = rb * (FPR nfp) + part
        pos = idx - base_t
        nf = FPR * nfp
        found = Boolean(False)
        if cutlass.const_expr(ABL_Q == 2):
            kind = Int32(K_FIN)
            j = pos
            found = Boolean(True)
        elif cutlass.const_expr(not FIN_ILV):
            if pos < N_RB * nu:
                kind = Int32(K_T)
                j = pos
            else:
                kind = Int32(K_FIN)
                j = pos - N_RB * nu
            found = Boolean(True)
        for r in cutlass.range_constexpr(N_RB):
            if not found:
                if pos < nu:
                    kind = Int32(K_T)
                    j = r * nu + pos
                    found = Boolean(True)
                else:
                    pos = pos - nu
            if cutlass.const_expr(r >= 1):
                if not found:
                    if pos < nf:
                        kind = Int32(K_FIN)
                        j = (r - 1) * nf + pos
                        found = Boolean(True)
                    else:
                        pos = pos - nf
        if not found:
            kind = Int32(K_FIN)
            j = (N_RB - 1) * nf + pos
    return kind, j


@cute.jit
def tma_fp4_stage_b(mbar: Int32, tx: Int32, dA: Int32, descA: Int64, k: Int32, row: Int32, e: Int32, dSA: Int32,
                    srcSA: Int64, dSB: Int32, srcSB: Int64, dB: Int32, srcB: Int64, nB: Int32, pol: Int64):
    """GEMM2 stage: the weight tile + scales + the unit's activation scales (tma_fp4_stage), then the unit's
    activation k-tile (nB bytes of the smem-image rows) by a 1-D bulk copy on the same barrier."""
    tma_fp4_stage(mbar, tx, dA, descA, k, row, e, dSA, srcSA, dSB, srcSB, pol)
    bulk_g2s(dB, srcB, nB, mbar)


@cute.jit
def fin_rows(tid: Int32, rb: Int32, hh: Int32, p: Int32, b_lo: Int32, b_hi: Int32, nt: Int32, gAcc: cute.Tensor,
             gAccH: cute.Tensor, gOut: cute.Tensor):
    """Finalize 16-token batches [b_lo, b_hi) of part p (nt tokens): hidden[t, 4 columns of thread tid] = bf16(acc).
    16 rows per batch (16 loads in flight per thread; rows past nt re-load row 0 of the part and are not stored)."""
    col = rb * (128 * T_TILES) + hh * 512 + tid * 4
    for b16 in cutlass.range(b_lo, b_hi, unroll=1):
        t16 = p * FIN_TOK + b16 * 16
        av = []
        for i in cutlass.range_constexpr(16):
            ti = sel_i32(b16 * 16 + i < nt, t16 + i, p * FIN_TOK)
            av.append(ld_v4_f16_cg(gAccH.iterator + (ti * HID + col)) if ACC16 else
                                      ld_v4_f32_cg(gAcc.iterator + (ti * HID + col)))
        for i in cutlass.range_constexpr(16):
            a0, a1, a2, a3 = av[i]
            okt = sel_i32(b16 * 16 + i < nt, Int32(1), Int32(0))
            st_v2_u32_pred(cute.recast_ptr(gOut.iterator + ((t16 + i) * HID + col), dtype=Uint32),
                           pack_bf16x2(a0, a1), pack_bf16x2(a2, a3), okt)


@cute.jit
def fin_contrib(tl: Int32, has: Int32, tok: Int32, rb: Int32, bar_id: cutlass.Constexpr, nthr: cutlass.Constexpr,
                r_fl: Int32, gCnt: cute.Tensor, gAcc: cute.Tensor, gOut: cute.Tensor):
    """FIN_DIST: thread tl contributed to (token tok, row block rb) (has != 0) -- after the group's barrier, count it;
    the contributions' last (8 routed tickets + T_TILES shared-down tiles) finalizes: the group's threads convert the
    token's 512 accumulator columns of rb to bf16, re-zero them and reset the counter. r_fl: smem [count, tokens...]."""
    named_bar(bar_id, nthr)                       # every thread's reds before the counts (release by the counter)
    old = atom_add_acqrel_pred(gCnt.iterator + (tok * N_RB + rb), Int32(1), has)
    last = old == FIN_TARGET - 1
    if last:
        k = atom_add_shared(r_fl, Int32(1))
        st_shared_i32(r_fl + 4 * (k + 1), tok)
        st_u32(cute.recast_ptr(gCnt.iterator + (tok * N_RB + rb), dtype=Uint32), Uint32(0))
    named_bar(bar_id, nthr)
    nf = ld_shared_i32(r_fl)
    col = rb * (128 * T_TILES) + tl * 4
    gza = cute.recast_ptr(gAcc.iterator, dtype=Uint32)
    for b in cutlass.range((nf + 7) >> 3, unroll=1):
        av = []
        tks = []
        for i in cutlass.range_constexpr(8):
            ii = b * 8 + i
            tk = ld_shared_i32(r_fl + 4 * (sel_i32(ii < nf, ii, Int32(0)) + 1))
            tks.append(tk)
            av.append(ld_v4_f32_cg(gAcc.iterator + (tk * HID + col)))
        for i in cutlass.range_constexpr(8):
            okt = sel_i32(b * 8 + i < nf, Int32(1), Int32(0))
            a0, a1, a2, a3 = av[i]
            st_v2_u32_pred(cute.recast_ptr(gOut.iterator + (tks[i] * HID + col), dtype=Uint32),
                           pack_bf16x2(a0, a1), pack_bf16x2(a2, a3), okt)
            st_v4_u32_pred(gza + (tks[i] * HID + col), Uint32(0), Uint32(0), Uint32(0), Uint32(0), okt)
    named_bar(bar_id, nthr)
    if tl == 0:
        st_shared_i32(r_fl, Int32(0))


class MoeKernel:
    def __init__(self, num_sms: int, rt_pre: bool = False, blk13: bool = False, pf_e: int = PF_E,
                 activation_columns: int = TT, stage_count: int = STAGES, no_fin: bool = False, ep_groups: int = 1,
                 early_rt: bool = False, pf_rw: bool = False, early_tma: bool = True, replay_phase: bool = False):
        self.num_sms = num_sms
        self.replay_phase = replay_phase
        self.pf_rw = pf_rw              # PF_RW of this variant (run(): the widths above RT_PRE_M)
        self.early_rt = early_rt
        assert not (early_rt and rt_pre)
        self.early_tma = bool(EARLY_TMA) and early_tma and not rt_pre
        self.ep = ep_groups
        assert ep_groups == 1 or (no_fin and N_RB % ep_groups == 0)
        self.no_fin = no_fin
        self.activation_columns = activation_columns
        self.stage_count = stage_count
        self.pf_e = pf_e
        self.rt_pre = rt_pre
        self.blk13 = blk13
        self.tiler4 = (128, NB, 256)
        self.tilerb = (128, self.activation_columns, BKT)

    @cute.jit
    def w13_kr(self, kt, mt):
        """The W13 TMA box coordinates (k, row) of tile mt, k-tile kt (expert: the third coordinate)."""
        if cutlass.const_expr(self.blk13):
            return Int32(0), (mt * Int32(KT1) + kt) * Int32(128)
        return kt * Int32(256), mt * Int32(128)

    @cute.jit
    def __call__(
        self,
        pre_ptr: cute.Pointer, rw_ptr: cute.Pointer, bias_ptr: cute.Pointer, asi_ptr: cute.Pointer,
        a1_ptr: cute.Pointer, sfa1_ptr: cute.Pointer, a2_ptr: cute.Pointer, sfa2_ptr: cute.Pointer,
        s1_ptr: cute.Pointer, s1g_ptr: cute.Pointer, s2_ptr: cute.Pointer, wgu_ptr: cute.Pointer, wd_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        xq_ptr: cute.Pointer, xsf_ptr: cute.Pointer, elist_ptr: cute.Pointer, aq_ptr: cute.Pointer,
        aqsf_ptr: cute.Pointer, logit_ptr: cute.Pointer, gup_ptr: cute.Pointer, act_ptr: cute.Pointer,
        acc_ptr: cute.Pointer, flags_ptr: cute.Pointer, ep_ptr: cute.Pointer, cnt_ptr: cute.Pointer,
        tmap_xq: Int64, M: Int32, ntt: Int32, rt_kt: Int32, n_rt: Int32, gu_kt: Int32, n_gu: Int32,
        rp0: Int64, rp1: Int64, rp2: Int64, rp3: Int64, prank: Int32, mrank: Int32,
        xl_ptr: cute.Pointer, cntx: Int64, dec_mc: Int64, dec_loc: Int64, phase_ptr: Int64,
        stream: cuda.CUstream,
    ):
        tiled_mma4 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            Float4E2M1FN, Float4E2M1FN, OperandMajorMode.K, OperandMajorMode.K, Float8E4M3FN, 16,
            tcgen05.CtaGroup.ONE, (128, NB))
        opb = tcgen05.MmaF16BF16Op(BFloat16, Float32, (128, self.activation_columns, 16), tcgen05.CtaGroup.ONE,
                                   tcgen05.OperandSource.SMEM, OperandMajorMode.K, OperandMajorMode.K)
        tiled_mmab = cute.make_tiled_mma(opb)
        a4_l0 = cute.slice_(sm100_utils.make_smem_layout_a(tiled_mma4, self.tiler4, Float4E2M1FN, 1),
                            (None, None, None, 0))
        ab_l0 = cute.slice_(sm100_utils.make_smem_layout_a(tiled_mmab, self.tilerb, BFloat16, 1),
                            (None, None, None, 0))
        bb_l0 = cute.slice_(sm100_utils.make_smem_layout_b(tiled_mmab, self.tilerb, BFloat16, 1),
                            (None, None, None, 0))

        mA1 = cute.make_tensor(a1_ptr, cute.make_layout((W13R, HID, NE), stride=(HID, 1, W13R * HID)))
        if cutlass.const_expr(self.blk13):
            # block_w13's layout viewed as [NE][G1_TILES x KT1 boxes x 128 rows][256 FP4]: box (mt, kt) = rows
            # (KT1 mt + kt) 128 .. + 127, its k coordinate 0
            mA1 = cute.make_tensor(a1_ptr, cute.make_layout((W13R * KT1, 256, NE), stride=(256, 1, W13R * HID)))
        mA2 = cute.make_tensor(a2_ptr, cute.make_layout((HID, INTER, NE), stride=(INTER, 1, HID * INTER)))
        mRW = cute.make_tensor(rw_ptr, cute.make_layout((NE, HID, 1), stride=(HID, 1, NE * HID)))
        mWGU = cute.make_tensor(wgu_ptr, cute.make_layout((W13R, HID, 1), stride=(HID, 1, W13R * HID)))
        mWD = cute.make_tensor(wd_ptr, cute.make_layout((HID, INTER, 1), stride=(INTER, 1, HID * INTER)))
        mPRE = cute.make_tensor(pre_ptr, cute.make_layout((M, HID, 1), stride=(HID, 1, MMAX * HID)))
        mACT = cute.make_tensor(act_ptr, cute.make_layout((M, INTER, 1), stride=(INTER, 1, MPAD * INTER)))

        op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
        cl = (1, 1, 1, 1)
        tma_a1, _ = cute.nvgpu.make_tiled_tma_atom_A(op, mA1, a4_l0, self.tiler4, tiled_mma4, cl)
        tma_a2, _ = cute.nvgpu.make_tiled_tma_atom_A(op, mA2, a4_l0, self.tiler4, tiled_mma4, cl)
        tma_rw, _ = cute.nvgpu.make_tiled_tma_atom_A(op, mRW, ab_l0, self.tilerb, tiled_mmab, cl)
        # GU items stack 64 gate rows over the matching 64 up rows (one M = 128 A tile, two 64-row boxes)
        opb64 = tcgen05.MmaF16BF16Op(BFloat16, Float32, (64, self.activation_columns, 16), tcgen05.CtaGroup.ONE,
                                     tcgen05.OperandSource.SMEM, OperandMajorMode.K, OperandMajorMode.K)
        tiled_mmab64 = cute.make_tiled_mma(opb64)
        ab64_l0 = cute.slice_(sm100_utils.make_smem_layout_a(tiled_mmab64, (64, self.activation_columns, BKT), BFloat16, 1),
                              (None, None, None, 0))
        tma_wgu, _ = cute.nvgpu.make_tiled_tma_atom_A(op, mWGU, ab64_l0, (64, self.activation_columns, BKT), tiled_mmab64, cl)
        tma_wd, _ = cute.nvgpu.make_tiled_tma_atom_A(op, mWD, ab_l0, self.tilerb, tiled_mmab, cl)
        tma_pre, _ = cute.nvgpu.make_tiled_tma_atom_B(op, mPRE, bb_l0, self.tilerb, tiled_mmab, cl)
        tma_act, _ = cute.nvgpu.make_tiled_tma_atom_B(op, mACT, bb_l0, self.tilerb, tiled_mmab, cl)
        tma_xl = tma_pre
        if cutlass.const_expr(self.early_rt):
            mXL = cute.make_tensor(xl_ptr, cute.make_layout((mrank, HID, 1), stride=(HID, 1, MMAX * HID)))
            tma_xl, _ = cute.nvgpu.make_tiled_tma_atom_B(op, mXL, bb_l0, self.tilerb, tiled_mmab, cl)

        # Both descriptors refer to halves of the SAME activation allocation.
        # Select a descriptor on the device; no host call parity enters capture.
        tma_pre1, tma_xl1 = tma_pre, tma_xl
        if cutlass.const_expr(self.replay_phase):
            mPRE1 = cute.make_tensor(pre_ptr + GL_ELEMS,
                                    cute.make_layout((M, HID, 1), stride=(HID, 1, MMAX * HID)))
            tma_pre1, _ = cute.nvgpu.make_tiled_tma_atom_B(op, mPRE1, bb_l0, self.tilerb, tiled_mmab, cl)
            if cutlass.const_expr(self.early_rt):
                mXL1 = cute.make_tensor(xl_ptr + XL_ELEMS,
                                       cute.make_layout((mrank, HID, 1), stride=(HID, 1, MMAX * HID)))
                tma_xl1, _ = cute.nvgpu.make_tiled_tma_atom_B(op, mXL1, bb_l0, self.tilerb, tiled_mmab, cl)

        self.kernel(
            tma_a1, tma_a2, tma_rw, tma_wgu, tma_wd, tma_pre, tma_act, tma_xl, tma_pre1, tma_xl1,
            pre_ptr, bias_ptr, asi_ptr, sfa1_ptr, sfa2_ptr, s1_ptr, s1g_ptr, s2_ptr, out_ptr,
            xq_ptr, xsf_ptr, elist_ptr, aq_ptr, aqsf_ptr, logit_ptr, gup_ptr, act_ptr, acc_ptr, flags_ptr, ep_ptr,
            cnt_ptr, tmap_xq, M, ntt, rt_kt, n_rt, gu_kt, n_gu, rp0, rp1, rp2, rp3, prank, mrank,
            xl_ptr, cntx, dec_mc, dec_loc, phase_ptr,
        ).launch(grid=[self.num_sms, 1, 1], block=[THREADS, 1, 1], stream=stream, min_blocks_per_mp=1, use_pdl=True)

    # ------------------------------------------------------------------ device
    @cute.kernel
    def kernel(
        self,
        tma_a1: cute.CopyAtom, tma_a2: cute.CopyAtom, tma_rw: cute.CopyAtom, tma_wgu: cute.CopyAtom,
        tma_wd: cute.CopyAtom, tma_pre: cute.CopyAtom, tma_act: cute.CopyAtom, tma_xl: cute.CopyAtom,
        tma_pre1: cute.CopyAtom, tma_xl1: cute.CopyAtom,
        pre_ptr: cute.Pointer, bias_ptr: cute.Pointer, asi_ptr: cute.Pointer, sfa1_ptr: cute.Pointer,
        sfa2_ptr: cute.Pointer, s1_ptr: cute.Pointer, s1g_ptr: cute.Pointer, s2_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        xq_ptr: cute.Pointer, xsf_ptr: cute.Pointer, elist_ptr: cute.Pointer, aq_ptr: cute.Pointer,
        aqsf_ptr: cute.Pointer, logit_ptr: cute.Pointer, gup_ptr: cute.Pointer, act_ptr: cute.Pointer,
        acc_ptr: cute.Pointer, flags_ptr: cute.Pointer, ep_ptr: cute.Pointer, cnt_ptr: cute.Pointer,
        tmap_xq: Int64, M: Int32, ntt: Int32, rt_kt: Int32, n_rt: Int32, gu_kt: Int32, n_gu: Int32,
        rp0: Int64, rp1: Int64, rp2: Int64, rp3: Int64, prank: Int32, mrank: Int32,
        xl_ptr: cute.Pointer, cntx: Int64, dec_mc: Int64, dec_loc: Int64, phase_ptr: Int64,
    ):
        STAGES: cutlass.Constexpr = self.stage_count
        EARLY: cutlass.Constexpr = self.early_rt
        ETMA: cutlass.Constexpr = self.early_tma
        NG: cutlass.Constexpr = self.ep
        BYTES_B: cutlass.Constexpr = self.activation_columns * 128
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        lane = tidx % 32
        nfp = (M + FIN_TOK - 1) // FIN_TOK
        n_static = n_rt + n_gu

        # The seam releases this grid only after its attention predecessor is
        # complete, including LatentNorms' phase toggle. This load is independent
        # of the still-running gather and does not delay the early router.
        layer_phase = Int32(0)
        if cutlass.const_expr(self.replay_phase):
            layer_phase = ld_relaxed_gpu(phase_ptr) & Int32(1)
            pre_ptr = pre_ptr + layer_phase * GL_ELEMS
            xl_ptr = xl_ptr + layer_phase * XL_ELEMS
            cntx = cntx + layer_phase.to(Int64) * Int64(128)
            dec_mc = dec_mc + layer_phase.to(Int64) * Int64(DEC_BYTES)
            dec_loc = dec_loc + layer_phase.to(Int64) * Int64(DEC_BYTES)

        # ---------------------------------------------------------------- global views
        gPre = cute.make_tensor(pre_ptr, cute.make_layout((MMAX * HID,), stride=(1,)))
        gXL = cute.make_tensor(xl_ptr, cute.make_layout((MMAX * HID,), stride=(1,)))    # EARLY: own rows (seam copy)
        gBias = cute.make_tensor(bias_ptr, cute.make_layout((NE,), stride=(1,)))
        gASI = cute.make_tensor(asi_ptr, cute.make_layout((1,), stride=(1,)))
        gS1 = cute.make_tensor(s1_ptr, cute.make_layout((NE,), stride=(1,)))
        gS1g = cute.make_tensor(s1g_ptr, cute.make_layout((NE,), stride=(1,)))
        gS2 = cute.make_tensor(s2_ptr, cute.make_layout((NE,), stride=(1,)))
        gOut = cute.make_tensor(out_ptr, cute.make_layout((MMAX * HID,), stride=(1,)))
        gXQ = cute.make_tensor(cute.recast_ptr(xq_ptr, dtype=Int8), cute.make_layout((MMAX * XQ_ROW,), stride=(1,)))
        gXSF = cute.make_tensor(cute.recast_ptr(xsf_ptr, dtype=Int8), cute.make_layout((MMAX * XSF_ROW,), stride=(1,)))
        gEL = cute.make_tensor(elist_ptr, cute.make_layout((NE * MMAX,), stride=(1,)))
        gAQ = cute.make_tensor(cute.recast_ptr(aq_ptr, dtype=Int8), cute.make_layout((NUNIT_MAX * AQ_UNIT,), stride=(1,)))
        gAQSF = cute.make_tensor(cute.recast_ptr(aqsf_ptr, dtype=Int8),
                                 cute.make_layout((NUNIT_MAX * AQSF_UNIT,), stride=(1,)))
        gGup = cute.make_tensor(gup_ptr, cute.make_layout((MPAD * W13R,), stride=(1,)))
        gAct = cute.make_tensor(act_ptr, cute.make_layout((MPAD * INTER,), stride=(1,)))
        gAcc = cute.make_tensor(acc_ptr, cute.make_layout((MPAD * HID,), stride=(1,)))
        gAccH = cute.make_tensor(cute.recast_ptr(acc_ptr, dtype=cutlass.Float16), cute.make_layout((MPAD * HID,), stride=(1,)))
        gFlagsAll = cute.make_tensor(flags_ptr, cute.make_layout((2 * N_FLAGS,), stride=(1,)))
        gLog = cute.make_tensor(logit_ptr, cute.make_layout((KC_MAX * LOGITS,), stride=(1,)))
        gEp = cute.make_tensor(ep_ptr, cute.make_layout((1024,), stride=(1,)))
        gCnt = cute.make_tensor(cnt_ptr, cute.make_layout((MMAX * N_RB,), stride=(1,)))

        # ---------------------------------------------------------------- shared memory
        smem = utils.SmemAllocator()
        full_mbar = smem.allocate_array(Int64, STAGES, byte_alignment=8)
        empty_mbar = smem.allocate_array(Int64, STAGES, byte_alignment=8)
        accf_mbar = smem.allocate_array(Int64, ACC_SLOTS, byte_alignment=8)
        acce_mbar = smem.allocate_array(Int64, ACC_SLOTS, byte_alignment=8)
        acct_mbar = smem.allocate_array(Int64, ACC_SLOTS, byte_alignment=8)  # GEMM2 tile uses: both epilogue groups
        itemf_mbar = smem.allocate_array(Int64, RING, byte_alignment=8)
        iteme_mbar = smem.allocate_array(Int64, RING, byte_alignment=8)
        edone_mbar = smem.allocate_array(Int64, RING, byte_alignment=8)
        table_mbar = smem.allocate_array(Int64, 1, byte_alignment=8)
        route_mbar = smem.allocate_array(Int64, 1, byte_alignment=8)     # aux warp (saw F_ROUTER) -> the other workers
        tmem_holding = smem.allocate_array(Int32, 1, byte_alignment=8)
        ring_kj = smem.allocate_array(Int32, RING, byte_alignment=16)     # decoded items: kind << 24 | j
        s_misc = smem.allocate_array(Int32, 16, byte_alignment=16)       # [0] units, [1] act-last flag
        s_scale = smem.allocate_array(Float32, 3 * NE, byte_alignment=16)  # s1 (up) | s1g (gate) | s2 per expert
        s_unit = smem.allocate_array(Int32, NUNIT_MAX + 4, byte_alignment=16)
        bfull_mbar = smem.allocate_array(Int64, STAGES, byte_alignment=8)  # G1 stages: the gather warps' B + SFB landed
        # GEMM2 row tables: 2 tickets x NB x (row offset, weight) for the epilogue warps, then the helper warps' copy.
        # The GU epilogue hands gate | up over through s_gx and the epilogue warps' OWN table (the helper warps may be
        # inside a GEMM2 ticket meanwhile: with few units a CTA can dequeue tickets while its GU item still runs)
        s_trow = smem.allocate_array(Int32, 2 * 2 * 2 * NB, byte_alignment=16)
        s_gx = smem.allocate_array(Int32, 64 * 8, byte_alignment=16)
        s_fl0 = s_trow
        s_fl1 = s_trow
        if cutlass.const_expr(FIN_DIST):
            s_fl0 = smem.allocate_array(Int32, NB + 4, byte_alignment=16)    # FIN_DIST: [count, tokens] (epilogue)
            s_fl1 = smem.allocate_array(Int32, NB + 4, byte_alignment=16)    # ... helper warps
        stA = smem.allocate_array(Int8, STAGES * BYTES_A, byte_alignment=1024)
        stB = smem.allocate_array(Int8, STAGES * BYTES_B, byte_alignment=1024)
        stSFA = smem.allocate_array(Int8, STAGES * BYTES_SF, byte_alignment=1024)
        stSFB = smem.allocate_array(Int8, STAGES * BYTES_SF, byte_alignment=1024)

        r_full = smem_u32(full_mbar)
        r_empty = smem_u32(empty_mbar)
        r_accf = smem_u32(accf_mbar)
        r_stA = smem_u32(stA)
        r_stB = smem_u32(stB)
        r_stSFA = smem_u32(stSFA)
        r_stSFB = smem_u32(stSFB)
        r_trow = smem_u32(s_trow)
        r_trow1 = r_trow + 2 * 2 * NB * 4
        r_fl0 = smem_u32(s_fl0)
        r_gx = smem_u32(s_gx)                    # up rows -> gate rows (tokens 0-7 of a chunk)
        r_gy = r_trow                            # gate rows -> up rows (tokens 8-15), the epilogue warps' table
        r_fl1 = smem_u32(s_fl1)

        # ---------------------------------------------------------------- setup
        if warp_idx == 0:
            if lane < STAGES:
                cute.arch.mbarrier_init(full_mbar + lane, 1)
                cute.arch.mbarrier_init(empty_mbar + lane, 1)
                cute.arch.mbarrier_init(bfull_mbar + lane, 32 * NGW)
            if lane < ACC_SLOTS:
                cute.arch.mbarrier_init(accf_mbar + lane, 1)
                cute.arch.mbarrier_init(acce_mbar + lane, EPI_THREADS)
                cute.arch.mbarrier_init(acct_mbar + lane, 2 * EPI_THREADS)
        elif warp_idx == 1:
            if lane < RING:
                cute.arch.mbarrier_init(itemf_mbar + lane, 1)
            elif lane < 2 * RING:
                cute.arch.mbarrier_init(iteme_mbar + (lane - RING), 3 + NGW)  # MMA, epilogue warp 0, aux, gather
            elif lane < 3 * RING:
                cute.arch.mbarrier_init(edone_mbar + (lane - 2 * RING), EPI_THREADS + (32 * NGW if NG > 1 else 0))
            elif lane == 3 * RING:
                cute.arch.mbarrier_init(table_mbar, 1)
            elif lane == 3 * RING + 1:
                cute.arch.mbarrier_init(route_mbar, 1)
        cute.arch.mbarrier_init_fence()
        if warp_idx == TMA_WARP:
            for a in (tma_a1, tma_a2, tma_rw, tma_wgu, tma_wd, tma_pre, tma_act):
                cute.nvgpu.cpasync.prefetch_descriptor(a)
            if cutlass.const_expr(EARLY):
                cute.nvgpu.cpasync.prefetch_descriptor(tma_xl)
        if cutlass.const_expr(self.replay_phase):
            if warp_idx == TMA_WARP:
                cute.nvgpu.cpasync.prefetch_descriptor(tma_pre1)
                if cutlass.const_expr(self.early_rt):
                    cute.nvgpu.cpasync.prefetch_descriptor(tma_xl1)

        tmem = utils.TmemAllocator(tmem_holding,
                                   barrier_for_retrieve=pipeline.NamedBarrier(
                                       barrier_id=1, num_threads=THREADS - (32 if self.early_tma else 0)),
                                   allocator_warp_id=0)
        if cutlass.const_expr(FIN_DIST):
            if tidx == 0:
                st_shared_i32(r_fl0, Int32(0))
                st_shared_i32(r_fl1, Int32(0))
        if warp_idx == 0:
            tmem.allocate(TMEM_COLS)
        if cutlass.const_expr(self.pf_e > 0):
            if warp_idx < NUM_EPI_WARPS:
                dpa = tma_desc_addr(tma_a1)
                sfa1_base0 = sfa1_ptr.toint()
                NQE = self.pf_e * G1_TILES * KT1
                for rr in cutlass.range_constexpr((NQE + 148 * EPI_THREADS - 1) // (148 * EPI_THREADS)):
                    q = bidx + gdim * (tidx + EPI_THREADS * rr)
                    qc = sel_i32(q < NQE, q, Int32(0))
                    e = qc // (G1_TILES * KT1)
                    rest = qc - e * (G1_TILES * KT1)
                    mt = rest // KT1
                    kt = rest - mt * KT1
                    k13, r13 = self.w13_kr(kt, mt)
                    tma_prefetch_w(dpa, k13, r13, e,
                                   Int64(sfa1_base0) + Int64(e * E13S + mt * (128 * (HID // 16)) + kt * BYTES_SF),
                                   sel_i32(q < NQE, Int32(1), Int32(0)))
        if cutlass.const_expr(self.pf_rw):
            # 192 router boxes (2 expert tiles x 96 k-blocks of 64): box q = bidx + 148 tidx' over the aux warp's lanes
            if warp_idx == AUX_WARP:
                drw = tma_desc_addr(tma_rw)
                for rr in cutlass.range_constexpr((2 * NKB + 148 * 32 - 1) // (148 * 32)):
                    q = bidx + gdim * (lane + 32 * rr)
                    qc = sel_i32(q < 2 * NKB, q, Int32(0))
                    tma_prefetch_box2(drw, (qc % NKB) * Int32(BKT), (qc // NKB) * Int32(128),
                                      sel_i32(q < 2 * NKB, Int32(1), Int32(0)))
        if cutlass.const_expr(PF_KT > 0):
            # the weights do not depend on the previous kernel: before griddepcontrol.wait. Epilogue thread i of CTA
            # b prefetches (expert, tile, k-tile) boxes q = b + 148 (i + 128 r) of 256 x 8 x PF_KT, k-tile major
            if warp_idx < NUM_EPI_WARPS:
                dpa = tma_desc_addr(tma_a1)
                sfa1_base0 = sfa1_ptr.toint()
                NQ = NE * G1_TILES * PF_KT
                for rr in cutlass.range_constexpr((NQ + 148 * EPI_THREADS - 1) // (148 * EPI_THREADS)):
                    q = bidx + gdim * (tidx + EPI_THREADS * rr)
                    qc = sel_i32(q < NQ, q, Int32(0))
                    kt = qc // (NE * G1_TILES)
                    em = qc - kt * (NE * G1_TILES)
                    e = em >> 3
                    mt = em & 7
                    k13, r13 = self.w13_kr(kt, mt)
                    tma_prefetch_w(dpa, k13, r13, e,
                                   Int64(sfa1_base0) + Int64(e * E13S + mt * (128 * (HID // 16)) + kt * BYTES_SF),
                                   sel_i32(q < NQ, Int32(1), Int32(0)))
        npre = Int32(0)                     # RT_PRE: weight k-tiles of the CTA's first item already in the ring
        if cutlass.const_expr(self.rt_pre):
            cute.arch.sync_threads()
            if warp_idx == TMA_WARP:
                pol0 = make_policy_evict_first()
                r_full0 = smem_u32(full_mbar)
                r_stA0 = smem_u32(stA)
                if bidx < n_rt:
                    rest = bidx >> 1
                    kk0 = (rest // ntt) * rt_kt
                    npre = sel_i32(rt_kt < STAGES, rt_kt, Int32(STAGES))
                    for kt in cutlass.range(npre, unroll=1):
                        mbar_arrive_expect_tx(r_full0 + kt * 8, Int32(BYTES_A + BYTES_B))
                        tma_w2d(r_stA0 + kt * BYTES_A, tma_desc_addr(tma_rw), (kk0 + kt) * BKT, (bidx & 1) * 128,
                                r_full0 + kt * 8, pol0)
                elif bidx < n_rt + n_gu:
                    jg = bidx - n_rt
                    rest = jg >> 3
                    kk0 = (rest // ntt) * gu_kt
                    npre = sel_i32(gu_kt < STAGES, gu_kt, Int32(STAGES))
                    for kt in cutlass.range(npre, unroll=1):
                        mbar_arrive_expect_tx(r_full0 + kt * 8, Int32(BYTES_A + BYTES_B))
                        tma_w2d(r_stA0 + kt * BYTES_A, tma_desc_addr(tma_wgu), (kk0 + kt) * BKT, (jg & 7) * 64,
                                r_full0 + kt * 8, pol0)
                        tma_w2d(r_stA0 + kt * BYTES_A + BYTES_A // 2, tma_desc_addr(tma_wgu), (kk0 + kt) * BKT,
                                (jg & 7) * 64 + INTER, r_full0 + kt * 8, pol0)
        cute.arch.sync_threads()
        # programmatic dependent launch: the next kernel's CTAs may be scheduled now; everything below touches data of
        # the previous kernel (pre, this kernel's scratch), so every thread waits for the previous grid first
        if tidx == 0:
            cute.arch.griddepcontrol_launch_dependents()
        # (EARLY: the roles that read the previous grid's data -- the gathered rows -- wait themselves: the TMA warp
        # before its first non-RT item, the other ranks' tokens' workers before their quantization. ETMA: the TMA warp
        # waits in its loop -- after its first item's weight boxes -- and skips the TMEM-address barrier)
        utm = Int32(0)
        if cutlass.const_expr(ETMA):
            if warp_idx != TMA_WARP:
                if cutlass.const_expr(not EARLY):
                    cute.arch.griddepcontrol_wait()
                tmem.wait_for_alloc()
                utm = tmem_holding[0]
        else:
            if cutlass.const_expr(not EARLY):
                cute.arch.griddepcontrol_wait()
            tmem.wait_for_alloc()
            utm = tmem_holding[0]

        # the call's flag / logit set: epoch E (replica bidx % 32), set E & 1; the other set is zeroed for call E + 1
        ep = ld_relaxed_i32(gEp.iterator + (bidx % 32) * 32)
        par = ep & 1
        gF = cute.make_tensor(gFlagsAll.iterator + par * N_FLAGS, cute.make_layout((N_FLAGS,), stride=(1,)))
        gFN = cute.make_tensor(gFlagsAll.iterator + (1 - par) * N_FLAGS, cute.make_layout((N_FLAGS,), stride=(1,)))
        red_relaxed_add_i32_pred(gF.iterator + (F_START + 32 * warp_idx), Int32(1), sel_i32(lane == 0, Int32(1), Int32(0)))

        # ================================================================ workers: quantize + route token t
        if warp_idx >= WORK_WARP0:
            t = bidx + gdim * (warp_idx - WORK_WARP0)
            own = Boolean(False)
            t_loc = Int32(0)
            if cutlass.const_expr(EARLY):
                # own tokens first (t' < mrank: CTAs [0, own_ctas), EW_OWN per CTA: resident before the seam's row CTAs
                # exit), the other ranks' tokens over the remaining CTAs; t = the gathered row of t'
                wk = warp_idx - WORK_WARP0
                own_ctas = (mrank + (EW_OWN - 1)) // EW_OWN
                tq = Int32(-1)
                if bidx < own_ctas:
                    tq = sel_i32((wk < EW_OWN) & (bidx * EW_OWN + wk < mrank), bidx * EW_OWN + wk, Int32(-1))
                else:
                    tq = mrank + (bidx - own_ctas) + (gdim - own_ctas) * wk
                t = sel_i32((tq >= 0) & (tq < M), tq + prank * mrank, Int32(M))
                t = sel_i32(t >= M, t - M, t)
                t = sel_i32((tq >= 0) & (tq < M), t, Int32(M))
                own = (tq >= 0) & (tq < mrank)
                t_loc = tq
                if own:
                    # the seam's local copy of this rank's rows is complete (CNTX: its row CTAs' releases)
                    if lane == 0:
                        spin_geq_addr(cntx, mrank)
                    cute.arch.sync_warp()
                elif t < M:
                    cute.arch.griddepcontrol_wait()
            src_row = gPre.iterator + t * HID
            if cutlass.const_expr(EARLY):
                if own:
                    src_row = gXL.iterator + t_loc * HID
            if t < M:
                ikp("w_quant")
                act_scale_inv = gASI[0]
                # lane l: 64-element groups g = l + 32 i (i < 3) -> 32 code bytes at 32 g of the token's row, 4 scale
                # bytes at 4 g of its scale row
                for i in cutlass.range_constexpr(3):
                    g = lane + 32 * i
                    ws = []
                    for v in cutlass.range_constexpr(8):
                        ws.append(ld_v4_u32(src_row + (g * 64 + v * 8)))
                    qw = []
                    sfw = Uint32(0)
                    for b in cutlass.range_constexpr(4):
                        qword, sfb = quant16(ws[2 * b] + ws[2 * b + 1], act_scale_inv)
                        qw.append((qword & Uint64(0xFFFFFFFF)).to(Uint32))
                        qw.append((qword >> 32).to(Uint32))
                        sfw = sfw | (sfb << (8 * b))
                    xqp = cute.recast_ptr(gXQ.iterator + (t * XQ_ROW + g * 32), dtype=Uint32)
                    st_v4_u32(xqp, qw[0], qw[1], qw[2], qw[3])
                    st_v4_u32(xqp + 4, qw[4], qw[5], qw[6], qw[7])
                    st_u32(gXSF.iterator + (t * XSF_ROW + g * 4), sfw)
                # ---- route once every router item has landed its partial logits
                ikq()
                ee = Int32(0)
                wbits = Uint32(0)
                if (not EARLY) or own:
                    bw0 = ld_v4_u32(gBias.iterator + lane * 8)
                    bw1 = ld_v4_u32(gBias.iterator + (lane * 8 + 4))
                    ikp("w_wait_router")
                    if cutlass.const_expr(EARLY):
                        # this rank's RT items (own rows)
                        wait_sum(gF, F_RTSUB if RTSUB > 1 else F_ROUTER, RTSUB, n_rt, lane)
                    else:
                        # one poller per CTA (the aux warp: worker 0, present whenever any worker of the CTA has a token)
                        if warp_idx == AUX_WARP:
                            wait_sum(gF, F_RTSUB if RTSUB > 1 else F_ROUTER, RTSUB, n_rt, lane)
                            if lane == 0:
                                cute.arch.mbarrier_arrive(route_mbar)
                        else:
                            cute.arch.mbarrier_wait(route_mbar, 0)
                    ikq()
                    ikp("w_route")
                    ikp("w_rt_load")
                    # the K-chunk partials (plain stores of the RT items): every load in flight at once (chunks past
                    # n_kc re-load chunk 0 and are dropped), then summed in chunk order
                    n_kc = n_rt // (2 * ntt)
                    t_lg = t
                    if cutlass.const_expr(EARLY):
                        n_kc = n_rt // (2 * ((mrank + (TT - 1)) // TT))
                        t_lg = t_loc
                    pl = []
                    for kc in cutlass.range_constexpr(KC_EARLY if EARLY else KC_MAX):
                        okc = sel_i32(Int32(kc) < n_kc, Int32(1), Int32(0))     # chunks past n_kc: not loaded
                        pl.append(ld_v4_f32_cg_pred(gLog.iterator + (kc * LOGITS + t_lg * NE + lane * 8), okc) +
                                  ld_v4_f32_cg_pred(gLog.iterator + (kc * LOGITS + t_lg * NE + lane * 8 + 4), okc))
                    xs = list(pl[0])
                    for kc in cutlass.range_constexpr(1, KC_EARLY if EARLY else KC_MAX):
                        for v in cutlass.range_constexpr(8):
                            xs[v] = sel_f32(Int32(kc) < n_kc, xs[v] + pl[kc][v], xs[v])
                    bws = bw0 + bw1
                    sigs = []
                    scs = []
                    for v in cutlass.range_constexpr(8):
                        sg = rcp_ftz(Float32(1.0) + exp2_approx_ftz(-xs[v] * Float32(1.4426950408889634)))
                        sigs.append(sg)
                        scs.append(sg + bits_f32(bws[v]))
                    ikq()
                    ikp("w_rt_top8")
                    ee0, wv = top8_redux(lane, scs, sigs)
                    ee = ee0
                    wbits = f32_to_bf16_bits(wv)
                    ikq()
                    if cutlass.const_expr(EARLY):
                        # the decisions of this own token into every rank's slot DEC[t]: word k = expert << 16 |
                        # bf16 weight of winner k (lanes 0 / 1: words 0 .. 3 / 4 .. 7)
                        wd = Int32((Uint32(ee) << 16) | wbits)
                        dw = [cute.arch.shuffle_sync(wd, sel_i32(lane == 0, Int32(k), Int32(4 + k))) for k in range(4)]
                        if lane < 2:
                            mc_st_v4_i32(dec_mc + (t * Int32(32) + lane * Int32(16)).to(Int64), dw[0], dw[1], dw[2],
                                         dw[3])
                else:
                    # another rank's token: its decisions from DEC[t] (Lamport: every word -1 until written)
                    ikp("w_wait_dec")
                    da = dec_loc + (t * Int32(32) + (lane & 1) * Int32(16)).to(Int64)
                    q0, q1, q2, q3 = ld_v4_sys_i32(da)
                    pend = cute.arch.vote_ballot_sync((lane < 2) & (has_neg1x4(q0, q1, q2, q3) != Int32(0)))
                    while pend != Int32(0):
                        nanosleep(32)
                        q0, q1, q2, q3 = ld_v4_sys_i32(da)
                        pend = cute.arch.vote_ballot_sync((lane < 2) & (has_neg1x4(q0, q1, q2, q3) != Int32(0)))
                    srcl = (lane >> 2) & 1
                    r0 = cute.arch.shuffle_sync(q0, srcl)
                    r1 = cute.arch.shuffle_sync(q1, srcl)
                    r2 = cute.arch.shuffle_sync(q2, srcl)
                    r3 = cute.arch.shuffle_sync(q3, srcl)
                    k4 = lane & 3
                    wd = sel_i32(k4 == Int32(0), r0, sel_i32(k4 == Int32(1), r1, sel_i32(k4 == Int32(2), r2, r3)))
                    ee = (wd >> 16) & Int32(0xFF)
                    wbits = Uint32(wd) & Uint32(0xFFFF)
                    ikq()
                ikp("w_rt_atom")
                is_k = sel_i32(lane < TOPK, Int32(1), Int32(0))
                eg = sel_i32(lane < TOPK, ee, Int32(0))
                rank = atom_add_relaxed_pred(gF.iterator + (F_ECNT + eg), Int32(1), is_k)
                ent = Uint32(t) | (Uint32(lane) << 10) | (wbits << 16)
                st_u32_pred(cute.recast_ptr(gEL.iterator + (eg * MMAX + rank), dtype=Uint32), ent, is_k)
                if cutlass.const_expr(PF_ROUTE > 0):
                    # lanes < TOPK whose expert got its first token: the whole warp prefetches that expert's boxes
                    # (box b: tile b % 8, k-tile b // 8), one per lane and round
                    isnew = sel_i32((lane < TOPK) & (rank == Int32(0)), Int32(1), Int32(0))
                    d_a1 = tma_desc_addr(tma_a1)
                    sf1 = sfa1_ptr.toint()
                    for b in cutlass.range_constexpr(TOPK):
                        if cute.arch.shuffle_sync(isnew, b) != Int32(0):
                            eb = cute.arch.shuffle_sync(eg, b)
                            for q in cutlass.range_constexpr((8 * PF_ROUTE + 31) // 32):
                                box = lane + Int32(32 * q)
                                mtp = box & 7
                                ktp = box >> 3
                                k13, r13 = self.w13_kr(ktp, mtp)
                                tma_prefetch_w(d_a1, k13, r13, eb,
                                               Int64(sf1) + Int64(eb * E13S + mtp * (128 * (HID // 16)) + ktp * BYTES_SF),
                                               sel_i32(box < Int32(8 * PF_ROUTE), Int32(1), Int32(0)))
                ikq()
                ikp("w_rt_rel")
                cute.arch.sync_warp()
                if lane == 0:
                    red_release_add_i32(gF.iterator + routed_word(bidx), Int32(1))
                ikq()
                ikq()
            if cutlass.const_expr(NG > 1):
                if warp_idx >= EP_W0:
                    # ---- the early push: row-block group g (columns [g GW, (g + 1) GW), GW = RBG x 512) of every
                    #      gathered row, once all its tickets are done, bf16(fp16 acc) into slot [prank][row % mrank]
                    #      of owner row // mrank's receive buffer (the last group: the reduce-scatter after the kernel)
                    RBG: cutlass.Constexpr = N_RB // NG
                    GW: cutlass.Constexpr = RBG * 128 * T_TILES
                    cute.arch.mbarrier_wait(table_mbar, 0)
                    nu_ep = s_misc[0]
                    ew = (warp_idx - EP_W0) + 2 * bidx
                    for g in cutlass.range_constexpr(NG - 1):
                        # every lane acquires the group's ticket counts itself (its own loads ordered after them)
                        for rbi in cutlass.range_constexpr(RBG):
                            spin_geq(gF.iterator + (F_BLK + 32 * (g * RBG + rbi)), nu_ep, 256)
                        col0 = g * GW
                        for r in cutlass.range(ew, M, 2 * gdim, unroll=1):
                            o = r // mrank
                            mm = r - o * mrank
                            dst = rp3
                            if o == Int32(0):
                                dst = rp0
                            if o == Int32(1):
                                dst = rp1
                            if o == Int32(2):
                                dst = rp2
                            dst = dst + ((prank * Int32(R_ROWS) + mm) * Int32(HID) + Int32(col0)).to(Int64) * Int64(2)
                            src = Int64(acc_ptr.toint()) + (r * Int32(HID) + Int32(col0)).to(Int64) * Int64(2)
                            vs = []
                            for k in cutlass.range_constexpr(GW // 256):     # 16-byte chunks lane + 32 k of the row
                                vs.append(ld_v4_b32_cg_addr(src + ((lane + Int32(32 * k)) * Int32(16)).to(Int64)))
                            for k in cutlass.range_constexpr(GW // 256):
                                a0, a1, a2, a3 = vs[k]
                                st_v4_b32_addr(dst + ((lane + Int32(32 * k)) * Int32(16)).to(Int64),
                                               f16x2_to_bf16x2_nz(a0), f16x2_to_bf16x2_nz(a1),
                                               f16x2_to_bf16x2_nz(a2), f16x2_to_bf16x2_nz(a3))

        # ================================================================ gather warps: G1's B rows + scales
        if (warp_idx >= GW0) & (warp_idx < GW0 + NGW):
            # warp gw: B rows 16 q + 4 gw + lane // 8 (16-byte pieces lane % 8, 128B-swizzled K-major) and the scales
            # of row 32 gw + lane (4 x 4 bytes into the 128x4 layout), per k-tile, from the token-indexed rows;
            # arrives on the stage's bfull barrier when its cp.asyncs land. Follows every item to keep the stage
            # ring's index / phase (only G1 stages are touched).
            gw = warp_idx - GW0
            xq_base = xq_ptr.toint()
            xsf_base = xsf_ptr.toint()
            r_bfull = smem_u32(bfull_mbar)
            # GEMM2 helper epilogue: warp 7 + q' covers TMEM lane quadrant (warp % 4) like epilogue warp (warp % 4)
            wq = warp_idx % 4
            tl = gw * 32 + lane                          # 0 .. 127: row-table thread
            tq1 = utm + ((wq * 32) << 16)
            t_par1 = Int32(0)
            sd_ok = Int32(0)
            aslot = Int32(0)
            aph = Int32(0)
            nu = Int32(0)
            npr = Int32(0)
            table_known = Boolean(False)
            n_item = Int32(0)
            st_s = Int32(0)
            st_ph = Int32(0)
            running = Boolean(True)
            while running:
                islot = n_item & (RING - 1)
                iph = (n_item >> 2) & 1
                cute.arch.mbarrier_wait(itemf_mbar + islot, iph)
                kj = ring_kj[islot]                 # decoded by the TMA warp
                kind = kj >> 24
                j = kj & 0xFFFFFF
                n_item = n_item + 1
                if kind >= K_G1:                     # dynamic items (RT, GU are the static ones): the table is built
                    if not table_known:
                        cute.arch.mbarrier_wait(table_mbar, 0)
                        nu = s_misc[0]
                        npr = s_misc[2]
                        table_known = Boolean(True)
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(iteme_mbar + islot)      # ring slot read
                if kind == K_EXIT:
                    running = Boolean(False)
                elif kind == K_G1:
                    ikp("g_item")
                    pr = (j >> 3) & 1                   # two-tile item: B in the first of each k-step's 2 stages
                    uw = s_unit[j >> 4]
                    e = uw & 255
                    ch = (uw >> 8) & 15
                    n = uw >> 16
                    n16 = (n + 15) & ~15
                    ebase = e * MMAX + ch * NB
                    c8 = lane & 7
                    soff = []
                    doff = []
                    for q in cutlass.range_constexpr(8):
                        r = 16 * q + 4 * gw + (lane >> 3)
                        tk = ld_u32_cg(gEL.iterator + (ebase + sel_i32(r < n, r, n - 1))) & 1023
                        soff.append(Int64(xq_base) + Int64(tk * XQ_ROW + c8 * 16))
                        doff.append(r * 128 + ((c8 ^ (r & 7)) << 4))
                    r2 = 32 * gw + lane
                    tk2 = ld_u32_cg(gEL.iterator + (ebase + sel_i32(r2 < n, r2, n - 1))) & 1023
                    s2off = Int64(xsf_base) + Int64(tk2 * XSF_ROW)
                    d2off = (r2 & 31) * 16 + (r2 >> 5) * 4
                    nq = n16 >> 4
                    sf_on = 32 * gw < n16
                    for kt in cutlass.range(KT1, unroll=1):
                        cute.arch.mbarrier_wait(empty_mbar + st_s, st_ph ^ 1)
                        bst = r_stB + st_s * BYTES_B
                        for q in cutlass.range_constexpr(8):
                            if q < nq:
                                cp_async16(bst + doff[q], soff[q] + Int64(kt * 128))
                        if sf_on:
                            sfst = r_stSFB + st_s * BYTES_SF + d2off
                            for c in cutlass.range_constexpr(4):
                                cp_async4(sfst + c * 512, s2off + Int64(kt * 16 + c * 4))
                        cp_async_arrive_noinc(r_bfull + st_s * 8)
                        tot = st_s + 1 + pr                  # a two-tile item: the next stage holds tile 1's A only
                        wr = sel_i32(tot >= STAGES, Int32(1), Int32(0))
                        st_s = tot - wr * STAGES
                        st_ph = st_ph ^ wr
                    ikq()
                    for _s in cutlass.range(1 + pr, unroll=1):
                        aslot = aslot + 1                # the item's accumulator uses (group 0's)
                        if aslot == ACC_SLOTS:
                            aslot = Int32(0)
                            aph = aph ^ 1
                else:
                    if kind == K_T:
                        # ---- helper epilogue of the GEMM2 ticket: chunks [nq0, nq) of each tile (see group 0)
                        rb, u = ticket_ru(j, nu, NG)
                        uw = s_unit[u]
                        e = uw & 255
                        ch = (uw >> 8) & 15
                        n = uw >> 16
                        s2 = gS2[e]
                        tb = r_trow1 + t_par1 * (2 * NB * 4)
                        if cutlass.const_expr(SD_INIT and not ABL_NOSD):
                            if ((sd_ok >> rb) & 1) == 0:
                                if tl == 0:
                                    spin_geq(gF.iterator + (F_SD + 32 * rb), T_TILES * ntt, 64)
                                sd_ok = sd_ok | (Int32(1) << rb)
                        tok_r = Int32(0)
                        if tl < n:
                            ent = ld_u32_cg(gEL.iterator + (e * MMAX + ch * NB + tl))
                            tok_r = ent & 1023
                            st_shared_v2_i32(tb + tl * 8, tok_r * HID, ent & Int32(-65536))
                        t_par1 = t_par1 ^ 1
                        named_bar(HELP_BAR, 32 * NGW)
                        cq = lane >> 3
                        b0 = (cq & 1) != 0
                        b1 = (cq & 2) != 0
                        sel8 = sel_u32(b0, Uint32(0x3276), Uint32(0x5410))
                        nq = (n + 15) >> 4
                        nq0 = (nq + 1) >> 1
                        for i in cutlass.range(T_TILES, unroll=1):
                            hbase = (rb * T_TILES + i) * 128 + wq * 32 + (lane % 8) * 4
                            cute.arch.mbarrier_wait(accf_mbar + aslot, aph)
                            for q in cutlass.range(nq0, nq, unroll=1):
                                v16 = tmem_ld16(tq1 + aslot * ACC_COLS + q * 16)
                                if cutlass.const_expr(T4P):
                                    for g in cutlass.range_constexpr(4):
                                        # lane c = lane >> 3 holds column 4 d + c of tokens 4 g .. 4 g + 3 -> token 4 g + c, columns 4 d .. 4 d + 3
                                        if cutlass.const_expr(FM2T):
                                            m0, m1 = mul2_f32(v16[4 * g], v16[4 * g + 1], s2, s2)
                                            m2, m3 = mul2_f32(v16[4 * g + 2], v16[4 * g + 3], s2, s2)
                                            pp = pack_bf16x2(m0, m1)
                                            qq = pack_bf16x2(m2, m3)
                                        else:
                                            pp = pack_bf16x2(v16[4 * g] * s2, v16[4 * g + 1] * s2)
                                            qq = pack_bf16x2(v16[4 * g + 2] * s2, v16[4 * g + 3] * s2)
                                        rp = Uint32(cute.arch.shuffle_sync_bfly(Int32(pp), 8))
                                        rq = Uint32(cute.arch.shuffle_sync_bfly(Int32(qq), 8))
                                        aa = prmt_b32(pp, rp, sel8)       # even c: token 4 g (+ 0 | 2 for bb), columns (x, x + 1); odd c: token + 1
                                        bb = prmt_b32(qq, rq, sel8)
                                        got = Uint32(cute.arch.shuffle_sync_bfly(Int32(sel_u32(b1, aa, bb)), 16))
                                        r0 = sel_u32(b1, got, aa)         # columns 4 d, 4 d + 1 of token 4 g + c
                                        r1 = sel_u32(b1, bb, got)         # columns 4 d + 2, 4 d + 3
                                        r = q * 16 + 4 * g + cq
                                        okr = r < n
                                        roff, wbits = ld_shared_v2_i32(tb + sel_i32(okr, r, Int32(0)) * 8)
                                        wk = sel_f32(okr, bits_f32(Uint32(wbits)), Float32(0.0))
                                        (red_add_v2_f16x2_bf2 if FM2T else red_add_v2_f16x2_bf)(gAccH.iterator + (roff + hbase), r0, r1, wk)
                                for g in cutlass.range_constexpr(0 if T4P else 4):
                                    a = [bf16_round(v16[4 * g + cc] * s2) for cc in range(4)]
                                    for (i0, j0) in ((0, 1), (2, 3)):
                                        got = cute.arch.shuffle_sync_bfly(sel_f32(b0, a[i0], a[j0]), 8)
                                        a[i0], a[j0] = sel_f32(b0, got, a[i0]), sel_f32(b0, a[j0], got)
                                    for (i0, j0) in ((0, 2), (1, 3)):
                                        got = cute.arch.shuffle_sync_bfly(sel_f32(b1, a[i0], a[j0]), 16)
                                        a[i0], a[j0] = sel_f32(b1, got, a[i0]), sel_f32(b1, a[j0], got)
                                    r = q * 16 + 4 * g + cq
                                    okr = r < n
                                    roff, wbits = ld_shared_v2_i32(tb + sel_i32(okr, r, Int32(0)) * 8)
                                    wk = sel_f32(okr, bits_f32(Uint32(wbits)), Float32(0.0))
                                    (red_add_v2_f16x2 if ACC16 else red_add_v4_f32)((gAccH if ACC16 else gAcc).iterator + (roff + hbase), wk * a[0], wk * a[1], wk * a[2],
                                                   wk * a[3])
                            cute.arch.mbarrier_arrive(acct_mbar + aslot)
                            aslot = aslot + 1
                            if aslot == ACC_SLOTS:
                                aslot = Int32(0)
                                aph = aph ^ 1
                        if cutlass.const_expr(FIN_DIST):
                            # this group's rows: [16 nq0, n)
                            fin_contrib(tl, sel_i32((tl < n) & (tl >= 16 * nq0), Int32(1), Int32(0)), tok_r, rb,
                                        HELP_BAR, 32 * NGW, r_fl1, gCnt, gAcc, gOut)
                    elif kind == K_FIN:
                        if cutlass.const_expr(FIN_HELP):
                            # ---- the second half of the finalize item's 16-token batches (see the epilogue group)
                            rb = j // (FPR * nfp)
                            jr = j - rb * (FPR * nfp)
                            hh = jr // nfp
                            p = jr - hh * nfp
                            if tl == 0:
                                if cutlass.const_expr(not ABL_NOSD):
                                    spin_geq(gF.iterator + (F_SD + 32 * rb), T_TILES * ntt, 64)
                                spin_geq(gF.iterator + (F_BLK + 32 * rb), nu, 32)
                            named_bar(HELP_BAR, 32 * NGW)
                            nt = M - p * FIN_TOK
                            nt = sel_i32(nt > FIN_TOK, Int32(FIN_TOK), nt)
                            nb = (nt + 15) >> 4
                            fin_rows(tl, rb, hh, p, (nb + 1) >> 1, nb, nt, gAcc, gAccH, gOut)
                    elif kind == K_RT or kind == K_GU or kind == K_SD:
                        aslot = aslot + 1                # (group 0's accumulator use)
                        if aslot == ACC_SLOTS:
                            aslot = Int32(0)
                            aph = aph ^ 1
                    n_st = Int32(0)
                    if kind == K_RT:
                        n_st = rt_kt
                    elif kind == K_GU:
                        n_st = gu_kt
                    elif kind == K_SD:
                        n_st = Int32(SD_KT)
                    elif kind == K_T:
                        n_st = Int32(T_TILES * KT2)
                    tot = st_s + n_st
                    wraps = tot // STAGES
                    st_s = tot - wraps * STAGES
                    st_ph = st_ph ^ (wraps & 1)
                if cutlass.const_expr(NG > 1):
                    if running:
                        # this warp's part of the item is done (its GEMM2 reds issued): the aux warp's F_BLK / DONE1
                        # release after edone covers them (mbarrier arrive: release.cta, the red.release.gpu cumulative)
                        cute.arch.mbarrier_arrive(edone_mbar + islot)
            named_bar(END_BAR, EPI_THREADS + 32 * NGW)          # TMEM reads done before warp 0 deallocates

        # ================================================================ TMA / scheduler warp
        if warp_idx == TMA_WARP:
            dsc_a1 = tma_desc_addr(tma_a1)
            dsc_a2 = tma_desc_addr(tma_a2)
            dsc_rw = tma_desc_addr(tma_rw)
            dsc_wgu = tma_desc_addr(tma_wgu)
            dsc_wd = tma_desc_addr(tma_wd)
            dsc_pre = tma_desc_addr(tma_pre)
            dsc_act = tma_desc_addr(tma_act)
            dsc_xl = tma_desc_addr(tma_xl)
            if cutlass.const_expr(self.replay_phase):
                if layer_phase != 0:
                    dsc_pre = tma_desc_addr(tma_pre1)
                    dsc_xl = tma_desc_addr(tma_xl1)
            pol = make_policy_evict_first()
            # the PDL wait still to do before the first item that reads the previous grid's data (EARLY / ETMA)
            pdl_done = Boolean(not (EARLY or ETMA))
            sfa1_base = sfa1_ptr.toint()
            sfa2_base = sfa2_ptr.toint()
            xsf_base = xsf_ptr.toint()
            aq_base = aq_ptr.toint()
            aqsf_base = aqsf_ptr.toint()
            nu = Int32(0)
            npr = Int32(0)
            table_known = Boolean(False)
            act_known = Int32(0)              # bit tt: act of token tile tt acquired
            n_item = Int32(0)
            st_s = Int32(0)
            st_ph = Int32(0)
            nxt = Int32(0)
            running = Boolean(True)
            while running:
                idx = Int32(0)
                ikp("t_claim")
                if n_item == 0:
                    idx = bidx
                else:
                    idx = cute.arch.shuffle_sync(nxt, 0) + gdim
                ikq()
                nxt = atom_add_keep(gF.iterator + F_NEXT, Int32(1), sel_i32(lane == 0, Int32(1), Int32(0)), nxt)
                islot = n_item & (RING - 1)
                iph = (n_item >> 2) & 1
                n_item = n_item + 1
                if idx >= n_static:
                    if not table_known:
                        npass = Int32(1)
                        if cutlass.const_expr(TBL_WARM2):
                            rdone = sel_i32(sum_sub(gF, F_RSUB if RSUB > 1 else F_ROUTED, RSUB, lane) >= M,
                                            Int32(1), Int32(0))
                            npass = sel_i32(rdone != 0, Int32(1), Int32(2))
                        for tp in cutlass.range(npass, unroll=1):
                            real = tp == npass - 1
                            if real:
                                ikp("t_wait_routed")
                                wait_sum(gF, F_RSUB if RSUB > 1 else F_ROUTED, RSUB, M, lane)
                                ikq()
                            ikp("t_table")
                            # longest first: units of >= 64 tokens (their G1 / GEMM2 items take the longest) at
                            # [0, nbig), then the rest; each bucket in expert order. Packed scan: big | small << 16.
                            cnts = []
                            tot = Int32(0)
                            for i in cutlass.range_constexpr(8):
                                c = Int32(1)
                                if real:
                                    c = ld_u32_cg(gF.iterator + (F_ECNT + lane * 8 + i))
                                cnts.append(c)
                            for i in cutlass.range_constexpr(8):
                                c = cnts[i]
                                nch = (c + (NB - 1)) >> 7
                                last = c - (nch - 1) * NB
                                nbg = sel_i32(nch > 0, nch - 1 + sel_i32(last >= 64, Int32(1), Int32(0)), Int32(0))
                                tot = tot + (nbg | ((nch - nbg) << 16))
                            v = tot
                            for d in cutlass.range_constexpr(5):
                                o = cute.arch.shuffle_sync(v, sel_i32(lane >= (1 << d), lane - (1 << d), Int32(0)))
                                v = v + sel_i32(lane >= (1 << d), o, Int32(0))
                            vall = cute.arch.shuffle_sync(v, 31)
                            nbig = vall & 0xFFFF
                            pb = (v - tot) & 0xFFFF
                            ps = nbig + ((v - tot) >> 16)
                            for i in cutlass.range_constexpr(8):
                                c = cnts[i]
                                nch = (c + (NB - 1)) >> 7
                                for ch in cutlass.range(nch, unroll=1):
                                    nn = c - ch * NB
                                    nn = sel_i32(nn > NB, Int32(NB), nn)
                                    big = nn >= 64
                                    pos = sel_i32(big, pb, ps)
                                    s_unit[pos] = (lane * 8 + i) | (ch << 8) | (nn << 16)
                                    pb = pb + sel_i32(big, Int32(1), Int32(0))
                                    ps = ps + sel_i32(big, Int32(0), Int32(1))
                            if lane == 31:
                                s_misc[0] = nbig + (vall >> 16)
                                # pairs for as many big units as keep >= G1P_MIN G1 items (the first npr units)
                                npx = (8 * (nbig + (vall >> 16)) - G1P_MIN) >> 2
                                npx = sel_i32(npx > nbig, nbig, npx)
                                s_misc[2] = sel_i32(npx > 0, npx, Int32(0)) if cutlass.const_expr(G1P) else Int32(0)
                            cute.arch.sync_warp()
                            ikq()
                        nu = s_misc[0]
                        npr = s_misc[2]
                        table_known = Boolean(True)
                        if lane == 0:
                            cute.arch.mbarrier_arrive(table_mbar)
                kind, j = decode_item(idx, nu, npr, n_rt, n_gu, ntt, nfp, self.no_fin)
                if cutlass.const_expr(EARLY or ETMA):
                    # every item but the own-row RT items (EARLY) reads the previous grid's data or follows it in the
                    # queue; ETMA (ETMA_W): a router / shared gate-up first item waits inside, after its weight boxes
                    if not pdl_done:
                        nowait = Boolean(False)
                        if cutlass.const_expr(EARLY):
                            nowait = kind == K_RT
                        if cutlass.const_expr(ETMA and ETMA_W):
                            nowait = nowait | (kind == K_GU)
                            if cutlass.const_expr(not EARLY):
                                nowait = nowait | (kind == K_RT)
                        if not nowait:
                            cute.arch.griddepcontrol_wait()
                            pdl_done = Boolean(True)
                ikp("t_ring_wait")
                cute.arch.mbarrier_wait(iteme_mbar + islot, iph ^ 1)
                ikq()
                if lane == 0:
                    ring_kj[islot] = (kind << 24) | j
                    cute.arch.mbarrier_arrive(itemf_mbar + islot)
                ikp("t_item", kind)
                if kind == K_EXIT:
                    running = Boolean(False)
                elif kind == K_RT or kind == K_GU or kind == K_SD:
                    # ---- BF16 items: A = weight tile, B = 128-token tile (pre for RT / GU, act for SD)
                    n_kt = rt_kt
                    kk0 = Int32(0)
                    rowA = Int32(0)
                    tt = Int32(0)
                    descA = dsc_rw
                    descB = dsc_pre
                    if kind == K_RT:
                        rest = j >> 1
                        tt = rest % ntt
                        kk0 = (rest // ntt) * rt_kt
                        rowA = (j & 1) * 128
                        if cutlass.const_expr(EARLY):
                            # this rank's own rows (ceil(mrank / 128) token tiles) from the seam's local copy, once it
                            # is complete (ETMA: after the item's first weight boxes, below)
                            ntto = (mrank + (TT - 1)) // TT
                            tt = rest % ntto
                            kk0 = (rest // ntto) * rt_kt
                            descB = dsc_xl
                            if cutlass.const_expr(not (ETMA and ETMA_RT and ETMA_W)):
                                if lane == 0:
                                    spin_geq_addr(cntx, mrank)
                                cute.arch.sync_warp()
                                fence_proxy_async_global()
                    elif kind == K_GU:
                        n_kt = gu_kt
                        rest = j >> 3
                        tt = rest % ntt
                        kk0 = (rest // ntt) * gu_kt
                        rowA = (j & 7) * 64              # gate rows [64 p, +64); up rows 512 + the same
                        descA = dsc_wgu
                    else:
                        n_kt = Int32(SD_KT)
                        tt = j // N_HT
                        rowA = (j - tt * N_HT) * 128
                        descA = dsc_wd
                        descB = dsc_act
                        if ((act_known >> tt) & 1) == 0:
                            ikp("t_wait_act")
                            wait_flag(gF.iterator + (F_ACT + 32 * tt), Int32(8), lane)
                            ikq()
                            fence_proxy_async_global()
                            act_known = act_known | (Int32(1) << tt)
                    kt0 = Int32(0)
                    if cutlass.const_expr(ETMA):
                        pre_kind = (kind == K_RT) | (kind == K_GU)
                        if cutlass.const_expr(EARLY and not ETMA_RT):
                            pre_kind = kind == K_GU
                        if cutlass.const_expr(not ETMA_W):
                            pre_kind = Boolean(False)
                        if pre_kind:
                            npre = n_kt if n_kt < STAGES else Int32(STAGES)
                            sa = st_s
                            for kt in cutlass.range(npre, unroll=1):
                                cute.arch.mbarrier_wait(empty_mbar + sa, st_ph ^ 1)
                                kk = (kk0 + kt) * BKT
                                tma_a_expect(r_full + sa * 8, Int32(BYTES_A + BYTES_B), r_stA + sa * BYTES_A, descA,
                                             kk, rowA, pol)
                                if kind == K_GU:
                                    tma_w2d(r_stA + sa * BYTES_A + BYTES_A // 2, descA, kk, rowA + INTER,
                                            r_full + sa * 8, pol)
                                sa = sa + 1
                            if cutlass.const_expr(EARLY and ETMA_RT):
                                if kind == K_RT:
                                    if lane == 0:
                                        spin_geq_addr(cntx, mrank)
                                    cute.arch.sync_warp()
                                    fence_proxy_async_global()
                            if not pdl_done:
                                if cutlass.const_expr(EARLY):
                                    if kind == K_GU:
                                        cute.arch.griddepcontrol_wait()
                                        pdl_done = Boolean(True)
                                else:
                                    cute.arch.griddepcontrol_wait()
                                    pdl_done = Boolean(True)
                            for kt in cutlass.range(npre, unroll=1):
                                kk = (kk0 + kt) * BKT
                                tma_b2d(r_stB + st_s * BYTES_B, descB, kk, tt * TT, r_full + st_s * 8)
                                st_s = st_s + 1
                                if st_s == STAGES:
                                    st_s = Int32(0)
                                    st_ph = st_ph ^ 1
                            kt0 = npre
                    for kt in cutlass.range(kt0, n_kt, unroll=1):
                        cute.arch.mbarrier_wait(empty_mbar + st_s, st_ph ^ 1)
                        kk = (kk0 + kt) * BKT
                        if cutlass.const_expr(self.rt_pre):
                            if (n_item == 1) & (kt < npre):
                                # the weight half of this stage was issued before the PDL wait (same barrier)
                                tma_b2d_noarrive(r_stB + st_s * BYTES_B, descB, kk, tt * TT, r_full + st_s * 8)
                            else:
                                tma_bf16_stage(r_full + st_s * 8, Int32(BYTES_A + BYTES_B), r_stA + st_s * BYTES_A,
                                               descA, kk, rowA, r_stB + st_s * BYTES_B, descB, kk, tt * TT, pol)
                                if kind == K_GU:
                                    tma_w2d(r_stA + st_s * BYTES_A + BYTES_A // 2, descA, kk, rowA + INTER,
                                            r_full + st_s * 8, pol)
                        else:
                            tma_bf16_stage(r_full + st_s * 8, Int32(BYTES_A + BYTES_B), r_stA + st_s * BYTES_A, descA,
                                           kk, rowA, r_stB + st_s * BYTES_B, descB, kk, tt * TT, pol)
                            if kind == K_GU:
                                tma_w2d(r_stA + st_s * BYTES_A + BYTES_A // 2, descA, kk, rowA + INTER,
                                        r_full + st_s * 8, pol)
                        st_s = st_s + 1
                        if st_s == STAGES:
                            st_s = Int32(0)
                            st_ph = st_ph ^ 1
                elif kind == K_G1:
                    # ---- G1: unit u, W13 tile mt: the weight tile + scales (the gather warps fill B + SFB)
                    u = j >> 4
                    mt = j & 7
                    e = s_unit[u] & 255
                    srcSA = Int64(sfa1_base) + Int64(e * E13S + mt * (128 * (HID // 16)))
                    if ((j >> 3) & 1) == 0:
                        for kt in cutlass.range(KT1, unroll=1):
                            cute.arch.mbarrier_wait(empty_mbar + st_s, st_ph ^ 1)
                            k13, r13 = self.w13_kr(kt, mt)
                            tma_w_stage(r_full + st_s * 8, Int32(BYTES_A + BYTES_SF), r_stA + st_s * BYTES_A, dsc_a1,
                                        k13, r13, e, r_stSFA + st_s * BYTES_SF, srcSA + Int64(kt * BYTES_SF), pol)
                            st_s = st_s + 1
                            if st_s == STAGES:
                                st_s = Int32(0)
                                st_ph = st_ph ^ 1
                    else:
                        # two tiles per k-step: tile mt + ti's A + SFA in consecutive stages
                        for kt in cutlass.range(KT1, unroll=1):
                            for ti in cutlass.range_constexpr(2):
                                cute.arch.mbarrier_wait(empty_mbar + st_s, st_ph ^ 1)
                                k13, r13 = self.w13_kr(kt, mt + ti)
                                tma_w_stage(r_full + st_s * 8, Int32(BYTES_A + BYTES_SF), r_stA + st_s * BYTES_A,
                                            dsc_a1, k13, r13, e, r_stSFA + st_s * BYTES_SF,
                                            srcSA + Int64(ti * (128 * (HID // 16)) + kt * BYTES_SF), pol)
                                st_s = st_s + 1
                                if st_s == STAGES:
                                    st_s = Int32(0)
                                    st_ph = st_ph ^ 1
                elif kind == K_T:
                    # ---- GEMM2 ticket: row block rb (row-block major), unit u: 4 W2 tiles x 2 k-tiles
                    rb, u = ticket_ru(j, nu, NG)
                    uw = s_unit[u]
                    e = uw & 255
                    n = uw >> 16
                    n8 = (n + 7) & ~7
                    # the unit's DONE1 count, loaded now (relaxed); the first stage's W2 tile is issued before it is
                    # checked (its arrive covers the activation bytes issued after the check)
                    d1 = ld_relaxed_i32(gF.iterator + (F_DONE1 + u))
                    tx = Int32(BYTES_A + 2 * BYTES_SF) + n8 * 128
                    if cutlass.const_expr(ABL_T >= 3 and ABL_T != 6):
                        tx = Int32(BYTES_A + 2 * BYTES_SF)          # timing-only: no B loads (3), no epilogue body (4)
                    if cutlass.const_expr(ABL_T == 7):
                        tx = Int32(BYTES_A + BYTES_SF)              # ... and no SFB loads (7)
                    srcSA0 = Int64(sfa2_base) + Int64(e * E2S)
                    srcSB0 = Int64(aqsf_base) + Int64(u * AQSF_UNIT)
                    srcB0 = Int64(aq_base) + Int64(u * AQ_UNIT)
                    s0 = st_s
                    cute.arch.mbarrier_wait(empty_mbar + st_s, st_ph ^ 1)
                    tma_w_stage(r_full + st_s * 8, tx, r_stA + st_s * BYTES_A, dsc_a2, Int32(0), rb * T_TILES * 128,
                                e, r_stSFA + st_s * BYTES_SF, srcSA0 + Int64(rb * T_TILES * 4096), pol)
                    ikp("t_wait_done1")
                    if cutlass.const_expr(ABL_T != 6 and ABL_Q != 1):
                        if lane == 0:
                            while d1 < G1_TILES:
                                nanosleep(64)
                                d1 = ld_relaxed_i32(gF.iterator + (F_DONE1 + u))
                            fence_acquire_gpu()
                        cute.arch.sync_warp()
                        fence_proxy_async_global()
                    ikq()
                    if cutlass.const_expr(ABL_T != 7):
                        bulk_g2s(r_stSFB + s0 * BYTES_SF, srcSB0, Int32(BYTES_SF), r_full + s0 * 8)
                    if cutlass.const_expr(ABL_T < 3 or ABL_T == 6):
                        bulk_g2s(r_stB + s0 * BYTES_B, srcB0, n8 * 128, r_full + s0 * 8)
                    st_s = st_s + 1
                    if st_s == STAGES:
                        st_s = Int32(0)
                        st_ph = st_ph ^ 1
                    for ik in cutlass.range(1, T_TILES * KT2, unroll=1):
                        i = ik >> 1
                        kk = ik & 1
                        tile = rb * T_TILES + i
                        cute.arch.mbarrier_wait(empty_mbar + st_s, st_ph ^ 1)
                        if cutlass.const_expr(ABL_T == 5):
                            # timing-only: the same bytes from W13 boxes (rows 3 KB apart): W2-pattern test
                            tma_fp4_stage(r_full + st_s * 8, tx, r_stA + st_s * BYTES_A, dsc_a1,
                                          (((rb * T_TILES + i) * 2 + kk) % 24) * 256, (((rb * T_TILES + i) * 2 + kk) // 24) * 128,
                                          e, r_stSFA + st_s * BYTES_SF, srcSA0 + Int64(tile * 4096 + kk * BYTES_SF),
                                          r_stSFB + st_s * BYTES_SF, srcSB0 + Int64(kk * BYTES_SF), pol)
                        elif cutlass.const_expr(ABL_T == 7):
                            tma_w_stage(r_full + st_s * 8, Int32(BYTES_A + BYTES_SF), r_stA + st_s * BYTES_A, dsc_a2,
                                        kk * 256, tile * 128, e, r_stSFA + st_s * BYTES_SF,
                                        srcSA0 + Int64(tile * 4096 + kk * BYTES_SF), pol)
                        elif cutlass.const_expr(ABL_T >= 3 and ABL_T != 6):
                            tma_fp4_stage(r_full + st_s * 8, tx, r_stA + st_s * BYTES_A, dsc_a2, kk * 256, tile * 128,
                                          e, r_stSFA + st_s * BYTES_SF, srcSA0 + Int64(tile * 4096 + kk * BYTES_SF),
                                          r_stSFB + st_s * BYTES_SF, srcSB0 + Int64(kk * BYTES_SF), pol)
                        else:
                            tma_fp4_stage_b(r_full + st_s * 8, tx, r_stA + st_s * BYTES_A, dsc_a2, kk * 256,
                                            tile * 128, e, r_stSFA + st_s * BYTES_SF,
                                            srcSA0 + Int64(tile * 4096 + kk * BYTES_SF), r_stSFB + st_s * BYTES_SF,
                                            srcSB0 + Int64(kk * BYTES_SF), r_stB + st_s * BYTES_B,
                                            srcB0 + Int64(kk * (128 * 128)), n8 * 128, pol)
                        st_s = st_s + 1
                        if st_s == STAGES:
                            st_s = Int32(0)
                            st_ph = st_ph ^ 1
                ikq()

        # ================================================================ MMA warp
        if warp_idx == MMA_WARP:
            ua_lo = r_stA >> 4
            ub_lo = r_stB >> 4
            usa_lo = r_stSFA >> 4
            usb_lo = r_stSFB >> 4
            nu = Int32(0)
            npr = Int32(0)
            table_known = Boolean(False)
            n_item = Int32(0)
            st_s = Int32(0)
            st_ph = Int32(0)
            aslot = Int32(0)
            aph = Int32(0)
            kc4 = Int32(0)
            b_ph = Int32(0)                 # bit s: parity of stage s's next bfull phase (G1 uses only)
            s_used = Int32(0)               # per accumulator slot: used before / last use a GEMM2 tile (released on
            s_wast = Int32(0)               # acct) / parity of the next acce phase / of the next acct phase
            s_pe = Int32(0)
            s_pt = Int32(0)
            running = Boolean(True)
            idesc_b = Int32(IDESC_BF16 | ((self.activation_columns >> 3) << 17))
            while running:
                islot = n_item & (RING - 1)
                iph = (n_item >> 2) & 1
                cute.arch.mbarrier_wait(itemf_mbar + islot, iph)
                kj = ring_kj[islot]                 # decoded by the TMA warp
                kind = kj >> 24
                j = kj & 0xFFFFFF
                n_item = n_item + 1
                if kind >= K_G1:                     # dynamic items (RT, GU are the static ones): the table is built
                    if not table_known:
                        cute.arch.mbarrier_wait(table_mbar, 0)
                        nu = s_misc[0]
                        npr = s_misc[2]
                        table_known = Boolean(True)
                ikp("m_item", kind)
                if kind == K_EXIT:
                    running = Boolean(False)
                elif kind == K_RT or kind == K_GU or kind == K_SD:
                    n_kt = rt_kt
                    if kind == K_GU:
                        n_kt = gu_kt
                    elif kind == K_SD:
                        n_kt = Int32(SD_KT)
                    ikp("m_acc_wait")
                    # the slot's previous use was released on acce (128 arrivals) or, a GEMM2 tile, on acct (256)
                    sb = Int32(1) << aslot
                    if (s_used & sb) != 0:
                        if (s_wast & sb) != 0:
                            cute.arch.mbarrier_wait(acct_mbar + aslot, (s_pt >> aslot) & 1)
                            s_pt = s_pt ^ sb
                        else:
                            cute.arch.mbarrier_wait(acce_mbar + aslot, (s_pe >> aslot) & 1)
                            s_pe = s_pe ^ sb
                    s_used = s_used | sb
                    s_wast = s_wast & ~sb
                    ikq()
                    for kt in cutlass.range(n_kt, unroll=1):
                        if kt == 0:
                            ikp("m_full0_wait")
                        cute.arch.mbarrier_wait(full_mbar + st_s, st_ph)
                        if kt == 0:
                            ikq()
                        umma_bf16_stage(utm + aslot * ACC_COLS, ua_lo + st_s * (BYTES_A // 16),
                                        ub_lo + st_s * (BYTES_B // 16), kt, idesc_b, r_empty + st_s * 8)
                        st_s = st_s + 1
                        if st_s == STAGES:
                            st_s = Int32(0)
                            st_ph = st_ph ^ 1
                    umma_commit(r_accf + aslot * 8)
                    aslot = aslot + 1
                    if aslot == ACC_SLOTS:
                        aslot = Int32(0)
                        aph = aph ^ 1
                elif (kind == K_G1) & (((j >> 3) & 1) != 0):
                    # ---- two-tile G1 item: per k-step stage s0 holds tile 0's A + SFA and the shared B + SFB, stage
                    #      s0 + 1 tile 1's A + SFA; both accumulators (consecutive slots) take the k-step's MMAs
                    u = j >> 4
                    n = s_unit[u] >> 16
                    idesc = Int32(IDESC_FP4) | (((n + 15) >> 4) << 18)
                    a0 = aslot
                    ikp("m_slot_wait", kind)
                    for ti in cutlass.range_constexpr(2):
                        sb = Int32(1) << aslot
                        if (s_used & sb) != 0:
                            if (s_wast & sb) != 0:
                                cute.arch.mbarrier_wait(acct_mbar + aslot, (s_pt >> aslot) & 1)
                                s_pt = s_pt ^ sb
                            else:
                                cute.arch.mbarrier_wait(acce_mbar + aslot, (s_pe >> aslot) & 1)
                                s_pe = s_pe ^ sb
                        s_used = s_used | sb
                        s_wast = s_wast & ~sb
                        aslot = aslot + 1
                        if aslot == ACC_SLOTS:
                            aslot = Int32(0)
                            aph = aph ^ 1
                    ikq()
                    a1 = sel_i32(a0 + 1 == ACC_SLOTS, Int32(0), a0 + 1)
                    for kt in cutlass.range(KT1, unroll=1):
                        ikp("m_data_wait", kind)
                        cute.arch.mbarrier_wait(full_mbar + st_s, st_ph)
                        ikq()
                        cute.arch.mbarrier_wait(bfull_mbar + st_s, (b_ph >> st_s) & 1)
                        b_ph = b_ph ^ (Int32(1) << st_s)
                        fence_proxy_async_smem()
                        s0 = st_s
                        st_s = st_s + 1
                        if st_s == STAGES:
                            st_s = Int32(0)
                            st_ph = st_ph ^ 1
                        q = kc4 & (SF_SLOTS - 1)
                        umma_fp4_stage_nc(utm + a0 * ACC_COLS, ua_lo + s0 * (BYTES_A // 16),
                                          ub_lo + s0 * (BYTES_B // 16), usa_lo + s0 * (BYTES_SF // 16),
                                          usb_lo + s0 * (BYTES_SF // 16), utm + (SF_BASE + 32 * q),
                                          utm + (SF_BASE + 32 * q + 16), kt, idesc)
                        cute.arch.mbarrier_wait(full_mbar + st_s, st_ph)
                        q1 = (kc4 + 1) & (SF_SLOTS - 1)
                        umma_fp4_stage(utm + a1 * ACC_COLS, ua_lo + st_s * (BYTES_A // 16), ub_lo + s0 * (BYTES_B // 16),
                                       usa_lo + st_s * (BYTES_SF // 16), usb_lo + s0 * (BYTES_SF // 16),
                                       utm + (SF_BASE + 32 * q1), utm + (SF_BASE + 32 * q1 + 16), kt, idesc,
                                       r_empty + st_s * 8)
                        umma_commit(r_empty + s0 * 8)
                        kc4 = kc4 + 2
                        st_s = st_s + 1
                        if st_s == STAGES:
                            st_s = Int32(0)
                            st_ph = st_ph ^ 1
                    umma_commit(r_accf + a0 * 8)
                    umma_commit(r_accf + a1 * 8)
                elif kind == K_G1 or kind == K_T:
                    u = j >> 4
                    n_tiles = Int32(1)
                    n_k = Int32(KT1)
                    if kind == K_T:
                        rb, u = ticket_ru(j, nu, NG)
                        n_tiles = Int32(T_TILES)
                        n_k = Int32(KT2)
                    n = s_unit[u] >> 16
                    idesc = Int32(IDESC_FP4) | (((n + 15) >> 4) << 18)      # N = n rounded up to 16: (N >> 3) << 17
                    for ti in cutlass.range(n_tiles, unroll=1):
                        sb = Int32(1) << aslot
                        ikp("m_slot_wait", kind)
                        if (s_used & sb) != 0:
                            if (s_wast & sb) != 0:
                                cute.arch.mbarrier_wait(acct_mbar + aslot, (s_pt >> aslot) & 1)
                                s_pt = s_pt ^ sb
                            else:
                                cute.arch.mbarrier_wait(acce_mbar + aslot, (s_pe >> aslot) & 1)
                                s_pe = s_pe ^ sb
                        ikq()
                        s_used = s_used | sb
                        s_wast = sel_i32(kind == K_T, s_wast | sb, s_wast & ~sb)
                        for kt in cutlass.range(n_k, unroll=1):
                            ikp("m_data_wait", kind)
                            cute.arch.mbarrier_wait(full_mbar + st_s, st_ph)
                            ikq()
                            if kind == K_G1:
                                # B + SFB by the gather warps (cp.async: generic proxy) -> fence before the MMA reads
                                cute.arch.mbarrier_wait(bfull_mbar + st_s, (b_ph >> st_s) & 1)
                                b_ph = b_ph ^ (Int32(1) << st_s)
                                fence_proxy_async_smem()
                            q = kc4 & (SF_SLOTS - 1)
                            umma_fp4_stage(utm + aslot * ACC_COLS, ua_lo + st_s * (BYTES_A // 16),
                                           ub_lo + st_s * (BYTES_B // 16), usa_lo + st_s * (BYTES_SF // 16),
                                           usb_lo + st_s * (BYTES_SF // 16), utm + (SF_BASE + 32 * q),
                                           utm + (SF_BASE + 32 * q + 16), kt, idesc, r_empty + st_s * 8)
                            kc4 = kc4 + 1
                            st_s = st_s + 1
                            if st_s == STAGES:
                                st_s = Int32(0)
                                st_ph = st_ph ^ 1
                        umma_commit(r_accf + aslot * 8)
                        aslot = aslot + 1
                        if aslot == ACC_SLOTS:
                            aslot = Int32(0)
                            aph = aph ^ 1
                ikq()
                if running:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(iteme_mbar + islot)

        # ================================================================ aux warp: flags + resets
        if warp_idx == AUX_WARP:
            # ---- the other flag set for the next call (CTA 0)
            if bidx == 0:
                gfz = cute.recast_ptr(gFN.iterator, dtype=Uint32)
                for i in cutlass.range_constexpr(N_FLAGS // 128):
                    st_v4_u32(gfz + (i * 128 + lane * 4), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            cute.arch.sync_warp()
            nu = Int32(0)
            npr = Int32(0)
            table_known = Boolean(False)
            n_item = Int32(0)
            running = Boolean(True)
            while running:
                islot = n_item & (RING - 1)
                iph = (n_item >> 2) & 1
                cute.arch.mbarrier_wait(itemf_mbar + islot, iph)
                kj = ring_kj[islot]                 # decoded by the TMA warp
                kind = kj >> 24
                j = kj & 0xFFFFFF
                n_item = n_item + 1
                if kind >= K_G1:                     # dynamic items (RT, GU are the static ones): the table is built
                    if not table_known:
                        cute.arch.mbarrier_wait(table_mbar, 0)
                        nu = s_misc[0]
                        npr = s_misc[2]
                        table_known = Boolean(True)
                if kind == K_EXIT:
                    running = Boolean(False)
                else:
                    cute.arch.mbarrier_wait(edone_mbar + islot, iph)
                    if lane == 0:
                        if kind == K_G1:
                            red_release_add_i32(gF.iterator + (F_DONE1 + (j >> 4)), 1 + ((j >> 3) & 1))
                        elif kind == K_T:
                            red_release_add_i32(gF.iterator + (F_BLK + 32 * ticket_ru(j, nu, NG)[0]), Int32(1))
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(iteme_mbar + islot)
            # the call epoch advances once every warp of every CTA has read it
            if bidx == 0:
                if lane < NWARPS:
                    spin_geq(gF.iterator + (F_START + 32 * lane), gdim, 128)
                cute.arch.sync_warp()
                ep_new = cute.arch.shuffle_sync(ld_relaxed_i32(gEp.iterator), 0) + 1
                st_relaxed_u32(gEp.iterator + lane * 32, Uint32(ep_new))
                cute.arch.sync_warp()

        # ================================================================ epilogue warps
        if warp_idx < NUM_EPI_WARPS:
            row = tidx                                  # this thread's TMEM lane = accumulator row
            tq = utm + ((warp_idx * 32) << 16)          # this warp's lane quadrant
            nu = Int32(0)
            npr = Int32(0)
            table_known = Boolean(False)
            n_item = Int32(0)
            aslot = Int32(0)
            aph = Int32(0)
            t_par = Int32(0)
            sd_ok = Int32(0)                            # SD_INIT: row blocks whose SD flag this group acquired
            running = Boolean(True)
            while running:
                islot = n_item & (RING - 1)
                iph = (n_item >> 2) & 1
                cute.arch.mbarrier_wait(itemf_mbar + islot, iph)
                kj = ring_kj[islot]                 # decoded by the TMA warp
                kind = kj >> 24
                j = kj & 0xFFFFFF
                n_item = n_item + 1
                if kind >= K_G1:                     # dynamic items (RT, GU are the static ones): the table is built
                    if not table_known:
                        for i in cutlass.range_constexpr(2):
                            k = tidx + i * EPI_THREADS
                            s_scale[k] = gS1[k]
                            s_scale[NE + k] = gS1g[k]
                            s_scale[2 * NE + k] = gS2[k]
                        cute.arch.mbarrier_wait(table_mbar, 0)
                        named_bar(EPI_BAR, EPI_THREADS)
                        nu = s_misc[0]
                        npr = s_misc[2]
                        table_known = Boolean(True)
                ikp("e_item", kind)
                if kind == K_EXIT:
                    running = Boolean(False)
                elif kind == K_RT or kind == K_GU or kind == K_SD:
                    tt = Int32(0)
                    if kind == K_RT:
                        tt = (j >> 1) % ntt
                        if cutlass.const_expr(EARLY):
                            tt = (j >> 1) % ((mrank + (TT - 1)) // TT)
                    elif kind == K_GU:
                        tt = (j >> 3) % ntt
                    else:
                        tt = j // N_HT
                    t0 = tt * TT
                    ntok = M - t0
                    if cutlass.const_expr(EARLY):
                        if kind == K_RT:
                            ntok = mrank - t0
                    ntok = sel_i32(ntok > TT, Int32(TT), ntok)
                    ikp("e_acc_wait")
                    cute.arch.mbarrier_wait(accf_mbar + aslot, aph)
                    ikq()
                    # one branch-free loop per kind (the dispatch, the address math and any predicate inside the
                    # 16-column body made ptxas wrap every store in a reconvergence region: ~2 us per chunk); columns
                    # of tokens >= M are zeros (TMA zero-fills the B rows past M) and land in the padded scratch rows
                    nq = (ntok + 15) >> 4
                    ikp("e_bf_store")
                    if kind == K_RT:
                        kc_rt = (j >> 1) // ntt
                        if cutlass.const_expr(EARLY):
                            kc_rt = (j >> 1) // ((mrank + (TT - 1)) // TT)
                        pb = gLog.iterator + (kc_rt * LOGITS + t0 * NE + (j & 1) * 128 + row)
                        for q in cutlass.range(nq, unroll=1):
                            v16 = tmem_ld16(tq + aslot * ACC_COLS + q * 16)
                            pq = pb + q * (16 * NE)
                            for c in cutlass.range_constexpr(16):
                                st_f32(pq + c * NE, v16[c])
                    elif kind == K_GU:
                        # rows 0-63: gate of intermediate columns 64 p + r, rows 64-127: up of the same columns.
                        # Per 16 tokens: the up rows hand bf16(up) of tokens 0-7 to the gate rows, the gate rows hand
                        # bf16(gate) of tokens 8-15 to the up rows (smem), then each row computes 8 tokens of
                        # act = bf16(silu(g) * u) -- SGLang's silu_and_mul on SM100: g / (1 + expf(-g)) * u
                        p = j & 7
                        cr = row & 63
                        is_up = row >= 64
                        ccol = p * 64 + cr
                        for q in cutlass.range(nq, unroll=1):
                            v16 = tmem_ld16(tq + aslot * ACC_COLS + q * 16)
                            vb = [bf16_round(v16[c]) for c in range(16)]
                            for c in cutlass.range_constexpr(8):
                                # up rows: tokens 0-7 -> X; gate rows: tokens 8-15 -> Y
                                st_shared_i32(sel_i32(is_up, r_gx, r_gy) + (cr * 8 + c) * 4,
                                              Int32(f32_bits_(sel_f32(is_up, vb[c], vb[8 + c]))))
                            named_bar(EPI_BAR, EPI_THREADS)
                            for c in cutlass.range_constexpr(8):
                                other = bits_f32(Uint32(ld_shared_i32(sel_i32(is_up, r_gy, r_gx) + (cr * 8 + c) * 4)))
                                g = sel_f32(is_up, other, vb[c])
                                uu = sel_f32(is_up, vb[8 + c], other)
                                av = g / (Float32(1.0) + cmath.exp(-g)) * uu
                                t = t0 + q * 16 + sel_i32(is_up, Int32(8 + c), Int32(c))
                                st_u16(gAct.iterator + (t * INTER + ccol), f32_to_bf16_bits(av))
                            named_bar(EPI_BAR, EPI_THREADS)
                    else:
                        pb = gAcc.iterator + (t0 * HID + (j - tt * N_HT) * 128 + row)
                        pbh = gAccH.iterator + (t0 * HID + (j - tt * N_HT) * 128 + row)
                        for q in cutlass.range(nq, unroll=1):
                            v16 = tmem_ld16(tq + aslot * ACC_COLS + q * 16)
                            pq = pb + q * (16 * HID)
                            for c in cutlass.range_constexpr(16):
                                if cutlass.const_expr(SD_INIT and ACC16):
                                    st_f16(pbh + (q * 16 + c) * HID, bf16_round(v16[c]))
                                elif cutlass.const_expr(SD_INIT):
                                    st_f32(pq + c * HID, bf16_round(v16[c]))
                                else:
                                    red_add_f32(pq + c * HID, bf16_round(v16[c]))
                    cute.arch.mbarrier_arrive(acce_mbar + aslot)
                    ikq()
                    aslot = aslot + 1
                    if aslot == ACC_SLOTS:
                        aslot = Int32(0)
                        aph = aph ^ 1
                    ikp("e_bf_rel")
                    named_bar(EPI_BAR, EPI_THREADS)
                    if kind == K_RT:
                        if tidx == 0:
                            red_release_add_i32(gF.iterator + (F_RTSUB + 32 * (j % RTSUB) if RTSUB > 1 else F_ROUTER),
                                                Int32(1))
                    elif kind == K_SD:
                        if cutlass.const_expr(FIN_DIST):
                            fin_contrib(tidx, sel_i32(tidx < ntok, Int32(1), Int32(0)), t0 + tidx,
                                        (j - tt * N_HT) // T_TILES, EPI_BAR, EPI_THREADS, r_fl0, gCnt, gAcc, gOut)
                        else:
                            if tidx == 0:
                                red_release_add_i32(gF.iterator + (F_SD + 32 * ((j - tt * N_HT) // T_TILES)),
                                                    Int32(1))
                    else:
                        # GU: this item's act block (64 columns x the token tile) is stored: count it
                        if tidx == 0:
                            red_release_add_i32(gF.iterator + (F_ACT + 32 * tt), Int32(1))
                    ikq()
                elif kind == K_G1:
                    # ---- SwiGLU of the unit's tokens (column r = row r of the unit) + dynamic NVFP4 requant ->
                    #      8 code bytes + 1 scale of 16-block kb = 4 mt + warp per token, into the GEMM2 operand image
                    #      (a two-tile item: tiles mt0, mt0 + 1 in consecutive accumulator slots)
                    u = j >> 4
                    mt0 = j & 7
                    for ti in cutlass.range(1 + ((j >> 3) & 1), unroll=1):
                        mt = mt0 + ti
                        uw = s_unit[u]
                        e = uw & 255
                        n = uw >> 16
                        s_up = s_scale[e]                   # output1_scale_scalar: TRT's scaleC
                        s_gate = s_scale[NE + e]            # output1_scale_gate_scalar: TRT's scaleGate
                        c_sg = s_gate * Float32(1.4426950408889634)
                        kb = mt * 4 + warp_idx
                        inner = 8 * (warp_idx & 1) + lane
                        inner7 = 8 * (warp_idx & 1) + (lane & 7)
                        chk = 2 * (mt & 3) + (warp_idx >> 1)
                        aqb = u * AQ_UNIT + (mt >> 2) * (128 * 128)
                        sfb = u * AQSF_UNIT + mt * 512 + warp_idx
                        ikp("e_acc_wait")
                        cute.arch.mbarrier_wait(accf_mbar + aslot, aph)
                        ikq()
                        hi8 = (lane & 8) != 0                     # G1H: this lane's token half (gate lanes: 8-15)
                        if cutlass.const_expr(G1AD):
                            # code byte of token r at aqb + r 128 + ((chk ^ (r & 7)) << 4) + inner7; with r = r0 + c
                            # (r0 = 16 q + 8 hi8: a multiple of 8) that is (P ^ (c << 4)) + 128 c for P = aqb + r0 128
                            # + inner7 + (chk << 4) (the buffer is 512-B aligned: bits 4-6 of P are chk); its scale at
                            # S + 16 c, S = sfb + (r0 & 31) 16 + (r0 >> 5) 4; valid while c < n - r0 (and the lane stores)
                            l_code = lane < 16
                            l_sf = (lane & 23) == 0
                        for q in cutlass.range((n + 15) >> 4, unroll=1):
                            v16 = tmem_ld16(tq + aslot * ACC_COLS + q * 16)
                            if cutlass.const_expr(G1AD):
                                r0 = q * 16 + sel_i32(hi8, Int32(8), Int32(0))
                                pq = gAQ.iterator + (aqb + r0 * 128 + inner7 + (chk << 4))
                                sq = gAQSF.iterator + (sfb + (r0 & 31) * 16 + (r0 >> 5) * 4)
                                lim_c = sel_i32(l_code, n - r0, Int32(0))
                                lim_s = sel_i32(l_sf, n - r0, Int32(0))
                            for c in cutlass.range_constexpr(8 if G1H else 16):
                                if cutlass.const_expr(G1H):
                                    # up lane l <-> gate lane l ^ 8: the up lane computes token c, the gate lane
                                    # token 8 + c, both for the up lane's column
                                    got = cute.arch.shuffle_sync_bfly(sel_f32(hi8, v16[c], v16[8 + c]), 8)
                                    x0 = sel_f32(hi8, got, v16[c])           # up value
                                    x1 = sel_f32(hi8, v16[8 + c], got)       # gate value
                                    r = q * 16 + c + sel_i32(hi8, Int32(8), Int32(0))
                                else:
                                    r = q * 16 + c
                                ok = r < n
                                # TRT-LLM's gated epilogue, operation for operation (its SwiGlu cubins' SASS):
                                #   sigma = rcp(1 + ex2(-(x1 * (sg * log2e)))), v = (x0 * sg) * (x1 * sigma),
                                #   sf = e4m3(max |v * sC| * 0.16666667), q = e2m1((v * rcp(sf)) * sC)
                                if cutlass.const_expr(not G1H):
                                    x0 = v16[c]                               # up (linear) row
                                    x1 = cute.arch.shuffle_sync_down(x0, 8)   # gate row (lane + 8)
                                sig = rcp_ftz(Float32(1.0) + exp2_approx_ftz(-(x1 * c_sg)))
                                vv = (x0 * s_gate) * (x1 * sig)
                                am = cmath.absf(vv * s_up)
                                am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 1))
                                am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 2))
                                am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 4))
                                am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 16))
                                if cutlass.const_expr(G1AD):
                                    sfbits, sf_f = e4m3_and_f32(am * Float32(0.16666667163372039795))
                                    rs = sel_f32(sf_f != Float32(0.0), rcp_ftz(sf_f), Float32(0.0))
                                    xq = (vv * rs) * s_up
                                    byte = cvt_e2m1x2(xq, cute.arch.shuffle_sync_down(xq, 16))
                                    st_u8_xor_lt(pq, byte, c, lim_c)
                                    st_u8_off_lt(sq, sfbits, c, 16 * c, lim_s)
                                else:
                                    sfbits = cvt_e4m3_bits(am * Float32(0.16666667163372039795))
                                    sf_f = e4m3_bits_to_f32(sfbits)
                                    rs = sel_f32(sf_f != Float32(0.0), rcp_ftz(sf_f), Float32(0.0))
                                    qn = cvt_e2m1x2((vv * rs) * s_up, Float32(0.0))
                                    q_hi = cute.arch.shuffle_sync_down(qn, 16)
                                    byte = qn | (q_hi << 4)
                                if cutlass.const_expr(G1AD):
                                    pass
                                elif cutlass.const_expr(G1H):
                                    st_u8_pred(gAQ.iterator + (aqb + r * 128 + ((chk ^ (r & 7)) << 4) + inner7), byte,
                                               sel_i32(ok & (lane < 16), Int32(1), Int32(0)))
                                    st_u8_pred(gAQSF.iterator + (sfb + (r & 31) * 16 + (r >> 5) * 4), sfbits,
                                               sel_i32(ok & ((lane & 23) == 0), Int32(1), Int32(0)))
                                else:
                                    st_u8_pred(gAQ.iterator + (aqb + r * 128 + ((chk ^ (r & 7)) << 4) + inner), byte,
                                               sel_i32(ok & (lane < 8), Int32(1), Int32(0)))
                                    st_u8_pred(gAQSF.iterator + (sfb + (r & 31) * 16 + (r >> 5) * 4), sfbits,
                                               sel_i32(ok & (lane == 0), Int32(1), Int32(0)))
                        cute.arch.mbarrier_arrive(acce_mbar + aslot)
                        aslot = aslot + 1
                        if aslot == ACC_SLOTS:
                            aslot = Int32(0)
                            aph = aph ^ 1
                elif kind == K_T:
                    # ---- GEMM2 epilogue: w_k * bf16(acc * s2) of the unit's tokens -> the fp32 hidden accumulator
                    rb, u = ticket_ru(j, nu, NG)
                    uw = s_unit[u]
                    e = uw & 255
                    ch = (uw >> 8) & 15
                    n = uw >> 16
                    s2 = s_scale[2 * NE + e]
                    tb = r_trow + t_par * (2 * NB * 4)
                    if cutlass.const_expr(SD_INIT and not ABL_NOSD):
                        if ((sd_ok >> rb) & 1) == 0:
                            if tidx == 0:
                                spin_geq(gF.iterator + (F_SD + 32 * rb), T_TILES * ntt, 64)
                            sd_ok = sd_ok | (Int32(1) << rb)       # (the table barrier below orders the reds after it)
                    tok_r = Int32(0)
                    if tidx < n:
                        ent = ld_u32_cg(gEL.iterator + (e * MMAX + ch * NB + tidx))
                        tok_r = ent & 1023
                        st_shared_v2_i32(tb + tidx * 8, tok_r * HID, ent & Int32(-65536))
                    t_par = t_par ^ 1
                    named_bar(EPI_BAR, EPI_THREADS)
                    # lane 8 c + d holds hidden column 4 d + c of its 32-row block (BLK32 row shuffle): per 4 tokens a
                    # 4 x 4 transpose over lanes d, d + 8, d + 16, d + 24 leaves token c's columns 4 d .. 4 d + 3 in
                    # lane 8 c + d, which adds w * y with one red.global.add.v4.f32 (4x fewer L2 atomic ops)
                    cq = lane >> 3
                    b0 = (cq & 1) != 0
                    b1 = (cq & 2) != 0
                    sel8 = sel_u32(b0, Uint32(0x3276), Uint32(0x5410))
                    nq0 = (((n + 15) >> 4) + 1) >> 1          # this group: chunks [0, nq0); the helper group the rest
                    for i in cutlass.range(T_TILES, unroll=1):
                        hbase = (rb * T_TILES + i) * 128 + warp_idx * 32 + (lane % 8) * 4
                        ikp("e_acc_wait")
                        cute.arch.mbarrier_wait(accf_mbar + aslot, aph)
                        ikq()
                        for q in cutlass.range(0 if ABL_T in (2, 4, 5, 7) else nq0, unroll=1):
                            v16 = tmem_ld16(tq + aslot * ACC_COLS + q * 16)
                            if cutlass.const_expr(T4P):
                                for g in cutlass.range_constexpr(4):
                                    # lane c = lane >> 3 holds column 4 d + c of tokens 4 g .. 4 g + 3 -> token 4 g + c, columns 4 d .. 4 d + 3
                                    if cutlass.const_expr(FM2T):
                                        m0, m1 = mul2_f32(v16[4 * g], v16[4 * g + 1], s2, s2)
                                        m2, m3 = mul2_f32(v16[4 * g + 2], v16[4 * g + 3], s2, s2)
                                        pp = pack_bf16x2(m0, m1)
                                        qq = pack_bf16x2(m2, m3)
                                    else:
                                        pp = pack_bf16x2(v16[4 * g] * s2, v16[4 * g + 1] * s2)
                                        qq = pack_bf16x2(v16[4 * g + 2] * s2, v16[4 * g + 3] * s2)
                                    rp = Uint32(cute.arch.shuffle_sync_bfly(Int32(pp), 8))
                                    rq = Uint32(cute.arch.shuffle_sync_bfly(Int32(qq), 8))
                                    aa = prmt_b32(pp, rp, sel8)       # even c: token 4 g (+ 0 | 2 for bb), columns (x, x + 1); odd c: token + 1
                                    bb = prmt_b32(qq, rq, sel8)
                                    got = Uint32(cute.arch.shuffle_sync_bfly(Int32(sel_u32(b1, aa, bb)), 16))
                                    r0 = sel_u32(b1, got, aa)         # columns 4 d, 4 d + 1 of token 4 g + c
                                    r1 = sel_u32(b1, bb, got)         # columns 4 d + 2, 4 d + 3
                                    r = q * 16 + 4 * g + cq
                                    okr = r < n
                                    roff, wbits = ld_shared_v2_i32(tb + sel_i32(okr, r, Int32(0)) * 8)
                                    wk = sel_f32(okr, bits_f32(Uint32(wbits)), Float32(0.0))
                                    (red_add_v2_f16x2_bf2 if FM2T else red_add_v2_f16x2_bf)(gAccH.iterator + (roff + hbase), r0, r1, wk)
                            for g in cutlass.range_constexpr(0 if T4P else 4):
                                a = [bf16_round(v16[4 * g + cc] * s2) for cc in range(4)]
                                for (i0, j0) in ((0, 1), (2, 3)):
                                    got = cute.arch.shuffle_sync_bfly(sel_f32(b0, a[i0], a[j0]), 8)
                                    a[i0], a[j0] = sel_f32(b0, got, a[i0]), sel_f32(b0, a[j0], got)
                                for (i0, j0) in ((0, 2), (1, 3)):
                                    got = cute.arch.shuffle_sync_bfly(sel_f32(b1, a[i0], a[j0]), 16)
                                    a[i0], a[j0] = sel_f32(b1, got, a[i0]), sel_f32(b1, a[j0], got)
                                r = q * 16 + 4 * g + cq
                                okr = r < n
                                roff, wbits = ld_shared_v2_i32(tb + sel_i32(okr, r, Int32(0)) * 8)
                                wk = sel_f32(okr, bits_f32(Uint32(wbits)), Float32(0.0))   # padding rows add 0.0
                                if cutlass.const_expr(ABL_T == 1):
                                    st_relaxed_u32_pred(gF.iterator + 4000, Uint32(f32_bits_(wk * a[0] + a[1] + a[2] + a[3])),
                                                        sel_i32(roff == -12345, Int32(1), Int32(0)))
                                else:
                                    (red_add_v2_f16x2 if ACC16 else red_add_v4_f32)((gAccH if ACC16 else gAcc).iterator + (roff + hbase), wk * a[0], wk * a[1], wk * a[2],
                                                   wk * a[3])
                        cute.arch.mbarrier_arrive(acct_mbar + aslot)
                        aslot = aslot + 1
                        if aslot == ACC_SLOTS:
                            aslot = Int32(0)
                            aph = aph ^ 1
                    if cutlass.const_expr(FIN_DIST):
                        # this group's rows: [0, 16 nq0) of the unit
                        fin_contrib(tidx, sel_i32((tidx < n) & (tidx < 16 * nq0), Int32(1), Int32(0)), tok_r, rb,
                                    EPI_BAR, EPI_THREADS, r_fl0, gCnt, gAcc, gOut)
                elif kind == K_FIN:
                    # ---- finalize: hidden[t, cols of rb] = bf16(acc), acc re-zeroed; thread = 4 columns
                    rb = j // (FPR * nfp)
                    jr = j - rb * (FPR * nfp)
                    hh = jr // nfp
                    p = jr - hh * nfp
                    ikp("e_fin_wait")
                    if tidx == 0:
                        if cutlass.const_expr(not ABL_NOSD):
                            spin_geq(gF.iterator + (F_SD + 32 * rb), T_TILES * ntt, 64)
                        if cutlass.const_expr(ABL_Q != 2):
                            spin_geq(gF.iterator + (F_BLK + 32 * rb), nu, 32)
                    named_bar(EPI_BAR, EPI_THREADS)
                    ikq()
                    col = rb * (128 * T_TILES) + hh * 512 + tidx * 4
                    gza = cute.recast_ptr(gAcc.iterator, dtype=Uint32)
                    nt = M - p * FIN_TOK
                    nt = sel_i32(nt > FIN_TOK, Int32(FIN_TOK), nt)      # a multiple of 8 (M = 24 bs)
                    nbf = (nt + 15) >> 4
                    if cutlass.const_expr(FIN_HELP):
                        nbf = (nbf + 1) >> 1                    # the helper warps finalize batches [nbf, ...)
                    # 16 rows per batch (16 loads in flight per thread; rows past nt re-load row 0 of the part and
                    # are not stored): the 8-row batches were latency-bound (~50 GB/s per SM)
                    for b16 in cutlass.range(nbf, unroll=1):
                        t16 = p * FIN_TOK + b16 * 16
                        av = []
                        for i in cutlass.range_constexpr(16):
                            ti = sel_i32(b16 * 16 + i < nt, t16 + i, p * FIN_TOK)
                            av.append(ld_v4_f16_cg(gAccH.iterator + (ti * HID + col)) if ACC16 else
                                      ld_v4_f32_cg(gAcc.iterator + (ti * HID + col)))
                        for i in cutlass.range_constexpr(16):
                            a0, a1, a2, a3 = av[i]
                            okt = sel_i32(b16 * 16 + i < nt, Int32(1), Int32(0))
                            st_v2_u32_pred(cute.recast_ptr(gOut.iterator + ((t16 + i) * HID + col), dtype=Uint32),
                                           pack_bf16x2(a0, a1), pack_bf16x2(a2, a3), okt)
                            if cutlass.const_expr(not SD_INIT):
                                st_v4_u32_pred(gza + ((t16 + i) * HID + col), Uint32(0), Uint32(0), Uint32(0),
                                               Uint32(0), okt)
                ikq()
                if running:
                    cute.arch.mbarrier_arrive(edone_mbar + islot)
                    if warp_idx == 0:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(iteme_mbar + islot)
            named_bar(EPI_BAR, EPI_THREADS)
            named_bar(END_BAR, EPI_THREADS + 32 * NGW)          # the helper group's TMEM reads are done too
            if warp_idx == 0:
                cute.arch.relinquish_tmem_alloc_permit()
                cute.arch.dealloc_tmem(tmem.retrieve_ptr(Float32), TMEM_COLS)


# ----------------------------------------------------------------------------- host side
_STATE: dict = {}


def _get_state(device):
    key = device.index if device.index is not None else torch.cuda.current_device()
    st = _STATE.get(key)
    if st is None:
        dev = torch.device("cuda", key)
        num_sms = torch.cuda.get_device_properties(key).multi_processor_count
        st = {
            "num_sms": num_sms,
            "xq": torch.zeros(MMAX * XQ_ROW, dtype=torch.uint8, device=dev),
            "xsf": torch.zeros(MMAX * XSF_ROW, dtype=torch.uint8, device=dev),
            "elist": torch.zeros(NE * MMAX, dtype=torch.int32, device=dev),
            "aq": torch.zeros(NUNIT_MAX * AQ_UNIT, dtype=torch.uint8, device=dev),
            "aqsf": torch.zeros(NUNIT_MAX * AQSF_UNIT, dtype=torch.uint8, device=dev),
            "logits": torch.zeros(KC_MAX * LOGITS, dtype=torch.float32, device=dev),
            "gup": torch.zeros(MPAD * W13R, dtype=torch.float32, device=dev),
            "act": torch.zeros(MPAD * INTER, dtype=torch.bfloat16, device=dev),
            "acc": torch.zeros(MPAD * HID, dtype=torch.float32, device=dev),
            "flags": torch.zeros(2 * N_FLAGS, dtype=torch.int32, device=dev),
            "ep": torch.zeros(1024, dtype=torch.int32, device=dev),
            "cnt": torch.zeros(MMAX * 16, dtype=torch.int32, device=dev),   # (token, row block) contributions
            "fns": {},                  # compiled variants by (rt_pre, blk13): same scratch, same flag protocol
        }

        _STATE[key] = st
    return st


def _ptr(dtype, t, align=16):
    return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def block_w13(gemm1_weights):
    """The blocked copy of a layer's W13 for MoeKernel(blk13=True): [NE][G1_TILES][KT1][128 rows][128 bytes] --
    tile mt's k-tile kt contiguous (a prepare-time layout, like the attention's blocked weights)."""
    w = gemm1_weights.view(torch.uint8).reshape(NE, G1_TILES, 128, KT1, 128)
    return w.permute(0, 1, 3, 2, 4).contiguous()


@torch.no_grad()
def run(pre, router_w, routing_bias, act_scale_inv, gemm1_weights, gemm1_weights_scale, gemm2_weights,
        gemm2_weights_scale, output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar,
        shared_gate_up_weight, shared_down_weight, out=None, gemm1_blocked=None, fin=True, ep_groups=1,
        r_ptrs=(0, 0, 0, 0), rank=0, mrank=1, early=None, compile_only=False, call_phase=0, **kwargs):
    """early: (xl, cntx_addr, dec_mc, dec_loc) -- the early_rt variant (MoeKernel(early_rt)): xl the seam's local copy
    of this rank's mrank rows, cntx the address of their ready counter, dec_mc / dec_loc the multicast / local
    addresses of the call's decision slots. With call_phase, all are base addresses of two slots; the device
    selects the slot on every execution. compile_only: compile the variant without launching it."""
    """``out``: optional [M, 6144] BF16 destination of the partial (the layer passes its symmetric reduce-scatter
    buffer); allocated per call otherwise. ``gemm1_blocked``: block_w13(gemm1_weights), made in prepare: G1 reads its
    contiguous boxes (MoeKernel(blk13=True)). ``fin=False``: no finalize items, the partial stays in the FP16
    accumulator (acc_f16_ptr) and ``out`` is not written."""
    dev = pre.device
    st = _get_state(dev)
    M = pre.shape[0]
    assert 1 <= M <= MMAX and pre.is_contiguous() and pre.dtype == torch.bfloat16 and pre.shape[1] == HID, M
    if out is None:
        out = torch.empty(M, HID, dtype=torch.bfloat16, device=dev)
    assert out.is_contiguous() and out.dtype == torch.bfloat16 and tuple(out.shape) == (M, HID)
    ntt, rt_kt, n_rt, gu_kt, n_gu = plan_for(M)
    if early is not None:
        ntto = (mrank + TT - 1) // TT                   # the own rows' token tiles (1 up to 128 rows per rank)
        assert ntto <= 2 and not (RT_PRE and M <= RT_PRE_M)
        assert KC_EARLY <= KC_MAX and NKB % KC_EARLY == 0
        rt_kt, n_rt = NKB // KC_EARLY, 2 * ntto * KC_EARLY     # the own rows' token tiles x KC_EARLY K chunks
        assert n_rt + n_gu <= 148
    stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (
        _ptr(BFloat16, pre), _ptr(BFloat16, router_w), _ptr(Float32, routing_bias), _ptr(Float32, act_scale_inv, 4),
        _ptr(Float4E2M1FN, gemm1_weights if gemm1_blocked is None else gemm1_blocked, 32),
        _ptr(Float8E4M3FN, gemm1_weights_scale, 32),
        _ptr(Float4E2M1FN, gemm2_weights, 32), _ptr(Float8E4M3FN, gemm2_weights_scale, 32),
        _ptr(Float32, output1_scale_scalar), _ptr(Float32, output1_scale_gate_scalar), _ptr(Float32, output2_scale_scalar),
        _ptr(BFloat16, shared_gate_up_weight), _ptr(BFloat16, shared_down_weight),
        _ptr(BFloat16, out),
        _ptr(Int8, st["xq"], 128), _ptr(Int8, st["xsf"], 128), _ptr(Int32, st["elist"]), _ptr(Int8, st["aq"], 128),
        _ptr(Int8, st["aqsf"], 128), _ptr(Float32, st["logits"]), _ptr(Float32, st["gup"]), _ptr(BFloat16, st["act"]),
        _ptr(Float32, st["acc"]), _ptr(Int32, st["flags"]), _ptr(Int32, st["ep"]), _ptr(Int32, st["cnt"]),
        Int64(0), Int32(M), Int32(ntt), Int32(rt_kt), Int32(n_rt), Int32(gu_kt), Int32(n_gu),
        Int64(r_ptrs[0]), Int64(r_ptrs[1]), Int64(r_ptrs[2]), Int64(r_ptrs[3]), Int32(rank), Int32(mrank),
        _ptr(BFloat16, pre if early is None else early[0]), Int64(0 if early is None else early[1]),
        Int64(0 if early is None else early[2]), Int64(0 if early is None else early[3]), Int64(call_phase),
        stream,
    )
    activation_columns, stage_count = TT, STAGES
    if M > 32:
        for columns, depth in NARROW_STAGES:
            if M <= columns:
                activation_columns, stage_count = columns, depth
                break
    small = M <= RT_PRE_M
    key = (bool(RT_PRE and small), gemm1_blocked is not None, activation_columns, stage_count, not fin,
           ep_groups, early is not None, small, bool(PF_RW and not small), M <= ETMA_MAX_M, bool(call_phase))
    if key not in st["fns"]:
        st["fns"][key] = cute.compile(MoeKernel(st["num_sms"], rt_pre=key[0], blk13=key[1],
                                                pf_e=0 if key[7] else PF_E,
                                                activation_columns=key[2], stage_count=key[3], no_fin=key[4],
                                                ep_groups=key[5], early_rt=key[6], pf_rw=key[8],
                                                early_tma=key[9], replay_phase=key[10]), *args)
    if compile_only:
        return out
    st["fns"][key](*args)
    return out


def acc_f16_ptr(device):
    """Address of the FP16 hidden accumulator: token t's partial row at t * HID halves (MoeKernel(no_fin))."""
    return _get_state(device)["acc"].data_ptr()


def rearm(device):
    """Nothing to reset: the kernel keeps its own flag / logit sets consistent (call epoch)."""
    _get_state(device)
