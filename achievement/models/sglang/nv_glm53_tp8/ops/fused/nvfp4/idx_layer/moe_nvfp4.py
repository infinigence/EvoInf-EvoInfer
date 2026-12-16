"""GLM-5.3 NVFP4 MoE block (TP8 rank-local, verify M in {6, 9}) as ONE persistent
CuTe-DSL kernel for Blackwell (sm_100a / sm_103a).

Per call the kernel launches once with one CTA per SM (7 warps: 4 epilogue warps,
1 tcgen05 MMA warp, 1 TMA producer / scheduler warp, 1 flag-publishing warp) and performs:

  prologue  (all CTAs)  router dot products -> sigmoid_accurate + bias -> gmem;
                        CTAs 0..15 quantize one row of `pre` to NVFP4 -> gmem
                        (B operand of GEMM1 in TMA-friendly layouts); release counter.
  routing   (all CTAs)  acquire counter, TRT-LLM style top-8 (packed float/idx keys),
                        bf16 expert weights, unique-expert table (identical everywhere).
  work queue (dynamic)  GU : shared gate_up 128-row tile, 1/8 of K   (bf16 tcgen05)
                             epilogue: fp32 partial -> gmem (plain stores); the flag warp of the
                             CTA landing the last partial of a 128-column half (gate tile + up
                             tile) reduces the 16 partials and computes act = silu(gate) * up
                        G1 : expert e, 128-row tile of W13      (NVFP4 block-scaled tcgen05)
                             epilogue: SwiGLU, dynamic NVFP4 requant -> gmem (B of GEMM2)
                        SD : shared_down 256 rows (bf16), waits act -> shared (bf16) -> gmem
                        G2 : ticket k -> expert k // 12 (table order), 512 rows of W2 (NVFP4
                             block-scaled tcgen05). The W2 rows + scales are streamed BEFORE
                             waiting for the expert's G1 to finish; only the 4 KB activation
                             operand waits. Epilogue: w_k * bf16(acc * s2) is atomically added
                             (fp32, uncontended) into the hidden accumulator
                        the flag warp of the CTA publishing a row block's last ticket finalizes the
                             block: hidden = bf16(accumulator + shared), accumulator re-zeroed
  GU items need no routing, so they run before the router barrier. Token routing is
  done once per token by CTA QBASE + t and published; every CTA builds the expert
  table lazily at its first routed item. Finalize items wait per W2 row block, so the
  finalize of early blocks overlaps the last experts' remaining tickets.
  Cross-CTA dependencies are release/acquire counters in a persistent scratch buffer.
  The buffer is double-buffered across calls: call k uses set k % 2 and CTA 0 zeroes
  the other set for call k + 1, so every call launches exactly one kernel and no
  end-of-kernel election / reset is needed.
"""
from __future__ import annotations

import os

import torch

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.common import OperandMajorMode
import cutlass.utils as utils
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as bsl
from cutlass.cute.runtime import make_ptr
from cutlass import (
    Float32, Int32, Int64, Int16, Int8, Uint32, Uint64, Boolean, BFloat16,
    Float4E2M1FN, Float8E4M3FN,
)
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import cutlass.cute.math as cmath

# ----------------------------------------------------------------------------- constants
HID = 6144            # hidden size
NE = 256              # local experts
TOPK = 8
INTER = 256           # moe intermediate per rank
MAXM = 16             # token rows padded (MMA N)
THREADS = 224
NUM_EPI_WARPS = 4
MMA_WARP = 4
TMA_WARP = 5
FLAG_WARP = 6         # publishes cross-CTA completion flags so epilogue warps never stall on them
ROUTER_WARPS = 6      # warps 0..5 each own a 1024-wide K slice of the router dot products
STAGES = 8            # TMA stage ring (8 x 22.5 KB)
RING = 4              # item ring depth (STAGES, ACC_RING, RING are powers of two: the ring index / parity math is bit ops)
ACC_RING = 8          # TMEM accumulator slots (16 columns each)
SF_STAGED = True      # one TMEM scale-factor slot per smem stage (+2 for the G2 side buffers) instead of a single shared
TMEM_COLS = 512 if SF_STAGED else 256   # acc ACC_RING * 16 | SFA slots | SFB slots (16 columns each)
SFA_BASE = 16 * ACC_RING
SFB_BASE = SFA_BASE + 16 * (STAGES if SF_STAGED else 1)
KT1 = 24              # GEMM1 k-tiles (256 fp4 each)
KT_GU = 96            # shared gate_up k-tiles (64 bf16 each)
KS_GU = 12            # split-K factor of the shared gate_up for M > KS_GU_SMALL_MAXM: 48 items of 8 k-tiles (72 KB each),
KT_GU_ITEM = KT_GU // KS_GU          # 16 k-tiles per GU item
KS_GU_SMALL = 8       # split-K factor of the shared gate_up for M <= KS_GU_SMALL_MAXM (32 items of 12 k-tiles, 72 KB each):
                      # fewer scheduler handoffs leave more of the tiny-M critical path to the routed stream. Every item's
                      # stage count must be a multiple of 4 (TICKET_WIDE: a ticket's 4 stages must not wrap the 8-stage
                      # ring): KS_GU 6 / 8 / 12 (16 / 12 / 8 k-tiles) are fine, 16 (6 k-tiles) is NOT (hangs)
KS_GU_SMALL_MAXM = 5
AQ_EPOCH_MAXM = 2     # for M <= this, tickets wait for their expert's quantized activations by polling per-(expert, token, 16-block) epoch
AQ_POLL_NS = 256      # nanosleep between epoch polls of a waiting ticket
DIRECT_B_MAXM = 9     # for M <= this: the G1 epilogue publishes each (expert, token, 16-block) of
GU_EDONE_WAIT = False # TMA warp: wait for this CTA's GU epilogue before dequeuing the next item. Off: the GU CTAs take their
KT_SD = 4             # shared down k-tiles (64 bf16 each)
TILES_W2 = 48         # 128-row tiles of W2
ROWBLK = 4
N_G2_PER_E = TILES_W2 // ROWBLK
SD_TPI = 1            # 128-row tiles per SD item: 48 items of 4 k-tiles (64 KB); the SD items sit between the G1 tiles and
N_SD = TILES_W2 // SD_TPI            # 24
N_GU = 4 * KS_GU                     # 24 (tile mt = idx % 4, k-split = idx // 4)
N_FIN = 0             # the finalize is fused into the last ticket of each W2 row block (flag warp)
G1_SPLIT_BUDGET = 124 # split-K of the G1 tiles: the largest S in {1, 2, 3, 4, 6} with 4 * nu * S <= this many items streams
G1_SPLIT_MAX = 6      # cap on S (1 disables the split)
G1_SPLIT_OVER = 0     # (solution) S when even S = 1 exceeds the budget (4 * nu > G1_SPLIT_BUDGET, i.e. M = 9's ~40 unique
TMEM_EARLY_FREE = False
SPLIT_SENTINEL = True # split-K G1 reduce without atomics: split ks < S - 1 stores its fp32 partials into its OWN slot
G1_WIDE_MINM = 6      # the K-wide G1 issue is used for M >= this (M is compile-time). Balanced A/Bs (4 rounds, 2 configs):
G1_WIDE = 2           # K-wide G1 stages: ONE TMA box per operand (W13 rows, their scales, the quantized activations, their
GU_RED = True         # gate_up split-K partials as red.add.v4.f32 into ONE [MAXM, 512] buffer (act CTA: one load round trip)
G2_HOIST = True
G2_ROLLED = False     # G2 epilogue token loop unrolled (M x ROWBLK bodies). On the current sm103 runtime the shorter
                      # select-free path beats the rolled loop's cold instruction-fetch advantage on the full M 1..9 set.
ROUTE_WARM = False    # the MMA warp (free during the prologue: no router dots, no quantization) runs the top-8 once on
GU_FLAG_ACT = False   # the gate_up column-half counter (acq_rel atomic) and, for the last-landing CTA, the act reduce +
TICKET_SWIGLU_MAXM = 0  # for M <= this (the split-K range): the G1 items store their fp32 K-partials to per-split slots
DONE1_EARLY = True    # tickets: the expert's DONE1 counter is acquire-loaded right after the dequeue (before the stage
ROUTE_CNT = False     # router CTAs bump a counter (fire-and-forget release red) after publishing their partial logits;
FIN_DESIG = False     # tickets publish their W2 row block counter with a fire-and-forget release red; the flag warp of the
PF_WD = True          # flag warps, kernel entry: cp.async.bulk.prefetch.L2 of the 3 MB shared_down weights (1 KB per lane,
                      # 148 x 32 KB), evict_normal so the evict_first weight streams do not push them out; the SD items then
                      # read them from L2 in the HBM-bound ticket phase (3 MB of 38: ~0.7 us) while the prologue's HBM
                      # idle time pays the fetch
EARLY_ROUTER_MINM = 3 # for M >= this the router dots + activation quantization run BEFORE the CTA setup (mbarrier inits,
TICKET_WIDE = True    # tickets stream their 4 W2 tiles with 3 TMA copies (2 x 256 rows of W2 = 32 KB each, 1 x 512 rows of
EARLY_G1_M1 = True    # M = 1: the unique-expert table is the token's top-8 in winner order (nu = 8, split 3: constants),
FIN_EPI = True        # fused finalize on the 128 epilogue threads when they are idle (at the queue's end, waiting in a
FIN_POLL = False      # polling finalizer: the flag warps of CTAs whose queue is exhausted claim finalize sub-blocks
FIN_SPLIT = 4         # finalize items per W2 row block (128 columns each: one 16 B load per token per lane)
PF_HOT = False        # L2 prefetch of the small hot-path lines whose first touch is a cold HBM fetch: the flag counters
PF_ACC_TMA = False    # TMA warp: prefetch of the hidden-accumulator lines a ticket will red.add into at the ticket's
QUANT_HOIST = True    # activation quantization: all of a thread's 16 B loads (up to 3 blocks) issued before any math /
G2_BATCH_WAIT = False # MMA warp, tickets: issue each W2 tile as its full barrier arrives. On the current four-stage ticket
                      # schedule, removing the batch wait shortens the dependency chain and wins with the unrolled epilogue.
G2_VEC = 1            # G2 epilogue red width: 1 (scalar per lane), 2 (lanes l, l+8 hold adjacent hidden columns: one shuffle
                      # per v2 red, half the L2 atomic ops)
PF_ACC_EPI = True     # epilogue warps: prefetch.global.L2 of the hidden-accumulator lines a ticket / SD item will red.add into,
ABL_REDSCRATCH = False  # timing-only ablation (outputs WRONG): G2 epilogue reds go to hot lines (the gate_up partial buffer)
PF_TICKET_FIRST = False  # TMA warp: L2 prefetch of a ticket's W2 rows + scales at dequeue ONLY when the previous item was
PF_TICKET = False     # TMA warp: cp.async.bulk.prefetch.L2 of a ticket's W2 rows (64 KB) + scales (8 KB) at dequeue,
ABL_NOB = False       # timing-only ablation (outputs WRONG): G1 stages carry no B / SFB copies (2 TMA issues per k-tile
                      # instead of 4): how much of the G1 phase is the TMA warp's issue rate
ABL_SFCOPY = False    # timing-only ablation (outputs WRONG): the MMA warp skips the scale-factor smem -> TMEM copies
PF_ATOMICS = True     # kernel entry: prefetch.global.L2 of the lines the epilogues red.add into (the fp32 hidden accumulator,
# timing-only ablations (outputs WRONG): what bounds the ticket phase
ABL_G2EPI = False     # G2 epilogue does no math / no reds
ABL_G2DATA = False    # tickets issue no W2 TMA loads (the MMA does not wait for them)
ABL_DONE1 = False     # tickets do not wait for the expert's G1 tiles
G2_SCALAR = True
SD_RED = True         # SD epilogue adds bf16(shared) straight into the fp32 hidden accumulator (finalize loads acc only)
FIN_BATCH = 16        # tokens per load batch in the finalize (>= M: all loads of a row block in one round trip)
ROUTE_REDUX = True    # top-8 by 8 rounds of redux.sync max/min (else: bitonic merge network)
ROUTE_SORTED = False  # top-8 by lane-sorted heads: per-lane 19-CE sort of the 8 (score, expert) u64 keys once, then 8 rounds of
                      # redux.max (score) + redux.min (expert among the max holders) + head pop (6904dc7's route_token_sorted)
TABLE_FIRST = True    # non-local scheme (M > ROUTE_LOCAL_MAXM): the epilogue warps build the expert table at their FIRST
ROUTE_LOCAL_MAXM = 6  # for M <= this every CTA routes all M tokens itself from the published router scores (warps 0-3,
SD_LAST_MAXM = 0      # for M <= this the shared_down items are queued AFTER the tickets (else between G1 and the tickets).
ROUTER_MMA = True     # router GEMM on mma.sync m16n8k16 bf16 tensor cores: CTA b < 128 owns 8 experts x a quarter of K (six
RGROUPS = NE // 8     # 32 expert groups of 8
N_ROUTER = RGROUPS * 4          # 128 router CTAs (group x K quarter)
RT_KQ = HID // 4                # 1536: K per router CTA
RT_KW = RT_KQ // ROUTER_WARPS   # 256: K per router warp
RT_CHUNKS = RT_KW // 32         # 8 chunks of 32 k (two m16n8k16 k-steps each) per warp
ROUTE_WARPS = 6       # routing warps per CTA in the local scheme: 0-3, MMA_WARP, FLAG_WARP (the TMA warp streams GU items)
# token assignment of the local scheme (M <= ROUTE_LOCAL_MAXM): the epilogue warps route one token each (so the GU
# epilogue is never delayed by a second round), the MMA and flag warps two, the TMA warp the ninth
ROUTE_ASSIGN = 0      # which of the presets below
ROUTE_PRESETS = [
    {0: [0], 1: [1], 2: [2], 3: [3], MMA_WARP: [4, 6], FLAG_WARP: [5, 7], TMA_WARP: [8]},
    {0: [0], 1: [1], 2: [2], 3: [3], MMA_WARP: [4], FLAG_WARP: [5, 7], TMA_WARP: [6, 8]},
    {0: [0, 6], 1: [1, 7], 2: [2, 8], 3: [3], MMA_WARP: [4], FLAG_WARP: [5], TMA_WARP: []},
    {0: [0], 1: [1], 2: [2], 3: [3], MMA_WARP: [4, 7], FLAG_WARP: [5, 8], TMA_WARP: [6]},
]
ROUTE_ARRIVE = True   # the MMA and flag warps signal the routing barrier with a non-blocking bar.arrive: a blocking wait held
ROUTE_POLL_NS = 0     # nanosleep between sigmoid polls of the routing warps (0: tight loop)
TOP8_LEAN = True      # top-8 rounds with IMNMX trees (lane max, tie-break candidates) and the winners' sigmoid fetch +
                      # weight sum deferred to after the 8 rounds (8 independent shuffles + 3 xor steps) instead of a
                      # dependent select chain + shuffle inside every round
POLL_WAYS = 1
POLL_STAGGER_NS = 160
DONE1_LANE0 = False
                      # 32 same-address loads coalesce into one request anyway; the divergent loop costs more)
QUANT_ALL_WARPS = True
PART_TMA_ONLY_ON = True   # M >= EARLY_ROUTER_MINM: the ~0.4 us TMA partition arithmetic runs on the TMA warp only, after the CTA
ROUTE_EARLY_NL_ON = True  # M > ROUTE_LOCAL_MAXM: warp 3 of routing CTA QBASE + t polls the logits, sorts and publishes token t's
STATIC_FIRST = True   # CTA b's first queue item is item b (no F_NEXT atomic: 148 simultaneous atomics on one word took
EMAP_CONTIG = True    # routing lane map: lane l holds experts 8 l .. 8 l + 7 (16 B vector polls / bias loads; the ballot
                      # tie-break below is exact: lowest lane, then lowest slot = lowest expert id). Else l + 32 j.
TOP8_BALLOT = False   # top-8 rounds with ONE redux (the max key) + ballot / ctz for the owner lane instead of a second
PF_OWN = False        # TMA warp: cp.async.bulk.prefetch.L2 of the item's OWN weight bytes (the whole W13 tile / GU rows /
PF_POLICY = "evict_first"    # L2 policy of those prefetches
LATE_NEXT_MAXM = 2    # for M <= this: a ticket grabs the following queue index AFTER its DONE1 wait instead of at dequeue. At
PUSH16 = True                # (solution) the finalize's multicast pushes as 16-byte stores (lane pairs) instead of 8-byte ones
TMA_POLICY_SHARED = "none"   # (solution) L2 cache hint of the SHARED expert's streams (gate_up, down): "none" | "evict_last"
TMA_POLICY = "evict_first"   # L2 cache hint on the routed weight streams ("none" | "evict_first"): the benchmark flushes L2


def _derive():
    global KT_GU_ITEM, N_GU, BASE_G1, N_G2_PER_E, N_SD
    KT_GU_ITEM = KT_GU // KS_GU
    N_GU = 4 * KS_GU
    BASE_G1 = N_GU
    N_G2_PER_E = TILES_W2 // ROWBLK
    N_SD = TILES_W2 // SD_TPI


def ks_gu_for(M: int) -> int:
    """Split-K factor of the shared gate_up items for token count M (compile-time)."""
    return KS_GU_SMALL if M <= KS_GU_SMALL_MAXM else KS_GU
# queue order: GU | G1 batch A | SD | tickets A | G1 batch B | tickets B   (see decode_item)
BASE_G1 = N_GU
K_GU, K_G1, K_SD, K_T, K_FIN, K_EXIT = 0, 1, 2, 3, 4, 5
# flag slots (int32)
F_NEXT = 0
F_ROUTER = 1
F_GU = 2              # (unused)
F_ACT = 3             # act column halves ready (2)
F_DONE2 = 4           # (unused: finalize waits on the per-block counters F_BLK)
F_EXIT = 5            # (unused: the flag block is double-buffered across calls, no reset election)
F_SD = 6              # shared_down items done
F_TOPK = 7            # (unused: the (expert, weight) pairs are self-validating, see gRoute)
F_QUANT = 9           # tokens quantized (Xq / SFB1 complete; the TMA warp acquires this before the first G1 load)
F_READY = 8           # (unused)
F_GUT = 12            # + half: gate_up partials landed for column half (2 tiles x KS_GU k-splits)
F_DONE1 = 16          # + expert id
F_RING = 272          # (unused)
F_BLK = 1536          # + 32 * rb: tickets published for W2 row block rb (one counter per 128 B line: 432 acq_rel atomics
F_G1P = 512           # + expert * 4 + tile: split-K partials landed for a G1 tile (1024 counters)
F_FINQ = 10           # finalize claim counter (FIN_POLL): flag warps of exited CTAs take sub-blocks 0..N_G2_PER_E*FIN_SPLIT-1
N_FLAGS = 2048

BYTES_A = 16384
BYTES_B = 2048
BYTES_SF = 2048
TX_FP4 = BYTES_A + BYTES_B + 2 * BYTES_SF      # 22528
TX_FP4_A = BYTES_A + BYTES_SF                  # 18432: G2 stages carry A + SFA only
TX_B_SIDE = BYTES_B + BYTES_SF                 # 4096: G2 per-item B + SFB side buffer
TX_BF16 = BYTES_A + BYTES_B                    # 18432

USE_PDL = True        # (solution change) programmatic dependent launch: the kernel waits for its predecessor at its top
GU_PRE = False
                      # wait, and a CTA whose first queue item is a shared gate_up item issues that item's first min(STAGES, KT_GU) weight
                      # tiles before the wait too (set from solution/kernel.py); the `pre`-dependent operand loads follow the wait
DEBUG_IKET = os.environ.get("MOE_IKET", "0") == "1"
DEBUG_PROGRESS = os.environ.get("MOE_DEBUG", "0") == "1"


def dbg(gDbg, slot, value):
    """Progress breadcrumb into the spare flag set (compiled in only with MOE_DEBUG=1)."""
    if DEBUG_PROGRESS:
        cute.arch.store(gDbg.iterator + slot, Int32(value), sem="relaxed", scope="gpu")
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


def ikm(name, payload):
    if DEBUG_IKET:
        iket.mark(name, payload)


# ----------------------------------------------------------------------------- PTX helpers
@dsl_user_op
def f32_bits(a: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(T.i32(), [Float32(a).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=r,f",
                                  has_side_effects=False, is_align_stack=False,
                                  asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def bits_f32(a: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(T.f32(), [Uint32(a).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=f,r",
                                   has_side_effects=False, is_align_stack=False,
                                   asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def f32_to_bf16_bits(a: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(T.i32(), [Float32(a).ir_value(loc=loc, ip=ip)],
                                  "{\n.reg .b16 t;\ncvt.rn.bf16.f32 t, $1;\ncvt.u32.u16 $0, t;\n}", "=r,f",
                                  has_side_effects=False, is_align_stack=False,
                                  asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def bf16_bits_to_f32(a: Uint32, *, loc=None, ip=None) -> Float32:
    return bits_f32(a << 16, loc=loc, ip=ip)


@dsl_user_op
def rcp_ftz(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip)], "rcp.approx.ftz.f32 $0, $1;", "=f,f",
                                   has_side_effects=False, is_align_stack=False,
                                   asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def exp2_approx_ftz(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip)], "ex2.approx.ftz.f32 $0, $1;", "=f,f",
                                   has_side_effects=False, is_align_stack=False,
                                   asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def cvt_e4m3_bits(a: Float32, *, loc=None, ip=None) -> Uint32:
    """E4M3 (RN, satfinite) encoding of a as an 8-bit value."""
    return Uint32(llvm.inline_asm(T.i32(), [Float32(a).ir_value(loc=loc, ip=ip)],
                                  "{\n.reg .b16 t;\ncvt.rn.satfinite.e4m3x2.f32 t, $1, $1;\ncvt.u32.u16 $0, t;\nand.b32 $0, $0, 255;\n}",
                                  "=r,f", has_side_effects=False, is_align_stack=False,
                                  asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def cvt_e2m1x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """byte = e2m1(lo) | e2m1(hi) << 4  (RN, satfinite)."""
    return Uint32(llvm.inline_asm(T.i32(), [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
                                  "{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, $2, $1;\ncvt.u32.u8 $0, t;\n}", "=r,f,f",
                                  has_side_effects=False, is_align_stack=False,
                                  asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def sts_u8(ptr, v: Uint32, *, loc=None, ip=None) -> None:
    """Store the low byte of v to a shared-memory pointer."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Uint32(v).ir_value(loc=loc, ip=ip)],
                    "st.shared.u8 [$0], $1;", "l,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def sts_u64(ptr, v: Uint64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Uint64(v).ir_value(loc=loc, ip=ip)],
                    "st.shared.u64 [$0], $1;", "l,l", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def st_u8(ptr, v: Uint32, *, loc=None, ip=None) -> None:
    """Store the low byte of v to a generic pointer (gmem)."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Uint32(v).ir_value(loc=loc, ip=ip)],
                    "st.global.u8 [$0], $1;", "l,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def st_u64(ptr, v: Uint64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Uint64(v).ir_value(loc=loc, ip=ip)],
                    "st.global.u64 [$0], $1;", "l,l", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def st_u16(ptr, v: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Uint32(v).ir_value(loc=loc, ip=ip)],
                    "st.global.u16 [$0], $1;", "l,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def ld_u16(ptr, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(T.i32(), [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr],
                                  "{\n.reg .b16 t;\nld.global.u16 t, [$1];\ncvt.u32.u16 $0, t;\n}", "=r,l",
                                  has_side_effects=True, is_align_stack=False,
                                  asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def nanosleep(ns: int, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [], f"nanosleep.u32 {ns};", "", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def fence_proxy_async_global(*, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [], "fence.proxy.async.global;", "", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def bulk_g2s(dst_smem, src_gmem, nbytes: int, mbar, *, loc=None, ip=None) -> None:
    """cp.async.bulk (1-D, non-tensor): nbytes gmem -> smem, completing on the mbarrier's tx count (16 B aligned)."""
    dst_i32 = llvm.ptrtoint(T.i32(), dst_smem.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
    mbar_i32 = llvm.ptrtoint(T.i32(), mbar.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
    llvm.inline_asm(None, [dst_i32, src_gmem.to_llvm_ptr(loc=loc, ip=ip), mbar_i32],
                    f"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], {nbytes}, [$2];",
                    "r,l,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def ld_v4_u32(ptr, *, loc=None, ip=None):
    """16-byte global load -> 4 x Uint32 (address must be 16B aligned)."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
                          [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr],
                          "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_v4_u32_pred(ptr, pred: Int32, *, loc=None, ip=None):
    """Predicated 16-byte global load; outputs are zero when pred is false."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
                          [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Int32(pred).ir_value(loc=loc, ip=ip)],
                          "{\n.reg .pred p;\nsetp.ne.s32 p, $5, 0;\nmov.u32 $0, 0; mov.u32 $1, 0; mov.u32 $2, 0; mov.u32 $3, 0;\n@p ld.global.v4.u32 {$0, $1, $2, $3}, [$4];\n}",
                          "=r,=r,=r,=r,l,r", has_side_effects=True, is_align_stack=False,
                          asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_v2_u32(ptr, *, loc=None, ip=None):
    """8-byte global load -> 2 x Uint32 (address must be 8B aligned)."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32()]),
                          [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr],
                          "ld.global.v2.u32 {$0, $1}, [$2];", "=r,=r,l",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def st_v4_u32(ptr, a: Uint32, b: Uint32, c: Uint32, d: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip),
                           Uint32(c).ir_value(loc=loc, ip=ip), Uint32(d).ir_value(loc=loc, ip=ip)],
                    "st.global.v4.u32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def st_v2_u32(ptr, a: Uint32, b: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
                    "st.global.v2.u32 [$0], {$1, $2};", "l,r,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def multimem_st_v2_addr(addr: Int64, a: Uint32, b: Uint32, *, loc=None, ip=None) -> None:
    """(solution) multimem.st.relaxed.sys.global.v2.f32 at a MULTICAST byte address: one 8-byte store landing on
    every rank of the multicast group."""
    llvm.inline_asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(a).ir_value(loc=loc, ip=ip),
                           Uint32(b).ir_value(loc=loc, ip=ip)],
                    "multimem.st.relaxed.sys.global.v2.f32 [$0], {$1, $2};", "l,r,r", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def st_v2_u32_addr(addr: Int64, a: Uint32, b: Uint32, *, loc=None, ip=None) -> None:
    """Plain 8-byte global store at a raw byte address (the seam's local own-copy buffer)."""
    llvm.inline_asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
                    "st.global.v2.u32 [$0], {$1, $2};", "l,r,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def multimem_st_v4_addr(addr: Int64, a: Uint32, b: Uint32, c: Uint32, d: Uint32, *, loc=None, ip=None) -> None:
    """(solution) multimem.st.relaxed.sys.global.v4.f32 at a MULTICAST byte address: one 16-byte store on every rank."""
    llvm.inline_asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(a).ir_value(loc=loc, ip=ip),
                           Uint32(b).ir_value(loc=loc, ip=ip), Uint32(c).ir_value(loc=loc, ip=ip),
                           Uint32(d).ir_value(loc=loc, ip=ip)],
                    "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def sanitize_bf16x2(w: Uint32, *, loc=None, ip=None) -> Uint32:
    """(solution) both BF16 halves: -0.0 (0x8000) -> +0.0, so a pushed word never equals the seam's sentinel."""
    return Uint32(llvm.inline_asm(
        T.i32(), [Uint32(w).ir_value(loc=loc, ip=ip)],
        "{\n.reg .pred p, q;\n.reg .b32 lo, hi, r;\nand.b32 lo, $1, 0xffff;\nand.b32 hi, $1, 0xffff0000;\n"
        "setp.eq.u32 p, lo, 0x8000;\nsetp.eq.u32 q, hi, 0x80000000;\nmov.b32 r, $1;\n"
        "@p and.b32 r, r, 0xffff0000;\n@q and.b32 r, r, 0x0000ffff;\nmov.b32 $0, r;\n}",
        "=r,r", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """u32 = bf16(hi) << 16 | bf16(lo)   (RN)."""
    return Uint32(llvm.inline_asm(T.i32(), [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
                                  "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f",
                                  has_side_effects=False, is_align_stack=False,
                                  asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def bf16x2_lo(u: Uint32, *, loc=None, ip=None) -> Float32:
    return bits_f32(u << 16, loc=loc, ip=ip)


@dsl_user_op
def bf16x2_hi(u: Uint32, *, loc=None, ip=None) -> Float32:
    return bits_f32(u & Uint32(0xFFFF0000), loc=loc, ip=ip)


# branch-free selects (arith.select); the Python `if` form lowers to scf.if regions,
# which keeps any register array they store into in local memory.
def sel_u64(c, a, b):
    return Uint64(cutlass.select_(c, a, b))


def sel_u32(c, a, b):
    return Uint32(cutlass.select_(c, a, b))


def e_of(lane_u, j):
    """Expert id (Uint32) of slot j in lane lane_u under the routing lane map."""
    if EMAP_CONTIG:
        return lane_u * Uint32(8) + Uint32(j)
    return lane_u + Uint32(32 * j)


def e_of_i(lane, j):
    """Int32 form of e_of."""
    if EMAP_CONTIG:
        return lane * 8 + j
    return lane + 32 * j


def slot_of(ge):
    """Slot j of expert id ge (Uint32)."""
    return (ge & Uint32(7)) if EMAP_CONTIG else (ge >> 5)


def lane_of(ge):
    """Owner lane of expert id ge (Uint32)."""
    return (ge >> 3) if EMAP_CONTIG else (ge & Uint32(31))


@dsl_user_op
def ctz32(x, *, loc=None, ip=None) -> Int32:
    """Index of the lowest set bit of x (x != 0): brev + clz."""
    return Int32(llvm.inline_asm(T.i32(), [Int32(x).ir_value(loc=loc, ip=ip)],
                                 "{ .reg .b32 t; brev.b32 t, $1; clz.b32 $0, t; }", "=r,r", has_side_effects=False,
                                 is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def ld_v4_f32_relaxed(ptr, *, loc=None, ip=None):
    """ld.relaxed.gpu.global.v4.f32: coherent 16-byte poll of four published floats."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
                          [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr],
                          "ld.relaxed.gpu.global.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def umax32(a, b, *, loc=None, ip=None) -> Uint32:
    """max.u32 (one IMNMX)."""
    return Uint32(llvm.inline_asm(T.i32(), [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
                                  "max.u32 $0, $1, $2;", "=r,r,r", has_side_effects=False, is_align_stack=False,
                                  asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def umin32(a, b, *, loc=None, ip=None) -> Uint32:
    """min.u32 (one IMNMX)."""
    return Uint32(llvm.inline_asm(T.i32(), [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
                                  "min.u32 $0, $1, $2;", "=r,r,r", has_side_effects=False, is_align_stack=False,
                                  asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


def sel_i32(c, a, b):
    return Int32(cutlass.select_(c, a, b))


def sel_i64(c, a, b):
    return Int64(cutlass.select_(c, a, b))


def sel_f32(c, a, b):
    return Float32(cutlass.select_(c, a, b))


@cute.jit
def e4m3_bits_to_f32(bits: Uint32) -> Float32:
    ex = (bits >> 3) & Uint32(15)
    ma = bits & Uint32(7)
    sub = ma.to(Float32) * Float32(0.001953125)                    # subnormal: ma * 2^-9
    nrm = bits_f32(((ex + Uint32(120)) << 23) | (ma << 20))        # (1 + ma/8) * 2^(ex-7)
    return sel_f32(ex != Uint32(0), nrm, sub)


@cute.jit
def silu_f32(x: Float32) -> Float32:
    return x * rcp_ftz(Float32(1.0) + exp2_approx_ftz(-x * Float32(1.4426950408889634)))


# Sorting networks over Python lists of Uint64 keys (descending order). Plain Python
# helpers: they only emit straight-line arith.select / shuffle ops while the kernel
# is traced, so several tokens' chains interleave for latency hiding.
SORT8_NET = [(0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7), (0, 1), (2, 3),
             (4, 5), (6, 7), (2, 4), (3, 5), (1, 4), (3, 6), (1, 2), (3, 4), (5, 6)]
MERGE8_NET = [(0, 4), (1, 5), (2, 6), (3, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 1), (2, 3), (4, 5), (6, 7)]


def ce_desc(k, i, j):
    """compare-exchange: k[i] <- max, k[j] <- min."""
    a = k[i]
    b = k[j]
    c = b > a
    k[i] = sel_u64(c, b, a)
    k[j] = sel_u64(c, a, b)


def merge_level(k, dist):
    """One butterfly level: keep the top 8 of (mine, partner's) sorted lists, sorted."""
    p = [cute.arch.shuffle_sync_bfly(k[i], dist) for i in range(8)]
    m = []
    for i in range(8):
        q = p[7 - i]
        m.append(sel_u64(q > k[i], q, k[i]))
    for (i, j) in MERGE8_NET:
        ce_desc(m, i, j)
    return m


@cute.jit
def publish_route(t: Int32, lane: Int32, ee: Int32, wv: Float32, gRoute: cute.Tensor, gRouteNext: cute.Tensor):
    """Lanes 0..7 publish (expert, bf16-rounded weight) of token t as ONE 8-byte store (self-validating: the
    readers poll for hi != 0xFFFFFFFF; CTA 0's flag warp resets the next call's set)."""
    if lane < TOPK:
        wb = f32_bits(bf16_bits_to_f32(f32_to_bf16_bits(wv)))
        st_u64(gRoute.iterator + (t * TOPK + lane), (Uint64(ee) << 32) | wb.to(Uint64))


@cute.jit
def route_token_rolled(t: Int32, lane: Int32, scs, sigs, gRoute: cute.Tensor, gRouteNext: cute.Tensor):
    """Warp-cooperative TRT-LLM style top-8 of token t; compact code (the 5 merge
    levels run in an scf.for) so the instruction stream is reused across tokens
    and warps -- this kernel is instruction-fetch bound on straight-line code.

    Lane holds experts lane + 32 j: 8 order-preserving keys (score bits, expert
    id) are sorted locally, then each butterfly level keeps the top 8 of the
    union (bitonic half-cleaner + 12-CE merge); after 5 levels every lane holds
    the global top-8 in descending order.
    """
    keys = []
    for j in cutlass.range_constexpr(8):
        e = e_of_i(lane, j)
        b = f32_bits(scs[j])
        tw = sel_u32((b & Uint32(0x80000000)) != Uint32(0), ~b, b | Uint32(0x80000000))
        keys.append((tw.to(Uint64) << 32) | Uint64(65535 - e))
    for (i, j) in SORT8_NET:
        ce_desc(keys, i, j)
    k0 = keys[0]
    k1 = keys[1]
    k2 = keys[2]
    k3 = keys[3]
    k4 = keys[4]
    k5 = keys[5]
    k6 = keys[6]
    k7 = keys[7]
    for lv in cutlass.range(5, unroll=1):
        dist = Int32(1) << lv
        k0, k1, k2, k3, k4, k5, k6, k7 = merge_level([k0, k1, k2, k3, k4, k5, k6, k7], dist)
    k = [k0, k1, k2, k3, k4, k5, k6, k7]
    es = []
    sgs = []
    for r in cutlass.range_constexpr(8):
        e_win = Int32(65535) - (k[r] & Uint64(0xFFFF)).to(Int32)
        jw = e_win >> 5
        sg_l = sigs[0]
        for i in cutlass.range_constexpr(1, 8):
            sg_l = sel_f32(jw == i, sigs[i], sg_l)
        es.append(e_win)
        sgs.append(cute.arch.shuffle_sync(sg_l, e_win & 31))
    ssum = sgs[0]
    for r in cutlass.range_constexpr(1, 8):
        ssum = ssum + sgs[r]
    ew = sgs[0]
    ee = es[0]
    for r in cutlass.range_constexpr(1, 8):
        ew = sel_f32(lane == r, sgs[r], ew)
        ee = sel_i32(lane == r, es[r], ee)
    wv = ew * Float32(2.5) / ssum
    publish_route(t, lane, ee, wv, gRoute, gRouteNext)


@cute.jit
def top8_redux(lane: Int32, scs, sigs):
    """Warp-cooperative exact top-8 with warp reductions (redux.sync), 8 rounds: each lane holds the ordered
    32-bit score keys of experts lane + 32 j; a round takes the warp max key, then the lowest expert id among
    the lanes holding it (the TRT-LLM tie-break), fetches its sigmoid from the owner lane and kills the key.
    Rolled loop: compact code. Returns (expert, weight) held by lane r < 8 = winner r."""
    k = []
    for j in cutlass.range_constexpr(8):
        b = f32_bits(scs[j])
        k.append(sel_u32((b & Uint32(0x80000000)) != Uint32(0), ~b, b | Uint32(0x80000000)))
    k0 = k[0]
    k1 = k[1]
    k2 = k[2]
    k3 = k[3]
    k4 = k[4]
    k5 = k[5]
    k6 = k[6]
    k7 = k[7]
    ee = Int32(0)
    ew = Float32(1.0)
    ssum = Float32(0.0)
    lane_u = Uint32(lane)
    if cutlass.const_expr(TOP8_LEAN):
        nf = Uint32(0xFFFF)
        for r in cutlass.range(TOPK, unroll=1):
            lm = umax32(umax32(umax32(k0, k1), umax32(k2, k3)), umax32(umax32(k4, k5), umax32(k6, k7)))
            gm = Uint32(cute.arch.warp_redux_sync(lm, "umax"))
            if cutlass.const_expr(TOP8_BALLOT):
                # lowest matching slot of this lane (8: none); owner = lowest lane with a match (ballot + ctz)
                c0 = sel_u32(k0 == gm, Uint32(0), Uint32(8))
                c1 = sel_u32(k1 == gm, Uint32(1), Uint32(8))
                c2 = sel_u32(k2 == gm, Uint32(2), Uint32(8))
                c3 = sel_u32(k3 == gm, Uint32(3), Uint32(8))
                c4 = sel_u32(k4 == gm, Uint32(4), Uint32(8))
                c5 = sel_u32(k5 == gm, Uint32(5), Uint32(8))
                c6 = sel_u32(k6 == gm, Uint32(6), Uint32(8))
                c7 = sel_u32(k7 == gm, Uint32(7), Uint32(8))
                hj = umin32(umin32(umin32(c0, c1), umin32(c2, c3)), umin32(umin32(c4, c5), umin32(c6, c7)))
                bal = cute.arch.vote_ballot_sync(hj < Uint32(8))
                owner = ctz32(bal)
                own = lane == owner
                hj_o = Uint32(cute.arch.shuffle_sync(hj.to(Int32), owner))
                ge = Uint32(owner) * Uint32(8) + hj_o
                jw = hj
            else:
                c0 = sel_u32(k0 == gm, e_of(lane_u, 0), nf)
                c1 = sel_u32(k1 == gm, e_of(lane_u, 1), nf)
                c2 = sel_u32(k2 == gm, e_of(lane_u, 2), nf)
                c3 = sel_u32(k3 == gm, e_of(lane_u, 3), nf)
                c4 = sel_u32(k4 == gm, e_of(lane_u, 4), nf)
                c5 = sel_u32(k5 == gm, e_of(lane_u, 5), nf)
                c6 = sel_u32(k6 == gm, e_of(lane_u, 6), nf)
                c7 = sel_u32(k7 == gm, e_of(lane_u, 7), nf)
                me = umin32(umin32(umin32(c0, c1), umin32(c2, c3)), umin32(umin32(c4, c5), umin32(c6, c7)))
                ge = Uint32(cute.arch.warp_redux_sync(me, "umin"))
                jw = slot_of(ge)
                own = lane_of(ge) == lane_u
            k0 = sel_u32(own & (jw == Uint32(0)), Uint32(0), k0)
            k1 = sel_u32(own & (jw == Uint32(1)), Uint32(0), k1)
            k2 = sel_u32(own & (jw == Uint32(2)), Uint32(0), k2)
            k3 = sel_u32(own & (jw == Uint32(3)), Uint32(0), k3)
            k4 = sel_u32(own & (jw == Uint32(4)), Uint32(0), k4)
            k5 = sel_u32(own & (jw == Uint32(5)), Uint32(0), k5)
            k6 = sel_u32(own & (jw == Uint32(6)), Uint32(0), k6)
            k7 = sel_u32(own & (jw == Uint32(7)), Uint32(0), k7)
            ee = sel_i32(lane == r, ge.to(Int32), ee)
        # deferred: winner r's sigmoid comes from its owner lane's slot (8 independent shuffles, then a select); the
        # weight sum over lanes 0..7 by 3 xor steps. Lanes >= TOPK: ew 1.0, sum 8 x 0.125 = 1.0 (normal, non-zero
        # operands keep the division on the fast path)
        ee_u = Uint32(ee)
        src = lane_of(ee_u).to(Int32)
        jw_l = slot_of(ee_u)
        gs = []
        for j in cutlass.range_constexpr(8):
            gs.append(cute.arch.shuffle_sync(sigs[j], src))
        sgw = gs[0]
        for j in cutlass.range_constexpr(1, 8):
            sgw = sel_f32(jw_l == Uint32(j), gs[j], sgw)
        is_w = lane < TOPK
        ew = sel_f32(is_w, sgw, Float32(1.0))
        part = sel_f32(is_w, sgw, Float32(0.125))
        part = part + cute.arch.shuffle_sync_bfly(part, 1)
        part = part + cute.arch.shuffle_sync_bfly(part, 2)
        part = part + cute.arch.shuffle_sync_bfly(part, 4)
        ssum = part
    else:
        for r in cutlass.range(TOPK, unroll=1):
            m01 = sel_u32(k1 > k0, k1, k0)
            m23 = sel_u32(k3 > k2, k3, k2)
            m45 = sel_u32(k5 > k4, k5, k4)
            m67 = sel_u32(k7 > k6, k7, k6)
            m03 = sel_u32(m23 > m01, m23, m01)
            m47 = sel_u32(m67 > m45, m67, m45)
            lm = sel_u32(m47 > m03, m47, m03)
            gm = Uint32(cute.arch.warp_redux_sync(lm, "umax"))
            me = Uint32(0xFFFF)
            me = sel_u32(k7 == gm, e_of(lane_u, 7), me)
            me = sel_u32(k6 == gm, e_of(lane_u, 6), me)
            me = sel_u32(k5 == gm, e_of(lane_u, 5), me)
            me = sel_u32(k4 == gm, e_of(lane_u, 4), me)
            me = sel_u32(k3 == gm, e_of(lane_u, 3), me)
            me = sel_u32(k2 == gm, e_of(lane_u, 2), me)
            me = sel_u32(k1 == gm, e_of(lane_u, 1), me)
            me = sel_u32(k0 == gm, e_of(lane_u, 0), me)
            ge = Uint32(cute.arch.warp_redux_sync(me, "umin"))
            jw = slot_of(ge)
            sg_l = sigs[0]
            for j in cutlass.range_constexpr(1, 8):
                sg_l = sel_f32(jw == Uint32(j), sigs[j], sg_l)
            sg = cute.arch.shuffle_sync(sg_l, lane_of(ge).to(Int32))
            own = lane_of(ge) == lane_u
            k0 = sel_u32(own & (jw == Uint32(0)), Uint32(0), k0)
            k1 = sel_u32(own & (jw == Uint32(1)), Uint32(0), k1)
            k2 = sel_u32(own & (jw == Uint32(2)), Uint32(0), k2)
            k3 = sel_u32(own & (jw == Uint32(3)), Uint32(0), k3)
            k4 = sel_u32(own & (jw == Uint32(4)), Uint32(0), k4)
            k5 = sel_u32(own & (jw == Uint32(5)), Uint32(0), k5)
            k6 = sel_u32(own & (jw == Uint32(6)), Uint32(0), k6)
            k7 = sel_u32(own & (jw == Uint32(7)), Uint32(0), k7)
            ssum = ssum + sg
            ee = sel_i32(lane == r, ge.to(Int32), ee)
            ew = sel_f32(lane == r, sg, ew)
    return ee, ew * Float32(2.5) / ssum


@cute.jit
def top8_sorted(lane: Int32, scs, sigs):
    """Exact top-8 in 8 short rounds. Each lane first sorts its 8 (score, expert) keys once (u64 keys, 19-CE
    network), so its head k0 is always its best remaining candidate. A round takes the warp max of the heads'
    score halves (redux.max), the lowest expert id among the heads holding it (redux.min: the TRT-LLM
    tie-break) and pops the winner's head in its owner lane (a shift). The winners' sigmoids are fetched after
    the loop with 8 independent shuffles. Returns (expert, weight) held by lane r < 8 = winner r."""
    keys = []
    for j in cutlass.range_constexpr(8):
        e = e_of_i(lane, j)
        b = f32_bits(scs[j])
        tw = sel_u32((b & Uint32(0x80000000)) != Uint32(0), ~b, b | Uint32(0x80000000))
        keys.append((tw.to(Uint64) << 32) | Uint64(65535 - e))
    for (i, j) in SORT8_NET:
        ce_desc(keys, i, j)
    k0 = keys[0]
    k1 = keys[1]
    k2 = keys[2]
    k3 = keys[3]
    k4 = keys[4]
    k5 = keys[5]
    k6 = keys[6]
    k7 = keys[7]
    g0 = Uint32(0)
    g1 = Uint32(0)
    g2 = Uint32(0)
    g3 = Uint32(0)
    g4 = Uint32(0)
    g5 = Uint32(0)
    g6 = Uint32(0)
    g7 = Uint32(0)
    for r in cutlass.range(TOPK, unroll=1):
        h0 = (k0 >> 32).to(Uint32)
        gm = Uint32(cute.arch.warp_redux_sync(h0, "umax"))
        eh = Uint32(65535) - (k0 & Uint64(0xFFFF)).to(Uint32)
        cand = sel_u32(h0 == gm, eh, Uint32(0xFFFF))
        ge = Uint32(cute.arch.warp_redux_sync(cand, "umin"))
        own = (h0 == gm) & (eh == ge)
        k0 = sel_u64(own, k1, k0)
        k1 = sel_u64(own, k2, k1)
        k2 = sel_u64(own, k3, k2)
        k3 = sel_u64(own, k4, k3)
        k4 = sel_u64(own, k5, k4)
        k5 = sel_u64(own, k6, k5)
        k6 = sel_u64(own, k7, k6)
        k7 = sel_u64(own, Uint64(0), k7)
        g0 = sel_u32(r == 0, ge, g0)
        g1 = sel_u32(r == 1, ge, g1)
        g2 = sel_u32(r == 2, ge, g2)
        g3 = sel_u32(r == 3, ge, g3)
        g4 = sel_u32(r == 4, ge, g4)
        g5 = sel_u32(r == 5, ge, g5)
        g6 = sel_u32(r == 6, ge, g6)
        g7 = sel_u32(r == 7, ge, g7)
    gs = [g0, g1, g2, g3, g4, g5, g6, g7]
    ssum = Float32(0.0)
    ee = Int32(0)
    ew = Float32(1.0)                     # see top8_redux: a zero numerator sends the division to the slow path
    for r in cutlass.range_constexpr(TOPK):
        g = gs[r]
        jw = g >> 5
        b1 = (jw & Uint32(1)) != Uint32(0)
        b2 = (jw & Uint32(2)) != Uint32(0)
        s01 = sel_f32(b1, sigs[1], sigs[0])
        s23 = sel_f32(b1, sigs[3], sigs[2])
        s45 = sel_f32(b1, sigs[5], sigs[4])
        s67 = sel_f32(b1, sigs[7], sigs[6])
        s03 = sel_f32(b2, s23, s01)
        s47 = sel_f32(b2, s67, s45)
        sg_l = sel_f32((jw & Uint32(4)) != Uint32(0), s47, s03)
        sg = cute.arch.shuffle_sync(sg_l, (g & Uint32(31)).to(Int32))
        ssum = ssum + sg
        ee = sel_i32(lane == r, g.to(Int32), ee)
        ew = sel_f32(lane == r, sg, ew)
    return ee, ew * Float32(2.5) / ssum


@cute.jit
def top8_prefix(lane: Int32, scs, nrounds: Int32) -> Int32:
    """The first nrounds rounds of top8_redux (same keys, same tie-break); returns the last round's winner expert."""
    k = []
    for j in cutlass.range_constexpr(8):
        b = f32_bits(scs[j])
        k.append(sel_u32((b & Uint32(0x80000000)) != Uint32(0), ~b, b | Uint32(0x80000000)))
    k0 = k[0]
    k1 = k[1]
    k2 = k[2]
    k3 = k[3]
    k4 = k[4]
    k5 = k[5]
    k6 = k[6]
    k7 = k[7]
    lane_u = Uint32(lane)
    ge = Uint32(0)
    for r in cutlass.range(nrounds, unroll=1):
        if cutlass.const_expr(TOP8_LEAN):
            nf = Uint32(0xFFFF)
            lm = umax32(umax32(umax32(k0, k1), umax32(k2, k3)), umax32(umax32(k4, k5), umax32(k6, k7)))
            gm = Uint32(cute.arch.warp_redux_sync(lm, "umax"))
            if cutlass.const_expr(TOP8_BALLOT):
                c0 = sel_u32(k0 == gm, Uint32(0), Uint32(8))
                c1 = sel_u32(k1 == gm, Uint32(1), Uint32(8))
                c2 = sel_u32(k2 == gm, Uint32(2), Uint32(8))
                c3 = sel_u32(k3 == gm, Uint32(3), Uint32(8))
                c4 = sel_u32(k4 == gm, Uint32(4), Uint32(8))
                c5 = sel_u32(k5 == gm, Uint32(5), Uint32(8))
                c6 = sel_u32(k6 == gm, Uint32(6), Uint32(8))
                c7 = sel_u32(k7 == gm, Uint32(7), Uint32(8))
                hj = umin32(umin32(umin32(c0, c1), umin32(c2, c3)), umin32(umin32(c4, c5), umin32(c6, c7)))
                bal = cute.arch.vote_ballot_sync(hj < Uint32(8))
                owner = ctz32(bal)
                hj_o = Uint32(cute.arch.shuffle_sync(hj.to(Int32), owner))
                ge = Uint32(owner) * Uint32(8) + hj_o
            else:
                c0 = sel_u32(k0 == gm, e_of(lane_u, 0), nf)
                c1 = sel_u32(k1 == gm, e_of(lane_u, 1), nf)
                c2 = sel_u32(k2 == gm, e_of(lane_u, 2), nf)
                c3 = sel_u32(k3 == gm, e_of(lane_u, 3), nf)
                c4 = sel_u32(k4 == gm, e_of(lane_u, 4), nf)
                c5 = sel_u32(k5 == gm, e_of(lane_u, 5), nf)
                c6 = sel_u32(k6 == gm, e_of(lane_u, 6), nf)
                c7 = sel_u32(k7 == gm, e_of(lane_u, 7), nf)
                me = umin32(umin32(umin32(c0, c1), umin32(c2, c3)), umin32(umin32(c4, c5), umin32(c6, c7)))
                ge = Uint32(cute.arch.warp_redux_sync(me, "umin"))
        else:
            m01 = sel_u32(k1 > k0, k1, k0)
            m23 = sel_u32(k3 > k2, k3, k2)
            m45 = sel_u32(k5 > k4, k5, k4)
            m67 = sel_u32(k7 > k6, k7, k6)
            m03 = sel_u32(m23 > m01, m23, m01)
            m47 = sel_u32(m67 > m45, m67, m45)
            lm = sel_u32(m47 > m03, m47, m03)
            gm = Uint32(cute.arch.warp_redux_sync(lm, "umax"))
            me = Uint32(0xFFFF)
            me = sel_u32(k7 == gm, e_of(lane_u, 7), me)
            me = sel_u32(k6 == gm, e_of(lane_u, 6), me)
            me = sel_u32(k5 == gm, e_of(lane_u, 5), me)
            me = sel_u32(k4 == gm, e_of(lane_u, 4), me)
            me = sel_u32(k3 == gm, e_of(lane_u, 3), me)
            me = sel_u32(k2 == gm, e_of(lane_u, 2), me)
            me = sel_u32(k1 == gm, e_of(lane_u, 1), me)
            me = sel_u32(k0 == gm, e_of(lane_u, 0), me)
            ge = Uint32(cute.arch.warp_redux_sync(me, "umin"))
        jw = slot_of(ge)
        own = lane_of(ge) == lane_u
        k0 = sel_u32(own & (jw == Uint32(0)), Uint32(0), k0)
        k1 = sel_u32(own & (jw == Uint32(1)), Uint32(0), k1)
        k2 = sel_u32(own & (jw == Uint32(2)), Uint32(0), k2)
        k3 = sel_u32(own & (jw == Uint32(3)), Uint32(0), k3)
        k4 = sel_u32(own & (jw == Uint32(4)), Uint32(0), k4)
        k5 = sel_u32(own & (jw == Uint32(5)), Uint32(0), k5)
        k6 = sel_u32(own & (jw == Uint32(6)), Uint32(0), k6)
        k7 = sel_u32(own & (jw == Uint32(7)), Uint32(0), k7)
    return ge.to(Int32)


@cute.jit
def top8(lane: Int32, scs, sigs):
    if cutlass.const_expr(ROUTE_SORTED):
        return top8_sorted(lane, scs, sigs)
    else:
        return top8_redux(lane, scs, sigs)


@cute.jit
def warm_top8(lane: Int32, s_misc):
    """Instruction-cache warm-up: the top-8 on constant scores; the result is consumed by an opaque store."""
    lf = lane.to(Float32)
    sigs = []
    scs = []
    for j in cutlass.range_constexpr(8):
        sg = Float32(0.001 * (j + 1)) * lf
        sigs.append(sg)
        scs.append(sg + Float32(0.01 * (j + 1)))
    ee, wv = top8(lane, scs, sigs)
    if ee == Int32(-12345):
        s_misc[3] = ee


@cute.jit
def route_token_redux(t: Int32, lane: Int32, scs, sigs, gRoute: cute.Tensor, gRouteNext: cute.Tensor):
    """top8 + publication of token t's (expert, weight) pairs (the non-local routing scheme)."""
    ee, wv = top8(lane, scs, sigs)
    publish_route(t, lane, ee, wv, gRoute, gRouteNext)


@cute.jit
def route_local(t: Int32, lane: Int32, bias8, gSig: cute.Tensor, s_topk_e, s_topk_w, s_bitmap):
    """One warp routes token t from the published sigmoids: poll its 256 slots until none holds the sentinel
    (coherent loads, uniform exit via ballot), add the bias, exact top-8, and write (expert, bf16-rounded weight)
    into the CTA's own smem table (lanes 0..7) and OR the expert bitmap."""
    sigs = poll_logits(t, lane, gSig)
    scs = []
    for j in cutlass.range_constexpr(8):
        scs.append(sigs[j] + bias8[j])
    ikp("rt_sort")
    ee, wv = top8(lane, scs, sigs)
    ikq()
    if lane < TOPK:
        s_topk_e[t * TOPK + lane] = ee
        s_topk_w[t * TOPK + lane] = bf16_bits_to_f32(f32_to_bf16_bits(wv))
        cute.arch.atomic_or(s_bitmap + (ee >> 5), Int32(1) << (ee & 31))


@cute.jit
def route_gate(is_leader, lane: Int32, gFlags: cute.Tensor, nwarps: cutlass.Constexpr):
    """Local routing with ROUTE_CNT: the leader warp polls the router counter (one word) until all N_ROUTER router
    CTAs have published (relaxed loads + acquire fence), then the participating warps meet at named barrier 7."""
    if is_leader:
        v = cute.arch.load(gFlags.iterator + F_ROUTER, Int32, sem="relaxed", scope="gpu")
        while v < Int32(N_ROUTER):
            nanosleep(64)
            v = cute.arch.load(gFlags.iterator + F_ROUTER, Int32, sem="relaxed", scope="gpu")
        fence_acq_rel_gpu()
    cute.arch.barrier(barrier_id=7, number_of_threads=nwarps * 32)


@cute.jit
def build_table(tidx: Int32, M: cutlass.Constexpr, s_topk_e, s_bitmap, s_uniq_e, s_rank_of, s_umask, s_uslot, s_misc,
                table_mbar, s_scale, sc6) -> Int32:
    """Epilogue warps: unique-expert table from the (token, k) expert slots + bitmap in smem (bitmap complete after the
    first barrier): rank of each expert in the bitmap -> s_uniq_e / s_rank_of, per-expert token mask and per-token k
    slot; nu -> s_misc[0]; table_mbar released; the per-expert output scales -> s_scale. Returns nu."""
    cute.arch.barrier(barrier_id=2, number_of_threads=NUM_EPI_WARPS * 32)
    if cutlass.const_expr(M == 1 and EARLY_G1_M1):
        # winner order: unique expert u = the token's u-th winner (k slot u); nu = 8
        if tidx < TOPK:
            ee = s_topk_e[tidx]
            s_uniq_e[tidx] = ee
            s_rank_of[ee] = tidx
            s_umask[tidx] = Int32(1)
            s_uslot[2 * tidx] = tidx
            s_uslot[2 * tidx + 1] = Int32(0)
        if tidx == 0:
            s_misc[0] = Int32(TOPK)
            s_misc[1] = Int32(0)
    else:
        if tidx < TOPK * M:
            ee = s_topk_e[tidx]
            t = tidx // TOPK
            k = tidx % TOPK
            wsel = ee >> 5
            word = s_bitmap[wsel]
            rank = Int32(0)
            for wi in cutlass.range_constexpr(8):
                rank = rank + sel_i32(wi < wsel, cute.arch.popc(s_bitmap[wi]), Int32(0))
            rank = rank + cute.arch.popc(word & ((Int32(1) << (ee & 31)) - 1))
            s_uniq_e[rank] = ee
            s_rank_of[ee] = rank
            cute.arch.atomic_or(s_umask + rank, Int32(1) << t)
            cute.arch.atomic_or(s_uslot + (2 * rank + (t >> 3)), k << (4 * (t & 7)))
        if tidx == 0:
            nu0 = Int32(0)
            for wi in cutlass.range_constexpr(8):
                nu0 = nu0 + cute.arch.popc(s_bitmap[wi])
            s_misc[0] = nu0
            s_misc[1] = Int32(0)
    cute.arch.barrier(barrier_id=2, number_of_threads=NUM_EPI_WARPS * 32)
    if tidx == 0:
        cute.arch.mbarrier_arrive(table_mbar)
    nu = s_misc[0]
    # per-expert output scales (first needed by the G1 epilogue): loaded into registers at kernel entry (sc6)
    for i in cutlass.range_constexpr(3 * NE // (NUM_EPI_WARPS * 32)):
        s_scale[tidx + i * (NUM_EPI_WARPS * 32)] = sc6[i]
    cute.arch.barrier(barrier_id=2, number_of_threads=NUM_EPI_WARPS * 32)
    return nu


@dsl_user_op
def mma_bf16_16816(a0: Uint32, a1: Uint32, a2: Uint32, a3: Uint32, b0: Uint32, b1: Uint32,
                   c0: Float32, c1: Float32, c2: Float32, c3: Float32, *, loc=None, ip=None):
    """Warp-level mma.sync m16n8k16 (row.col) bf16 x bf16 -> fp32: D[16x8] = A[16x16] B[16x8] + C.
    Fragments (lane l, r = l // 4, q = l % 4): a0 = A[r][2q..2q+1], a1 = A[r+8][2q..], a2 = A[r][2q+8..],
    a3 = A[r+8][2q+8..]; b0 = B[2q..2q+1][r], b1 = B[2q+8..][r]; d0 = D[r][2q], d1 = D[r][2q+1], d2 = D[r+8][2q],
    d3 = D[r+8][2q+1]."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
                          [Uint32(a0).ir_value(loc=loc, ip=ip), Uint32(a1).ir_value(loc=loc, ip=ip),
                           Uint32(a2).ir_value(loc=loc, ip=ip), Uint32(a3).ir_value(loc=loc, ip=ip),
                           Uint32(b0).ir_value(loc=loc, ip=ip), Uint32(b1).ir_value(loc=loc, ip=ip),
                           Float32(c0).ir_value(loc=loc, ip=ip), Float32(c1).ir_value(loc=loc, ip=ip),
                           Float32(c2).ir_value(loc=loc, ip=ip), Float32(c3).ir_value(loc=loc, ip=ip)],
                          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
                          "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f", has_side_effects=False, is_align_stack=False,
                          asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@cute.jit
def part_sum(p) -> Float32:
    """Logit of one (token, expert) from its four K-quarter router partials, fixed summation order. A quarter not
    yet published holds all-ones bits (a NaN), which makes the sum NaN: the readers test that (is_finite_bits)."""
    a = ld_f32_relaxed(p)
    b = ld_f32_relaxed(p + MAXM * NE)
    c = ld_f32_relaxed(p + 2 * (MAXM * NE))
    d = ld_f32_relaxed(p + 3 * (MAXM * NE))
    return ((a + b) + c) + d


@cute.jit
def is_finite_bits(x: Float32) -> Boolean:
    return (f32_bits(x) & Uint32(0x7FFFFFFF)) <= Uint32(0x7F800000)


@cute.jit
def poll_logits(t: Int32, lane: Int32, gSig: cute.Tensor):
    """The 8 scores (experts lane + 32 j) of token t: poll until every slot is published (coherent loads, uniform
    exit via ballot). ROUTER_MMA: the sum of the 4 K-quarter partial logits, then the sigmoid; else the published
    sigmoid itself (sentinel -1.0)."""
    sg0 = Float32(0.0)
    sg1 = Float32(0.0)
    sg2 = Float32(0.0)
    sg3 = Float32(0.0)
    sg4 = Float32(0.0)
    sg5 = Float32(0.0)
    sg6 = Float32(0.0)
    sg7 = Float32(0.0)
    ready = Boolean(False)
    while not ready:
        base_p = gSig.iterator + (t * NE + lane)
        if cutlass.const_expr(ROUTER_MMA and EMAP_CONTIG):
            # experts 8 lane .. 8 lane + 7: two 16 B loads per K-quarter partial, summed in the fixed order 0 + 1 + 2 + 3
            base_c = gSig.iterator + (t * NE + lane * 8)
            pa = []
            pb = []
            for q in cutlass.range_constexpr(4):
                pa.append(ld_v4_f32_relaxed(base_c + q * (MAXM * NE)))
                pb.append(ld_v4_f32_relaxed(base_c + (q * (MAXM * NE) + 4)))
            sg0 = ((pa[0][0] + pa[1][0]) + pa[2][0]) + pa[3][0]
            sg1 = ((pa[0][1] + pa[1][1]) + pa[2][1]) + pa[3][1]
            sg2 = ((pa[0][2] + pa[1][2]) + pa[2][2]) + pa[3][2]
            sg3 = ((pa[0][3] + pa[1][3]) + pa[2][3]) + pa[3][3]
            sg4 = ((pb[0][0] + pb[1][0]) + pb[2][0]) + pb[3][0]
            sg5 = ((pb[0][1] + pb[1][1]) + pb[2][1]) + pb[3][1]
            sg6 = ((pb[0][2] + pb[1][2]) + pb[2][2]) + pb[3][2]
            sg7 = ((pb[0][3] + pb[1][3]) + pb[2][3]) + pb[3][3]
            okv = is_finite_bits(sg0) & is_finite_bits(sg1) & is_finite_bits(sg2) & is_finite_bits(sg3) & \
                  is_finite_bits(sg4) & is_finite_bits(sg5) & is_finite_bits(sg6) & is_finite_bits(sg7)
        elif cutlass.const_expr(ROUTER_MMA):
            sg0 = part_sum(base_p)
            sg1 = part_sum(base_p + 32)
            sg2 = part_sum(base_p + 64)
            sg3 = part_sum(base_p + 96)
            sg4 = part_sum(base_p + 128)
            sg5 = part_sum(base_p + 160)
            sg6 = part_sum(base_p + 192)
            sg7 = part_sum(base_p + 224)
            okv = is_finite_bits(sg0) & is_finite_bits(sg1) & is_finite_bits(sg2) & is_finite_bits(sg3) & \
                  is_finite_bits(sg4) & is_finite_bits(sg5) & is_finite_bits(sg6) & is_finite_bits(sg7)
        elif cutlass.const_expr(EMAP_CONTIG):
            base_c = gSig.iterator + (t * NE + lane * 8)
            sg0, sg1, sg2, sg3 = ld_v4_f32_relaxed(base_c)
            sg4, sg5, sg6, sg7 = ld_v4_f32_relaxed(base_c + 4)
            sent = Uint32(0xBF800000)
            okv = (f32_bits(sg0) != sent) & (f32_bits(sg1) != sent) & (f32_bits(sg2) != sent) & (f32_bits(sg3) != sent) & \
                  (f32_bits(sg4) != sent) & (f32_bits(sg5) != sent) & (f32_bits(sg6) != sent) & (f32_bits(sg7) != sent)
        else:
            sg0 = ld_f32_relaxed(base_p)
            sg1 = ld_f32_relaxed(base_p + 32)
            sg2 = ld_f32_relaxed(base_p + 64)
            sg3 = ld_f32_relaxed(base_p + 96)
            sg4 = ld_f32_relaxed(base_p + 128)
            sg5 = ld_f32_relaxed(base_p + 160)
            sg6 = ld_f32_relaxed(base_p + 192)
            sg7 = ld_f32_relaxed(base_p + 224)
            sent = Uint32(0xBF800000)                      # bits of -1.0: "not written yet"
            okv = (f32_bits(sg0) != sent) & (f32_bits(sg1) != sent) & (f32_bits(sg2) != sent) & (f32_bits(sg3) != sent) & \
                  (f32_bits(sg4) != sent) & (f32_bits(sg5) != sent) & (f32_bits(sg6) != sent) & (f32_bits(sg7) != sent)
        ballot = cute.arch.vote_ballot_sync(okv)
        ready = ballot == Int32(-1)
        if cutlass.const_expr(ROUTE_POLL_NS > 0):
            if not ready:
                nanosleep(ROUTE_POLL_NS)
    xs = [sg0, sg1, sg2, sg3, sg4, sg5, sg6, sg7]
    sigs = []
    for j in cutlass.range_constexpr(8):
        if cutlass.const_expr(ROUTER_MMA):
            sigs.append(rcp_ftz(Float32(1.0) + exp2_approx_ftz(-xs[j] * Float32(1.4426950408889634))))
        else:
            sigs.append(xs[j])
    return sigs


@dsl_user_op
def fence_acq_rel_gpu(*, loc=None, ip=None) -> None:
    """fence.acq_rel.gpu: orders this thread's prior memory operations before its later ones (release pattern with
    the plain stores that follow)."""
    llvm.inline_asm(None, [], "fence.acq_rel.gpu;", "", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def st_release_u32(ptr, v: Int32, *, loc=None, ip=None) -> None:
    """st.release.gpu.global.u32: publishes this thread's (and, after bar.warp.sync, the warp's) prior stores."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Int32(v).ir_value(loc=loc, ip=ip)],
                    "st.release.gpu.global.u32 [$0], $1;", "l,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def atom_add_relaxed_pred(ptr, v: Int32, pred: Int32, *, loc=None, ip=None) -> Int32:
    """Predicated (pred != 0) relaxed gpu-scope fetch-add; lanes with pred == 0 get 0. One asm block: the result has
    no scf.if join (a `if lane == 0:` around the atomic makes the DSL merge the value right after the atomic, which
    forces a scoreboard wait for the ~0.4 us round trip on the spot; here the first use is the consumer's)."""
    return Int32(llvm.inline_asm(T.i32(), [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                                            Int32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
                                 "{\n.reg .pred p;\nsetp.ne.s32 p, $3, 0;\nmov.u32 $0, 0;\n@p atom.relaxed.gpu.global.add.s32 $0, [$1], $2;\n}",
                                 "=r,l,r,r", has_side_effects=True, is_align_stack=False,
                                 asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def red_release_add_i32(ptr, v: Int32, *, loc=None, ip=None) -> None:
    """Fire-and-forget gpu-scope RELEASE add: publishes this thread's (and, after a CTA barrier, the CTA's) prior
    memory operations to whoever acquires the counter, without waiting for a return value."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Int32(v).ir_value(loc=loc, ip=ip)],
                    "red.release.gpu.global.add.s32 [$0], $1;", "l,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def red_add_f32(ptr, v: Float32, *, loc=None, ip=None) -> None:
    """Fire-and-forget fp32 atomic add (gpu scope, relaxed)."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Float32(v).ir_value(loc=loc, ip=ip)],
                    "red.global.add.f32 [$0], $1;", "l,f", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def red_add_v4_f32(ptr, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> None:
    """16-byte vector fp32 atomic add (sm_90+): one L2 atomic op for 4 consecutive floats."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip),
                           Float32(c).ir_value(loc=loc, ip=ip), Float32(d).ir_value(loc=loc, ip=ip)],
                    "red.global.add.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def red_add_v2_f32_pred(ptr, a: Float32, b: Float32, pred: Int32, *, loc=None, ip=None) -> None:
    """Predicated (pred != 0) 8-byte vector fp32 atomic add."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip),
                           Int32(pred).ir_value(loc=loc, ip=ip)],
                    "{\n.reg .pred p;\nsetp.ne.s32 p, $3, 0;\n@p red.global.add.v2.f32 [$0], {$1, $2};\n}",
                    "l,f,f,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def red_add_v4_f32_pred(ptr, a: Float32, b: Float32, c: Float32, d: Float32, pred: Int32, *, loc=None, ip=None) -> None:
    """Predicated (pred != 0) 16-byte vector fp32 atomic add."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip),
                           Float32(c).ir_value(loc=loc, ip=ip), Float32(d).ir_value(loc=loc, ip=ip),
                           Int32(pred).ir_value(loc=loc, ip=ip)],
                    "{\n.reg .pred p;\nsetp.ne.s32 p, $5, 0;\n@p red.global.add.v4.f32 [$0], {$1, $2, $3, $4};\n}",
                    "l,f,f,f,f,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def make_policy(kind: str, *, loc=None, ip=None) -> Int64:
    """createpolicy: 64-bit L2 cache policy for cp.async.bulk.tensor ... .L2::cache_hint."""
    if kind == "evict_first":
        asm = "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;"
    elif kind == "evict_last":
        asm = "createpolicy.fractional.L2::evict_last.b64 $0, 1.0;"
    else:
        asm = "createpolicy.fractional.L2::evict_normal.b64 $0, 1.0;"
    return Int64(llvm.inline_asm(T.i64(), [], asm, "=l", has_side_effects=False, is_align_stack=False,
                                 asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


def tma_load(atom, src, dst, bar, pol):
    """TMA load of a routed weight tile, with the L2 cache hint when TMA_POLICY != "none"."""
    if TMA_POLICY == "none":
        cute.copy(atom, src, dst, tma_bar_ptr=bar)
    else:
        cute.copy(atom, src, dst, tma_bar_ptr=bar, cache_policy=pol)


def tma_load_shared(atom, src, dst, bar, pol):
    """(solution) TMA load of a shared-expert weight tile under TMA_POLICY_SHARED."""
    if TMA_POLICY_SHARED == "none":
        cute.copy(atom, src, dst, tma_bar_ptr=bar)
    else:
        cute.copy(atom, src, dst, tma_bar_ptr=bar, cache_policy=pol)


@dsl_user_op
def globaltimer(*, loc=None, ip=None) -> Int64:
    """(solution) %globaltimer, ns, synchronized across the GPUs of a node (diagnostics)."""
    return Int64(llvm.inline_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", has_side_effects=True,
                                 is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def ld_u64_relaxed(ptr, *, loc=None, ip=None) -> Uint64:
    """ld.relaxed.gpu.global.u64: coherent 8-byte poll (single-copy atomic)."""
    return Uint64(llvm.inline_asm(T.i64(), [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr],
                                  "ld.relaxed.gpu.global.u64 $0, [$1];", "=l,l", has_side_effects=True, is_align_stack=False,
                                  asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def ld_f32_relaxed(ptr, *, loc=None, ip=None) -> Float32:
    """ld.relaxed.gpu.global.f32: coherent (L1-bypassing) poll of a value another CTA publishes."""
    return Float32(llvm.inline_asm(T.f32(), [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr],
                                   "ld.relaxed.gpu.global.f32 $0, [$1];", "=f,l", has_side_effects=True,
                                   is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def ld_v2_u32_relaxed(ptr, *, loc=None, ip=None):
    """ld.relaxed.gpu.global.v2.u32 (8-byte, single-copy atomic): coherent poll of a published (lo, hi) pair."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32()]),
                          [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr],
                          "ld.relaxed.gpu.global.v2.u32 {$0, $1}, [$2];", "=r,=r,l",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def bulk_prefetch_l2(ptr, nbytes: int, pol: Int64, *, loc=None, ip=None) -> None:
    """cp.async.bulk.prefetch.L2 [ptr], nbytes with an L2 cache-policy hint: fire-and-forget L2 fill (no smem)."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Int64(pol).ir_value(loc=loc, ip=ip)],
                    f"cp.async.bulk.prefetch.L2.global.L2::cache_hint [$0], {nbytes}, $1;", "l,l",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def prefetch_l2(ptr, *, loc=None, ip=None) -> None:
    """prefetch.global.L2 of one line (also walks the page table: TLB warm-up)."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr],
                    "prefetch.global.L2 [$0];", "l", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def ld_v4_f32(ptr, *, loc=None, ip=None):
    """16-byte global load -> 4 x Float32."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
                          [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr],
                          "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def st_u16_pred(ptr, v: Uint32, pred: Int32, *, loc=None, ip=None) -> None:
    """Predicated 16-bit store (pred != 0): no branch, so independent tokens interleave."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Uint32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
                    "{\n.reg .pred p;\nsetp.ne.s32 p, $2, 0;\n@p st.global.u16 [$0], $1;\n}", "l,r,r",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


def moe_router_operands(fa, fb, gPre, ta, tb, kb_h, M):
    if ROUTER_MMA:
        for c in range(RT_CHUNKS):
            kk_h = kb_h + c * 32
            fa.append(ld_v4_u32(gPre.iterator + (ta * HID + kk_h)))
            if M > 8:
                fb.append(ld_v4_u32(gPre.iterator + (tb * HID + kk_h)))
            else:
                fb.append((Uint32(0), Uint32(0), Uint32(0), Uint32(0)))       # rows 8..15 are padding: zero A rows
    return fa, fb


def moe_quant_operands(gPre, qrow, qrow_c, qt, M, NQB, QUANT_THREADS):
    qws = []
    qvalid = sel_i32((qrow >= 0) & (qrow < M), Int32(1), Int32(0))
    for r in range(NQB):
        blk = qt + r * QUANT_THREADS
        blkc = sel_i32(blk < 384, blk, Int32(383))          # duplicate load for a thread's missing block
        qa = ld_v4_u32_pred(gPre.iterator + (qrow_c * HID + blkc * 16), qvalid)
        qb = ld_v4_u32_pred(gPre.iterator + (qrow_c * HID + blkc * 16 + 8), qvalid)
        qws.append(qa + qb)
    return qws


@cute.jit
def g1_split(nu: Int32) -> Int32:
    """Split-K factor S of the G1 tiles for nu routed experts (see G1_SPLIT_BUDGET)."""
    s = Int32(1)
    for cand in (2, 3, 6):
        # (4 is excluded: 6 k-tiles per item would break the 4-stage alignment TICKET_WIDE relies on)
        if cutlass.const_expr(cand <= G1_SPLIT_MAX):
            s = sel_i32(4 * nu * cand <= Int32(G1_SPLIT_BUDGET), Int32(cand), s)
    if cutlass.const_expr(G1_SPLIT_OVER in (2, 3)):
        # (solution) over the budget even unsplit: split anyway (see G1_SPLIT_OVER)
        s = sel_i32(4 * nu > Int32(G1_SPLIT_BUDGET), Int32(G1_SPLIT_OVER), s)
    return s


@cute.jit
def g1_nkt(spl: Int32) -> Int32:
    """k-tiles per G1 item at split S (KT1 / S)."""
    nk = sel_i32(spl == 2, Int32(KT1 // 2), Int32(KT1))
    nk = sel_i32(spl == 3, Int32(KT1 // 3), nk)
    nk = sel_i32(spl == 4, Int32(KT1 // 4), nk)
    nk = sel_i32(spl == 6, Int32(KT1 // 6), nk)
    return nk


@cute.jit
def decode_item(idx: Int32, nu: Int32, spl: Int32, sd_last: cutlass.Constexpr, n_gu: cutlass.Constexpr):
    """Work-queue index -> (kind, j). Queue: GU | G1 | SD | tickets | FIN (sd_last: GU | G1 | tickets | SD | FIN).

    j is the item's index within its kind (G1: 4 * S per expert, item j = K split j % S of tile j // S;
    ticket: N_G2_PER_E per expert).
    """
    base_g1e = Int32(n_gu) + 4 * nu * spl
    if cutlass.const_expr(sd_last):
        base_ta = base_g1e
        base_sd = base_ta + N_G2_PER_E * nu
        base_fin = base_sd + Int32(N_SD)
    else:
        base_sd = base_g1e
        base_ta = base_sd + Int32(N_SD)
        base_fin = base_ta + N_G2_PER_E * nu
    total = base_fin + Int32(N_FIN)
    kind = Int32(K_EXIT)
    j = Int32(0)
    if idx < n_gu:
        kind = Int32(K_GU)
        j = idx
    elif idx < base_g1e:
        kind = Int32(K_G1)
        j = idx - n_gu
    elif idx >= base_fin:
        if idx < total:
            kind = Int32(K_FIN)
            j = idx - base_fin
    elif idx >= base_sd and idx < base_sd + N_SD:
        kind = Int32(K_SD)
        j = idx - base_sd
    else:
        kind = Int32(K_T)
        j = idx - base_ta
    return kind, j


@cute.jit
def quant_block(gPre: cute.Tensor, gXQb: cute.Tensor, gSFB1b: cute.Tensor, row: Int32, blk: Int32, act_scale_inv: Float32):
    """NVFP4-quantize 16 bf16 of pre[row, blk*16 : +16] with the static global scale
    (FlashInfer fp4_quantize semantics): e2m1 bytes -> gXQb, e4m3 scale -> 128x4-swizzled gSFB1b."""
    p0, p1, p2, p3 = ld_v4_u32(gPre.iterator + (row * HID + blk * 16))
    p4, p5, p6, p7 = ld_v4_u32(gPre.iterator + (row * HID + blk * 16 + 8))
    ps = (p0, p1, p2, p3, p4, p5, p6, p7)
    xv = []
    amax = Float32(0.0)
    for j in cutlass.range_constexpr(8):
        lo = bf16x2_lo(ps[j])
        hi = bf16x2_hi(ps[j])
        xv.append(lo)
        xv.append(hi)
        amax = cute.arch.fmax(amax, cmath.absf(lo))
        amax = cute.arch.fmax(amax, cmath.absf(hi))
    sfv = act_scale_inv * (amax * rcp_ftz(Float32(6.0)))
    sfbits = cvt_e4m3_bits(sfv)
    sf_f = e4m3_bits_to_f32(sfbits)
    scale = Float32(0.0)
    if amax != Float32(0.0):
        scale = rcp_ftz(sf_f * rcp_ftz(act_scale_inv))
    qword = Uint64(0)
    for j in cutlass.range_constexpr(8):
        b = cvt_e2m1x2(xv[2 * j] * scale, xv[2 * j + 1] * scale)
        qword = qword | (b.to(Uint64) << (8 * j))
    st_u64(gXQb.iterator + (row * (HID // 2) + blk * 8), qword)
    st_u8(gSFB1b.iterator + ((blk // 4) * 512 + row * 16 + (blk % 4)), sfbits)


@cute.jit
def quant_words(gXQb: cute.Tensor, gSFB1b: cute.Tensor, row: Int32, blk: Int32, ps, act_scale_inv: Float32):
    """The quantization math of quant_block on 8 loaded words (16 bf16)."""
    xv = []
    amax = Float32(0.0)
    for j in cutlass.range_constexpr(8):
        lo = bf16x2_lo(ps[j])
        hi = bf16x2_hi(ps[j])
        xv.append(lo)
        xv.append(hi)
        amax = cute.arch.fmax(amax, cmath.absf(lo))
        amax = cute.arch.fmax(amax, cmath.absf(hi))
    sfv = act_scale_inv * (amax * rcp_ftz(Float32(6.0)))
    sfbits = cvt_e4m3_bits(sfv)
    sf_f = e4m3_bits_to_f32(sfbits)
    scale = Float32(0.0)
    if amax != Float32(0.0):
        scale = rcp_ftz(sf_f * rcp_ftz(act_scale_inv))
    qword = Uint64(0)
    for j in cutlass.range_constexpr(8):
        b = cvt_e2m1x2(xv[2 * j] * scale, xv[2 * j + 1] * scale)
        qword = qword | (b.to(Uint64) << (8 * j))
    st_u64(gXQb.iterator + (row * (HID // 2) + blk * 8), qword)
    st_u8(gSFB1b.iterator + ((blk // 4) * 512 + row * 16 + (blk % 4)), sfbits)


@cute.jit
def finalize_block(rb: Int32, M: cutlass.Constexpr, tq: Int32, nthr: cutlass.Constexpr, gAcc: cute.Tensor, gOut: cute.Tensor,
                   mc_base: Int64, push: cutlass.Constexpr, gStamp: cute.Tensor, timing: cutlass.Constexpr,
                   lc_base: Int64, push_local: cutlass.Constexpr):
    """hidden[:, 512 rb : +512] = bf16(acc) and re-zero acc, on nthr threads (tq = this thread's index): thread tq takes
    columns 4 * (tq + nthr * q); all of a thread's loads are in flight together. push (solution): the same BF16 words,
    sanitized (-0.0 -> +0.0), are also multicast into the all-reduce seam's slot buffer at the byte address
    mc_base + 2 * (t * HID + col) -- this rank's slot on every rank (allreduce_norm.SeamBuffers.push_base)."""
    gz = cute.recast_ptr(gAcc.iterator, dtype=Uint32)
    NQ = (ROWBLK * 128) // (4 * nthr)
    av = []
    for t in cutlass.range_constexpr(M):
        for q in cutlass.range_constexpr(NQ):
            av.append(ld_v4_f32(gAcc.iterator + (t * HID + rb * (ROWBLK * 128) + (tq + nthr * q) * 4)))
    for t in cutlass.range_constexpr(M):
        for q in cutlass.range_constexpr(NQ):
            a0, a1, a2, a3 = av[t * NQ + q]
            col = rb * (ROWBLK * 128) + (tq + nthr * q) * 4
            w01 = pack_bf16x2(a0, a1)
            w23 = pack_bf16x2(a2, a3)
            st_v2_u32(gOut.iterator + (t * HID + col), w01, w23)
            if cutlass.const_expr(push):
                if cutlass.const_expr(PUSH16):
                    # lanes (2i, 2i+1) hold columns 8i..8i+3 and 8i+4..8i+7: the even lane pushes the pair's 16 bytes
                    # with ONE multicast store (half the NVLink packets of the 8-byte form)
                    o01 = Uint32(cute.arch.shuffle_sync_down(w01.to(Int32), 1))
                    o23 = Uint32(cute.arch.shuffle_sync_down(w23.to(Int32), 1))
                    if (tq & 1) == 0:
                        multimem_st_v4_addr(mc_base + Int64(2) * (t * HID + col).to(Int64),
                                            sanitize_bf16x2(w01), sanitize_bf16x2(w23),
                                            sanitize_bf16x2(o01), sanitize_bf16x2(o23))
                else:
                    multimem_st_v2_addr(mc_base + Int64(2) * (t * HID + col).to(Int64),
                                        sanitize_bf16x2(w01), sanitize_bf16x2(w23))
                if cutlass.const_expr(push_local):
                    # (solution) the same sanitized words into this rank's LOCAL own-copy buffer (plain store: visible
                    # to the seam's poll in ~0.5 us, no multicast round trip)
                    st_v2_u32_addr(lc_base + Int64(2) * (t * HID + col).to(Int64), sanitize_bf16x2(w01), sanitize_bf16x2(w23))
            st_v4_u32(gz + (t * HID + col), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
    if cutlass.const_expr(timing):
        if tq == 0:
            gStamp[rb] = globaltimer()


SEAM_THREADS = 192        # (solution) seam threads per row CTA: 6 warps x 4 chunks of 16 B = 6144 BF16
SEAM_W = 8                # ranks
SEAM_SLOT = 16 * HID      # elements between two ranks' slots (MAXR = 16 rows)
SEAM_SENT = 0x80008000    # two BF16 -0.0: the slot's "not written" pattern


@dsl_user_op
def ld_v4_u32_relaxed(ptr, *, loc=None, ip=None):
    """(solution) ld.relaxed.gpu.global.v4.u32: L2-coherent 16-byte poll of words a remote rank writes."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
                          [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr],
                          "ld.relaxed.gpu.global.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def st_v4_u32_relaxed(ptr, a: Uint32, b: Uint32, c: Uint32, d: Uint32, *, loc=None, ip=None) -> None:
    """(solution) st.relaxed.gpu.global.v4.u32: the sentinel refill of a chunk a remote rank overwrites later."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip),
                           Uint32(c).ir_value(loc=loc, ip=ip), Uint32(d).ir_value(loc=loc, ip=ip)],
                    "st.relaxed.gpu.global.v4.u32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def word_has_sentinel(w: Uint32, *, loc=None, ip=None) -> Uint32:
    """(solution) 1 if either BF16 half of the word is the sentinel 0x8000, else 0."""
    return Uint32(llvm.inline_asm(
        T.i32(), [Uint32(w).ir_value(loc=loc, ip=ip)],
        "{\n.reg .pred p, q;\n.reg .b32 lo, hi;\nand.b32 lo, $1, 0xffff;\nand.b32 hi, $1, 0xffff0000;\n"
        "setp.eq.u32 p, lo, 0x8000;\nsetp.eq.u32 q, hi, 0x80000000;\nor.pred p, p, q;\nselp.u32 $0, 1, 0, p;\n}",
        "=r,r", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@cute.jit
def seam_row(row: Int32, tidx: Int32, gSlots: cute.Tensor, gRes: cute.Tensor, gGamma: cute.Tensor, gNorm: cute.Tensor,
             gNRes: cute.Tensor, s_part, eps: Float32):
    """(solution) The all-reduce + residual + RMSNorm seam for one row on SEAM_THREADS threads of a CTA (the other
    warps only take part in the CTA barriers). See MoeKernel.kernel's tail."""
    CH = HID // 8 // SEAM_THREADS                              # 16-byte chunks per thread (4)
    active = tidx < SEAM_THREADS
    tq = sel_i32(active, tidx, Int32(0))
    roff = row * HID
    acc = [Float32(0.0)] * (CH * 8)
    sumsq = Float32(0.0)
    for c in cutlass.range_constexpr(CH):
        col = (c * SEAM_THREADS + tq) * 8
        r0, r1, r2, r3 = ld_v4_u32(gRes.iterator + (roff + col))
        vals = cute.make_rmem_tensor((SEAM_W * 4,), Uint32)
        if active:
            bad = Uint32(1)
            while bad != 0:
                bad = Uint32(0)
                for sl in cutlass.range_constexpr(SEAM_W):
                    v0, v1, v2, v3 = ld_v4_u32_relaxed(gSlots.iterator + (sl * SEAM_SLOT + roff + col))
                    vals[sl * 4 + 0] = v0
                    vals[sl * 4 + 1] = v1
                    vals[sl * 4 + 2] = v2
                    vals[sl * 4 + 3] = v3
                    bad = bad | word_has_sentinel(v0) | word_has_sentinel(v1) | word_has_sentinel(v2) | word_has_sentinel(v3)
                if bad != 0:
                    nanosleep(100)
        rw = (r0, r1, r2, r3)
        ws = []
        for j in cutlass.range_constexpr(4):
            al = bf16x2_lo(rw[j])
            ah = bf16x2_hi(rw[j])
            for sl in cutlass.range_constexpr(SEAM_W):
                xw = vals[sl * 4 + j]
                al = al + bf16x2_lo(xw)
                ah = ah + bf16x2_hi(xw)
            acc[c * 8 + 2 * j] = al
            acc[c * 8 + 2 * j + 1] = ah
            sumsq = sumsq + al * al + ah * ah
            ws.append(pack_bf16x2(al, ah))
        if active:
            st_v4_u32(gNRes.iterator + (roff + col), ws[0], ws[1], ws[2], ws[3])
            for sl in cutlass.range_constexpr(SEAM_W):
                st_v4_u32_relaxed(gSlots.iterator + (sl * SEAM_SLOT + roff + col),
                                  Uint32(SEAM_SENT), Uint32(SEAM_SENT), Uint32(SEAM_SENT), Uint32(SEAM_SENT))
    # block sum over the active warps (the inactive ones contribute 0)
    if not active:
        sumsq = Float32(0.0)
    for off in cutlass.range_constexpr(5):
        sumsq = sumsq + cute.arch.shuffle_sync_bfly(sumsq, 1 << off)
    wi = tidx // 32
    cute.arch.barrier()
    if (tidx % 32) == 0:
        s_part[wi] = sumsq
    cute.arch.barrier()
    total = Float32(0.0)
    for w in cutlass.range_constexpr(THREADS // 32):
        total = total + s_part[w]
    rstd = cute.math.rsqrt(total / Float32(float(HID)) + eps)
    for c in cutlass.range_constexpr(CH):
        col = (c * SEAM_THREADS + tq) * 8
        g0, g1, g2, g3 = ld_v4_u32(gGamma.iterator + col)
        gw = (g0, g1, g2, g3)
        ws = []
        for j in cutlass.range_constexpr(4):
            ws.append(pack_bf16x2(acc[c * 8 + 2 * j] * rstd * bf16x2_lo(gw[j]), acc[c * 8 + 2 * j + 1] * rstd * bf16x2_hi(gw[j])))
        if active:
            st_v4_u32(gNorm.iterator + (roff + col), ws[0], ws[1], ws[2], ws[3])


@cute.jit
def spin_load_geq(flag_ptr, target: Int32) -> Int32:
    """Acquire spin until *flag_ptr >= target; returns the observed value."""
    v = cute.arch.load(flag_ptr, Int32, sem="acquire", scope="gpu")
    if cutlass.const_expr(POLL_WAYS == 1):
        while v < target:
            nanosleep(128)
            v = cute.arch.load(flag_ptr, Int32, sem="acquire", scope="gpu")
    else:
        # two loads in flight, staggered: a sample every half round trip (each check stalls on its own load only)
        nanosleep(POLL_STAGGER_NS)
        v1 = cute.arch.load(flag_ptr, Int32, sem="acquire", scope="gpu")
        done = Boolean(False)
        while not done:
            if v >= target:
                done = Boolean(True)
            else:
                v = cute.arch.load(flag_ptr, Int32, sem="acquire", scope="gpu")
            if v1 >= target:
                done = Boolean(True)
                v = v1
            else:
                v1 = cute.arch.load(flag_ptr, Int32, sem="acquire", scope="gpu")
    return v


@cute.jit
def spin_wait_geq(flag_ptr, target: Int32):
    """Single-thread acquire spin until *flag_ptr >= target."""
    if cutlass.const_expr(POLL_WAYS == 1):
        done = Boolean(False)
        while not done:
            v = cute.arch.load(flag_ptr, Int32, sem="acquire", scope="gpu")
            if v >= target:
                done = Boolean(True)
            else:
                nanosleep(128)
    else:
        v0 = cute.arch.load(flag_ptr, Int32, sem="acquire", scope="gpu")
        nanosleep(POLL_STAGGER_NS)
        v1 = cute.arch.load(flag_ptr, Int32, sem="acquire", scope="gpu")
        done = Boolean(False)
        while not done:
            if v0 >= target:
                done = Boolean(True)
            else:
                v0 = cute.arch.load(flag_ptr, Int32, sem="acquire", scope="gpu")
            if v1 >= target:
                done = Boolean(True)
            else:
                v1 = cute.arch.load(flag_ptr, Int32, sem="acquire", scope="gpu")


def tma_parts(self, t_a1, t_sfa1, t_a2, t_a2w, t_sfa2w, t_sfa2, t_xq, t_sfb1, t_aq, t_aqsf, t_wgu, t_pre, t_wd, t_act,
              tiled_mma4, tiled_mma4_sfb, tiled_mmab, sA4, sB4, sSFA, sSFB, sAb, sBb, sA4w, sSFAw, sB4b, sSFBb,
              tma_a1, tma_sfa1, tma_a2, tma_sfa2, tma_a2w, tma_sfa2w, tma_xq, tma_sfb1, tma_aq, tma_aqsf, tma_wgu,
              tma_pre, tma_wd, tma_act,
              t_a1k, t_sfa1k, t_xqk, t_sfb1k, sA4k, sSFAk, sB4k, sSFBk, tma_a1k, tma_sfa1k, tma_xqk, tma_sfb1k):
    """The TMA warp's global / smem partitions of every operand (~0.4 us of once-executed, cold-fetched address
    arithmetic): PART_TMA_ONLY runs it on the TMA warp alone, after the CTA sync, so the routing warps start their
    poll + sort that much earlier (the TMA warp waits for the routing table anyway)."""
    gA1 = cute.local_tile(t_a1, cute.slice_(self.tiler4, (None, 0, None)), (None, None, None))
    gSFA1 = cute.local_tile(t_sfa1, cute.slice_(self.tiler4, (None, 0, None)), (None, None, None))
    gA2 = cute.local_tile(t_a2, cute.slice_(self.tiler4, (None, 0, None)), (None, None, None))
    gA2w = cute.local_tile(t_a2w, cute.slice_(self.tiler4w, (None, 0, None)), (None, None, None))
    gSFA2w = cute.local_tile(t_sfa2w, cute.slice_(self.tiler4sw, (None, 0, None)), (None, None, None))
    gSFA2 = cute.local_tile(t_sfa2, cute.slice_(self.tiler4, (None, 0, None)), (None, None, None))
    gXQ = cute.local_tile(t_xq, cute.slice_(self.tiler4, (0, None, None)), (None, None, None))
    gSFB1 = cute.local_tile(t_sfb1, cute.slice_(self.tiler4_sfb, (0, None, None)), (None, None, None))
    gAQ = cute.local_tile(t_aq, cute.slice_(self.tiler4, (0, None, None)), (None, None, None))
    gAQSF = cute.local_tile(t_aqsf, cute.slice_(self.tiler4_sfb, (0, None, None)), (None, None, None))
    gWGU = cute.local_tile(t_wgu, cute.slice_(self.tilerb, (None, 0, None)), (None, None, None))
    gPRE = cute.local_tile(t_pre, cute.slice_(self.tilerb, (0, None, None)), (None, None, None))
    gWD = cute.local_tile(t_wd, cute.slice_(self.tilerb, (None, 0, None)), (None, None, None))
    gACT = cute.local_tile(t_act, cute.slice_(self.tilerb, (0, None, None)), (None, None, None))

    thr4 = tiled_mma4.get_slice(0)
    thr4s = tiled_mma4_sfb.get_slice(0)
    thrb = tiled_mmab.get_slice(0)
    one = cute.make_layout(1)

    tCgA1 = thr4.partition_A(gA1)
    tCgSFA1 = thr4.partition_A(gSFA1)
    tCgA2 = thr4.partition_A(gA2)
    tCgA2w = thr4.partition_A(gA2w)
    tCgSFA2w = thr4.partition_A(gSFA2w)
    tCgSFA2 = thr4.partition_A(gSFA2)
    tCgXQ = thr4.partition_B(gXQ)
    tCgSFB1 = thr4s.partition_B(gSFB1)
    tCgAQ = thr4.partition_B(gAQ)
    tCgAQSF = thr4s.partition_B(gAQSF)
    tCgWGU = thrb.partition_A(gWGU)
    tCgPRE = thrb.partition_B(gPRE)
    tCgWD = thrb.partition_A(gWD)
    tCgACT = thrb.partition_B(gACT)

    sA4_g = cute.group_modes(sA4, 0, 3)
    sB4_g = cute.group_modes(sB4, 0, 3)
    sSFA_g = cute.group_modes(sSFA, 0, 3)
    sSFB_g = cute.group_modes(sSFB, 0, 3)
    sAb_g = cute.group_modes(sAb, 0, 3)
    sBb_g = cute.group_modes(sBb, 0, 3)

    tAsA1, tAgA1 = cpasync.tma_partition(tma_a1, 0, one, sA4_g, cute.group_modes(tCgA1, 0, 3))
    tAsSFA1, tAgSFA1 = cpasync.tma_partition(tma_sfa1, 0, one, sSFA_g, cute.group_modes(tCgSFA1, 0, 3))
    tAsSFA1 = cute.filter_zeros(tAsSFA1)
    tAgSFA1 = cute.filter_zeros(tAgSFA1)
    tAsA2, tAgA2 = cpasync.tma_partition(tma_a2, 0, one, sA4_g, cute.group_modes(tCgA2, 0, 3))
    tAsA2w, tAgA2w = cpasync.tma_partition(tma_a2w, 0, one, cute.group_modes(sA4w, 0, 3), cute.group_modes(tCgA2w, 0, 3))
    tAsSFA2w, tAgSFA2w = cpasync.tma_partition(tma_sfa2w, 0, one, cute.group_modes(sSFAw, 0, 3), cute.group_modes(tCgSFA2w, 0, 3))
    tAsSFA2w = cute.filter_zeros(tAsSFA2w)
    tAgSFA2w = cute.filter_zeros(tAgSFA2w)
    tAsSFA2, tAgSFA2 = cpasync.tma_partition(tma_sfa2, 0, one, sSFA_g, cute.group_modes(tCgSFA2, 0, 3))
    tAsSFA2 = cute.filter_zeros(tAsSFA2)
    tAgSFA2 = cute.filter_zeros(tAgSFA2)
    tBsXQ, tBgXQ = cpasync.tma_partition(tma_xq, 0, one, sB4_g, cute.group_modes(tCgXQ, 0, 3))
    tBsSFB1, tBgSFB1 = cpasync.tma_partition(tma_sfb1, 0, one, sSFB_g, cute.group_modes(tCgSFB1, 0, 3))
    tBsSFB1 = cute.filter_zeros(tBsSFB1)
    tBgSFB1 = cute.filter_zeros(tBgSFB1)
    tBsAQ, tBgAQ = cpasync.tma_partition(tma_aq, 0, one, cute.group_modes(sB4b, 0, 3), cute.group_modes(tCgAQ, 0, 3))
    tBsAQSF, tBgAQSF = cpasync.tma_partition(tma_aqsf, 0, one, cute.group_modes(sSFBb, 0, 3), cute.group_modes(tCgAQSF, 0, 3))
    tBsAQSF = cute.filter_zeros(tBsAQSF)
    tBgAQSF = cute.filter_zeros(tBgAQSF)
    tAsWGU, tAgWGU = cpasync.tma_partition(tma_wgu, 0, one, sAb_g, cute.group_modes(tCgWGU, 0, 3))
    tBsPRE, tBgPRE = cpasync.tma_partition(tma_pre, 0, one, sBb_g, cute.group_modes(tCgPRE, 0, 3))
    tAsWD, tAgWD = cpasync.tma_partition(tma_wd, 0, one, sAb_g, cute.group_modes(tCgWD, 0, 3))
    tBsACT, tBgACT = cpasync.tma_partition(tma_act, 0, one, sBb_g, cute.group_modes(tCgACT, 0, 3))
    # K-wide G1 partitions: A / B by the rank-3 tiler (TMA, mt, 1, kk4, e) / (TMA, 0, 0, kk4, 0); scales via the MMA
    # partition of the K-wide tiler (TMA, mt, kk4, e) / (TMA, 0, kk4, 0)
    gA1k = cute.local_tile(t_a1k, (128, 256, G1_WIDE), (None, None, None, None))
    gXQk = cute.local_tile(t_xqk, (MAXM, 256, G1_WIDE), (None, None, None, None))
    gSFA1k = cute.local_tile(t_sfa1k, cute.slice_(self.tiler4k, (None, 0, None)), (None, None, None))
    gSFB1k = cute.local_tile(t_sfb1k, cute.slice_(self.tiler4k_sfb, (0, None, None)), (None, None, None))
    tCgSFA1k = thr4.partition_A(gSFA1k)
    tCgSFB1k = thr4s.partition_B(gSFB1k)
    tAsA1k, tAgA1k = cpasync.tma_partition(tma_a1k, 0, one, cute.group_modes(sA4k, 0, 3), cute.group_modes(gA1k, 0, 3))
    tBsXQk, tBgXQk = cpasync.tma_partition(tma_xqk, 0, one, cute.group_modes(sB4k, 0, 3), cute.group_modes(gXQk, 0, 3))
    tAsSFA1k, tAgSFA1k = cpasync.tma_partition(tma_sfa1k, 0, one, cute.group_modes(sSFAk, 0, 3), cute.group_modes(tCgSFA1k, 0, 3))
    tAsSFA1k = cute.filter_zeros(tAsSFA1k)
    tAgSFA1k = cute.filter_zeros(tAgSFA1k)
    tBsSFB1k, tBgSFB1k = cpasync.tma_partition(tma_sfb1k, 0, one, cute.group_modes(sSFBk, 0, 3), cute.group_modes(tCgSFB1k, 0, 3))
    tBsSFB1k = cute.filter_zeros(tBsSFB1k)
    tBgSFB1k = cute.filter_zeros(tBgSFB1k)
    return (tAsA1, tAgA1, tAsSFA1, tAgSFA1, tAsA2, tAgA2, tAsA2w, tAgA2w, tAsSFA2w, tAgSFA2w, tAsSFA2, tAgSFA2, tBsXQ, tBgXQ, tBsSFB1, tBgSFB1, tBsAQ, tBgAQ, tBsAQSF, tBgAQSF, tAsWGU, tAgWGU, tBsPRE, tBgPRE, tAsWD, tAgWD, tBsACT, tBgACT,
            tAsA1k, tAgA1k, tAsSFA1k, tAgSFA1k, tBsXQk, tBgXQk, tBsSFB1k, tBgSFB1k)


# ----------------------------------------------------------------------------- the kernel
class MoeKernel:
    def __init__(self, num_sms: int, M: int, push: bool = False, seam: bool = False, seam_eps: float = 1e-5,
                 timing: bool = False, ready_wait: bool = False, push_local: bool = False):
        self.num_sms = num_sms
        self.M = M                            # token rows (compile-time; one object per M)
        self.push = bool(push)                # (solution) the finalize multicasts `hidden` into the seam's slot buffer
        self.push_local = bool(push_local)    # (solution) ... and plain-stores it into the seam's local own-copy buffer
        self.seam, self.seam_eps = bool(seam), float(seam_eps)   # (solution) the fused next-layer input seam (kernel tail)
        self.timing = bool(timing)            # (solution) diagnostic: %globaltimer stamps of the finalize pushes
        self.ready_wait = bool(ready_wait)    # (solution) wait on the seam's ready counter instead of griddepcontrol.wait
        assert not GU_PRE or STATIC_FIRST, 'GU_PRE: the first queue item of CTA b is item b'
        # CTAs [QBASE, QBASE + M) quantize and route token (bidx - QBASE); CTAs >= 128
        # have no router experts, so on a 148-SM part this work leaves the router CTAs alone.
        self.QBASE = 128 if num_sms >= 128 + M else num_sms - M
        # local-routing token assignment (plain Python: generator expressions inside the kernel body are not
        # re-traceable by the DSL on a second compile in the same process)
        rt = ROUTE_PRESETS[ROUTE_ASSIGN]
        self.route_tokens = {w: [t for t in toks if t < M] for w, toks in rt.items()}
        self.tma_routes = len(self.route_tokens[TMA_WARP]) > 0
        self.route_nwarps = 6 + (1 if self.tma_routes else 0)
        self.epi_rounds = max(len(self.route_tokens[w]) for w in range(NUM_EPI_WARPS))
        self.tiler4 = (128, MAXM, 256)        # NVFP4 GEMMs: k-tile of 256 elements
        self.tiler4_sfb = (128, 128, 256)
        self.tiler4k = (128, MAXM, 256 * G1_WIDE)      # K-wide G1 stages (G1_WIDE k-tiles per TMA box)
        self.tiler4k_sfb = (128, 128, 256 * G1_WIDE)
        self.tilerb = (128, MAXM, 64)         # bf16 GEMMs: k-tile of 64 elements

    # ------------------------------------------------------------------ host
    @cute.jit
    def __call__(
        self,
        pre_ptr: cute.Pointer, rw_ptr: cute.Pointer, bias_ptr: cute.Pointer, asi_ptr: cute.Pointer,
        a1_ptr: cute.Pointer, sfa1_ptr: cute.Pointer, a2_ptr: cute.Pointer, sfa2_ptr: cute.Pointer,
        s1_ptr: cute.Pointer, s1g_ptr: cute.Pointer, s2_ptr: cute.Pointer,
        wgu_ptr: cute.Pointer, wd_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        xq_ptr: cute.Pointer, sfb1_ptr: cute.Pointer, sig_ptr: cute.Pointer,
        aq_ptr: cute.Pointer, aqsf_ptr: cute.Pointer, proj_ptr: cute.Pointer, act_ptr: cute.Pointer,
        acc_ptr: cute.Pointer, g1p_ptr: cute.Pointer, flags_ptr: cute.Pointer,
        gup_ptr: cute.Pointer, shr_ptr: cute.Pointer, route_ptr: cute.Pointer,
        aqf_ptr: cute.Pointer, aqw_ptr: cute.Pointer, cnt_ptr: cute.Pointer, mc_base: Int64,
        slots_ptr: cute.Pointer, sres_ptr: cute.Pointer, sgamma_ptr: cute.Pointer, snorm_ptr: cute.Pointer,
        snres_ptr: cute.Pointer, stamp_ptr: cute.Pointer, ready_ptr: cute.Pointer, lc_base: Int64,
        stream: cuda.CUstream,
    ):
        M = self.M
        tiled_mma4 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            Float4E2M1FN, Float4E2M1FN, OperandMajorMode.K, OperandMajorMode.K,
            Float8E4M3FN, 16, tcgen05.CtaGroup.ONE, (128, MAXM))
        tiled_mma4_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            Float4E2M1FN, Float4E2M1FN, OperandMajorMode.K, OperandMajorMode.K,
            Float8E4M3FN, 16, tcgen05.CtaGroup.ONE, (128, 128))
        opb = tcgen05.MmaF16BF16Op(BFloat16, Float32, (128, MAXM, 16), tcgen05.CtaGroup.ONE,
                                   tcgen05.OperandSource.SMEM, OperandMajorMode.K, OperandMajorMode.K)
        tiled_mmab = cute.make_tiled_mma(opb)

        a4_layout = sm100_utils.make_smem_layout_a(tiled_mma4, self.tiler4, Float4E2M1FN, STAGES)
        b4_layout = sm100_utils.make_smem_layout_b(tiled_mma4, self.tiler4, Float4E2M1FN, STAGES)
        b4_layout2 = sm100_utils.make_smem_layout_b(tiled_mma4, self.tiler4, Float4E2M1FN, 2)
        sfa_layout = bsl.make_smem_layout_sfa(tiled_mma4, self.tiler4, 16, STAGES)
        sfb_layout = bsl.make_smem_layout_sfb(tiled_mma4, self.tiler4, 16, STAGES)
        sfb_layout2 = bsl.make_smem_layout_sfb(tiled_mma4, self.tiler4, 16, 2)
        ab_layout = sm100_utils.make_smem_layout_a(tiled_mmab, self.tilerb, BFloat16, STAGES)
        bb_layout = sm100_utils.make_smem_layout_b(tiled_mmab, self.tilerb, BFloat16, STAGES)

        # ---- global tensors
        mA1 = cute.make_tensor(a1_ptr, cute.make_layout((2 * INTER, HID, NE), stride=(HID, 1, 2 * INTER * HID)))
        mSFA1 = cute.make_tensor(sfa1_ptr, bsl.tile_atom_to_shape_SF((2 * INTER, HID, NE), 16))
        mA2 = cute.make_tensor(a2_ptr, cute.make_layout((HID, INTER, NE), stride=(INTER, 1, HID * INTER)))
        mSFA2 = cute.make_tensor(sfa2_ptr, bsl.tile_atom_to_shape_SF((HID, INTER, NE), 16))
        mXQ = cute.make_tensor(xq_ptr, cute.make_layout((MAXM, HID, 1), stride=(HID, 1, MAXM * HID)))
        mSFB1 = cute.make_tensor(sfb1_ptr, bsl.tile_atom_to_shape_SF((128, HID, 1), 16))
        mAQ = cute.make_tensor(aq_ptr, cute.make_layout((MAXM, INTER, NE), stride=(INTER, 1, MAXM * INTER)))
        mAQSF = cute.make_tensor(aqsf_ptr, bsl.tile_atom_to_shape_SF((128, INTER, NE), 16))
        mWGU = cute.make_tensor(wgu_ptr, cute.make_layout((2 * INTER, HID, 1), stride=(HID, 1, 2 * INTER * HID)))
        mPRE = cute.make_tensor(pre_ptr, cute.make_layout((M, HID, 1), stride=(HID, 1, M * HID)))
        mWD = cute.make_tensor(wd_ptr, cute.make_layout((HID, INTER, 1), stride=(INTER, 1, HID * INTER)))
        mACT = cute.make_tensor(act_ptr, cute.make_layout((MAXM, INTER, 1), stride=(INTER, 1, MAXM * INTER)))

        op = cpasync.CopyBulkTensorTileG2SOp()
        cl = (1, 1, 1, 1)
        a4_l0 = cute.slice_(a4_layout, (None, None, None, 0))
        b4_l0 = cute.slice_(b4_layout, (None, None, None, 0))
        sfa_l0 = cute.slice_(sfa_layout, (None, None, None, 0))
        sfb_l0 = cute.slice_(sfb_layout, (None, None, None, 0))
        ab_l0 = cute.slice_(ab_layout, (None, None, None, 0))
        bb_l0 = cute.slice_(bb_layout, (None, None, None, 0))

        tma_a1, t_a1 = cute.nvgpu.make_tiled_tma_atom_A(op, mA1, a4_l0, self.tiler4, tiled_mma4, cl)
        tma_sfa1, t_sfa1 = cute.nvgpu.make_tiled_tma_atom_A(op, mSFA1, sfa_l0, self.tiler4, tiled_mma4, cl, internal_type=Int16)
        tma_a2, t_a2 = cute.nvgpu.make_tiled_tma_atom_A(op, mA2, a4_l0, self.tiler4, tiled_mma4, cl)
        # wide W2 tiles (TICKET_WIDE): 256-row A boxes over 2 consecutive stages, 512-row scale boxes over 4
        self.tiler4w = (256, MAXM, 256)
        self.tiler4sw = (512, MAXM, 256)
        a4w_layout = sm100_utils.make_smem_layout_a(tiled_mma4, self.tiler4w, Float4E2M1FN, STAGES // 2)
        sfaw_layout = bsl.make_smem_layout_sfa(tiled_mma4, self.tiler4sw, 16, STAGES // 4)
        a4w_l0 = cute.slice_(a4w_layout, (None, None, None, 0))
        sfaw_l0 = cute.slice_(sfaw_layout, (None, None, None, 0))
        tma_a2w, t_a2w = cute.nvgpu.make_tiled_tma_atom_A(op, mA2, a4w_l0, self.tiler4w, tiled_mma4, cl)
        tma_sfa2w, t_sfa2w = cute.nvgpu.make_tiled_tma_atom_A(op, mSFA2, sfaw_l0, self.tiler4sw, tiled_mma4, cl, internal_type=Int16)
        tma_sfa2, t_sfa2 = cute.nvgpu.make_tiled_tma_atom_A(op, mSFA2, sfa_l0, self.tiler4, tiled_mma4, cl, internal_type=Int16)
        tma_xq, t_xq = cute.nvgpu.make_tiled_tma_atom_B(op, mXQ, b4_l0, self.tiler4, tiled_mma4, cl)
        tma_sfb1, t_sfb1 = cute.nvgpu.make_tiled_tma_atom_B(op, mSFB1, sfb_l0, self.tiler4_sfb, tiled_mma4_sfb, cl, internal_type=Int16)
        tma_aq, t_aq = cute.nvgpu.make_tiled_tma_atom_B(op, mAQ, b4_l0, self.tiler4, tiled_mma4, cl)
        tma_aqsf, t_aqsf = cute.nvgpu.make_tiled_tma_atom_B(op, mAQSF, sfb_l0, self.tiler4_sfb, tiled_mma4_sfb, cl, internal_type=Int16)
        tma_wgu, t_wgu = cute.nvgpu.make_tiled_tma_atom_A(op, mWGU, ab_l0, self.tilerb, tiled_mmab, cl)
        tma_pre, t_pre = cute.nvgpu.make_tiled_tma_atom_B(op, mPRE, bb_l0, self.tilerb, tiled_mmab, cl)
        tma_wd, t_wd = cute.nvgpu.make_tiled_tma_atom_A(op, mWD, ab_l0, self.tilerb, tiled_mmab, cl)
        tma_act, t_act = cute.nvgpu.make_tiled_tma_atom_B(op, mACT, bb_l0, self.tilerb, tiled_mmab, cl)
        # K-wide G1 stages (G1_WIDE): rank-3 smem layouts (M, K-in-atom, k-block) whose image is G1_WIDE consecutive
        # standard stages ((128,256,W):(256,1,32768) under the same S<3,4,3> swizzle as a4_layout's per-stage tile), so the
        # DSL takes the k-block as a TMA box dimension: one cp.async.bulk.tensor per operand per group. The scale operands
        # keep the MMA-derived layouts (their 512 B chunks are K-contiguous, one box already).
        sw128 = cute.make_swizzle(3, 4, 3)
        a4k_layout = cute.make_composed_layout(sw128, 0, cute.make_layout((128, 256, G1_WIDE, STAGES // G1_WIDE),
                                                                          stride=(256, 1, 128 * 256, G1_WIDE * 128 * 256)))
        b4k_layout = cute.make_composed_layout(sw128, 0, cute.make_layout((MAXM, 256, G1_WIDE, STAGES // G1_WIDE),
                                                                          stride=(256, 1, MAXM * 256, G1_WIDE * MAXM * 256)))
        sfak_layout = bsl.make_smem_layout_sfa(tiled_mma4, self.tiler4k, 16, STAGES // G1_WIDE)
        sfbk_layout = bsl.make_smem_layout_sfb(tiled_mma4_sfb, self.tiler4k_sfb, 16, STAGES // G1_WIDE)
        mA1k = cute.make_tensor(a1_ptr, cute.make_layout((2 * INTER, 256, KT1, NE), stride=(HID, 1, 256, 2 * INTER * HID)))
        mXQk = cute.make_tensor(xq_ptr, cute.make_layout((MAXM, 256, KT1, 1), stride=(HID, 1, 256, MAXM * HID)))
        tma_a1k, t_a1k = cpasync.make_tiled_tma_atom(op, mA1k, cute.slice_(a4k_layout, (None, None, None, 0)), (128, 256, G1_WIDE))
        tma_xqk, t_xqk = cpasync.make_tiled_tma_atom(op, mXQk, cute.slice_(b4k_layout, (None, None, None, 0)), (MAXM, 256, G1_WIDE))
        tma_sfa1k, t_sfa1k = cute.nvgpu.make_tiled_tma_atom_A(op, mSFA1, cute.slice_(sfak_layout, (None, None, None, 0)), self.tiler4k, tiled_mma4, cl, internal_type=Int16)
        tma_sfb1k, t_sfb1k = cute.nvgpu.make_tiled_tma_atom_B(op, mSFB1, cute.slice_(sfbk_layout, (None, None, None, 0)), self.tiler4k_sfb, tiled_mma4_sfb, cl, internal_type=Int16)

        # plain gmem tensors for the prologue / epilogues
        gPre = cute.make_tensor(pre_ptr, cute.make_layout((MAXM, HID), stride=(HID, 1)))
        gRw = cute.make_tensor(rw_ptr, cute.make_layout((NE, HID), stride=(HID, 1)))
        gBias = cute.make_tensor(bias_ptr, cute.make_layout((NE,), stride=(1,)))
        gASI = cute.make_tensor(asi_ptr, cute.make_layout((1,), stride=(1,)))
        gS1 = cute.make_tensor(s1_ptr, cute.make_layout((NE,), stride=(1,)))
        gS1g = cute.make_tensor(s1g_ptr, cute.make_layout((NE,), stride=(1,)))
        gS2 = cute.make_tensor(s2_ptr, cute.make_layout((NE,), stride=(1,)))
        # sigmoids of this call (self-validating: -1 until written) and the set the next call will use (reset here)
        # router scores of this call (ROUTER_MMA: K-quarter partial logits [4][MAXM][NE], all-ones = NaN until written;
        # else sigmoids [MAXM][NE], -1.0 until written) and the set the next call will use (reset here)
        # CUDA-graph safe parity (solution change): the two sets of router scores / flags / routes are passed WHOLE, and
        # the kernel picks set (epoch & 1) itself from its per-CTA call counter (gCnt, below), so no host counter is
        # frozen into a graph and no scratch is re-armed per forward.
        gSigAll = cute.make_tensor(sig_ptr, cute.make_layout((2 * 4 * MAXM * NE,), stride=(1,)))
        # per-CTA call counters (solution): CTA b reads ITS word at its top (written only by itself, in the previous
        # call, which is complete: no wait needed) and increments it at its end; every CTA sees the same count, so
        # count + 1 is the call's epoch and its parity picks the flag set -- no host counter, no election, no re-arm
        gCnt = cute.make_tensor(cnt_ptr, cute.make_layout((self.num_sms,), stride=(1,)))
        # the fused all-reduce seam's tensors (solution, `seam`): this rank's slot buffer, the residual, gamma, outputs
        gSlots = cute.make_tensor(slots_ptr, cute.make_layout((8 * 16 * HID,), stride=(1,)))
        gSRes = cute.make_tensor(sres_ptr, cute.make_layout((MAXM * HID,), stride=(1,)))
        gSGamma = cute.make_tensor(sgamma_ptr, cute.make_layout((HID,), stride=(1,)))
        gSNorm = cute.make_tensor(snorm_ptr, cute.make_layout((MAXM * HID,), stride=(1,)))
        gSNRes = cute.make_tensor(snres_ptr, cute.make_layout((MAXM * HID,), stride=(1,)))
        gStamp = cute.make_tensor(stamp_ptr, cute.make_layout((16,), stride=(1,)))
        gReady = cute.make_tensor(ready_ptr, cute.make_layout((1,), stride=(1,)))
        gProj = cute.make_tensor(proj_ptr, cute.make_layout((MAXM, 2 * INTER), stride=(2 * INTER, 1)))
        gAct = cute.make_tensor(act_ptr, cute.make_layout((MAXM, INTER), stride=(INTER, 1)))
        gAcc = cute.make_tensor(acc_ptr, cute.make_layout((MAXM * HID,), stride=(1,)))
        gG1P = cute.make_tensor(g1p_ptr, cute.make_layout((NE * 4 * 6 * MAXM * 128,), stride=(1,)))   # split-K partials [e][mt][slot][t][row]
        gOut = cute.make_tensor(out_ptr, cute.make_layout((MAXM, HID), stride=(HID, 1)))
        gFlagsAll = cute.make_tensor(flags_ptr, cute.make_layout((2 * N_FLAGS,), stride=(1,)))
        gGup = cute.make_tensor(gup_ptr, cute.make_layout((max(KS_GU, KS_GU_SMALL) * MAXM * 2 * INTER,), stride=(1,)))
        gShr = cute.make_tensor(shr_ptr, cute.make_layout((MAXM * HID,), stride=(1,)))
        # (expert << 32 | f32 weight bits) per (token, k); all-ones until written
        gRouteAll = cute.make_tensor(route_ptr, cute.make_layout((2 * MAXM * TOPK,), stride=(1,)))
        # epoch words per (expert, token, 16-block of the intermediate dim): == this call's epoch once the G1 epilogue
        # has stored that block's quantized activations and scale (never reset: the epoch grows across calls)
        gAQF = cute.make_tensor(aqf_ptr, cute.make_layout((NE * MAXM * 16,), stride=(1,)))
        gAQW = cute.make_tensor(aqw_ptr, cute.make_layout((NE * MAXM * 16 * 2,), stride=(1,)))
        # raw byte views for the quantized activation scratch
        gXQb = cute.make_tensor(cute.recast_ptr(xq_ptr, dtype=Int8), cute.make_layout((MAXM * HID // 2,), stride=(1,)))
        gSFB1b = cute.make_tensor(cute.recast_ptr(sfb1_ptr, dtype=Int8), cute.make_layout((96 * 512,), stride=(1,)))
        gAQb = cute.make_tensor(cute.recast_ptr(aq_ptr, dtype=Int8), cute.make_layout((NE * MAXM * INTER // 2,), stride=(1,)))
        gAQSFb = cute.make_tensor(cute.recast_ptr(aqsf_ptr, dtype=Int8), cute.make_layout((NE * 2048,), stride=(1,)))
        # byte views of the streamed weights (PF_OWN prefetches)
        gA1b = cute.make_tensor(cute.recast_ptr(a1_ptr, dtype=Int8), cute.make_layout((NE * 2 * INTER * HID // 2,), stride=(1,)))
        gSFA1b = cute.make_tensor(cute.recast_ptr(sfa1_ptr, dtype=Int8), cute.make_layout((NE * 2 * INTER * HID // 16,), stride=(1,)))
        gWGUb = cute.make_tensor(cute.recast_ptr(wgu_ptr, dtype=Int8), cute.make_layout((2 * INTER * HID * 2,), stride=(1,)))
        gWDb = cute.make_tensor(cute.recast_ptr(wd_ptr, dtype=Int8), cute.make_layout((HID * INTER * 2,), stride=(1,)))
        gA2pf = cute.make_tensor(cute.recast_ptr(a2_ptr, dtype=Int8), cute.make_layout((NE * HID * INTER // 2,), stride=(1,)))
        gSFA2pf = cute.make_tensor(cute.recast_ptr(sfa2_ptr, dtype=Int8), cute.make_layout((NE * HID * INTER // 16,), stride=(1,)))

        self.kernel(
            tiled_mma4, tiled_mma4_sfb, tiled_mmab,
            tma_a1, t_a1, tma_sfa1, t_sfa1, tma_a2, t_a2, tma_sfa2, t_sfa2, tma_a2w, t_a2w, tma_sfa2w, t_sfa2w,
            tma_xq, t_xq, tma_sfb1, t_sfb1, tma_aq, t_aq, tma_aqsf, t_aqsf,
            tma_wgu, t_wgu, tma_pre, t_pre, tma_wd, t_wd, tma_act, t_act,
            tma_a1k, t_a1k, tma_sfa1k, t_sfa1k, tma_xqk, t_xqk, tma_sfb1k, t_sfb1k,
            a4_layout, b4_layout, sfa_layout, sfb_layout, ab_layout, bb_layout, b4_layout2, sfb_layout2, a4w_layout, sfaw_layout,
            a4k_layout, sfak_layout, b4k_layout, sfbk_layout,
            gPre, gRw, gBias, gASI, gS1, gS1g, gS2, gSigAll, gProj, gAct, gAcc, gG1P, gOut, gFlagsAll,
            gGup, gShr, gRouteAll, gXQb, gSFB1b, gAQb, gAQSFb, gA1b, gSFA1b, gWGUb, gWDb, gA2pf, gSFA2pf, gAQF, gAQW, gCnt,
            mc_base, gSlots, gSRes, gSGamma, gSNorm, gSNRes, gStamp, gReady, lc_base,
        ).launch(grid=[self.num_sms, 1, 1], block=[THREADS, 1, 1], stream=stream, min_blocks_per_mp=1, use_pdl=USE_PDL)

    # ------------------------------------------------------------------ device
    @cute.kernel
    def kernel(
        self,
        tiled_mma4: cute.TiledMma, tiled_mma4_sfb: cute.TiledMma, tiled_mmab: cute.TiledMma,
        tma_a1: cute.CopyAtom, t_a1: cute.Tensor, tma_sfa1: cute.CopyAtom, t_sfa1: cute.Tensor,
        tma_a2: cute.CopyAtom, t_a2: cute.Tensor, tma_sfa2: cute.CopyAtom, t_sfa2: cute.Tensor,
        tma_a2w: cute.CopyAtom, t_a2w: cute.Tensor, tma_sfa2w: cute.CopyAtom, t_sfa2w: cute.Tensor,
        tma_xq: cute.CopyAtom, t_xq: cute.Tensor, tma_sfb1: cute.CopyAtom, t_sfb1: cute.Tensor,
        tma_aq: cute.CopyAtom, t_aq: cute.Tensor, tma_aqsf: cute.CopyAtom, t_aqsf: cute.Tensor,
        tma_wgu: cute.CopyAtom, t_wgu: cute.Tensor, tma_pre: cute.CopyAtom, t_pre: cute.Tensor,
        tma_wd: cute.CopyAtom, t_wd: cute.Tensor, tma_act: cute.CopyAtom, t_act: cute.Tensor,
        tma_a1k: cute.CopyAtom, t_a1k: cute.Tensor, tma_sfa1k: cute.CopyAtom, t_sfa1k: cute.Tensor,
        tma_xqk: cute.CopyAtom, t_xqk: cute.Tensor, tma_sfb1k: cute.CopyAtom, t_sfb1k: cute.Tensor,
        a4_layout: cute.ComposedLayout, b4_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout, sfb_layout: cute.Layout,
        ab_layout: cute.ComposedLayout, bb_layout: cute.ComposedLayout,
        b4_layout2: cute.ComposedLayout, sfb_layout2: cute.Layout,
        a4w_layout: cute.ComposedLayout, sfaw_layout: cute.Layout,
        a4k_layout: cute.ComposedLayout, sfak_layout: cute.Layout, b4k_layout: cute.ComposedLayout, sfbk_layout: cute.Layout,
        gPre: cute.Tensor, gRw: cute.Tensor, gBias: cute.Tensor, gASI: cute.Tensor,
        gS1: cute.Tensor, gS1g: cute.Tensor, gS2: cute.Tensor,
        gSigAll: cute.Tensor, gProj: cute.Tensor, gAct: cute.Tensor,
        gAcc: cute.Tensor, gG1P: cute.Tensor, gOut: cute.Tensor, gFlagsAll: cute.Tensor,
        gGup: cute.Tensor, gShr: cute.Tensor, gRouteAll: cute.Tensor,
        gXQb: cute.Tensor, gSFB1b: cute.Tensor, gAQb: cute.Tensor, gAQSFb: cute.Tensor,
        gA1b: cute.Tensor, gSFA1b: cute.Tensor, gWGUb: cute.Tensor, gWDb: cute.Tensor,
        gA2pf: cute.Tensor, gSFA2pf: cute.Tensor, gAQF: cute.Tensor, gAQW: cute.Tensor, gCnt: cute.Tensor,
        mc_base: Int64, gSlots: cute.Tensor, gSRes: cute.Tensor, gSGamma: cute.Tensor, gSNorm: cute.Tensor,
        gSNRes: cute.Tensor, gStamp: cute.Tensor, gReady: cute.Tensor, lc_base: Int64,
    ):
        M = self.M
        # PDL (solution change): the input-INDEPENDENT loads below (router weights, bias, this CTA's call counter) are
        # issued before the griddepcontrol.wait that orders this kernel behind its predecessor; `pre` and every store
        # come after it. The counter (see gCnt) gives the call's epoch and the flag-set parity.
        SIG_SET = 4 * MAXM * NE
        ROUTE_SET = MAXM * TOPK
        TX_GU = BYTES_A + (128 if M == 1 else BYTES_B)   # GU stage bytes: W tile + the pre rows (one 128 B row at M = 1)
        G1_WIDE_ON = G1_WIDE > 1 and M >= G1_WIDE_MINM   # K-wide G1 issue for this M
        KSG = ks_gu_for(M)                 # shared gate_up split-K factor for this M
        N_GU_M = 4 * KSG                   # GU items (tile mt = idx % 4, k-split = idx // 4)
        KT_GU_M = KT_GU // KSG             # k-tiles per GU item
        QBASE = self.QBASE
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        lane = tidx % 32
        ROUTE_LOCAL = M <= ROUTE_LOCAL_MAXM
        DIRECT_B = (M <= DIRECT_B_MAXM) and not (M <= TICKET_SWIGLU_MAXM)
        AQ_EPOCH = (M <= AQ_EPOCH_MAXM) and not (M <= TICKET_SWIGLU_MAXM) and not DIRECT_B
        NO_DONE1 = AQ_EPOCH or DIRECT_B          # tickets validate the activations themselves: no DONE1 counter
        EARLY_G1 = (M == 1) and EARLY_G1_M1
        EARLY_ROUTER = M >= EARLY_ROUTER_MINM
        PART_TMA_ONLY = EARLY_ROUTER and PART_TMA_ONLY_ON     # TMA partitions on the TMA warp only (after the CTA sync)
        ROUTE_EARLY_NL = EARLY_ROUTER and (M > ROUTE_LOCAL_MAXM) and ROUTE_EARLY_NL_ON   # non-local routing warp routes first
        TICKET_SWIGLU = M <= TICKET_SWIGLU_MAXM
        # M = 1: nu = 8 and the G1 split are compile-time constants (no table needed to decode items)
        NU_M1 = TOPK
        # (the candidate set must match g1_split's: 4 is excluded there for TICKET_WIDE's 4-stage alignment; a mismatch
        #  makes the TMA warp and the MMA / epilogue warps decode the queue differently -> hang)
        SPL_M1 = max(c for c in (1, 2, 3, 6) if c <= G1_SPLIT_MAX and 4 * TOPK * c <= G1_SPLIT_BUDGET)
        # warps taking part in the local routing barrier 5: the four epilogue warps, the MMA warp and the flag warp
        # always (they arrive even without a token), the TMA warp only when it routes a token
        ROUTE_TOKENS = self.route_tokens
        TMA_ROUTES = self.tma_routes
        ROUTE_NWARPS = self.route_nwarps
        EPI_ROUNDS = self.epi_rounds

        # ---------------------------------------------------------------- hoisted router operand loads
        # router: experts 2*bidx, 2*bidx+1; each warp owns a contiguous 1024-wide K slice, each lane 4 x 8 bf16 of it
        # (16 B vector loads, every instruction covering 512 contiguous bytes per warp). K slices: warps 0-3 -> 0-3,
        # TMA warp -> 4, flag warp -> 5 (the MMA warp is free for the GU MMAs). With HOIST_RT_LOADS the 8 weight loads
        # per lane are issued here, before the CTA setup, so their DRAM round trip overlaps it (non-router CTAs and the
        # MMA warp load a clamped slice they never use).
        ikm("entry", 0)
        cnt_prev = gCnt[bidx]                     # (solution) this CTA's own word: its latency overlaps the weight loads
        rslice = sel_i32(warp_idx > MMA_WARP, warp_idx - 1, warp_idx)
        qrow = bidx - QBASE
        rw0 = []
        rw1 = []
        fa = []
        fb = []
        fw = []
        if cutlass.const_expr(ROUTER_MMA):
            # CTA b < 128: expert group rg = b % 32 (experts 8 rg .. 8 rg + 7), K quarter rkq = b // 32; lane (rr, rq)
            # holds token rows rr / rr + 8 (clamped to M - 1: rows >= M are padding) and expert row e0 + rr, 8 k each
            # per 32-wide chunk. Non-router CTAs load a clamped, unused slice (branch-free).
            is_router = bidx < N_ROUTER
            rg = bidx % RGROUPS
            rkq = sel_i32(is_router, bidx // RGROUPS, Int32(0))
            e0 = rg * 8
            rr = lane >> 2
            rq = lane & 3
            ta = sel_i32(rr < M, rr, Int32(M - 1))
            tb = sel_i32(rr + 8 < M, rr + 8, Int32(M - 1))
            kb_h = rkq * RT_KQ + rslice * RT_KW + rq * 8
            for c in cutlass.range_constexpr(RT_CHUNKS):
                kk_h = kb_h + c * 32
                fw.append(ld_v4_u32(gRw.iterator + ((e0 + rr) * HID + kk_h)))
        else:
            kw = rslice * 1024 + lane * 8
            e0 = bidx * 2
            is_router = e0 < NE
            e0c = sel_i32(is_router, e0, Int32(0))
            for j in cutlass.range_constexpr(4):
                hw0, hw1, hw2, hw3 = ld_v4_u32(gRw.iterator + (e0c * HID + kw + j * 256))
                hv0, hv1, hv2, hv3 = ld_v4_u32(gRw.iterator + ((e0c + 1) * HID + kw + j * 256))
                rw0.extend([hw0, hw1, hw2, hw3])
                rw1.extend([hv0, hv1, hv2, hv3])
        bias8 = []                               # routing bias of the lane's 8 experts (EMAP_CONTIG: 2 x 16 B; else 8 x 4 B)
        if cutlass.const_expr(EMAP_CONTIG):
            bw0 = ld_v4_u32(gBias.iterator + lane * 8)
            bw1 = ld_v4_u32(gBias.iterator + (lane * 8 + 4))
            for j in cutlass.range_constexpr(8):
                bias8.append(bits_f32((bw0 + bw1)[j]))
        else:
            for j in cutlass.range_constexpr(8):
                bias8.append(gBias[lane + 32 * j])
        epoch = cnt_prev + Int32(1)
        par = epoch & 1
        if cutlass.const_expr(USE_PDL):
            cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(not GU_PRE):
                if cutlass.const_expr(self.ready_wait):
                    # (solution) the seam's row CTAs release-add 1 to gReady after their stores (M per call) and the seam that
                    # follows this kernel resets it to 0 (every CTA here has polled long before any of its row CTAs can finish):
                    # `pre` is readable once the word reaches M -- before the seam grid has drained, which is what
                    # griddepcontrol.wait would wait for. One poller per CTA (acquire), then a CTA barrier.
                    if tidx == 0:
                        rtarget = Int32(M)
                        rdone = Int32(0)
                        while rdone == 0:
                            if cute.arch.load(gReady.iterator, Int32, sem="acquire", scope="gpu") >= rtarget:
                                rdone = Int32(1)
                            else:
                                nanosleep(64)
                    cute.arch.barrier()
                else:
                    cute.arch.griddepcontrol_wait()      # (solution) the seam's `pre` is complete from here on
        gSig = cute.make_tensor(gSigAll.iterator + par * SIG_SET, cute.make_layout((SIG_SET,), stride=(1,)))
        gSigNext = cute.make_tensor(gSigAll.iterator + (1 - par) * SIG_SET, cute.make_layout((SIG_SET,), stride=(1,)))
        gFlags = cute.make_tensor(gFlagsAll.iterator + par * N_FLAGS, cute.make_layout((N_FLAGS,), stride=(1,)))
        gFlagsNext = cute.make_tensor(gFlagsAll.iterator + (1 - par) * N_FLAGS, cute.make_layout((N_FLAGS,), stride=(1,)))
        gRoute = cute.make_tensor(gRouteAll.iterator + par * ROUTE_SET, cute.make_layout((ROUTE_SET,), stride=(1,)))
        gRouteNext = cute.make_tensor(gRouteAll.iterator + (1 - par) * ROUTE_SET, cute.make_layout((ROUTE_SET,), stride=(1,)))
        if cutlass.const_expr(not GU_PRE):
            fa, fb = moe_router_operands(fa, fb, gPre, ta, tb, kb_h, M)
        # activation-quantization operands (hoisted like the router loads: the quant CTA's F_QUANT publication is on
        # the M = 1 critical path; the other CTAs load a clamped duplicate row from L2 they never use)
        QUANT_SKIP_RW = not ROUTE_LOCAL
        QUANT_THREADS = THREADS - 32
        NQB = (384 + QUANT_THREADS - 1) // QUANT_THREADS
        act_scale_inv = gASI[0]
        qrow_c = sel_i32((qrow >= 0) & (qrow < M), qrow, Int32(0))
        if cutlass.const_expr(QUANT_SKIP_RW):
            if cutlass.const_expr(QUANT_ALL_WARPS):
                qt = sel_i32(warp_idx > (NUM_EPI_WARPS - 1), tidx - 32, tidx)  # warps 0-2, 4-6 -> 0 .. 191
            else:
                qt = sel_i32(warp_idx > MMA_WARP, tidx - 64, tidx)               # warps 0-2, 5, 6 -> 0 .. 159
        else:
            qt = sel_i32(warp_idx > MMA_WARP, tidx - 32, tidx)                 # warps 0-3, 5, 6 -> 0 .. 191
        qt = sel_i32((qt >= 0) & (qt < QUANT_THREADS), qt, Int32(0))
        qws = []
        if cutlass.const_expr(not GU_PRE):
            qws = moe_quant_operands(gPre, qrow, qrow_c, qt, M, NQB, QUANT_THREADS)
        # per-expert output scales s1 | s1g | s2 (768 floats): epilogue thread tidx stores sc6[i] to s_scale[tidx + 128 i]
        # at the table build (the other warps load a duplicate they never use: branch-free)
        sc6 = []
        tq = tidx % (NUM_EPI_WARPS * 32)
        for i in cutlass.range_constexpr(2):
            sc6.append(gS1[tq + i * 128])
        for i in cutlass.range_constexpr(2):
            sc6.append(gS1g[tq + i * 128])
        for i in cutlass.range_constexpr(2):
            sc6.append(gS2[tq + i * 128])
        if cutlass.const_expr(PF_ATOMICS):
            # L2 prefetch of the red.add targets: the hidden accumulator rows [0, M) (M x 192 lines) and the gate_up
            # partial buffer (256 lines), spread over the CTAs (line bidx + gdim * lane)
            if warp_idx == FLAG_WARP:
                gAccb = cute.recast_ptr(gAcc.iterator, dtype=Int8)
                gGupb = cute.recast_ptr(gGup.iterator, dtype=Int8)
                if cutlass.const_expr(PF_HOT):
                    # the flag counters (N_FLAGS x 4 B = 48 lines) and the route pairs: 3 CTAs per line
                    if bidx < 3 * (N_FLAGS * 4 // 128):
                        fl = bidx % (N_FLAGS * 4 // 128)
                        if lane == 0:
                            prefetch_l2(cute.recast_ptr(gFlags.iterator, dtype=Int8) + fl * 128)
                        if lane == 1:
                            prefetch_l2(cute.recast_ptr(gRoute.iterator, dtype=Int8) + (fl % 4) * 128)
                if cutlass.const_expr(not PF_ACC_EPI):
                    for i in cutlass.range_constexpr((M * 192 + 148 * 32 - 1) // (148 * 32)):
                        ln = bidx + gdim * (lane + 32 * i)
                        if ln < M * 192:
                            prefetch_l2(gAccb + ln * 128)
                ln2 = bidx + gdim * lane
                if ln2 < 256:
                    prefetch_l2(gGupb + ln2 * 128)

        ikm("entry", 1)                          # hoisted loads issued
        # ---------------------------------------------------------------- shared memory
        smem = utils.SmemAllocator()
        full_mbar = smem.allocate_array(Int64, STAGES, byte_alignment=8)
        empty_mbar = smem.allocate_array(Int64, STAGES, byte_alignment=8)
        accf_mbar = smem.allocate_array(Int64, ACC_RING, byte_alignment=8)
        acce_mbar = smem.allocate_array(Int64, ACC_RING, byte_alignment=8)
        itemf_mbar = smem.allocate_array(Int64, RING, byte_alignment=8)
        iteme_mbar = smem.allocate_array(Int64, RING, byte_alignment=8)
        edone_mbar = smem.allocate_array(Int64, RING, byte_alignment=8)   # epilogue stores of item done
        bfull_mbar = smem.allocate_array(Int64, 2, byte_alignment=8)      # G2 B side buffer landed
        bempty_mbar = smem.allocate_array(Int64, 2, byte_alignment=8)     # G2 B side buffer consumed
        table_mbar = smem.allocate_array(Int64, 1, byte_alignment=8)
        finreq_mbar = smem.allocate_array(Int64, 1, byte_alignment=8)     # flag warp -> idle epilogue warps: finalize / exit
        findone_mbar = smem.allocate_array(Int64, 1, byte_alignment=8)    # epilogue warps -> flag warp: finalize done
        tmem_holding = smem.allocate_array(Int32, 1, byte_alignment=8)
        ring_idx = smem.allocate_array(Int32, 2 * RING, byte_alignment=16)   # (queue index, expert of a ticket)
        s_scale = smem.allocate_array(Float32, 3 * NE, byte_alignment=16)   # s1 | s1g | s2 per expert
        s_topk_e = smem.allocate_array(Int32, MAXM * TOPK, byte_alignment=16)
        s_topk_w = smem.allocate_array(Float32, MAXM * TOPK, byte_alignment=16)
        s_uniq_e = smem.allocate_array(Int32, 128, byte_alignment=16)
        s_umask = smem.allocate_array(Int32, 128, byte_alignment=16)
        s_uslot = smem.allocate_array(Int32, 256, byte_alignment=16)   # 2 words per expert: 4-bit k per token
        s_bitmap = smem.allocate_array(Int32, 8, byte_alignment=16)
        s_rank_of = smem.allocate_array(Int32, NE, byte_alignment=16)
        s_misc = smem.allocate_array(Int32, 16, byte_alignment=16)          # [0] nu, [1] act-last flag, [4] epi idle, [5] fin req
        s_red = smem.allocate_array(Float32, ROUTER_WARPS * MAXM * 8, byte_alignment=16)   # router partials [warp][token][expert]
        s_seam = smem.allocate_array(Float32, 8, byte_alignment=16)                       # (solution) seam warp partials
        stA = smem.allocate_array(Int8, STAGES * BYTES_A, byte_alignment=1024)
        stB = smem.allocate_array(Int8, STAGES * BYTES_B, byte_alignment=1024)
        stSFA = smem.allocate_array(Int8, STAGES * BYTES_SF, byte_alignment=1024)
        stSFB = smem.allocate_array(Int8, STAGES * BYTES_SF, byte_alignment=1024)
        stB2 = smem.allocate_array(Int8, 2 * BYTES_B, byte_alignment=1024)
        stSFB2 = smem.allocate_array(Int8, 2 * BYTES_SF, byte_alignment=1024)

        sA4 = cute.make_tensor(cute.recast_ptr(stA, a4_layout.inner, dtype=Float4E2M1FN), a4_layout.outer)
        sB4 = cute.make_tensor(cute.recast_ptr(stB, b4_layout.inner, dtype=Float4E2M1FN), b4_layout.outer)
        sSFA = cute.make_tensor(cute.recast_ptr(stSFA, dtype=Float8E4M3FN), sfa_layout)
        sSFB = cute.make_tensor(cute.recast_ptr(stSFB, dtype=Float8E4M3FN), sfb_layout)
        sA4w = cute.make_tensor(cute.recast_ptr(stA, a4w_layout.inner, dtype=Float4E2M1FN), a4w_layout.outer)   # 4 x 256-row views of the stage ring
        sSFAw = cute.make_tensor(cute.recast_ptr(stSFA, dtype=Float8E4M3FN), sfaw_layout)                       # 2 x 512-row views
        sA4k = cute.make_tensor(cute.recast_ptr(stA, a4k_layout.inner, dtype=Float4E2M1FN), a4k_layout.outer)   # K-wide G1 views
        sB4k = cute.make_tensor(cute.recast_ptr(stB, b4k_layout.inner, dtype=Float4E2M1FN), b4k_layout.outer)   # (G1_WIDE stages each)
        sSFAk = cute.make_tensor(cute.recast_ptr(stSFA, dtype=Float8E4M3FN), sfak_layout)
        sSFBk = cute.make_tensor(cute.recast_ptr(stSFB, dtype=Float8E4M3FN), sfbk_layout)
        sB4b = cute.make_tensor(cute.recast_ptr(stB2, b4_layout2.inner, dtype=Float4E2M1FN), b4_layout2.outer)
        sSFBb = cute.make_tensor(cute.recast_ptr(stSFB2, dtype=Float8E4M3FN), sfb_layout2)
        sAb = cute.make_tensor(cute.recast_ptr(stA, ab_layout.inner, dtype=BFloat16), ab_layout.outer)
        sBb = cute.make_tensor(cute.recast_ptr(stB, bb_layout.inner, dtype=BFloat16), bb_layout.outer)

        if cutlass.const_expr(GU_PRE):
            if warp_idx == 0:
                if lane < STAGES:
                    cute.arch.mbarrier_init(full_mbar + lane, 1)
                elif lane < 2 * STAGES:
                    cute.arch.mbarrier_init(empty_mbar + (lane - STAGES), 1)
                elif lane < 2 * STAGES + ACC_RING:
                    cute.arch.mbarrier_init(accf_mbar + (lane - 2 * STAGES), 1)
                elif lane < 2 * STAGES + 2 * ACC_RING:
                    cute.arch.mbarrier_init(acce_mbar + (lane - 2 * STAGES - ACC_RING), NUM_EPI_WARPS * 32)
            elif warp_idx == 1:
                if lane < RING:
                    cute.arch.mbarrier_init(itemf_mbar + lane, 1)
                elif lane < 2 * RING:
                    cute.arch.mbarrier_init(iteme_mbar + (lane - RING), 3)          # MMA warp, epilogue warp 0, flag warp
                elif lane < 3 * RING:
                    cute.arch.mbarrier_init(edone_mbar + (lane - 2 * RING), NUM_EPI_WARPS * 32)
                elif lane < 3 * RING + 2:
                    cute.arch.mbarrier_init(bfull_mbar + (lane - 3 * RING), 1)
                elif lane < 3 * RING + 4:
                    cute.arch.mbarrier_init(bempty_mbar + (lane - 3 * RING - 2), 1)
                elif lane == 3 * RING + 4:
                    cute.arch.mbarrier_init(table_mbar, 1)
                elif lane == 3 * RING + 5:
                    cute.arch.mbarrier_init(finreq_mbar, 1)
                elif lane == 3 * RING + 6:
                    cute.arch.mbarrier_init(findone_mbar, 1)
            cute.arch.mbarrier_init_fence()
            ikm("entry", 2)                          # mbarriers initialized
            if tidx < 8:
                s_bitmap[tidx] = Int32(0)
            if tidx == 8:
                s_misc[4] = Int32(0)
            if tidx < 128:
                s_umask[tidx] = Int32(0)
                s_uslot[2 * tidx] = Int32(0)
                s_uslot[2 * tidx + 1] = Int32(0)
            if warp_idx == TMA_WARP:
                cpasync.prefetch_descriptor(tma_a1)
                cpasync.prefetch_descriptor(tma_sfa1)
                cpasync.prefetch_descriptor(tma_a2)
                cpasync.prefetch_descriptor(tma_sfa2)
                cpasync.prefetch_descriptor(tma_a2w)
                cpasync.prefetch_descriptor(tma_sfa2w)
                cpasync.prefetch_descriptor(tma_xq)
                cpasync.prefetch_descriptor(tma_sfb1)
                cpasync.prefetch_descriptor(tma_aq)
                cpasync.prefetch_descriptor(tma_aqsf)
                cpasync.prefetch_descriptor(tma_wgu)
                cpasync.prefetch_descriptor(tma_pre)
                cpasync.prefetch_descriptor(tma_wd)
                cpasync.prefetch_descriptor(tma_act)

            ikm("entry", 3)                          # descriptors prefetched
            tmem = utils.TmemAllocator(
                tmem_holding,
                barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS),
                allocator_warp_id=0,
            )
            cute.arch.sync_threads()
            ikm("entry", 4)                          # CTA sync done
            if warp_idx == TMA_WARP:
                if bidx < Int32(N_GU_M):
                    gWGU0 = cute.local_tile(t_wgu, cute.slice_(self.tilerb, (None, 0, None)), (None, None, None))
                    tCgWGU0 = tiled_mmab.get_slice(0).partition_A(gWGU0)
                    g_tAsWGU, g_tAgWGU = cpasync.tma_partition(tma_wgu, 0, cute.make_layout(1), cute.group_modes(sAb, 0, 3),
                                                               cute.group_modes(tCgWGU0, 0, 3))
                    gmt = bidx % 4
                    gks = bidx // 4
                    gtA = g_tAgWGU[(None, gmt, None, 0)]
                    gpol = make_policy(TMA_POLICY_SHARED)
                    for gkt in cutlass.range_constexpr(min(STAGES, KT_GU_M)):
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + gkt, TX_GU)
                        tma_load_shared(tma_wgu, gtA[(None, gks * KT_GU_M + gkt)], g_tAsWGU[(None, gkt)], full_mbar + gkt, gpol)
        if cutlass.const_expr(USE_PDL and GU_PRE):
            if cutlass.const_expr(self.ready_wait):
                # (solution) the seam's row CTAs release-add 1 to gReady after their stores (M per call) and the seam that
                # follows this kernel resets it to 0 (every CTA here has polled long before any of its row CTAs can finish):
                # `pre` is readable once the word reaches M -- before the seam grid has drained, which is what
                # griddepcontrol.wait would wait for. One poller per CTA (acquire), then a CTA barrier.
                if tidx == 0:
                    rtarget = Int32(M)
                    rdone = Int32(0)
                    while rdone == 0:
                        if cute.arch.load(gReady.iterator, Int32, sem="acquire", scope="gpu") >= rtarget:
                            rdone = Int32(1)
                        else:
                            nanosleep(64)
                cute.arch.barrier()
            else:
                cute.arch.griddepcontrol_wait()      # (solution) the seam's `pre` is complete from here on
        if cutlass.const_expr(GU_PRE):
            fa, fb = moe_router_operands(fa, fb, gPre, ta, tb, kb_h, M)
            qws = moe_quant_operands(gPre, qrow, qrow_c, qt, M, NQB, QUANT_THREADS)

        # (c, ROUTE_EARLY_NL) routing (non-local scheme) BEFORE the prologue / setup: warp 3 of CTA QBASE + t
        #     selects token t's top-8 once all
        #     scores are published, and publishes (expert, weight) x 8 for everyone.
        if cutlass.const_expr(ROUTE_EARLY_NL):
          if qrow >= 0 and qrow < M:
            if warp_idx == NUM_EPI_WARPS - 1:
                ikp("epi_route")
                # poll the token's 256 scores until every one is published (coherent loads, uniform exit via ballot)
                sigs = poll_logits(qrow, lane, gSig)
                scs = []
                for j in cutlass.range_constexpr(8):
                    scs.append(sigs[j] + bias8[j])
                ikp("rt_sort")
                if cutlass.const_expr(ROUTE_REDUX):
                    route_token_redux(qrow, lane, scs, sigs, gRoute, gRouteNext)
                else:
                    route_token_rolled(qrow, lane, scs, sigs, gRoute, gRouteNext)
                ikq()
                ikq()


        # ---------------------------------------------------------------- router / quantization (before the CTA setup)
        # The router dot products and the activation quantization need only the hoisted loads and static smem: they
        # run BEFORE the mbarrier inits, the descriptor prefetches, the CTA sync and the TMA partition setup (~0.7 us
        # of once-executed, cold-fetched code), so the partial logits publish that much earlier at every M.
        if cutlass.const_expr(EARLY_ROUTER):
            ikp("prologue")
            # (a) router dot products (operands: see the hoisted loads above); all token loads are issued up front
            #     (M is compile-time)
            if cutlass.const_expr(ROUTE_WARM):
                if warp_idx == MMA_WARP:
                    warm_top8(lane, s_misc)
            if is_router and warp_idx != MMA_WARP:
              ikp("pl_dot")
              if cutlass.const_expr(ROUTER_MMA):
                # two accumulator sets (even / odd chunks) halve the dependent MMA chain; summed once at the end
                acc = [[Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)] for _ in range(2)]
                for c in cutlass.range_constexpr(RT_CHUNKS):
                    sidx = c % 2
                    a = fa[c]
                    b = fb[c]
                    w = fw[c]
                    # words 0, 1 of the 16 B hold k + 0..3 -> k-step 0 (slots 2q, 2q+1 | 2q+8, 2q+9); words 2, 3 -> k-step 1
                    acc[sidx] = list(mma_bf16_16816(a[0], b[0], a[1], b[1], w[0], w[1], acc[sidx][0], acc[sidx][1], acc[sidx][2], acc[sidx][3]))
                    acc[sidx] = list(mma_bf16_16816(a[2], b[2], a[3], b[3], w[2], w[3], acc[sidx][0], acc[sidx][1], acc[sidx][2], acc[sidx][3]))
                d0 = acc[0][0] + acc[1][0]
                d1 = acc[0][1] + acc[1][1]
                d2 = acc[0][2] + acc[1][2]
                d3 = acc[0][3] + acc[1][3]
                # lane (rr, rq) holds tokens rr / rr + 8 x experts 2 rq / 2 rq + 1 of the group
                rbase = rslice * (MAXM * 8)
                if rr < M:
                    s_red[rbase + rr * 8 + rq * 2] = d0
                    s_red[rbase + rr * 8 + rq * 2 + 1] = d1
                if cutlass.const_expr(M > 8):
                    if rr + 8 < M:
                        s_red[rbase + (rr + 8) * 8 + rq * 2] = d2
                        s_red[rbase + (rr + 8) * 8 + rq * 2 + 1] = d3
              else:
                s0 = []
                s1 = []
                for t in cutlass.range_constexpr(M):
                    acc0 = Float32(0.0)
                    acc1 = Float32(0.0)
                    for j in cutlass.range_constexpr(4):
                        x0, x1, x2, x3 = ld_v4_u32(gPre.iterator + (t * HID + kw + j * 256))
                        xs = (x0, x1, x2, x3)
                        for i in cutlass.range_constexpr(4):
                            xl = bf16x2_lo(xs[i])
                            xh = bf16x2_hi(xs[i])
                            w0 = rw0[4 * j + i]
                            w1 = rw1[4 * j + i]
                            acc0 = acc0 + bf16x2_lo(w0) * xl + bf16x2_hi(w0) * xh
                            acc1 = acc1 + bf16x2_lo(w1) * xl + bf16x2_hi(w1) * xh
                    s0.append(acc0)
                    s1.append(acc1)
                for t in cutlass.range_constexpr(M):
                    v0 = s0[t]
                    v1 = s1[t]
                    for off in cutlass.range_constexpr(5):
                        v0 = v0 + cute.arch.shuffle_sync_bfly(v0, 1 << off)
                        v1 = v1 + cute.arch.shuffle_sync_bfly(v1, 1 << off)
                    if lane == 0:
                        s_red[rslice * 2 * MAXM + t] = v0
                        s_red[rslice * 2 * MAXM + MAXM + t] = v1
              ikq()
            # (b) activation quantization: CTA QBASE + t (a router-free CTA) quantizes token row t (16B vector loads).
            #     Padded rows >= M of the FP4 scratch are never consumed. The MMA warp (warm-up) and, in the non-local
            #     scheme, the routing warp (3) do not take part: the other 5 or 6 warps cover the 384 blocks and sync on
            #     named barrier 3; warp 0 publishes F_QUANT (release after the barrier: cutlass arrive_inc pattern).
            if qrow >= 0 and qrow < M:
                if cutlass.const_expr(QUANT_SKIP_RW):
                    in_quant = warp_idx != NUM_EPI_WARPS - 1
                else:
                    in_quant = warp_idx != MMA_WARP
                if in_quant:
                    for r in cutlass.range_constexpr(NQB):
                        blk = qt + r * QUANT_THREADS
                        if blk < 384:
                            quant_words(gXQb, gSFB1b, qrow, blk, qws[r], act_scale_inv)
                    cute.arch.barrier(barrier_id=3, number_of_threads=QUANT_THREADS)
                    if warp_idx == 0 and lane == 0:
                        cute.arch.atomic_add(gFlags.iterator + F_QUANT, Int32(1), sem="release", scope="gpu")
            # router CTAs: the six dot warps reduce their partials in smem (named barrier 6; the MMA warp is free)
            if is_router and warp_idx != MMA_WARP:
                cute.arch.barrier(barrier_id=6, number_of_threads=THREADS - 32)
            if is_router:
                if cutlass.const_expr(ROUTER_MMA):
                    # K-quarter partial logits of the CTA's 8 experts x M tokens (the value itself is the flag: all-ones
                    # bits = NaN until written; the next call's set is reset by the flag warps)
                    if tidx < 8 * M:
                        t = tidx // 8
                        n = tidx % 8
                        tot = s_red[t * 8 + n]
                        for wi in cutlass.range_constexpr(1, ROUTER_WARPS):
                            tot = tot + s_red[wi * (MAXM * 8) + t * 8 + n]
                        gSig[rkq * (MAXM * NE) + t * NE + e0 + n] = tot
                else:
                    if tidx < 2 * MAXM:
                        sl = tidx // MAXM
                        t = tidx % MAXM
                        tot = Float32(0.0)
                        for wi in cutlass.range_constexpr(ROUTER_WARPS):
                            tot = tot + s_red[wi * 2 * MAXM + sl * MAXM + t]
                        sig = rcp_ftz(Float32(1.0) + exp2_approx_ftz(-tot * Float32(1.4426950408889634)))
                        if t < M:
                            # the value itself is the flag: sigmoid in (0, 1), sentinel -1 (CTA 0 resets the next call's set)
                            gSig[t * NE + e0 + sl] = sig
            if is_router and warp_idx != MMA_WARP:
                cute.arch.barrier(barrier_id=6, number_of_threads=THREADS - 32)      # s_red reads done before any reuse
                if cutlass.const_expr(ROUTE_CNT):
                    if tidx == 0:
                        # the CTA's partial logits are published (release after the barrier: cumulative over the stores)
                        red_release_add_i32(gFlags.iterator + F_ROUTER, Int32(1))
            ikq()
        if cutlass.const_expr(not GU_PRE):
            if warp_idx == 0:
                if lane < STAGES:
                    cute.arch.mbarrier_init(full_mbar + lane, 1)
                elif lane < 2 * STAGES:
                    cute.arch.mbarrier_init(empty_mbar + (lane - STAGES), 1)
                elif lane < 2 * STAGES + ACC_RING:
                    cute.arch.mbarrier_init(accf_mbar + (lane - 2 * STAGES), 1)
                elif lane < 2 * STAGES + 2 * ACC_RING:
                    cute.arch.mbarrier_init(acce_mbar + (lane - 2 * STAGES - ACC_RING), NUM_EPI_WARPS * 32)
            elif warp_idx == 1:
                if lane < RING:
                    cute.arch.mbarrier_init(itemf_mbar + lane, 1)
                elif lane < 2 * RING:
                    cute.arch.mbarrier_init(iteme_mbar + (lane - RING), 3)          # MMA warp, epilogue warp 0, flag warp
                elif lane < 3 * RING:
                    cute.arch.mbarrier_init(edone_mbar + (lane - 2 * RING), NUM_EPI_WARPS * 32)
                elif lane < 3 * RING + 2:
                    cute.arch.mbarrier_init(bfull_mbar + (lane - 3 * RING), 1)
                elif lane < 3 * RING + 4:
                    cute.arch.mbarrier_init(bempty_mbar + (lane - 3 * RING - 2), 1)
                elif lane == 3 * RING + 4:
                    cute.arch.mbarrier_init(table_mbar, 1)
                elif lane == 3 * RING + 5:
                    cute.arch.mbarrier_init(finreq_mbar, 1)
                elif lane == 3 * RING + 6:
                    cute.arch.mbarrier_init(findone_mbar, 1)
            cute.arch.mbarrier_init_fence()
            ikm("entry", 2)                          # mbarriers initialized
            if tidx < 8:
                s_bitmap[tidx] = Int32(0)
            if tidx == 8:
                s_misc[4] = Int32(0)
            if tidx < 128:
                s_umask[tidx] = Int32(0)
                s_uslot[2 * tidx] = Int32(0)
                s_uslot[2 * tidx + 1] = Int32(0)
            if warp_idx == TMA_WARP:
                cpasync.prefetch_descriptor(tma_a1)
                cpasync.prefetch_descriptor(tma_sfa1)
                cpasync.prefetch_descriptor(tma_a2)
                cpasync.prefetch_descriptor(tma_sfa2)
                cpasync.prefetch_descriptor(tma_a2w)
                cpasync.prefetch_descriptor(tma_sfa2w)
                cpasync.prefetch_descriptor(tma_xq)
                cpasync.prefetch_descriptor(tma_sfb1)
                cpasync.prefetch_descriptor(tma_aq)
                cpasync.prefetch_descriptor(tma_aqsf)
                cpasync.prefetch_descriptor(tma_wgu)
                cpasync.prefetch_descriptor(tma_pre)
                cpasync.prefetch_descriptor(tma_wd)
                cpasync.prefetch_descriptor(tma_act)

            ikm("entry", 3)                          # descriptors prefetched
            tmem = utils.TmemAllocator(
                tmem_holding,
                barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS),
                allocator_warp_id=0,
            )
            cute.arch.sync_threads()
            ikm("entry", 4)                          # CTA sync done
        # ---------------------------------------------------------------- MMA-side partitions
        if cutlass.const_expr(not PART_TMA_ONLY):
            (tAsA1, tAgA1, tAsSFA1, tAgSFA1, tAsA2, tAgA2, tAsA2w, tAgA2w, tAsSFA2w, tAgSFA2w, tAsSFA2, tAgSFA2, tBsXQ, tBgXQ, tBsSFB1, tBgSFB1, tBsAQ, tBgAQ, tBsAQSF, tBgAQSF, tAsWGU, tAgWGU, tBsPRE, tBgPRE, tAsWD, tAgWD, tBsACT, tBgACT, tAsA1k, tAgA1k, tAsSFA1k, tAgSFA1k, tBsXQk, tBgXQk, tBsSFB1k, tBgSFB1k) = tma_parts(self, t_a1, t_sfa1, t_a2, t_a2w, t_sfa2w, t_sfa2, t_xq, t_sfb1, t_aq, t_aqsf, t_wgu, t_pre, t_wd, t_act, tiled_mma4, tiled_mma4_sfb, tiled_mmab, sA4, sB4, sSFA, sSFB, sAb, sBb, sA4w, sSFAw, sB4b, sSFBb, tma_a1, tma_sfa1, tma_a2, tma_sfa2, tma_a2w, tma_sfa2w, tma_xq, tma_sfb1, tma_aq, tma_aqsf, tma_wgu, tma_pre, tma_wd, tma_act, t_a1k, t_sfa1k, t_xqk, t_sfb1k, sA4k, sSFAk, sB4k, sSFBk, tma_a1k, tma_sfa1k, tma_xqk, tma_sfb1k)

        tCrA4 = tiled_mma4.make_fragment_A(sA4)
        tCrB4 = tiled_mma4.make_fragment_B(sB4)
        tCrB4b = tiled_mma4.make_fragment_B(sB4b)
        tCrAb = tiled_mmab.make_fragment_A(sAb)
        tCrBb = tiled_mmab.make_fragment_B(sBb)
        acc_shape = tiled_mma4.partition_shape_C((128, MAXM))
        tCtAcc_fake = tiled_mma4.make_fragment_C(cute.append(acc_shape, ACC_RING))
        acc_shape_b = tiled_mmab.partition_shape_C((128, MAXM))
        tCtAccb_fake = tiled_mmab.make_fragment_C(cute.append(acc_shape_b, ACC_RING))

        pol = make_policy(TMA_POLICY)
        pol_s = make_policy(TMA_POLICY_SHARED)
        if cutlass.const_expr(not EARLY_ROUTER):
            ikp("prologue")
            # (a) router dot products (operands: see the hoisted loads above); all token loads are issued up front
            #     (M is compile-time)
            if cutlass.const_expr(ROUTE_WARM):
                if warp_idx == MMA_WARP:
                    warm_top8(lane, s_misc)
            if is_router and warp_idx != MMA_WARP:
              ikp("pl_dot")
              if cutlass.const_expr(ROUTER_MMA):
                # two accumulator sets (even / odd chunks) halve the dependent MMA chain; summed once at the end
                acc = [[Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)] for _ in range(2)]
                for c in cutlass.range_constexpr(RT_CHUNKS):
                    sidx = c % 2
                    a = fa[c]
                    b = fb[c]
                    w = fw[c]
                    # words 0, 1 of the 16 B hold k + 0..3 -> k-step 0 (slots 2q, 2q+1 | 2q+8, 2q+9); words 2, 3 -> k-step 1
                    acc[sidx] = list(mma_bf16_16816(a[0], b[0], a[1], b[1], w[0], w[1], acc[sidx][0], acc[sidx][1], acc[sidx][2], acc[sidx][3]))
                    acc[sidx] = list(mma_bf16_16816(a[2], b[2], a[3], b[3], w[2], w[3], acc[sidx][0], acc[sidx][1], acc[sidx][2], acc[sidx][3]))
                d0 = acc[0][0] + acc[1][0]
                d1 = acc[0][1] + acc[1][1]
                d2 = acc[0][2] + acc[1][2]
                d3 = acc[0][3] + acc[1][3]
                # lane (rr, rq) holds tokens rr / rr + 8 x experts 2 rq / 2 rq + 1 of the group
                rbase = rslice * (MAXM * 8)
                if rr < M:
                    s_red[rbase + rr * 8 + rq * 2] = d0
                    s_red[rbase + rr * 8 + rq * 2 + 1] = d1
                if cutlass.const_expr(M > 8):
                    if rr + 8 < M:
                        s_red[rbase + (rr + 8) * 8 + rq * 2] = d2
                        s_red[rbase + (rr + 8) * 8 + rq * 2 + 1] = d3
              else:
                s0 = []
                s1 = []
                for t in cutlass.range_constexpr(M):
                    acc0 = Float32(0.0)
                    acc1 = Float32(0.0)
                    for j in cutlass.range_constexpr(4):
                        x0, x1, x2, x3 = ld_v4_u32(gPre.iterator + (t * HID + kw + j * 256))
                        xs = (x0, x1, x2, x3)
                        for i in cutlass.range_constexpr(4):
                            xl = bf16x2_lo(xs[i])
                            xh = bf16x2_hi(xs[i])
                            w0 = rw0[4 * j + i]
                            w1 = rw1[4 * j + i]
                            acc0 = acc0 + bf16x2_lo(w0) * xl + bf16x2_hi(w0) * xh
                            acc1 = acc1 + bf16x2_lo(w1) * xl + bf16x2_hi(w1) * xh
                    s0.append(acc0)
                    s1.append(acc1)
                for t in cutlass.range_constexpr(M):
                    v0 = s0[t]
                    v1 = s1[t]
                    for off in cutlass.range_constexpr(5):
                        v0 = v0 + cute.arch.shuffle_sync_bfly(v0, 1 << off)
                        v1 = v1 + cute.arch.shuffle_sync_bfly(v1, 1 << off)
                    if lane == 0:
                        s_red[rslice * 2 * MAXM + t] = v0
                        s_red[rslice * 2 * MAXM + MAXM + t] = v1
              ikq()
            # (b) activation quantization: CTA QBASE + t (a router-free CTA) quantizes token row t (16B vector loads).
            #     Padded rows >= M of the FP4 scratch are never consumed. The MMA warp (warm-up) and, in the non-local
            #     scheme, the routing warp (3) do not take part: the other 5 or 6 warps cover the 384 blocks and sync on
            #     named barrier 3; warp 0 publishes F_QUANT (release after the barrier: cutlass arrive_inc pattern).
            if qrow >= 0 and qrow < M:
                if cutlass.const_expr(QUANT_SKIP_RW):
                    in_quant = warp_idx != NUM_EPI_WARPS - 1
                else:
                    in_quant = warp_idx != MMA_WARP
                if in_quant:
                    for r in cutlass.range_constexpr(NQB):
                        blk = qt + r * QUANT_THREADS
                        if blk < 384:
                            quant_words(gXQb, gSFB1b, qrow, blk, qws[r], act_scale_inv)
                    cute.arch.barrier(barrier_id=3, number_of_threads=QUANT_THREADS)
                    if warp_idx == 0 and lane == 0:
                        cute.arch.atomic_add(gFlags.iterator + F_QUANT, Int32(1), sem="release", scope="gpu")
            # router CTAs: the six dot warps reduce their partials in smem (named barrier 6; the MMA warp is free)
            if is_router and warp_idx != MMA_WARP:
                cute.arch.barrier(barrier_id=6, number_of_threads=THREADS - 32)
            if is_router:
                if cutlass.const_expr(ROUTER_MMA):
                    # K-quarter partial logits of the CTA's 8 experts x M tokens (the value itself is the flag: all-ones
                    # bits = NaN until written; the next call's set is reset by the flag warps)
                    if tidx < 8 * M:
                        t = tidx // 8
                        n = tidx % 8
                        tot = s_red[t * 8 + n]
                        for wi in cutlass.range_constexpr(1, ROUTER_WARPS):
                            tot = tot + s_red[wi * (MAXM * 8) + t * 8 + n]
                        gSig[rkq * (MAXM * NE) + t * NE + e0 + n] = tot
                else:
                    if tidx < 2 * MAXM:
                        sl = tidx // MAXM
                        t = tidx % MAXM
                        tot = Float32(0.0)
                        for wi in cutlass.range_constexpr(ROUTER_WARPS):
                            tot = tot + s_red[wi * 2 * MAXM + sl * MAXM + t]
                        sig = rcp_ftz(Float32(1.0) + exp2_approx_ftz(-tot * Float32(1.4426950408889634)))
                        if t < M:
                            # the value itself is the flag: sigmoid in (0, 1), sentinel -1 (CTA 0 resets the next call's set)
                            gSig[t * NE + e0 + sl] = sig
            if is_router and warp_idx != MMA_WARP:
                cute.arch.barrier(barrier_id=6, number_of_threads=THREADS - 32)      # s_red reads done before any reuse
                if cutlass.const_expr(ROUTE_CNT):
                    if tidx == 0:
                        # the CTA's partial logits are published (release after the barrier: cumulative over the stores)
                        red_release_add_i32(gFlags.iterator + F_ROUTER, Int32(1))
            ikq()

        # (c) routing (non-local scheme): warp 3 of CTA QBASE + t selects token t's top-8 once all
        #     scores are published, and publishes (expert, weight) x 8 for everyone.
        if cutlass.const_expr(not ROUTE_LOCAL and not ROUTE_EARLY_NL):
          if qrow >= 0 and qrow < M:
            if warp_idx == NUM_EPI_WARPS - 1:
                ikp("epi_route")
                # poll the token's 256 scores until every one is published (coherent loads, uniform exit via ballot)
                sigs = poll_logits(qrow, lane, gSig)
                scs = []
                for j in cutlass.range_constexpr(8):
                    scs.append(sigs[j] + bias8[j])
                ikp("rt_sort")
                if cutlass.const_expr(ROUTE_REDUX):
                    route_token_redux(qrow, lane, scs, sigs, gRoute, gRouteNext)
                else:
                    route_token_rolled(qrow, lane, scs, sigs, gRoute, gRouteNext)
                ikq()
                ikq()


        # ================================================================ TMA / scheduler warp
        if warp_idx == TMA_WARP:
            (p_tAsA1, p_tAgA1, p_tAsSFA1, p_tAgSFA1, p_tAsA2, p_tAgA2, p_tAsA2w, p_tAgA2w, p_tAsSFA2w, p_tAgSFA2w, p_tAsSFA2, p_tAgSFA2, p_tBsXQ, p_tBgXQ, p_tBsSFB1, p_tBgSFB1, p_tBsAQ, p_tBgAQ, p_tBsAQSF, p_tBgAQSF, p_tAsWGU, p_tAgWGU, p_tBsPRE, p_tBgPRE, p_tAsWD, p_tAgWD, p_tBsACT, p_tBgACT, p_tAsA1k, p_tAgA1k, p_tAsSFA1k, p_tAgSFA1k, p_tBsXQk, p_tBgXQk, p_tBsSFB1k, p_tBgSFB1k) = tma_parts(self, t_a1, t_sfa1, t_a2, t_a2w, t_sfa2w, t_sfa2, t_xq, t_sfb1, t_aq, t_aqsf, t_wgu, t_pre, t_wd, t_act, tiled_mma4, tiled_mma4_sfb, tiled_mmab, sA4, sB4, sSFA, sSFB, sAb, sBb, sA4w, sSFAw, sB4b, sSFBb, tma_a1, tma_sfa1, tma_a2, tma_sfa2, tma_a2w, tma_sfa2w, tma_xq, tma_sfb1, tma_aq, tma_aqsf, tma_wgu, tma_pre, tma_wd, tma_act, t_a1k, t_sfa1k, t_xqk, t_sfb1k, sA4k, sSFAk, sB4k, sSFBk, tma_a1k, tma_sfa1k, tma_xqk, tma_sfb1k)
            tmem.wait_for_alloc()
            if cutlass.const_expr(ROUTE_LOCAL and TMA_ROUTES):
                ikp("epi_route")
                if cutlass.const_expr(ROUTE_CNT):
                    route_gate(False, lane, gFlags, ROUTE_NWARPS)
                for rt in ROUTE_TOKENS[TMA_WARP]:
                    if cutlass.const_expr(rt < M):
                        route_local(Int32(rt), lane, bias8, gSig, s_topk_e, s_topk_w, s_bitmap)
                ikq()
                cute.arch.barrier_arrive(barrier_id=5, number_of_threads=ROUTE_NWARPS * 32)
            nu = Int32(0)
            spl = Int32(1)
            if cutlass.const_expr(EARLY_G1):
                nu = Int32(NU_M1)
                spl = Int32(SPL_M1)
            table_known = Boolean(False)
            router_known = Boolean(False)
            n_item = Int32(0)
            kcount = Int32(0)               # global stage counter (ring position)
            bcount = Int32(0)               # G2 B side-buffer slot counter
            running = Boolean(True)
            have_next = Boolean(False)
            next_raw = Int32(0)                  # lane 0: prefetched queue index (see below)
            pol_pf = make_policy(PF_POLICY)
            prev_ticket = Boolean(False)         # the previous item was a ticket (its stages drain quickly)
            while running:
                ikp("tma_dequeue")
                idx = Int32(0)
                if have_next:
                    idx = cute.arch.shuffle_sync(next_raw, 0)
                    have_next = Boolean(False)
                else:
                    if cutlass.const_expr(STATIC_FIRST):
                        if n_item == 0:
                            idx = bidx
                        else:
                            if lane == 0:
                                idx = cute.arch.atomic_add(gFlags.iterator + F_NEXT, Int32(1), sem="relaxed", scope="gpu")
                            idx = cute.arch.shuffle_sync(idx, 0)
                    else:
                        if lane == 0:
                            idx = cute.arch.atomic_add(gFlags.iterator + F_NEXT, Int32(1), sem="relaxed", scope="gpu")
                        idx = cute.arch.shuffle_sync(idx, 0)
                ikq()
                # publish the raw index first: the epilogue warps build the expert table on
                # their first routed item, and the TMA warp waits for that table below
                slot = (n_item & (RING - 1))
                iph = ((n_item >> 2) & 1)
                ikm("tma_pt", 0)
                cute.arch.mbarrier_wait(iteme_mbar + slot, iph ^ 1)
                ikm("tma_pt", 1)
                if lane == 0:
                    ring_idx[2 * slot] = idx
                    cute.arch.mbarrier_arrive(itemf_mbar + slot)
                n_item = n_item + 1
                if idx >= N_GU_M:
                    # routed items stream Xq / SFB1 written by other CTAs' prologues and
                    # need the expert table
                    need_table = Boolean(True)
                    early_item = Boolean(False)
                    if cutlass.const_expr(EARLY_G1):
                        # G1 items find their expert by running the top-8 themselves; only tickets need the table
                        kind0, j0 = decode_item(idx, nu, spl, M <= SD_LAST_MAXM, N_GU_M)
                        need_table = kind0 != K_G1
                        early_item = (kind0 == K_G1) and (not table_known)
                    if (not router_known) and (not early_item):
                        ikp("tma_router_wait")
                        if lane == 0:
                            spin_wait_geq(gFlags.iterator + F_QUANT, Int32(M))
                        cute.arch.sync_warp()
                        fence_proxy_async_global()
                        router_known = Boolean(True)
                        ikq()
                    if not table_known and need_table:
                        ikp("tma_table_wait")
                        cute.arch.mbarrier_wait(table_mbar, 0)
                        nu = s_misc[0]
                        spl = g1_split(nu)
                        table_known = Boolean(True)
                        ikq()
                ikm("tma_pt", 2)
                kind, j = decode_item(idx, nu, spl, M <= SD_LAST_MAXM, N_GU_M)
                dbg(gFlagsNext, bidx, idx * 16 + kind * 2 + 1)
                ikm("tma_pt", 3)
                dbg(gFlagsNext, bidx, idx * 16 + kind * 2 + 8)
                ikm("tma_pt", 4)
                was_ticket = prev_ticket
                prev_ticket = kind == K_T
                if kind == K_EXIT:
                    running = Boolean(False)
                elif kind == K_GU:
                        # ---- GU: shared gate_up tile mt, k-split ks (24 bf16 k-tiles)
                        ikp("tma_GU", idx)
                        mt = idx % 4
                        ks = idx // 4
                        if cutlass.const_expr(PF_OWN):
                            # rows [mt*128, +128) x k [ks*1024, +1024) bf16: 128 chunks of 2 KB (row stride 12 KB), 4 per lane
                            for r in cutlass.range_constexpr(4):
                                bulk_prefetch_l2(gWGUb.iterator + ((mt * 128 + lane + 32 * r) * (HID * 2) + ks * (KT_GU_M * 64 * 2)),
                                                 KT_GU_M * 64 * 2, pol_pf)
                        tA = p_tAgWGU[(None, mt, None, 0)]
                        tB = p_tBgPRE[(None, 0, None, 0)]
                        # GU_PRE: this CTA's first item (n_item == 1 here, idx == bidx) had its first min(STAGES, KT_GU) weight tiles
                        # issued before the PDL wait (with the stages' full expect_tx): only their pre-row halves are issued now
                        gu_first = sel_i32((n_item == 1) & (idx == bidx), Int32(1), Int32(0))
                        for kt in cutlass.range(KT_GU_M, unroll=1):
                            kk = ks * KT_GU_M + kt
                            s = (kcount & (STAGES - 1))
                            ph = ((kcount >> 3) & 1)
                            take_w = Int32(1)
                            if cutlass.const_expr(GU_PRE):
                                take_w = sel_i32((gu_first != 0) & (kt < Int32(min(STAGES, KT_GU_M))), Int32(0), Int32(1))
                            if take_w != 0:
                                ikp("tma_stage_wait")
                                cute.arch.mbarrier_wait(empty_mbar + s, ph ^ 1)
                                ikq()
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + s, TX_GU)
                                tma_load_shared(tma_wgu, tA[(None, kk)], p_tAsWGU[(None, s)], full_mbar + s, pol_s)
                            if cutlass.const_expr(M == 1):
                                # M = 1: the pre TMA tensor is rank 1 (token mode collapsed); copy the single 128 B row of this
                                # k-tile with a 1-D bulk copy into row 0 of the stage (unswizzled position of row 0)
                                with cute.arch.elect_one():
                                    bulk_g2s(p_tBsPRE[(None, s)].iterator, gPre.iterator + kk * 64, 128, full_mbar + s)
                            else:
                                cute.copy(tma_pre, tB[(None, kk)], p_tBsPRE[(None, s)], tma_bar_ptr=full_mbar + s)
                            kcount = kcount + 1
                        # Do not dequeue another item until this CTA's GU epilogue (partial stores and,
                        # for the last-landing CTA, the split-K reduce + SwiGLU) is done: a CTA that
                        # is busy here must not hold a G1 tile index, or that tile becomes the kernel's tail.
                        if cutlass.const_expr(GU_EDONE_WAIT):
                            cute.arch.mbarrier_wait(edone_mbar + slot, iph)
                        ikq()
                elif kind == K_SD:
                        # ---- SD: shared_down rows [rb*256, +256): 2 tiles x 4 bf16 k-tiles
                        ikp("tma_SD", idx)
                        rb = j
                        if cutlass.const_expr(PF_OWN):
                            # rows [rb*256, +256) x 256 bf16 = 128 KB contiguous: 4 KB per lane (issued before the act wait)
                            bulk_prefetch_l2(gWDb.iterator + (rb * (SD_TPI * 128 * INTER * 2) + lane * 4096), 4096, pol_pf)
                        if lane == 0:
                            spin_wait_geq(gFlags.iterator + F_ACT, Int32(2))
                        cute.arch.sync_warp()
                        fence_proxy_async_global()
                        tB = p_tBgACT[(None, 0, None, 0)]
                        for i in cutlass.range(SD_TPI, unroll=1):
                            mt2 = rb * SD_TPI + i
                            tA = p_tAgWD[(None, mt2, None, 0)]
                            for kt in cutlass.range(KT_SD, unroll=1):
                                s = (kcount & (STAGES - 1))
                                ph = ((kcount >> 3) & 1)
                                ikp("tma_stage_wait")
                                cute.arch.mbarrier_wait(empty_mbar + s, ph ^ 1)
                                ikq()
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + s, TX_BF16)
                                tma_load_shared(tma_wd, tA[(None, kt)], p_tAsWD[(None, s)], full_mbar + s, pol_s)
                                cute.copy(tma_act, tB[(None, kt)], p_tBsACT[(None, s)], tma_bar_ptr=full_mbar + s)
                                kcount = kcount + 1
                        ikq()
                elif kind == K_G1:
                        # ---- G1: expert u, W13 tile mt, K split ks of spl (k-tiles [ks * nk, +nk))
                        ikp("tma_G1", idx)
                        tile = j // spl
                        ks = j - tile * spl
                        u = tile // 4
                        mt = tile % 4
                        e = Int32(0)
                        if cutlass.const_expr(EARLY_G1):
                            if table_known:
                                e = s_uniq_e[u]
                            else:
                                # the token's top-8, u + 1 rounds: the last round's winner is this tile's expert
                                ikp("tma_early_sort", u)
                                sigs_e = poll_logits(Int32(0), lane, gSig)
                                scs_e = []
                                for jj in cutlass.range_constexpr(8):
                                    scs_e.append(sigs_e[jj] + bias8[jj])
                                e = top8_prefix(lane, scs_e, u + 1)
                                ikq()
                                if not router_known:
                                    # the quantized activations (B operand) after the sort: F_QUANT is usually set by now
                                    ikp("tma_router_wait")
                                    if lane == 0:
                                        spin_wait_geq(gFlags.iterator + F_QUANT, Int32(M))
                                    cute.arch.sync_warp()
                                    fence_proxy_async_global()
                                    router_known = Boolean(True)
                                    ikq()
                        else:
                            e = s_uniq_e[u]
                        nk = g1_nkt(spl)
                        kt0 = ks * nk
                        if cutlass.const_expr(PF_ATOMICS):
                            if spl > 1:
                                gG1Pb = cute.recast_ptr(gG1P.iterator, dtype=Int8)
                                if cutlass.const_expr(SPLIT_SENTINEL):
                                    # the tile's S per-split slots (M x 4 lines each): store / poll targets ~2 us from now
                                    if lane < spl * (M * 4):
                                        prefetch_l2(gG1Pb + (((e * 4 + mt) * 6 + lane // (M * 4)) * (MAXM * 128) * 4 + (lane % (M * 4)) * 128))
                                else:
                                    # the tile's split-K partial slot: M x 512 B = M x 4 lines (red.v4 targets, ~2 us from now)
                                    if lane < M * 4:
                                        prefetch_l2(gG1Pb + ((e * 4 + mt) * (MAXM * 128) * 4 + lane * 128))
                        if cutlass.const_expr(PF_HOT):
                            # the epilogue's store / atomic targets for expert e: AQ bytes (M lines of 128 B, lane t), the
                            # tile's AQ scale bytes (4 lines, lanes 16-19), the epoch words (M x 64 B: lanes 20-24) and
                            # the tile's split-K counter line (lane 25)
                            if lane < M:
                                prefetch_l2(gAQb.iterator + ((e * MAXM + lane) * (INTER // 2)))
                            if lane >= 16 and lane < 20:
                                prefetch_l2(gAQSFb.iterator + (e * 2048 + mt * 512 + (lane - 16) * 128))
                            if lane >= 20 and lane < 20 + (M * 64 + 127) // 128:
                                prefetch_l2(cute.recast_ptr(gAQF.iterator, dtype=Int8) + (e * (MAXM * 64) + (lane - 20) * 128))
                            if lane == 25:
                                prefetch_l2(cute.recast_ptr(gFlags.iterator, dtype=Int8) + ((F_G1P + e * 4 + mt) * 4))
                        if cutlass.const_expr(PF_OWN):
                            # the tile's W13 rows (128 x 3 KB = 384 KB contiguous) and their swizzled scales (96 x 512 B = 48 KB
                            # contiguous): 12 KB + 1.5 KB per lane
                            bulk_prefetch_l2(gA1b.iterator + ((e * (2 * INTER) + mt * 128) * (HID // 2) + lane * 12288), 12288, pol_pf)
                            bulk_prefetch_l2(gSFA1b.iterator + ((e * (2 * INTER) + mt * 128) * (HID // 16) + lane * 1536), 1536, pol_pf)
                        if cutlass.const_expr(G1_WIDE_ON):
                            # K-wide stages: G1_WIDE k-tiles per group -> 4 TMA issues + 1 barrier group per G1_WIDE stages
                            # [s0, s0 + G1_WIDE) (every item is a multiple of G1_WIDE stages, so a group never wraps the ring),
                            # all bytes completing on full_mbar[s0]; the other barriers get a plain arrive (the MMA warp
                            # waits s0 first)
                            tAk = p_tAgA1k[(None, mt, 0, None, e)]
                            tSk = p_tAgSFA1k[(None, mt, None, e)]
                            tBk = p_tBgXQk[(None, 0, 0, None, 0)]
                            tBSk = p_tBgSFB1k[(None, 0, None, 0)]
                            kg0 = kt0 // G1_WIDE
                            for g in cutlass.range(nk // G1_WIDE, unroll=1):
                                kk4 = kg0 + g
                                s0 = (kcount & (STAGES - 1))
                                ph0 = ((kcount >> 3) & 1)
                                ikp("tma_stage_wait")
                                for i in cutlass.range_constexpr(G1_WIDE):
                                    cute.arch.mbarrier_wait(empty_mbar + (s0 + i), ph0 ^ 1)
                                ikq()
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + s0, G1_WIDE * TX_FP4)
                                    for i in cutlass.range_constexpr(1, G1_WIDE):
                                        cute.arch.mbarrier_arrive(full_mbar + (s0 + i))
                                sw = s0 // G1_WIDE
                                tma_load(tma_a1k, tAk[(None, kk4)], p_tAsA1k[(None, sw)], full_mbar + s0, pol)
                                tma_load(tma_sfa1k, tSk[(None, kk4)], p_tAsSFA1k[(None, sw)], full_mbar + s0, pol)
                                cute.copy(tma_xqk, tBk[(None, kk4)], p_tBsXQk[(None, sw)], tma_bar_ptr=full_mbar + s0)
                                cute.copy(tma_sfb1k, tBSk[(None, kk4)], p_tBsSFB1k[(None, sw)], tma_bar_ptr=full_mbar + s0)
                                kcount = kcount + G1_WIDE
                        else:
                          tA = p_tAgA1[(None, mt, None, e)]
                          tS = p_tAgSFA1[(None, mt, None, e)]
                          tB = p_tBgXQ[(None, 0, None, 0)]
                          tBS = p_tBgSFB1[(None, 0, None, 0)]
                          for kt in cutlass.range(nk, unroll=1):
                            kk = kt0 + kt
                            s = (kcount & (STAGES - 1))
                            ph = ((kcount >> 3) & 1)
                            ikp("tma_stage_wait")
                            cute.arch.mbarrier_wait(empty_mbar + s, ph ^ 1)
                            ikq()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + s, TX_FP4_A if ABL_NOB else TX_FP4)
                            tma_load(tma_a1, tA[(None, kk)], p_tAsA1[(None, s)], full_mbar + s, pol)
                            tma_load(tma_sfa1, tS[(None, kk)], p_tAsSFA1[(None, s)], full_mbar + s, pol)
                            if cutlass.const_expr(not ABL_NOB):
                                cute.copy(tma_xq, tB[(None, kk)], p_tBsXQ[(None, s)], tma_bar_ptr=full_mbar + s)
                                cute.copy(tma_sfb1, tBS[(None, kk)], p_tBsSFB1[(None, s)], tma_bar_ptr=full_mbar + s)
                            kcount = kcount + 1
                        ikq()
                elif kind == K_T:
                    # ---- G2 ticket j: expert u = j // 12 (table order), W2 rows [rb*512, +512):
                    #      4 tiles, K = 256 (1 k-tile each). The W2 rows and scales do not depend
                    #      on G1, so they stream first; the expert's quantized activations (B side
                    #      buffer, shared by the 4 tiles) are copied once its 4 G1 tiles are published.
                    ikp("tma_G2", idx)
                    u = j // N_G2_PER_E
                    rb = j % N_G2_PER_E
                    e = s_uniq_e[u]
                    dv_early = Int32(0)
                    if cutlass.const_expr(DONE1_EARLY and not NO_DONE1):
                        dv_early = cute.arch.load(gFlags.iterator + F_DONE1 + e, Int32, sem="acquire", scope="gpu")
                    if cutlass.const_expr(PF_ACC_TMA):
                        # the hidden-accumulator lines this ticket's epilogue reds target: M x 16 lines (rows [rb*512, +512))
                        for pi in cutlass.range_constexpr((M * 16 + 31) // 32):
                            pl = lane + pi * 32
                            if pl < M * 16:
                                prefetch_l2(cute.recast_ptr(gAcc.iterator, dtype=Int8) + ((pl // 16) * (HID * 4) + rb * (ROWBLK * 128 * 4) + (pl % 16) * 128))
                    if cutlass.const_expr(PF_TICKET or PF_TICKET_FIRST):
                        # the ticket's W2 rows [rb * 512, +512) x 128 B (64 KB contiguous: 2 KB per lane) and their
                        # scales (512 x 16 B = 8 KB: 256 B per lane)
                        if cutlass.const_expr(PF_TICKET) or (not was_ticket):
                            bulk_prefetch_l2(gA2pf.iterator + ((e * HID + rb * (ROWBLK * 128)) * (INTER // 2) + lane * 2048), 2048, pol_pf)
                            bulk_prefetch_l2(gSFA2pf.iterator + ((e * HID + rb * (ROWBLK * 128)) * (INTER // 16) + lane * 256), 256, pol_pf)
                    if cutlass.const_expr(TICKET_WIDE):
                        # the ticket's 4 stages [s0, s0 + 4) (s0 % 4 == 0): wait the 4 empties, then 2 x 256-row W2 boxes
                        # + 1 x 512-row scale box, all completing on full_mbar[s0]; plain arrives keep the other 3
                        # barriers' phases in step (the MMA warp waits s0 first)
                        s0 = (kcount & (STAGES - 1))
                        ph0 = ((kcount >> 3) & 1)
                        ikp("tma_stage_wait")
                        for i in cutlass.range_constexpr(ROWBLK):
                            cute.arch.mbarrier_wait(empty_mbar + (s0 + i), ph0 ^ 1)
                        ikq()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + s0, ROWBLK * TX_FP4_A)
                            for i in cutlass.range_constexpr(1, ROWBLK):
                                cute.arch.mbarrier_arrive(full_mbar + (s0 + i))
                        if cutlass.const_expr(not ABL_G2DATA):
                            tma_load(tma_a2w, p_tAgA2w[(None, 2 * rb, None, e)][(None, 0)], p_tAsA2w[(None, s0 // 2)], full_mbar + s0, pol)
                            tma_load(tma_a2w, p_tAgA2w[(None, 2 * rb + 1, None, e)][(None, 0)], p_tAsA2w[(None, s0 // 2 + 1)], full_mbar + s0, pol)
                            tma_load(tma_sfa2w, p_tAgSFA2w[(None, rb, None, e)][(None, 0)], p_tAsSFA2w[(None, s0 // 4)], full_mbar + s0, pol)
                    else:
                      for i in cutlass.range(ROWBLK, unroll=1):
                        mt2 = rb * ROWBLK + i
                        tA = p_tAgA2[(None, mt2, None, e)]
                        tS = p_tAgSFA2[(None, mt2, None, e)]
                        s = ((kcount + i) & (STAGES - 1))
                        ph = (((kcount + i) >> 3) & 1)
                        ikp("tma_stage_wait")
                        cute.arch.mbarrier_wait(empty_mbar + s, ph ^ 1)
                        ikq()
                        if cutlass.const_expr(not ABL_G2DATA):
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + s, TX_FP4_A)
                            tma_load(tma_a2, tA[(None, 0)], p_tAsA2[(None, s)], full_mbar + s, pol)
                            tma_load(tma_sfa2, tS[(None, 0)], p_tAsSFA2[(None, s)], full_mbar + s, pol)
                    kcount = kcount + ROWBLK
                    if cutlass.const_expr(M > LATE_NEXT_MAXM):
                        next_raw = atom_add_relaxed_pred(gFlags.iterator + F_NEXT, Int32(1), sel_i32(lane == 0, Int32(1), Int32(0)))
                        have_next = Boolean(True)
                    bslot = (bcount & 1)
                    bph = ((bcount >> 1) & 1)
                    cute.arch.mbarrier_wait(bempty_mbar + bslot, bph ^ 1)
                    ikp("tma_done1_wait")
                    if cutlass.const_expr(not ABL_DONE1):
                        if cutlass.const_expr(DIRECT_B):
                            # poll the expert's self-validating AQ words: lane l = (token l // 16, block l % 16); both
                            # 8 B words of an entry must carry this call's epoch (uniform exit via ballot); the data
                            # itself arrives with the successful poll
                            # lane l: block l % 16 of tokens l // 16 + 2 i; a valid entry is written to the smem side buffer
                            # right away (SW128 K-major B: 8-byte block kb of row t at ((kb // 2) ^ (t % 8)) * 16 +
                            # (kb % 2) * 8; scale byte in the 128x4 SFB layout at (kb // 4) * 512 + t * 16 + kb % 4)
                            dmask = s_umask[u]
                            dkbl = lane & 15
                            dep = epoch.to(Uint64)
                            dep24 = dep & Uint64(0xFFFFFF)
                            dready = Boolean(False)
                            while not dready:
                                dok = Boolean(True)
                                for di in cutlass.range_constexpr((M + 1) // 2):
                                    dtq = Int32(2 * di) + (lane >> 4)
                                    dtqc = sel_i32(dtq < M, dtq, Int32(0))
                                    dwa = ld_u64_relaxed(gAQW.iterator + (((e * MAXM + dtqc) * 16 + dkbl) * 2))
                                    dwb = ld_u64_relaxed(gAQW.iterator + (((e * MAXM + dtqc) * 16 + dkbl) * 2 + 1))
                                    dneed = (dtq < M) & (((dmask >> dtq) & 1) != 0)
                                    dval = ((dwa >> 40) == dep24) & ((dwb >> 32) == dep)
                                    dok = dok & (dval | (~dneed))
                                    if dval & dneed:
                                        qword = (dwa & Uint64(0xFFFFFFFF)) | ((dwb & Uint64(0xFFFFFFFF)) << 32)
                                        sts_u64(stB2 + (bslot * BYTES_B + dtqc * 128 + (((dkbl >> 1) ^ (dtqc & 7)) << 4) + ((dkbl & 1) << 3)), qword)
                                        sts_u8(stSFB2 + (bslot * BYTES_SF + (dkbl >> 2) * 512 + dtqc * 16 + (dkbl & 3)), ((dwa >> 32) & Uint64(0xFF)).to(Uint32))
                                dball = cute.arch.vote_ballot_sync(dok)
                                dready = dball == Int32(-1)
                                if not dready:
                                    nanosleep(AQ_POLL_NS)
                        elif cutlass.const_expr(AQ_EPOCH):
                            # poll the epoch words of the expert's (token in mask, 16-block) entries: lane l covers
                            # block l % 16 of tokens l // 16 + 2 i (acquire loads; uniform exit via ballot)
                            tmask = s_umask[u]
                            fready = Boolean(False)
                            while not fready:
                                okv = Boolean(True)
                                for i in cutlass.range_constexpr((M + 1) // 2):
                                    tq = Int32(2 * i) + (lane >> 4)
                                    tc = sel_i32(tq < M, tq, Int32(M - 1))
                                    fv = cute.arch.load(gAQF.iterator + ((e * MAXM + tc) * 16 + (lane & 15)), Int32, sem="acquire", scope="gpu")
                                    need = (tq < M) & (((tmask >> tq) & 1) != 0)
                                    okv = okv & ((fv == epoch) | (~need))
                                fballot = cute.arch.vote_ballot_sync(okv)
                                fready = fballot == Int32(-1)
                                if not fready:
                                    nanosleep(AQ_POLL_NS)
                        elif cutlass.const_expr(TICKET_SWIGLU):
                            # every (tile, split) item of the expert has published its partial slot
                            spin_wait_geq(gFlags.iterator + F_DONE1 + e, 4 * spl)             # all lanes: uniform exit
                        elif cutlass.const_expr(DONE1_EARLY):
                            if cute.arch.shuffle_sync(dv_early, 0) < Int32(4):
                                if cutlass.const_expr(DONE1_LANE0):
                                    if lane == 0:
                                        spin_wait_geq(gFlags.iterator + F_DONE1 + e, Int32(4))
                                    cute.arch.sync_warp()
                                else:
                                    spin_wait_geq(gFlags.iterator + F_DONE1 + e, Int32(4))  # all lanes: uniform exit
                        else:
                            if cutlass.const_expr(DONE1_LANE0):
                                if lane == 0:
                                    spin_wait_geq(gFlags.iterator + F_DONE1 + e, Int32(4))
                                cute.arch.sync_warp()
                            else:
                                spin_wait_geq(gFlags.iterator + F_DONE1 + e, Int32(4))      # all lanes: uniform exit
                    fence_proxy_async_global()
                    ikq()
                    if cutlass.const_expr(M <= LATE_NEXT_MAXM):
                        # the following queue index: its ~0.4 us round trip overlaps this ticket's B copy / MMA / epilogue
                        # (read at the top of the next iteration); grabbed only now so that a ticket waiting for its
                        # expert's G1 does not strand the index for that long
                        next_raw = atom_add_relaxed_pred(gFlags.iterator + F_NEXT, Int32(1), sel_i32(lane == 0, Int32(1), Int32(0)))
                        have_next = Boolean(True)
                    if cutlass.const_expr(TICKET_SWIGLU):
                        # ---- ticket-side SwiGLU + NVFP4 requantization into the smem side buffer (slot bslot).
                        #      Lane l: token tq = l // 16, 16-block kb = l % 16 (tile mt = kb // 4, warp-row group
                        #      w = kb % 4 of that tile: stored rows [w * 32, +32), BLK32 order: stored row r holds
                        #      up_{2r} (r < 8), gate_{2(r-8)} (8 <= r < 16), up_{2(r-16)+1} (16 <= r < 24),
                        #      gate_{2(r-24)+1} (24 <= r < 32) of the block's 16 intermediate columns).
                        #      The S partial slots are summed; rows not routed to this expert get zeros.
                        ikp("tma_swiglu")
                        tmask = s_umask[u]
                        s_up_e = s_scale[e]
                        s_gate_e = s_scale[NE + e]
                        tq = lane >> 4
                        kbl = lane & 15
                        mt_l = kbl >> 2
                        w_l = kbl & 3
                        in_tok = (tq < M) & (((tmask >> tq) & 1) != 0)
                        tqc = sel_i32(tq < M, tq, Int32(0))
                        # 32 stored rows x S slots: 8 x 16 B loads per slot (all in flight)
                        rows = [Float32(0.0) for _ in range(32)]
                        for ks_l in cutlass.range_constexpr(6):
                            if ks_l < spl:
                                pb = ((e * 4 + mt_l) * 6 + ks_l) * (MAXM * 128) + tqc * 128 + w_l * 32
                                ld = []
                                for q in cutlass.range_constexpr(8):
                                    ld.append(ld_v4_f32(gG1P.iterator + (pb + q * 4)))
                                for q in cutlass.range_constexpr(8):
                                    a0, a1, a2, a3 = ld[q]
                                    rows[4 * q] = rows[4 * q] + a0
                                    rows[4 * q + 1] = rows[4 * q + 1] + a1
                                    rows[4 * q + 2] = rows[4 * q + 2] + a2
                                    rows[4 * q + 3] = rows[4 * q + 3] + a3
                        # intermediate column c: up row = c // 2 (c even) or 16 + c // 2 (c odd); gate row = up row + 8
                        av = []
                        amax = Float32(0.0)
                        for c in cutlass.range_constexpr(16):
                            ru = (c // 2) if (c % 2 == 0) else (16 + c // 2)
                            g = rows[ru + 8] * s_gate_e
                            uu = rows[ru] * s_up_e
                            a = silu_f32(g) * uu
                            a = sel_f32(in_tok, a, Float32(0.0))
                            av.append(a)
                            amax = cute.arch.fmax(amax, cmath.absf(a))
                        sfbits = cvt_e4m3_bits(amax * rcp_ftz(Float32(6.0)))
                        sf_f = e4m3_bits_to_f32(sfbits)
                        scale = Float32(0.0)
                        if amax != Float32(0.0):
                            scale = rcp_ftz(sf_f)
                        qword = Uint64(0)
                        for jj in cutlass.range_constexpr(8):
                            b = cvt_e2m1x2(av[2 * jj] * scale, av[2 * jj + 1] * scale)
                            qword = qword | (b.to(Uint64) << (8 * jj))
                        # smem B (SW128 K-major, row t = 128 B): 8-byte block kb at ((kb // 2) ^ (t % 8)) * 16 + (kb % 2) * 8
                        boff = bslot * BYTES_B + tqc * 128 + (((kbl >> 1) ^ (tqc & 7)) << 4) + ((kbl & 1) << 3)
                        sfoff = bslot * BYTES_SF + (kbl >> 2) * 512 + tqc * 16 + (kbl & 3)
                        if tq < M:
                            sts_u64(stB2 + boff, qword)
                            sts_u8(stSFB2 + sfoff, sfbits)
                        # generic-proxy smem writes -> visible to the async proxy (tcgen05 MMA / s2t copy)
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(bfull_mbar + bslot)
                        ikq()
                    elif cutlass.const_expr(DIRECT_B):
                        # the B operand + scales were written into the side buffer by the poll above
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(bfull_mbar + bslot)
                    else:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(bfull_mbar + bslot, TX_B_SIDE)
                        tB = p_tBgAQ[(None, 0, None, e)]
                        tBS = p_tBgAQSF[(None, 0, None, e)]
                        cute.copy(tma_aq, tB[(None, 0)], p_tBsAQ[(None, bslot)], tma_bar_ptr=bfull_mbar + bslot)
                        cute.copy(tma_aqsf, tBS[(None, 0)], p_tBsAQSF[(None, bslot)], tma_bar_ptr=bfull_mbar + bslot)
                    bcount = bcount + 1
                    ikq()

        # ================================================================ MMA warp
        if warp_idx == MMA_WARP:
            tmem.wait_for_alloc()
            if cutlass.const_expr(ROUTE_LOCAL):
                ikp("epi_route")
                if cutlass.const_expr(ROUTE_CNT):
                    route_gate(False, lane, gFlags, ROUTE_NWARPS)
                for rt in ROUTE_TOKENS[MMA_WARP]:
                    if cutlass.const_expr(rt < M):
                        route_local(Int32(rt), lane, bias8, gSig, s_topk_e, s_topk_w, s_bitmap)
                ikq()
                if cutlass.const_expr(ROUTE_ARRIVE):
                    cute.arch.barrier_arrive(barrier_id=5, number_of_threads=ROUTE_NWARPS * 32)
                else:
                    cute.arch.barrier(barrier_id=5, number_of_threads=ROUTE_NWARPS * 32)
            acc_ptr = tmem.retrieve_ptr(Float32)
            tCtAcc = cute.make_tensor(acc_ptr, tCtAcc_fake.layout)
            tCtAccb = cute.make_tensor(acc_ptr, tCtAccb_fake.layout)
            sfa_tl = bsl.make_tmem_layout_sfa(tiled_mma4, self.tiler4, 16, cute.slice_(sfa_layout, (None, None, None, 0)))
            sfb_tl = bsl.make_tmem_layout_sfb(tiled_mma4, self.tiler4, 16, cute.slice_(sfb_layout, (None, None, None, 0)))
            sfa_tmem_ptr = cute.recast_ptr(acc_ptr + SFA_BASE, dtype=Float8E4M3FN)
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, sfa_tl)
            sfb_tmem_ptr = cute.recast_ptr(acc_ptr + SFB_BASE, dtype=Float8E4M3FN)
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, sfb_tl)

            copy_atom_s2t = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), Float8E4M3FN)
            tCsSFA_c = cute.filter_zeros(sSFA)
            tCtSFA_c = cute.filter_zeros(tCtSFA)
            tc_s2t_a = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFA_c)
            th_s2t_a = tc_s2t_a.get_slice(0)
            tCsSFA_s2t = tcgen05.get_s2t_smem_desc_tensor(tc_s2t_a, th_s2t_a.partition_S(tCsSFA_c))
            tCtSFA_s2t = th_s2t_a.partition_D(tCtSFA_c)
            tCsSFB_c = cute.filter_zeros(sSFB)
            tCtSFB_c = cute.filter_zeros(tCtSFB)
            tc_s2t_b = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFB_c)
            th_s2t_b = tc_s2t_b.get_slice(0)
            tCsSFB_s2t = tcgen05.get_s2t_smem_desc_tensor(tc_s2t_b, th_s2t_b.partition_S(tCsSFB_c))
            tCtSFB_s2t = th_s2t_b.partition_D(tCtSFB_c)
            tCsSFBb_s2t = tcgen05.get_s2t_smem_desc_tensor(tc_s2t_b, th_s2t_b.partition_S(cute.filter_zeros(sSFBb)))

            def sf_slot(part, slot):
                """The s2t destination tensor of TMEM scale slot `slot` (16 columns apart): the slot-0 partition's
                pointer offset in 32-bit column units (the tiled copy must not be re-partitioned inside the loop)."""
                p32 = cute.recast_ptr(part.iterator, dtype=Float32)
                return cute.make_tensor(cute.recast_ptr(p32 + 16 * slot, dtype=Float8E4M3FN), part.layout)

            nu = Int32(0)
            spl = Int32(1)
            table_known = Boolean(False)
            if cutlass.const_expr(EARLY_G1):
                nu = Int32(NU_M1)
                spl = Int32(SPL_M1)
                table_known = Boolean(True)          # decode needs only nu / spl (constants at M = 1)
            n_item = Int32(0)
            kcount = Int32(0)
            acount = Int32(0)              # accumulator ring position
            bcount = Int32(0)              # G2 B side-buffer slot counter
            running = Boolean(True)
            while running:
                slot = (n_item & (RING - 1))
                iph = ((n_item >> 2) & 1)
                cute.arch.mbarrier_wait(itemf_mbar + slot, iph)
                idx = ring_idx[2 * slot]
                if idx < 0:
                    running = Boolean(False)
                else:
                    n_item = n_item + 1
                    ikp("mma_item", idx)
                    if idx >= N_GU_M:
                        if not table_known:
                            cute.arch.mbarrier_wait(table_mbar, 0)
                            nu = s_misc[0]
                            spl = g1_split(nu)
                            table_known = Boolean(True)
                    kind, j = decode_item(idx, nu, spl, M <= SD_LAST_MAXM, N_GU_M)
                    dbg(gFlagsNext, 160 + bidx, idx * 16 + kind * 2)
                    if kind == K_EXIT:
                        running = Boolean(False)
                    n_tiles = Int32(1)
                    n_kt = Int32(KT_GU_M)
                    is_fp4 = Boolean(False)
                    is_g2 = Boolean(False)
                    if kind == K_G1:
                        n_kt = g1_nkt(spl)
                        is_fp4 = Boolean(True)
                    elif kind == K_SD:
                        n_tiles = Int32(SD_TPI)
                        n_kt = Int32(KT_SD)
                    elif kind == K_T:
                        n_tiles = Int32(ROWBLK)
                        n_kt = Int32(1)
                        is_fp4 = Boolean(True)
                        is_g2 = Boolean(True)
                    elif kind != K_GU:
                        n_tiles = Int32(0)
                    bslot = (bcount & 1)
                    # G2: SFB of the side buffer -> TMEM slot STAGES + bslot (SF_STAGED) or the shared slot
                    tCtSFB_g2 = tCtSFB
                    if cutlass.const_expr(SF_STAGED):
                        tCtSFB_g2 = cute.make_tensor(cute.recast_ptr(acc_ptr + (SFB_BASE + 16 * (STAGES + bslot)), dtype=Float8E4M3FN), sfb_tl)
                    if is_g2:
                        # B + SFB for all tiles of the ticket come from the side buffer; SFB -> TMEM once
                        cute.arch.mbarrier_wait(bfull_mbar + bslot, ((bcount >> 1) & 1))
                        if cutlass.const_expr(SF_STAGED):
                            cute.copy(tc_s2t_b, tCsSFBb_s2t[(None, None, None, None, bslot)], sf_slot(tCtSFB_s2t, STAGES + bslot))
                        else:
                            cute.copy(tc_s2t_b, tCsSFBb_s2t[(None, None, None, None, bslot)], tCtSFB_s2t)
                        bcount = bcount + 1
                    if cutlass.const_expr(G2_BATCH_WAIT):
                        if is_g2:
                            ikp("mma_full_wait")
                            for ti in cutlass.range_constexpr(ROWBLK):
                                cute.arch.mbarrier_wait(full_mbar + ((kcount + ti) & (STAGES - 1)), (((kcount + ti) >> 3) & 1))
                            ikq()
                    for ti in cutlass.range(n_tiles, unroll=1):
                        aslot = (acount & (ACC_RING - 1))
                        aph = ((acount >> 3) & 1)
                        cute.arch.mbarrier_wait(acce_mbar + aslot, aph ^ 1)
                        acc4 = tCtAcc[(None, None, None, aslot)]
                        accb = tCtAccb[(None, None, None, aslot)]
                        tiled_mma4.set(tcgen05.Field.ACCUMULATE, False)
                        tiled_mmab.set(tcgen05.Field.ACCUMULATE, False)
                        for kt in cutlass.range(n_kt, unroll=1):
                            s = (kcount & (STAGES - 1))
                            ph = ((kcount >> 3) & 1)
                            ikp("mma_full_wait")
                            if cutlass.const_expr(ABL_G2DATA or G2_BATCH_WAIT):
                                if not is_g2:
                                    cute.arch.mbarrier_wait(full_mbar + s, ph)
                            else:
                                cute.arch.mbarrier_wait(full_mbar + s, ph)
                            ikq()
                            if is_fp4:
                                stage_coord = (None, None, None, None, s)
                                # scale factors of this stage -> their TMEM slot (per stage when SF_STAGED)
                                tCtSFA_s = tCtSFA
                                tCtSFB_s = tCtSFB
                                if cutlass.const_expr(SF_STAGED):
                                    tCtSFA_s = cute.make_tensor(cute.recast_ptr(acc_ptr + (SFA_BASE + 16 * s), dtype=Float8E4M3FN), sfa_tl)
                                    tCtSFB_s = cute.make_tensor(cute.recast_ptr(acc_ptr + (SFB_BASE + 16 * s), dtype=Float8E4M3FN), sfb_tl)
                                    if cutlass.const_expr(not ABL_SFCOPY):
                                        cute.copy(tc_s2t_a, tCsSFA_s2t[stage_coord], sf_slot(tCtSFA_s2t, s))
                                        if not is_g2:
                                            cute.copy(tc_s2t_b, tCsSFB_s2t[stage_coord], sf_slot(tCtSFB_s2t, s))
                                else:
                                    cute.copy(tc_s2t_a, tCsSFA_s2t[stage_coord], tCtSFA_s2t)
                                    if not is_g2:
                                        cute.copy(tc_s2t_b, tCsSFB_s2t[stage_coord], tCtSFB_s2t)
                                if is_g2:
                                    for kb in cutlass.range_constexpr(4):
                                        tiled_mma4.set(tcgen05.Field.SFA, tCtSFA_s[(None, None, kb)].iterator)
                                        tiled_mma4.set(tcgen05.Field.SFB, tCtSFB_g2[(None, None, kb)].iterator)
                                        cute.gemm(tiled_mma4, acc4, tCrA4[(None, None, kb, s)], tCrB4b[(None, None, kb, bslot)], acc4)
                                        tiled_mma4.set(tcgen05.Field.ACCUMULATE, True)
                                else:
                                    for kb in cutlass.range_constexpr(4):
                                        tiled_mma4.set(tcgen05.Field.SFA, tCtSFA_s[(None, None, kb)].iterator)
                                        tiled_mma4.set(tcgen05.Field.SFB, tCtSFB_s[(None, None, kb)].iterator)
                                        cute.gemm(tiled_mma4, acc4, tCrA4[(None, None, kb, s)], tCrB4[(None, None, kb, s)], acc4)
                                        tiled_mma4.set(tcgen05.Field.ACCUMULATE, True)
                            else:
                                for kb in cutlass.range_constexpr(4):
                                    cute.gemm(tiled_mmab, accb, tCrAb[(None, None, kb, s)], tCrBb[(None, None, kb, s)], accb)
                                    tiled_mmab.set(tcgen05.Field.ACCUMULATE, True)
                            with cute.arch.elect_one():
                                tcgen05.commit(empty_mbar + s)
                            kcount = kcount + 1
                        with cute.arch.elect_one():
                            tcgen05.commit(accf_mbar + aslot)
                        acount = acount + 1
                    if is_g2:
                        with cute.arch.elect_one():
                            tcgen05.commit(bempty_mbar + bslot)
                    if running:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(iteme_mbar + slot)
                    ikq()

        # ================================================================ flag warp
        if warp_idx == FLAG_WARP:
            tmem.wait_for_alloc()
            if cutlass.const_expr(ROUTE_LOCAL):
                ikp("epi_route")
                if cutlass.const_expr(ROUTE_CNT):
                    route_gate(False, lane, gFlags, ROUTE_NWARPS)
                for rt in ROUTE_TOKENS[FLAG_WARP]:
                    if cutlass.const_expr(rt < M):
                        route_local(Int32(rt), lane, bias8, gSig, s_topk_e, s_topk_w, s_bitmap)
                ikq()
                if cutlass.const_expr(ROUTE_ARRIVE):
                    cute.arch.barrier_arrive(barrier_id=5, number_of_threads=ROUTE_NWARPS * 32)
                else:
                    cute.arch.barrier(barrier_id=5, number_of_threads=ROUTE_NWARPS * 32)
            if cutlass.const_expr(PF_WD):
                pf_chunk = bidx * 32 + lane
                if pf_chunk < (HID * INTER * 2) // 1024:
                    bulk_prefetch_l2(gWDb.iterator + pf_chunk * 1024, 1024, make_policy("evict_normal"))
            if not DEBUG_PROGRESS:
                # reset the other call's router-score set: its previous user has completed, and the next call (any M)
                # must find every slot at its sentinel. ROUTER_MMA: 64 KB of all-ones (NaN), 512 B per CTA b < 128
                gsn = cute.recast_ptr(gSigNext.iterator, dtype=Uint32)
                if cutlass.const_expr(ROUTER_MMA):
                    if bidx < 4 * MAXM * NE // 128:
                        st_v4_u32(gsn + (bidx * 128 + lane * 4), Uint32(0xFFFFFFFF), Uint32(0xFFFFFFFF), Uint32(0xFFFFFFFF), Uint32(0xFFFFFFFF))
                else:
                    if bidx == 0:
                        for j in cutlass.range_constexpr(MAXM * NE // 128):
                            st_v4_u32(gsn + (j * 128 + lane * 4), Uint32(0xBF800000), Uint32(0xBF800000), Uint32(0xBF800000), Uint32(0xBF800000))
            if bidx == 0 and not DEBUG_PROGRESS:
                # reset the other call's flag set and route set (all ones)
                for j in cutlass.range_constexpr(N_FLAGS // 128):
                    st_v4_u32(gFlagsNext.iterator + (j * 128 + lane * 4), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                if cutlass.const_expr(STATIC_FIRST):
                    if lane == 0:
                        gFlagsNext[F_NEXT] = gdim          # items 0 .. gdim - 1 are taken statically
                grn = cute.recast_ptr(gRouteNext.iterator, dtype=Uint32)
                for j in cutlass.range_constexpr(MAXM * TOPK * 2 // 128):
                    st_v4_u32(grn + (j * 128 + lane * 4), Uint32(0xFFFFFFFF), Uint32(0xFFFFFFFF), Uint32(0xFFFFFFFF), Uint32(0xFFFFFFFF))
            nu = Int32(0)
            spl = Int32(1)
            table_known = Boolean(False)
            if cutlass.const_expr(EARLY_G1 and NO_DONE1):
                nu = Int32(NU_M1)
                spl = Int32(SPL_M1)
                table_known = Boolean(True)          # no s_uniq_e use on the flag warp with AQ_EPOCH (no DONE1)
            n_item = Int32(0)
            fin_gen = Int32(0)                   # finalize requests handed to the epilogue warps
            running = Boolean(True)
            while running:
                slot = (n_item & (RING - 1))
                iph = ((n_item >> 2) & 1)
                cute.arch.mbarrier_wait(itemf_mbar + slot, iph)
                idx = ring_idx[2 * slot]
                n_item = n_item + 1
                if idx >= N_GU_M:
                    if not table_known:
                        cute.arch.mbarrier_wait(table_mbar, 0)
                        nu = s_misc[0]
                        spl = g1_split(nu)
                        table_known = Boolean(True)
                kind, j = decode_item(idx, nu, spl, M <= SD_LAST_MAXM, N_GU_M)
                if kind == K_EXIT:
                    running = Boolean(False)
                if running:
                    ikp("flag_wait")
                    cute.arch.mbarrier_wait(edone_mbar + slot, iph)
                    ikq()
                    dbg(gFlagsNext, 480 + (bidx % 32), idx * 16 + kind * 2 + 8)
                    if kind == K_GU:
                        if cutlass.const_expr(GU_FLAG_ACT):
                            # the column half's counter (acq_rel: the other CTAs' reds are visible once it reads 2 KSG - 1);
                            # the last-landing CTA reduces gate / up (all loads first), act = bf16(silu(bf16 g) * bf16 u),
                            # re-zeroes the partials for the next call and releases F_ACT
                            c = (idx % 4) % 2
                            oldg = Int32(0)
                            if lane == 0:
                                oldg = cute.arch.atomic_add(gFlags.iterator + F_GUT + c, Int32(1), sem="acq_rel", scope="gpu")
                            oldg = cute.arch.shuffle_sync(oldg, 0)
                            if oldg == Int32(2 * KSG - 1):
                                c4 = c * 128 + lane * 4
                                gl = []
                                ul = []
                                for t in cutlass.range_constexpr(M):
                                    gl.append(ld_v4_f32(gGup.iterator + (t * (2 * INTER) + c4)))
                                    ul.append(ld_v4_f32(gGup.iterator + (t * (2 * INTER) + INTER + c4)))
                                gz = cute.recast_ptr(gGup.iterator, dtype=Uint32)
                                for t in cutlass.range_constexpr(M):
                                    g = gl[t]
                                    u = ul[t]
                                    ov = []
                                    for i in cutlass.range_constexpr(2):
                                        g_lo = bf16_bits_to_f32(f32_to_bf16_bits(g[2 * i]))
                                        g_hi = bf16_bits_to_f32(f32_to_bf16_bits(g[2 * i + 1]))
                                        u_lo = bf16_bits_to_f32(f32_to_bf16_bits(u[2 * i]))
                                        u_hi = bf16_bits_to_f32(f32_to_bf16_bits(u[2 * i + 1]))
                                        ov.append(pack_bf16x2(silu_f32(g_lo) * u_lo, silu_f32(g_hi) * u_hi))
                                    st_v2_u32(gAct.iterator + (t * INTER + c4), ov[0], ov[1])
                                    st_v4_u32(gz + (t * (2 * INTER) + c4), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                                    st_v4_u32(gz + (t * (2 * INTER) + INTER + c4), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                                cute.arch.sync_warp()
                                if lane == 0:
                                    red_release_add_i32(gFlags.iterator + F_ACT, Int32(1))
                    elif kind == K_SD:
                        pass                                   # the SD epilogue publishes its own flag
                    elif kind == K_G1 or kind == K_T:
                        ikp("flag_pub")
                        fin_last = Int32(0)
                        if lane == 0:
                            # The epilogue warps' stores happen-before this point through the edone
                            # mbarrier (CTA scope); the release side of the gpu-scope atomic below is
                            # cumulative over them, so no separate fence is needed (cutlass arrive_inc).
                            if kind == K_G1:
                                if cutlass.const_expr(not NO_DONE1 or TICKET_SWIGLU):
                                    # split-K: only the CTA that landed the tile's last partial ran the epilogue and publishes
                                    e = s_uniq_e[(j // spl) // 4]
                                    if ring_idx[2 * slot + 1] != 0:
                                        cute.arch.atomic_add(gFlags.iterator + F_DONE1 + e, Int32(1), sem="release", scope="gpu")
                            else:
                                if cutlass.const_expr(FIN_POLL):
                                    red_release_add_i32(gFlags.iterator + F_BLK + 32 * (j % N_G2_PER_E), Int32(1))
                                elif cutlass.const_expr(FIN_DESIG):
                                    red_release_add_i32(gFlags.iterator + F_BLK + 32 * (j % N_G2_PER_E), Int32(1))
                                    fin_last = sel_i32(j // N_G2_PER_E == nu - 1, Int32(1), Int32(0))
                                else:
                                    oldb = cute.arch.atomic_add(gFlags.iterator + F_BLK + 32 * (j % N_G2_PER_E), Int32(1), sem="acq_rel", scope="gpu")
                                    fin_last = sel_i32(oldb == nu - 1, Int32(1), Int32(0))
                        fin_last = cute.arch.shuffle_sync(fin_last, 0)
                        cute.arch.sync_warp()
                        ikq()
                        if fin_last != 0:
                            if cutlass.const_expr(FIN_DESIG and not FIN_POLL):
                                # designated finalizer: wait (acquire) for the block's nu tickets (own red included)
                                spin_wait_geq(gFlags.iterator + F_BLK + 32 * (j % N_G2_PER_E), nu)      # all lanes: uniform exit
                            # ---- fused finalize of W2 row block rb = j % 12: all nu tickets of the block have
                            #      published (acquired above); wait for the shared expert, then
                            #      hidden[:, 512 rb : +512] = bf16(acc + shared) and re-zero acc for the next call
                            ikp("epi_FIN", idx)
                            handed = Boolean(False)
                            if cutlass.const_expr(FIN_EPI and SD_RED):
                                # the epilogue warps are idle (at the queue's end, F_SD already acquired by them): hand the
                                # block to their 128 threads. The F_BLK acq_rel above is on this warp; the mbarrier
                                # arrive / wait pair orders it before the epilogue warps' loads (CTA scope)
                                if s_misc[4] != 0:
                                    # a previous request must have been consumed (s_misc[5] read, findone arrived)
                                    # before the mbarrier phase and the request word are reused
                                    if fin_gen > 0:
                                        cute.arch.mbarrier_wait(findone_mbar, (fin_gen - 1) & 1)
                                    if lane == 0:
                                        s_misc[5] = j % N_G2_PER_E + 1
                                        cute.arch.mbarrier_arrive(finreq_mbar)
                                    handed = Boolean(True)
                                    fin_gen = fin_gen + 1
                            if not handed:
                                spin_wait_geq(gFlags.iterator + F_SD, Int32(N_SD))          # all lanes (uniform)
                                finalize_block(j % N_G2_PER_E, M, lane, 32, gAcc, gOut, mc_base, self.push, gStamp, self.timing, lc_base, self.push_local)
                            ikq()
                        if cutlass.const_expr(False):
                            hb = (j % N_G2_PER_E) * (ROWBLK * 128) + lane * 4
                            gz = cute.recast_ptr(gAcc.iterator, dtype=Uint32)
                            # FIN_BATCH tokens per batch: all of a batch's loads are in flight together (one
                            # round trip each; with SD_RED only the accumulator is read)
                            for t0 in cutlass.range_constexpr(0, M, FIN_BATCH):
                                av = []
                                sv = []
                                for t in cutlass.range_constexpr(t0, min(t0 + FIN_BATCH, M)):
                                    for q in cutlass.range_constexpr(ROWBLK):
                                        av.append(ld_v4_f32(gAcc.iterator + (t * HID + hb + q * 128)))
                                        if cutlass.const_expr(not SD_RED):
                                            sv.append(ld_v2_u32(gShr.iterator + (t * HID + hb + q * 128)))
                                for ti in cutlass.range_constexpr(min(FIN_BATCH, M - t0)):
                                    t = t0 + ti
                                    for q in cutlass.range_constexpr(ROWBLK):
                                        a0, a1, a2, a3 = av[ti * ROWBLK + q]
                                        if cutlass.const_expr(SD_RED):
                                            st_v2_u32(gOut.iterator + (t * HID + hb + q * 128),
                                                      pack_bf16x2(a0, a1), pack_bf16x2(a2, a3))
                                        else:
                                            s01, s23 = sv[ti * ROWBLK + q]
                                            st_v2_u32(gOut.iterator + (t * HID + hb + q * 128),
                                                      pack_bf16x2(a0 + bf16x2_lo(s01), a1 + bf16x2_hi(s01)),
                                                      pack_bf16x2(a2 + bf16x2_lo(s23), a3 + bf16x2_hi(s23)))
                                        st_v4_u32(gz + (t * HID + hb + q * 128), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                            ikq()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(iteme_mbar + slot)
            if cutlass.const_expr(FIN_EPI and SD_RED):
                # every handed-off finalize must have been consumed before the exit request reuses the mbarrier phase
                # and the request word; then tell the helpers to exit
                if fin_gen > 0:
                    cute.arch.mbarrier_wait(findone_mbar, (fin_gen - 1) & 1)
                if lane == 0:
                    s_misc[5] = Int32(-1)
                    cute.arch.mbarrier_arrive(finreq_mbar)
            if cutlass.const_expr(FIN_POLL):
                # ---- queue exhausted: polling finalizer. Claim finalize sub-blocks (rb, quarter q: 128 columns) from
                #      a counter, spin until the block's nu tickets have published (acquire) and the shared expert is in
                #      the accumulator, then hidden[:, cols] = bf16(acc) and re-zero acc for the next call. The claims
                #      happen before the last tickets complete, so a block is finalized ~one poll after its last red.
                fin_more = Boolean(True)
                while fin_more:
                    fq = Int32(0)
                    if lane == 0:
                        fq = cute.arch.atomic_add(gFlags.iterator + F_FINQ, Int32(1), sem="relaxed", scope="gpu")
                    fq = cute.arch.shuffle_sync(fq, 0)
                    if fq >= N_G2_PER_E * FIN_SPLIT:
                        fin_more = Boolean(False)
                    else:
                        ikp("epi_FIN", fq)
                        frb = fq // FIN_SPLIT
                        fqq = fq % FIN_SPLIT
                        spin_wait_geq(gFlags.iterator + F_BLK + 32 * frb, nu)           # all lanes (uniform exit)
                        spin_wait_geq(gFlags.iterator + F_SD, Int32(N_SD))
                        hb = frb * (ROWBLK * 128) + fqq * (ROWBLK * 128 // FIN_SPLIT) + lane * 4
                        gz = cute.recast_ptr(gAcc.iterator, dtype=Uint32)
                        av = []
                        for t in cutlass.range_constexpr(M):
                            for q in cutlass.range_constexpr(ROWBLK // FIN_SPLIT):
                                av.append(ld_v4_f32(gAcc.iterator + (t * HID + hb + q * 128)))
                        for t in cutlass.range_constexpr(M):
                            for q in cutlass.range_constexpr(ROWBLK // FIN_SPLIT):
                                a0, a1, a2, a3 = av[t * (ROWBLK // FIN_SPLIT) + q]
                                st_v2_u32(gOut.iterator + (t * HID + hb + q * 128), pack_bf16x2(a0, a1), pack_bf16x2(a2, a3))
                                st_v4_u32(gz + (t * HID + hb + q * 128), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                        ikq()

        # ================================================================ epilogue warps
        if warp_idx < NUM_EPI_WARPS:
            tmem.allocate(TMEM_COLS)
            tmem.wait_for_alloc()
            acc_ptr = tmem.retrieve_ptr(Float32)
            tCtAcc = cute.make_tensor(acc_ptr, tCtAcc_fake.layout)
            tAcc0 = tCtAcc[((None, None), 0, 0, 0)]
            copy_atom_t2r = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), Float32)
            tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc0)
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
            cC = cute.make_identity_tensor((128, MAXM))
            tTR_cC = thr_copy_t2r.partition_D(cC)
            tTR_tAccs = [thr_copy_t2r.partition_S(tCtAcc[((None, None), 0, 0, i)]) for i in range(ACC_RING)]
            tTR_rAcc = cute.make_rmem_tensor(tTR_cC.shape, Float32)
            tTR_rAccT = [cute.make_rmem_tensor(tTR_cC.shape, Float32) for _ in range(ROWBLK if G2_HOIST else 1)]
            row = tTR_cC[0][0]          # this thread's accumulator row (0..127)

            nu = Int32(0)
            spl = Int32(1)
            table_known = Boolean(False)
            if cutlass.const_expr(ROUTE_LOCAL):
                # ---- local routing: warp w routes tokens w, w + ROUTE_WARPS, ... (with the MMA and flag warps), then
                #      the four epilogue warps build the unique-expert table
                ikp("epi_route")
                if cutlass.const_expr(ROUTE_CNT):
                    route_gate(warp_idx == 0, lane, gFlags, ROUTE_NWARPS)
                for rnd in cutlass.range_constexpr(EPI_ROUNDS):
                    # round rnd: warp w routes ROUTE_TOKENS[w][rnd] (the presets give every epilogue warp the same count)
                    rt = Int32(-1)
                    for w in cutlass.range_constexpr(NUM_EPI_WARPS):
                        if cutlass.const_expr(rnd < len(ROUTE_TOKENS[w])):
                            rt = sel_i32(warp_idx == w, Int32(ROUTE_TOKENS[w][rnd]), rt)
                    if rt >= 0 and rt < M:
                        route_local(rt, lane, bias8, gSig, s_topk_e, s_topk_w, s_bitmap)
                ikq()
                cute.arch.barrier(barrier_id=5, number_of_threads=ROUTE_NWARPS * 32)
                ikp("epi_table")
                nu = build_table(tidx, M, s_topk_e, s_bitmap, s_uniq_e, s_rank_of, s_umask, s_uslot, s_misc,
                                 table_mbar, s_scale, sc6)
                spl = g1_split(nu)
                table_known = Boolean(True)
                ikq()
            # ---- item loop (non-local scheme: the routing table is built lazily at the first routed item)
            n_item = Int32(0)
            acount = Int32(0)
            running = Boolean(True)
            while running:
                slot = (n_item & (RING - 1))
                iph = ((n_item >> 2) & 1)
                cute.arch.mbarrier_wait(itemf_mbar + slot, iph)
                idx = ring_idx[2 * slot]
                n_item = n_item + 1
                if cutlass.const_expr(not ROUTE_LOCAL):
                  if (idx >= N_GU_M) or TABLE_FIRST:
                    if not table_known:
                        # ---- routing table (needs all CTAs' prologue); built once, at the first item (TABLE_FIRST) or
                        # the first non-GU item
                        ikp("epi_router_wait")
                        if tidx < TOPK * M:
                            # one thread per (token, k): poll its 8-byte (expert, weight) slot until published
                            lo, hi = ld_v2_u32_relaxed(gRoute.iterator + tidx)
                            if cutlass.const_expr(POLL_WAYS == 1):
                                while hi == Uint32(0xFFFFFFFF):
                                    nanosleep(64)
                                    lo, hi = ld_v2_u32_relaxed(gRoute.iterator + tidx)
                            else:
                                nanosleep(POLL_STAGGER_NS)
                                lo2, hi2 = ld_v2_u32_relaxed(gRoute.iterator + tidx)
                                rdone = Boolean(False)
                                while not rdone:
                                    if hi != Uint32(0xFFFFFFFF):
                                        rdone = Boolean(True)
                                    else:
                                        lo, hi = ld_v2_u32_relaxed(gRoute.iterator + tidx)
                                    if hi2 != Uint32(0xFFFFFFFF):
                                        rdone = Boolean(True)
                                        lo = lo2
                                        hi = hi2
                                    else:
                                        lo2, hi2 = ld_v2_u32_relaxed(gRoute.iterator + tidx)
                            s_topk_e[tidx] = hi.to(Int32)
                            s_topk_w[tidx] = bits_f32(lo)
                        cute.arch.barrier(barrier_id=2, number_of_threads=NUM_EPI_WARPS * 32)
                        ikq()
                        ikp("epi_table")
                        if tidx < TOPK * M:
                            ee = s_topk_e[tidx]
                            cute.arch.atomic_or(s_bitmap + (ee >> 5), Int32(1) << (ee & 31))
                        nu = build_table(tidx, M, s_topk_e, s_bitmap, s_uniq_e, s_rank_of, s_umask, s_uslot, s_misc,
                                         table_mbar, s_scale, sc6)
                        spl = g1_split(nu)
                        table_known = Boolean(True)
                        ikq()

                kind, j = decode_item(idx, nu, spl, M <= SD_LAST_MAXM, N_GU_M)
                pub = Int32(1)              # G1 split-K: 1 if this CTA ran the tile's epilogue (the flag warp publishes DONE1)
                dbg(gFlagsNext, 320 + bidx, idx * 16 + kind * 2)
                if kind == K_EXIT:
                    running = Boolean(False)
                    if cutlass.const_expr(TMEM_EARLY_FREE):
                        # all accumulator reads of this CTA are done (the MMA warp is ahead of us and issues nothing after
                        # K_EXIT): release the TMEM now, while the last finalize / publication still runs
                        tmem.relinquish_alloc_permit()
                        tmem.free(acc_ptr, TMEM_COLS)
                if running:
                    if kind == K_GU:
                        # ---------------------------------------------- GU epilogue: fp32 split-K partial
                        ikp("epi_GU", idx)
                        mt = idx % 4
                        ks = idx // 4
                        aslot = (acount & (ACC_RING - 1))
                        aph = ((acount >> 3) & 1)
                        ikp("epi_acc_wait")
                        cute.arch.mbarrier_wait(accf_mbar + aslot, aph)
                        ikq()
                        if aslot == 0:
                            cute.copy(tiled_copy_t2r, tTR_tAccs[0], tTR_rAcc)
                        elif aslot == 1:
                            cute.copy(tiled_copy_t2r, tTR_tAccs[1], tTR_rAcc)
                        elif aslot == 2:
                            cute.copy(tiled_copy_t2r, tTR_tAccs[2], tTR_rAcc)
                        elif aslot == 3:
                            cute.copy(tiled_copy_t2r, tTR_tAccs[3], tTR_rAcc)
                        elif aslot == 4:
                            cute.copy(tiled_copy_t2r, tTR_tAccs[4], tTR_rAcc)
                        elif aslot == 5:
                            cute.copy(tiled_copy_t2r, tTR_tAccs[5], tTR_rAcc)
                        elif aslot == 6:
                            cute.copy(tiled_copy_t2r, tTR_tAccs[6], tTR_rAcc)
                        else:
                            cute.copy(tiled_copy_t2r, tTR_tAccs[7], tTR_rAcc)
                        cute.arch.fence_view_async_tmem_load()
                        cute.arch.mbarrier_arrive(acce_mbar + aslot)
                        acount = acount + 1
                        if cutlass.const_expr(GU_RED):
                            # fp32 partial accumulated into ONE [MAXM][512] buffer with 16-byte vector atomics:
                            # lane 4q gathers rows 4q..4q+3 (consecutive lanes hold consecutive rows) and issues
                            # one red.v4 per token (4x fewer atomic ops than scalar reds; the last-landing CTA
                            # then needs a single load round trip for the reduce instead of KS_GU)
                            is_q = sel_i32(lane % 4 == 0, Int32(1), Int32(0))
                            for t in cutlass.range_constexpr(M):
                                v0 = tTR_rAcc[t]
                                v1 = cute.arch.shuffle_sync_down(v0, 1)
                                v2 = cute.arch.shuffle_sync_down(v0, 2)
                                v3 = cute.arch.shuffle_sync_down(v0, 3)
                                red_add_v4_f32_pred(gGup.iterator + (t * (2 * INTER) + mt * 128 + row), v0, v1, v2, v3, is_q)
                        else:
                            # fp32 partial -> gGup[ks][t][512] with plain stores
                            for t in cutlass.range_constexpr(M):
                                gGup[(ks * MAXM + t) * (2 * INTER) + mt * 128 + row] = tTR_rAcc[t]
                        # column half c = mt % 2 (gate tile c, up tile 2 + c) has 2 * KS_GU partials;
                        # the CTA landing the last one reduces them (fixed order) and computes
                        # act[:, 128c : +128] = silu(gate) * up on its 128 epilogue threads (GU_FLAG_ACT: on the flag
                        # warp instead, after edone).
                        c = mt % 2
                        act_here = Int32(0)
                        if cutlass.const_expr(not GU_FLAG_ACT):
                            cute.arch.barrier(barrier_id=2, number_of_threads=NUM_EPI_WARPS * 32)
                            if tidx == 0:
                                old = cute.arch.atomic_add(gFlags.iterator + F_GUT + c, Int32(1), sem="acq_rel", scope="gpu")
                                s_misc[1] = sel_i32(old == Int32(2 * KSG - 1), Int32(1), Int32(0))
                            cute.arch.barrier(barrier_id=2, number_of_threads=NUM_EPI_WARPS * 32)
                            act_here = s_misc[1]
                        if act_here != 0:
                            c4 = c * 128 + lane * 4              # this thread's 4 columns of the half
                            NR = (M + NUM_EPI_WARPS - 1) // NUM_EPI_WARPS
                            if cutlass.const_expr(GU_RED):
                                # all loads first (one round trip: under the G1 TMA flood every dependent
                                # round trip costs ~4 us), then silu * up -> bf16 act, and re-zero the
                                # accumulator columns of this half for the next call
                                gl = []
                                ul = []
                                for r in cutlass.range_constexpr(NR):
                                    t = r * NUM_EPI_WARPS + warp_idx
                                    tt = sel_i32(t < M, t, Int32(M - 1))          # rows >= M: harmless duplicate load
                                    gl.append(ld_v4_f32(gGup.iterator + (tt * (2 * INTER) + c4)))
                                    ul.append(ld_v4_f32(gGup.iterator + (tt * (2 * INTER) + INTER + c4)))
                                gz = cute.recast_ptr(gGup.iterator, dtype=Uint32)
                                for r in cutlass.range_constexpr(NR):
                                    t = r * NUM_EPI_WARPS + warp_idx
                                    if t < M:
                                        g = gl[r]
                                        u = ul[r]
                                        ov = []
                                        for i in cutlass.range_constexpr(2):
                                            g_lo = bf16_bits_to_f32(f32_to_bf16_bits(g[2 * i]))
                                            g_hi = bf16_bits_to_f32(f32_to_bf16_bits(g[2 * i + 1]))
                                            u_lo = bf16_bits_to_f32(f32_to_bf16_bits(u[2 * i]))
                                            u_hi = bf16_bits_to_f32(f32_to_bf16_bits(u[2 * i + 1]))
                                            ov.append(pack_bf16x2(silu_f32(g_lo) * u_lo, silu_f32(g_hi) * u_hi))
                                        st_v2_u32(gAct.iterator + (t * INTER + c4), ov[0], ov[1])
                                        st_v4_u32(gz + (t * (2 * INTER) + c4), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                                        st_v4_u32(gz + (t * (2 * INTER) + INTER + c4), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                            else:
                                for r in cutlass.range_constexpr(NR):
                                    t = r * NUM_EPI_WARPS + warp_idx
                                    if t < M:
                                        gl2 = []
                                        ul2 = []
                                        for ks2 in cutlass.range_constexpr(KSG):
                                            gl2.append(ld_v4_f32(gGup.iterator + ((ks2 * MAXM + t) * (2 * INTER) + c4)))
                                            ul2.append(ld_v4_f32(gGup.iterator + ((ks2 * MAXM + t) * (2 * INTER) + INTER + c4)))
                                        g = list(gl2[0])
                                        u = list(ul2[0])
                                        for ks2 in cutlass.range_constexpr(1, KSG):
                                            for i in cutlass.range_constexpr(4):
                                                g[i] = g[i] + gl2[ks2][i]
                                                u[i] = u[i] + ul2[ks2][i]
                                        ov2 = []
                                        for i in cutlass.range_constexpr(2):
                                            g_lo = bf16_bits_to_f32(f32_to_bf16_bits(g[2 * i]))
                                            g_hi = bf16_bits_to_f32(f32_to_bf16_bits(g[2 * i + 1]))
                                            u_lo = bf16_bits_to_f32(f32_to_bf16_bits(u[2 * i]))
                                            u_hi = bf16_bits_to_f32(f32_to_bf16_bits(u[2 * i + 1]))
                                            ov2.append(pack_bf16x2(silu_f32(g_lo) * u_lo, silu_f32(g_hi) * u_hi))
                                        st_v2_u32(gAct.iterator + (t * INTER + c4), ov2[0], ov2[1])
                            cute.arch.barrier(barrier_id=2, number_of_threads=NUM_EPI_WARPS * 32)
                            if tidx == 0:
                                red_release_add_i32(gFlags.iterator + F_ACT, Int32(1))
                        ikq()
                    elif kind == K_SD:
                        # ---------------------------------------------- SD epilogue: shared = bf16(acc) -> gmem
                        ikp("epi_SD", idx)
                        rb = j
                        if cutlass.const_expr(PF_ACC_EPI and SD_RED):
                            # the accumulator lines these reds target: M x 8 lines of 128 B (thread tidx -> line tidx)
                            if tidx < M * 8:
                                prefetch_l2(cute.recast_ptr(gAcc.iterator, dtype=Int8) + ((tidx // 8) * (HID * 4) + rb * (SD_TPI * 128 * 4) + (tidx % 8) * 128))
                        for i in cutlass.range(SD_TPI, unroll=1):
                            aslot = (acount & (ACC_RING - 1))
                            aph = ((acount >> 3) & 1)
                            ikp("epi_acc_wait")
                            cute.arch.mbarrier_wait(accf_mbar + aslot, aph)
                            ikq()
                            if aslot == 0:
                                cute.copy(tiled_copy_t2r, tTR_tAccs[0], tTR_rAcc)
                            elif aslot == 1:
                                cute.copy(tiled_copy_t2r, tTR_tAccs[1], tTR_rAcc)
                            elif aslot == 2:
                                cute.copy(tiled_copy_t2r, tTR_tAccs[2], tTR_rAcc)
                            elif aslot == 3:
                                cute.copy(tiled_copy_t2r, tTR_tAccs[3], tTR_rAcc)
                            elif aslot == 4:
                                cute.copy(tiled_copy_t2r, tTR_tAccs[4], tTR_rAcc)
                            elif aslot == 5:
                                cute.copy(tiled_copy_t2r, tTR_tAccs[5], tTR_rAcc)
                            elif aslot == 6:
                                cute.copy(tiled_copy_t2r, tTR_tAccs[6], tTR_rAcc)
                            else:
                                cute.copy(tiled_copy_t2r, tTR_tAccs[7], tTR_rAcc)
                            cute.arch.fence_view_async_tmem_load()
                            cute.arch.mbarrier_arrive(acce_mbar + aslot)
                            acount = acount + 1
                            h = (rb * SD_TPI + i) * 128 + row
                            if cutlass.const_expr(SD_RED):
                                # shared (rounded to bf16 as production's F.linear output) goes straight into the
                                # fp32 hidden accumulator: lane 4q gathers 4 consecutive hidden columns, one red.v4
                                is_q = sel_i32(lane % 4 == 0, Int32(1), Int32(0))
                                for t in cutlass.range_constexpr(M):
                                    v0 = bf16_bits_to_f32(f32_to_bf16_bits(tTR_rAcc[t]))
                                    v1 = cute.arch.shuffle_sync_down(v0, 1)
                                    v2 = cute.arch.shuffle_sync_down(v0, 2)
                                    v3 = cute.arch.shuffle_sync_down(v0, 3)
                                    red_add_v4_f32_pred(gAcc.iterator + (t * HID + h), v0, v1, v2, v3, is_q)
                            else:
                                for t in cutlass.range_constexpr(M):
                                    st_u16(gShr.iterator + (t * HID + h), f32_to_bf16_bits(tTR_rAcc[t]))
                        # publish here (release after the CTA barrier: the reds of all 128 threads are cumulative), not on
                        # the flag warp: a flag warp inside a finalize spins on F_SD, and with the SD items queued after the
                        # tickets (SD_LAST) it may belong to a CTA that still has an SD item to publish
                        cute.arch.barrier(barrier_id=2, number_of_threads=NUM_EPI_WARPS * 32)
                        if tidx == 0:
                            red_release_add_i32(gFlags.iterator + F_SD, Int32(1))
                        ikq()
                    elif kind == K_G1:
                        # ---------------------------------------------- G1 epilogue: SwiGLU + NVFP4 requant
                        ikp("epi_G1", idx)
                        tile = j // spl
                        u = tile // 4
                        mt = tile % 4
                        e = s_uniq_e[u]
                        mask = s_umask[u]
                        s_up = s_scale[e]
                        s_gate = s_scale[NE + e]
                        aslot = (acount & (ACC_RING - 1))
                        aph = ((acount >> 3) & 1)
                        ikp("epi_acc_wait")
                        cute.arch.mbarrier_wait(accf_mbar + aslot, aph)
                        ikq()
                        if aslot == 0:
                            cute.copy(tiled_copy_t2r, tTR_tAccs[0], tTR_rAcc)
                        elif aslot == 1:
                            cute.copy(tiled_copy_t2r, tTR_tAccs[1], tTR_rAcc)
                        elif aslot == 2:
                            cute.copy(tiled_copy_t2r, tTR_tAccs[2], tTR_rAcc)
                        elif aslot == 3:
                            cute.copy(tiled_copy_t2r, tTR_tAccs[3], tTR_rAcc)
                        elif aslot == 4:
                            cute.copy(tiled_copy_t2r, tTR_tAccs[4], tTR_rAcc)
                        elif aslot == 5:
                            cute.copy(tiled_copy_t2r, tTR_tAccs[5], tTR_rAcc)
                        elif aslot == 6:
                            cute.copy(tiled_copy_t2r, tTR_tAccs[6], tTR_rAcc)
                        else:
                            cute.copy(tiled_copy_t2r, tTR_tAccs[7], tTR_rAcc)
                        cute.arch.fence_view_async_tmem_load()
                        cute.arch.mbarrier_arrive(acce_mbar + aslot)
                        acount = acount + 1
                        dbg(gFlagsNext, 320 + bidx, idx * 16 + kind * 2 + 8)
                        is_last = Int32(1)
                        if cutlass.const_expr(TICKET_SWIGLU):
                            if spl > 1:
                                # split-K partial -> its own slot [(e * 4 + mt) * S + ks][t][row] (plain stores; the tickets
                                # sum the S slots); no SwiGLU here
                                ks_e = j - tile * spl
                                pbase = ((e * 4 + mt) * 6 + ks_e) * (MAXM * 128)
                                for t in cutlass.range_constexpr(M):
                                    if ((mask >> t) & 1) != 0:
                                        gG1P[pbase + t * 128 + row] = tTR_rAcc[t]
                                is_last = Int32(0)
                        elif cutlass.const_expr(SPLIT_SENTINEL):
                          if spl > 1:
                            ks_e = j - tile * spl
                            if ks_e != spl - 1:
                                # partial CTA: this K-split's fp32 partials -> slot ks_e (plain stores; no SwiGLU here)
                                pbase = ((e * 4 + mt) * 6 + ks_e) * (MAXM * 128)
                                for t in cutlass.range_constexpr(M):
                                    if ((mask >> t) & 1) != 0:
                                        gG1P[pbase + t * 128 + row] = tTR_rAcc[t]
                                is_last = Int32(0)
                            else:
                                # designated epilogue CTA: poll the other S - 1 slots until every word of the routed tokens
                                # has been written (!= sentinel), add them, refill the sentinel
                                ikp("epi_g1_sum")
                                pbase0 = (e * 4 + mt) * 6 * (MAXM * 128)
                                for ks_o in cutlass.range_constexpr(5):
                                    if ks_o < spl - 1:
                                        pb = pbase0 + ks_o * (MAXM * 128)
                                        pready = Boolean(False)
                                        while not pready:
                                            pok = Boolean(True)
                                            pv = []
                                            for t in cutlass.range_constexpr(M):
                                                pv.append(ld_f32_relaxed(gG1P.iterator + (pb + t * 128 + row)))
                                            for t in cutlass.range_constexpr(M):
                                                if ((mask >> t) & 1) != 0:
                                                    pok = pok & (f32_bits(pv[t]) != Uint32(0xFFFFFFFF))
                                            pready = pok
                                            if pready:
                                                for t in cutlass.range_constexpr(M):
                                                    if ((mask >> t) & 1) != 0:
                                                        tTR_rAcc[t] = tTR_rAcc[t] + pv[t]
                                                        gG1P[pb + t * 128 + row] = bits_f32(Uint32(0xFFFFFFFF))
                                            else:
                                                nanosleep(128)
                                ikq()
                        elif spl > 1:
                            # split-K partial: red.v4 (lane 4q gathers rows 4q..4q+3) into the tile's fp32 buffer [t][128],
                            # then the tile's arrival counter (acq_rel); the CTA landing the last partial reads the sum back
                            # with coherent loads into tTR_rAcc (the epilogue below then runs as for an unsplit tile) and
                            # re-zeroes the buffer for the next call
                            pbase = (e * 4 + mt) * (MAXM * 128)
                            is_q = sel_i32(lane % 4 == 0, Int32(1), Int32(0))
                            for t in cutlass.range_constexpr(M):
                                v0 = tTR_rAcc[t]
                                v1 = cute.arch.shuffle_sync_down(v0, 1)
                                v2 = cute.arch.shuffle_sync_down(v0, 2)
                                v3 = cute.arch.shuffle_sync_down(v0, 3)
                                red_add_v4_f32_pred(gG1P.iterator + (pbase + t * 128 + row), v0, v1, v2, v3, is_q)
                            cute.arch.barrier(barrier_id=2, number_of_threads=NUM_EPI_WARPS * 32)
                            if tidx == 0:
                                oldp = cute.arch.atomic_add(gFlags.iterator + F_G1P + (e * 4 + mt), Int32(1), sem="acq_rel", scope="gpu")
                                s_misc[2] = sel_i32(oldp == spl - 1, Int32(1), Int32(0))
                            cute.arch.barrier(barrier_id=2, number_of_threads=NUM_EPI_WARPS * 32)
                            is_last = s_misc[2]
                            if is_last != 0:
                                ikp("epi_g1_sum")
                                sums = []
                                for t in cutlass.range_constexpr(M):
                                    sums.append(ld_f32_relaxed(gG1P.iterator + (pbase + t * 128 + row)))
                                for t in cutlass.range_constexpr(M):
                                    tTR_rAcc[t] = sums[t]
                                    gG1P[pbase + t * 128 + row] = Float32(0.0)
                                ikq()
                        pub = is_last
                        if cutlass.const_expr(TICKET_SWIGLU):
                            pub = Int32(1)                        # every split item is published (DONE1 target 4 * S)
                        kb = mt * 4 + warp_idx                    # 16-block of the intermediate dim
                        # Rolled token loop (compact, re-executed code: the kernel is
                        # instruction-fetch bound on straight-line code); the accumulator
                        # column is picked with selects. Rows not routed to this expert
                        # (mask) are skipped.
                        for t in cutlass.range(M, unroll=1):
                            if (((mask >> t) & 1) != 0) and (is_last != 0):
                                v = tTR_rAcc[0]
                                for tt in cutlass.range_constexpr(1, M):
                                    v = sel_f32(t == tt, tTR_rAcc[tt], v)
                                g_raw = cute.arch.shuffle_sync_down(v, 8)
                                gate = g_raw * s_gate
                                up = v * s_up
                                av = silu_f32(gate) * up
                                am = cmath.absf(av)
                                am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 1))
                                am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 2))
                                am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 4))
                                am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 16))
                                sfbits = cvt_e4m3_bits(am * rcp_ftz(Float32(6.0)))
                                sf_f = e4m3_bits_to_f32(sfbits)
                                scale = Float32(0.0)
                                if am != Float32(0.0):
                                    scale = rcp_ftz(sf_f)
                                q = cvt_e2m1x2(av * scale, Float32(0.0))          # low nibble = this lane's code
                                q_hi = cute.arch.shuffle_sync_down(q, 16)
                                byte = q | (q_hi << 4)
                                if cutlass.const_expr(DIRECT_B):
                                    # the block's 8 codes bytes (lanes 0-7) -> two 4 B words on lane 0, published as two
                                    # self-validating 8 B words (plain stores; see DIRECT_B_MAXM)
                                    b1 = cute.arch.shuffle_sync(byte, 1)
                                    b2 = cute.arch.shuffle_sync(byte, 2)
                                    b3 = cute.arch.shuffle_sync(byte, 3)
                                    b4 = cute.arch.shuffle_sync(byte, 4)
                                    b5 = cute.arch.shuffle_sync(byte, 5)
                                    b6 = cute.arch.shuffle_sync(byte, 6)
                                    b7 = cute.arch.shuffle_sync(byte, 7)
                                    w0 = byte | (b1 << 8) | (b2 << 16) | (b3 << 24)
                                    w1 = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24)
                                    if lane == 0:
                                        ep64 = epoch.to(Uint64)
                                        wa = w0.to(Uint64) | (sfbits.to(Uint64) << 32) | ((ep64 & Uint64(0xFFFFFF)) << 40)
                                        wb = w1.to(Uint64) | (ep64 << 32)
                                        st_u64(gAQW.iterator + (((e * MAXM + t) * 16 + kb) * 2), wa)
                                        st_u64(gAQW.iterator + (((e * MAXM + t) * 16 + kb) * 2 + 1), wb)
                                else:
                                    if lane < 8:
                                        st_u8(gAQb.iterator + ((e * MAXM + t) * (INTER // 2) + kb * 8 + lane), byte)
                                    if lane == 0:
                                        st_u8(gAQSFb.iterator + (e * 2048 + mt * 512 + t * 16 + warp_idx), sfbits)
                        if cutlass.const_expr(AQ_EPOCH):
                            if is_last != 0:
                                cute.arch.sync_warp()
                                if lane == 0:
                                    fence_acq_rel_gpu()
                                    for t in cutlass.range_constexpr(M):
                                        if ((mask >> t) & 1) != 0:
                                            gAQF[(e * MAXM + t) * 16 + kb] = epoch
                        dbg(gFlagsNext, 320 + bidx, idx * 16 + kind * 2 + 9)
                        ikq()
                    elif kind == K_T:
                        # ---------------------------------------------- G2 epilogue: y = bf16(acc * s2)
                        ikp("epi_G2", idx)
                        rb = j % N_G2_PER_E
                        u = j // N_G2_PER_E
                        if cutlass.const_expr(PF_ACC_EPI):
                            # the accumulator lines this ticket's reds target: M x 16 lines of 128 B (2 per thread max)
                            for pi in cutlass.range_constexpr((M * 16 + NUM_EPI_WARPS * 32 - 1) // (NUM_EPI_WARPS * 32)):
                                pl = tidx + pi * (NUM_EPI_WARPS * 32)
                                if pl < M * 16:
                                    prefetch_l2(cute.recast_ptr(gAcc.iterator, dtype=Int8) + ((pl // 16) * (HID * 4) + rb * (ROWBLK * 128 * 4) + (pl % 16) * 128))
                        e = s_uniq_e[u]
                        mask = s_umask[u]
                        slot_words = [s_uslot[2 * u], s_uslot[2 * u + 1]]
                        s2 = s_scale[2 * NE + e]
                        # per token: its routing weight for this expert (slot k of token t)
                        wk = []
                        for t in cutlass.range_constexpr(M):
                            kk = (slot_words[t // 8] >> (4 * (t % 8))) & Int32(15)
                            wk.append(s_topk_w[t * TOPK + kk])
                        if cutlass.const_expr(G2_HOIST):
                            # all ROWBLK accumulators -> registers first (one tmem-load latency per ticket instead
                            # of ROWBLK), then the token loop over the register-resident tiles
                            aslot0 = (acount & (ACC_RING - 1))
                            for i in cutlass.range_constexpr(ROWBLK):
                                ikp("epi_acc_wait")
                                cute.arch.mbarrier_wait(accf_mbar + ((acount + i) & (ACC_RING - 1)), (((acount + i) >> 3) & 1))
                                ikq()
                            for s0 in cutlass.range_constexpr(ACC_RING):
                                if aslot0 == s0:
                                    for i in cutlass.range_constexpr(ROWBLK):
                                        cute.copy(tiled_copy_t2r, tTR_tAccs[(s0 + i) % ACC_RING], tTR_rAccT[i])
                            cute.arch.fence_view_async_tmem_load()
                            for i in cutlass.range_constexpr(ROWBLK):
                                cute.arch.mbarrier_arrive(acce_mbar + ((acount + i) & (ACC_RING - 1)))
                            acount = acount + ROWBLK
                            ikp("g2_red")
                            lane8 = sel_i32(lane < 8, Int32(1), Int32(0))
                            if cutlass.const_expr(ABL_G2EPI):
                                mask = Int32(0)
                            if cutlass.const_expr(G2_ROLLED):
                                # rolled token loop: the token's routing weight and accumulator column are picked with
                                # selects (compact, re-executed code); stored row J = plain hidden column
                                # (J - lane) + (lane % 8) * 4 + lane // 8
                                hcol = (rb * ROWBLK) * 128 + (row - lane) + (lane % 8) * 4 + lane // 8
                                is_ev = sel_i32((lane // 8) % 2 == 0, Int32(1), Int32(0))     # G2_VEC 2: lanes holding even columns
                                for t in cutlass.range(M, unroll=1):
                                    if ((mask >> t) & 1) != 0:
                                        kk_t = (sel_i32(t < 8, slot_words[0], slot_words[1]) >> (4 * (t & 7))) & Int32(15)
                                        wkt = s_topk_w[t * TOPK + kk_t]
                                        for i in cutlass.range_constexpr(ROWBLK):
                                            v = tTR_rAccT[i][0]
                                            for tt in cutlass.range_constexpr(1, M):
                                                v = sel_f32(t == tt, tTR_rAccT[i][tt], v)
                                            v0 = wkt * bf16_bits_to_f32(f32_to_bf16_bits(v * s2))
                                            if cutlass.const_expr(ABL_REDSCRATCH):
                                                red_add_f32(gGup.iterator + (lane * 4 + i), v0)
                                            elif cutlass.const_expr(G2_VEC == 2):
                                                v1 = cute.arch.shuffle_sync_down(v0, 8)
                                                red_add_v2_f32_pred(gAcc.iterator + (t * HID + hcol + i * 128), v0, v1, is_ev)
                                            else:
                                                red_add_f32(gAcc.iterator + (t * HID + hcol + i * 128), v0)
                                ikq()
                            else:
                              for t in cutlass.range_constexpr(M):
                                if ((mask >> t) & 1) != 0:
                                    for i in cutlass.range_constexpr(ROWBLK):
                                        J = (rb * ROWBLK + i) * 128 + row
                                        v0 = wk[t] * bf16_bits_to_f32(f32_to_bf16_bits(tTR_rAccT[i][t] * s2))
                                        if cutlass.const_expr(G2_SCALAR):
                                            # stored row J = plain hidden column (J - lane) + (lane % 8) * 4 + lane // 8
                                            red_add_f32(gAcc.iterator + (t * HID + (J - lane) + (lane % 8) * 4 + lane // 8), v0)
                                        else:
                                            h4 = (J - lane) + lane * 4
                                            v1 = cute.arch.shuffle_sync_down(v0, 8)
                                            v2 = cute.arch.shuffle_sync_down(v0, 16)
                                            v3 = cute.arch.shuffle_sync_down(v0, 24)
                                            red_add_v4_f32_pred(gAcc.iterator + (t * HID + h4), v0, v1, v2, v3, lane8)
                        else:
                            for i in cutlass.range(ROWBLK, unroll=1):
                                aslot = (acount & (ACC_RING - 1))
                                aph = ((acount >> 3) & 1)
                                ikp("epi_acc_wait")
                                cute.arch.mbarrier_wait(accf_mbar + aslot, aph)
                                ikq()
                                if aslot == 0:
                                    cute.copy(tiled_copy_t2r, tTR_tAccs[0], tTR_rAcc)
                                elif aslot == 1:
                                    cute.copy(tiled_copy_t2r, tTR_tAccs[1], tTR_rAcc)
                                elif aslot == 2:
                                    cute.copy(tiled_copy_t2r, tTR_tAccs[2], tTR_rAcc)
                                elif aslot == 3:
                                    cute.copy(tiled_copy_t2r, tTR_tAccs[3], tTR_rAcc)
                                elif aslot == 4:
                                    cute.copy(tiled_copy_t2r, tTR_tAccs[4], tTR_rAcc)
                                elif aslot == 5:
                                    cute.copy(tiled_copy_t2r, tTR_tAccs[5], tTR_rAcc)
                                elif aslot == 6:
                                    cute.copy(tiled_copy_t2r, tTR_tAccs[6], tTR_rAcc)
                                else:
                                    cute.copy(tiled_copy_t2r, tTR_tAccs[7], tTR_rAcc)
                                cute.arch.fence_view_async_tmem_load()
                                cute.arch.mbarrier_arrive(acce_mbar + aslot)
                                acount = acount + 1
                                J = (rb * ROWBLK + i) * 128 + row
                                # stored W2 rows are BLK32-shuffled: lane l holds plain row (l % 8) * 4 + l // 8 of its
                                # 32-row group, so lanes l, l+8, l+16, l+24 hold 4 consecutive hidden columns
                                h4 = (J - lane) + lane * 4
                                for t in cutlass.range_constexpr(M):
                                    if ((mask >> t) & 1) != 0:
                                        # y = bf16(acc * s2) as in production, then fp32 w_k * y into the accumulator
                                        v0 = wk[t] * bf16_bits_to_f32(f32_to_bf16_bits(tTR_rAcc[t] * s2))
                                        v1 = cute.arch.shuffle_sync_down(v0, 8)
                                        v2 = cute.arch.shuffle_sync_down(v0, 16)
                                        v3 = cute.arch.shuffle_sync_down(v0, 24)
                                        if lane < 8:
                                            red_add_v4_f32(gAcc.iterator + (t * HID + h4), v0, v1, v2, v3)
                        ikq()
                    # this item's global stores are issued: the flag warp publishes them
                    if tidx == 0:
                        ring_idx[2 * slot + 1] = pub
                    cute.arch.mbarrier_arrive(edone_mbar + slot)
                    with cute.arch.elect_one():
                        if warp_idx == 0:
                            cute.arch.mbarrier_arrive(iteme_mbar + slot)
            if cutlass.const_expr(FIN_EPI and SD_RED):
                # ---- queue exhausted: help the flag warp finalize (requests arrive on finreq_mbar with the row block in
                #      s_misc[5]; -1 = exit). Announce idleness first (CTA barrier: all four warps are here).
                cute.arch.barrier(barrier_id=2, number_of_threads=NUM_EPI_WARPS * 32)
                # the shared expert must be in the accumulator before any finalize: acquire F_SD now (idle time), so
                # that a handed-off block needs no gmem round trip on the flag warp
                spin_wait_geq(gFlags.iterator + F_SD, Int32(N_SD))
                cute.arch.barrier(barrier_id=2, number_of_threads=NUM_EPI_WARPS * 32)
                if tidx == 0:
                    s_misc[4] = Int32(1)
                fin_ph = Int32(0)
                helping = Boolean(True)
                while helping:
                    cute.arch.mbarrier_wait(finreq_mbar, fin_ph)
                    fin_ph = fin_ph ^ 1
                    freq = s_misc[5]
                    if freq < 0:
                        helping = Boolean(False)
                    else:
                        ikp("epi_FIN", freq)
                        finalize_block(freq - 1, M, tidx, NUM_EPI_WARPS * 32, gAcc, gOut, mc_base, self.push, gStamp, self.timing, lc_base, self.push_local)
                        ikq()
                        # all threads have read s_misc[5] before the flag warp may overwrite it: sync the helpers
                        cute.arch.barrier(barrier_id=2, number_of_threads=NUM_EPI_WARPS * 32)
                        if tidx == 0:
                            cute.arch.mbarrier_arrive(findone_mbar)
            cute.arch.barrier(barrier_id=2, number_of_threads=NUM_EPI_WARPS * 32)
            if cutlass.const_expr(not TMEM_EARLY_FREE):
                tmem.relinquish_alloc_permit()
                tmem.free(acc_ptr, TMEM_COLS)
        # ---------------------------------------------------------------- (solution) the fused all-reduce seam
        # CTAs 0 .. M-1, one row each, after every warp's queue work: poll the 8 ranks' slots of the row in this
        # rank's slot buffer until no 16-byte chunk still holds the sentinel (every rank's finalize pushed its words
        # with multicast stores: the data is its own flag), sum the partials in f32 in rank order, add residual_out,
        # write residual_next, RMSNorm with gamma, write pre_next -- the next layer's input seam without a kernel.
        # Deadlock-free: producers never wait on these CTAs, and the slowest rank's finalize ends its kernel.
        if cutlass.const_expr(self.seam):
            if bidx < M:
                seam_row(bidx, tidx, gSlots, gSRes, gSGamma, gSNorm, gSNRes, s_seam, Float32(self.seam_eps))
        if tidx == 0:
            gCnt[bidx] = cnt_prev + Int32(1)      # (solution) this call counted: the next call's parity / epoch


# ----------------------------------------------------------------------------- host side
_STATE: dict = {}


def _flags_init(num_sms: int, dev):
    fl = torch.zeros(2 * N_FLAGS, dtype=torch.int32, device=dev)
    if STATIC_FIRST:
        fl[F_NEXT] = num_sms
        fl[N_FLAGS + F_NEXT] = num_sms
    return fl


def _get_state(device):
    key = device.index if device.index is not None else torch.cuda.current_device()
    st = _STATE.get(key)
    if st is None:
        props = torch.cuda.get_device_properties(key)
        num_sms = props.multi_processor_count
        dev = torch.device("cuda", key)
        st = {
            "num_sms": num_sms,
            "xq": torch.zeros(MAXM * HID // 2, dtype=torch.uint8, device=dev),
            "sfb1": torch.zeros(96 * 512, dtype=torch.uint8, device=dev),
            # double-buffered across calls (set k % 2 read, the other reset): sigmoids (sentinel -1) and
            # (expert << 32 | weight bits) route pairs (sentinel all-ones)
            # ROUTER_MMA: K-quarter partial logits [4][MAXM][NE] (sentinel all-ones = NaN); else sigmoids (-1.0)
            "sig": (torch.full((2 * 4 * NE * MAXM,), -1, dtype=torch.int32, device=dev).view(torch.float32) if ROUTER_MMA
                    else torch.full((2 * 4 * NE * MAXM,), -1.0, dtype=torch.float32, device=dev)),
            "route": torch.full((2 * MAXM * TOPK,), -1, dtype=torch.int64, device=dev),
            "aq": torch.zeros(NE * MAXM * INTER // 2, dtype=torch.uint8, device=dev),
            "aqsf": torch.zeros(NE * 2048, dtype=torch.uint8, device=dev),
            "proj": torch.zeros(MAXM * 2 * INTER, dtype=torch.bfloat16, device=dev),
            "act": torch.zeros(MAXM * INTER, dtype=torch.bfloat16, device=dev),
            "acc": torch.zeros(MAXM * HID, dtype=torch.float32, device=dev),
            # G1 split-K partials (6 slots per tile): sentinel-filled (0xFFFFFFFF) for SPLIT_SENTINEL, zero for the red path
            "g1p": (torch.full((NE * 4 * 6 * MAXM * 128,), -1, dtype=torch.int32, device=dev).view(torch.float32) if SPLIT_SENTINEL
                    else torch.zeros(NE * 4 * 6 * MAXM * 128, dtype=torch.float32, device=dev)),
            "flags": _flags_init(num_sms, dev),
            # the device epoch word (solution change): 0 at allocation; the seam kernel preceding every call bumps it,
            # so call k runs with epoch k (>= 1) and parity set k & 1 -- see MoeKernel.kernel
            "cnt": torch.zeros(num_sms, dtype=torch.int32, device=dev),
            "dummy": torch.zeros(64, dtype=torch.int32, device=dev),
            "stamps": torch.zeros(16, dtype=torch.int64, device=dev),     # (solution) finalize push stamps (timing)
            "timing": False,
            # (solution) the multicast byte address of this rank's slot in the seam's buffer (0 = no push; set_push)
            "push_base": 0,
            "push_local": 0,      # (solution) the LOCAL byte address of the seam's own-copy buffer (0 = no local copy)
            "aqf": torch.zeros(NE * MAXM * 16, dtype=torch.int32, device=dev),   # AQ epoch words (see AQ_EPOCH)
            "aqw": torch.zeros(NE * MAXM * 16 * 2, dtype=torch.int64, device=dev),   # self-validating AQ words (DIRECT_B)
            "gup": torch.zeros(max(KS_GU, KS_GU_SMALL) * MAXM * 2 * INTER, dtype=torch.float32, device=dev),   # gate_up split-K partials
            "shr": torch.zeros(MAXM * HID, dtype=torch.bfloat16, device=dev),
            "compiled": {},
        }
        _STATE[key] = st
    return st


def _ptr(dtype, t, align=16):
    return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


@torch.no_grad()
def run(
    pre, router_w, routing_bias, act_scale_inv,
    gemm1_weights, gemm1_weights_scale, gemm2_weights, gemm2_weights_scale,
    output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar,
    shared_gate_up_weight, shared_down_weight, seam=None, ready=None, **kwargs,
):
    """seam (solution): (slots, residual_out, gamma, pre_next, residual_next, eps) -- the kernel's tail then also
    computes the next layer's input seam from the slot buffer every rank's finalize pushed into (set_push)."""
    dev = pre.device
    st = _get_state(dev)
    M = pre.shape[0]
    out = torch.empty(M, HID, dtype=torch.bfloat16, device=dev)
    if seam is not None:
        assert st["push_base"] != 0, 'the fused seam needs the finalize push (set_push)'
        slots, sres, sgamma, snorm, snres, seps = seam
        seam_ptrs = (_ptr(BFloat16, slots), _ptr(BFloat16, sres), _ptr(BFloat16, sgamma), _ptr(BFloat16, snorm),
                     _ptr(BFloat16, snres))
    else:
        seps = 0.0
        seam_ptrs = tuple(_ptr(BFloat16, st["dummy"]) for _ in range(5))
    stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (
        _ptr(BFloat16, pre), _ptr(BFloat16, router_w), _ptr(Float32, routing_bias), _ptr(Float32, act_scale_inv, 4),
        _ptr(Float4E2M1FN, gemm1_weights, 32), _ptr(Float8E4M3FN, gemm1_weights_scale, 32),
        _ptr(Float4E2M1FN, gemm2_weights, 32), _ptr(Float8E4M3FN, gemm2_weights_scale, 32),
        _ptr(Float32, output1_scale_scalar), _ptr(Float32, output1_scale_gate_scalar), _ptr(Float32, output2_scale_scalar),
        _ptr(BFloat16, shared_gate_up_weight), _ptr(BFloat16, shared_down_weight),
        _ptr(BFloat16, out),
        _ptr(Float4E2M1FN, st["xq"], 32), _ptr(Float8E4M3FN, st["sfb1"], 32),
        _ptr(Float32, st["sig"]),
        _ptr(Float4E2M1FN, st["aq"], 32), _ptr(Float8E4M3FN, st["aqsf"], 32),
        _ptr(BFloat16, st["proj"]), _ptr(BFloat16, st["act"]),
        _ptr(Float32, st["acc"]), _ptr(Float32, st["g1p"]), _ptr(Int32, st["flags"]),
        _ptr(Float32, st["gup"]), _ptr(BFloat16, st["shr"]), _ptr(Int64, st["route"]),
        _ptr(Int32, st["aqf"]), _ptr(Int64, st["aqw"]), _ptr(Int32, st["cnt"], 4),
        Int64(st["push_base"]), *seam_ptrs, _ptr(Int64, st["stamps"], 8),
        _ptr(Int32, ready if ready is not None else st["dummy"], 4), Int64(st["push_local"]),
        stream,
    )
    key = (M, st["push_base"] != 0, seam is not None, float(seps), TMA_POLICY, TMA_POLICY_SHARED, st["timing"], PUSH16,
           ROUTE_ASSIGN, ready is not None, st["push_local"] != 0, G1_SPLIT_OVER)
    fn = st["compiled"].get(key)
    if fn is None:
        fn = cute.compile(MoeKernel(st["num_sms"], M, push=st["push_base"] != 0, seam=seam is not None, seam_eps=float(seps),
                                    timing=st["timing"], ready_wait=ready is not None,
                                    push_local=st["push_local"] != 0), *args)
        st["compiled"][key] = fn
    fn(*args)
    return out


def set_timing(device, on: bool) -> None:
    """(solution) Diagnostic: the finalize pushes stamp %globaltimer into finalize_stamps(device)[row block]."""
    _get_state(device)["timing"] = bool(on)


def finalize_stamps(device) -> torch.Tensor:
    return _get_state(device)["stamps"]


def set_push(device, base_addr: int, local_addr: int = 0) -> None:
    """(solution) Make every kernel of this device push `hidden` into the seam's slot buffer at multicast byte address
    `base_addr` (allreduce_norm.SeamBuffers.push_base); 0 turns it off. `local_addr`: the local own-copy buffer
    (SeamBuffers.push_local_base) the finalize also plain-stores into (0 = none)."""
    _get_state(device)["push_base"] = int(base_addr)
    _get_state(device)["push_local"] = int(local_addr) if base_addr else 0


def rearm(device):
    """Put everything a call validates against the host's counters back at its sentinel, for CUDA graphs. The parity
    and the AQ epoch are host counters passed as kernel arguments, so a graph freezes them: with 75 MoE layers per
    replay the first call of a replay would start on the parity set the last call of the previous one left dirty, and
    call i of every replay runs with the same epoch, so the self-validating AQ words (DIRECT_B) the previous replay's
    call i stored would pass its epoch check before this call's G1 wrote them. One rearm per forward before the first
    call: both parity sets as _get_state() allocates them (flags 0 with F_NEXT at the grid size under STATIC_FIRST,
    router scores and routes all ones), and the AQ words and epoch words zero, which no epoch (>= 1) matches."""
    st = _get_state(device)
    flags = st["flags"]
    flags.zero_()
    if STATIC_FIRST:
        flags.view(2, N_FLAGS)[:, F_NEXT] = st["num_sms"]
    if ROUTER_MMA:
        st["sig"].view(torch.int32).fill_(-1)
    else:
        st["sig"].fill_(-1.0)
    st["route"].fill_(-1)
    st["aqw"].zero_()
    st["aqf"].zero_()
