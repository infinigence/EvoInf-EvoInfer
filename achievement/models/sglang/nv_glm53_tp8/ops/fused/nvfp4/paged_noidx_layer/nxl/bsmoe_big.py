"""bsmoe_big -- the GLM-5.3-NVFP4 MoE block (rank 0 of TP8) for batched verify widths M = 10 .. 128 as ONE
persistent CuTe-DSL kernel for Blackwell (sm_100a / sm_103a).

One CTA per SM, 7 warps: 4 epilogue warps (0-3), the tcgen05 MMA warp (4), the TMA producer / scheduler warp (5) and
an aux warp (6: token quantization, routing, the unit table and the scatter, then cross-CTA flag publication). All
work is one dynamic queue of items (CTA b takes item b first, then indices from a global counter):

  RT  (64)        router logits: expert tile et (128 experts) x K chunk kc (192): BF16 tcgen05 with the tokens as MMA N;
                  the epilogue red.adds the partial logits into logits[t][e] (fp32; ROUTER_PARTIAL: plain stores of
                  K-chunk partials instead); F_ROUTER counts finished items
  GU  (64)        shared gate_up: 128-row tile mt x K split ks: fp32 partials red.add'ed into gup[t][512]; the CTA that
                  lands a column half's last partial computes act = bf16(silu(bf16 gate) * bf16 up) -> F_ACT
  G1  (4 / unit)  routed GEMM1 of a unit (<= 64 tokens of one expert) x W13 tile mt (128 rows = 64 up/gate pairs):
                  NVFP4 block-scaled tcgen05, B = the unit's gathered activation rows (N = 64); epilogue SwiGLU +
                  dynamic NVFP4 requant into the unit's GEMM2 operand rows; DONE1[unit] += 1
  SD  (48)        shared down: 128-row tile x K = 256: bf16(shared) red.add'ed into the fp32 hidden accumulator
  T   (12 / unit) GEMM2 ticket: unit u x W2 row block rb (4 x 128 rows); its B operand waits for DONE1[u] == 4;
                  epilogue w_k * bf16(acc * s2) red.add'ed into the hidden accumulator; F_BLK[rb] += 1
  FIN (96)        finalize: row block rb x 8 column parts: waits F_BLK[rb] == units and F_SD == 48, then
                  hidden = bf16(acc), acc re-zeroed for the next call
(COMBINE_STORE: the T / SD epilogues store bf16 y per (token, top-k slot) / bf16 shared and FIN sums them instead.)

The aux warp of CTA t < M quantizes row t to NVFP4 (FlashInfer fp4_quantize semantics), routes token t once the
logits are complete (sigmoid, bias-corrected top-8, weights x 2.5 rounded to bf16), publishes its 8 route words
(expert | bf16(weight) << 16) and counts the token in F_ROUTED. Every CTA's aux warp then builds the unit table in
smem (per expert a token bitmask; units = chunks of <= 64 tokens in token order; a CSR of (token, top-k slot, weight)
per unit): once F_ROUTED == M, one bulk copy brings all route words into smem and compact rolled loops build the
rest (this code runs once per CTA, cold in the instruction cache). The aux warp of CTA t then scatters its quantized
row into the 8 units it belongs to (row = rank of t among the expert's tokens) -> F_PERM. Unit (e, chunk c) owns
scratch slot 2 e + c of the gathered activations, of their GEMM2 operand and of both scale-factor sets.

Co-residency: grid = #SMs, one CTA per SM, cross-CTA release / acquire flags -- no other kernel may run concurrently.
The flag and logit sets are double-buffered across calls (call k uses set k % 2 and resets the other for k + 1);
rearm() resets both, for CUDA graphs (a graph freezes the host-side parity). The route words are rewritten before they
are read in every call (single buffer).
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
from cutlass import Float32, Int32, Int64, Int16, Int8, Uint32, Uint64, Boolean, BFloat16, Float4E2M1FN, Float8E4M3FN
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import cutlass.cute.math as cmath

from .bsmoe_small import (
    f32_bits, bits_f32, f32_to_bf16_bits, bf16_bits_to_f32, rcp_ftz, exp2_approx_ftz, cvt_e4m3_bits, cvt_e2m1x2,
    st_u8, st_u64, ld_v4_u32, st_v4_u32, st_v2_u32, pack_bf16x2, bf16x2_lo, bf16x2_hi, sel_u32, sel_i32, sel_f32,
    e4m3_bits_to_f32, silu_f32, top8_redux, ld_v4_f32_relaxed, ld_v2_u32_relaxed, red_release_add_i32, red_add_f32,
    red_add_v4_f32_pred, make_policy, nanosleep, fence_proxy_async_global, spin_wait_geq, ld_v4_f32, bulk_g2s,
    red_add_v4_f32,
    atom_add_relaxed_pred, prefetch_l2,
)

# ----------------------------------------------------------------------------- constants
HID = 6144
NE = 256
TOPK = 8
INTER = 256
NBT = 64              # tokens per unit = MMA N of the routed GEMMs (an expert with more tokens gets a second unit)
MMAX = 128            # largest M this kernel serves (scratch sizes, 4-word token bitmasks)
NSLOT = 2 * NE        # scratch slots: unit (e, c) -> 2 e + c (c < 2 since M <= 128)
NUNIT_MAX = NE + MMAX * TOPK // (NBT + 1) + 1
T_HELP_MINN = 128
T_HELP = False        # a second epilogue group (warps 7..10) takes the odd tiles (1, 3) of every GEMM2 ticket: the T phase
THREADS = 352 if T_HELP else 224
NUM_EPI_WARPS = 4
EPI_THREADS = NUM_EPI_WARPS * 32
MMA_WARP = 4
TMA_WARP = 5
AUX_WARP = 6
HELP_WARP0 = 7        # T helper group: warps 7 .. 10 (TMEM lane quadrants 3, 0, 1, 2)
HELP_BAR = 4          # its named barrier (group 0's is 2)
END_BAR = 5           # both epilogue groups before the TMEM free
STAGES = 7            # smem stage ring: A 16 KB | B 8 KB | SFA 2 KB | SFB 2 KB per stage
SF_SLOTS = 4          # TMEM scale-factor slots (SFA 16 + SFB 16 columns each), indexed by the FP4 k-tile count
ACC_SLOTS = 3         # TMEM accumulator slots of 128 columns
ACC_COLS = 128
SF_BASE = ACC_SLOTS * ACC_COLS
# with the T helper group (T_HELP) the accumulators form two rings, one per consumer group, so that no
# group ever skips a phase of an mbarrier it waits on (parity waits alias when a waiter falls two phases behind):
# group 0: NS0 = 2 slots of 128 columns (0, 128), the helper: NS1 = 2 slots of 64 columns (256, 320; T tiles are N = 64)
HELP_COL0 = 2 * ACC_COLS
HELP_COLS = 64
NS0 = 2 if T_HELP else ACC_SLOTS
NS1 = 2 if T_HELP else 0
NSB = NS0 + NS1       # accf / acce barrier pairs: group 0's ring 0 .. NS0 - 1, the helper's NS0 .. NSB - 1
TMEM_COLS = 512
RING = 4              # item ring depth (power of two)
KT1 = 24              # GEMM1 k-tiles (256 fp4 each)
RT_KCH = 32           # router K chunks (192 each) per expert tile
RT_LB = 16            # K-chunk partials per load batch of a routing lane (2 x 16 B each)
ROUTER_PARTIAL = False # RT epilogue: plain stores of K-chunk partials (routing sums them) | False: red.add into one logit
                      # set per call (double-buffered, the other set re-zeroed for the next call)
N_RT = 2 * RT_KCH     # router items
KS_GU = 16            # shared gate_up K splits (384 each)
N_GU = 4 * KS_GU
N_STATIC = N_RT + N_GU  # items that need no routing table
N_SD = HID // 128
N_T_PER = 12          # tickets per unit: W2 row blocks of 512 (4-tile tickets; the plan's self.n_t_per)
COMBINE_STORE = False # T epilogue stores y = bf16(acc * s2) per (token, top-k slot) and SD stores bf16(shared), FIN
                      # sums bf16(sum_k w_k y_k + shared) in a fixed order: no fp32 red.add on the hidden accumulator.
                      # False: w_k * y and shared red.add'ed into an fp32 accumulator that FIN rounds and re-zeroes
FIN_SPLIT = 16 if COMBINE_STORE else 8   # finalize parts per W2 row block (32 / 64 columns each; red mode: 4 .. 32)
N_FIN = N_T_PER * FIN_SPLIT
K_RT, K_GU, K_G1, K_SD, K_T, K_FIN, K_EXIT = 0, 1, 2, 3, 4, 5, 6
# flag slots (int32); counters that see many atomics get their own 128 B line
F_NEXT = 0            # queue counter: claims made past the static first items (zero-based: index = value + grid size)
F_ROUTER = 32
F_PERM = 64
F_ACT = 96
F_SD = 128
F_GUT = 160           # + 32 * half
F_ROUTED = 256        # tokens routed (route words published)
F_QUANT = 288         # tokens quantized into the token-indexed rows (G1_GATHER)
F_CLAIM = 320         # + e // 32: experts whose W13 head was prefetched this call (W13_PF)
F_DONE1 = 512         # + unit
F_BLK = 1024          # + 32 * rb
ROUTE_PIPE = True     # (ROUTE_POLL, TB_MW) the route-word poll keeps all of a thread's groups in flight and builds the masks
ROUTE_POLL = True     # route words as their own flags: they live in the (double-buffered, zeroed for the next call) flag set
F_RTW = 1536          # route words (MMAX * TOPK)
ES_MINN = 128
EARLY_SCATTER = True  # (hybrid plan, ROUTE_POLL, TB_SPLIT) a routing token takes its slot row in each of its 8 experts with a
F_ECNT = 2560         # EARLY_SCATTER: per-expert slot-row counters (NE)
F_RROW = 2816         # EARLY_SCATTER: row words (MMAX * TOPK)
N_FLAGS = 4096 if ROUTE_POLL else 1536          # ... F_RROW + MMAX * TOPK = 3840, then the 7 F_START lines

BYTES_A = 16384
BYTES_B = NBT * 128
BYTES_SF = 2048
TX_FP4 = BYTES_A + BYTES_B + 2 * BYTES_SF
B_TRIM = True         # units of <= 16 tokens load their B operands (G1 gathered rows, G2 operand) with a 16-row TMA box
                      # (2 KB per k-tile instead of 8): the stale rows of the 64-row slot are not fetched from HBM
BYTES_B16 = 16 * 128
TX_FP4_16 = BYTES_A + BYTES_B16 + 2 * BYTES_SF
TX_FP4_A = BYTES_A + BYTES_SF
SFX_SLOT = 128 * (HID // 16)      # scale bytes of one gathered-activation slot (128-row 128x4 layout)
AQSF_SLOT = 128 * (INTER // 16)   # 2 KB
TMA_POLICY = "evict_first"
T_BPER = False        # (all buckets) GEMM2 ticket stages each carry the ticket's B operand + SFB (stages released per tile)
T_BIG_MINN = 128      # MAXN buckets >= this: T_BPER with tickets of T_TILES_BIG W2 tiles (plan attributes t_bper / t_tiles)
T_TILES_BIG = 6
TMA_RAW = True        # the routed GEMMs' TMA stage loads by one asm block per stage (tma_g1_stage / tma_w2_stage / tma_b_only)
CLAIM_KEEP = True     # the queue claims below are one predicated asm block each, no DSL `if` around them (atom_add_keep)
NEXT_AHEAD = True     # TMA warp claims the following queue index when it starts an item (the F_NEXT atomic's round trip
                      # overlaps the item's issue instead of stalling the warp between items)
NEXT_LATE = 6         # (NEXT_AHEAD) a G1 item claims the following queue index when NEXT_LATE of its k-tiles remain instead
T_UNROLL = 1          # T epilogue: unroll factor of the loop over a ticket's 4 tiles (1: one copy of the body in the i-cache)
MMA_T_UNROLL = 4      # MMA warp: loop over a ticket's 4 tiles
TMA_T_UNROLL = 4      # TMA warp: loop over a ticket's 4 stages
G1_GROUPS_ROLLED = False  # G1 epilogue: 4-column groups in a rolled loop (register rotation) | 16 unrolled bodies
T_GROUPS_ROLLED = False   # T epilogue: same
T_HOIST = False       # T epilogue: a chunk's 16 csr entries are loaded before its reds (see t_group; measured tie)
T_V4 = False          # T epilogue: 4 tokens per red.global.add.v4.f32 after a 4 x 4 lane transpose (t_group_v4; tie)
G1_GATHER = True      # G1's B operand gathered per k-tile straight from token-indexed quantized rows (cp.async: 16 B per
G1_GATHER_MAXN = 16
                      # units of up to 64 tokens make the per-k-tile gathers the TMA warp's bottleneck)
G1_HYBRID = True      # MAXN buckets above G1_GATHER_MAXN: units of <= HYB_N tokens are gathered as above, bigger units
HYB_N = 8             # keep the slot scatter + TMA path (their rows only); the table orders the big units last, so their G1
                      # items are dequeued after the scatter has landed
XQ_ROW = HID // 2     # bytes of a token's quantized row (token-indexed, in the xp buffer after the unit slots)
SFQ_ROW = HID // 16   # bytes of its scales, row-major (k-block kb at byte kb; in the sfxp buffer after the slots)
XQ_BASE = NSLOT * NBT * HID // 2
SFQ_BASE = NSLOT * 128 * (HID // 16)
PF_EARLY = False      # kernel entry: the RT CTAs prefetch.global.L2 the call's logit lines, the GU CTAs the gate_up partial
                      # lines (their reds come ~3 us later; NCU: the reds' lines are cold, 54% sector misses)
T_SKEW = False        # ticket j of unit u covers W2 row block (j % 12 + u) % 12 instead of j % 12: the ~148 tickets in
                      # flight then span different row blocks, so units sharing tokens do not red.add into the same
                      # accumulator lines at the same time
SCRATCH_KEEP = False  # the reds into the scratch accumulators (logits, gate_up partials, hidden accumulator) and the stores
                      # that re-zero them carry an L2 evict_last hint, so these few MB stay L2-resident under the
                      # evict_first weight streams (NCU: ~50% of the red sectors missed L2, even with early zeroing).
                      # Scratch only: the weights keep evict_first.
GATHER_ZFILL = True   # G1 gathers: cp.async with a runtime src-size (0 for padding rows) instead of a predicated cp.async,
                      # which ptxas compiles to a branch around every copy (and its csr load)
RED_NOBRANCH = True   # the epilogues' fp32 reds are issued unconditionally: padding rows / tokens add 0.0 to a valid address
                      # (the last valid row's token / token M - 1) instead of a predicated red, which ptxas compiles to a
                      # branch around every REDG (a scheduling barrier: the bodies could not interleave)
TB_FAST = True        # unit table: shared-memory reds (no return value) for the token masks, 4 independent entries per
PDL_PREA = True       # (PDL) the TMA warp issues its first item's weight (A operand) stages before griddepcontrol.wait: router /
                      # shared gate_up weights do not depend on the previous kernel; the activation (B) halves follow it
PDL = True            # launched with programmatic stream serialization: the kernel setup (barrier inits, TMEM alloc,
                      # descriptor prefetch) overlaps the previous kernel's tail; griddepcontrol.wait before any data access
TMEM_EARLY = False    # only the warps that touch TMEM (epilogue + MMA) wait for its allocation: the TMA warp issues its first
                      # item's loads and the aux warp quantizes while warp 0 allocates (the allocator's retrieve barrier
                      # spanned all 224 threads)
E_LATE = True         # every warp loads the call counter E (call_sets) only after the TMEM allocation barrier, and the TMA
                      # warp issues its first item's activation halves right after griddepcontrol.wait, before its E load
                      # (v1.30: two serial E round trips in front of the first pre loads; see dev/patches/e_late.py)
ROUTE_PF_KT = 2       # (0: off) the routing CTAs' epilogue warps prefetch the first ROUTE_PF_KT k-tiles of each newly claimed
                      # expert's 4 W13 tiles (+ scales) into L2 by TMA tensor prefetches (dev/patches/route_pf.py), MAXN 64
ROUTE_PF_KT_SMALL = 2 # ROUTE_PF_KT for the MAXN <= 32 buckets
ROUTE_PF_KT_BIG = 2
ROUTE_PF_HELP = True  # (MAXN 128: T_HELP) the prefetch runs on the T helper group, not on the epilogue warps
ROUTE_PF_POS = 1      # (EARLY_SCATTER RT CTAs) 0: claims + prefetches before the scatter, 1: after it
TB_MW = True          # the unit table is built by the 3 non-epilogue warps together (MMA, TMA, aux: all idle until the
                      # table exists), 96 threads synchronized by named barrier TB_BAR, instead of the aux warp alone
TB_BAR = 3
TB_POLLER = 0         # t3 of the F_ROUTED poller inside build_table_mw (64 = aux warp lane 0; 0 = MMA warp lane 0)
TB_THREADS = 96
TB_PRE = False        # (with TB_FAST) per (expert, mask word) csr offsets stored by the scan: a token's csr position is 2
                      # shared loads instead of popc_below's 5 + the base
EARLY_REL = False     # epilogues release the TMEM accumulator slot right after their last TMEM load (tcgen05.wait::ld),
                      # before the math / stores / reds, so the MMA warp can refill the slot meanwhile
T_TABLE = True        # T epilogue: per ticket, the epilogue threads first write a row table (token row offset, weight bits;
                      # padding rows to a multiple of 4: weight 0) to smem (double-buffered, one named barrier per ticket):
                      # a red body is then one 8-byte smem load + 64-bit add + 3 FMUL/cvt + the red (no csr decode, no
                      # padding selects)
W13_PF = False        # the routing aux warp, right after publishing its token's routes, claims each of its 8 experts
                      # (atom.or on F_CLAIM) and for a newly claimed one prefetches the first W13_PF_KT k-tiles of its 4
                      # W13 tiles (128 rows x W13_PF_KT x 128 B each, + their scales) into L2 with cp.async.bulk.prefetch:
                      # the HBM is idle between the routes and the first G1 loads (table build, F_ROUTED hop)
W13_PF_KT = 4
W13_PF_LINES = True   # W13 head prefetch by prefetch.global.L2 per line (else cp.async.bulk.prefetch per row segment)
CSR_EPI = True        # (TB_SPLIT) the csr pass runs on the 128 epilogue threads after their table_mbar wait instead of on the
                      # MMA warp (stage stamps, M=100: MMA warp table done 13.4 us vs 8.6 for the TMA warp -- every CTA's first
                      # G1 MMA waited for it); table_mbar is arrived right after the scan; the T helper group waits csr_mbar
TB_SPLIT = True       # the table build's csr pass runs on the MMA warp alone, after the scan: the TMA warp leaves the build
                      # with the unit words (its gathered G1 items select their token lists from the masks: mask_select)
                      # and the aux warp goes on to its scatter; table_mbar (epilogue warps: T row tables) follows the csr.
                      # Probe (a delay after the table): at M=20 every us of table time is a us of call time
G1_HOIST = True       # gathered G1 items of <= G1_HOIST_N tokens: each lane's row offsets (token row of rows lane // 8 + 4 i,
G1_HOIST_N = 8        # scale row of rows lane // 4 + 8 i) are computed once per item into registers; the per-k-tile copy
                      # groups are unrolled (warp-uniform guards) and only add kt * 128 / kt * 16 (the rolled loops re-read
                      # the token from smem and rebuilt each address in a dependent chain); bigger units: the rolled loops
PERM_FIRST = True     # (hybrid plan) the TMA warp of a routing CTA issues no table-dependent load before its aux warp has
                      # scattered its row and published F_PERM: a release fence waits for the SM's in-flight TMA loads
                      # (probe: 0.33 us idle, ~2.1 us avg / 8 us max while the CTA streams), so F_PERM published under
                      # 7 stages of W13 loads landed ~5 us after the table (LPT: every round-1 item waits on it)
LPT_FIRST = True      # unit table: units of > HYB_N tokens first, then the small ones (both plans; the hybrid plan's big
T_B_FIRST = True      # tickets: DONE1 read with a relaxed load at the item start (all lanes; its latency overlaps the wait
                      # for the first free stage), then fence.acquire, and the GEMM2 operand (B + SFB) issued together with
                      # W2 tile 0 instead of after all 4 W2 tiles + an acquire round trip: the ticket's first MMA no longer
                      # waits B's whole latency chain after the W2 issue
PF_ACC = False        # T epilogue: prefetch.global.L2 of the ticket's hidden-accumulator lines (n tokens x 16 lines) at
                      # its start: NCU (no flush, real clocks) has 54% of the red sectors missing L2
ZERO_EARLY = False    # the hidden accumulator row of token t is zeroed by the aux warp of CTA t right after its
                      # quantization (ordered before every red by F_ROUTED's release / acquire) instead of by FIN
SCAN_ROLLED = False
assert not (SCAN_ROLLED and TB_FAST and TB_PRE), "the rolled scan does not store the csr prefix offsets"
ABL_T_NORED = False   # timing-only ablations (outputs WRONG): T epilogue without its reds / tickets without W2 loads /
ABL_T_NOW2 = False
ABL_T_STORE = False   # timing-only (outputs WRONG): T epilogue plain st.global.f32 instead of red.add    # tickets without the DONE1 wait
ABL_T_NODONE1 = False
ABL_T_NOB = False     # timing-only (outputs WRONG): tickets do not load their GEMM2 operand (B + SFB)
ABL_STARTUP = False   # timing-only (outputs WRONG): no G1 / SD / T / FIN items: the kernel time is the startup (RT, GU,
                      # quantization, routing, unit table, scatter)
ABL_RT_NORED = False      # timing-only (outputs WRONG): the router epilogue skips its reds (logits stay zero)
ABL_NO_SCATTER = False
ABL_NO_T = False          # timing-only (outputs WRONG): no GEMM2 tickets; FIN does not wait for F_BLK
ABL_NO_G1 = False         # timing-only (outputs WRONG): no G1 items; tickets do not wait for DONE1    # timing-only (outputs WRONG): the aux warps skip the slot scatter
ABL_QUANT_NOLOAD = False  # timing-only (outputs WRONG): the aux warp's quantization skips its row loads
UMMA_RAW = True       # FP4 G1 / T stages issued by hand-written PTX: one elect.sync per stage (the DSL wraps every tcgen05.cp /
                      # tcgen05.mma in its own elect + branch and rebuilds every descriptor: ~210 SASS instructions per G1 stage
                      # on the one MMA warp), descriptors from per-kernel bases + per-stage / per-k-block immediates
IDESC_N64 = 0x08100480  # kind::mxf4nvf4 instruction descriptor: E2M1 x E2M1, K-major A / B, N = 64 (bits 17-22 = N >> 3), M = 128
DESC_HI_AB = 0x40004040 # smem descriptor high word of the A / B stages: SBO 1024 B (8 rows x 128 B), version 1, SWIZZLE_128B
DESC_HI_SF = 0x4008     # ... of the scale-factor stages (tcgen05.cp 32x128b.warpx4 sources): SBO 128 B, version 1, no swizzle
FIN_POLL_ORDER = True # FIN: poll F_SD (complete long before) first, then F_BLK[rb] with a short sleep: the F_SD acquire round
                      # trip was the second poll, i.e. on the call's tail after the row block's last ticket
FIN_POLL_NS = 32
PERM_NEED = True      # (hybrid plan) a routing token in no scattered unit (all 8 experts <= HYB_N tokens) adds to F_PERM with a
                      # relaxed red (no release fence: it published nothing) and frees its CTA's TMA warp at once (PERM_FIRST
                      # made it wait for the release, ~1.5 us at M=20 where few or no units are scattered)
T_REG_MAXN = 64
T_REG = 4             # T epilogue of tickets of small units without the smem row table / its named barrier: n == 1 -> one red
                      # per tile (the token's row offset and weight in registers), n <= T_REG -> 4 reds per tile from 4
                      # (row offset, weight) register pairs loaded once per ticket (padding rows: weight 0); bigger units keep
                      # the T_TABLE path. 0: off; 1: only the n == 1 path
ABL_SC_NODATA = False # timing-only ablations (outputs WRONG): the scatter skips its data stores / its scale stores
ABL_SC_NOSF = False

DEBUG_IKET = os.environ.get("BSMOE_IKET", "0") == "1"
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


def maxn_for(M: int) -> int:
    """MMA N (padded token count) of the BF16 items (router, shared expert) for M rows: the compile-time bucket."""
    for n in (16, 32, 64, 128):
        if M <= n:
            return n
    raise ValueError(M)


# ----------------------------------------------------------------------------- PTX helpers (beyond bsmoe_small's)
@dsl_user_op
def st_v2_u32_relaxed_sys_addr(addr: Int64, a: Uint32, b: Uint32, *, loc=None, ip=None) -> None:
    """st.relaxed.sys.global.v2.u32 at a raw (peer) byte address: the two-shot seam push."""
    llvm.inline_asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(a).ir_value(loc=loc, ip=ip),
                           Uint32(b).ir_value(loc=loc, ip=ip)],
                    "st.relaxed.sys.global.v2.u32 [$0], {$1, $2};", "l,r,r", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def multimem_st_v2_u32_addr(addr: Int64, a: Uint32, b: Uint32, *, loc=None, ip=None) -> None:
    """multimem.st.relaxed.sys.global.v2.f32 at a MULTICAST byte address: the one-shot seam push (lands on every rank)."""
    llvm.inline_asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(a).ir_value(loc=loc, ip=ip),
                           Uint32(b).ir_value(loc=loc, ip=ip)],
                    "multimem.st.relaxed.sys.global.v2.f32 [$0], {$1, $2};", "l,r,r", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def sanitize_bf16x2_u32(w: Uint32, *, loc=None, ip=None) -> Uint32:
    """Both BF16 halves: -0.0 (0x8000) -> +0.0 (the seam's sentinel is two -0.0 halves)."""
    return Uint32(llvm.inline_asm(
        T.i32(), [Uint32(w).ir_value(loc=loc, ip=ip)],
        "{\n.reg .pred p, q;\n.reg .b32 lo, hi, r;\nand.b32 lo, $1, 0xffff;\nand.b32 hi, $1, 0xffff0000;\n"
        "setp.eq.u32 p, lo, 0x8000;\nsetp.eq.u32 q, hi, 0x80000000;\nmov.b32 r, $1;\n"
        "@p and.b32 r, r, 0xffff0000;\n@q and.b32 r, r, 0x0000ffff;\nmov.b32 $0, r;\n}",
        "=r,r", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def st_u32(ptr, v: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Uint32(v).ir_value(loc=loc, ip=ip)],
                    "st.global.u32 [$0], $1;", "l,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def ld_v2_u32_cg(ptr, *, loc=None, ip=None):
    """ld.global.cg.v2.u32: a weak 8-byte load from L2 (bypasses L1, so it observes other SMs' stores once they reach
    L2; aligned 8 B, single-copy atomic). Unlike ld.relaxed.gpu (strong) these pipeline: a thread's loads overlap."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32()]),
                          [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr],
                          "ld.global.cg.v2.u32 {$0, $1}, [$2];", "=r,=r,l",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def ld_v4_f32_cg(ptr, *, loc=None, ip=None):
    """ld.global.cg.v4.f32 (see ld_v2_u32_cg)."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
                          [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr],
                          "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def red_add_f32_pred(ptr, v: Float32, pred: Int32, *, loc=None, ip=None) -> None:
    """Predicated (pred != 0) fire-and-forget fp32 atomic add: no branch, so independent bodies interleave."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Float32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
                    "{\n.reg .pred p;\nsetp.ne.s32 p, $2, 0;\n@p red.global.add.f32 [$0], $1;\n}", "l,f,r",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def cp_async_pred(dst_smem, src_gmem, nbytes: int, pred: Int32, *, loc=None, ip=None) -> None:
    """Predicated (pred != 0) cp.async of nbytes (16: .cg, 4 / 8: .ca) global -> shared (generic proxy, weak)."""
    dst_i32 = llvm.ptrtoint(T.i32(), dst_smem.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
    cache = "cg" if nbytes == 16 else "ca"
    llvm.inline_asm(None, [dst_i32, src_gmem.to_llvm_ptr(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
                    "{\n.reg .pred p;\nsetp.ne.s32 p, $2, 0;\n@p cp.async." + cache + ".shared.global [$0], [$1], "
                    + str(nbytes) + ";\n}", "r,l,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def atom_or_pred(ptr, v: Int32, pred: Int32, *, loc=None, ip=None) -> Int32:
    """Predicated (pred != 0) relaxed gpu-scope atomic OR returning the old value (0 when pred == 0)."""
    return Int32(llvm.inline_asm(T.i32(), [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                                            Int32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
                                 "{\n.reg .pred p;\nsetp.ne.s32 p, $3, 0;\nmov.u32 $0, 0;\n@p atom.relaxed.gpu.global.or.b32 $0, [$1], $2;\n}",
                                 "=r,l,r,r", has_side_effects=True, is_align_stack=False,
                                 asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def cp_async_zfill(dst_smem, src_gmem, nbytes: int, src_size: Int32, *, loc=None, ip=None) -> None:
    """cp.async of nbytes with a runtime src-size (0 -> the destination is zero-filled, nothing is read): no predicate,
    so no branch (ptxas compiles a predicated cp.async as a branch around it)."""
    dst_i32 = llvm.ptrtoint(T.i32(), dst_smem.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
    cache = "cg" if nbytes == 16 else "ca"
    llvm.inline_asm(None, [dst_i32, src_gmem.to_llvm_ptr(loc=loc, ip=ip), Int32(src_size).ir_value(loc=loc, ip=ip)],
                    "cp.async." + cache + ".shared.global [$0], [$1], " + str(nbytes) + ", $2;", "r,l,r",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def cp_async_mbar_arrive(mbar, *, loc=None, ip=None) -> None:
    """cp.async.mbarrier.arrive (no .noinc): +1 pending now, arrive once this thread's prior cp.asyncs complete."""
    mbar_i32 = llvm.ptrtoint(T.i32(), mbar.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
    llvm.inline_asm(None, [mbar_i32], "cp.async.mbarrier.arrive.shared.b64 [$0];", "r", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def fence_proxy_async_shared(*, loc=None, ip=None) -> None:
    """fence.proxy.async.shared::cta: generic-proxy smem writes this thread observed -> its later async-proxy reads."""
    llvm.inline_asm(None, [], "fence.proxy.async.shared::cta;", "", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def red_add_f32_pred_h(ptr, v: Float32, pred: Int32, pol: Int64, *, loc=None, ip=None) -> None:
    """Predicated fire-and-forget fp32 atomic add with an L2 cache-policy hint."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Float32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip),
                           Int64(pol).ir_value(loc=loc, ip=ip)],
                    "{\n.reg .pred p;\nsetp.ne.s32 p, $2, 0;\n@p red.global.add.L2::cache_hint.f32 [$0], $1, $3;\n}",
                    "l,f,r,l", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                    loc=loc, ip=ip)


@dsl_user_op
def st_v4_u32_h(ptr, a: Uint32, b: Uint32, c: Uint32, d: Uint32, pol: Int64, *, loc=None, ip=None) -> None:
    """16-byte global store with an L2 cache-policy hint."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip),
                           Uint32(c).ir_value(loc=loc, ip=ip), Uint32(d).ir_value(loc=loc, ip=ip),
                           Int64(pol).ir_value(loc=loc, ip=ip)],
                    "st.global.L2::cache_hint.v4.u32 [$0], {$1, $2, $3, $4}, $5;", "l,r,r,r,r,l", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


def red_keep(ptr, v, pred, pol):
    """The scratch-accumulator red: evict_last-hinted under SCRATCH_KEEP; pred None = unconditional."""
    if pred is None:
        red_add_f32(ptr, v)
        return
    if SCRATCH_KEEP:
        red_add_f32_pred_h(ptr, v, pred, pol)
    else:
        red_add_f32_pred(ptr, v, pred)


def zero_keep(ptr, pol):
    """16 zero bytes of a scratch accumulator (evict_last-hinted under SCRATCH_KEEP)."""
    if SCRATCH_KEEP:
        st_v4_u32_h(ptr, Uint32(0), Uint32(0), Uint32(0), Uint32(0), pol)
    else:
        st_v4_u32(ptr, Uint32(0), Uint32(0), Uint32(0), Uint32(0))


@dsl_user_op
def red_or_shared(ptr, v: Int32, *, loc=None, ip=None) -> None:
    """red.shared.or.b32 (fire-and-forget shared-memory atomic OR)."""
    a = llvm.ptrtoint(T.i32(), ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
    llvm.inline_asm(None, [a, Int32(v).ir_value(loc=loc, ip=ip)], "red.shared.or.b32 [$0], $1;", "r,r",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def sts_i32_pred(ptr, v: Int32, pred: Int32, *, loc=None, ip=None) -> None:
    """Predicated (pred != 0) 32-bit shared-memory store."""
    a = llvm.ptrtoint(T.i32(), ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
    llvm.inline_asm(None, [a, Int32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
                    "{\n.reg .pred p;\nsetp.ne.s32 p, $2, 0;\n@p st.shared.b32 [$0], $1;\n}", "r,r,r",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def ld_shared_v2_i32(ptr, *, loc=None, ip=None):
    """ld.shared.v2.b32 (8-byte aligned) -> (Int32, Int32)."""
    a = llvm.ptrtoint(T.i32(), ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32()]), [a], "ld.shared.v2.b32 {$0, $1}, [$2];",
                          "=r,=r,r", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                          loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def bulk_prefetch_l2_pred(ptr, nbytes: int, pred: Int32, *, loc=None, ip=None) -> None:
    """Predicated (pred != 0) cp.async.bulk.prefetch.L2 of nbytes (multiple of 16) at ptr (no cache hint)."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Int32(pred).ir_value(loc=loc, ip=ip)],
                    "{\n.reg .pred p;\nsetp.ne.s32 p, $1, 0;\n@p cp.async.bulk.prefetch.L2.global [$0], " + str(nbytes)
                    + ";\n}", "l,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                    loc=loc, ip=ip)


@dsl_user_op
def ld_relaxed_i32(ptr, *, loc=None, ip=None) -> Int32:
    """ld.relaxed.gpu.global.s32 (a strong read; no scoreboard wait until the value is used)."""
    return Int32(llvm.inline_asm(T.i32(), [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr],
                                 "ld.relaxed.gpu.global.s32 $0, [$1];", "=r,l", has_side_effects=True,
                                 is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def st_relaxed_u32(ptr, v: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Uint32(v).ir_value(loc=loc, ip=ip)],
                    "st.relaxed.gpu.global.u32 [$0], $1;", "l,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def ld_u32_relaxed(ptr, *, loc=None, ip=None) -> Int32:
    """ld.relaxed.gpu.global.u32 (a strong 4-byte read of a published word)."""
    return Int32(llvm.inline_asm(T.i32(), [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr],
                                 "ld.relaxed.gpu.global.u32 $0, [$1];", "=r,l", has_side_effects=True,
                                 is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def ld_v4_u32_relaxed(ptr, *, loc=None, ip=None):
    """ld.relaxed.gpu.global.v4.u32: coherent 16-byte poll of four published words."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
                          [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr],
                          "ld.relaxed.gpu.global.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def fence_acquire_gpu(*, loc=None, ip=None) -> None:
    """fence.acquire.gpu: with a prior strong read of a release-written flag, an acquire pattern (PTX ISA 8.6)."""
    llvm.inline_asm(None, [], "fence.acquire.gpu;", "", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def st_f32_pred(ptr, v: Float32, pred: Int32, *, loc=None, ip=None) -> None:
    """Predicated (pred != 0) fp32 store to global memory."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Float32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
                    "{\n.reg .pred p;\nsetp.ne.s32 p, $2, 0;\n@p st.global.f32 [$0], $1;\n}", "l,f,r",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def st_v4_u32_pred(ptr, a: Uint32, b: Uint32, c: Uint32, d: Uint32, pred: Int32, *, loc=None, ip=None) -> None:
    """Predicated (pred != 0) 16-byte store to global memory."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip),
                           Uint32(c).ir_value(loc=loc, ip=ip), Uint32(d).ir_value(loc=loc, ip=ip),
                           Int32(pred).ir_value(loc=loc, ip=ip)],
                    "{\n.reg .pred p;\nsetp.ne.s32 p, $5, 0;\n@p st.global.v4.u32 [$0], {$1, $2, $3, $4};\n}",
                    "l,r,r,r,r,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                    loc=loc, ip=ip)


@dsl_user_op
def st_u16_pred(ptr, v: Uint32, pred: Int32, *, loc=None, ip=None) -> None:
    """Predicated (pred != 0) 16-bit store to global memory."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Uint32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
                    "{\n.reg .pred p;\nsetp.ne.s32 p, $2, 0;\n@p st.global.u16 [$0], $1;\n}", "l,r,r",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def st_u8_pred(ptr, v: Uint32, pred: Int32, *, loc=None, ip=None) -> None:
    """Predicated (pred != 0) byte store to global memory."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Uint32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
                    "{\n.reg .pred p;\nsetp.ne.s32 p, $2, 0;\n@p st.global.u8 [$0], $1;\n}", "l,r,r",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def smem_u32(ptr, *, loc=None, ip=None) -> Int32:
    """Shared-memory address of ptr as a 32-bit integer."""
    return Int32(llvm.ptrtoint(T.i32(), ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip))


_SF_CP = """
@p tcgen05.cp.cta_group::1.32x128b.warpx4 [{t}], d0;
@p tcgen05.cp.cta_group::1.32x128b.warpx4 [{t}+4], d1;
@p tcgen05.cp.cta_group::1.32x128b.warpx4 [{t}+8], d2;
@p tcgen05.cp.cta_group::1.32x128b.warpx4 [{t}+12], d3;"""

_MMA4 = """
@p tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [{d}], a0, b0, {i}, [{sa}], [{sb}], pacc;
@p tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [{d}], a1, b1, {i}, [{sa}+4], [{sb}+4], pt;
@p tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [{d}], a2, b2, {i}, [{sa}+8], [{sb}+8], pt;
@p tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [{d}], a3, b3, {i}, [{sa}+12], [{sb}+12], pt;"""


def _sf_descs(lo, hi):
    """d0..d3 = the 4 x 512 B chunks of a 2 KB scale-factor tile (descriptor low word + 32 per chunk)."""
    return ("mov.b32 hsf, " + hex(hi) + ";\n"
            "mov.b64 d0, {" + lo + ", hsf};\n"
            "add.s64 d1, d0, 32;\nadd.s64 d2, d0, 64;\nadd.s64 d3, d0, 96;")


def _ab_descs(alo, blo):
    return ("mov.b32 hab, " + hex(DESC_HI_AB) + ";\n"
            "mov.b64 a0, {" + alo + ", hab};\nmov.b64 b0, {" + blo + ", hab};\n"
            "add.s64 a1, a0, 2;\nadd.s64 a2, a0, 4;\nadd.s64 a3, a0, 6;\n"
            "add.s64 b1, b0, 2;\nadd.s64 b2, b0, 4;\nadd.s64 b3, b0, 6;")


_DECL = """.reg .pred p, pacc, pt;
.reg .b32 hsf, hab, ev;
.reg .b64 d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, b2, b3;
elect.sync ev|p, 0xffffffff;
setp.eq.u32 pt, 0, 0;"""


@dsl_user_op
def umma_g1_stage(d: Int32, alo: Int32, blo: Int32, sfalo: Int32, sfblo: Int32, tsfa: Int32, tsfb: Int32, acc: Int32,
                  empty_addr: Int32, *, loc=None, ip=None) -> None:
    """One FP4 G1 stage on one elected lane: SFA and SFB (2 KB each) into TMEM slot (tsfa, tsfb), the 4 K = 64
    block-scaled MMAs (accumulate unless acc == 0 for the first), commit to the stage's empty barrier."""
    body = ("{\n" + _DECL + "\nsetp.ne.s32 pacc, $7, 0;\n"
            + _sf_descs("$3", DESC_HI_SF) + _SF_CP.format(t="$5")
            + "\n" + _sf_descs("$4", DESC_HI_SF) + _SF_CP.format(t="$6")
            + "\n" + _ab_descs("$1", "$2") + _MMA4.format(d="$0", i=hex(IDESC_N64), sa="$5", sb="$6")
            + "\n@p tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$8];\n}")
    llvm.inline_asm(None, [Int32(v).ir_value(loc=loc, ip=ip) for v in (d, alo, blo, sfalo, sfblo, tsfa, tsfb, acc,
                                                                      empty_addr)],
                    body, "r,r,r,r,r,r,r,r,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def umma_t_tile(d: Int32, alo: Int32, blo: Int32, sfalo: Int32, sfblo: Int32, tsfa: Int32, tsfb: Int32, first: Int32,
                empty_addr: Int32, accf_addr: Int32, *, loc=None, ip=None) -> None:
    """One GEMM2 ticket tile on one elected lane: SFA (2 KB) into tsfa, at the ticket's first tile (first != 0) also SFB
    into tsfb; 4 K = 64 MMAs into a fresh accumulator; commit the stage's empty barrier (first == 0: tiles 1-3; the first
    stage holds the ticket's B operand and is committed after the last tile) and the accumulator's full barrier."""
    body = ("{\n" + _DECL + "\n.reg .pred pf, pnf;\nsetp.ne.s32 pf, $7, 0;\nsetp.eq.s32 pnf, $7, 0;\nsetp.ne.u32 pacc, 0, 0;\nand.pred pf, pf, p;\n"
            + _sf_descs("$3", DESC_HI_SF) + _SF_CP.format(t="$5")
            + "\n" + _sf_descs("$4", DESC_HI_SF) + _SF_CP.format(t="$6").replace("@p ", "@pf ")
            + "\n" + _ab_descs("$1", "$2") + _MMA4.format(d="$0", i=hex(IDESC_N64), sa="$5", sb="$6")
            + "\nand.pred pnf, pnf, p;\n"
            + "@pnf tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$8];\n"
            + "@p tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$9];\n}")
    llvm.inline_asm(None, [Int32(v).ir_value(loc=loc, ip=ip) for v in (d, alo, blo, sfalo, sfblo, tsfa, tsfb, first,
                                                                      empty_addr, accf_addr)],
                    body, "r,r,r,r,r,r,r,r,r,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def umma_t_tile_bper(d: Int32, alo: Int32, blo: Int32, sfalo: Int32, sfblo: Int32, tsfa: Int32, tsfb: Int32,
                     empty_addr: Int32, accf_addr: Int32, *, loc=None, ip=None) -> None:
    """T_BPER: one GEMM2 ticket tile whose stage holds its own B + SFB: SFA and SFB into TMEM slot (tsfa, tsfb), 4 K = 64
    MMAs into a fresh accumulator, commit the stage's empty barrier and the accumulator's full barrier."""
    body = ("{\n" + _DECL + "\nsetp.ne.u32 pacc, 0, 0;\n"
            + _sf_descs("$3", DESC_HI_SF) + _SF_CP.format(t="$5")
            + "\n" + _sf_descs("$4", DESC_HI_SF) + _SF_CP.format(t="$6")
            + "\n" + _ab_descs("$1", "$2") + _MMA4.format(d="$0", i=hex(IDESC_N64), sa="$5", sb="$6")
            + "\n@p tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$7];\n"
            + "@p tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$8];\n}")
    llvm.inline_asm(None, [Int32(v).ir_value(loc=loc, ip=ip) for v in (d, alo, blo, sfalo, sfblo, tsfa, tsfb, empty_addr,
                                                                      accf_addr)],
                    body, "r,r,r,r,r,r,r,r,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def atom_add_keep(ptr, v: Int32, pred: Int32, old: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(llvm.inline_asm(T.i32(), [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                                            Int32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip),
                                            Int32(old).ir_value(loc=loc, ip=ip)],
                                 "{\n.reg .pred p;\n.reg .b32 l, o;\n.reg .b64 ad;\nsetp.ne.s32 p, $3, 0;\nmov.u32 $0, $4;\n"
                                 "mov.u32 l, %laneid;\nselp.b32 o, 0, l, p;\nmad.wide.u32 ad, o, 4, $1;\n"
                                 "@p atom.relaxed.gpu.global.add.s32 $0, [ad], $2;\n}",
                                 "=r,l,r,r,r", has_side_effects=True, is_align_stack=False,
                                 asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def sel_i64(c, a: Int64, b: Int64, *, loc=None, ip=None) -> Int64:
    """c ? a : b on 64-bit values (selp.b64)."""
    return Int64(llvm.inline_asm(T.i64(), _ir([Int32(sel_i32(c, Int32(1), Int32(0))), Int64(a), Int64(b)], loc, ip),
                                 "{\n.reg .pred p;\nsetp.ne.s32 p, $1, 0;\nselp.b64 $0, $2, $3, p;\n}", "=l,r,l,l",
                                 has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                                 loc=loc, ip=ip))


@dsl_user_op
def tma_desc_addr(atom, *, loc=None, ip=None) -> Int64:
    """Generic address of a TMA atom's descriptor (the kernel's grid-constant parameter)."""
    from cutlass.cute.typing import AddressSpace, _to_mlir_address_space
    from cutlass._mlir.dialects import cute as _cute_ir, cute_nvgpu as _cute_nvgpu_ir
    ty = _cute_ir.PtrType.get(T.i8(), _to_mlir_address_space(AddressSpace.generic), 64)
    ex = _cute_nvgpu_ir.atom_make_exec_tma(atom._trait.value, loc=loc, ip=ip)
    p = _cute_nvgpu_ir.get_tma_desc_addr(ty, ex, loc=loc, ip=ip)    # (cast to a cute Pointer)
    pv = p.value if hasattr(p, "value") else p
    return Int64(_cute_ir.ptrtoint(T.i64(), pv, loc=loc, ip=ip))


def _ir(vals, loc, ip):
    out = []
    for v in vals:
        out.append(v.ir_value(loc=loc, ip=ip))
    return out


_TMA_HDR = "{\n.reg .pred p, pa, pb;\n.reg .b32 ev, z;\nmov.b32 z, 0;\nelect.sync ev|p, 0xffffffff;\n"
_TMA3P = "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
_TMA4P = "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
_TMA3 = "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"


@dsl_user_op
def tma_w2_stage(mbar: Int32, arrive: Int32, dA: Int32, descA: Int64, row: Int32, e: Int32, dS: Int32, descS: Int64,
                 tile: Int32, pol: Int64, *, loc=None, ip=None) -> None:
    """TMA_RAW: one W2 stage on one elected lane: (arrive != 0) arrive + expect_tx(TX_FP4_A) on the stage's full barrier,
    then the 128-row W2 tile (3-D map {k, row, expert}) and its 2 KB of scales (4-D map {0, 0, tile, expert}), both
    evict-first (pol). A ticket's first stage passes arrive = 0: its arrive + expect_tx (B + SFB + this tile) came before."""
    llvm.inline_asm(None, _ir([Int32(mbar), Int32(arrive), Int32(dA), Int64(descA), Int32(row), Int32(e), Int32(dS),
                               Int64(descS), Int32(tile), Int64(pol)], loc, ip),
                    _TMA_HDR + "setp.ne.s32 pa, $1, 0;\nand.pred pa, pa, p;\n"
                    "@pa mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], " + str(TX_FP4_A) + ";\n"
                    "@p " + _TMA3P + " [$2], [$3, {z, $4, $5}], [$0], $9;\n"
                    "@p " + _TMA4P + " [$6], [$7, {z, z, $8, $5}], [$0], $9;\n}",
                    "r,r,r,l,r,r,r,l,r,l", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def tma_g1_stage(mbar: Int32, tx: Int32, dA: Int32, descA: Int64, k: Int32, row: Int32, e: Int32, dSA: Int32,
                 descSA: Int64, mt: Int32, withb: Int32, dB: Int32, descB: Int64, slot: Int32, dSB: Int32, descSB: Int64,
                 pol: Int64, *, loc=None, ip=None) -> None:
    """TMA_RAW: one G1 stage on one elected lane: arrive + expect_tx(tx) on the stage's full barrier, the W13 tile
    {k, row, e} + its scales {0, k / 64, mt, e} (evict-first), and (withb != 0) the unit's B box {k, 0, slot} (descB: the
    64- or 16-row map) + its scales {0, k / 64, slot}."""
    llvm.inline_asm(None, _ir([Int32(mbar), Int32(tx), Int32(dA), Int64(descA), Int32(k), Int32(row), Int32(e), Int32(dSA),
                               Int64(descSA), Int32(mt), Int32(withb), Int32(dB), Int64(descB), Int32(slot), Int32(dSB),
                               Int64(descSB), Int64(pol)], loc, ip),
                    _TMA_HDR + ".reg .b32 k4;\nshr.u32 k4, $4, 6;\nsetp.ne.s32 pb, $10, 0;\nand.pred pb, pb, p;\n"
                    "@p mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;\n"
                    "@p " + _TMA3P + " [$2], [$3, {$4, $5, $6}], [$0], $16;\n"
                    "@p " + _TMA4P + " [$7], [$8, {z, k4, $9, $6}], [$0], $16;\n"
                    "@pb " + _TMA3 + " [$11], [$12, {$4, z, $13}], [$0];\n"
                    "@pb " + _TMA3 + " [$14], [$15, {z, k4, $13}], [$0];\n}",
                    "r,r,r,l,r,r,r,r,l,r,r,r,l,r,r,l,l", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def tma_w13_head_pf(descA: Int64, descSA: Int64, kt: Int32, mt: Int32, e: Int32, pred: Int32, *, loc=None, ip=None) -> None:
    """ROUTE_PF: (pred != 0) L2 prefetch of W13 k-tile kt of tile mt of expert e ({kt * 256, mt * 128, e}) and its scale box
    ({0, kt * 4, mt, e}) by TMA tensor prefetches (no smem, no barrier)."""
    llvm.inline_asm(None, _ir([Int64(descA), Int64(descSA), Int32(kt), Int32(mt), Int32(e), Int32(pred)], loc, ip),
                    "{\n.reg .pred p;\n.reg .b32 k, r, k4, z;\nmov.b32 z, 0;\nsetp.ne.s32 p, $5, 0;\nshl.b32 k, $2, 8;\n"
                    "shl.b32 r, $3, 7;\nshl.b32 k4, $2, 2;\n"
                    "@p cp.async.bulk.prefetch.tensor.3d.L2.global.tile [$0, {k, r, $4}];\n"
                    "@p cp.async.bulk.prefetch.tensor.4d.L2.global.tile [$1, {z, k4, $3, $4}];\n}",
                    "l,l,r,r,r,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def tma_b_only(mbar: Int32, arrive: Int32, tx: Int32, dB: Int32, descB: Int64, k: Int32, slot: Int32, dSB: Int32,
               descSB: Int64, *, loc=None, ip=None) -> None:
    """TMA_RAW: a B box {k, 0, slot} + its scales {0, k / 64, slot} on one elected lane (arrive != 0: arrive +
    expect_tx(tx) first) -- the G1 B operands issued after F_PERM, the GEMM2 ticket's operand (k = 0)."""
    llvm.inline_asm(None, _ir([Int32(mbar), Int32(arrive), Int32(tx), Int32(dB), Int64(descB), Int32(k), Int32(slot),
                               Int32(dSB), Int64(descSB)], loc, ip),
                    _TMA_HDR + ".reg .b32 k4;\nshr.u32 k4, $5, 6;\nsetp.ne.s32 pa, $1, 0;\nand.pred pa, pa, p;\n"
                    "@pa mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $2;\n"
                    "@p " + _TMA3 + " [$3], [$4, {$5, z, $6}], [$0];\n"
                    "@p " + _TMA3 + " [$7], [$8, {z, k4, $6}], [$0];\n}",
                    "r,r,r,r,l,r,r,r,l", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def red_relaxed_add_i32(ptr, v: Int32, *, loc=None, ip=None) -> None:
    """Fire-and-forget relaxed gpu-scope add (no fence)."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Int32(v).ir_value(loc=loc, ip=ip)],
                    "red.relaxed.gpu.global.add.s32 [$0], $1;", "l,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@cute.jit
def spin_wait_geq_ns(flag_ptr, target: Int32, ns: cutlass.Constexpr):
    """Single-thread acquire spin until *flag_ptr >= target (ns between polls)."""
    v = cute.arch.load(flag_ptr, Int32, sem="acquire", scope="gpu")
    while v < target:
        nanosleep(ns)
        v = cute.arch.load(flag_ptr, Int32, sem="acquire", scope="gpu")


@cute.jit
def scatter_row(tid: Int32, nthr: cutlass.Constexpr, s_pre, s_misc, gXPb: cute.Tensor, gSFXPb: cute.Tensor):
    """EARLY_SCATTER: the token's NVFP4 row (s_pre: 192 x 16 B of codes, then 96 x 4 B of scales) into the slot rows of its 8
    (expert, row) pairs (s_misc[8 + d] = e | row << 8), by nthr threads (tid = 0 .. nthr - 1)."""
    NC = (192 + nthr - 1) // nthr
    NG = (96 + nthr - 1) // nthr
    cv = []
    for ci in cutlass.range_constexpr(NC):
        c = tid + ci * nthr
        cc = sel_i32(c < 192, c, Int32(0))
        cv.append((Uint32(s_pre[cc * 4]), Uint32(s_pre[cc * 4 + 1]), Uint32(s_pre[cc * 4 + 2]), Uint32(s_pre[cc * 4 + 3])))
    gv = []
    for gi in cutlass.range_constexpr(NG):
        g = tid + gi * nthr
        gv.append(Uint32(s_pre[768 + sel_i32(g < 96, g, Int32(0))]))
    for d in cutlass.range_constexpr(TOPK):
        w = s_misc[8 + d]
        e = w & 0xFF
        row = (w >> 8) & 0xFF
        slot = e * 2 + (row >> 6)
        r = row & (NBT - 1)
        for ci in cutlass.range_constexpr(NC):
            c = tid + ci * nthr
            if c < 192:
                st_v4_u32(cute.recast_ptr(gXPb.iterator + ((slot * NBT + r) * (HID // 2) + c * 16), dtype=Uint32),
                          cv[ci][0], cv[ci][1], cv[ci][2], cv[ci][3])
        for gi in cutlass.range_constexpr(NG):
            g = tid + gi * nthr
            if g < 96:
                st_u32(gSFXPb.iterator + (slot * SFX_SLOT + g * 512 + (r & 31) * 16 + (r >> 5) * 4), gv[gi])


@dsl_user_op
def ld_epoch(ptr, *, loc=None, ip=None) -> Int32:
    """The call counter (a plain load after griddepcontrol.wait: the previous grid's writes are visible)."""
    return Int32(llvm.inline_asm(T.i32(), [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr],
                                 "ld.relaxed.gpu.global.s32 $0, [$1];", "=r,l", has_side_effects=True,
                                 is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


def call_sets(gFlagsAll, gPartAll, gEp, lane, dep=None):
    """DEV_EPOCH: (gFlags, gFlagsNext, gRoute, gPart, gPartNext) of this call (set E & 1); lane 0 counts the warp in
    F_START of its set. dep: a zero Int32 the E load's address depends on (E_LATE: orders the load after its producer)."""
    if dep is None:
        ep = ld_epoch(gEp.iterator + (cute.arch.block_idx()[0] % 32) * 32)   # replica b % 32 (no hot line)
    else:
        ep = ld_epoch(gEp.iterator + ((cute.arch.block_idx()[0] % 32) * 32 + dep))
    par = ep & 1
    gFlags = cute.make_tensor(gFlagsAll.iterator + par * N_FLAGS, cute.make_layout((N_FLAGS,), stride=(1,)))
    gFlagsNext = cute.make_tensor(gFlagsAll.iterator + (1 - par) * N_FLAGS, cute.make_layout((N_FLAGS,), stride=(1,)))
    gRoute = cute.make_tensor(gFlagsAll.iterator + (par * N_FLAGS + F_RTW), cute.make_layout((MMAX * TOPK,), stride=(1,)))
    gPart = cute.make_tensor(gPartAll.iterator + par * (MMAX * NE), cute.make_layout((RT_KCH * MMAX * NE,), stride=(1,)))
    gPartNext = cute.make_tensor(gPartAll.iterator + (1 - par) * (MMAX * NE), cute.make_layout((MMAX * NE,), stride=(1,)))
    return gFlags, gFlagsNext, gRoute, gPart, gPartNext


def call_sets_par(gFlagsAll, gPartAll, gEp, lane):
    """call_sets() plus the set parity (ROUTE_PF_HELP: handed to the T helper group through shared memory)."""
    ep = ld_epoch(gEp.iterator + (cute.arch.block_idx()[0] % 32) * 32)
    par = ep & 1
    gFlags = cute.make_tensor(gFlagsAll.iterator + par * N_FLAGS, cute.make_layout((N_FLAGS,), stride=(1,)))
    gFlagsNext = cute.make_tensor(gFlagsAll.iterator + (1 - par) * N_FLAGS, cute.make_layout((N_FLAGS,), stride=(1,)))
    gRoute = cute.make_tensor(gFlagsAll.iterator + (par * N_FLAGS + F_RTW), cute.make_layout((MMAX * TOPK,), stride=(1,)))
    gPart = cute.make_tensor(gPartAll.iterator + par * (MMAX * NE), cute.make_layout((RT_KCH * MMAX * NE,), stride=(1,)))
    gPartNext = cute.make_tensor(gPartAll.iterator + (1 - par) * (MMAX * NE), cute.make_layout((MMAX * NE,), stride=(1,)))
    return gFlags, gFlagsNext, gRoute, gPart, gPartNext, par


def count_start(gFlags, warp_idx, lane):
    """DEV_EPOCH: this warp has read E (its first item is done: the E load has returned long before)."""
    red_relaxed_add_i32_pred(gFlags.iterator + (F_START + 32 * warp_idx), Int32(1), sel_i32(lane == 0, Int32(1), Int32(0)))


@dsl_user_op
def red_relaxed_add_i32_pred(ptr, v: Int32, pred: Int32, *, loc=None, ip=None) -> None:
    """Predicated fire-and-forget relaxed gpu-scope add."""
    llvm.inline_asm(None, [ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr,
                           Int32(v).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
                    "{\n.reg .pred p;\nsetp.ne.s32 p, $2, 0;\n@p red.relaxed.gpu.global.add.s32 [$0], $1;\n}", "l,r,r",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@cute.jit
def wait_flag(flag_ptr, target: Int32, lane: Int32):
    """Lane 0 acquire-spins until *flag >= target, then the warp synchronizes (lane 0's acquire is ordered before
    the other lanes' later accesses through bar.warp.sync)."""
    if lane == 0:
        v = cute.arch.load(flag_ptr, Int32, sem="acquire", scope="gpu")
        while v < target:
            nanosleep(128)
            v = cute.arch.load(flag_ptr, Int32, sem="acquire", scope="gpu")
    cute.arch.sync_warp()


@cute.jit
def decode_item(idx: Int32, nu: Int32, n_t_per: cutlass.Constexpr = N_T_PER, n_fin: cutlass.Constexpr = N_FIN):
    """Queue index -> (kind, j): RT | GU | G1 (4 per unit) | SD | T (12 per unit) | FIN | exit."""
    base_g1 = Int32(N_STATIC)
    base_sd = base_g1 + 4 * nu
    base_t = base_sd + Int32(N_SD)
    base_fin = base_t + n_t_per * nu
    total = base_fin + Int32(n_fin)
    if cutlass.const_expr(ABL_STARTUP):
        # timing-only: no item past RT / GU (the call ends once the table is built)
        base_sd = base_g1
        base_t = base_g1
        base_fin = base_g1
        total = base_g1
    if cutlass.const_expr(ABL_NO_T):
        base_fin = base_t
        total = base_fin + Int32(n_fin)
    if cutlass.const_expr(ABL_NO_G1):
        base_sd = base_g1
        base_t = base_sd + Int32(N_SD)
        base_fin = base_t + n_t_per * nu
        total = base_fin + Int32(n_fin)
    kind = Int32(K_EXIT)
    j = Int32(0)
    if idx < N_RT:
        kind = Int32(K_RT)
        j = idx
    elif idx < N_STATIC:
        kind = Int32(K_GU)
        j = idx - N_RT
    elif idx < base_sd:
        kind = Int32(K_G1)
        j = idx - base_g1
    elif idx < base_t:
        kind = Int32(K_SD)
        j = idx - base_sd
    elif idx < base_fin:
        kind = Int32(K_T)
        j = idx - base_t
    elif idx < total:
        kind = Int32(K_FIN)
        j = idx - base_fin
    return kind, j


def ticket_rb(j, u, n_t_per=N_T_PER):
    """W2 row block of ticket j (unit u = j // n_t_per)."""
    rb = j - u * n_t_per
    if T_SKEW:
        rb = rb + u % N_T_PER
        rb = sel_i32(rb >= N_T_PER, rb - N_T_PER, rb)
    return rb


@cute.jit
def popc_below(s_mask, e: Int32, t: Int32) -> Int32:
    """Number of tokens t' < t in expert e's 128-bit token mask (the rank of token t among the expert's tokens)."""
    w = t >> 5
    rank = Int32(0)
    for i in cutlass.range_constexpr(4):
        rank = rank + sel_i32(Int32(i) < w, cute.arch.popc(s_mask[e * 4 + i]), Int32(0))
    part = s_mask[e * 4 + (w & 3)] & ((Int32(1) << (t & 31)) - Int32(1))
    rank = rank + sel_i32(w < 4, cute.arch.popc(part), Int32(0))
    return rank


def expert_count(s_mask, e):
    return (cute.arch.popc(s_mask[e * 4]) + cute.arch.popc(s_mask[e * 4 + 1]) + cute.arch.popc(s_mask[e * 4 + 2])
            + cute.arch.popc(s_mask[e * 4 + 3]))


def unit_word(s_mask, e):
    """cnt | units << 16 of expert e (units = chunks of <= NBT tokens)."""
    c = expert_count(s_mask, e)
    return c | (((c + (NBT - 1)) >> 6) << 16)


def store_prefix(s_mask, s_pre, e, cb):
    """s_pre[4 e + w] = csr offset of expert e's first token in mask word w (cb + the popcounts of words < w)."""
    p0 = cute.arch.popc(s_mask[e * 4])
    p1 = cute.arch.popc(s_mask[e * 4 + 1])
    p2 = cute.arch.popc(s_mask[e * 4 + 2])
    s_pre[e * 4] = cb
    s_pre[e * 4 + 1] = cb + p0
    s_pre[e * 4 + 2] = cb + p0 + p1
    s_pre[e * 4 + 3] = cb + p0 + p1 + p2


def csr_pos(s_mask, s_pre, e, t):
    """csr position of token t among expert e's tokens (token order): 2 shared loads."""
    w = t >> 5
    return s_pre[e * 4 + w] + cute.arch.popc(s_mask[e * 4 + w] & ((Int32(1) << (t & 31)) - Int32(1)))


@cute.jit
def emit_units(s_mask, s_cbase, s_unit, e: Int32, c: Int32, run_: Int32) -> Int32:
    """Expert e's csr base and unit words at the running (csr offset | unit index << 16) run_; returns the next run_.
    (Stores only for existing units: an empty expert's ub is the next expert's, possibly another lane's.)"""
    cb = run_ & 0xFFFF
    ub = run_ >> 16
    s_cbase[e] = cb
    if cutlass.const_expr(TB_FAST):
        sts_i32_pred(s_unit + ub, e | (sel_i32(c < NBT, c, Int32(NBT)) << 9) | (cb << 16), sel_i32(c > 0, Int32(1), Int32(0)))
        sts_i32_pred(s_unit + (ub + 1), e | (1 << 8) | ((c - NBT) << 9) | ((cb + NBT) << 16),
                     sel_i32(c > NBT, Int32(1), Int32(0)))
    else:
        if c > 0:
            s_unit[ub] = e | (sel_i32(c < NBT, c, Int32(NBT)) << 9) | (cb << 16)
        if c > NBT:
            s_unit[ub + 1] = e | (1 << 8) | ((c - NBT) << 9) | ((cb + NBT) << 16)
    return run_ + (c | (((c + (NBT - 1)) >> 6) << 16))


@cute.jit
def emit_units_hyb(s_cbase, s_unit, e: Int32, c: Int32, run_: Int32, runb: Int32, nsmall: Int32,
                   big_first: cutlass.Constexpr = False):
    """Hybrid order: expert e's csr base; its unit is a small unit (index run_ >> 16, c <= HYB_N) or 1-2 big units
    after all small ones (index nsmall + runb). Returns the advanced (run_, runb). big_first: the big units first
    (index runb), the small ones after them (nsmall = the number of BIG units then: index nsmall + (run_ >> 16))."""
    cb = run_ & 0xFFFF
    s_cbase[e] = cb
    if cutlass.const_expr(TB_FAST):
        issm = (c > 0) & (c <= HYB_N)
        ub = sel_i32(issm, run_ >> 16, nsmall + runb)
        if cutlass.const_expr(big_first):
            ub = sel_i32(issm, nsmall + (run_ >> 16), runb)
        sts_i32_pred(s_unit + ub, e | (sel_i32(c < NBT, c, Int32(NBT)) << 9) | (cb << 16), sel_i32(c > 0, Int32(1), Int32(0)))
        sts_i32_pred(s_unit + (ub + 1), e | (1 << 8) | ((c - NBT) << 9) | ((cb + NBT) << 16),
                     sel_i32(c > NBT, Int32(1), Int32(0)))
    else:
        if c > 0:
            if c <= HYB_N:
                s_unit[run_ >> 16] = e | (c << 9) | (cb << 16)
            else:
                ub = nsmall + runb
                s_unit[ub] = e | (sel_i32(c < NBT, c, Int32(NBT)) << 9) | (cb << 16)
                if c > NBT:
                    s_unit[ub + 1] = e | (1 << 8) | ((c - NBT) << 9) | ((cb + NBT) << 16)
    small = sel_i32((c > 0) & (c <= HYB_N), Int32(1), Int32(0))
    big = sel_i32(c > HYB_N, (c + (NBT - 1)) >> 6, Int32(0))
    return run_ + (c | (small << 16)), runb + big


@cute.jit
def build_table(lane: Int32, M: Int32, gRoute: cute.Tensor, gFlags: cute.Tensor, s_rte, s_mask, s_unit, s_csr, s_cbase,
                s_misc, table_mbar, rt_mbar, s_pre, big_last: cutlass.Constexpr = False):
    """One warp (the aux warp): the unit table from the published routes of all M tokens (waits F_ROUTED == M, then
    one bulk copy of the route words into s_rte; compact rolled loops: this code runs once per CTA, cold in the
    instruction cache, and unrolled bodies cost more in fetch than they save).

    s_rte[k]   = expert | bf16(weight) << 16 of entry k = (token k // 8, slot k % 8)
    s_mask     = per expert 4 words of token bits
    s_unit[u]  = e | c << 8 | n << 9 | csr offset << 16 for the units in expert order (chunk c of <= 64 tokens)
    s_csr[i]   = token | top-k slot << 8 | bf16(weight) << 16, per unit in token order (unit u's rows at its csr offset)
    s_cbase[e] = csr offset of expert e's first token; s_misc[0] = number of units. Releases table_mbar."""
    n_ent = M * TOPK
    # 1. once every token is routed: the route words (expert | bf16(weight) << 16) -> s_rte (one bulk copy), then
    #    each expert's token bits
    ikp("tb_wait")
    if lane == 0:
        v = cute.arch.load(gFlags.iterator + F_ROUTED, Int32, sem="acquire", scope="gpu")
        while v < M:
            nanosleep(64)
            v = cute.arch.load(gFlags.iterator + F_ROUTED, Int32, sem="acquire", scope="gpu")
        fence_proxy_async_global()
        cute.arch.mbarrier_arrive_and_expect_tx(rt_mbar, MMAX * TOPK * 4)
        bulk_g2s(s_rte, gRoute.iterator, MMAX * TOPK * 4, rt_mbar)
    cute.arch.mbarrier_wait(rt_mbar, 0)
    ikq()
    ikp("tb_mask")
    if cutlass.const_expr(TB_FAST):
        # 4 independent entries per iteration (k = lane + 32 (4 i + j)); entries past n_ent OR into a dummy word
        for i in cutlass.range((n_ent + 127) // 128, unroll=1):
            for jj in cutlass.range_constexpr(4):
                k = lane + (i * 4 + jj) * 32
                ok = k < n_ent
                e = s_rte[sel_i32(ok, k, Int32(0))] & 0xFF
                t = k >> 3
                red_or_shared(s_mask + sel_i32(ok, e * 4 + (t >> 5), Int32(NE * 4)), Int32(1) << (t & 31))
    else:
        for i in cutlass.range((n_ent + 31) // 32, unroll=1):
            k = lane + i * 32
            if k < n_ent:
                e = s_rte[k] & 0xFF
                t = k >> 3
                cute.arch.atomic_or(s_mask + (e * 4 + (t >> 5)), Int32(1) << (t & 31))
    cute.arch.sync_warp()
    ikq()
    ikp("tb_scan")
    # 2. counts / units of the lane's 8 experts (8 lane .. 8 lane + 7) and their exclusive scan, packed cnt | units << 16
    tot = Int32(0)
    cs = []
    if cutlass.const_expr(big_last):
        # small units (<= HYB_N tokens) first, in expert order, then the big ones: two scans
        totb = Int32(0)
        for i in cutlass.range_constexpr(8):
            cs.append(expert_count(s_mask, lane * 8 + i))
            tot = tot + (cs[i] | (sel_i32((cs[i] > 0) & (cs[i] <= HYB_N), Int32(1), Int32(0)) << 16))
            totb = totb + sel_i32(cs[i] > HYB_N, (cs[i] + (NBT - 1)) >> 6, Int32(0))
        v = tot
        vb = totb
        for d in cutlass.range_constexpr(5):
            o = cute.arch.shuffle_sync(v, sel_i32(lane >= (1 << d), lane - (1 << d), Int32(0)))
            ob = cute.arch.shuffle_sync(vb, sel_i32(lane >= (1 << d), lane - (1 << d), Int32(0)))
            v = v + sel_i32(lane >= (1 << d), o, Int32(0))
            vb = vb + sel_i32(lane >= (1 << d), ob, Int32(0))
        nsmall = cute.arch.shuffle_sync(v, 31) >> 16
        nbig = cute.arch.shuffle_sync(vb, 31)
        run_ = v - tot
        runb = vb - totb
        for i in cutlass.range_constexpr(8):
            if cutlass.const_expr(TB_FAST and TB_PRE):
                store_prefix(s_mask, s_pre, lane * 8 + i, run_ & 0xFFFF)
            run_, runb = emit_units_hyb(s_cbase, s_unit, lane * 8 + i, cs[i], run_, runb, nsmall)
        if lane == 31:
            s_misc[0] = nsmall + nbig
    elif cutlass.const_expr(SCAN_ROLLED):
        # rolled loops: the counts are recomputed in the second pass instead of held in 8 registers
        for i in cutlass.range(8, unroll=1):
            tot = tot + unit_word(s_mask, lane * 8 + i)
    else:
        for i in cutlass.range_constexpr(8):
            cs.append(expert_count(s_mask, lane * 8 + i))
            tot = tot + (cs[i] | (((cs[i] + (NBT - 1)) >> 6) << 16))
    if cutlass.const_expr(not big_last):
        v = tot
        for d in cutlass.range_constexpr(5):
            o = cute.arch.shuffle_sync(v, sel_i32(lane >= (1 << d), lane - (1 << d), Int32(0)))
            v = v + sel_i32(lane >= (1 << d), o, Int32(0))
        run_ = v - tot
        if cutlass.const_expr(SCAN_ROLLED):
            for i in cutlass.range(8, unroll=1):
                run_ = emit_units(s_mask, s_cbase, s_unit, lane * 8 + i, expert_count(s_mask, lane * 8 + i), run_)
        else:
            for i in cutlass.range_constexpr(8):
                if cutlass.const_expr(TB_FAST and TB_PRE):
                    store_prefix(s_mask, s_pre, lane * 8 + i, run_ & 0xFFFF)
                run_ = emit_units(s_mask, s_cbase, s_unit, lane * 8 + i, cs[i], run_)
        if lane == 31:
            s_misc[0] = v >> 16
    cute.arch.sync_warp()
    ikq()
    ikp("tb_csr")
    # 3. CSR (token, weight) in token order per expert
    if cutlass.const_expr(TB_FAST):
        for i in cutlass.range((n_ent + 127) // 128, unroll=1):
            for jj in cutlass.range_constexpr(4):
                k = lane + (i * 4 + jj) * 32
                ok = k < n_ent
                ent = s_rte[sel_i32(ok, k, Int32(0))]
                e = ent & 0xFF
                t = k >> 3
                pos = s_cbase[e] + popc_below(s_mask, e, t)
                if cutlass.const_expr(TB_PRE):
                    pos = csr_pos(s_mask, s_pre, e, t)
                sts_i32_pred(s_csr + pos, t | ((k & 7) << 8) | (ent & Int32(-65536)), sel_i32(ok, Int32(1), Int32(0)))
    else:
        for i in cutlass.range((n_ent + 31) // 32, unroll=1):
            k = lane + i * 32
            if k < n_ent:
                ent = s_rte[k]
                e = ent & 0xFF
                t = k >> 3
                s_csr[s_cbase[e] + popc_below(s_mask, e, t)] = t | ((k & 7) << 8) | (ent & Int32(-65536))
    cute.arch.sync_warp()
    ikq()
    if lane == 0:
        cute.arch.mbarrier_arrive(table_mbar)


@cute.jit
def build_table_mw(t3: Int32, lane: Int32, M: Int32, gRoute: cute.Tensor, gFlags: cute.Tensor, s_rte, s_mask, s_unit,
                   s_csr, s_cbase, s_misc, s_scan, table_mbar, rt_mbar, big_last: cutlass.Constexpr = False,
                   big_first: cutlass.Constexpr = False, early_sc: cutlass.Constexpr = False,
                   csr_epi: cutlass.Constexpr = False, maxn: cutlass.Constexpr = MMAX):
    """The unit table (see build_table) built by TB_THREADS = 96 threads (the MMA, TMA and aux warps; t3 = 0..95,
    warp t3 // 32), synchronized by named barrier TB_BAR. Experts are scanned by the first two warps (4 per thread)."""
    n_ent = M * TOPK
    w3 = t3 // 32
    ikp("tb_wait")
    if cutlass.const_expr(ROUTE_POLL and ROUTE_PIPE):
        # thread t3 owns the groups of words 4 (t3 + 96 i) .. + 3, i < NG: all their loads in flight at once, each group
        # re-polled until valid, then stored to s_rte and OR'ed into the masks (2 tokens per group: words k4 .. k4 + 3
        # belong to token k4 >> 3)
        NG = (maxn * TOPK + 4 * TB_THREADS - 1) // (4 * TB_THREADS)
        qs = []
        for i in cutlass.range_constexpr(NG):
            k4 = (t3 + i * TB_THREADS) * 4
            qs.append(ld_v4_u32_relaxed(gRoute.iterator + sel_i32(k4 < n_ent, k4, Int32(0))))
        for i in cutlass.range_constexpr(NG):
            k4 = (t3 + i * TB_THREADS) * 4
            if k4 < n_ent:
                g0, g1, g2, g3 = qs[i]
                while ((g0 & g1 & g2 & g3) & 0x100) == 0:
                    nanosleep(32)
                    g0, g1, g2, g3 = ld_v4_u32_relaxed(gRoute.iterator + k4)
                s_rte[k4] = g0
                s_rte[k4 + 1] = g1
                s_rte[k4 + 2] = g2
                s_rte[k4 + 3] = g3
                tk = k4 >> 3
                tw = tk >> 5
                tb = Int32(1) << (tk & 31)
                red_or_shared(s_mask + ((g0 & 0xFF) * 4 + tw), tb)
                red_or_shared(s_mask + ((g1 & 0xFF) * 4 + tw), tb)
                red_or_shared(s_mask + ((g2 & 0xFF) * 4 + tw), tb)
                red_or_shared(s_mask + ((g3 & 0xFF) * 4 + tw), tb)
        cute.arch.barrier(barrier_id=TB_BAR, number_of_threads=TB_THREADS)
    elif cutlass.const_expr(ROUTE_POLL):
        # thread t3 polls words 4 (t3 + 96 i) .. + 3 (n_ent is a multiple of 8: a 16-byte group is all in or all out)
        for i in cutlass.range((n_ent + 4 * TB_THREADS - 1) // (4 * TB_THREADS), unroll=1):
            k4 = (t3 + i * TB_THREADS) * 4
            if k4 < n_ent:
                # (q0..q3: w3 is this function's warp index)
                q0, q1, q2, q3 = ld_v4_u32_relaxed(gRoute.iterator + k4)
                while ((q0 & q1 & q2 & q3) & 0x100) == 0:
                    nanosleep(32)
                    q0, q1, q2, q3 = ld_v4_u32_relaxed(gRoute.iterator + k4)
                s_rte[k4] = q0
                s_rte[k4 + 1] = q1
                s_rte[k4 + 2] = q2
                s_rte[k4 + 3] = q3
        cute.arch.barrier(barrier_id=TB_BAR, number_of_threads=TB_THREADS)
    else:
        if t3 == TB_POLLER:
            v = cute.arch.load(gFlags.iterator + F_ROUTED, Int32, sem="acquire", scope="gpu")
            while v < M:
                nanosleep(64)
                v = cute.arch.load(gFlags.iterator + F_ROUTED, Int32, sem="acquire", scope="gpu")
            fence_proxy_async_global()
            cute.arch.mbarrier_arrive_and_expect_tx(rt_mbar, MMAX * TOPK * 4)
            bulk_g2s(s_rte, gRoute.iterator, MMAX * TOPK * 4, rt_mbar)
        cute.arch.mbarrier_wait(rt_mbar, 0)
    ikq()
    ikp("tb_mask")
    for i in cutlass.range(0 if (ROUTE_POLL and ROUTE_PIPE) else (n_ent + 3 * TB_THREADS - 1) // (3 * TB_THREADS), unroll=1):
        for jj in cutlass.range_constexpr(3):
            k = t3 + (i * 3 + jj) * TB_THREADS
            ok = k < n_ent
            e = s_rte[sel_i32(ok, k, Int32(0))] & 0xFF
            t = k >> 3
            red_or_shared(s_mask + sel_i32(ok, e * 4 + (t >> 5), Int32(NE * 4)), Int32(1) << (t & 31))
    if cutlass.const_expr(not (ROUTE_POLL and ROUTE_PIPE)):
        cute.arch.barrier(barrier_id=TB_BAR, number_of_threads=TB_THREADS)
    ikq()
    ikp("tb_scan")
    # experts 4 t3 .. 4 t3 + 3 (t3 < 64): packed scans cnt | small units << 16 (hybrid) / cnt | units << 16, and the
    # big units (hybrid); warp totals through s_scan
    cs = []
    tot = Int32(0)
    totb = Int32(0)
    for i in cutlass.range_constexpr(4):
        # threads of the third warp count nothing (expert 0, count forced to 0)
        c = sel_i32(w3 < 2, expert_count(s_mask, sel_i32(w3 < 2, t3 * 4 + i, Int32(0))), Int32(0))
        cs.append(c)
        if cutlass.const_expr(big_last):
            tot = tot + (c | (sel_i32((c > 0) & (c <= HYB_N), Int32(1), Int32(0)) << 16))
            totb = totb + sel_i32(c > HYB_N, (c + (NBT - 1)) >> 6, Int32(0))
        else:
            tot = tot + (c | (((c + (NBT - 1)) >> 6) << 16))
    v = tot
    vb = totb
    for d in cutlass.range_constexpr(5):
        o = cute.arch.shuffle_sync(v, sel_i32(lane >= (1 << d), lane - (1 << d), Int32(0)))
        v = v + sel_i32(lane >= (1 << d), o, Int32(0))
        if cutlass.const_expr(big_last):
            ob = cute.arch.shuffle_sync(vb, sel_i32(lane >= (1 << d), lane - (1 << d), Int32(0)))
            vb = vb + sel_i32(lane >= (1 << d), ob, Int32(0))
    if lane == 31:
        if w3 < 2:
            s_scan[w3] = v
            s_scan[2 + w3] = vb
    cute.arch.barrier(barrier_id=TB_BAR, number_of_threads=TB_THREADS)
    if w3 < 2:
        w0 = s_scan[0]
        w0b = s_scan[2]
        run_ = v - tot + sel_i32(w3 == 1, w0, Int32(0))
        runb = vb - totb + sel_i32(w3 == 1, w0b, Int32(0))
        tot_all = w0 + s_scan[1]
        if cutlass.const_expr(big_last):
            nsmall = tot_all >> 16
            nbig = w0b + s_scan[3]
            for i in cutlass.range_constexpr(4):
                run_, runb = emit_units_hyb(s_cbase, s_unit, t3 * 4 + i, cs[i], run_, runb,
                                            nbig if big_first else nsmall, big_first=big_first)
            if t3 == 0:
                s_misc[0] = nsmall + nbig
        else:
            for i in cutlass.range_constexpr(4):
                run_ = emit_units(s_mask, s_cbase, s_unit, t3 * 4 + i, cs[i], run_)
            if t3 == 0:
                s_misc[0] = tot_all >> 16
    cute.arch.barrier(barrier_id=TB_BAR, number_of_threads=TB_THREADS)
    ikq()
    ikp("tb_csr")
    if cutlass.const_expr(csr_epi):
        # CSR_EPI: the epilogue warps build the csr (csr_pass_epi) after their table_mbar wait
        ikq()
        if t3 == TB_POLLER:
            cute.arch.mbarrier_arrive(table_mbar)
    elif cutlass.const_expr(TB_SPLIT and early_sc):
        # the MMA warp alone: lane l places entries 4 (l + 32 i) .. + 3 (one token's 4 slots); the row words of all its
        # entries are loaded up front (relaxed 16-byte polls, re-polled only if one was not yet published)
        if t3 < 32:
            rws = []
            for i in cutlass.range_constexpr(MMAX * TOPK // 128):
                k4 = (t3 + 32 * i) * 4
                rws.append(ld_v4_u32_relaxed(gFlags.iterator + (F_RROW + sel_i32(k4 < n_ent, k4, Int32(0)))))
            for i in cutlass.range_constexpr(MMAX * TOPK // 128):
                k4 = (t3 + 32 * i) * 4
                if k4 < n_ent:
                    a0, a1, a2, a3 = rws[i]
                    while ((a0 & a1 & a2 & a3) & 0x100) == 0:
                        nanosleep(32)
                        a0, a1, a2, a3 = ld_v4_u32_relaxed(gFlags.iterator + (F_RROW + k4))
                    rr = (a0, a1, a2, a3)
                    for jj in cutlass.range_constexpr(4):
                        k = k4 + jj
                        ent = s_rte[k]
                        e = ent & 0xFF
                        t = k >> 3
                        big = expert_count(s_mask, e) > HYB_N
                        pos = s_cbase[e] + sel_i32(big, rr[jj] & 0xFF, popc_below(s_mask, e, t))
                        s_csr[pos] = t | ((k & 7) << 8) | (ent & Int32(-65536))
            cute.arch.sync_warp()
            ikq()
            if t3 == TB_POLLER:
                cute.arch.mbarrier_arrive(table_mbar)
    elif cutlass.const_expr(TB_SPLIT):
        # the MMA warp (t3 < 32, TB_POLLER = 0 among them) alone; the TMA and aux warps return now
        if t3 < 32:
            for i in cutlass.range((n_ent + 4 * 32 - 1) // (4 * 32), unroll=1):
                for jj in cutlass.range_constexpr(4):
                    k = t3 + (i * 4 + jj) * 32
                    ok = k < n_ent
                    ent = s_rte[sel_i32(ok, k, Int32(0))]
                    e = ent & 0xFF
                    t = k >> 3
                    sts_i32_pred(s_csr + (s_cbase[e] + popc_below(s_mask, e, t)),
                                 t | ((k & 7) << 8) | (ent & Int32(-65536)), sel_i32(ok, Int32(1), Int32(0)))
            cute.arch.sync_warp()
            ikq()
            if t3 == TB_POLLER:
                cute.arch.mbarrier_arrive(table_mbar)
    else:
        for i in cutlass.range((n_ent + 3 * TB_THREADS - 1) // (3 * TB_THREADS), unroll=1):
            for jj in cutlass.range_constexpr(3):
                k = t3 + (i * 3 + jj) * TB_THREADS
                ok = k < n_ent
                ent = s_rte[sel_i32(ok, k, Int32(0))]
                e = ent & 0xFF
                t = k >> 3
                sts_i32_pred(s_csr + (s_cbase[e] + popc_below(s_mask, e, t)), t | ((k & 7) << 8) | (ent & Int32(-65536)),
                             sel_i32(ok, Int32(1), Int32(0)))
        cute.arch.barrier(barrier_id=TB_BAR, number_of_threads=TB_THREADS)
        ikq()
        if t3 == TB_POLLER:
            cute.arch.mbarrier_arrive(table_mbar)


@cute.jit
def csr_pass_epi(tidx: Int32, M: Int32, gFlags: cute.Tensor, s_rte, s_mask, s_csr, s_cbase, early_sc: cutlass.Constexpr):
    """CSR_EPI: the csr pass (see build_table) on the 128 epilogue threads: entry k = tidx + 128 i (i < 8, straight-line,
    independent bodies). early_sc: entries of scattered experts (count > HYB_N) at their row words' slot rows (all of
    this thread's row words loaded up front, re-polled only if one was not yet published); the others in token order."""
    n_ent = M * TOPK
    NI = MMAX * TOPK // EPI_THREADS
    rws = []
    if cutlass.const_expr(early_sc):
        for i in cutlass.range_constexpr(NI):
            k = tidx + i * EPI_THREADS
            rws.append(ld_u32_relaxed(gFlags.iterator + (F_RROW + sel_i32(k < n_ent, k, Int32(0)))))
    for i in cutlass.range_constexpr(NI):
        k = tidx + i * EPI_THREADS
        if k < n_ent:
            ent = s_rte[k]
            e = ent & 0xFF
            t = k >> 3
            rank = popc_below(s_mask, e, t)
            if cutlass.const_expr(early_sc):
                if expert_count(s_mask, e) > HYB_N:
                    rw = rws[i]
                    while (rw & 0x100) == 0:
                        nanosleep(32)
                        rw = ld_u32_relaxed(gFlags.iterator + (F_RROW + k))
                    rank = rw & 0xFF
            s_csr[s_cbase[e] + rank] = t | ((k & 7) << 8) | (ent & Int32(-65536))


def mask_select(s_mask, e, k):
    """Token (bit position) of the k-th (0-based) set bit of expert e's 128-bit token mask (k < its count):
    word by prefix popcounts, then a 4-step popcount binary search within the word (straight-line)."""
    w0 = Uint32(s_mask[e * 4])
    w1 = Uint32(s_mask[e * 4 + 1])
    w2 = Uint32(s_mask[e * 4 + 2])
    w3 = Uint32(s_mask[e * 4 + 3])
    p0 = Int32(cute.arch.popc(w0))
    p01 = p0 + Int32(cute.arch.popc(w1))
    p012 = p01 + Int32(cute.arch.popc(w2))
    a0 = k < p0
    a1 = k < p01
    a2 = k < p012
    w = sel_u32(a0, w0, sel_u32(a1, w1, sel_u32(a2, w2, w3)))
    pos = sel_i32(a0, Int32(0), sel_i32(a1, Int32(32), sel_i32(a2, Int32(64), Int32(96))))
    kr = k - sel_i32(a0, Int32(0), sel_i32(a1, p0, sel_i32(a2, p01, p012)))
    for sh in (16, 8, 4, 2):
        c = Int32(cute.arch.popc(w & Uint32((1 << sh) - 1)))
        up = kr >= c
        kr = kr - sel_i32(up, c, Int32(0))
        w = sel_u32(up, w >> sh, w)
        pos = pos + sel_i32(up, Int32(sh), Int32(0))
    return pos + sel_i32(kr >= Int32(w & Uint32(1)), Int32(1), Int32(0))


@cute.jit
def quant16(ps, act_scale_inv: Float32):
    """NVFP4 of 16 bf16 (8 packed words) under the static global scale: (8 code bytes as u64, e4m3 scale bits)."""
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
    return qword, sfbits


def g1_group(rAcc, cb: int, r0, n, s_up, s_gate, lane, slot, kb, mt, warp_idx, gAQb, gAQSFb):
    """G1 epilogue, 4 columns (accumulator registers cb .. cb + 3 = unit rows r0 .. r0 + 3): SwiGLU + dynamic NVFP4
    requant -> 8 code bytes (lanes < 8) + 1 scale (lane 0) per row. Straight-line (trace-time helper)."""
    for cc in range(4):
        r = r0 + cc
        ok = r < n
        v = rAcc[cb + cc]
        g_raw = cute.arch.shuffle_sync_down(v, 8)
        av = silu_f32(g_raw * s_gate) * (v * s_up)
        am = cmath.absf(av)
        am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 1))
        am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 2))
        am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 4))
        am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 16))
        sfbits = cvt_e4m3_bits(am * rcp_ftz(Float32(6.0)))
        scale = sel_f32(am != Float32(0.0), rcp_ftz(e4m3_bits_to_f32(sfbits)), Float32(0.0))
        qn = cvt_e2m1x2(av * scale, Float32(0.0))
        q_hi = cute.arch.shuffle_sync_down(qn, 16)
        byte = qn | (q_hi << 4)
        st_u8_pred(gAQb.iterator + ((slot * NBT + r) * (INTER // 2) + kb * 8 + lane), byte,
                   sel_i32(ok & (lane < 8), Int32(1), Int32(0)))
        st_u8_pred(gAQSFb.iterator + (slot * AQSF_SLOT + mt * 512 + (r & 31) * 16 + (r >> 5) * 4 + warp_idx),
                   sfbits, sel_i32(ok & (lane == 0), Int32(1), Int32(0)))


def t_group(rAcc, cb: int, r0, n, off, s2, hcol, s_csr, gAcc, gYb, ents=None, pol=None):
    """T epilogue, 4 columns (accumulator registers cb .. cb + 3 = unit rows r0 .. r0 + 3): w_k * bf16(acc * s2) ->
    the hidden accumulator of each row's token (COMBINE_STORE: bf16 y per (token, top-k slot)). ents: the rows' csr
    entries loaded beforehand (T_HOIST: a red is side-effecting asm, so a csr load placed after it waits for it)."""
    for cc in range(4):
        r = r0 + cc
        if ents is not None:
            ent = ents[cb + cc]
        elif RED_NOBRANCH:
            ent = s_csr[off + sel_i32(r < n, r, n - 1)]          # padding rows: the last valid row (adds 0.0 below)
        else:
            ent = s_csr[sel_i32(off + r < MMAX * TOPK, off + r, Int32(0))]
        t = ent & 0xFF
        if COMBINE_STORE:
            ks = (ent >> 8) & 7
            st_u16_pred(gYb.iterator + ((t * TOPK + ks) * HID + hcol) * 2,
                        f32_to_bf16_bits(rAcc[cb + cc] * s2), sel_i32(r < n, Int32(1), Int32(0)))
        else:
            wk = bits_f32(Uint32(ent) & Uint32(0xFFFF0000))
            v0 = wk * bf16_bits_to_f32(f32_to_bf16_bits(rAcc[cb + cc] * s2))
            if ABL_T_STORE:
                st_f32_pred(gAcc.iterator + (t * HID + hcol), v0, sel_i32(r < n, Int32(1), Int32(0)))
            elif RED_NOBRANCH and not ABL_T_NORED:
                red_keep(gAcc.iterator + (t * HID + hcol), sel_f32(r < n, v0, Float32(0.0)), None, pol)
            else:
                red_keep(gAcc.iterator + (t * HID + hcol), v0, sel_i32((r < n) & (not ABL_T_NORED), Int32(1), Int32(0)), pol)


def t_group_tab(rAcc, cb: int, r0, s2, colp, s_trow, tbase):
    """T epilogue (T_TABLE), 4 columns: row r's (element offset of its token's accumulator row, weight bits) from the
    ticket's smem row table; padding rows carry weight 0 (they add 0.0 to a valid row)."""
    for cc in range(4):
        r = r0 + cc
        roff, wbits = ld_shared_v2_i32(s_trow + (tbase + 2 * r))
        v0 = bits_f32(Uint32(wbits)) * bf16_bits_to_f32(f32_to_bf16_bits(rAcc[cb + cc] * s2))
        if ABL_T_STORE:
            st_f32_pred(colp + roff, v0, Int32(1))
        elif not ABL_T_NORED:
            red_add_f32(colp + roff, v0)


def t_group_v4(rAcc, cb: int, r0, n, off, s2, hbase, lane, s_csr, gAcc):
    """T epilogue, 4 tokens (accumulator registers cb .. cb + 3 = unit rows r0 .. r0 + 3) with 16-byte reds: lane
    L = 8 c + d holds hidden column hbase + 4 d + c (BLK32 row shuffle); a 4 x 4 transpose over lanes d, d + 8, d + 16,
    d + 24 (two xor-shuffle stages, verified offline) leaves token r0 + c's columns hbase + 4 d .. + 3 in lane L, which
    adds w * y with one red.global.add.v4.f32: 4x fewer red instructions for the same bytes."""
    a = [bf16_bits_to_f32(f32_to_bf16_bits(rAcc[cb + cc] * s2)) for cc in range(4)]
    c = lane >> 3
    b0 = (c & 1) != 0
    for (i, j) in ((0, 1), (2, 3)):
        got = cute.arch.shuffle_sync_bfly(sel_f32(b0, a[i], a[j]), 8)
        a[i], a[j] = sel_f32(b0, got, a[i]), sel_f32(b0, a[j], got)
    b1 = (c & 2) != 0
    for (i, j) in ((0, 2), (1, 3)):
        got = cute.arch.shuffle_sync_bfly(sel_f32(b1, a[i], a[j]), 16)
        a[i], a[j] = sel_f32(b1, got, a[i]), sel_f32(b1, a[j], got)
    r = r0 + c
    if RED_NOBRANCH:
        # unconditional 16-byte red: a padding row adds 0.0 to the last valid row's token (branch-free)
        ok = r < n
        ent = s_csr[off + sel_i32(ok, r, n - 1)]
        t = ent & 0xFF
        wk = sel_f32(ok, bits_f32(Uint32(ent) & Uint32(0xFFFF0000)), Float32(0.0))
        red_add_v4_f32(gAcc.iterator + (t * HID + hbase + 4 * (lane % 8)), wk * a[0], wk * a[1], wk * a[2], wk * a[3])
    else:
        ent = s_csr[sel_i32(off + r < MMAX * TOPK, off + r, Int32(0))]
        t = ent & 0xFF
        wk = bits_f32(Uint32(ent) & Uint32(0xFFFF0000))
        red_add_v4_f32_pred(gAcc.iterator + (t * HID + hbase + 4 * (lane % 8)), wk * a[0], wk * a[1], wk * a[2], wk * a[3],
                            sel_i32(r < n, Int32(1), Int32(0)))


def restage(layout, stage_stride):
    """A staged smem ComposedLayout with its (last) stage mode's stride replaced by stage_stride elements."""
    outer = layout.outer
    shp = outer.shape
    strd = outer.stride
    new_outer = cute.make_layout(shp, stride=tuple(strd[:-1]) + (stage_stride,))
    return cute.make_composed_layout(layout.inner, 0, new_outer)


def load_chunk(tiled_copy_t2r, tTR_src0, rAcc, a, q):
    """16 accumulator columns [16 q, +16) of TMEM slot a (group 0's ring) -> rAcc (waits for the load)."""
    load_chunk_c(tiled_copy_t2r, tTR_src0, rAcc, a * ACC_COLS, q)


def load_chunk_c(tiled_copy_t2r, tTR_src0, rAcc, col0, q):
    """16 accumulator columns [col0 + 16 q, +16) -> rAcc (waits for the load)."""
    src = cute.make_tensor(tTR_src0.iterator + (col0 + 16 * q), tTR_src0.layout)
    cute.copy(tiled_copy_t2r, src, rAcc)
    cute.arch.fence_view_async_tmem_load()


def sf_slot(part, q):
    """The s2t destination of TMEM scale slot q (32 columns apart): the slot-0 partition, pointer offset."""
    p32 = cute.recast_ptr(part.iterator, dtype=Float32)
    return cute.make_tensor(cute.recast_ptr(p32 + 32 * q, dtype=Float8E4M3FN), part.layout)


def tma_parts(self, t, tiled_mma4, tiled_mma4_sfb, tiled_mmab, tiled_mma16, sA4, sB4, sB16, sSFA, sSFB, sAb, sBb, tma):
    """The TMA warp's global / smem partitions of every operand (trace-time Python)."""
    thr4 = tiled_mma4.get_slice(0)
    thr4s = tiled_mma4_sfb.get_slice(0)
    thrb = tiled_mmab.get_slice(0)
    thr16 = tiled_mma16.get_slice(0)
    one = cute.make_layout(1)
    sA4_g = cute.group_modes(sA4, 0, 3)
    sB4_g = cute.group_modes(sB4, 0, 3)
    sB16_g = cute.group_modes(sB16, 0, 3)
    sSFA_g = cute.group_modes(sSFA, 0, 3)
    sSFB_g = cute.group_modes(sSFB, 0, 3)
    sAb_g = cute.group_modes(sAb, 0, 3)
    sBb_g = cute.group_modes(sBb, 0, 3)
    p = {}

    def part_a(name, tiler, thr, s_g, filt=False):
        g = cute.local_tile(t[name], cute.slice_(tiler, (None, 0, None)), (None, None, None))
        s, gg = cpasync.tma_partition(tma[name], 0, one, s_g, cute.group_modes(thr.partition_A(g), 0, 3))
        if filt:
            s = cute.filter_zeros(s)
            gg = cute.filter_zeros(gg)
        p[name] = (s, gg)

    def part_b(name, tiler, thr, s_g, filt=False):
        g = cute.local_tile(t[name], cute.slice_(tiler, (0, None, None)), (None, None, None))
        s, gg = cpasync.tma_partition(tma[name], 0, one, s_g, cute.group_modes(thr.partition_B(g), 0, 3))
        if filt:
            s = cute.filter_zeros(s)
            gg = cute.filter_zeros(gg)
        p[name] = (s, gg)

    part_a("a1", self.tiler4, thr4, sA4_g)
    part_a("sfa1", self.tiler4, thr4, sSFA_g, True)
    part_a("a2", self.tiler4, thr4, sA4_g)
    part_a("sfa2", self.tiler4, thr4, sSFA_g, True)
    part_b("xp", self.tiler4, thr4, sB4_g)
    part_b("sfxp", self.tiler4_sfb, thr4s, sSFB_g, True)
    part_b("aq", self.tiler4, thr4, sB4_g)
    part_b("aqsf", self.tiler4_sfb, thr4s, sSFB_g, True)
    part_b("xp16", self.tiler4_16, thr16, sB16_g)
    part_b("aq16", self.tiler4_16, thr16, sB16_g)
    part_a("rw", self.tilerb, thrb, sAb_g)
    part_a("wgu", self.tilerb, thrb, sAb_g)
    part_a("wd", self.tilerb, thrb, sAb_g)
    part_b("pre", self.tilerb, thrb, sBb_g)
    part_b("act", self.tilerb, thrb, sBb_g)
    return p


# ----------------------------------------------------------------------------- the kernel
class BigMoeKernel:
    def __init__(self, num_sms: int, maxn: int, push_rank: int = -1, push_world: int = 8, push_maxr: int = 128,
                 push_mc: bool = False):
        self.push_rank, self.push_world, self.push_maxr = int(push_rank), int(push_world), int(push_maxr)
        self.push_mc = bool(push_mc) and self.push_rank >= 0
        self.num_sms = num_sms
        self.MAXN = maxn                          # BF16 items' MMA N (tokens padded); compile-time bucket
        self.KTB = 64 if maxn <= 64 else 32       # BF16 k-tile: B stage = MAXN x KTB x 2 <= 8 KB
        self.tiler4 = (128, NBT, 256)
        self.tiler4_sfb = (128, 128, 256)
        self.tiler4_16 = (128, 16, 256)
        self.tilerb = (128, maxn, self.KTB)
        self.gather = G1_GATHER and maxn <= G1_GATHER_MAXN    # compile-time plan per MAXN bucket: every unit gathered
        self.hybrid = G1_GATHER and G1_HYBRID and not self.gather   # units <= HYB_N gathered, bigger ones scattered
        self.xq = self.gather or self.hybrid                  # token-indexed quantized rows + F_QUANT
        self.two_bucket = self.hybrid or (LPT_FIRST and TB_MW)  # unit table in two size buckets (<= HYB_N | bigger)
        self.gmax = min(maxn, NBT) if self.gather else HYB_N    # largest gathered unit (G1_HOIST register groups)
        # per-bucket plan (compile time): a second T epilogue group and the early scatter for the widest buckets
        self.route_pf = ROUTE_PF_KT_SMALL if maxn <= 32 else (ROUTE_PF_KT if maxn <= 64 else ROUTE_PF_KT_BIG)
        self.t_help = T_HELP or maxn >= T_HELP_MINN
        self.threads = 352 if self.t_help else 224
        self.ns0 = 2 if self.t_help else ACC_SLOTS
        self.ns1 = 2 if self.t_help else 0
        self.nsb = self.ns0 + self.ns1
        self.es = EARLY_SCATTER and self.hybrid and maxn >= ES_MINN
        self.t_reg = T_REG if maxn <= T_REG_MAXN else 0
        # GEMM2 ticket geometry (per bucket): W2 tiles per ticket, rows per ticket, tickets per unit, FIN parts
        self.t_bper = T_BPER or maxn >= T_BIG_MINN
        self.t_tiles = T_TILES_BIG if maxn >= T_BIG_MINN else 4
        self.rowblk = 128 * self.t_tiles
        self.n_t_per = HID // self.rowblk
        self.fin_split = FIN_SPLIT * self.t_tiles // 4
        self.n_fin = self.n_t_per * self.fin_split

    @cute.jit
    def __call__(
        self,
        pre_ptr: cute.Pointer, rw_ptr: cute.Pointer, bias_ptr: cute.Pointer, asi_ptr: cute.Pointer,
        a1_ptr: cute.Pointer, sfa1_ptr: cute.Pointer, a2_ptr: cute.Pointer, sfa2_ptr: cute.Pointer,
        s1_ptr: cute.Pointer, s1g_ptr: cute.Pointer, s2_ptr: cute.Pointer, wgu_ptr: cute.Pointer, wd_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        xp_ptr: cute.Pointer, sfxp_ptr: cute.Pointer, aq_ptr: cute.Pointer, aqsf_ptr: cute.Pointer,
        part_ptr: cute.Pointer, part_next_ptr: cute.Pointer, route_ptr: cute.Pointer,
        gup_ptr: cute.Pointer, act_ptr: cute.Pointer, acc_ptr: cute.Pointer, y_ptr: cute.Pointer, sh_ptr: cute.Pointer,
        flags_ptr: cute.Pointer, flags_next_ptr: cute.Pointer, push_ptr: cute.Pointer,
        M: Int32, stream: cuda.CUstream,
    ):
        MAXN = self.MAXN
        tiled_mma4 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            Float4E2M1FN, Float4E2M1FN, OperandMajorMode.K, OperandMajorMode.K, Float8E4M3FN, 16,
            tcgen05.CtaGroup.ONE, (128, NBT))
        tiled_mma4_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            Float4E2M1FN, Float4E2M1FN, OperandMajorMode.K, OperandMajorMode.K, Float8E4M3FN, 16,
            tcgen05.CtaGroup.ONE, (128, 128))
        tiled_mma16 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            Float4E2M1FN, Float4E2M1FN, OperandMajorMode.K, OperandMajorMode.K, Float8E4M3FN, 16,
            tcgen05.CtaGroup.ONE, (128, 16))
        opb = tcgen05.MmaF16BF16Op(BFloat16, Float32, (128, MAXN, 16), tcgen05.CtaGroup.ONE,
                                   tcgen05.OperandSource.SMEM, OperandMajorMode.K, OperandMajorMode.K)
        tiled_mmab = cute.make_tiled_mma(opb)

        a4_layout = sm100_utils.make_smem_layout_a(tiled_mma4, self.tiler4, Float4E2M1FN, STAGES)
        b4_layout = sm100_utils.make_smem_layout_b(tiled_mma4, self.tiler4, Float4E2M1FN, STAGES)
        b16_layout = restage(sm100_utils.make_smem_layout_b(tiled_mma16, self.tiler4_16, Float4E2M1FN, STAGES), BYTES_B * 2)
        sfa_layout = bsl.make_smem_layout_sfa(tiled_mma4, self.tiler4, 16, STAGES)
        sfb_layout = bsl.make_smem_layout_sfb(tiled_mma4, self.tiler4, 16, STAGES)
        # the BF16 views of the stage ring must keep the FP4 views' per-stage strides (A 16 KB, B 8 KB): every view
        # addresses stage s at the same bytes, which the stage's full / empty barriers protect
        ab_layout = restage(sm100_utils.make_smem_layout_a(tiled_mmab, self.tilerb, BFloat16, STAGES), BYTES_A // 2)
        bb_layout = restage(sm100_utils.make_smem_layout_b(tiled_mmab, self.tilerb, BFloat16, STAGES), BYTES_B // 2)

        # ---- global tensors (FP4 tensors in elements; scale tensors in the 128x4 block-scaled layout)
        mA1 = cute.make_tensor(a1_ptr, cute.make_layout((2 * INTER, HID, NE), stride=(HID, 1, 2 * INTER * HID)))
        mSFA1 = cute.make_tensor(sfa1_ptr, bsl.tile_atom_to_shape_SF((2 * INTER, HID, NE), 16))
        mA2 = cute.make_tensor(a2_ptr, cute.make_layout((HID, INTER, NE), stride=(INTER, 1, HID * INTER)))
        mSFA2 = cute.make_tensor(sfa2_ptr, bsl.tile_atom_to_shape_SF((HID, INTER, NE), 16))
        mXP = cute.make_tensor(xp_ptr, cute.make_layout((NBT, HID, NSLOT), stride=(HID, 1, NBT * HID)))
        mSFXP = cute.make_tensor(sfxp_ptr, bsl.tile_atom_to_shape_SF((128, HID, NSLOT), 16))
        mAQ = cute.make_tensor(aq_ptr, cute.make_layout((NBT, INTER, NSLOT), stride=(INTER, 1, NBT * INTER)))
        mAQSF = cute.make_tensor(aqsf_ptr, bsl.tile_atom_to_shape_SF((128, INTER, NSLOT), 16))
        mRW = cute.make_tensor(rw_ptr, cute.make_layout((NE, HID, 1), stride=(HID, 1, NE * HID)))
        mWGU = cute.make_tensor(wgu_ptr, cute.make_layout((2 * INTER, HID, 1), stride=(HID, 1, 2 * INTER * HID)))
        mWD = cute.make_tensor(wd_ptr, cute.make_layout((HID, INTER, 1), stride=(INTER, 1, HID * INTER)))
        mPRE = cute.make_tensor(pre_ptr, cute.make_layout((M, HID, 1), stride=(HID, 1, MMAX * HID)))
        mACT = cute.make_tensor(act_ptr, cute.make_layout((M, INTER, 1), stride=(INTER, 1, MMAX * INTER)))

        op = cpasync.CopyBulkTensorTileG2SOp()
        cl = (1, 1, 1, 1)
        a4_l0 = cute.slice_(a4_layout, (None, None, None, 0))
        b4_l0 = cute.slice_(b4_layout, (None, None, None, 0))
        b16_l0 = cute.slice_(b16_layout, (None, None, None, 0))
        sfa_l0 = cute.slice_(sfa_layout, (None, None, None, 0))
        sfb_l0 = cute.slice_(sfb_layout, (None, None, None, 0))
        ab_l0 = cute.slice_(ab_layout, (None, None, None, 0))
        bb_l0 = cute.slice_(bb_layout, (None, None, None, 0))
        tma_a1, t_a1 = cute.nvgpu.make_tiled_tma_atom_A(op, mA1, a4_l0, self.tiler4, tiled_mma4, cl)
        tma_sfa1, t_sfa1 = cute.nvgpu.make_tiled_tma_atom_A(op, mSFA1, sfa_l0, self.tiler4, tiled_mma4, cl, internal_type=Int16)
        tma_a2, t_a2 = cute.nvgpu.make_tiled_tma_atom_A(op, mA2, a4_l0, self.tiler4, tiled_mma4, cl)
        tma_sfa2, t_sfa2 = cute.nvgpu.make_tiled_tma_atom_A(op, mSFA2, sfa_l0, self.tiler4, tiled_mma4, cl, internal_type=Int16)
        tma_xp, t_xp = cute.nvgpu.make_tiled_tma_atom_B(op, mXP, b4_l0, self.tiler4, tiled_mma4, cl)
        tma_sfxp, t_sfxp = cute.nvgpu.make_tiled_tma_atom_B(op, mSFXP, sfb_l0, self.tiler4_sfb, tiled_mma4_sfb, cl, internal_type=Int16)
        tma_aq, t_aq = cute.nvgpu.make_tiled_tma_atom_B(op, mAQ, b4_l0, self.tiler4, tiled_mma4, cl)
        tma_aqsf, t_aqsf = cute.nvgpu.make_tiled_tma_atom_B(op, mAQSF, sfb_l0, self.tiler4_sfb, tiled_mma4_sfb, cl, internal_type=Int16)
        tma_xp16, t_xp16 = cute.nvgpu.make_tiled_tma_atom_B(op, mXP, b16_l0, self.tiler4_16, tiled_mma16, cl)
        tma_aq16, t_aq16 = cute.nvgpu.make_tiled_tma_atom_B(op, mAQ, b16_l0, self.tiler4_16, tiled_mma16, cl)
        tma_rw, t_rw = cute.nvgpu.make_tiled_tma_atom_A(op, mRW, ab_l0, self.tilerb, tiled_mmab, cl)
        tma_wgu, t_wgu = cute.nvgpu.make_tiled_tma_atom_A(op, mWGU, ab_l0, self.tilerb, tiled_mmab, cl)
        tma_wd, t_wd = cute.nvgpu.make_tiled_tma_atom_A(op, mWD, ab_l0, self.tilerb, tiled_mmab, cl)
        tma_pre, t_pre = cute.nvgpu.make_tiled_tma_atom_B(op, mPRE, bb_l0, self.tilerb, tiled_mmab, cl)
        tma_act, t_act = cute.nvgpu.make_tiled_tma_atom_B(op, mACT, bb_l0, self.tilerb, tiled_mmab, cl)

        gPre = cute.make_tensor(pre_ptr, cute.make_layout((MMAX * HID,), stride=(1,)))
        gBias = cute.make_tensor(bias_ptr, cute.make_layout((NE,), stride=(1,)))
        gASI = cute.make_tensor(asi_ptr, cute.make_layout((1,), stride=(1,)))
        gS1 = cute.make_tensor(s1_ptr, cute.make_layout((NE,), stride=(1,)))
        gS1g = cute.make_tensor(s1g_ptr, cute.make_layout((NE,), stride=(1,)))
        gS2 = cute.make_tensor(s2_ptr, cute.make_layout((NE,), stride=(1,)))
        gPart = cute.make_tensor(part_ptr, cute.make_layout((RT_KCH * MMAX * NE,), stride=(1,)))
        gW13b = cute.make_tensor(cute.recast_ptr(a1_ptr, dtype=Int8), cute.make_layout((NE * 2 * INTER * HID // 2,), stride=(1,)))
        gSF13b = cute.make_tensor(cute.recast_ptr(sfa1_ptr, dtype=Int8), cute.make_layout((NE * 2 * INTER * HID // 16,), stride=(1,)))
        gPartNext = cute.make_tensor(part_next_ptr, cute.make_layout((MMAX * NE,), stride=(1,)))
        gRoute = cute.make_tensor(route_ptr, cute.make_layout((MMAX * TOPK,), stride=(1,)))
        if cutlass.const_expr(ROUTE_POLL):
            gRoute = cute.make_tensor(flags_ptr + F_RTW, cute.make_layout((MMAX * TOPK,), stride=(1,)))
        gXPb = cute.make_tensor(cute.recast_ptr(xp_ptr, dtype=Int8),
                                cute.make_layout((XQ_BASE + MMAX * XQ_ROW,), stride=(1,)))
        gSFXPb = cute.make_tensor(cute.recast_ptr(sfxp_ptr, dtype=Int8),
                                  cute.make_layout((SFQ_BASE + MMAX * SFQ_ROW,), stride=(1,)))
        gAQb = cute.make_tensor(cute.recast_ptr(aq_ptr, dtype=Int8), cute.make_layout((NSLOT * NBT * INTER // 2,), stride=(1,)))
        gAQSFb = cute.make_tensor(cute.recast_ptr(aqsf_ptr, dtype=Int8), cute.make_layout((NSLOT * AQSF_SLOT,), stride=(1,)))
        gGup = cute.make_tensor(gup_ptr, cute.make_layout((MMAX * 2 * INTER,), stride=(1,)))
        gAct = cute.make_tensor(act_ptr, cute.make_layout((MMAX * INTER,), stride=(1,)))
        gAcc = cute.make_tensor(acc_ptr, cute.make_layout((MMAX * HID,), stride=(1,)))
        gYb = cute.make_tensor(cute.recast_ptr(y_ptr, dtype=Int8), cute.make_layout((MMAX * TOPK * HID * 2,), stride=(1,)))
        gShb = cute.make_tensor(cute.recast_ptr(sh_ptr, dtype=Int8), cute.make_layout((MMAX * HID * 2,), stride=(1,)))
        gOut = cute.make_tensor(out_ptr, cute.make_layout((MMAX * HID,), stride=(1,)))
        gFlags = cute.make_tensor(flags_ptr, cute.make_layout((N_FLAGS,), stride=(1,)))
        gFlagsNext = cute.make_tensor(flags_next_ptr, cute.make_layout((N_FLAGS,), stride=(1,)))
        if cutlass.const_expr(DEV_EPOCH):
            gFlags = cute.make_tensor(flags_ptr, cute.make_layout((2 * N_FLAGS,), stride=(1,)))      # both sets
            gFlagsNext = cute.make_tensor(flags_next_ptr, cute.make_layout((1024,), stride=(1,)))   # the epoch word (32 replicas)
            gPart = cute.make_tensor(part_ptr, cute.make_layout((RT_KCH * MMAX * NE,), stride=(1,)))
            gPartNext = gPart

        self.kernel(
            tiled_mma4, tiled_mma4_sfb, tiled_mmab, tiled_mma16,
            tma_a1, t_a1, tma_sfa1, t_sfa1, tma_a2, t_a2, tma_sfa2, t_sfa2, tma_xp, t_xp, tma_sfxp, t_sfxp,
            tma_aq, t_aq, tma_aqsf, t_aqsf, tma_rw, t_rw, tma_wgu, t_wgu, tma_wd, t_wd, tma_pre, t_pre, tma_act, t_act,
            tma_xp16, t_xp16, tma_aq16, t_aq16,
            a4_layout, b4_layout, b16_layout, sfa_layout, sfb_layout, ab_layout, bb_layout,
            gPre, gBias, gASI, gS1, gS1g, gS2, gPart, gPartNext, gRoute, gW13b, gSF13b,
            gXPb, gSFXPb, gAQb, gAQSFb, gGup, gAct, gAcc, gYb, gShb, gOut, gFlags, gFlagsNext,
            cute.make_tensor(push_ptr, cute.make_layout((8,), stride=(1,))), M,
        ).launch(grid=[self.num_sms, 1, 1], block=[self.threads, 1, 1], stream=stream, min_blocks_per_mp=1, use_pdl=PDL)

    # ------------------------------------------------------------------ device
    @cute.kernel
    def kernel(
        self,
        tiled_mma4: cute.TiledMma, tiled_mma4_sfb: cute.TiledMma, tiled_mmab: cute.TiledMma, tiled_mma16: cute.TiledMma,
        tma_a1: cute.CopyAtom, t_a1: cute.Tensor, tma_sfa1: cute.CopyAtom, t_sfa1: cute.Tensor,
        tma_a2: cute.CopyAtom, t_a2: cute.Tensor, tma_sfa2: cute.CopyAtom, t_sfa2: cute.Tensor,
        tma_xp: cute.CopyAtom, t_xp: cute.Tensor, tma_sfxp: cute.CopyAtom, t_sfxp: cute.Tensor,
        tma_aq: cute.CopyAtom, t_aq: cute.Tensor, tma_aqsf: cute.CopyAtom, t_aqsf: cute.Tensor,
        tma_rw: cute.CopyAtom, t_rw: cute.Tensor, tma_wgu: cute.CopyAtom, t_wgu: cute.Tensor,
        tma_wd: cute.CopyAtom, t_wd: cute.Tensor, tma_pre: cute.CopyAtom, t_pre: cute.Tensor,
        tma_act: cute.CopyAtom, t_act: cute.Tensor,
        tma_xp16: cute.CopyAtom, t_xp16: cute.Tensor, tma_aq16: cute.CopyAtom, t_aq16: cute.Tensor,
        a4_layout: cute.ComposedLayout, b4_layout: cute.ComposedLayout, b16_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout, sfb_layout: cute.Layout,
        ab_layout: cute.ComposedLayout, bb_layout: cute.ComposedLayout,
        gPre: cute.Tensor, gBias: cute.Tensor, gASI: cute.Tensor, gS1: cute.Tensor, gS1g: cute.Tensor, gS2: cute.Tensor,
        gPartAll: cute.Tensor, gPartNext0: cute.Tensor, gRoute0: cute.Tensor, gW13b: cute.Tensor, gSF13b: cute.Tensor,
        gXPb: cute.Tensor, gSFXPb: cute.Tensor, gAQb: cute.Tensor, gAQSFb: cute.Tensor,
        gGup: cute.Tensor, gAct: cute.Tensor, gAcc: cute.Tensor, gYb: cute.Tensor, gShb: cute.Tensor, gOut: cute.Tensor,
        gFlagsAll: cute.Tensor, gEp: cute.Tensor, gPush: cute.Tensor, M: Int32,
    ):
        MAXN = self.MAXN
        KTB = self.KTB
        KB_B16 = KTB // 16                       # BF16 MMAs per stage
        RT_KT = (HID // RT_KCH) // KTB           # BF16 k-tiles per router item
        GU_KT = (HID // KS_GU) // KTB            # ... per shared gate_up item
        SD_KT = INTER // KTB                     # ... per shared down item
        TX_B16 = 128 * KTB * 2 + MAXN * KTB * 2
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        lane = tidx % 32

        # ---------------------------------------------------------------- shared memory
        smem = utils.SmemAllocator()
        full_mbar = smem.allocate_array(Int64, STAGES, byte_alignment=8)
        empty_mbar = smem.allocate_array(Int64, STAGES, byte_alignment=8)
        accf_mbar = smem.allocate_array(Int64, self.nsb, byte_alignment=8)
        acce_mbar = smem.allocate_array(Int64, self.nsb, byte_alignment=8)
        itemf_mbar = smem.allocate_array(Int64, RING, byte_alignment=8)
        iteme_mbar = smem.allocate_array(Int64, RING, byte_alignment=8)
        edone_mbar = smem.allocate_array(Int64, RING, byte_alignment=8)
        table_mbar = smem.allocate_array(Int64, 1, byte_alignment=8)
        rt_mbar = smem.allocate_array(Int64, 1, byte_alignment=8)
        perm_mbar = smem.allocate_array(Int64, 1, byte_alignment=8)        # PERM_FIRST: aux (F_PERM published) -> TMA
        sc_mbar = smem.allocate_array(Int64, 1, byte_alignment=8)
        csr_mbar = smem.allocate_array(Int64, 1, byte_alignment=8)         # CSR_EPI: epilogue csr done -> T helper group          # EARLY_SCATTER: aux (experts routed) -> epilogue
        pf_mbar = smem.allocate_array(Int64, 1, byte_alignment=8)          # ROUTE_PF: aux (token routed) -> epilogue
        s_pfe = smem.allocate_array(Int32, 16, byte_alignment=16)           # ROUTE_PF: [0, 8) experts, [8, 16) new-claim words
        tmem_holding = smem.allocate_array(Int32, 1, byte_alignment=8)
        ring_idx = smem.allocate_array(Int32, RING, byte_alignment=16)
        s_scale = smem.allocate_array(Float32, 3 * NE, byte_alignment=16)    # s1 (up) | s1g (gate) | s2 per expert
        s_rte = smem.allocate_array(Int32, MMAX * TOPK, byte_alignment=16)
        s_mask = smem.allocate_array(Int32, NE * 4 + 4, byte_alignment=16)    # + a dummy word (TB_FAST)
        s_unit = smem.allocate_array(Int32, NUNIT_MAX, byte_alignment=16)
        s_csr = smem.allocate_array(Int32, MMAX * TOPK, byte_alignment=16)
        s_trow = smem.allocate_array(Int32, 2 * 2 * 2 * NBT, byte_alignment=16)  # T_TABLE: 2 groups x 2 tickets x NBT x (row off, w)
        s_cbase = smem.allocate_array(Int32, NE, byte_alignment=16)
        s_scan = smem.allocate_array(Int32, 8, byte_alignment=16)          # TB_MW cross-warp scan totals
        s_tokl = smem.allocate_array(Int32, NBT, byte_alignment=16)        # TB_SPLIT: the TMA warp's current unit's tokens
        s_pre = smem.allocate_array(Int32, NE * 4, byte_alignment=16)       # per (expert, mask word) csr offsets (TB_FAST)
        s_misc = smem.allocate_array(Int32, 16, byte_alignment=16)          # [0] units, [1] act-last flag
        stA = smem.allocate_array(Int8, STAGES * BYTES_A, byte_alignment=1024)
        stB = smem.allocate_array(Int8, STAGES * BYTES_B, byte_alignment=1024)
        stSFA = smem.allocate_array(Int8, STAGES * BYTES_SF, byte_alignment=1024)
        stSFB = smem.allocate_array(Int8, STAGES * BYTES_SF, byte_alignment=1024)

        sA4 = cute.make_tensor(cute.recast_ptr(stA, a4_layout.inner, dtype=Float4E2M1FN), a4_layout.outer)
        sB4 = cute.make_tensor(cute.recast_ptr(stB, b4_layout.inner, dtype=Float4E2M1FN), b4_layout.outer)
        sB16 = cute.make_tensor(cute.recast_ptr(stB, b16_layout.inner, dtype=Float4E2M1FN), b16_layout.outer)
        sSFA = cute.make_tensor(cute.recast_ptr(stSFA, dtype=Float8E4M3FN), sfa_layout)
        sSFB = cute.make_tensor(cute.recast_ptr(stSFB, dtype=Float8E4M3FN), sfb_layout)
        sAb = cute.make_tensor(cute.recast_ptr(stA, ab_layout.inner, dtype=BFloat16), ab_layout.outer)
        sBb = cute.make_tensor(cute.recast_ptr(stB, bb_layout.inner, dtype=BFloat16), bb_layout.outer)

        # ---------------------------------------------------------------- setup
        if warp_idx == 0:
            if lane < STAGES:
                cute.arch.mbarrier_init(full_mbar + lane, 1)
            elif lane < 2 * STAGES:
                cute.arch.mbarrier_init(empty_mbar + (lane - STAGES), 1)
            elif lane < 2 * STAGES + self.nsb:
                cute.arch.mbarrier_init(accf_mbar + (lane - 2 * STAGES), 1)
            elif lane < 2 * STAGES + 2 * self.nsb:
                cute.arch.mbarrier_init(acce_mbar + (lane - 2 * STAGES - self.nsb), EPI_THREADS)
        elif warp_idx == 1:
            if lane < RING:
                cute.arch.mbarrier_init(itemf_mbar + lane, 1)
            elif lane < 2 * RING:
                cute.arch.mbarrier_init(iteme_mbar + (lane - RING), 4 if self.t_help else 3)   # MMA, epilogue warp 0, aux (+ helper warp 7)
            elif lane < 3 * RING:
                cute.arch.mbarrier_init(edone_mbar + (lane - 2 * RING), (2 if self.t_help else 1) * EPI_THREADS)
            elif lane == 3 * RING:
                cute.arch.mbarrier_init(table_mbar, 1)
            elif lane == 3 * RING + 1:
                cute.arch.mbarrier_init(rt_mbar, 1)
            elif lane == 3 * RING + 2:
                cute.arch.mbarrier_init(perm_mbar, 1)
            elif lane == 3 * RING + 3:
                cute.arch.mbarrier_init(sc_mbar, 1)
            elif lane == 3 * RING + 4:
                cute.arch.mbarrier_init(csr_mbar, 1)
            elif lane == 3 * RING + 5:
                cute.arch.mbarrier_init(pf_mbar, 1)
        cute.arch.mbarrier_init_fence()
        for i in cutlass.range_constexpr((NE * 4 + self.threads - 1) // self.threads):
            k = tidx + i * self.threads
            if k < NE * 4:
                s_mask[k] = Int32(0)
        if warp_idx == TMA_WARP:
            for a in (tma_a1, tma_sfa1, tma_a2, tma_sfa2, tma_xp, tma_sfxp, tma_aq, tma_aqsf, tma_rw, tma_wgu, tma_wd,
                      tma_pre, tma_act, tma_xp16, tma_aq16):
                cpasync.prefetch_descriptor(a)
        tmem = utils.TmemAllocator(
            tmem_holding,
            barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=(EPI_THREADS + 32) if TMEM_EARLY else self.threads),
            allocator_warp_id=0,
        )
        cute.arch.sync_threads()
        if cutlass.const_expr(PDL):
            # programmatic dependent launch: the next kernel in the stream may be scheduled now (its CTAs become
            # resident as ours exit, one CTA per SM) and runs its setup while our tail finishes; everything below
            # touches data of the previous kernel (pre, the scratch the previous call of this kernel used), so every
            # thread waits for the previous grid's completion + memory flush first
            if tidx == 0:
                cute.arch.griddepcontrol_launch_dependents()
            if not (PDL_PREA and warp_idx == TMA_WARP):
                cute.arch.griddepcontrol_wait()

        tCrA4 = tiled_mma4.make_fragment_A(sA4)
        tCrB4 = tiled_mma4.make_fragment_B(sB4)
        tCrAb = tiled_mmab.make_fragment_A(sAb)
        tCrBb = tiled_mmab.make_fragment_B(sBb)
        acc4_fake = tiled_mma4.make_fragment_C(tiled_mma4.partition_shape_C((128, NBT)))
        accb_fake = tiled_mmab.make_fragment_C(tiled_mmab.partition_shape_C((128, MAXN)))
        acc16_fake = tiled_mma16.make_fragment_C(tiled_mma16.partition_shape_C((128, 16)))
        pol = make_policy(TMA_POLICY)
        pol_keep = make_policy("evict_last")      # scratch accumulators only (SCRATCH_KEEP)

        # ================================================================ TMA / scheduler warp
        if warp_idx == TMA_WARP:
            tt = {"a1": t_a1, "sfa1": t_sfa1, "a2": t_a2, "sfa2": t_sfa2, "xp": t_xp, "sfxp": t_sfxp, "aq": t_aq,
                  "xp16": t_xp16, "aq16": t_aq16,
                  "aqsf": t_aqsf, "rw": t_rw, "wgu": t_wgu, "wd": t_wd, "pre": t_pre, "act": t_act}
            ta = {"a1": tma_a1, "sfa1": tma_sfa1, "a2": tma_a2, "sfa2": tma_sfa2, "xp": tma_xp, "sfxp": tma_sfxp,
                  "aq": tma_aq, "aqsf": tma_aqsf, "rw": tma_rw, "wgu": tma_wgu, "wd": tma_wd, "pre": tma_pre,
                  "xp16": tma_xp16, "aq16": tma_aq16,
                  "act": tma_act}
            P = tma_parts(self, tt, tiled_mma4, tiled_mma4_sfb, tiled_mmab, tiled_mma16, sA4, sB4, sB16, sSFA, sSFB, sAb,
                          sBb, ta)
            sA1, gA1 = P["a1"]
            sSA1, gSA1 = P["sfa1"]
            sA2, gA2 = P["a2"]
            sSA2, gSA2 = P["sfa2"]
            sXP, gXP = P["xp"]
            sSXP, gSXP = P["sfxp"]
            sAQ, gAQ = P["aq"]
            sXP16, gXP16 = P["xp16"]
            sAQ16, gAQ16 = P["aq16"]
            sSAQ, gSAQ = P["aqsf"]
            sRW, gRW = P["rw"]
            sWGU, gWGU = P["wgu"]
            sWD, gWD = P["wd"]
            sPRE, gPRE = P["pre"]
            sACT, gACT = P["act"]
            if cutlass.const_expr(TMA_RAW):
                dsc_a1 = tma_desc_addr(tma_a1)
                dsc_sfa1 = tma_desc_addr(tma_sfa1)
                dsc_xp = tma_desc_addr(tma_xp)
                dsc_xp16 = tma_desc_addr(tma_xp16)
                dsc_sfxp = tma_desc_addr(tma_sfxp)
                dsc_a2 = tma_desc_addr(tma_a2)
                dsc_sfa2 = tma_desc_addr(tma_sfa2)
                dsc_aq = tma_desc_addr(tma_aq)
                dsc_aq16 = tma_desc_addr(tma_aq16)
                dsc_aqsf = tma_desc_addr(tma_aqsf)
                r_stA = smem_u32(stA)
                r_stB = smem_u32(stB)
                r_stSFA = smem_u32(stSFA)
                r_stSFB = smem_u32(stSFB)
                r_full = smem_u32(full_mbar)
            pre_left = Int32(0)
            if cutlass.const_expr(PDL and PDL_PREA):
                # the first item (item bidx) is RT (bidx < N_RT) or GU (< N_STATIC): its weight k-tiles into stages
                # 0 .. pre_left - 1 now, their activation halves after the wait (the stage barriers expect both)
                if bidx < N_STATIC:
                    is_rt = bidx < N_RT
                    jg = bidx - N_RT
                    n_kt0 = sel_i32(is_rt, Int32(RT_KT), Int32(GU_KT))
                    kk00 = sel_i32(is_rt, (bidx % RT_KCH) * RT_KT, (jg // 4) * GU_KT)
                    pre_left = sel_i32(n_kt0 < STAGES, n_kt0, Int32(STAGES))
                    for kt in cutlass.range(pre_left, unroll=1):
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + kt, TX_B16)
                        if is_rt:
                            cute.copy(tma_rw, gRW[(None, bidx // RT_KCH, None, 0)][(None, kk00 + kt)], sRW[(None, kt)],
                                      tma_bar_ptr=full_mbar + kt, cache_policy=pol)
                        else:
                            cute.copy(tma_wgu, gWGU[(None, jg % 4, None, 0)][(None, kk00 + kt)], sWGU[(None, kt)],
                                      tma_bar_ptr=full_mbar + kt, cache_policy=pol)
            if cutlass.const_expr(not TMEM_EARLY):
                tmem.wait_for_alloc()
            ep_dep = Int32(0)
            if cutlass.const_expr(PDL and PDL_PREA):
                cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(E_LATE):
                    # the activation halves of the stages issued above, before anything waits for the E load; the E
                    # address carries a (zero) dependency on the copy loop, or ptxas hoists the load and its uses above it
                    if bidx < N_STATIC:
                        kk01 = sel_i32(bidx < N_RT, (bidx % RT_KCH) * RT_KT, ((bidx - N_RT) // 4) * GU_KT)
                        for kt in cutlass.range(pre_left, unroll=1):
                            cute.copy(tma_pre, gPRE[(None, 0, None, 0)][(None, kk01 + kt)], sPRE[(None, kt)],
                                      tma_bar_ptr=full_mbar + kt)
                            ep_dep = ep_dep + kt
                        ep_dep = ep_dep >> 16
            gFlags, gFlagsNext, gRoute, gPart, gPartNext = call_sets(gFlagsAll, gPartAll, gEp, lane, ep_dep)
            nu = Int32(0)
            table_known = Boolean(False)
            perm_known = Boolean(False)
            quant_known = Boolean(False)
            act_known = Boolean(False)
            n_item = Int32(0)
            st_s = Int32(0)
            st_ph = Int32(0)
            nxt = Int32(0)
            running = Boolean(True)
            while running:
                idx = Int32(0)
                if n_item == 0:
                    idx = bidx
                else:
                    if cutlass.const_expr(NEXT_AHEAD):
                        idx = cute.arch.shuffle_sync(nxt, 0) + gdim
                    else:
                        if lane == 0:
                            idx = cute.arch.atomic_add(gFlags.iterator + F_NEXT, Int32(1), sem="relaxed", scope="gpu")
                        idx = cute.arch.shuffle_sync(idx, 0) + gdim
                if cutlass.const_expr(NEXT_AHEAD and NEXT_LATE == 0):
                    nxt = atom_add_relaxed_pred(gFlags.iterator + F_NEXT, Int32(1), sel_i32(lane == 0, Int32(1), Int32(0)))
                islot = n_item & (RING - 1)
                iph = (n_item >> 2) & 1
                cute.arch.mbarrier_wait(iteme_mbar + islot, iph ^ 1)
                if lane == 0:
                    ring_idx[islot] = idx
                    cute.arch.mbarrier_arrive(itemf_mbar + islot)
                n_item = n_item + 1
                if idx >= N_STATIC:
                    if not table_known:
                        ikp("table_wait")
                        if cutlass.const_expr(TB_MW):
                            build_table_mw((warp_idx - MMA_WARP) * 32 + lane, lane, M, gRoute, gFlags, s_rte, s_mask, s_unit,
                                           s_csr, s_cbase, s_misc, s_scan, table_mbar, rt_mbar, big_last=self.two_bucket,
                                           big_first=LPT_FIRST, early_sc=self.es, csr_epi=CSR_EPI and TB_SPLIT, maxn=self.MAXN)
                        else:
                            cute.arch.mbarrier_wait(table_mbar, 0)
                        ikq()
                        nu = s_misc[0]
                        table_known = Boolean(True)
                        if cutlass.const_expr(PERM_FIRST and self.hybrid):
                            if bidx < M:
                                cute.arch.mbarrier_wait(perm_mbar, 0)
                kind, j = decode_item(idx, nu, self.n_t_per, self.n_fin)
                if cutlass.const_expr(NEXT_AHEAD and NEXT_LATE > 0):
                    if cutlass.const_expr(CLAIM_KEEP):
                        nxt = atom_add_keep(gFlags.iterator + F_NEXT, Int32(1),
                                            sel_i32((kind != K_G1) & (n_item > 1) & (lane == 0), Int32(1), Int32(0)), nxt)
                    else:
                        if (kind != K_G1) & (n_item > 1):
                            nxt = atom_add_relaxed_pred(gFlags.iterator + F_NEXT, Int32(1), sel_i32(lane == 0, Int32(1), Int32(0)))
                ikp("tma_item", kind)
                if kind == K_EXIT:
                    running = Boolean(False)
                elif kind == K_RT or kind == K_GU or kind == K_SD:
                    # ---- BF16 items: A = weight tile, B = token rows (pre for RT / GU, act for SD)
                    n_kt = Int32(RT_KT)
                    kk0 = Int32(0)
                    if kind == K_RT:
                        kk0 = (j % RT_KCH) * RT_KT
                    elif kind == K_GU:
                        n_kt = Int32(GU_KT)
                        kk0 = (j // 4) * GU_KT
                    else:
                        n_kt = Int32(SD_KT)
                        if not act_known:
                            ikp("tma_flag_wait", 0)
                            wait_flag(gFlags.iterator + F_ACT, Int32(2), lane)
                            ikq()
                            fence_proxy_async_global()
                            act_known = Boolean(True)
                    for kt in cutlass.range(n_kt, unroll=1):
                        kk = kk0 + kt
                        if kt < pre_left:
                            # weight half already in flight (PDL_PREA): only the activation rows (E_LATE: issued too)
                            if cutlass.const_expr(not E_LATE):
                                cute.copy(tma_pre, gPRE[(None, 0, None, 0)][(None, kk)], sPRE[(None, st_s)],
                                          tma_bar_ptr=full_mbar + st_s)
                        else:
                          ikp("tma_empty_wait")
                          cute.arch.mbarrier_wait(empty_mbar + st_s, st_ph ^ 1)
                          ikq()
                          with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + st_s, TX_B16)
                          if kind == K_RT:
                              cute.copy(tma_rw, gRW[(None, j // RT_KCH, None, 0)][(None, kk)], sRW[(None, st_s)],
                                        tma_bar_ptr=full_mbar + st_s, cache_policy=pol)
                              cute.copy(tma_pre, gPRE[(None, 0, None, 0)][(None, kk)], sPRE[(None, st_s)],
                                        tma_bar_ptr=full_mbar + st_s)
                          elif kind == K_GU:
                              cute.copy(tma_wgu, gWGU[(None, j % 4, None, 0)][(None, kk)], sWGU[(None, st_s)],
                                        tma_bar_ptr=full_mbar + st_s, cache_policy=pol)
                              cute.copy(tma_pre, gPRE[(None, 0, None, 0)][(None, kk)], sPRE[(None, st_s)],
                                        tma_bar_ptr=full_mbar + st_s)
                          else:
                              cute.copy(tma_wd, gWD[(None, j, None, 0)][(None, kk)], sWD[(None, st_s)],
                                        tma_bar_ptr=full_mbar + st_s, cache_policy=pol)
                              cute.copy(tma_act, gACT[(None, 0, None, 0)][(None, kk)], sACT[(None, st_s)],
                                        tma_bar_ptr=full_mbar + st_s)
                        st_s = st_s + 1
                        if st_s == STAGES:
                            st_s = Int32(0)
                            st_ph = st_ph ^ 1
                    pre_left = Int32(0)
                elif kind == K_G1:
                    # ---- G1: unit u, W13 tile mt: A = W13 rows of the unit's expert, B = the unit's gathered rows
                    u = j // 4
                    mt = j - u * 4
                    uw = s_unit[u]
                    e = uw & 255
                    slot = e * 2 + ((uw >> 8) & 1)
                    small = Boolean(False)
                    if cutlass.const_expr(B_TRIM):
                        small = ((uw >> 9) & 127) <= 16
                    tx = sel_i32(small, Int32(TX_FP4_16), Int32(TX_FP4))
                    tA = gA1[(None, mt, None, e)]
                    tS = gSA1[(None, mt, None, e)]
                    tB = gXP[(None, 0, None, slot)]
                    tB16 = gXP16[(None, 0, None, slot)]
                    tBS = gSXP[(None, 0, None, slot)]
                    kt0 = Int32(0)
                    use_g = Boolean(self.gather)
                    if cutlass.const_expr(self.hybrid):
                        use_g = ((uw >> 9) & 127) <= HYB_N
                        if cutlass.const_expr(self.es):
                            use_g = (((uw >> 9) & 127) <= HYB_N) & (((uw >> 8) & 1) == 0)
                    if use_g:
                        # B rows / scales gathered from the token-indexed rows, once every token is quantized
                        n = (uw >> 9) & 127
                        off = uw >> 16
                        if not quant_known:
                            ikp("tma_flag_wait", 1)
                            wait_flag(gFlags.iterator + F_QUANT, M, lane)
                            ikq()
                            quant_known = Boolean(True)
                        if cutlass.const_expr(TB_SPLIT):
                            # the unit's tokens (chunk c of the expert's mask bits) -> s_tokl (rows lane, lane + 32)
                            for hh in cutlass.range_constexpr(2):
                                rr = lane + 32 * hh
                                if rr < n:
                                    s_tokl[rr] = mask_select(s_mask, e, ((uw >> 8) & 1) * NBT + rr)
                            cute.arch.sync_warp()
                        NGB = (min(self.gmax, G1_HOIST_N) + 3) // 4   # hoisted row groups (4 rows x 8 lanes of 16 B)
                        NGS = (min(self.gmax, G1_HOIST_N) + 7) // 8   # hoisted scale row groups (8 rows x 4 lanes of 4 B)
                        hoist = Boolean(G1_HOIST) & (n <= G1_HOIST_N)   # units of more tokens: the rolled path
                        boff = []
                        soff = []
                        if cutlass.const_expr(G1_HOIST):
                            for i in cutlass.range_constexpr(NGB):
                                rh = i * 4 + lane // 8
                                tkh = s_csr[off + sel_i32(rh < n, rh, Int32(0))] & 0xFF
                                if cutlass.const_expr(TB_SPLIT):
                                    tkh = s_tokl[sel_i32(rh < n, rh, Int32(0))]
                                boff.append(Int32(XQ_BASE) + tkh * XQ_ROW + (lane % 8) * 16)
                            for i in cutlass.range_constexpr(NGS):
                                rh = i * 8 + lane // 4
                                tkh = s_csr[off + sel_i32(rh < n, rh, Int32(0))] & 0xFF
                                if cutlass.const_expr(TB_SPLIT):
                                    tkh = s_tokl[sel_i32(rh < n, rh, Int32(0))]
                                soff.append(Int32(SFQ_BASE) + tkh * SFQ_ROW + (lane % 4) * 4)
                        ngb = (n + 3) // 4
                        ngs = (n + 7) // 8
                        for kt in cutlass.range(KT1, unroll=1):
                            if cutlass.const_expr(NEXT_AHEAD and NEXT_LATE > 0):
                                if cutlass.const_expr(CLAIM_KEEP):
                                    nxt = atom_add_keep(gFlags.iterator + F_NEXT, Int32(1),
                                                        sel_i32((kt == KT1 - NEXT_LATE) & (lane == 0), Int32(1), Int32(0)), nxt)
                                else:
                                    if kt == KT1 - NEXT_LATE:
                                        nxt = atom_add_relaxed_pred(gFlags.iterator + F_NEXT, Int32(1),
                                                                    sel_i32(lane == 0, Int32(1), Int32(0)))
                            ikp("tma_empty_wait")
                            cute.arch.mbarrier_wait(empty_mbar + st_s, st_ph ^ 1)
                            ikq()
                            bst = stB + st_s * BYTES_B
                            if cutlass.const_expr(G1_HOIST):
                              if hoist:
                                for i in cutlass.range_constexpr(NGB):
                                    if i < ngb:
                                        rh = i * 4 + lane // 8
                                        cp_async_zfill(bst + (rh * 128 + (((lane % 8) ^ (rh & 7)) * 16)),
                                                       gXPb.iterator + (boff[i] + kt * 128), 16,
                                                       sel_i32(rh < n, Int32(16), Int32(0)))
                                sfh = stSFB + st_s * BYTES_SF
                                for i in cutlass.range_constexpr(NGS):
                                    if i < ngs:
                                        rh = i * 8 + lane // 4
                                        cp_async_zfill(sfh + ((lane % 4) * 512 + (rh & 31) * 16 + (rh >> 5) * 4),
                                                       gSFXPb.iterator + (soff[i] + kt * 16), 4,
                                                       sel_i32(rh < n, Int32(4), Int32(0)))
                            for i in cutlass.range(sel_i32(hoist, Int32(0), (n + 3) // 4), unroll=1):
                                r = i * 4 + lane // 8
                                ch = lane % 8
                                okr = r < n
                                if cutlass.const_expr(GATHER_ZFILL):
                                    tk = s_csr[off + sel_i32(okr, r, Int32(0))] & 0xFF
                                    if cutlass.const_expr(TB_SPLIT):
                                        tk = s_tokl[sel_i32(okr, r, Int32(0))]
                                    cp_async_zfill(bst + (r * 128 + ((ch ^ (r & 7)) * 16)),
                                                   gXPb.iterator + (XQ_BASE + tk * XQ_ROW + kt * 128 + ch * 16), 16,
                                                   sel_i32(okr, Int32(16), Int32(0)))
                                else:
                                    tk = s_csr[sel_i32(okr, off + r, Int32(0))] & 0xFF
                                    cp_async_pred(bst + (r * 128 + ((ch ^ (r & 7)) * 16)),
                                                  gXPb.iterator + (XQ_BASE + tk * XQ_ROW + kt * 128 + ch * 16), 16,
                                                  sel_i32(okr, Int32(1), Int32(0)))
                            sfst = stSFB + st_s * BYTES_SF
                            for i in cutlass.range(sel_i32(hoist, Int32(0), (n + 7) // 8), unroll=1):
                                r = i * 8 + lane // 4
                                gq = lane % 4
                                okr = r < n
                                if cutlass.const_expr(GATHER_ZFILL):
                                    tk = s_csr[off + sel_i32(okr, r, Int32(0))] & 0xFF
                                    if cutlass.const_expr(TB_SPLIT):
                                        tk = s_tokl[sel_i32(okr, r, Int32(0))]
                                    cp_async_zfill(sfst + (gq * 512 + (r & 31) * 16 + (r >> 5) * 4),
                                                   gSFXPb.iterator + (SFQ_BASE + tk * SFQ_ROW + kt * 16 + gq * 4), 4,
                                                   sel_i32(okr, Int32(4), Int32(0)))
                                else:
                                    tk = s_csr[sel_i32(okr, off + r, Int32(0))] & 0xFF
                                    cp_async_pred(sfst + (gq * 512 + (r & 31) * 16 + (r >> 5) * 4),
                                                  gSFXPb.iterator + (SFQ_BASE + tk * SFQ_ROW + kt * 16 + gq * 4), 4,
                                                  sel_i32(okr, Int32(1), Int32(0)))
                            cp_async_mbar_arrive(full_mbar + st_s)
                            cute.arch.sync_warp()
                            if cutlass.const_expr(TMA_RAW):
                                tma_g1_stage(r_full + st_s * 8, Int32(TX_FP4_A), r_stA + st_s * BYTES_A, dsc_a1, kt * 256,
                                             mt * 128, e, r_stSFA + st_s * BYTES_SF, dsc_sfa1, mt, Int32(0), r_stB, dsc_xp, slot,
                                             r_stSFB, dsc_sfxp, pol)
                            else:
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + st_s, TX_FP4_A)
                                cute.copy(tma_a1, tA[(None, kt)], sA1[(None, st_s)], tma_bar_ptr=full_mbar + st_s, cache_policy=pol)
                                cute.copy(tma_sfa1, tS[(None, kt)], sSA1[(None, st_s)], tma_bar_ptr=full_mbar + st_s, cache_policy=pol)
                            st_s = st_s + 1
                            if st_s == STAGES:
                                st_s = Int32(0)
                                st_ph = st_ph ^ 1
                        kt0 = Int32(KT1)
                    elif not perm_known:
                        # the W13 stages do not depend on the scatter: a full ring of them is in flight before the
                        # F_PERM wait; their gathered-activation B operands follow once every token is scattered
                        s_first = st_s
                        for kt in cutlass.range(STAGES, unroll=1):
                            ikp("tma_empty_wait")
                            cute.arch.mbarrier_wait(empty_mbar + st_s, st_ph ^ 1)
                            ikq()
                            if cutlass.const_expr(TMA_RAW):
                                tma_g1_stage(r_full + st_s * 8, tx, r_stA + st_s * BYTES_A, dsc_a1, kt * 256, mt * 128, e,
                                             r_stSFA + st_s * BYTES_SF, dsc_sfa1, mt, Int32(0), r_stB, dsc_xp, slot, r_stSFB,
                                             dsc_sfxp, pol)
                            else:
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + st_s, tx)
                                cute.copy(tma_a1, tA[(None, kt)], sA1[(None, st_s)], tma_bar_ptr=full_mbar + st_s, cache_policy=pol)
                                cute.copy(tma_sfa1, tS[(None, kt)], sSA1[(None, st_s)], tma_bar_ptr=full_mbar + st_s, cache_policy=pol)
                            st_s = st_s + 1
                            if st_s == STAGES:
                                st_s = Int32(0)
                                st_ph = st_ph ^ 1
                        ikp("tma_flag_wait", 1)
                        wait_flag(gFlags.iterator + F_PERM, M, lane)
                        ikq()
                        fence_proxy_async_global()
                        perm_known = Boolean(True)
                        for kt in cutlass.range(STAGES, unroll=1):
                            sb = s_first + kt
                            sb = sel_i32(sb >= STAGES, sb - STAGES, sb)
                            if cutlass.const_expr(TMA_RAW):
                                tma_b_only(r_full + sb * 8, Int32(0), Int32(0), r_stB + sb * BYTES_B,
                                           sel_i64(small, dsc_xp16, dsc_xp), kt * 256, slot, r_stSFB + sb * BYTES_SF, dsc_sfxp)
                            else:
                                if small:
                                    cute.copy(tma_xp16, tB16[(None, kt)], sXP16[(None, sb)], tma_bar_ptr=full_mbar + sb)
                                else:
                                    cute.copy(tma_xp, tB[(None, kt)], sXP[(None, sb)], tma_bar_ptr=full_mbar + sb)
                                cute.copy(tma_sfxp, tBS[(None, kt)], sSXP[(None, sb)], tma_bar_ptr=full_mbar + sb)
                        kt0 = Int32(STAGES)
                    for kt in cutlass.range(kt0, KT1, unroll=1):
                        if cutlass.const_expr(NEXT_AHEAD and NEXT_LATE > 0):
                            if cutlass.const_expr(CLAIM_KEEP):
                                nxt = atom_add_keep(gFlags.iterator + F_NEXT, Int32(1),
                                                    sel_i32((kt == KT1 - NEXT_LATE) & (lane == 0), Int32(1), Int32(0)), nxt)
                            else:
                                if kt == KT1 - NEXT_LATE:
                                    nxt = atom_add_relaxed_pred(gFlags.iterator + F_NEXT, Int32(1),
                                                                sel_i32(lane == 0, Int32(1), Int32(0)))
                        ikp("tma_empty_wait")
                        cute.arch.mbarrier_wait(empty_mbar + st_s, st_ph ^ 1)
                        ikq()
                        if cutlass.const_expr(TMA_RAW):
                            tma_g1_stage(r_full + st_s * 8, tx, r_stA + st_s * BYTES_A, dsc_a1, kt * 256, mt * 128, e,
                                         r_stSFA + st_s * BYTES_SF, dsc_sfa1, mt, Int32(1), r_stB + st_s * BYTES_B,
                                         sel_i64(small, dsc_xp16, dsc_xp), slot, r_stSFB + st_s * BYTES_SF, dsc_sfxp, pol)
                        else:
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + st_s, tx)
                            cute.copy(tma_a1, tA[(None, kt)], sA1[(None, st_s)], tma_bar_ptr=full_mbar + st_s, cache_policy=pol)
                            cute.copy(tma_sfa1, tS[(None, kt)], sSA1[(None, st_s)], tma_bar_ptr=full_mbar + st_s, cache_policy=pol)
                            if small:
                                cute.copy(tma_xp16, tB16[(None, kt)], sXP16[(None, st_s)], tma_bar_ptr=full_mbar + st_s)
                            else:
                                cute.copy(tma_xp, tB[(None, kt)], sXP[(None, st_s)], tma_bar_ptr=full_mbar + st_s)
                            cute.copy(tma_sfxp, tBS[(None, kt)], sSXP[(None, st_s)], tma_bar_ptr=full_mbar + st_s)
                        st_s = st_s + 1
                        if st_s == STAGES:
                            st_s = Int32(0)
                            st_ph = st_ph ^ 1
                elif kind == K_T:
                    # ---- G2 ticket: unit u, W2 row block rb: 4 stages of W2 rows (+ scales); the unit's GEMM2 operand
                    #      (B + SFB, shared by the 4 tiles) lands in the first stage once its 4 G1 tiles are published
                    u = j // self.n_t_per
                    rb = ticket_rb(j, u, self.n_t_per)
                    uw = s_unit[u]
                    e = uw & 255
                    slot = e * 2 + ((uw >> 8) & 1)
                    small = Boolean(False)
                    if cutlass.const_expr(B_TRIM):
                        small = ((uw >> 9) & 127) <= 16
                    tx0 = sel_i32(small, Int32(TX_FP4_16), Int32(TX_FP4))
                    if cutlass.const_expr(ABL_T_NOB):
                        tx0 = Int32(TX_FP4_A)
                    s0 = st_s
                    d1 = Int32(4)
                    if cutlass.const_expr(T_B_FIRST and not (ABL_T_NODONE1 or ABL_NO_G1)):
                        d1 = ld_relaxed_i32(gFlags.iterator + (F_DONE1 + u))
                    for i in cutlass.range(self.t_tiles, unroll=TMA_T_UNROLL):
                        ikp("tma_empty_wait")
                        cute.arch.mbarrier_wait(empty_mbar + st_s, st_ph ^ 1)
                        ikq()
                        if cutlass.const_expr(T_B_FIRST):
                            if i == 0:
                                # the unit's GEMM2 operand, once its 4 G1 tiles are published (acquire pattern: the
                                # relaxed read above or the poll, then fence.acquire), before the W2 tiles
                                if cutlass.const_expr(not (ABL_T_NODONE1 or ABL_NO_G1)):
                                    while d1 < 4:
                                        nanosleep(64)
                                        d1 = ld_relaxed_i32(gFlags.iterator + (F_DONE1 + u))
                                    fence_acquire_gpu()
                                fence_proxy_async_global()
                                if cutlass.const_expr(self.t_bper):
                                    pass                         # (every stage's B + SFB below)
                                elif cutlass.const_expr(TMA_RAW and not ABL_T_NOB):
                                    tma_b_only(r_full + s0 * 8, Int32(1), tx0, r_stB + s0 * BYTES_B,
                                               sel_i64(small, dsc_aq16, dsc_aq), Int32(0), slot, r_stSFB + s0 * BYTES_SF, dsc_aqsf)
                                else:
                                  with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + st_s, tx0)
                                if cutlass.const_expr(not ABL_T_NOB and not TMA_RAW):
                                    if small:
                                        cute.copy(tma_aq16, gAQ16[(None, 0, None, slot)][(None, 0)], sAQ16[(None, s0)],
                                                  tma_bar_ptr=full_mbar + s0)
                                    else:
                                        cute.copy(tma_aq, gAQ[(None, 0, None, slot)][(None, 0)], sAQ[(None, s0)],
                                                  tma_bar_ptr=full_mbar + s0)
                                    cute.copy(tma_aqsf, gSAQ[(None, 0, None, slot)][(None, 0)], sSAQ[(None, s0)],
                                              tma_bar_ptr=full_mbar + s0)
                            if cutlass.const_expr(self.t_bper):
                                tma_b_only(r_full + st_s * 8, Int32(1), tx0, r_stB + st_s * BYTES_B,
                                           sel_i64(small, dsc_aq16, dsc_aq), Int32(0), slot, r_stSFB + st_s * BYTES_SF,
                                           dsc_aqsf)
                                tma_w2_stage(r_full + st_s * 8, Int32(0),
                                             r_stA + st_s * BYTES_A, dsc_a2, (rb * self.t_tiles + i) * 128, e,
                                             r_stSFA + st_s * BYTES_SF, dsc_sfa2, rb * self.t_tiles + i, pol)
                            elif cutlass.const_expr(TMA_RAW):
                                # (i == 0: the stage's arrive + expect_tx covered B + SFB + this tile above)
                                tma_w2_stage(r_full + st_s * 8, sel_i32(i == 0, Int32(0), Int32(1)),
                                             r_stA + st_s * BYTES_A, dsc_a2, (rb * self.t_tiles + i) * 128, e,
                                             r_stSFA + st_s * BYTES_SF, dsc_sfa2, rb * self.t_tiles + i, pol)
                            else:
                                if i != 0:
                                    with cute.arch.elect_one():
                                        cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + st_s, Int32(TX_FP4_A))
                                cute.copy(tma_a2, gA2[(None, rb * self.t_tiles + i, None, e)][(None, 0)], sA2[(None, st_s)],
                                          tma_bar_ptr=full_mbar + st_s, cache_policy=pol)
                                cute.copy(tma_sfa2, gSA2[(None, rb * self.t_tiles + i, None, e)][(None, 0)], sSA2[(None, st_s)],
                                          tma_bar_ptr=full_mbar + st_s, cache_policy=pol)
                        elif cutlass.const_expr(ABL_T_NOW2):
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + st_s,
                                                                        sel_i32(i == 0, tx0 - Int32(TX_FP4_A), Int32(0)))
                        else:
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + st_s, sel_i32(i == 0, tx0, Int32(TX_FP4_A)))
                            cute.copy(tma_a2, gA2[(None, rb * self.t_tiles + i, None, e)][(None, 0)], sA2[(None, st_s)],
                                      tma_bar_ptr=full_mbar + st_s, cache_policy=pol)
                            cute.copy(tma_sfa2, gSA2[(None, rb * self.t_tiles + i, None, e)][(None, 0)], sSA2[(None, st_s)],
                                      tma_bar_ptr=full_mbar + st_s, cache_policy=pol)
                        st_s = st_s + 1
                        if st_s == STAGES:
                            st_s = Int32(0)
                            st_ph = st_ph ^ 1
                    if cutlass.const_expr(not T_B_FIRST):
                      ikp("tma_flag_wait", 2)
                      if cutlass.const_expr(not (ABL_T_NODONE1 or ABL_NO_G1)):
                          wait_flag(gFlags.iterator + (F_DONE1 + u), Int32(4), lane)
                      ikq()
                      fence_proxy_async_global()
                    if cutlass.const_expr(not ABL_T_NOB and not T_B_FIRST):
                        if small:
                            cute.copy(tma_aq16, gAQ16[(None, 0, None, slot)][(None, 0)], sAQ16[(None, s0)], tma_bar_ptr=full_mbar + s0)
                        else:
                            cute.copy(tma_aq, gAQ[(None, 0, None, slot)][(None, 0)], sAQ[(None, s0)], tma_bar_ptr=full_mbar + s0)
                        cute.copy(tma_aqsf, gSAQ[(None, 0, None, slot)][(None, 0)], sSAQ[(None, s0)], tma_bar_ptr=full_mbar + s0)
                ikq()
                if cutlass.const_expr(CLAIM_KEEP):
                    # the first item's claim (deferred from its start: its address needs E)
                    nxt = atom_add_keep(gFlags.iterator + F_NEXT, Int32(1),
                                        sel_i32((n_item == 1) & (kind != K_G1) & (lane == 0), Int32(1), Int32(0)), nxt)
                if n_item == 1:
                    # the first item's claim (deferred from its start: its address needs E) and this warp's E count
                    if cutlass.const_expr(not CLAIM_KEEP):
                        if kind != K_G1:
                            nxt = atom_add_relaxed_pred(gFlags.iterator + F_NEXT, Int32(1), sel_i32(lane == 0, Int32(1), Int32(0)))
                    count_start(gFlags, warp_idx, lane)

        # ================================================================ MMA warp
        if warp_idx == MMA_WARP:
            if cutlass.const_expr(not E_LATE):
                gFlags, gFlagsNext, gRoute, gPart, gPartNext = call_sets(gFlagsAll, gPartAll, gEp, lane)
            tmem.wait_for_alloc()
            if cutlass.const_expr(E_LATE):
                gFlags, gFlagsNext, gRoute, gPart, gPartNext = call_sets(gFlagsAll, gPartAll, gEp, lane)
            acc_base = tmem.retrieve_ptr(Float32)
            sfa_tl = bsl.make_tmem_layout_sfa(tiled_mma4, self.tiler4, 16, cute.slice_(sfa_layout, (None, None, None, 0)))
            sfb_tl = bsl.make_tmem_layout_sfb(tiled_mma4, self.tiler4, 16, cute.slice_(sfb_layout, (None, None, None, 0)))
            tCtSFA = cute.make_tensor(cute.recast_ptr(acc_base + SF_BASE, dtype=Float8E4M3FN), sfa_tl)
            tCtSFB = cute.make_tensor(cute.recast_ptr(acc_base + (SF_BASE + 16), dtype=Float8E4M3FN), sfb_tl)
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

            # UMMA_RAW: descriptor low words (smem address >> 4) of stage 0 and the TMEM base
            ua_lo = smem_u32(stA) >> 4
            ub_lo = smem_u32(stB) >> 4
            usa_lo = smem_u32(stSFA) >> 4
            usb_lo = smem_u32(stSFB) >> 4
            utm = tmem_holding[0]
            u_full = smem_u32(full_mbar)
            u_empty = smem_u32(empty_mbar)
            u_accf = smem_u32(accf_mbar)
            nu = Int32(0)
            table_known = Boolean(False)
            n_item = Int32(0)
            st_s = Int32(0)
            st_ph = Int32(0)
            aslot = Int32(0)
            aph = Int32(0)
            hslot = Int32(0)                # the helper's accumulator ring (self.t_help)
            hph = Int32(0)
            kc4 = Int32(0)                  # FP4 k-tiles issued (scale-factor slot = kc4 % SF_SLOTS)
            running = Boolean(True)
            while running:
                islot = n_item & (RING - 1)
                iph = (n_item >> 2) & 1
                cute.arch.mbarrier_wait(itemf_mbar + islot, iph)
                idx = ring_idx[islot]
                n_item = n_item + 1
                if idx >= N_STATIC:
                    if not table_known:
                        ikp("table_wait")
                        if cutlass.const_expr(TB_MW):
                            build_table_mw((warp_idx - MMA_WARP) * 32 + lane, lane, M, gRoute, gFlags, s_rte, s_mask, s_unit,
                                           s_csr, s_cbase, s_misc, s_scan, table_mbar, rt_mbar, big_last=self.two_bucket,
                                           big_first=LPT_FIRST, early_sc=self.es, csr_epi=CSR_EPI and TB_SPLIT, maxn=self.MAXN)
                        else:
                            cute.arch.mbarrier_wait(table_mbar, 0)
                        ikq()
                        nu = s_misc[0]
                        table_known = Boolean(True)
                kind, j = decode_item(idx, nu, self.n_t_per, self.n_fin)
                ikp("mma_item", kind)
                if kind == K_EXIT:
                    running = Boolean(False)
                elif kind == K_RT or kind == K_GU or kind == K_SD:
                    n_kt = Int32(RT_KT)
                    if kind == K_GU:
                        n_kt = Int32(GU_KT)
                    elif kind == K_SD:
                        n_kt = Int32(SD_KT)
                    ikp("mma_acc_wait")
                    cute.arch.mbarrier_wait(acce_mbar + aslot, aph ^ 1)
                    ikq()
                    accb = cute.make_tensor(acc_base + aslot * ACC_COLS, accb_fake.layout)
                    tiled_mmab.set(tcgen05.Field.ACCUMULATE, False)
                    for kt in cutlass.range(n_kt, unroll=1):
                        ikp("mma_full_wait")
                        cute.arch.mbarrier_wait(full_mbar + st_s, st_ph)
                        ikq()
                        for kb in cutlass.range_constexpr(KB_B16):
                            cute.gemm(tiled_mmab, accb, tCrAb[(None, None, kb, st_s)], tCrBb[(None, None, kb, st_s)], accb)
                            tiled_mmab.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(empty_mbar + st_s)
                        st_s = st_s + 1
                        if st_s == STAGES:
                            st_s = Int32(0)
                            st_ph = st_ph ^ 1
                    with cute.arch.elect_one():
                        tcgen05.commit(accf_mbar + aslot)
                    aslot = aslot + 1
                    if aslot == self.ns0:
                        aslot = Int32(0)
                        aph = aph ^ 1
                elif kind == K_G1:
                    ikp("mma_acc_wait")
                    cute.arch.mbarrier_wait(acce_mbar + aslot, aph ^ 1)
                    ikq()
                    acc4 = cute.make_tensor(acc_base + aslot * ACC_COLS, acc4_fake.layout)
                    tiled_mma4.set(tcgen05.Field.ACCUMULATE, False)
                    for kt in cutlass.range(KT1, unroll=1):
                        ikp("mma_full_wait")
                        cute.arch.mbarrier_wait(full_mbar + st_s, st_ph)
                        ikq()
                        if cutlass.const_expr(self.xq):
                            fence_proxy_async_shared()       # the B rows / scales may come from cp.async (generic proxy)
                        q = kc4 & (SF_SLOTS - 1)
                        if cutlass.const_expr(UMMA_RAW):
                            umma_g1_stage(utm + aslot * ACC_COLS, ua_lo + st_s * (BYTES_A // 16), ub_lo + st_s * (BYTES_B // 16),
                                          usa_lo + st_s * (BYTES_SF // 16), usb_lo + st_s * (BYTES_SF // 16),
                                          utm + (SF_BASE + 32 * q), utm + (SF_BASE + 32 * q + 16), kt, u_empty + st_s * 8)
                        else:
                            sc = (None, None, None, None, st_s)
                            cute.copy(tc_s2t_a, tCsSFA_s2t[sc], sf_slot(tCtSFA_s2t, q))
                            cute.copy(tc_s2t_b, tCsSFB_s2t[sc], sf_slot(tCtSFB_s2t, q))
                            tSA = cute.make_tensor(cute.recast_ptr(acc_base + (SF_BASE + 32 * q), dtype=Float8E4M3FN), sfa_tl)
                            tSB = cute.make_tensor(cute.recast_ptr(acc_base + (SF_BASE + 32 * q + 16), dtype=Float8E4M3FN), sfb_tl)
                            for kb in cutlass.range_constexpr(4):
                                tiled_mma4.set(tcgen05.Field.SFA, tSA[(None, None, kb)].iterator)
                                tiled_mma4.set(tcgen05.Field.SFB, tSB[(None, None, kb)].iterator)
                                cute.gemm(tiled_mma4, acc4, tCrA4[(None, None, kb, st_s)], tCrB4[(None, None, kb, st_s)], acc4)
                                tiled_mma4.set(tcgen05.Field.ACCUMULATE, True)
                            with cute.arch.elect_one():
                                tcgen05.commit(empty_mbar + st_s)
                        kc4 = kc4 + 1
                        st_s = st_s + 1
                        if st_s == STAGES:
                            st_s = Int32(0)
                            st_ph = st_ph ^ 1
                    with cute.arch.elect_one():
                        tcgen05.commit(accf_mbar + aslot)
                    aslot = aslot + 1
                    if aslot == self.ns0:
                        aslot = Int32(0)
                        aph = aph ^ 1
                elif kind == K_T:
                    s0 = st_s
                    q0 = kc4 & (SF_SLOTS - 1)
                    tSB0 = cute.make_tensor(cute.recast_ptr(acc_base + (SF_BASE + 32 * q0 + 16), dtype=Float8E4M3FN), sfb_tl)
                    for i in cutlass.range(self.t_tiles, unroll=MMA_T_UNROLL):
                        # tile i's accumulator: group 0's ring, or (self.t_help, odd tiles) the helper's
                        hel = Boolean(False)
                        if cutlass.const_expr(self.t_help):
                            hel = (i % 2) == 1
                        bslot = sel_i32(hel, Int32(self.ns0) + hslot, aslot)
                        bph = sel_i32(hel, hph, aph)
                        acol = sel_i32(hel, Int32(HELP_COL0) + hslot * HELP_COLS, aslot * ACC_COLS)
                        ikp("mma_acc_wait")
                        cute.arch.mbarrier_wait(acce_mbar + bslot, bph ^ 1)
                        ikq()
                        acc4 = cute.make_tensor(acc_base + acol, acc4_fake.layout)
                        tiled_mma4.set(tcgen05.Field.ACCUMULATE, False)
                        ikp("mma_full_wait")
                        cute.arch.mbarrier_wait(full_mbar + st_s, st_ph)
                        ikq()
                        q = kc4 & (SF_SLOTS - 1)
                        if cutlass.const_expr(self.t_bper):
                            umma_t_tile_bper(utm + acol, ua_lo + st_s * (BYTES_A // 16), ub_lo + st_s * (BYTES_B // 16),
                                             usa_lo + st_s * (BYTES_SF // 16), usb_lo + st_s * (BYTES_SF // 16),
                                             utm + (SF_BASE + 32 * q), utm + (SF_BASE + 32 * q + 16),
                                             u_empty + st_s * 8, u_accf + bslot * 8)
                        elif cutlass.const_expr(UMMA_RAW):
                            umma_t_tile(utm + acol, ua_lo + st_s * (BYTES_A // 16), ub_lo + s0 * (BYTES_B // 16),
                                        usa_lo + st_s * (BYTES_SF // 16), usb_lo + s0 * (BYTES_SF // 16),
                                        utm + (SF_BASE + 32 * q), utm + (SF_BASE + 32 * q0 + 16), sel_i32(i == 0, Int32(1), Int32(0)),
                                        u_empty + st_s * 8, u_accf + bslot * 8)
                        else:
                            cute.copy(tc_s2t_a, tCsSFA_s2t[(None, None, None, None, st_s)], sf_slot(tCtSFA_s2t, q))
                            if i == 0:
                                cute.copy(tc_s2t_b, tCsSFB_s2t[(None, None, None, None, s0)], sf_slot(tCtSFB_s2t, q0))
                            tSA = cute.make_tensor(cute.recast_ptr(acc_base + (SF_BASE + 32 * q), dtype=Float8E4M3FN), sfa_tl)
                            for kb in cutlass.range_constexpr(4):
                                tiled_mma4.set(tcgen05.Field.SFA, tSA[(None, None, kb)].iterator)
                                tiled_mma4.set(tcgen05.Field.SFB, tSB0[(None, None, kb)].iterator)
                                cute.gemm(tiled_mma4, acc4, tCrA4[(None, None, kb, st_s)], tCrB4[(None, None, kb, s0)], acc4)
                                tiled_mma4.set(tcgen05.Field.ACCUMULATE, True)
                            if i > 0:
                                with cute.arch.elect_one():
                                    tcgen05.commit(empty_mbar + st_s)
                            with cute.arch.elect_one():
                                tcgen05.commit(accf_mbar + bslot)
                        if hel:
                            hslot = hslot + 1
                            if hslot == self.ns1:
                                hslot = Int32(0)
                                hph = hph ^ 1
                        else:
                            aslot = aslot + 1
                            if aslot == self.ns0:
                                aslot = Int32(0)
                                aph = aph ^ 1
                        kc4 = kc4 + 1
                        st_s = st_s + 1
                        if st_s == STAGES:
                            st_s = Int32(0)
                            st_ph = st_ph ^ 1
                    if cutlass.const_expr(not self.t_bper):
                        with cute.arch.elect_one():
                            tcgen05.commit(empty_mbar + s0)          # the B operand of all 4 tiles lives in stage s0
                ikq()
                if running:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(iteme_mbar + islot)
                if n_item == 1:
                    count_start(gFlags, warp_idx, lane)

        # ================================================================ aux warp
        if warp_idx == AUX_WARP:
            if cutlass.const_expr(not E_LATE):
                gFlags, gFlagsNext, gRoute, gPart, gPartNext = call_sets(gFlagsAll, gPartAll, gEp, lane)
            if cutlass.const_expr(not TMEM_EARLY):
                tmem.wait_for_alloc()
            aux_par = Int32(0)
            if cutlass.const_expr(E_LATE):
                gFlags, gFlagsNext, gRoute, gPart, gPartNext, aux_par = call_sets_par(gFlagsAll, gPartAll, gEp, lane)
            if bidx < M:
                # ---- (a) quantize token row bidx: lane l holds 16-blocks 4 g .. 4 g + 3 of groups g = l + 32 i
                ikp("aux_quant")
                act_scale_inv = gASI[0]
                qd = []
                qs = []
                for i in cutlass.range_constexpr(3):
                    g = lane + 32 * i
                    ws = []
                    for v in cutlass.range_constexpr(8):
                        if cutlass.const_expr(ABL_QUANT_NOLOAD):
                            ws.append((Uint32(lane), Uint32(v), Uint32(i), Uint32(bidx)))
                        else:
                            ws.append(ld_v4_u32(gPre.iterator + (bidx * HID + g * 64 + v * 8)))
                    sfw = Uint32(0)
                    for b in cutlass.range_constexpr(4):
                        qword, sfb = quant16(ws[2 * b] + ws[2 * b + 1], act_scale_inv)
                        qd.append(qword)
                        sfw = sfw | (sfb << (8 * b))
                    qs.append(sfw)
                ikq()
                if cutlass.const_expr(self.xq):
                    # token-indexed quantized row (3 KB) and its row-major scales (384 B) for the G1 gathers
                    for i in cutlass.range_constexpr(3):
                        g = lane + 32 * i
                        xqp = gXPb.iterator + (XQ_BASE + bidx * XQ_ROW + g * 32)
                        st_v4_u32(cute.recast_ptr(xqp, dtype=Uint32),
                                  (qd[4 * i] & Uint64(0xFFFFFFFF)).to(Uint32), (qd[4 * i] >> 32).to(Uint32),
                                  (qd[4 * i + 1] & Uint64(0xFFFFFFFF)).to(Uint32), (qd[4 * i + 1] >> 32).to(Uint32))
                        st_v4_u32(cute.recast_ptr(xqp + 16, dtype=Uint32),
                                  (qd[4 * i + 2] & Uint64(0xFFFFFFFF)).to(Uint32), (qd[4 * i + 2] >> 32).to(Uint32),
                                  (qd[4 * i + 3] & Uint64(0xFFFFFFFF)).to(Uint32), (qd[4 * i + 3] >> 32).to(Uint32))
                        st_u32(gSFXPb.iterator + (SFQ_BASE + bidx * SFQ_ROW + g * 4), qs[i])
                        if cutlass.const_expr(self.es):
                            for jq in cutlass.range_constexpr(4):
                                s_pre[g * 8 + 2 * jq] = Int32((qd[4 * i + jq] & Uint64(0xFFFFFFFF)).to(Uint32))
                                s_pre[g * 8 + 2 * jq + 1] = Int32((qd[4 * i + jq] >> 32).to(Uint32))
                            s_pre[768 + g] = Int32(qs[i])
                    cute.arch.sync_warp()
                    if lane == 0:
                        red_release_add_i32(gFlags.iterator + F_QUANT, Int32(1))
                if cutlass.const_expr(ZERO_EARLY):
                    # this token's hidden accumulator row (24 KB) -> zero; published with the route (F_ROUTED release)
                    gza = cute.recast_ptr(gAcc.iterator, dtype=Uint32)
                    for i in cutlass.range_constexpr(HID // 128):
                        zero_keep(gza + (bidx * HID + i * 128 + lane * 4), pol_keep)
                # ---- (b) route token bidx once every router item has landed its partial logits
                ikp("aux_route")
                bw0 = ld_v4_u32(gBias.iterator + lane * 8)
                bw1 = ld_v4_u32(gBias.iterator + (lane * 8 + 4))
                wait_flag(gFlags.iterator + F_ROUTER, Int32(N_RT), lane)
                xs = [Float32(0.0)] * 8
                if cutlass.const_expr(ROUTER_PARTIAL):
                    for b in cutlass.range_constexpr(RT_KCH // RT_LB):
                        pl = []
                        for cc in cutlass.range_constexpr(RT_LB):
                            pp = gPart.iterator + (((b * RT_LB + cc) * MMAX + bidx) * NE + lane * 8)
                            pl.append(ld_v4_f32_cg(pp) + ld_v4_f32_cg(pp + 4))
                        for cc in cutlass.range_constexpr(RT_LB):
                            for v in cutlass.range_constexpr(8):
                                xs[v] = xs[v] + pl[cc][v]
                else:
                    xs = ld_v4_f32_cg(gPart.iterator + (bidx * NE + lane * 8)) + \
                        ld_v4_f32_cg(gPart.iterator + (bidx * NE + lane * 8 + 4))
                bws = bw0 + bw1
                sigs = []
                scs = []
                for v in cutlass.range_constexpr(8):
                    sg = rcp_ftz(Float32(1.0) + exp2_approx_ftz(-xs[v] * Float32(1.4426950408889634)))
                    sigs.append(sg)
                    scs.append(sg + bits_f32(bws[v]))
                ee, wv = top8_redux(lane, scs, sigs)
                if lane < TOPK:
                    if cutlass.const_expr(ROUTE_POLL):
                        st_relaxed_u32(gRoute.iterator + (bidx * TOPK + lane),
                                       Uint32(ee) | Uint32(0x100) | (f32_to_bf16_bits(wv) << 16))
                    else:
                        st_u32(gRoute.iterator + (bidx * TOPK + lane), Uint32(ee) | (f32_to_bf16_bits(wv) << 16))
                cute.arch.sync_warp()
                if cutlass.const_expr(self.route_pf > 0):
                    if lane < TOPK:
                        s_pfe[lane] = ee
                    if cutlass.const_expr(ROUTE_PF_HELP and self.t_help):
                        if lane == 0:
                            s_misc[3] = aux_par
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(pf_mbar)
                if cutlass.const_expr(self.es):
                    if bidx < N_RT:
                        # the RT CTA's epilogue warps (idle until the table) take the atomics + scatter + release
                        if lane < TOPK:
                            s_misc[8 + lane] = ee
                        cute.arch.sync_warp()
                        if lane == 0:
                            cute.arch.mbarrier_arrive(sc_mbar)
                    else:
                        rowk = atom_add_relaxed_pred(gFlags.iterator + (F_ECNT + sel_i32(lane < TOPK, ee, Int32(0))), Int32(1),
                                                     sel_i32(lane < TOPK, Int32(1), Int32(0)))
                        if lane < TOPK:
                            st_relaxed_u32(gFlags.iterator + (F_RROW + bidx * TOPK + lane), Uint32(rowk) | Uint32(0x100))
                            s_misc[8 + lane] = ee | (rowk << 8)
                        cute.arch.sync_warp()
                        scatter_row(lane, 32, s_pre, s_misc, gXPb, gSFXPb)
                        cute.arch.sync_warp()
                        if lane == 0:
                            red_release_add_i32(gFlags.iterator + F_PERM, Int32(1))
                            if cutlass.const_expr(PERM_FIRST):
                                cute.arch.mbarrier_arrive(perm_mbar)
                        cute.arch.sync_warp()
                if lane == 0:
                    if cutlass.const_expr(not ROUTE_POLL):
                        red_release_add_i32(gFlags.iterator + F_ROUTED, Int32(1))
                if cutlass.const_expr(W13_PF):
                    # claim the token's experts; the first claimant prefetches the expert's W13 head
                    eg = sel_i32(lane < TOPK, ee, Int32(0))
                    bit = Int32(1) << (eg & 31)
                    old = atom_or_pred(gFlags.iterator + (F_CLAIM + (eg >> 5)), bit, sel_i32(lane < TOPK, Int32(1), Int32(0)))
                    mine = sel_i32((lane < TOPK) & ((old & bit) == 0), Int32(1), Int32(0))
                    for k in cutlass.range(TOPK, unroll=1):
                        do_k = cute.arch.shuffle_sync(mine, k)
                        if do_k != 0:
                            ek = cute.arch.shuffle_sync(eg, k)
                            # lane l: rows l, l + 32, l + 64, l + 96 of each of the 4 tiles (row r of the expert = 128 mt +
                            # 32 i + l), the first W13_PF_KT k-tiles (contiguous W13_PF_KT x 128 B per row)
                            wbase = ek * (2 * INTER * HID // 2)
                            if cutlass.const_expr(W13_PF_LINES):
                                for i in cutlass.range_constexpr(16):
                                    r = i * 32 + lane
                                    for kt in cutlass.range_constexpr(W13_PF_KT):
                                        prefetch_l2(gW13b.iterator + (wbase + r * (HID // 2) + kt * 128))
                            else:
                                for i in cutlass.range_constexpr(16):
                                    r = i * 32 + lane
                                    bulk_prefetch_l2_pred(gW13b.iterator + (wbase + r * (HID // 2)), W13_PF_KT * 128, Int32(1))
                            # scales of those k-tiles: tile mt's k-tiles 0 .. W13_PF_KT - 1 = W13_PF_KT x 2 KB contiguous
                            sbase = ek * (2 * INTER * HID // 16)
                            bulk_prefetch_l2_pred(gSF13b.iterator + (sbase + (lane % 4) * (128 * HID // 16)), W13_PF_KT * 2048,
                                                  sel_i32(lane < 4, Int32(1), Int32(0)))
                ikq()
                ikp("aux_table")
                if cutlass.const_expr(TB_MW):
                    build_table_mw((warp_idx - MMA_WARP) * 32 + lane, lane, M, gRoute, gFlags, s_rte, s_mask, s_unit, s_csr,
                                   s_cbase, s_misc, s_scan, table_mbar, rt_mbar, big_last=self.two_bucket,
                                   big_first=LPT_FIRST, early_sc=self.es, csr_epi=CSR_EPI and TB_SPLIT, maxn=self.MAXN)
                else:
                    build_table(lane, M, gRoute, gFlags, s_rte, s_mask, s_unit, s_csr, s_cbase, s_misc, table_mbar, rt_mbar,
                                s_pre, big_last=self.hybrid)
                ikq()
                # ---- (c) scatter the quantized row into its 8 units (rank of token bidx among the expert's tokens)
                ikp("aux_scatter")
                any_sc = Int32(0)
                for k in cutlass.range(0 if (self.gather or ABL_NO_SCATTER or self.es) else TOPK, unroll=1):
                    ikp("sc_k", k)
                    e = s_rte[bidx * TOPK + k] & 0xFF
                    rank = Int32(0)
                    if cutlass.const_expr(TB_FAST and TB_PRE):
                        rank = csr_pos(s_mask, s_pre, e, bidx) - s_cbase[e]
                    else:
                        rank = popc_below(s_mask, e, bidx)
                    slot = e * 2 + (rank >> 6)
                    r = rank & (NBT - 1)
                    do_sc = Boolean(True)
                    if cutlass.const_expr(self.hybrid):
                        do_sc = expert_count(s_mask, e) > HYB_N          # small units are gathered
                    any_sc = any_sc | sel_i32(do_sc, Int32(1), Int32(0))
                    for i in cutlass.range_constexpr(3):
                        g = lane + 32 * i
                        dp = gXPb.iterator + ((slot * NBT + r) * (HID // 2) + g * 32)
                        if do_sc:
                            if cutlass.const_expr(not ABL_SC_NODATA):
                                st_v4_u32(cute.recast_ptr(dp, dtype=Uint32),
                                          (qd[4 * i] & Uint64(0xFFFFFFFF)).to(Uint32), (qd[4 * i] >> 32).to(Uint32),
                                          (qd[4 * i + 1] & Uint64(0xFFFFFFFF)).to(Uint32), (qd[4 * i + 1] >> 32).to(Uint32))
                                st_v4_u32(cute.recast_ptr(dp + 16, dtype=Uint32),
                                          (qd[4 * i + 2] & Uint64(0xFFFFFFFF)).to(Uint32), (qd[4 * i + 2] >> 32).to(Uint32),
                                          (qd[4 * i + 3] & Uint64(0xFFFFFFFF)).to(Uint32), (qd[4 * i + 3] >> 32).to(Uint32))
                            if cutlass.const_expr(not ABL_SC_NOSF):
                                st_u32(gSFXPb.iterator + (slot * SFX_SLOT + g * 512 + (r & 31) * 16 + (r >> 5) * 4), qs[i])
                    ikq()
                cute.arch.sync_warp()
                ikp("sc_rel")
                if cutlass.const_expr(not self.gather and not self.es):
                    if lane == 0:
                        if cutlass.const_expr(PERM_NEED and self.hybrid):
                            if any_sc != 0:
                                red_release_add_i32(gFlags.iterator + F_PERM, Int32(1))
                            else:
                                red_relaxed_add_i32(gFlags.iterator + F_PERM, Int32(1))
                        else:
                            red_release_add_i32(gFlags.iterator + F_PERM, Int32(1))
                        if cutlass.const_expr(PERM_FIRST and self.hybrid):
                            cute.arch.mbarrier_arrive(perm_mbar)
                cute.arch.sync_warp()
                ikq()
                ikq()
            else:
                ikp("aux_table")
                if cutlass.const_expr(TB_MW):
                    build_table_mw((warp_idx - MMA_WARP) * 32 + lane, lane, M, gRoute, gFlags, s_rte, s_mask, s_unit, s_csr,
                                   s_cbase, s_misc, s_scan, table_mbar, rt_mbar, big_last=self.two_bucket,
                                   big_first=LPT_FIRST, early_sc=self.es, csr_epi=CSR_EPI and TB_SPLIT, maxn=self.MAXN)
                else:
                    build_table(lane, M, gRoute, gFlags, s_rte, s_mask, s_unit, s_csr, s_cbase, s_misc, table_mbar, rt_mbar,
                                s_pre, big_last=self.hybrid)
                ikq()
            count_start(gFlags, warp_idx, lane)
            # ---- resets of the other call's sets: logits (red mode: zero), flags (zero, F_NEXT = grid)
            if cutlass.const_expr(not ROUTER_PARTIAL):
                if bidx < MMAX * NE // 256:
                    gln = cute.recast_ptr(gPartNext.iterator, dtype=Uint32)
                    for i in cutlass.range_constexpr(2):
                        zero_keep(gln + (bidx * 256 + i * 128 + lane * 4), pol_keep)
            if bidx == 0:
                for i in cutlass.range_constexpr(N_FLAGS // 128):
                    st_v4_u32(cute.recast_ptr(gFlagsNext.iterator, dtype=Uint32) + (i * 128 + lane * 4),
                              Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                cute.arch.sync_warp()
            # ---- flag loop: publish what the epilogue warps' stores completed (release after the edone barrier)
            nu = s_misc[0]
            table_known = Boolean(True)
            n_item = Int32(0)
            running = Boolean(True)
            while running:
                islot = n_item & (RING - 1)
                iph = (n_item >> 2) & 1
                cute.arch.mbarrier_wait(itemf_mbar + islot, iph)
                idx = ring_idx[islot]
                n_item = n_item + 1
                if idx >= N_STATIC:
                    if not table_known:
                        ikp("table_wait")
                        cute.arch.mbarrier_wait(table_mbar, 0)
                        ikq()
                        nu = s_misc[0]
                        table_known = Boolean(True)
                kind, j = decode_item(idx, nu, self.n_t_per, self.n_fin)
                if kind == K_EXIT:
                    running = Boolean(False)
                else:
                    cute.arch.mbarrier_wait(edone_mbar + islot, iph)
                    if lane == 0:
                        if kind == K_G1:
                            red_release_add_i32(gFlags.iterator + (F_DONE1 + j // 4), Int32(1))
                        elif kind == K_T:
                            red_release_add_i32(gFlags.iterator + (F_BLK + 32 * ticket_rb(j, j // self.n_t_per, self.n_t_per)), Int32(1))
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(iteme_mbar + islot)
            if cutlass.const_expr(DEV_EPOCH):
                # the call counter advances once every warp of every CTA has read it (7 per CTA)
                if bidx == 0:
                    if lane < 7:
                        spin_wait_geq(gFlags.iterator + (F_START + 32 * lane), gdim)
                    cute.arch.sync_warp()
                    # one read of E (lane 0's, broadcast) before any lane stores: with each lane reading replica 0 itself,
                    # lanes that ran after the first stores (the warp diverges in the spin above) read E + 1 and stored
                    # E + 2 into their replicas -> the next call's CTAs split over both sets and spin forever
                    ep_new = cute.arch.shuffle_sync(ld_epoch(gEp.iterator), 0) + 1
                    st_relaxed_u32(gEp.iterator + lane * 32, Uint32(ep_new))   # all 32 replicas
                    cute.arch.sync_warp()

        # ================================================================ epilogue warps
        if warp_idx < NUM_EPI_WARPS:
            if cutlass.const_expr(E_LATE):
                tmem.allocate(TMEM_COLS)
                tmem.wait_for_alloc()
            gFlags, gFlagsNext, gRoute, gPart, gPartNext = call_sets(gFlagsAll, gPartAll, gEp, lane)
            if cutlass.const_expr(PF_EARLY):
                # one 128-byte line per thread: logits (M x NE fp32) over the RT CTAs, gate_up partials (M x 512 fp32)
                # over the GU CTAs
                if bidx < N_RT:
                    ln = bidx * EPI_THREADS + tidx
                    if ln < M * NE // 32:
                        prefetch_l2(cute.recast_ptr(gPart.iterator + ln * 32, dtype=Int8))
                elif bidx < N_STATIC:
                    ln = (bidx - N_RT) * EPI_THREADS + tidx
                    if ln < M * 2 * INTER // 32:
                        prefetch_l2(cute.recast_ptr(gGup.iterator + ln * 32, dtype=Int8))
            if cutlass.const_expr(not E_LATE):
                tmem.allocate(TMEM_COLS)
                tmem.wait_for_alloc()
            pf_dA = Int64(0)
            pf_dSA = Int64(0)
            if cutlass.const_expr(self.route_pf > 0):
                pf_dA = tma_desc_addr(tma_a1)
                pf_dSA = tma_desc_addr(tma_sfa1)
            acc_base = tmem.retrieve_ptr(Float32)
            acc16 = cute.make_tensor(acc_base, acc16_fake.layout)
            tAcc0 = acc16[((None, None), 0, 0)]
            copy_atom_t2r = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), Float32)
            tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc0)
            thr_t2r = tiled_copy_t2r.get_slice(tidx)
            tTR_src0 = thr_t2r.partition_S(tAcc0)
            cC = cute.make_identity_tensor((128, 16))
            tTR_cC = thr_t2r.partition_D(cC)
            rAcc = cute.make_rmem_tensor(tTR_cC.shape, Float32)
            row = tTR_cC[0][0]                          # this thread's accumulator row (TMEM lane)

            nu = Int32(0)
            table_known = Boolean(False)
            n_item = Int32(0)
            aslot = Int32(0)
            aph = Int32(0)
            running = Boolean(True)
            nq_m = (M + 15) // 16
            t_par = Int32(0)
            while running:
                islot = n_item & (RING - 1)
                iph = (n_item >> 2) & 1
                cute.arch.mbarrier_wait(itemf_mbar + islot, iph)
                idx = ring_idx[islot]
                n_item = n_item + 1
                if idx >= N_STATIC:
                    if not table_known:
                        if cutlass.const_expr(self.route_pf > 0 and not (ROUTE_PF_HELP and self.t_help) and (ROUTE_PF_POS == 0 or not self.es)):
                            if bidx < M:
                                # ROUTE_PF: claim this token's experts; warp w prefetches tile w's head of the new ones
                                cute.arch.mbarrier_wait(pf_mbar, 0)
                                if tidx < TOPK:
                                    epf = s_pfe[tidx]
                                    pbit = Int32(1) << (epf & 31)
                                    pold = atom_or_pred(gFlags.iterator + (F_CLAIM + (epf >> 5)), pbit, Int32(1))
                                    s_pfe[8 + tidx] = epf | sel_i32((pold & pbit) == 0, Int32(0x100), Int32(0))
                                cute.arch.barrier(barrier_id=2, number_of_threads=EPI_THREADS)
                                if lane < TOPK:
                                    wpf = s_pfe[8 + lane]
                                    for kpf in cutlass.range_constexpr(self.route_pf):
                                        tma_w13_head_pf(pf_dA, pf_dSA, Int32(kpf), warp_idx, wpf & 0xFF, wpf & 0x100)
                        if cutlass.const_expr(self.es):
                            if bidx < M and bidx < N_RT:
                                cute.arch.mbarrier_wait(sc_mbar, 0)
                                if tidx < TOPK:
                                    esc = s_misc[8 + tidx]
                                    rsc = atom_add_relaxed_pred(gFlags.iterator + (F_ECNT + esc), Int32(1), Int32(1))
                                    st_relaxed_u32(gFlags.iterator + (F_RROW + bidx * TOPK + tidx), Uint32(rsc) | Uint32(0x100))
                                    s_misc[8 + tidx] = esc | (rsc << 8)
                                cute.arch.barrier(barrier_id=2, number_of_threads=EPI_THREADS)
                                scatter_row(tidx, EPI_THREADS, s_pre, s_misc, gXPb, gSFXPb)
                                cute.arch.barrier(barrier_id=2, number_of_threads=EPI_THREADS)
                                if tidx == 0:
                                    red_release_add_i32(gFlags.iterator + F_PERM, Int32(1))
                                    if cutlass.const_expr(PERM_FIRST):
                                        cute.arch.mbarrier_arrive(perm_mbar)
                        if cutlass.const_expr(self.route_pf > 0 and not (ROUTE_PF_HELP and self.t_help) and (ROUTE_PF_POS == 1 and self.es)):
                            if bidx < M:
                                # ROUTE_PF: claim this token's experts; warp w prefetches tile w's head of the new ones
                                cute.arch.mbarrier_wait(pf_mbar, 0)
                                if tidx < TOPK:
                                    epf = s_pfe[tidx]
                                    pbit = Int32(1) << (epf & 31)
                                    pold = atom_or_pred(gFlags.iterator + (F_CLAIM + (epf >> 5)), pbit, Int32(1))
                                    s_pfe[8 + tidx] = epf | sel_i32((pold & pbit) == 0, Int32(0x100), Int32(0))
                                cute.arch.barrier(barrier_id=2, number_of_threads=EPI_THREADS)
                                if lane < TOPK:
                                    wpf = s_pfe[8 + lane]
                                    for kpf in cutlass.range_constexpr(self.route_pf):
                                        tma_w13_head_pf(pf_dA, pf_dSA, Int32(kpf), warp_idx, wpf & 0xFF, wpf & 0x100)
                        # the per-expert output scales (G1 / T epilogues only): s1 (up) | s1g (gate) | s2
                        for i in cutlass.range_constexpr(2):
                            k = tidx + i * EPI_THREADS
                            s_scale[k] = gS1[k]
                            s_scale[NE + k] = gS1g[k]
                            s_scale[2 * NE + k] = gS2[k]
                        cute.arch.barrier(barrier_id=2, number_of_threads=EPI_THREADS)
                        ikp("table_wait")
                        cute.arch.mbarrier_wait(table_mbar, 0)
                        ikq()
                        if cutlass.const_expr(CSR_EPI and TB_SPLIT):
                            csr_pass_epi(tidx, M, gFlags, s_rte, s_mask, s_csr, s_cbase, self.es)
                            cute.arch.barrier(barrier_id=2, number_of_threads=EPI_THREADS)
                            if cutlass.const_expr(self.t_help):
                                if tidx == 0:
                                    cute.arch.mbarrier_arrive(csr_mbar)
                        nu = s_misc[0]
                        table_known = Boolean(True)
                kind, j = decode_item(idx, nu, self.n_t_per, self.n_fin)
                if kind == K_EXIT:
                    running = Boolean(False)
                elif kind == K_RT:
                    # ---- router: K-chunk partial logits of experts et * 128 + row for every token -> part[kc][t][e]
                    ikp("epi_RT", idx)
                    e = (j // RT_KCH) * 128 + row
                    pbase = e
                    if cutlass.const_expr(ROUTER_PARTIAL):
                        pbase = (j % RT_KCH) * (MMAX * NE) + e
                    ikp("epi_acc_wait")
                    cute.arch.mbarrier_wait(accf_mbar + aslot, aph)
                    ikq()
                    for q in cutlass.range(nq_m, unroll=1):
                        load_chunk(tiled_copy_t2r, tTR_src0, rAcc, aslot, q)
                        if cutlass.const_expr(EARLY_REL):
                            if q == nq_m - 1:
                                cute.arch.mbarrier_arrive(acce_mbar + aslot)
                        for g4 in cutlass.range_constexpr(4):
                            if q * 16 + g4 * 4 < M:                 # warp-uniform: groups of 4 tokens, padding inside adds 0
                                for c4 in cutlass.range_constexpr(4):
                                    c = g4 * 4 + c4
                                    t = q * 16 + c
                                    if cutlass.const_expr(ROUTER_PARTIAL):
                                        st_f32_pred(gPart.iterator + (pbase + t * NE), rAcc[c], sel_i32(t < M, Int32(1), Int32(0)))
                                    else:
                                        if cutlass.const_expr(ABL_RT_NORED):
                                            pass
                                        elif cutlass.const_expr(RED_NOBRANCH):
                                            red_keep(gPart.iterator + (pbase + sel_i32(t < M, t, M - 1) * NE),
                                                     sel_f32(t < M, rAcc[c], Float32(0.0)), None, pol_keep)
                                        else:
                                            red_keep(gPart.iterator + (pbase + t * NE), rAcc[c], sel_i32(t < M, Int32(1), Int32(0)), pol_keep)
                    if cutlass.const_expr(not EARLY_REL):
                        cute.arch.mbarrier_arrive(acce_mbar + aslot)
                    cute.arch.barrier(barrier_id=2, number_of_threads=EPI_THREADS)
                    if tidx == 0:
                        red_release_add_i32(gFlags.iterator + F_ROUTER, Int32(1))
                    ikq()
                elif kind == K_GU:
                    # ---- shared gate_up partial: lane 4 q gathers rows 4 q .. 4 q + 3 -> one red.v4 per token
                    ikp("epi_GU", idx)
                    mt = j % 4
                    ikp("epi_acc_wait")
                    cute.arch.mbarrier_wait(accf_mbar + aslot, aph)
                    ikq()
                    ikp("epi_proc", 1)
                    for q in cutlass.range(nq_m, unroll=1):
                        load_chunk(tiled_copy_t2r, tTR_src0, rAcc, aslot, q)
                        if cutlass.const_expr(EARLY_REL):
                            if q == nq_m - 1:
                                cute.arch.mbarrier_arrive(acce_mbar + aslot)
                        for g4 in cutlass.range_constexpr(4):
                            if q * 16 + g4 * 4 < M:                 # warp-uniform: groups of 4 tokens, padding inside adds 0
                                for c4 in cutlass.range_constexpr(4):
                                    c = g4 * 4 + c4
                                    t = q * 16 + c
                                    if cutlass.const_expr(RED_NOBRANCH):
                                        red_keep(gGup.iterator + (sel_i32(t < M, t, M - 1) * (2 * INTER) + mt * 128 + row),
                                                 sel_f32(t < M, rAcc[c], Float32(0.0)), None, pol_keep)
                                    else:
                                        red_keep(gGup.iterator + (t * (2 * INTER) + mt * 128 + row), rAcc[c],
                                                 sel_i32(t < M, Int32(1), Int32(0)), pol_keep)
                    ikq()
                    if cutlass.const_expr(not EARLY_REL):
                        cute.arch.mbarrier_arrive(acce_mbar + aslot)
                    # column half c = gate tile c + up tile 2 + c: the CTA landing its last partial computes act
                    c = mt % 2
                    cute.arch.barrier(barrier_id=2, number_of_threads=EPI_THREADS)
                    if tidx == 0:
                        old = cute.arch.atomic_add(gFlags.iterator + (F_GUT + 32 * c), Int32(1), sem="acq_rel", scope="gpu")
                        s_misc[1] = sel_i32(old == Int32(2 * KS_GU - 1), Int32(1), Int32(0))
                    cute.arch.barrier(barrier_id=2, number_of_threads=EPI_THREADS)
                    if s_misc[1] != 0:
                        ikp("epi_act")
                        c4 = c * 128 + lane * 4
                        gz = cute.recast_ptr(gGup.iterator, dtype=Uint32)
                        for b in cutlass.range((M + 31) // 32, unroll=1):
                            gl = []
                            ul = []
                            for i in cutlass.range_constexpr(8):
                                t = b * 32 + i * 4 + warp_idx
                                tc = sel_i32(t < M, t, Int32(0))
                                gl.append(ld_v4_f32(gGup.iterator + (tc * (2 * INTER) + c4)))
                                ul.append(ld_v4_f32(gGup.iterator + (tc * (2 * INTER) + INTER + c4)))
                            for i in cutlass.range_constexpr(8):
                                t = b * 32 + i * 4 + warp_idx
                                if t < M:
                                    g = gl[i]
                                    uu = ul[i]
                                    ov = []
                                    for h in cutlass.range_constexpr(2):
                                        g_lo = bf16_bits_to_f32(f32_to_bf16_bits(g[2 * h]))
                                        g_hi = bf16_bits_to_f32(f32_to_bf16_bits(g[2 * h + 1]))
                                        u_lo = bf16_bits_to_f32(f32_to_bf16_bits(uu[2 * h]))
                                        u_hi = bf16_bits_to_f32(f32_to_bf16_bits(uu[2 * h + 1]))
                                        ov.append(pack_bf16x2(silu_f32(g_lo) * u_lo, silu_f32(g_hi) * u_hi))
                                    st_v2_u32(cute.recast_ptr(gAct.iterator + (t * INTER + c4), dtype=Uint32), ov[0], ov[1])
                                    zero_keep(gz + (t * (2 * INTER) + c4), pol_keep)
                                    zero_keep(gz + (t * (2 * INTER) + INTER + c4), pol_keep)
                        cute.arch.barrier(barrier_id=2, number_of_threads=EPI_THREADS)
                        if tidx == 0:
                            red_release_add_i32(gFlags.iterator + F_ACT, Int32(1))
                        ikq()
                    ikq()
                elif kind == K_SD:
                    # ---- shared down tile j: bf16(shared) -> fp32 hidden accumulator (lane 4 q: 4 columns, red.v4)
                    ikp("epi_SD", idx)
                    h = j * 128 + row
                    ikp("epi_acc_wait")
                    cute.arch.mbarrier_wait(accf_mbar + aslot, aph)
                    ikq()
                    for q in cutlass.range(nq_m, unroll=1):
                        load_chunk(tiled_copy_t2r, tTR_src0, rAcc, aslot, q)
                        if cutlass.const_expr(EARLY_REL):
                            if q == nq_m - 1:
                                cute.arch.mbarrier_arrive(acce_mbar + aslot)
                        for g4 in cutlass.range_constexpr(4):
                            if q * 16 + g4 * 4 < M:                 # warp-uniform: groups of 4 tokens, padding inside adds 0
                                for c4 in cutlass.range_constexpr(4):
                                    c = g4 * 4 + c4
                                    t = q * 16 + c
                                    if cutlass.const_expr(COMBINE_STORE):
                                        st_u16_pred(gShb.iterator + (t * HID + h) * 2, f32_to_bf16_bits(rAcc[c]),
                                                    sel_i32(t < M, Int32(1), Int32(0)))
                                    else:
                                        if cutlass.const_expr(RED_NOBRANCH):
                                            red_keep(gAcc.iterator + (sel_i32(t < M, t, M - 1) * HID + h),
                                                     sel_f32(t < M, bf16_bits_to_f32(f32_to_bf16_bits(rAcc[c])), Float32(0.0)), None, pol_keep)
                                        else:
                                            red_keep(gAcc.iterator + (t * HID + h), bf16_bits_to_f32(f32_to_bf16_bits(rAcc[c])),
                                                     sel_i32(t < M, Int32(1), Int32(0)), pol_keep)
                    if cutlass.const_expr(not EARLY_REL):
                        cute.arch.mbarrier_arrive(acce_mbar + aslot)
                    cute.arch.barrier(barrier_id=2, number_of_threads=EPI_THREADS)
                    if tidx == 0:
                        red_release_add_i32(gFlags.iterator + F_SD, Int32(1))
                    ikq()
                elif kind == K_G1:
                    # ---- G1 epilogue: SwiGLU of the unit's tokens (column r = row r of the unit) + dynamic NVFP4
                    #      requant -> 8 code bytes + 1 scale of 16-block kb = mt * 4 + warp of the unit's GEMM2 operand
                    ikp("epi_G1", idx)
                    u = j // 4
                    mt = j - u * 4
                    uw = s_unit[u]
                    e = uw & 255
                    slot = e * 2 + ((uw >> 8) & 1)
                    n = (uw >> 9) & 127
                    s_up = s_scale[e]
                    s_gate = s_scale[NE + e]
                    kb = mt * 4 + warp_idx
                    ikp("epi_acc_wait")
                    cute.arch.mbarrier_wait(accf_mbar + aslot, aph)
                    ikq()
                    ikp("epi_proc", 2)
                    for q in cutlass.range((n + 15) // 16, unroll=1):
                        load_chunk(tiled_copy_t2r, tTR_src0, rAcc, aslot, q)
                        if cutlass.const_expr(EARLY_REL):
                            if q == (n + 15) // 16 - 1:
                                cute.arch.mbarrier_arrive(acce_mbar + aslot)
                        # 4 groups of 4 columns; a group runs only if it holds a token (warp-uniform), its 4 bodies
                        # are branch-free (predicated stores) so the compiler interleaves them
                        if cutlass.const_expr(G1_GROUPS_ROLLED):
                            ngq = (n - q * 16 + 3) // 4
                            for g in cutlass.range(sel_i32(ngq < 4, ngq, Int32(4)), unroll=1):
                                g1_group(rAcc, 0, q * 16 + g * 4, n, s_up, s_gate, lane, slot, kb, mt, warp_idx, gAQb, gAQSFb)
                                # the next group's 4 columns into registers 0..3 (constant indices in the rolled loop)
                                for c in cutlass.range_constexpr(12):
                                    rAcc[c] = rAcc[c + 4]
                        else:
                            # 4 groups of 4 columns; a group runs only if it holds a token (warp-uniform), its 4 bodies
                            # are branch-free (predicated stores) so the compiler interleaves them
                            for g in cutlass.range_constexpr(4):
                                if q * 16 + g * 4 < n:
                                    g1_group(rAcc, g * 4, q * 16 + g * 4, n, s_up, s_gate, lane, slot, kb, mt, warp_idx,
                                             gAQb, gAQSFb)
                    ikq()
                    if cutlass.const_expr(not EARLY_REL):
                        cute.arch.mbarrier_arrive(acce_mbar + aslot)
                    ikq()
                elif kind == K_T:
                    # ---- G2 epilogue: w_k * bf16(acc * s2) of the unit's tokens -> hidden accumulator; lanes l < 8
                    #      gather the 4 consecutive hidden columns of lanes l, l + 8, l + 16, l + 24 (BLK32 row shuffle)
                    ikp("epi_T", idx)
                    u = j // self.n_t_per
                    rb = ticket_rb(j, u, self.n_t_per)
                    uw = s_unit[u]
                    e = uw & 255
                    n = (uw >> 9) & 127
                    off = uw >> 16
                    s2 = s_scale[2 * NE + e]
                    tbase = Int32(0)
                    treg = Int32(0)              # T_REG: 0 the row-table path, 1 one token, 4 two to four tokens (registers)
                    if cutlass.const_expr(self.t_reg == 1):
                        treg = sel_i32(n == 1, Int32(1), Int32(0))
                    elif cutlass.const_expr(self.t_reg > 1):
                        treg = sel_i32(n == 1, Int32(1), sel_i32(n <= self.t_reg, Int32(4), Int32(0)))
                    if cutlass.const_expr(T_TABLE):
                        if treg == 0:
                            # the ticket's row table (buffer t_par): thread r < n4 writes row r (n4 = n padded to 4)
                            tbase = t_par * (2 * NBT)
                            n4 = (n + 3) & ~3
                            if tidx < n4:
                                ent = s_csr[off + sel_i32(tidx < n, tidx, n - 1)]
                                s_trow[tbase + 2 * tidx] = (ent & 0xFF) * HID
                                s_trow[tbase + 2 * tidx + 1] = sel_i32(tidx < n, ent & Int32(-65536), Int32(0))
                            t_par = t_par ^ 1
                            cute.arch.barrier(barrier_id=2, number_of_threads=EPI_THREADS)
                    if cutlass.const_expr(self.t_reg > 0):
                        if treg != 0:
                            # rows 0..3: (element offset of the token's accumulator row, weight bits); padding rows weight 0
                            rr_off = []
                            rr_w = []
                            for c in cutlass.range_constexpr(4):
                                ent = s_csr[off + sel_i32(Int32(c) < n, Int32(c), n - 1)]
                                rr_off.append((ent & 0xFF) * HID)
                                rr_w.append(sel_i32(Int32(c) < n, ent & Int32(-65536), Int32(0)))
                            for i in cutlass.range(self.t_tiles, unroll=T_UNROLL):
                              if (not self.t_help) or (i % 2 == 0):
                                hcol = (rb * self.t_tiles + i) * 128 + (row - lane) + (lane % 8) * 4 + lane // 8
                                cute.arch.mbarrier_wait(accf_mbar + aslot, aph)
                                load_chunk(tiled_copy_t2r, tTR_src0, rAcc, aslot, 0)
                                colp = gAcc.iterator + hcol
                                if treg == 1:
                                    red_add_f32(colp + rr_off[0], bits_f32(Uint32(rr_w[0])) *
                                                bf16_bits_to_f32(f32_to_bf16_bits(rAcc[0] * s2)))
                                else:
                                    for c in cutlass.range_constexpr(4):
                                        red_add_f32(colp + rr_off[c], bits_f32(Uint32(rr_w[c])) *
                                                    bf16_bits_to_f32(f32_to_bf16_bits(rAcc[c] * s2)))
                                cute.arch.mbarrier_arrive(acce_mbar + aslot)
                                aslot = aslot + 1
                                if aslot == self.ns0:
                                    aslot = Int32(0)
                                    aph = aph ^ 1
                    if cutlass.const_expr(PF_ACC):
                        # the ticket's accumulator lines: token r = 8 p + tidx // 16, line tidx % 16 of its 512 columns
                        for p8 in cutlass.range((n + 7) // 8, unroll=1):
                            rr = p8 * 8 + tidx // 16
                            if rr < n:
                                tp = s_csr[off + rr] & 0xFF
                                prefetch_l2(cute.recast_ptr(gAcc.iterator + (tp * HID + rb * self.rowblk + (tidx % 16) * 32), dtype=Int8))
                    for i in cutlass.range(sel_i32(treg == 0, Int32(self.t_tiles), Int32(0)), unroll=T_UNROLL):
                      if (not self.t_help) or (i % 2 == 0):
                        hcol = (rb * self.t_tiles + i) * 128 + (row - lane) + (lane % 8) * 4 + lane // 8
                        ikp("epi_acc_wait")
                        cute.arch.mbarrier_wait(accf_mbar + aslot, aph)
                        ikq()
                        ikp("epi_proc", 4)
                        for q in cutlass.range((n + 15) // 16, unroll=1):
                            ikp("t_ld")
                            load_chunk(tiled_copy_t2r, tTR_src0, rAcc, aslot, q)
                            if cutlass.const_expr(EARLY_REL):
                                if q == (n + 15) // 16 - 1:
                                    cute.arch.mbarrier_arrive(acce_mbar + aslot)
                            ikq()
                            ikp("t_grp")
                            if cutlass.const_expr(T_GROUPS_ROLLED):
                                ngq = (n - q * 16 + 3) // 4
                                for g in cutlass.range(sel_i32(ngq < 4, ngq, Int32(4)), unroll=1):
                                    t_group(rAcc, 0, q * 16 + g * 4, n, off, s2, hcol, s_csr, gAcc, gYb)
                                    for c in cutlass.range_constexpr(12):
                                        rAcc[c] = rAcc[c + 4]
                            else:
                                ents = None
                                if cutlass.const_expr(T_HOIST):
                                    ents = [s_csr[sel_i32(off + q * 16 + c < MMAX * TOPK, off + q * 16 + c, Int32(0))]
                                            for c in range(16)]
                                colp = gAcc.iterator + hcol
                                for g in cutlass.range_constexpr(4):
                                    if q * 16 + g * 4 < n:
                                        if cutlass.const_expr(T_TABLE):
                                            t_group_tab(rAcc, g * 4, q * 16 + g * 4, s2, colp, s_trow, tbase)
                                        elif cutlass.const_expr(T_V4):
                                            t_group_v4(rAcc, g * 4, q * 16 + g * 4, n, off, s2, hcol - (lane % 8) * 4 - lane // 8,
                                                       lane, s_csr, gAcc)
                                        else:
                                            t_group(rAcc, g * 4, q * 16 + g * 4, n, off, s2, hcol, s_csr, gAcc, gYb, ents, pol_keep)
                            ikq()
                        ikq()
                        if cutlass.const_expr(not EARLY_REL):
                            cute.arch.mbarrier_arrive(acce_mbar + aslot)
                        aslot = aslot + 1
                        if aslot == self.ns0:
                            aslot = Int32(0)
                            aph = aph ^ 1
                    ikq()
                elif kind == K_FIN:
                    # ---- finalize: hidden[:, cols] = bf16(acc), acc re-zeroed; 16 threads x 4 columns x tokens
                    ikp("epi_FIN", idx)
                    rb = j // self.fin_split
                    part = j - rb * self.fin_split
                    ikp("epi_fin_wait")
                    if tidx == 0:
                        if cutlass.const_expr(FIN_POLL_ORDER):
                            spin_wait_geq(gFlags.iterator + F_SD, Int32(N_SD))
                            if cutlass.const_expr(not ABL_NO_T):
                                spin_wait_geq_ns(gFlags.iterator + (F_BLK + 32 * rb), nu, FIN_POLL_NS)
                        else:
                            if cutlass.const_expr(not ABL_NO_T):
                                spin_wait_geq(gFlags.iterator + (F_BLK + 32 * rb), nu)
                            spin_wait_geq(gFlags.iterator + F_SD, Int32(N_SD))
                    cute.arch.barrier(barrier_id=2, number_of_threads=EPI_THREADS)
                    ikq()
                    ikp("epi_proc", 5)
                    if cutlass.const_expr(COMBINE_STORE):
                        # 32 columns x M tokens: thread = (8 columns (tidx % 4) * 8, token tidx // 4 + 32 p); two
                        # passes' 9 loads (8 top-k slots + shared, 16 B each) in flight per batch
                        col = rb * self.rowblk + part * 32 + (tidx % 4) * 8
                        for bt in cutlass.range_constexpr(MMAX // 64):
                            if bt * 64 < M:
                                ys = []
                                for h2 in cutlass.range_constexpr(2):
                                    t = bt * 64 + h2 * 32 + tidx // 4
                                    tc = sel_i32(t < M, t, Int32(0))
                                    for k in cutlass.range_constexpr(TOPK):
                                        ys.append(ld_v4_u32(gYb.iterator + ((tc * TOPK + k) * HID + col) * 2))
                                    ys.append(ld_v4_u32(gShb.iterator + (tc * HID + col) * 2))
                                for h2 in cutlass.range_constexpr(2):
                                    t = bt * 64 + h2 * 32 + tidx // 4
                                    tc = sel_i32(t < M, t, Int32(0))
                                    acc8 = [Float32(0.0)] * 8
                                    for k in cutlass.range_constexpr(TOPK):
                                        wk = bits_f32(Uint32(s_rte[tc * TOPK + k]) & Uint32(0xFFFF0000))
                                        yv = ys[h2 * (TOPK + 1) + k]
                                        for i in cutlass.range_constexpr(4):
                                            acc8[2 * i] = acc8[2 * i] + wk * bf16x2_lo(yv[i])
                                            acc8[2 * i + 1] = acc8[2 * i + 1] + wk * bf16x2_hi(yv[i])
                                    sv = ys[h2 * (TOPK + 1) + TOPK]
                                    ov = []
                                    for i in cutlass.range_constexpr(4):
                                        ov.append(pack_bf16x2(acc8[2 * i] + bf16x2_lo(sv[i]), acc8[2 * i + 1] + bf16x2_hi(sv[i])))
                                    st_v4_u32_pred(cute.recast_ptr(gOut.iterator + (tc * HID + col), dtype=Uint32),
                                                   ov[0], ov[1], ov[2], ov[3], sel_i32(t < M, Int32(1), Int32(0)))
                    else:
                        cpt = self.rowblk // self.fin_split        # columns of this part
                        tpr = cpt // 4                             # threads per token row (4 columns each)
                        col = rb * self.rowblk + part * cpt + (tidx % tpr) * 4
                        gz = cute.recast_ptr(gAcc.iterator, dtype=Uint32)
                        av = []
                        # token rows tidx // tpr + (128 / tpr) i, i < MAXN * tpr / 128 (the compile-time bucket >= M)
                        NFI = (MAXN * tpr + 127) // 128
                        for i in cutlass.range_constexpr(NFI):
                            t = tidx // tpr + i * (128 // tpr)
                            tc = sel_i32(t < M, t, Int32(0))
                            av.append(ld_v4_f32(gAcc.iterator + (tc * HID + col)))
                        if cutlass.const_expr(self.push_mc):
                            PSL = cutlass.const_expr(HID)
                            pdst = gPush[0] + Int64(2) * (Int64(self.push_rank * self.push_maxr * HID) + col.to(Int64))
                        elif cutlass.const_expr(self.push_rank >= 0):
                            PSL = cutlass.const_expr(HID // self.push_world)
                            pown = col // Int32(PSL)                  # the column slice's owner rank
                            pdst = gPush[pown] + Int64(2) * (Int64(self.push_rank * self.push_maxr * PSL)
                                                             + (col - pown * Int32(PSL)).to(Int64))
                        for i in cutlass.range_constexpr(NFI):
                            t = tidx // tpr + i * (128 // tpr)
                            if t < M:
                                a0, a1, a2, a3 = av[i]
                                st_v2_u32(cute.recast_ptr(gOut.iterator + (t * HID + col), dtype=Uint32),
                                          pack_bf16x2(a0, a1), pack_bf16x2(a2, a3))
                                if cutlass.const_expr(self.push_mc):
                                    multimem_st_v2_u32_addr(
                                        pdst + Int64(2 * PSL) * t.to(Int64),
                                        sanitize_bf16x2_u32(pack_bf16x2(a0, a1)),
                                        sanitize_bf16x2_u32(pack_bf16x2(a2, a3)))
                                elif cutlass.const_expr(self.push_rank >= 0):
                                    st_v2_u32_relaxed_sys_addr(
                                        pdst + Int64(2 * PSL) * t.to(Int64),
                                        sanitize_bf16x2_u32(pack_bf16x2(a0, a1)),
                                        sanitize_bf16x2_u32(pack_bf16x2(a2, a3)))
                                if cutlass.const_expr(not ZERO_EARLY):
                                    zero_keep(gz + (t * HID + col), pol_keep)
                    ikq()
                    ikq()
                if kind == K_RT or kind == K_GU or kind == K_SD or kind == K_G1:
                    aslot = aslot + 1
                    if aslot == self.ns0:
                        aslot = Int32(0)
                        aph = aph ^ 1
                if running:
                    cute.arch.mbarrier_arrive(edone_mbar + islot)
                    with cute.arch.elect_one():
                        if warp_idx == 0:
                            cute.arch.mbarrier_arrive(iteme_mbar + islot)
                if n_item == 1:
                    count_start(gFlags, warp_idx, lane)
            cute.arch.barrier(barrier_id=2, number_of_threads=EPI_THREADS)
            if cutlass.const_expr(self.t_help):
                cute.arch.barrier(barrier_id=END_BAR, number_of_threads=2 * EPI_THREADS)
            tmem.relinquish_alloc_permit()
            tmem.free(acc_base, TMEM_COLS)

        # ================================================================ T helper group (warps 7 .. 10)
        if cutlass.const_expr(self.t_help):
          if warp_idx >= HELP_WARP0:
            tl = (warp_idx % 4) * 32 + lane            # the group-local thread index of this TMEM lane quadrant
            tmem.wait_for_alloc()
            acc_base_h = tmem.retrieve_ptr(Float32)
            acc16h = cute.make_tensor(acc_base_h, acc16_fake.layout)
            tAcc0h = acc16h[((None, None), 0, 0)]
            copy_atom_t2rh = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), Float32)
            tiled_copy_t2rh = tcgen05.make_tmem_copy(copy_atom_t2rh, tAcc0h)
            thr_t2rh = tiled_copy_t2rh.get_slice(tl)
            tTR_src0h = thr_t2rh.partition_S(tAcc0h)
            cCh = cute.make_identity_tensor((128, 16))
            tTR_cCh = thr_t2rh.partition_D(cCh)
            rAcch = cute.make_rmem_tensor(tTR_cCh.shape, Float32)
            rowh = tTR_cCh[0][0]
            pf_dAh = Int64(0)
            pf_dSAh = Int64(0)
            if cutlass.const_expr(self.route_pf > 0 and ROUTE_PF_HELP):
                pf_dAh = tma_desc_addr(tma_a1)
                pf_dSAh = tma_desc_addr(tma_sfa1)
            nu_h = Int32(0)
            table_known_h = Boolean(False)
            n_item_h = Int32(0)
            aslot_h = Int32(0)
            aph_h = Int32(0)
            t_par_h = Int32(0)
            running_h = Boolean(True)
            while running_h:
                islot = n_item_h & (RING - 1)
                iph = (n_item_h >> 2) & 1
                cute.arch.mbarrier_wait(itemf_mbar + islot, iph)
                idx = ring_idx[islot]
                n_item_h = n_item_h + 1
                if idx >= N_STATIC:
                    if not table_known_h:
                        if cutlass.const_expr(self.route_pf > 0 and ROUTE_PF_HELP):
                            if bidx < M:
                                # ROUTE_PF_HELP: claim this token's experts; helper warp w prefetches tile w's head
                                cute.arch.mbarrier_wait(pf_mbar, 0)
                                gFl_p = cute.make_tensor(gFlagsAll.iterator + s_misc[3] * N_FLAGS,
                                                         cute.make_layout((N_FLAGS,), stride=(1,)))
                                if tl < TOPK:
                                    epf = s_pfe[tl]
                                    pbit = Int32(1) << (epf & 31)
                                    pold = atom_or_pred(gFl_p.iterator + (F_CLAIM + (epf >> 5)), pbit, Int32(1))
                                    s_pfe[8 + tl] = epf | sel_i32((pold & pbit) == 0, Int32(0x100), Int32(0))
                                cute.arch.barrier(barrier_id=HELP_BAR, number_of_threads=EPI_THREADS)
                                if lane < TOPK:
                                    wpf = s_pfe[8 + lane]
                                    for kpf in cutlass.range_constexpr(self.route_pf):
                                        tma_w13_head_pf(pf_dAh, pf_dSAh, Int32(kpf), warp_idx - HELP_WARP0, wpf & 0xFF,
                                                        wpf & 0x100)
                        cute.arch.mbarrier_wait(table_mbar, 0)
                        if cutlass.const_expr(CSR_EPI and TB_SPLIT):
                            cute.arch.mbarrier_wait(csr_mbar, 0)
                        nu_h = s_misc[0]
                        table_known_h = Boolean(True)
                kind, j = decode_item(idx, nu_h, self.n_t_per, self.n_fin)
                if kind == K_EXIT:
                    running_h = Boolean(False)
                elif kind == K_T:
                    # the odd tiles (1, 3) of the ticket (group 0 takes 0, 2)
                    u = j // self.n_t_per
                    rb = ticket_rb(j, u, self.n_t_per)
                    uw = s_unit[u]
                    e = uw & 255
                    n = (uw >> 9) & 127
                    off = uw >> 16
                    s2 = gS2[e]
                    tbase = (2 + t_par_h) * (2 * NBT)
                    n4 = (n + 3) & ~3
                    if tl < n4:
                        ent = s_csr[off + sel_i32(tl < n, tl, n - 1)]
                        s_trow[tbase + 2 * tl] = (ent & 0xFF) * HID
                        s_trow[tbase + 2 * tl + 1] = sel_i32(tl < n, ent & Int32(-65536), Int32(0))
                    t_par_h = t_par_h ^ 1
                    cute.arch.barrier(barrier_id=HELP_BAR, number_of_threads=EPI_THREADS)
                    for i in cutlass.range(self.t_tiles, unroll=T_UNROLL):
                        if i % 2 == 1:
                            hcol = (rb * self.t_tiles + i) * 128 + (rowh - lane) + (lane % 8) * 4 + lane // 8
                            cute.arch.mbarrier_wait(accf_mbar + (self.ns0 + aslot_h), aph_h)
                            for q in cutlass.range((n + 15) // 16, unroll=1):
                                load_chunk_c(tiled_copy_t2rh, tTR_src0h, rAcch, HELP_COL0 + aslot_h * HELP_COLS, q)
                                colp = gAcc.iterator + hcol
                                for g in cutlass.range_constexpr(4):
                                    if q * 16 + g * 4 < n:
                                        t_group_tab(rAcch, g * 4, q * 16 + g * 4, s2, colp, s_trow, tbase)
                            cute.arch.mbarrier_arrive(acce_mbar + (self.ns0 + aslot_h))
                            aslot_h = aslot_h + 1
                            if aslot_h == self.ns1:
                                aslot_h = Int32(0)
                                aph_h = aph_h ^ 1
                if running_h:
                    cute.arch.mbarrier_arrive(edone_mbar + islot)
                    with cute.arch.elect_one():
                        if warp_idx == HELP_WARP0:
                            cute.arch.mbarrier_arrive(iteme_mbar + islot)
            cute.arch.barrier(barrier_id=END_BAR, number_of_threads=2 * EPI_THREADS)


# ----------------------------------------------------------------------------- host side
_STATE: dict = {}


N_RBUF = 2 * N_FLAGS + 2 * MMAX * NE   # what rearm resets: both flag sets + both logit sets (contiguous, one memset)
DEV_EPOCH = True      # the flag / logit set of a call is chosen by a device-side call counter (epoch word E: set E & 1) instead of
F_START = 3840        # DEV_EPOCH: + 32 w: warps w (0..6) of all CTAs that have read E this call (one line per warp index;
                      # counted after each warp's first item, off its startup path)


def _get_state(device):
    key = device.index if device.index is not None else torch.cuda.current_device()
    st = _STATE.get(key)
    if st is None:
        num_sms = torch.cuda.get_device_properties(key).multi_processor_count
        dev = torch.device("cuda", key)
        st = {
            "num_sms": num_sms,
            "xp": torch.zeros(XQ_BASE + MMAX * XQ_ROW, dtype=torch.uint8, device=dev),
            "sfxp": torch.zeros(SFQ_BASE + MMAX * SFQ_ROW, dtype=torch.uint8, device=dev),
            "aq": torch.zeros(NSLOT * NBT * INTER // 2, dtype=torch.uint8, device=dev),
            "aqsf": torch.zeros(NSLOT * AQSF_SLOT, dtype=torch.uint8, device=dev),
            # [flag set 0 | flag set 1 | logits (RT_KCH * MMAX * NE)]: rearm zeroes the first N_RBUF words with one memset
            "rbuf": torch.zeros(2 * N_FLAGS + RT_KCH * MMAX * NE, dtype=torch.int32, device=dev),
            "route": torch.zeros(MMAX * TOPK, dtype=torch.int32, device=dev),
            "gup": torch.zeros(MMAX * 2 * INTER, dtype=torch.float32, device=dev),
            "act": torch.zeros(MMAX * INTER, dtype=torch.bfloat16, device=dev),
            "acc": torch.zeros(MMAX * HID, dtype=torch.float32, device=dev),
            "y": torch.zeros(MMAX * TOPK * HID, dtype=torch.bfloat16, device=dev),
            "shared": torch.zeros(MMAX * HID, dtype=torch.bfloat16, device=dev),

            "parity": 0,
            "compiled": {},
        }
        st["flags"] = st["rbuf"][:2 * N_FLAGS]
        st["ep"] = torch.zeros(1024, dtype=torch.int32, device=dev)         # DEV_EPOCH: the call counter, 32 replicas (never reset)
        st["nopush"] = torch.zeros(8, dtype=torch.int64, device=dev)         # push table placeholder (push off)
        st["part"] = st["rbuf"][2 * N_FLAGS:].view(torch.float32)
        _STATE[key] = st
    return st


def _ptr(dtype, t, align=16):
    return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


@torch.no_grad()
def run(pre, router_w, routing_bias, act_scale_inv, gemm1_weights, gemm1_weights_scale, gemm2_weights,
        gemm2_weights_scale, output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar,
        shared_gate_up_weight, shared_down_weight, out=None, compile_only=False, push=None, **kwargs):
    """push: None, (rank, Int64 [8] scatter-buffer table) -- the finalize also pushes into the two-shot seam -- or
    (rank, Int64 [1] one-shot multicast base, True): it multicasts into the one-shot seam's slot `rank`."""
    dev = pre.device
    st = _get_state(dev)
    M = pre.shape[0]
    assert 1 <= M <= MMAX, M
    if out is None:
        out = torch.empty(M, HID, dtype=torch.bfloat16, device=dev)
    par = st["parity"]
    st["parity"] = 1 - par
    stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    fl = st["flags"]
    args = (
        _ptr(BFloat16, pre), _ptr(BFloat16, router_w), _ptr(Float32, routing_bias), _ptr(Float32, act_scale_inv, 4),
        _ptr(Float4E2M1FN, gemm1_weights, 32), _ptr(Float8E4M3FN, gemm1_weights_scale, 32),
        _ptr(Float4E2M1FN, gemm2_weights, 32), _ptr(Float8E4M3FN, gemm2_weights_scale, 32),
        _ptr(Float32, output1_scale_scalar), _ptr(Float32, output1_scale_gate_scalar), _ptr(Float32, output2_scale_scalar),
        _ptr(BFloat16, shared_gate_up_weight), _ptr(BFloat16, shared_down_weight),
        _ptr(BFloat16, out),
        _ptr(Float4E2M1FN, st["xp"], 32), _ptr(Float8E4M3FN, st["sfxp"], 32),
        _ptr(Float4E2M1FN, st["aq"], 32), _ptr(Float8E4M3FN, st["aqsf"], 32),
        _ptr(Float32, st["part"]), _ptr(Float32, st["part"]), _ptr(Int32, st["route"]),
        _ptr(Float32, st["gup"]), _ptr(BFloat16, st["act"]), _ptr(Float32, st["acc"]),
        _ptr(BFloat16, st["y"]), _ptr(BFloat16, st["shared"]),
        _ptr(Int32, fl), _ptr(Int32, st["ep"]),
        _ptr(Int64, push[1] if push is not None else st["nopush"], 8),
        Int32(M), stream,
    )
    maxn = maxn_for(M)
    pkey = (maxn, push[0] if push is not None else -1, push is not None and len(push) > 2 and bool(push[2]))
    fn = st["compiled"].get(pkey)
    if fn is None:
        fn = cute.compile(BigMoeKernel(st["num_sms"], maxn, push_rank=pkey[1], push_mc=pkey[2]), *args)
        st["compiled"][pkey] = fn
    if compile_only:                      # prepare(): compiled before any forward / graph capture
        st["parity"] = par
        return out
    fn(*args)
    return out


def rearm(device):
    """Both flag sets back to their call-entry state (a CUDA graph freezes the host parity)."""
    _get_state(device)                   # DEV_EPOCH: the kernel keeps its own sets consistent; nothing to reset
