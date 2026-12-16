"""GLM-5.3 (NVFP4 checkpoint) TP8 dense-FFN island, fused into ONE CuTe-DSL kernel for Blackwell.

The island is

    projected = bf16((e4m3(pre / s1_in) @ Wgu^T) * s1_in * s1_w)     # [M, 3072]
    act       = bf16(silu(projected[:, :1536]) * projected[:, 1536:])
    hidden    = bf16((e4m3(act / s2_in) @ Wd^T) * s2_in * s2_w)      # [M, 6144]

with M in 1..9 (one traced specialization per M; the row predicates fold away).  The kernel is memory bound on the
two FP8 weight matrices (18.9 MB + 9.4 MB), so the design streams every weight byte exactly once with TMA into
tcgen05 MMAs whose "N" dimension is the (padded) token count:
"""

import os

import torch

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Boolean, Float8E4M3FN, Float32, Int8, Int32, Int64, Uint8, Uint32
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack

# ----------------------------------------------------------------------------- shapes
HID = 6144  # hidden size
INTER = 1536  # rank-local intermediate size
NTOK = 16  # padded token count (MMA N)
TK = 128  # K elements per k-chunk (one 128B swizzle atom of FP8)

CLUSTER = 8
NCL = INTER // 128  # 12 clusters, one per 128 intermediate columns
GRID = NCL * CLUSTER  # 96 CTAs
KC1 = (HID // 4) // TK  # 12 k-chunks per phase-1 CTA (K split 4 ways)
KC2 = INTER // TK  # 12 k-chunks for the down projection
STAGES = 12  # unified TMA ring depth (16 KB per stage)
NSTAGE_WARPS = 6  # warps 0-5 stage B operands; warps 0-3 also run the exchange / epilogues
POLL12 = os.environ.get("FFN_POLL12", "1") == "1"
NPOLL_WARPS = KC2 if POLL12 else NSTAGE_WARPS  # act_q poller warps (0 .. NPOLL_WARPS-1)
PRODUCER_WARP = NPOLL_WARPS
MMA_WARP = NPOLL_WARPS + 1
THREADS = (MMA_WARP + 1) * 32  # 448 (POLL12) or 256
CHUNKS_PER_WARP = KC1 // NSTAGE_WARPS  # 2 (B1 staging rounds per staging warp)
CHUNKS_PER_POLLER = KC2 // NPOLL_WARPS  # 1 (POLL12) or 2
ACTQ_ELEMS = NTOK * INTER  # one act_q buffer: 24 KB
# act_q replicas: every publisher writes its 256 B block into R copies of the buffer and CTA b polls copy b % R, so
# each L2 line receives 96/R poll requests per round instead of 96 (the polls of all 96 CTAs otherwise queue on the
# same 8 lines per chunk).  Layout [parity][replica][block][tok][col].
ACTQ_REPLICAS = int(os.environ.get("FFN_ACTQ_REPLICAS", "4"))
assert 1 <= ACTQ_REPLICAS <= 16

STAGE_BYTES = 128 * TK  # 16 KB
RED_SLICE_FLOATS = NTOK * 16  # reduce-scatter slice from one peer: [16 tok][16 col] fp32 = 1 KB
A2_CHUNK_BYTES = 64 * TK  # 8 KB
B_CHUNK_BYTES = NTOK * TK  # 2 KB
BLOCK_BYTES = NTOK * 16  # act_q block of one CTA: [16 tokens][16 cols] = 256 B (chunk kc = blocks 8kc..8kc+7)
A2_PAIRS = KC2 // 2  # 6 ring loads of two 8 KB chunks each
# ring stage of the first phase-2 load, and byte offsets of the phase-2 A tile / act_q staging
A2_STAGE0 = KC1 % STAGES
A2_RING_OFF = A2_STAGE0 * STAGE_BYTES
B2_STAGE0 = (KC1 + A2_PAIRS) % STAGES
B2_RING_OFF = B2_STAGE0 * STAGE_BYTES
assert A2_STAGE0 + A2_PAIRS <= STAGES and B2_STAGE0 + 2 <= STAGES and B2_STAGE0 >= A2_STAGE0 + A2_PAIRS
PUB_STAGE = B2_STAGE0 + 2  # ring stage reused for the act_q publish staging buffer (after phase 1)
PUB_RING_OFF = PUB_STAGE * STAGE_BYTES
assert PUB_STAGE < STAGES

LOG2E = 1.4426950408889634

# Programmatic dependent launch: every CTA lets the next launch start right away (griddepcontrol.launch_dependents
# at entry), so the next call's weight TMAs overlap this call's tail; everything that reads this call's inputs or
# touches memory the previous launch may still use (pre, the scales, act_q, hidden) waits on griddepcontrol.wait.
PDL = os.environ.get("FFN_PDL", "1") == "1"

IKET = os.environ.get("FFN_IKET", "0") == "1"
if IKET:
    from cutlass.cute.experimental import iket as _iket


def _rpush(name):
    if IKET:
        _iket.range_push(name)


def _rpop():
    if IKET:
        _iket.range_pop()


@cute.struct
class SharedStorage:
    full_mbar: cute.struct.MemRange[Int64, STAGES]
    empty_mbar: cute.struct.MemRange[Int64, STAGES]
    b1_mbar: cute.struct.MemRange[Int64, CHUNKS_PER_WARP]  # round j: all 6 staging warps staged chunk j (count 6)
    b2_ready: cute.struct.MemRange[Int32, 1]  # bit kc: act_q chunk kc is staged in SMEM (release-OR / acquire-load)
    xchg_mbar: cute.struct.MemRange[Int64, 1]
    poll_mbar: cute.struct.MemRange[Int64, NSTAGE_WARPS * CHUNKS_PER_WARP]  # one per (poller warp, chunk)
    acc1_mbar: cute.struct.MemRange[Int64, 1]
    acc2_mbar: cute.struct.MemRange[Int64, 1]
    zero_mbar: cute.struct.MemRange[Int64, 1]  # MMA2_DIRECT: the acc2-zeroing MMA has completed
    tmem_holding: cute.struct.MemRange[Int32, 1]


def _swz_off(n, b):
    """Byte offset of the 16-byte group `b` (16 FP8 along K) of row `n` inside a
    K-major SW128 B tile [(NTOK, TK) per 2 KB chunk]; `b` counts 16B groups over
    the whole K range (chunk = b // 8)."""
    kc = b // 8
    c16 = b % 8
    return kc * B_CHUNK_BYTES + (n // 8) * 1024 + (n % 8) * 128 + ((c16 ^ (n % 8)) * 16)


WAIT_LIMIT = int(os.environ.get("FFN_WAIT_LIMIT", "0"))  # debug: give up a wait after N tries (0 = never)
W2_AFTER = int(os.environ.get("FFN_W2_AFTER", "10"))  # issue W2 loads only after W1 chunk N landed (0 = at once);
POLL_SLEEP_NS = int(os.environ.get("FFN_POLL_SLEEP", "0"))  # experiment: back-off between act_q polls
POLL_DELAY_NS = int(os.environ.get("FFN_POLL_DELAY", "0"))  # experiment: delay before the first act_q poll
# experiment: let the staging-only warps (4,5) start polling other clusters' already-published act_q chunks
# without waiting for THIS CTA's own publish (removes the pub_bar gate).  MEASURED WORSE (7.65 vs 7.58 us
# profclone): even in warm L2 the early poll loads still slightly delay the publish store, so keep the gate.
POLL_NOGATE = os.environ.get("FFN_POLL_NOGATE", "0") == "1"
# Debug/optimization experiment: the cluster-wide arrival is required before any
# DSMEM traffic, but the later cluster_wait is normally redundant because every
# CTA has already run the producer's barrier initialization by the time phase 1
# reaches the reduce-scatter.  Keep the conservative wait by default.
NO_CLUSTER_WAIT = os.environ.get("FFN_NO_CLUSTER_WAIT", "0") == "1"
# down-projection MMAs issued through the lean raw-PTX path (one lane, precomputed descriptors, bfind select)
# instead of cute.gemm per k-block; FFN_LEAN_MMA2=0 restores the cute.gemm loop for A/B runs.
LEAN_MMA2 = os.environ.get("FFN_LEAN_MMA2", "1") == "1"
# phase-1 MMAs through the same lean path (the cute.gemm loop consumed one 16 KB chunk per ~135 ns while W1
# chunks landed every ~80 ns, so the last chunk was issued ~0.45 us after it landed); FFN_LEAN_MMA1=0 = old loop
LEAN_MMA1 = os.environ.get("FFN_LEAN_MMA1", "1") == "1"
# chunks per iteration of the lean phase-1 loop: the G barrier checks of a group are issued together and their
# latency hides behind the previous group's MMAs (W1 fully lands by ~2 us; a per-chunk wait+issue loop only
# sustained ~130-160 ns per 83 ns of tensor work)
MMA1_GROUP = int(os.environ.get("FFN_MMA1_GROUP", "4"))
assert KC1 % MMA1_GROUP == 0
# explicit group sizes (comma list summing to 12) override MMA1_GROUP: a small first group starts the MMAs as soon as
# chunk 0 lands, larger later groups amortize the barrier probes
_grp_env = os.environ.get("FFN_MMA1_GROUPS", "1,1,2,2,2,2,1,1")  # cold timer: 9.44/9.50/9.47/9.44 vs 9.57/9.54/9.54/9.63 us for 1,1,2,4,4
MMA1_GROUPS = tuple(int(x) for x in _grp_env.split(",")) if _grp_env else tuple([MMA1_GROUP] * (KC1 // MMA1_GROUP))
assert sum(MMA1_GROUPS) == KC1
# mbarrier waits as non-blocking test_wait spins instead of try_wait (whose hardware suspend window can delay
# the wake-up); FFN_TESTWAIT=0 restores try_wait
TESTWAIT = os.environ.get("FFN_TESTWAIT", "0") == "1"  # try_wait measured ~0.1 us better (7.17 vs 7.27, 6.95 vs 7.01)
# producer: initialize only the 12 W1 full barriers, issue the 12 W1 TMAs, then initialize the remaining
# barriers (the 39 serial inits cost 0.26 us before the first TMA); FFN_TMA_FIRST=0 = init everything first
TMA_FIRST = os.environ.get("FFN_TMA_FIRST", "1") == "1"
# load only the M real activation rows (padded rows are zero-filled in registers) instead of re-loading row
# M-1 for all 16 padded rows: 96 CTAs x 48 KB of redundant L2 reads competed with the weight stream
REAL_ROWS = os.environ.get("FFN_REAL_ROWS", "1") == "1"
# reduce-scatter as 8 bulk DSMEM copies (cp.async.bulk shared::cluster, 1280 B each, one mbarrier tx update per
# copy) instead of 512 x 16 B st.async per CTA whose per-transaction mbarrier updates serialized at ~1 ns each
# (exchange floor 0.45 us); FFN_XCHG_BULK=0 restores st.async
XCHG_BULK = True  # the st.async path was removed with the token-major slice layout
# convert the first round of activations BEFORE the init barrier (the conversion needs no barrier; only the
# mbarrier arrive does), so the staging overlaps the init handoff instead of following it
CVT_EARLY = os.environ.get("FFN_CVT_EARLY", "1") == "1"
# bound the number of W1 chunks a CTA keeps in flight (chunk k is issued once chunk k-N has landed) so the 96
# streams share L2 more evenly; 0 = issue all 12 at once.  MEASURED MUCH WORSE (7.4-9.7 vs 6.9 us): the
# landing-gated issue adds the ~1 us loaded round trip per N chunks
W1_AHEAD = int(os.environ.get("FFN_W1_AHEAD", "0"))
W1_PACE_CLK = int(os.environ.get("FFN_W1_PACE_CLK", "0"))  # 0 = off
W1_PACE_FIRST = int(os.environ.get("FFN_W1_PACE_FIRST", "4"))
# issue W1 chunks 0..N-1 at once, then hold the rest until chunk 0 has LANDED (one cold round trip, ~0.5 us): the
# late-launched clusters' first chunks then queue behind only 96 x N x 16 KB instead of the early clusters' whole
# tiles (the first-chunk landing tail p90/max was 1.8/2.1 us against a 1.2 us median)
W1_GATE_FIRST = int(os.environ.get("FFN_W1_GATE_FIRST", "0"))  # 0 = off
# Publish the act_q block with ONE bulk async-proxy store (cp.async.bulk.global.shared::cta, 256 B) from the SMEM
# staging buffer instead of 16 lanes' st.global.  The TMA engine has its own path to L2, so the polling loads of the
# other warps can no longer sit ahead of the publish in the SM's LSU queue: the pollers start as soon as their W2
# stages have landed (no pub_bar gate) and chunks published early by other clusters are staged ~0.4 us sooner.
PUB_TMA = os.environ.get("FFN_PUB_TMA", "0") == "1"  # MEASURED NEUTRAL (6.75-6.78 either way) AND INCORRECT: with the
PUB_TMA_GATE = os.environ.get("FFN_PUB_TMA_GATE", "0") == "1"  # keep the pub_bar gate even with the bulk store (A/B)
# experiments: fence.proxy.async after the B1 staging stores (required for correctness in principle) and the
# early L2 prefetch of the act_q lines
B1_FENCE = os.environ.get("FFN_B1_FENCE", "1") == "1"
PREFETCH_ACTQ = os.environ.get("FFN_PREFETCH_ACTQ", "1") == "1"
# TIMING-ONLY experiment (wrong results!): read the activations of a different column window per cluster, so no
# two clusters request the same L2 lines (isolates same-line contention in the activation loads)
TEST_SPREAD = os.environ.get("FFN_TEST_SPREAD", "0") == "1"
# TIMING-ONLY experiment (wrong results!): issue only the first of the 8 activation loads per lane
TEST_ONELOAD = os.environ.get("FFN_TEST_ONELOAD", "0") == "1"
# activation loads as 2 x 16 B (ld.global.v4) per row group instead of one 32 B ld.global.v8 (LDG.256)
LD16 = os.environ.get("FFN_LD16", "0") == "1"
# activation loads bypass L1 (ld.global.cg: cache at L2 only).  With ~227 KB of the 256 KB unified cache carved
# out as SMEM the L1 data cache is tiny, which throttles L1-allocating loads
LD_CG = os.environ.get("FFN_LD_CG", "1") == "1"
LD_QUAL = ".cg" if LD_CG else ""
# experiment: only warp 0 spins on the exchange mbarrier; warps 1-3 wait on a named barrier (does 4 warps of
# mbarrier polling slow the incoming DSMEM transactions?)
XCHG_ONEWAITER = os.environ.get("FFN_XCHG_ONEWAITER", "0") == "1"
# experiment: nanosleep in the MMA warp's ready-mask poll when nothing is ready (0 = spin)
MMA2_POLL_SLEEP = int(os.environ.get("FFN_MMA2_POLL_SLEEP", "0"))
CVT_ORDER = os.environ.get("FFN_CVT_ORDER", "1") == "1"
XCHG_STAGE = 9  # ring stage holding the [dest][16 tok][16 col] fp32 staging of the outgoing partials (free after MMA1)
XCHG_RING_OFF = XCHG_STAGE * STAGE_BYTES
XCHG_SLICE_BYTES = RED_SLICE_FLOATS * 4  # 1 KB per destination CTA (only the first M x 64 B are sent)
assert XCHG_STAGE >= A2_STAGE0 + A2_PAIRS and XCHG_STAGE != PUB_STAGE and XCHG_STAGE not in (B2_STAGE0, B2_STAGE0 + 1)
assert CLUSTER * XCHG_SLICE_BYTES <= STAGE_BYTES
# act_q polls land through 2 KB bulk copies in ring stages 10-11 ([warp][chunk] staging), then get swizzled into
# the B2 slot from registers; the LSU polling loads (ld.relaxed.gpu) took ~0.4 us per round trip vs ~0.17 us here
POLL_STAGE = 10
POLL_RING_OFF = POLL_STAGE * STAGE_BYTES
assert POLL_STAGE > XCHG_STAGE and (POLL_STAGE + 2) * STAGE_BYTES <= STAGES * STAGE_BYTES
assert NSTAGE_WARPS * CHUNKS_PER_WARP * B_CHUNK_BYTES <= 2 * STAGE_BYTES
POLL_BULK = os.environ.get("FFN_POLL_BULK", "0") == "1"  # MEASURED WORSE (7.37 vs 7.10 us clean): the per-SM TMA
POLL_MROWS = os.environ.get("FFN_POLL_MROWS", "1") == "1"
POLL_COOP = os.environ.get("FFN_POLL_COOP", "0") == "1"  # MEASURED WORSE (7.52 vs 6.91 us): the owner's poll round trip
TLB_WARM = os.environ.get("FFN_TLB_WARM", "0") == "1"
TLB_WARM_WARP = int(os.environ.get("FFN_TLB_WARM_WARP", str(MMA_WARP)))
# load the four scales before the activations: their page walk then overlaps the activation loads instead of
# following them (the quantization needs 1/s1_in)
SCALES_FIRST = os.environ.get("FFN_SCALES_FIRST", "1") == "1"
# warp that issues the exchange bulk copies (warp 0 also does the publish store; issuing the async copies from a
# different warp keeps the two apart)
XCHG_ISSUER = int(os.environ.get("FFN_XCHG_ISSUER", "3"))
XCHG_PARALLEL = os.environ.get("FFN_XCHG_PARALLEL", "1") == "1"
# exchange staging: skip the 128-thread named barrier before the bulk copies (each warp copies only what it staged)
XCHG_NOBAR = os.environ.get("FFN_XCHG_NOBAR", "0") == "1"
# gate ALL other staging warps (1-5, not just 4-5) behind warp 0's publish store: warps 1-3 otherwise start their
# act_q polls (12 KB of ld.relaxed.gpu) ahead of the 256 B publish store in the SM's memory pipeline
PUB_GATE_ALL = os.environ.get("FFN_PUB_GATE_ALL", "1") == "1"
# publish store as an explicit st.global (the DSL copy compiled to a generic-address ST.E.128)
PUB_STG = os.environ.get("FFN_PUB_STG", "1") == "1"
# fully unroll the 12 W1 TMA issues (the rolled loop issued one every ~32 ns)
TMA_UNROLL = os.environ.get("FFN_TMA_UNROLL", "1") == "1"
MMA1_LOOKAHEAD = os.environ.get("FFN_MMA1_LOOKAHEAD", "1") == "1"
# MMA2: issue the next ready-mask acquire load before the current chunk's MMAs (same reasoning)
MMA2_LOOKAHEAD = os.environ.get("FFN_MMA2_LOOKAHEAD", "1") == "1"
# act_q polls: keep two attempts in flight per chunk, staggered by FFN_POLL_STAGGER ns, so a chunk that becomes
# visible just after an attempt was issued is detected ~half a round trip (0.4 us) later instead of a full one
POLL_PIPE = os.environ.get("FFN_POLL_PIPE", "0") == "1"  # REMOVED (was: two attempts staggered by a nanosleep; it did
POLL_DEPTH = int(os.environ.get("FFN_POLL_DEPTH", "1"))
assert 1 <= POLL_DEPTH <= 2 and not POLL_PIPE
# SM cycles between the two primed poll rounds of the pipelined poll (~RTT/2 = 0.22 us at 1.95 GHz)
POLL_STAGGER_CLK = int(os.environ.get("FFN_POLL_STAGGER_CLK", "430"))
# depth-1 poll loop: re-issue the polls of still-incomplete chunks BEFORE the completed chunks' ready-processing
POLL_REISSUE_FIRST = os.environ.get("FFN_POLL_REISSUE_FIRST", "0") == "1"  # measured noise-level (M=1 -0.07, M=9 +0.05)
# publish straight from registers: each warp assembles its 4 token rows (16 B each) with shuffles and lanes 0/16
# store them; no SMEM staging, no 128-thread barrier, and no dependency on the other warps' SwiGLU
PUB_SHFL = os.environ.get("FFN_PUB_SHFL", "0") == "1"  # MEASURED WORSE (7.27 vs 7.01): the block then reaches L2 as
# 8 partial-line pieces from 4 warps and the consumers' polls catch it later; the single 256 B store stays
POLL_STAGGER_NS = int(os.environ.get("FFN_POLL_STAGGER", "150"))
POLL_OVERLAP = os.environ.get("FFN_POLL_OVERLAP", "1") == "1"  # re-measured with M-row polls: 6.91-6.98 vs 7.01 us
# experiment: initialize the ~40 mbarriers in parallel across the producer warp's 32 lanes instead of
# serially on one elected lane.  MEASURED WORSE (7.74 vs 7.55 us profclone): the single-elected-lane init is
# faster than distributing it (extra per-lane divergence outweighs the serial init), so default off.
PAR_INIT = os.environ.get("FFN_PAR_INIT", "0") == "1"
# Down-projection MMAs issued DIRECTLY by the polling warp that staged the act_q chunk (each warp issues the 4 MMAs
# of its chunk right after its fence.proxy.async and commits acc2_mbar once its two chunks are in), instead of
# publishing a ready bit for the MMA warp's arrival-order loop.  The tensor pipe then queues the chunks in
# arrival order with no software handoff: stamps showed the ready-bit round trip plus the single-lane loop left
# the last chunk's MMAs issuing ~0.5 us after it was staged.  The accumulator is zeroed up front by one MMA with
# accumulate=0 on an all-zero SMEM region (ring stage ZERO_STAGE, free after phase 1), so every direct MMA can
# accumulate regardless of the order the warps reach the tensor pipe.  FFN_MMA2_DIRECT=0 restores the loop.
MMA2_DIRECT = os.environ.get("FFN_MMA2_DIRECT", "1") == "1"
# Move each warp's cluster-barrier arrive (barrier.cluster.arrive.relaxed, ~0.2 us of issue latency: stamps showed
# init_fence -> after-arrive 0.23 us on the producer, and init_bar -> B1 fence 0.28 us on the staging warps) off the
# critical paths: the producer arrives after issuing the W1 TMAs, the staging warps after staging B1, the MMA warp
# after its TMEM allocation.  The arrive only has to precede the exchange's cluster_wait (~2.5 us later); every
# arrive still follows the CTA's mbarrier init fence in program order, so peers' barriers are initialized before
# any DSMEM traffic reaches them.
LATE_CLUSTER_ARRIVE = os.environ.get("FFN_LATE_CLUSTER_ARRIVE", "1") == "1"  # cold timer: neutral alone (9.54/9.57/9.63 vs 9.73/9.57/9.63); on with DESC_PREFETCH_EARLY
# Issue the first W1 TMA before the staging warps' activation / scale / act_q-prefetch loads: under the harness every
# translation is cold and the SM's page walks serialize, so loads issued first put their walks (pre, scales, act_q)
# ahead of the W1 walk and the first chunk landed ~0.9 us after issue (vs ~0.3 us in a pure streaming test).  The
# staging warps wait on a named barrier the producer arrives at right after TMA kc0 (the rest of the flood follows).
LOADS_AFTER_TMA0 = os.environ.get("FFN_LOADS_AFTER_TMA0", "0") == "1"
LOADS_AFTER_INIT = os.environ.get("FFN_LOADS_AFTER_INIT", "1") == "1"
# and additionally drop the early act_q L2 prefetch (one fewer cold page walk in the prologue; the producer's
# sentinel re-arm store touches act_q later anyway)
PREFETCH_ACTQ_LATE = os.environ.get("FFN_PREFETCH_ACTQ_LATE", "0") == "1"
L2_POLICY = int(os.environ.get("FFN_L2_POLICY", "1"))
POLL_W2GATE = os.environ.get("FFN_POLL_W2GATE", "0") == "1"  # cold timer: 9.31/9.34/9.41 (0) vs 9.44/9.38/9.41 (1)
# producer: arrive on the init named barrier only AFTER issuing the W1 TMAs (cold stamps: init_fence -> arrive done
# took 0.22 us on the producer, delaying the first TMA to ~0.50 us after CTA start; the staging warps reach the
# barrier only at ~1.0 us, after their activation loads, so a later arrive costs them nothing)
PRODUCER_ARRIVE_LATE = os.environ.get("FFN_PRODUCER_ARRIVE_LATE", "0") == "1"
# Fence the producer warp's 12 W1 full-barrier inits with fence.proxy.async.shared::cta (CTA-scope generic->async
# proxy fence) instead of fence.mbarrier_init.release.cluster.  Those barriers are only ever touched by this CTA (its own
# TMA complete_tx and its own warps' waits), so cluster-scope release visibility is not needed for them; the MMA warp
# keeps the cluster fence for the barriers that receive remote DSMEM traffic (xchg_mbar).  Motivation: cold stamps show
# ~0.22 us between the producer's init fence and its first TMA that no code in between accounts for (the cluster-scope
# release stalls the next barrier/TMA instruction).  "cluster" (default) | "proxy" | "none" (timing diagnostic ONLY,
# unsafe)
PRODUCER_FENCE = os.environ.get("FFN_PRODUCER_FENCE", "cluster")
assert PRODUCER_FENCE in ("cluster", "proxy", "none")
# Producer warp: prefetch the two TMA descriptors as the FIRST thing in the kernel (before the barrier inits) instead of
# right before the TMA issue.  SASS: the descriptor address is a kernel parameter in a constant-bank line (c[0x348])
# that no earlier instruction touches, so the LDCU right before the TMA issue is a cold constant-cache miss serialized
# behind the init fence (stamps: ~0.2 us between the fence and the first TMA with nothing else in between); issued at
# entry it overlaps the entry's own parameter misses and the barrier inits.
DESC_PREFETCH_EARLY = os.environ.get("FFN_DESC_PREFETCH_EARLY", "1") == "1"  # cold timer M6: 9.34/9.31/9.38/9.31 vs 9.41/9.54/9.41/9.31; M9 9.47/9.41/9.47 vs 9.50/9.57/9.50
# Producer warp: touch every kernel-parameter value (the tensor base pointers, scales, act_q, output, debug buffers) at
# kernel entry so their constant-bank lines are fetched together instead of one serialized constant-cache miss at each
# first use along the path to the first TMA (cold stamps: 0.17 us from CTA start to the init fence and 0.26 us from
# the fence to the first TMA with ~50 instructions in between).  The XOR result feeds an opaque move whose value is
# tested against an impossible constant, so the loads cannot be dead-code eliminated.
PARAM_TOUCH = os.environ.get("FFN_PARAM_TOUCH", "0") == "1"
# DIAGNOSTIC: at the end of the kernel, discard (discard.global.L2, no write-back; the weights are never written so the
# DRAM copy is intact) every L2 line of this CTA's W1 and W2 tiles.  Separates the two effects of an evict_last policy
# under the benchmark's write-flush protocol: faster streaming during the call vs weight lines surviving the flush into
# the next call (NCU run 012: 23.7 MB vs 28.4 MB of DRAM reads per launch).
DISCARD_WEIGHTS = os.environ.get("FFN_DISCARD_WEIGHTS", "0") == "1"
ZERO_STAGE = 10  # ring stage zeroed for the acc2-zeroing MMA (A: 8 KB at offset 0, B: 2 KB at offset 8 KB)
ZERO_RING_OFF = ZERO_STAGE * STAGE_BYTES
ZERO_B_OFF = 64 * TK  # 8 KB
assert ZERO_STAGE >= A2_STAGE0 + A2_PAIRS and ZERO_STAGE not in (B2_STAGE0, B2_STAGE0 + 1, PUB_STAGE, XCHG_STAGE)
assert not (MMA2_DIRECT and POLL_BULK), "the bulk pollers need the MMA warp's ready-bit loop"
# SwiGLU sigmoid with rcp.approx instead of an IEEE division (see the SwiGLU block)
FAST_SIGMOID = os.environ.get("FFN_FAST_SIGMOID", "1") == "1"
ACC2_ARRIVALS = NPOLL_WARPS if MMA2_DIRECT else 1  # tcgen05.commits that complete acc2_mbar
assert not (POLL12 and (POLL_COOP or POLL_BULK or not MMA2_DIRECT)), "POLL12 implements only the direct-MMA LSU poll"
MMA1_ARRIVAL = os.environ.get("FFN_MMA1_ARRIVAL", "0") == "1"
POLL_EARLY_WAITS = os.environ.get("FFN_POLL_EARLY_WAITS", "0") == "1"
STAMPS = os.environ.get("FFN_STAMPS", "0") == "1"  # profiling: per-CTA globaltimer stamps into mStamp (NSTAMP x Int64 per CTA)
# stamp slots per CTA: 0-19 phase summary (see test scripts; 11 = TMEM dealloc done, MMA warp); 24+kc MMA1 chunk kc operands ready; 36+kc W1 chunk kc
# landed (producer, in order); 48+kc MMA1 chunk kc issued; 60+w B1 chunks of warp w staged; 66 W2 issued; 67 MMA warp
# saw W2; 68+kc MMA2 chunk kc issued; 80+kc act_q chunk kc staged; 92-95 prologue (init fence, cluster arrive,
# descriptor prefetch, first TMA issued)
NSTAMP = 128  # 96-101: first B1 chunk staged per warp, 102: init barrier passed (warp 0), 103/104: activation loads
# returned (warp 0 / warp 5), 105-110: first act_q poll returned per warp, 112-117: first act_q poll issued per warp
# FFN_STAMPS_CLK=1 (default): every stamp except the slot-0 anchor is the SM cycle counter (clock64, ~0.5 ns);
# slot 22 holds the CTA's clock64 anchor and slot 23 a second globaltimer read at the epilogue for frequency
# calibration.  The host converts: ns = gt0 + (clk - clk0) * 1000 / f_MHz.  (globaltimer alone is quantized
# to 256 ns on sm103, which hides the sub-us structure of the prologue, the streams and the polling.)
STAMPS_CLK = os.environ.get("FFN_STAMPS_CLK", "1") == "1"
STAMPS_W1LAND = os.environ.get("FFN_STAMPS_W1LAND", "0") == "1"  # stamps build: record per-chunk W1 landings (delays W2)


@cute.jit
def _now() -> Int64:
    """Profiling stamp clock (see STAMPS_CLK)."""
    if cutlass.const_expr(STAMPS_CLK):
        return cute.arch.clock64()
    else:
        return cute.arch.globaltimer()


@cute.jit
def _wait(bar: cute.Pointer, phase: Int32, mDbg: cute.Tensor, site: Int32):
    """mbarrier wait as a try_wait loop.  In debug mode (FFN_WAIT_LIMIT>0) a wait that does not
    complete within the limit records `site` in mDbg and falls through instead of hanging."""
    if cutlass.const_expr(WAIT_LIMIT > 0):
        it = Int32(0)
        done = cute.arch.mbarrier_try_wait(bar, phase)
        while (not done) and it < Int32(WAIT_LIMIT):
            done = cute.arch.mbarrier_try_wait(bar, phase)
            it = Int32(it + 1)
        if not done:
            cute.arch.atomic_add(mDbg.iterator + 13, Int32(1), sem="relaxed", scope="gpu")
            cute.arch.atomic_or(mDbg.iterator + 14, Int32(1) << site, sem="relaxed", scope="gpu")
    elif cutlass.const_expr(TESTWAIT):
        done = cute.arch.mbarrier_test_wait(bar, phase)
        while not done:
            done = cute.arch.mbarrier_test_wait(bar, phase)
    else:
        done = cute.arch.mbarrier_try_wait(bar, phase)
        while not done:
            done = cute.arch.mbarrier_try_wait(bar, phase)


@cute.jit
def _ld_relaxed_v4(gptr: cute.Pointer):
    """16-byte L2-coherent load (bypasses L1) for polling data written by other SMs."""
    return cute.arch.inline_ptx(
        "ld.relaxed.gpu.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Uint32, Uint32, Uint32, Uint32],
        read_only_args=[gptr.toint()],
    )


@cute.jit
def _ld_relaxed_v8(gptr: cute.Pointer):
    """32-byte L2-coherent load used for two adjacent FP8 rows."""
    return cute.arch.inline_ptx(
        "ld.relaxed.gpu.global.v8.b32 {{$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7}}, [{$r0}];",
        write_only_types=[Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32],
        read_only_args=[gptr.toint()],
    )


@cute.jit
def _ld_relaxed_v8_pred(gptr: cute.Pointer, pred: Boolean):
    """32-byte L2-coherent load if `pred`, else eight zero words (which pass the sentinel test)."""
    return cute.arch.inline_ptx(
        "{\n.reg .pred p;\nsetp.ne.b32 p, {$r1}, 0;\n"
        "mov.b32 {$w0}, 0;\nmov.b32 {$w1}, 0;\nmov.b32 {$w2}, 0;\nmov.b32 {$w3}, 0;\n"
        "mov.b32 {$w4}, 0;\nmov.b32 {$w5}, 0;\nmov.b32 {$w6}, 0;\nmov.b32 {$w7}, 0;\n"
        "@p ld.relaxed.gpu.global.v8.b32 {{$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7}}, [{$r0}];\n}",
        write_only_types=[Uint32] * 8,
        read_only_args=[gptr.toint(), Int32(pred)],
    )


@cute.jit
def _has_ff_byte(w: Uint32) -> Boolean:
    x = w ^ Uint32(0xFFFFFFFF)
    return ((x - Uint32(0x01010101)) & (~x) & Uint32(0x80808080)) != Uint32(0)


@cute.jit
def _st_global_v4(gptr: cute.Pointer, w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
    cute.arch.inline_ptx(
        "st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[gptr.toint(), w0, w1, w2, w3],
    )


@cute.jit
def _shfl(v: Uint32, src: Int32) -> Uint32:
    return cute.arch.inline_ptx(
        "shfl.sync.idx.b32 {$w0}, {$r0}, {$r1}, 0x1f, 0xffffffff;", write_only_types=[Uint32], read_only_args=[v, src]
    )


@cute.jit
def _gather_row16(q: Uint32, lane: Int32):
    """Half-warp row assembly: lane h*16+i holds byte q (its column i); returns the 4 words of the 16-byte row
    (valid in lanes h*16 + 0..3: word j of the row lands in lane h*16 + j... all lanes get all four words)."""
    base = lane & Int32(~3)
    b0 = _shfl(q, base)
    b1 = _shfl(q, base + Int32(1))
    b2 = _shfl(q, base + Int32(2))
    b3 = _shfl(q, base + Int32(3))
    w = (b0 & Uint32(0xFF)) | ((b1 & Uint32(0xFF)) << Uint32(8)) | ((b2 & Uint32(0xFF)) << Uint32(16)) | ((b3 & Uint32(0xFF)) << Uint32(24))
    # lanes 4j hold word j of their half-row; gather the four words into every lane of the half-warp
    hb = lane & Int32(~15)
    w0 = _shfl(w, hb)
    w1 = _shfl(w, hb + Int32(4))
    w2 = _shfl(w, hb + Int32(8))
    w3 = _shfl(w, hb + Int32(12))
    return w0, w1, w2, w3


@cute.jit
def _st_shared_v4(sptr: cute.Pointer, w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
    cute.arch.inline_ptx(
        "st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[sptr.toint(), w0, w1, w2, w3],
    )


@cute.jit
def _st_async_v4(sptr_local: cute.Pointer, peer: Int32, f0: Float32, f1: Float32, f2: Float32, f3: Float32,
                 mbar_local: cute.Pointer):
    """16-byte store into `peer`'s SMEM (same offsets as our own `sptr_local`) that completes 16 bytes of
    transaction count on the peer's copy of `mbar_local`."""
    dptr = cute.arch.map_dsmem_ptr(sptr_local, peer)
    mptr = cute.arch.map_dsmem_ptr(mbar_local, peer)
    cute.arch.inline_ptx(
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}}, [{$r5}];",
        read_only_args=[dptr.toint(), f0, f1, f2, f3, mptr.toint()],
    )


@cute.jit
def _bulk_s2s_cluster(sdst_local: cute.Pointer, ssrc: cute.Pointer, nbytes: Int32, peer: Int32, mbar_local: cute.Pointer):
    """Bulk copy `nbytes` from our SMEM `ssrc` into `peer`'s SMEM at the same offset as `sdst_local`, completing
    the byte count on the peer's copy of `mbar_local` (cp.async.bulk shared::cluster <- shared::cta)."""
    dptr = cute.arch.map_dsmem_ptr(sdst_local, peer)
    mptr = cute.arch.map_dsmem_ptr(mbar_local, peer)
    cute.arch.inline_ptx(
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",
        read_only_args=[dptr.toint(), ssrc.toint(), nbytes, mptr.toint()],
    )


@cute.jit
def _bulk_s2g(gdst: cute.Pointer, ssrc: cute.Pointer, nbytes: Int32):
    """1D bulk copy our SMEM -> global (async proxy, bulk-group completion); the caller must have fenced the
    generic-proxy SMEM writes (fence.proxy.async.shared::cta) before issuing."""
    cute.arch.inline_ptx(
        "cp.async.bulk.global.shared::cta.bulk_group [{$r0}], [{$r1}], {$r2};\ncp.async.bulk.commit_group;",
        read_only_args=[gdst.toint(), ssrc.toint(), nbytes],
    )


@cute.jit
def _discard_l2(gptr: cute.Pointer):
    """Drop the 128 B L2 line at gptr without writing it back (diagnostic, see DISCARD_WEIGHTS)."""
    cute.arch.inline_ptx("discard.global.L2 [{$r0}], 128;", read_only_args=[gptr.toint()])


@cute.jit
def _l2_policy() -> Int64:
    """64-bit L2 cache-policy operand for the weight TMA loads (see L2_POLICY)."""
    if cutlass.const_expr(L2_POLICY == 1):
        return cute.arch.inline_ptx("createpolicy.fractional.L2::evict_first.b64 {$w0}, 1.0;", write_only_types=[Int64])
    elif cutlass.const_expr(L2_POLICY == 2):
        return cute.arch.inline_ptx("createpolicy.fractional.L2::evict_last.b64 {$w0}, 1.0;", write_only_types=[Int64])
    elif cutlass.const_expr(L2_POLICY == 3):
        return cute.arch.inline_ptx("createpolicy.fractional.L2::evict_normal.b64 {$w0}, 1.0;", write_only_types=[Int64])
    else:
        return Int64(0)


@cute.jit
def _tma_load(atom: cute.CopyAtom, src: cute.Tensor, dst: cute.Tensor, bar: cute.Pointer, pol: Int64):
    """One TMA tile load (warp scope, NOT under elect_one: the DSL elects internally), with the L2 policy if set."""
    if cutlass.const_expr(L2_POLICY > 0):
        cute.copy(atom, src, dst, tma_bar_ptr=bar, cache_policy=pol)
    else:
        cute.copy(atom, src, dst, tma_bar_ptr=bar)


@cute.jit
def _bulk_g2s(sdst: cute.Pointer, gsrc: cute.Pointer, nbytes: Int32, mbar: cute.Pointer):
    """1D bulk copy global -> our SMEM (async proxy), completing `nbytes` of transaction count on `mbar`."""
    cute.arch.inline_ptx(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",
        read_only_args=[sdst.toint(), gsrc.toint(), nbytes, mbar.toint()],
    )


@cute.jit
def _stage_b2_coop(
    warp_idx: Int32,
    lane: Int32,
    g: Int32,
    r0: Int32,
    rank: Int32,
    actq: cute.Pointer,
    sB2raw: cute.Pointer,
    poll_mbar: cute.Pointer,
    b2_ready: cute.Pointer,
    full_mbar: cute.Pointer,
    empty_mbar: cute.Pointer,
    mDbg: cute.Tensor,
    mStamp: cute.Tensor,
    bidx: Int32,
    M: Int32,
    acc2_addr: Int32,
    a2_lo0: Int32,
    b2_lo0: Int32,
    zero_mbar: cute.Pointer,
    acc2_mbar: cute.Pointer,
):
    """Cluster-cooperative act_q gather for this warp's chunks warp_idx and warp_idx+6.

    Chunk kc is polled from L2 by cluster rank kc % 8 only (a warp owns at most one of its two chunks), so a
    chunk's lines are read by 12 SMs per round instead of 96.  The owner stages the validated chunk swizzled
    into its own B tile (as the plain poll does) and then bulk-copies that contiguous 2 KB tile region into the
    same offset of its 7 cluster-mates, completing 2 KB on each mate's poll_mbar[kc].  Non-owners arm
    poll_mbar[kc] (arrive + expect 2 KB; order against the copy landing does not matter: the phase completes
    once both happened) and test it while their owned chunk polls run.  The mates' B tiles (ring stages 6-7)
    are free: every cluster-mate's phase-1 MMAs completed before this CTA's exchange finished, which precedes
    its publish and therefore its polls.  With MMA2_DIRECT each warp issues its chunks' down MMAs itself
    (_b2_chunk_ready) and commits acc2_mbar once, exactly like _stage_b2."""
    if cutlass.const_expr(POLL_W2GATE):
        _wait(full_mbar + (A2_STAGE0 + warp_idx // 2), Int32(1), mDbg, Int32(10))
        _wait(full_mbar + (A2_STAGE0 + (warp_idx + NSTAGE_WARPS) // 2), Int32(1), mDbg, Int32(10))
    _wait(empty_mbar + B2_STAGE0, Int32(0), mDbg, Int32(10))
    _wait(empty_mbar + (B2_STAGE0 + 1), Int32(0), mDbg, Int32(10))
    if cutlass.const_expr(MMA2_DIRECT):
        _wait(zero_mbar, Int32(0), mDbg, Int32(12))
    kc0 = Int32(warp_idx)
    kc1 = Int32(warp_idx + NSTAGE_WARPS)
    own0 = (kc0 % CLUSTER) == rank
    own1 = (kc1 % CLUSTER) == rank
    with cute.arch.elect_one():
        if not own0:
            cute.arch.mbarrier_arrive_and_expect_tx(poll_mbar + kc0, B_CHUNK_BYTES)
        if not own1:
            cute.arch.mbarrier_arrive_and_expect_tx(poll_mbar + kc1, B_CHUNK_BYTES)
    done0 = Boolean(False)
    done1 = Boolean(False)
    it = Int32(0)
    if cutlass.const_expr(STAMPS):
        if lane == 0:
            mStamp[bidx * NSTAMP + 112 + warp_idx] = _now()  # first act_q poll issued
    while not (done0 & done1):
        it = it + Int32(1)
        if not done0:
            ok0 = Boolean(False)
            if own0:
                ok0 = _poll_chunk(kc0, g, r0, actq, sB2raw, M)
                if cutlass.const_expr(STAMPS):
                    if it == Int32(1):
                        if lane == 0:
                            mStamp[bidx * NSTAMP + 105 + warp_idx] = _now()  # first poll of chunk kc0 returned
                if ok0:
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        for dd in cutlass.range_constexpr(CLUSTER):
                            if dd != rank:
                                _bulk_s2s_cluster((sB2raw + kc0 * B_CHUNK_BYTES).align(16), (sB2raw + kc0 * B_CHUNK_BYTES).align(16),
                                                  Int32(B_CHUNK_BYTES), Int32(dd), poll_mbar + kc0)
            else:
                ok0 = cute.arch.mbarrier_test_wait(poll_mbar + kc0, Int32(0))
            if ok0:
                _b2_chunk_ready(kc0, lane, b2_ready, acc2_addr, a2_lo0, b2_lo0, full_mbar, mDbg, mStamp, bidx)
                done0 = Boolean(True)
        if not done1:
            ok1 = Boolean(False)
            if own1:
                ok1 = _poll_chunk(kc1, g, r0, actq, sB2raw, M)
                if ok1:
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        for dd in cutlass.range_constexpr(CLUSTER):
                            if dd != rank:
                                _bulk_s2s_cluster((sB2raw + kc1 * B_CHUNK_BYTES).align(16), (sB2raw + kc1 * B_CHUNK_BYTES).align(16),
                                                  Int32(B_CHUNK_BYTES), Int32(dd), poll_mbar + kc1)
            else:
                ok1 = cute.arch.mbarrier_test_wait(poll_mbar + kc1, Int32(0))
            if ok1:
                _b2_chunk_ready(kc1, lane, b2_ready, acc2_addr, a2_lo0, b2_lo0, full_mbar, mDbg, mStamp, bidx)
                done1 = Boolean(True)
    if cutlass.const_expr(MMA2_DIRECT):
        with cute.arch.elect_one():
            tcgen05.commit(acc2_mbar)
    if cutlass.const_expr(STAMPS):
        if lane == 0:
            cute.arch.atomic_add(mDbg.iterator + 0, it, sem="relaxed", scope="gpu")
            cute.arch.atomic_add(mDbg.iterator + 1, Int32(1), sem="relaxed", scope="gpu")


@cute.jit
def _ld_shared_v4(sptr: cute.Pointer):
    return cute.arch.inline_ptx(
        "ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Uint32, Uint32, Uint32, Uint32],
        read_only_args=[sptr.toint()],
    )


@cute.jit
def _poll_check_bulk(lane: Int32, kc: Int32, st: cute.Pointer, bar: cute.Pointer, ph: Int32, actq: cute.Pointer,
                     sB2raw: cute.Pointer, b2_ready: cute.Pointer, mDbg: cute.Tensor) -> Boolean:
    """Wait for the in-flight bulk poll of chunk kc (barrier phase ph), check the staged 2 KB for the 0xFF
    sentinel; if complete, write it swizzled into the B tile and publish the ready bit (returns True); otherwise
    re-issue the poll (returns False)."""
    _wait(bar, ph, mDbg, Int32(11))
    a0, a1, a2, a3 = _ld_shared_v4((st + lane * 64).align(16))
    b0, b1, b2, b3 = _ld_shared_v4((st + lane * 64 + 16).align(16))
    c0, c1, c2, c3 = _ld_shared_v4((st + lane * 64 + 32).align(16))
    d0, d1, d2, d3 = _ld_shared_v4((st + lane * 64 + 48).align(16))
    bad = (
        _has_ff_byte(a0) | _has_ff_byte(a1) | _has_ff_byte(a2) | _has_ff_byte(a3)
        | _has_ff_byte(b0) | _has_ff_byte(b1) | _has_ff_byte(b2) | _has_ff_byte(b3)
        | _has_ff_byte(c0) | _has_ff_byte(c1) | _has_ff_byte(c2) | _has_ff_byte(c3)
        | _has_ff_byte(d0) | _has_ff_byte(d1) | _has_ff_byte(d2) | _has_ff_byte(d3)
    )
    ok = not cute.arch.vote_any_sync(bad)
    if ok:
        # groups G = 4*lane + i of the linear chunk: block g = G // 16, row n = G % 16 -> swizzled slot position
        gq = (4 * lane) // 16
        n0 = (4 * lane) % 16  # multiple of 4: rows n0..n0+3 belong to the same block
        _st_shared_v4((sB2raw + _swz_off(n0, kc * 8 + gq)).align(16), a0, a1, a2, a3)
        _st_shared_v4((sB2raw + _swz_off(n0 + 1, kc * 8 + gq)).align(16), b0, b1, b2, b3)
        _st_shared_v4((sB2raw + _swz_off(n0 + 2, kc * 8 + gq)).align(16), c0, c1, c2, c3)
        _st_shared_v4((sB2raw + _swz_off(n0 + 3, kc * 8 + gq)).align(16), d0, d1, d2, d3)
        cute.arch.fence_view_async_shared()
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            _smem_or_release(b2_ready, Int32(1) << kc)
    else:
        if cutlass.const_expr(POLL_SLEEP_NS > 0):
            cute.arch.inline_ptx("nanosleep.u32 {$r0};", read_only_args=[Int32(POLL_SLEEP_NS)])
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(bar, B_CHUNK_BYTES)
            _bulk_g2s(st, actq + kc * B_CHUNK_BYTES, Int32(B_CHUNK_BYTES), bar)
    return ok


@cute.jit
def _stage_b2_bulk(
    warp_idx: Int32,
    lane: Int32,
    actq: cute.Pointer,
    sB2raw: cute.Pointer,
    sPoll: cute.Pointer,
    poll_mbar: cute.Pointer,
    b2_ready: cute.Pointer,
    full_mbar: cute.Pointer,
    mDbg: cute.Tensor,
    mStamp: cute.Tensor,
    bidx: Int32,
):
    """act_q chunks warp_idx and warp_idx+6 -> swizzled SMEM B tile, polled with 2 KB bulk copies.

    Each poll is one cp.async.bulk of the contiguous 2 KB chunk (blocks [8][16 rows][16 B]) into this warp's
    staging slot; the warp waits on the poll mbarrier, every lane checks its 64 B (rows 4l..4l+3 of block
    l//4... i.e. 16 B groups 4l..4l+3 of the linear chunk) for the 0xFF sentinel and, once the whole chunk is
    valid, writes those 4 groups to their swizzled positions of the B tile (group G = 4l+i is block g = G//16,
    row n = G%16)."""
    # do not start before this CTA's W2 stages for these chunks landed (the MMA cannot use them earlier)
    _wait(full_mbar + (A2_STAGE0 + warp_idx // 2), Int32(1), mDbg, Int32(10))
    _wait(full_mbar + (A2_STAGE0 + (warp_idx + NSTAGE_WARPS) // 2), Int32(1), mDbg, Int32(10))
    kc0 = Int32(warp_idx)
    kc1 = Int32(warp_idx + NSTAGE_WARPS)
    st0 = sPoll + (warp_idx * CHUNKS_PER_WARP) * B_CHUNK_BYTES
    st1 = st0 + B_CHUNK_BYTES
    bar0 = poll_mbar + warp_idx * CHUNKS_PER_WARP
    bar1 = bar0 + 1
    done0 = Boolean(False)
    done1 = Boolean(False)
    ph0 = Int32(0)
    ph1 = Int32(0)
    if cutlass.const_expr(STAMPS):
        it = Int32(0)
        if lane == 0:
            mStamp[bidx * NSTAMP + 112 + warp_idx] = _now()  # first act_q poll issued
    with cute.arch.elect_one():
        cute.arch.mbarrier_arrive_and_expect_tx(bar0, B_CHUNK_BYTES)
        _bulk_g2s(st0, actq + kc0 * B_CHUNK_BYTES, Int32(B_CHUNK_BYTES), bar0)
        cute.arch.mbarrier_arrive_and_expect_tx(bar1, B_CHUNK_BYTES)
        _bulk_g2s(st1, actq + kc1 * B_CHUNK_BYTES, Int32(B_CHUNK_BYTES), bar1)
    while not (done0 & done1):
        if cutlass.const_expr(STAMPS):
            it = it + Int32(1)
        if not done0:
            ok0 = _poll_check_bulk(lane, kc0, st0, bar0, ph0, actq, sB2raw, b2_ready, mDbg)
            ph0 = ph0 ^ Int32(1)
            if cutlass.const_expr(STAMPS):
                if it == Int32(1):
                    if lane == 0:
                        mStamp[bidx * NSTAMP + 105 + warp_idx] = _now()  # first poll of chunk kc0 returned
            if ok0:
                if cutlass.const_expr(STAMPS):
                    if lane == 0:
                        mStamp[bidx * NSTAMP + 80 + kc0] = _now()
                done0 = Boolean(True)
        if not done1:
            ok1 = _poll_check_bulk(lane, kc1, st1, bar1, ph1, actq, sB2raw, b2_ready, mDbg)
            ph1 = ph1 ^ Int32(1)
            if ok1:
                if cutlass.const_expr(STAMPS):
                    if lane == 0:
                        mStamp[bidx * NSTAMP + 80 + kc1] = _now()
                done1 = Boolean(True)
    if cutlass.const_expr(STAMPS):
        if lane == 0:
            cute.arch.atomic_add(mDbg.iterator + 0, it, sem="relaxed", scope="gpu")
            cute.arch.atomic_add(mDbg.iterator + 1, Int32(1), sem="relaxed", scope="gpu")


@cute.jit
def _smem_or_release(sptr: cute.Pointer, bits: Int32):
    cute.arch.inline_ptx(
        "red.release.cta.shared::cta.or.b32 [{$r0}], {$r1};", read_only_args=[sptr.toint(), bits]
    )


@cute.jit
def _smem_ld_acquire(sptr: cute.Pointer) -> Int32:
    return cute.arch.inline_ptx(
        "ld.acquire.cta.shared::cta.b32 {$w0}, [{$r0}];", write_only_types=[Int32], read_only_args=[sptr.toint()]
    )


@cute.jit
def _prefetch_l2(gptr: cute.Pointer):
    cute.arch.inline_ptx("prefetch.global.L2 [{$r0}];", read_only_args=[gptr.toint()])


# ---- lean tcgen05.mma issue path (raw PTX) -------------------------------------------------------------
# `cute.gemm` re-derives both SMEM descriptors from the tensor layouts and wraps every MMA in its own
# elect.sync (~25 instructions per MMA on the single MMA warp).  In the arrival-order down-projection loop
# that issue overhead (~100 ns per 4-MMA chunk) exceeded the tensor pipe's ~50 ns and turned phase 2 into an
# issue-bound backlog (stamps: last act_q chunk staged -> last MMA issued 0.77 us median).  Here the two
# descriptors are built once per tile and advanced by constant adds (a K-major SW128 descriptor's start
# address moves by 32 B per k-block and by the chunk pitch per k-chunk), and the MMA is issued by the one
# lane that runs the loop.  The constants below are exactly what the DSL emitted for these tiled MMAs
# (checked in the dumped PTX): F32 accumulate, E4M3 x E4M3, both operands K-major, N = 16.
UMMA_DESC_SW128_HI = 0x4000404000000000  # SBO = 1024 B (8-row core-matrix group pitch), version 1, SWIZZLE_128B
UMMA_IDESC_M64_N16 = 0x04040010
UMMA_IDESC_M128_N16 = 0x08040010


UMMA_DESC_SW128_HI32 = UMMA_DESC_SW128_HI >> 32  # high word of the descriptor (SBO / version / layout type)


@cute.jit
def _umma_desc_lo(smem_addr: Int32) -> Int32:
    """Low descriptor word (start address field, 16 B units) of a K-major SW128 tile at `smem_addr`."""
    return (smem_addr >> Int32(4)) & Int32(0x3FFF)


@cute.jit
def _umma_f8(tmem_addr: Int32, a_lo: Int32, b_lo: Int32, idesc: Int32, accumulate: Int32):
    """One tcgen05.mma.cta_group::1.kind::f8f6f4 (D[tmem] (+)= A * B) from low descriptor words.

    Must run under elect_one() in converged warp code: the compiler then emits a bare UTCQMMA with the
    operands in uniform registers (a lane-indexed branch instead makes it emulate per-thread issue with
    an elect loop around every MMA, ~65 ns each)."""
    cute.arch.inline_ptx(
        "{\n.reg .pred p;\n.reg .b64 da, db;\nsetp.ne.b32 p, {$r4}, 0;\n"
        "mov.b64 da, {{$r1}, {$r5}};\nmov.b64 db, {{$r2}, {$r5}};\n"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [{$r0}], da, db, {$r3}, p;\n}",
        read_only_args=[tmem_addr, a_lo, b_lo, idesc, accumulate, Int32(UMMA_DESC_SW128_HI32)],
    )


@cute.jit
def _ld_pred_v4(gptr: cute.Pointer, pred: Boolean):
    """16-byte global load if `pred`, else four zero words (the load is skipped, not just its result)."""
    return cute.arch.inline_ptx(
        "{\n.reg .pred p;\nsetp.ne.b32 p, {$r1}, 0;\n"
        "mov.b32 {$w0}, 0;\nmov.b32 {$w1}, 0;\nmov.b32 {$w2}, 0;\nmov.b32 {$w3}, 0;\n"
        "@p ld.global" + LD_QUAL + ".v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];\n}",
        write_only_types=[Uint32] * 4,
        read_only_args=[gptr.toint(), Int32(pred)],
    )


@cute.jit
def _ld_pred_v8(gptr: cute.Pointer, pred: Boolean):
    """32-byte global load if `pred`, else eight zero words (the load is skipped, not just its result)."""
    return cute.arch.inline_ptx(
        "{\n.reg .pred p;\nsetp.ne.b32 p, {$r1}, 0;\n"
        "mov.b32 {$w0}, 0;\nmov.b32 {$w1}, 0;\nmov.b32 {$w2}, 0;\nmov.b32 {$w3}, 0;\n"
        "mov.b32 {$w4}, 0;\nmov.b32 {$w5}, 0;\nmov.b32 {$w6}, 0;\nmov.b32 {$w7}, 0;\n"
        "@p ld.global" + LD_QUAL + ".v8.b32 {{$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7}}, [{$r0}];\n}",
        write_only_types=[Uint32] * 8,
        read_only_args=[gptr.toint(), Int32(pred)],
    )


@cute.jit
def _cvt_round(j: cutlass.Constexpr, warp_idx: Int32, r0: Int32, g: Int32, M: Int32, inv1: Float32,
               rPre: cute.Tensor, sB1raw: cute.Pointer) -> Uint32:
    """Quantize this warp's activation rows of k-chunk warp_idx + 6j (registers rPre[(:, q, j)]) into the
    swizzled B1 tile.  Padded rows (>= M) become zeros."""
    atom_u8x16 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Uint8, num_bits_per_copy=128)
    rQ = cute.make_rmem_tensor(cute.make_layout(16), Float8E4M3FN)
    rQu8 = cute.make_tensor(cute.recast_ptr(rQ.iterator, dtype=Uint8), cute.make_layout(16))
    kc = warp_idx + NSTAGE_WARPS * j
    for q in cutlass.range_constexpr(4):
        row = r0 + 4 * q
        if cutlass.const_expr(REAL_ROWS):
            # padded rows hold exact zeros from the predicated load; row groups that are entirely padding
            # (warp-uniform 4q >= M) skip the conversion and store zeros directly
            if 4 * q < M:
                v = rPre[(None, q, j)].load().to(Float32) * inv1
                rQ.store(v.to(Float8E4M3FN))
            else:
                for i in cutlass.range_constexpr(16):
                    rQu8[i] = Uint8(0)
        else:
            keep = Float32(1.0)
            if row >= M:
                keep = Float32(0.0)
            v = rPre[(None, q, j)].load().to(Float32) * (inv1 * keep)
            rQ.store(v.to(Float8E4M3FN))
        off = _swz_off(row, kc * 8 + g)
        sV = cute.make_tensor(cute.recast_ptr((sB1raw + off).align(16), dtype=Uint8), cute.make_layout(16))
        cute.copy(atom_u8x16, rQu8, sV)
    rQw = cute.make_tensor(cute.recast_ptr(rQ.iterator, dtype=Uint32), cute.make_layout(4))
    return rQw[3]


@cute.jit
def _dep(x: Uint32, dep: Uint32) -> Uint32:
    """Returns x, but only after `dep` is available (one PRMT selecting x's bytes; dep is a source operand)."""
    return cute.arch.inline_ptx(
        "prmt.b32 {$w0}, {$r0}, {$r1}, 0x3210;", write_only_types=[Uint32], read_only_args=[x, dep]
    )


@cute.jit
def _touch(x: Uint32) -> Uint32:
    """Opaque identity: forces the calling thread to wait for `x` (e.g. a load result) before continuing."""
    return cute.arch.inline_ptx("mov.b32 {$w0}, {$r0};", write_only_types=[Uint32], read_only_args=[x])


@cute.jit
def _rcp_approx(x: Float32) -> Float32:
    """rcp.approx.ftz.f32 (MUFU.RCP only, no Newton refinement)."""
    return cute.arch.inline_ptx("rcp.approx.ftz.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x])


@cute.jit
def _bfind(x: Int32) -> Int32:
    """Position of the most significant set bit of x (x != 0)."""
    return cute.arch.inline_ptx("bfind.u32 {$w0}, {$r0};", write_only_types=[Int32], read_only_args=[x])


@cute.jit
def _poll_load(kc: Int32, g: Int32, r0: Int32, actq: cute.Pointer, M: Int32):
    """Issue the two 32-byte L2-coherent loads (4 rows) of act_q chunk kc for this lane and return the 16
    words.  Separated from the check/store so a caller can keep two chunks' loads in flight at once.
    With POLL_MROWS only row pairs below M are loaded (the others read as zeros)."""
    p0 = Boolean(True)
    p1 = Boolean(True)
    if cutlass.const_expr(POLL_MROWS):
        p0 = (4 * r0) < M
        p1 = (4 * r0 + 2) < M
    a0 = _ld_relaxed_v8_pred((actq + (kc * B_CHUNK_BYTES + g * BLOCK_BYTES + (4 * r0) * 16)).align(32), p0)
    a1 = _ld_relaxed_v8_pred((actq + (kc * B_CHUNK_BYTES + g * BLOCK_BYTES + (4 * r0 + 2) * 16)).align(32), p1)
    return a0, a1


@cute.jit
def _poll_check_store(a0, a1, kc: Int32, g: Int32, r0: Int32, sB2raw: cute.Pointer) -> Boolean:
    """Check the loaded words for the 0xFF sentinel and stage them swizzled into SMEM; return True iff every
    byte was valid (all 8 publishers have written).  On a False (not-ready) result the SMEM slot is
    overwritten again on the next poll, so the last poll leaves valid data."""
    bad = Boolean(False)
    for q in cutlass.range_constexpr(2):
        row = 4 * r0 + 2 * q
        w0, w1, w2, w3, w4, w5, w6, w7 = a0 if q == 0 else a1
        bad = (
            bad
            | _has_ff_byte(w0) | _has_ff_byte(w1) | _has_ff_byte(w2) | _has_ff_byte(w3)
            | _has_ff_byte(w4) | _has_ff_byte(w5) | _has_ff_byte(w6) | _has_ff_byte(w7)
        )
        _st_shared_v4((sB2raw + _swz_off(row, kc * 8 + g)).align(16), w0, w1, w2, w3)
        _st_shared_v4((sB2raw + _swz_off(row + 1, kc * 8 + g)).align(16), w4, w5, w6, w7)
    return not cute.arch.vote_any_sync(bad)


@cute.jit
def _poll_chunk(kc: Int32, g: Int32, r0: Int32, actq: cute.Pointer, sB2raw: cute.Pointer, M: Int32) -> Boolean:
    """Load act_q chunk kc (2 KB, ld.relaxed.gpu so L1 is bypassed) into the swizzled SMEM slot and return
    whether every byte was valid (no 0xFF sentinel left).  The SMEM slot is rewritten on every poll; the
    last poll leaves the valid data there."""
    a0, a1 = _poll_load(kc, g, r0, actq, M)
    return _poll_check_store(a0, a1, kc, g, r0, sB2raw)


@cute.jit
def _b2_chunk_ready(
    kc: Int32,
    lane: Int32,
    b2_ready: cute.Pointer,
    acc2_addr: Int32,
    a2_lo0: Int32,
    b2_lo0: Int32,
    full_mbar: cute.Pointer,
    mDbg: cute.Tensor,
    mStamp: cute.Tensor,
    bidx: Int32,
):
    """act_q chunk kc is complete in the swizzled B2 tile (every lane stored its rows): make the generic-proxy
    stores visible to the tensor core, then either issue the chunk's 4 down-projection MMAs directly
    (MMA2_DIRECT; accumulate into the pre-zeroed acc2) or publish the ready bit for the MMA warp's loop."""
    if cutlass.const_expr(STAMPS):
        if lane == 0:
            mStamp[bidx * NSTAMP + 80 + kc] = _now()  # chunk staged (poll complete, before the ready-processing)
    cute.arch.fence_view_async_shared()
    cute.arch.sync_warp()
    if cutlass.const_expr(MMA2_DIRECT):
        if cutlass.const_expr(not POLL_W2GATE):
            # the chunk's W2 ring stage (pair kc // 2) must have landed before the MMAs read it
            _wait(full_mbar + (A2_STAGE0 + kc // 2), Int32(1), mDbg, Int32(10))
        a_lo = a2_lo0 + kc * Int32(A2_CHUNK_BYTES // 16)
        b_lo = b2_lo0 + kc * Int32(B_CHUNK_BYTES // 16)
        with cute.arch.elect_one():
            _umma_f8(acc2_addr, a_lo, b_lo, Int32(UMMA_IDESC_M64_N16), Int32(1))
            _umma_f8(acc2_addr, a_lo + Int32(2), b_lo + Int32(2), Int32(UMMA_IDESC_M64_N16), Int32(1))
            _umma_f8(acc2_addr, a_lo + Int32(4), b_lo + Int32(4), Int32(UMMA_IDESC_M64_N16), Int32(1))
            _umma_f8(acc2_addr, a_lo + Int32(6), b_lo + Int32(6), Int32(UMMA_IDESC_M64_N16), Int32(1))
    else:
        with cute.arch.elect_one():
            _smem_or_release(b2_ready, Int32(1) << kc)
    if cutlass.const_expr(STAMPS):
        if lane == 0:
            if cutlass.const_expr(MMA2_DIRECT):
                mStamp[bidx * NSTAMP + 68 + kc] = _now()  # chunk MMAs issued (ready-processing done)


@cute.jit
def _poll_half(kc0: Int32, kc1: Int32, g: Int32, r0: Int32, actq: cute.Pointer, M: Int32, sB2raw: cute.Pointer,
               done0: Boolean, done1: Boolean, a0, a1, b0, b1, lane: Int32, b2_ready: cute.Pointer, acc2_addr: Int32,
               a2_lo0: Int32, b2_lo0: Int32, full_mbar: cute.Pointer, mDbg: cute.Tensor, mStamp: cute.Tensor, bidx: Int32):
    """One step of the software-pipelined act_q poll: issue the NEXT round's loads for the chunks still pending
    (returned as the new in-flight set), then check/stage the round passed in (a*, b*), which was issued one step
    earlier.  The caller alternates two register sets between steps, so no moves wait on the in-flight loads."""
    z8 = (Uint32(0), Uint32(0), Uint32(0), Uint32(0), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
    na0 = z8
    na1 = z8
    nb0 = z8
    nb1 = z8
    if not done0:
        na0, na1 = _poll_load(kc0, g, r0, actq, M)
    if not done1:
        nb0, nb1 = _poll_load(kc1, g, r0, actq, M)
    if not done0:
        if _poll_check_store(a0, a1, kc0, g, r0, sB2raw):
            _b2_chunk_ready(kc0, lane, b2_ready, acc2_addr, a2_lo0, b2_lo0, full_mbar, mDbg, mStamp, bidx)
            done0 = Boolean(True)
    if not done1:
        if _poll_check_store(b0, b1, kc1, g, r0, sB2raw):
            _b2_chunk_ready(kc1, lane, b2_ready, acc2_addr, a2_lo0, b2_lo0, full_mbar, mDbg, mStamp, bidx)
            done1 = Boolean(True)
    return done0, done1, na0, na1, nb0, nb1


@cute.jit
def _spin_cycles(n: Int32):
    """Busy-wait ~n SM cycles (clock64)."""
    t0 = cute.arch.clock64()
    t = cute.arch.clock64()
    while t < t0 + Int64(n):
        t = cute.arch.clock64()


@cute.jit
def _stage_b2(
    warp_idx: Int32,
    lane: Int32,
    g: Int32,
    r0: Int32,
    actq: cute.Pointer,
    sB2raw: cute.Pointer,
    b2_ready: cute.Pointer,
    full_mbar: cute.Pointer,
    empty_mbar: cute.Pointer,
    mDbg: cute.Tensor,
    mStamp: cute.Tensor,
    bidx: Int32,
    M: Int32,
    acc2_addr: Int32,
    a2_lo0: Int32,
    b2_lo0: Int32,
    zero_mbar: cute.Pointer,
    acc2_mbar: cute.Pointer,
):
    """act_q [16, 1536] (global, L2 resident) -> swizzled SMEM B tile, warp w owning k-chunks w and w+6.

    Chunk kc (act columns [128kc, +128)) is produced by the 8 CTAs of cluster kc, each writing 16 rows of
    16 B.  The warp polls the whole 2 KB of each of its chunks (measured fastest: one L2 round trip after
    the data becomes visible, ~1.2 us after the last publish for all 12 chunks) and publishes each chunk
    to the MMA warp as soon as it is complete, independently of the other one."""
    # POLL_W2GATE: do not start polling before this CTA's W2 stages for these chunks have landed (the MMA cannot use
    # the chunk earlier, and the polls would compete with the weight stream still in flight).  Otherwise the W2 stage
    # is waited for in _b2_chunk_ready, right before the chunk's MMAs.
    if cutlass.const_expr(POLL_W2GATE):
        _wait(full_mbar + (A2_STAGE0 + warp_idx // 2), Int32(1), mDbg, Int32(10))
        _wait(full_mbar + (A2_STAGE0 + (warp_idx + NSTAGE_WARPS) // 2), Int32(1), mDbg, Int32(10))
    # the B2 tile reuses ring stages B2_STAGE0, B2_STAGE0+1: their W1 chunks must have landed AND been consumed by
    # the phase-1 MMAs before act_q bytes are staged there (an ungated poller can get here before that)
    _wait(empty_mbar + B2_STAGE0, Int32(0), mDbg, Int32(10))
    _wait(empty_mbar + (B2_STAGE0 + 1), Int32(0), mDbg, Int32(10))
    if cutlass.const_expr(MMA2_DIRECT):
        # acc2 has been zeroed by the MMA warp's accumulate=0 MMA (committed ~1 us before the first chunk lands)
        _wait(zero_mbar, Int32(0), mDbg, Int32(12))
    if cutlass.const_expr(POLL_DELAY_NS > 0):
        cute.arch.inline_ptx("nanosleep.u32 {$r0};", read_only_args=[Int32(POLL_DELAY_NS)])
    kc0 = Int32(warp_idx)
    kc1 = Int32(warp_idx + NSTAGE_WARPS)
    done0 = Boolean(False)
    done1 = Boolean(False)
    it = Int32(0)
    z8_ = (Uint32(0), Uint32(0), Uint32(0), Uint32(0), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
    a0 = z8_
    a1 = z8_
    b0 = z8_
    b1 = z8_
    c0 = z8_
    c1 = z8_
    d0 = z8_
    d1 = z8_
    if cutlass.const_expr(STAMPS):
        if lane == 0:
            mStamp[bidx * NSTAMP + 112 + warp_idx] = _now()  # first act_q poll issued
    if cutlass.const_expr(POLL_OVERLAP and POLL_DEPTH == 1 and POLL_REISSUE_FIRST):
        # first round of both chunks (the loop checks, re-issues the pending ones, then processes the ready ones)
        a0, a1 = _poll_load(kc0, g, r0, actq, M)
        b0, b1 = _poll_load(kc1, g, r0, actq, M)
    if cutlass.const_expr(POLL_OVERLAP and POLL_DEPTH >= 2):
        # Software-pipelined polling with two alternating register sets (a*, b*) / (c*, d*): every step issues the
        # next round BEFORE blocking on the previous one, so two rounds are in flight.  The two primed rounds are
        # spaced by ~RTT/2 (POLL_STAGGER_CLK) so that in steady state the polls of a chunk are evenly spaced RTT/2
        # apart: a chunk that completes at L2 is detected ~RTT/4 + RTT later on average instead of ~RTT/2 + RTT.
        a0, a1 = _poll_load(kc0, g, r0, actq, M)
        b0, b1 = _poll_load(kc1, g, r0, actq, M)
        if cutlass.const_expr(POLL_STAGGER_CLK > 0):
            _spin_cycles(Int32(POLL_STAGGER_CLK))
        while not (done0 & done1):
            it = it + Int32(1)
            done0, done1, c0, c1, d0, d1 = _poll_half(kc0, kc1, g, r0, actq, M, sB2raw, done0, done1, a0, a1, b0, b1, lane,
                                                      b2_ready, acc2_addr, a2_lo0, b2_lo0, full_mbar, mDbg, mStamp, bidx)
            if not (done0 & done1):
                done0, done1, a0, a1, b0, b1 = _poll_half(kc0, kc1, g, r0, actq, M, sB2raw, done0, done1, c0, c1, d0, d1,
                                                          lane, b2_ready, acc2_addr, a2_lo0, b2_lo0, full_mbar, mDbg, mStamp,
                                                          bidx)
    else:
        while not (done0 & done1):
            it = it + Int32(1)
            if cutlass.const_expr(POLL_SLEEP_NS > 0):
                cute.arch.inline_ptx("nanosleep.u32 {$r0};", read_only_args=[Int32(POLL_SLEEP_NS)])
            if cutlass.const_expr(POLL_OVERLAP):
                # issue both chunks' global loads first, then check/store, so the two read latencies overlap
                z8 = (Uint32(0), Uint32(0), Uint32(0), Uint32(0), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                if cutlass.const_expr(not POLL_REISSUE_FIRST):
                    # (the re-issue-first path carries the in-flight loads across iterations: never zero them here)
                    a0 = z8
                    a1 = z8
                    b0 = z8
                    b1 = z8
                if cutlass.const_expr(STAMPS):
                    # poll cadence: issue time of rounds 1..6 of warp 0 (slots 105-110)
                    if warp_idx == 0 and lane == 0:
                        if it <= Int32(6):
                            mStamp[bidx * NSTAMP + 104 + it] = _now()
                if cutlass.const_expr(POLL_REISSUE_FIRST):
                    # Check both chunks (their loads were issued before the loop / at the end of the previous
                    # iteration), RE-ISSUE the polls of the chunks still incomplete, and only then run the
                    # ready-processing of the completed ones (proxy fence, W2-stage wait, 4 tcgen05.mma issues), so
                    # the next round trip overlaps that processing instead of following it.
                    ok0 = Boolean(False)
                    ok1 = Boolean(False)
                    if not done0:
                        ok0 = _poll_check_store(a0, a1, kc0, g, r0, sB2raw)
                    if not done1:
                        ok1 = _poll_check_store(b0, b1, kc1, g, r0, sB2raw)
                    if not (done0 | ok0):
                        a0, a1 = _poll_load(kc0, g, r0, actq, M)
                    if not (done1 | ok1):
                        b0, b1 = _poll_load(kc1, g, r0, actq, M)
                    if ok0:
                        _b2_chunk_ready(kc0, lane, b2_ready, acc2_addr, a2_lo0, b2_lo0, full_mbar, mDbg, mStamp, bidx)
                        done0 = Boolean(True)
                    if ok1:
                        _b2_chunk_ready(kc1, lane, b2_ready, acc2_addr, a2_lo0, b2_lo0, full_mbar, mDbg, mStamp, bidx)
                        done1 = Boolean(True)
                else:
                    if not done0:
                        a0, a1 = _poll_load(kc0, g, r0, actq, M)
                    if not done1:
                        b0, b1 = _poll_load(kc1, g, r0, actq, M)
                    if cutlass.const_expr(STAMPS):
                        if it == Int32(1):
                            if lane == 0:
                                y = _touch(a0[0] | b0[0] | a1[7] | b1[7])
                                tr = _now()
                                if warp_idx == 0:
                                    mStamp[bidx * NSTAMP + 118] = tr + Int64(y & Uint32(0))
                                if warp_idx == 3:
                                    mStamp[bidx * NSTAMP + 127] = tr + Int64(y & Uint32(0))
                    if not done0:
                        if _poll_check_store(a0, a1, kc0, g, r0, sB2raw):
                            _b2_chunk_ready(kc0, lane, b2_ready, acc2_addr, a2_lo0, b2_lo0, full_mbar, mDbg, mStamp, bidx)
                            done0 = Boolean(True)
                    if not done1:
                        if _poll_check_store(b0, b1, kc1, g, r0, sB2raw):
                            _b2_chunk_ready(kc1, lane, b2_ready, acc2_addr, a2_lo0, b2_lo0, full_mbar, mDbg, mStamp, bidx)
                            done1 = Boolean(True)
            else:
                if not done0:
                    ok0 = _poll_chunk(kc0, g, r0, actq, sB2raw, M)
                    if cutlass.const_expr(STAMPS):
                        if it == Int32(1):
                            if lane == 0:
                                mStamp[bidx * NSTAMP + 105 + warp_idx] = _now()  # first poll of chunk kc0 returned
                    if ok0:
                        _b2_chunk_ready(kc0, lane, b2_ready, acc2_addr, a2_lo0, b2_lo0, full_mbar, mDbg, mStamp, bidx)
                        done0 = Boolean(True)
                if not done1:
                    if _poll_chunk(kc1, g, r0, actq, sB2raw, M):
                        _b2_chunk_ready(kc1, lane, b2_ready, acc2_addr, a2_lo0, b2_lo0, full_mbar, mDbg, mStamp, bidx)
                        done1 = Boolean(True)
    if cutlass.const_expr(MMA2_DIRECT):
        # both chunks' MMAs are in the tensor pipe: their completion counts one arrival on acc2_mbar
        with cute.arch.elect_one():
            tcgen05.commit(acc2_mbar)
    if cutlass.const_expr(STAMPS):
        # mDbg[0] += total while-loop iterations across all poller warps; mDbg[1] += number of poller warps.
        # avg iterations/warp = mDbg[0]/mDbg[1]; ~1.0 means the first poll already saw ready data (no waste).
        if lane == 0:
            cute.arch.atomic_add(mDbg.iterator + 0, it, sem="relaxed", scope="gpu")
            cute.arch.atomic_add(mDbg.iterator + 1, Int32(1), sem="relaxed", scope="gpu")


@cute.jit
def _poll_addrs(kc: Int32, g: Int32, r0: Int32, actq: cute.Pointer, sB2raw: cute.Pointer, M: Int32):
    """Addresses of one lane's share of act_q chunk kc (rows 4r0..4r0+3 of block g): the two 32 B global sources,
    their row predicates (only rows < M are loaded) and the four swizzled 16 B SMEM destinations.  Computed once,
    ahead of the poll gate, so nothing but the loads sits between the gate and the first poll."""
    gsrc0 = (actq + (kc * B_CHUNK_BYTES + g * BLOCK_BYTES + (4 * r0) * 16)).align(32)
    gsrc1 = (actq + (kc * B_CHUNK_BYTES + g * BLOCK_BYTES + (4 * r0 + 2) * 16)).align(32)
    p0 = Boolean(True)
    p1 = Boolean(True)
    if cutlass.const_expr(POLL_MROWS):
        p0 = (4 * r0) < M
        p1 = (4 * r0 + 2) < M
    sd0 = (sB2raw + _swz_off(4 * r0, kc * 8 + g)).align(16)
    sd1 = (sB2raw + _swz_off(4 * r0 + 1, kc * 8 + g)).align(16)
    sd2 = (sB2raw + _swz_off(4 * r0 + 2, kc * 8 + g)).align(16)
    sd3 = (sB2raw + _swz_off(4 * r0 + 3, kc * 8 + g)).align(16)
    return gsrc0, gsrc1, p0, p1, sd0, sd1, sd2, sd3


@cute.jit
def _stage_b2_one(
    kc: Int32,
    lane: Int32,
    gsrc0: cute.Pointer,
    gsrc1: cute.Pointer,
    p0: Boolean,
    p1: Boolean,
    sd0: cute.Pointer,
    sd1: cute.Pointer,
    sd2: cute.Pointer,
    sd3: cute.Pointer,
    full_mbar: cute.Pointer,
    empty_mbar: cute.Pointer,
    mDbg: cute.Tensor,
    mStamp: cute.Tensor,
    bidx: Int32,
    acc2_addr: Int32,
    a2_lo0: Int32,
    b2_lo0: Int32,
    zero_mbar: cute.Pointer,
    acc2_mbar: cute.Pointer,
):
    """POLL12 gather: this warp owns act_q chunk kc alone.  Poll it (two 32 B L2-coherent loads per lane, stored
    swizzled into the B2 tile every round; the last round leaves valid data), then fence, wait for the chunk's W2
    ring stage and issue its four down-projection MMAs into the pre-zeroed acc2, committing acc2_mbar once.

    Compared with the two-chunk loop there is no per-chunk bookkeeping between the poll gate and the first load,
    a missed round is re-polled immediately (cadence = one round trip), and the last-arriving chunk's MMAs never
    queue behind another chunk's processing in the same warp."""
    if cutlass.const_expr(not POLL_EARLY_WAITS):
        # the B2 tile reuses ring stages B2_STAGE0, B2_STAGE0+1: their W1 chunks must have been consumed by phase 1
        _wait(empty_mbar + B2_STAGE0, Int32(0), mDbg, Int32(10))
        _wait(empty_mbar + (B2_STAGE0 + 1), Int32(0), mDbg, Int32(10))
        # acc2 has been zeroed by the MMA warp's accumulate=0 MMA
        _wait(zero_mbar, Int32(0), mDbg, Int32(12))
    if cutlass.const_expr(STAMPS):
        if lane == 0:
            if kc < NSTAGE_WARPS:
                mStamp[bidx * NSTAMP + 112 + kc] = _now()  # first act_q poll issued (warps 0-5 only)
    ok = Boolean(False)
    it = Int32(0)
    while not ok:
        it = it + Int32(1)
        a0, a1, a2, a3, a4, a5, a6, a7 = _ld_relaxed_v8_pred(gsrc0, p0)
        b0, b1, b2, b3, b4, b5, b6, b7 = _ld_relaxed_v8_pred(gsrc1, p1)
        bad = (
            _has_ff_byte(a0) | _has_ff_byte(a1) | _has_ff_byte(a2) | _has_ff_byte(a3)
            | _has_ff_byte(a4) | _has_ff_byte(a5) | _has_ff_byte(a6) | _has_ff_byte(a7)
            | _has_ff_byte(b0) | _has_ff_byte(b1) | _has_ff_byte(b2) | _has_ff_byte(b3)
            | _has_ff_byte(b4) | _has_ff_byte(b5) | _has_ff_byte(b6) | _has_ff_byte(b7)
        )
        _st_shared_v4(sd0, a0, a1, a2, a3)
        _st_shared_v4(sd1, a4, a5, a6, a7)
        _st_shared_v4(sd2, b0, b1, b2, b3)
        _st_shared_v4(sd3, b4, b5, b6, b7)
        if cutlass.const_expr(STAMPS):
            if it == Int32(1):
                if lane == 0:
                    if kc < NSTAGE_WARPS:
                        y = _touch(a0 | b7)
                        mStamp[bidx * NSTAMP + 105 + kc] = _now() + Int64(y & Uint32(0))  # first poll returned
        ok = not cute.arch.vote_any_sync(bad)
    if cutlass.const_expr(STAMPS):
        if lane == 0:
            mStamp[bidx * NSTAMP + 80 + kc] = _now()  # chunk staged
    cute.arch.fence_view_async_shared()
    cute.arch.sync_warp()
    # the chunk's W2 ring stage (pair kc // 2) must have landed before the MMAs read it
    _wait(full_mbar + (A2_STAGE0 + kc // 2), Int32(1), mDbg, Int32(10))
    a_lo = a2_lo0 + kc * Int32(A2_CHUNK_BYTES // 16)
    b_lo = b2_lo0 + kc * Int32(B_CHUNK_BYTES // 16)
    with cute.arch.elect_one():
        _umma_f8(acc2_addr, a_lo, b_lo, Int32(UMMA_IDESC_M64_N16), Int32(1))
        _umma_f8(acc2_addr, a_lo + Int32(2), b_lo + Int32(2), Int32(UMMA_IDESC_M64_N16), Int32(1))
        _umma_f8(acc2_addr, a_lo + Int32(4), b_lo + Int32(4), Int32(UMMA_IDESC_M64_N16), Int32(1))
        _umma_f8(acc2_addr, a_lo + Int32(6), b_lo + Int32(6), Int32(UMMA_IDESC_M64_N16), Int32(1))
    with cute.arch.elect_one():
        tcgen05.commit(acc2_mbar)
    if cutlass.const_expr(STAMPS):
        if lane == 0:
            mStamp[bidx * NSTAMP + 68 + kc] = _now()  # chunk MMAs issued
            cute.arch.atomic_add(mDbg.iterator + 0, it, sem="relaxed", scope="gpu")
            cute.arch.atomic_add(mDbg.iterator + 1, Int32(1), sem="relaxed", scope="gpu")


@cute.jit
def _mma2_loop(
    warp_idx: Int32,
    lane: Int32,
    acc_base: cute.Pointer,
    tiled_mma2: cute.TiledMma,
    acc2: cute.Tensor,
    tCrA2: cute.Tensor,
    tCrB2: cute.Tensor,
    sRing: cute.Pointer,
    sB2raw: cute.Pointer,
    full_mbar: cute.Pointer,
    b2_ready: cute.Pointer,
    acc2_mbar: cute.Pointer,
    mDbg: cute.Tensor,
    mStamp: cute.Tensor,
    bidx: Int32,
):
    """MMA warp, FFN_MMA2_DIRECT=0: down-projection MMAs in act_q chunk arrival order from the ready bitmask."""
    if cutlass.const_expr(True):
        _rpush("m_a2_wait")
        for p in cutlass.range_constexpr(A2_PAIRS):
            _wait(full_mbar + (A2_STAGE0 + p), Int32(1), mDbg, Int32(5))
        _rpop()
        if cutlass.const_expr(STAMPS):
            if lane == 0:
                mStamp[bidx * NSTAMP + 67] = _now()  # W2 seen by the MMA warp
        # Chunks are consumed in arrival order.  One MMA body indexed by the selected chunk keeps the SMEM
        # descriptors out of long-lived registers (an unrolled per-chunk body pushed the kernel to 255 registers
        # + spills); a single acquire load of the ready mask replaces 12 mbarrier tests per poll.
        if cutlass.const_expr(LEAN_MMA2):
            # one lane runs the whole loop: poll the ready mask, pick the highest ready chunk with bfind, and
            # issue its 4 MMAs from descriptors advanced by adds (A2 chunk pitch 8 KB, B2 chunk pitch 2 KB,
            # k-block pitch 32 B; descriptor start addresses are in 16 B units)
            # Warp-converged loop (all values warp-uniform -> uniform datapath); every ready chunk seen by one
            # acquire load is drained before the mask is re-read.
            acc2_addr = Int32((acc_base + 16).toint())
            a_lo0 = _umma_desc_lo(Int32((sRing + A2_RING_OFF).toint()))
            b_lo0 = _umma_desc_lo(Int32(sB2raw.toint()))
            issued = Int32(0)
            accum = Int32(0)
            avail = _smem_ld_acquire(b2_ready)
            while issued != Int32((1 << KC2) - 1):
                if cutlass.const_expr(MMA2_POLL_SLEEP > 0):
                    if avail == Int32(0):
                        cute.arch.inline_ptx("nanosleep.u32 {$r0};", read_only_args=[Int32(MMA2_POLL_SLEEP)])
                if avail != Int32(0):
                    sel = _bfind(avail)
                    if cutlass.const_expr(STAMPS):
                        if accum == Int32(0):
                            if lane == 0:
                                mStamp[bidx * NSTAMP + 6] = _now()  # first down chunk issued
                    if cutlass.const_expr(MMA2_LOOKAHEAD):
                        nxt = _smem_ld_acquire(b2_ready)  # next poll in flight during the MMA issue
                    a_lo = a_lo0 + sel * Int32(A2_CHUNK_BYTES // 16)
                    b_lo = b_lo0 + sel * Int32(B_CHUNK_BYTES // 16)
                    with cute.arch.elect_one():
                        _umma_f8(acc2_addr, a_lo, b_lo, Int32(UMMA_IDESC_M64_N16), accum)
                        _umma_f8(acc2_addr, a_lo + Int32(2), b_lo + Int32(2), Int32(UMMA_IDESC_M64_N16), Int32(1))
                        _umma_f8(acc2_addr, a_lo + Int32(4), b_lo + Int32(4), Int32(UMMA_IDESC_M64_N16), Int32(1))
                        _umma_f8(acc2_addr, a_lo + Int32(6), b_lo + Int32(6), Int32(UMMA_IDESC_M64_N16), Int32(1))
                    accum = Int32(1)
                    issued = issued | (Int32(1) << sel)
                    if cutlass.const_expr(STAMPS):
                        if lane == 0:
                            mStamp[bidx * NSTAMP + 68 + sel] = _now()  # chunk sel MMAs issued
                    if cutlass.const_expr(MMA2_LOOKAHEAD):
                        avail = nxt & (~issued)
                    else:
                        avail = avail & (~issued)
                else:
                    avail = _smem_ld_acquire(b2_ready) & (~issued)
            with cute.arch.elect_one():
                tcgen05.commit(acc2_mbar)
        else:
            issued = Int32(0)
            first = Int32(1)
            while issued != Int32((1 << KC2) - 1):
                avail = _smem_ld_acquire(b2_ready) & (~issued)
                if avail != Int32(0):
                    sel = Int32(0)
                    for kc in cutlass.range_constexpr(1, KC2):
                        if (avail & Int32(1 << kc)) != Int32(0):
                            sel = Int32(kc)
                    if cutlass.const_expr(STAMPS):
                        if first == Int32(1):
                            if lane == 0:
                                mStamp[bidx * NSTAMP + 6] = _now()  # first down chunk issued
                    _rpush("m_issue")
                    for kb in cutlass.range_constexpr(4):
                        if kb == 0:
                            tiled_mma2.set(tcgen05.Field.ACCUMULATE, first == 0)
                        else:
                            tiled_mma2.set(tcgen05.Field.ACCUMULATE, True)
                        cute.gemm(
                            tiled_mma2,
                            acc2,
                            tCrA2[(None, None, kb, sel)],
                            tCrB2[(None, None, kb, sel)],
                            acc2,
                        )
                    first = Int32(0)
                    issued = issued | (Int32(1) << sel)
                    if cutlass.const_expr(STAMPS):
                        if lane == 0:
                            mStamp[bidx * NSTAMP + 68 + sel] = _now()  # chunk sel MMAs issued
                    _rpop()
            with cute.arch.elect_one():
                tcgen05.commit(acc2_mbar)


@cute.kernel
def ffn_kernel(
    # Parameter order = constant-bank layout.  The small pointers every warp touches at entry come first so they share
    # the first constant-cache lines (each distinct line is a cold miss after the harness's L2 flush); the 128 B
    # tensor maps and copy atoms follow.
    mS1i: cute.Tensor,
    mS1w: cute.Tensor,
    mS2i: cute.Tensor,
    mS2w: cute.Tensor,
    parity: Int32,
    mPre: cute.Tensor,
    mActQ: cute.Tensor,
    mOut: cute.Tensor,
    mDbg: cute.Tensor,
    mStamp: cute.Tensor,
    mW1raw: cute.Tensor,
    mW2raw: cute.Tensor,
    tiled_mma1: cute.TiledMma,
    tma_atom_a1: cute.CopyAtom,
    mA1: cute.Tensor,
    tiled_mma2: cute.TiledMma,
    tma_atom_a2: cute.CopyAtom,
    mA2: cute.Tensor,
    M: cutlass.Constexpr,
    a1_layout: cute.ComposedLayout,
    b1_layout: cute.ComposedLayout,
    a2_layout: cute.ComposedLayout,
    b2_layout: cute.ComposedLayout,
):
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()
    lane = tidx % 32
    if cutlass.const_expr(STAMPS):
        t_start = cute.arch.globaltimer()  # slot 0: globaltimer anchor (cross-CTA alignment, 256 ns quantum on sm103)
        t_start_clk = cute.arch.clock64()  # slot 22: SM clock anchor for the fine-grained stamps
        # store the anchors right away: kept live to the end of the kernel, the clock value was clobbered by
        # register reuse in ptxas' output (the SASS reused its register for a later per-chunk stamp)
        if warp_idx == PRODUCER_WARP and lane == 0:
            mStamp[bidx * NSTAMP + 0] = t_start
            mStamp[bidx * NSTAMP + 22] = t_start_clk
        t_a = Int64(0)  # generic per-warp stamps, written out at the end of each warp's work
        t_b = Int64(0)
        t_c = Int64(0)
        t_d = Int64(0)
        t_e = Int64(0)
        t_f = Int64(0)
        t_p0 = Int64(0)  # prologue: init fence done
        t_p1 = Int64(0)  # prologue: cluster arrive done
        t_p2 = Int64(0)  # prologue: descriptors prefetched
        t_p3 = Int64(0)  # prologue: first TMA issued
    cl = bidx // CLUSTER  # cluster index: intermediate columns [128*cl, +128)
    part = rank // 4  # 0: gate rows, 1: up rows
    ks = rank % 4  # K split of phase 1
    m_tile1 = cl + NCL * part  # 128-row tile of gate_up_weight
    k_base1 = ks * KC1  # first 128-wide k-chunk of this CTA
    m_tile2 = cl * CLUSTER + rank  # 64-row tile of down_weight
    actq_rep = bidx % ACTQ_REPLICAS  # the replica this CTA polls
    actq_pub = mActQ.iterator + (parity * ACTQ_REPLICAS) * ACTQ_ELEMS  # this call's replica 0 (publish writes all R)
    actq = actq_pub + actq_rep * ACTQ_ELEMS  # this call's act_q buffer (polled replica)
    actq_other = mActQ.iterator + ((1 - parity) * ACTQ_REPLICAS) * ACTQ_ELEMS  # replica 0 of the other parity (re-armed)

    # ------------------------------------------------------------------ shared memory
    smem = utils.SmemAllocator()
    storage = smem.allocate(SharedStorage)
    sRing = smem.allocate_array(Int8, STAGES * STAGE_BYTES, byte_alignment=1024)
    sB1raw = smem.allocate_array(Int8, KC1 * B_CHUNK_BYTES, byte_alignment=1024)
    sRed = smem.allocate_array(Float32, CLUSTER * RED_SLICE_FLOATS, byte_alignment=128)  # [slice][tok][col]
    # act_q publish staging [16 rows][16 B]: lives in ring stage PUB_STAGE, which is idle once this CTA's phase-1
    # MMAs have completed (the SMEM budget is exactly 227 KB without it)
    sPub = cute.recast_ptr(sRing + PUB_RING_OFF, dtype=Float8E4M3FN)

    sA1 = cute.make_tensor(cute.recast_ptr(sRing, a1_layout.inner, dtype=Float8E4M3FN), a1_layout.outer)
    sA2 = cute.make_tensor(
        cute.recast_ptr(sRing + A2_RING_OFF, a2_layout.inner, dtype=Float8E4M3FN), a2_layout.outer
    )
    sB1 = cute.make_tensor(cute.recast_ptr(sB1raw, b1_layout.inner, dtype=Float8E4M3FN), b1_layout.outer)
    sB2raw = sRing + B2_RING_OFF
    sB2 = cute.make_tensor(cute.recast_ptr(sB2raw, b2_layout.inner, dtype=Float8E4M3FN), b2_layout.outer)

    full_mbar = storage.full_mbar.data_ptr()
    empty_mbar = storage.empty_mbar.data_ptr()
    b1_mbar = storage.b1_mbar.data_ptr()
    b2_ready = storage.b2_ready.data_ptr()
    xchg_mbar = storage.xchg_mbar.data_ptr()
    poll_mbar = storage.poll_mbar.data_ptr()
    acc1_mbar = storage.acc1_mbar.data_ptr()
    acc2_mbar = storage.acc2_mbar.data_ptr()
    zero_mbar = storage.zero_mbar.data_ptr()

    # ------------------------------------------------------------------ TMA / MMA partitions
    # (128, TK, RestM, RestK) tiles of gate_up_weight
    gA1 = cute.local_tile(mA1, (128, TK), (None, None))
    thr_mma1 = tiled_mma1.get_slice(0)
    tCgA1 = thr_mma1.partition_A(gA1)
    tAsA1, tAgA1 = cpasync.tma_partition(
        tma_atom_a1, 0, cute.make_layout(1), cute.group_modes(sA1, 0, 3), cute.group_modes(tCgA1, 0, 3)
    )
    # (64, TK, RestM, RestK) tiles of down_weight
    gA2 = cute.local_tile(mA2, (64, TK), (None, None))
    thr_mma2 = tiled_mma2.get_slice(0)
    tCgA2 = thr_mma2.partition_A(gA2)
    tAsA2, tAgA2 = cpasync.tma_partition(
        tma_atom_a2, 0, cute.make_layout(1), cute.group_modes(sA2, 0, 3), cute.group_modes(tCgA2, 0, 3)
    )

    # ------------------------------------------------------------------ parameter touch (first instructions)
    if cutlass.const_expr(PARAM_TOUCH):
        if warp_idx == PRODUCER_WARP:
            pt = (
                Uint32(Int32(mW1raw.iterator.toint())) ^ Uint32(Int32(mW2raw.iterator.toint()))
                ^ Uint32(Int32(mPre.iterator.toint())) ^ Uint32(Int32(mActQ.iterator.toint()))
                ^ Uint32(Int32(mOut.iterator.toint())) ^ Uint32(Int32(mDbg.iterator.toint()))
                ^ Uint32(Int32(mStamp.iterator.toint())) ^ Uint32(Int32(mS1i.iterator.toint()))
                ^ Uint32(Int32(mS1w.iterator.toint())) ^ Uint32(Int32(mS2i.iterator.toint()))
                ^ Uint32(Int32(mS2w.iterator.toint())) ^ Uint32(parity)
            )
            pt = _touch(pt)
            if pt == Uint32(0x7FC0FFEE):
                mDbg[15] = Int32(1)
    # ------------------------------------------------------------------ descriptor prefetch (first instructions)
    if cutlass.const_expr(DESC_PREFETCH_EARLY):
        if warp_idx == PRODUCER_WARP:
            cpasync.prefetch_descriptor(tma_atom_a1)
            cpasync.prefetch_descriptor(tma_atom_a2)
    # ------------------------------------------------------------------ TLB warm-up (first instructions)
    if cutlass.const_expr(TLB_WARM):
        if warp_idx == TLB_WARM_WARP:
            # one L2 prefetch per page this CTA touches: W1 tile (first/middle/last row), W2 tile (first/last row),
            # hidden (first/last token row of our 64 columns), the other act_q parity buffer, the four scales.
            # Issued by the (otherwise idle) MMA warp: from the producer warp the cold-page prefetches delayed its
            # own TMA issue by 0.75 us (the SM's memory queue is FIFO-ish across the page walks)
            w1_base = mW1raw.iterator + (m_tile1 * 128 * HID + k_base1 * TK)
            w2_base = mW2raw.iterator + (m_tile2 * 64 * INTER)
            out_base = mOut.iterator + (cl * 512 + rank * 64)
            if lane == 0:
                _prefetch_l2(w1_base)
            if lane == 1:
                _prefetch_l2(w1_base + 64 * HID)
            if lane == 2:
                _prefetch_l2(w1_base + 127 * HID)
            if lane == 3:
                _prefetch_l2(w2_base)
            if lane == 4:
                _prefetch_l2(w2_base + 63 * INTER)
            if lane == 5:
                _prefetch_l2(out_base)
            if lane == 6:
                _prefetch_l2(out_base + (M - 1) * HID)
            if lane == 7:
                _prefetch_l2(actq_other + bidx * BLOCK_BYTES)
            if lane == 8:
                _prefetch_l2(mS1i.iterator)
            if lane == 9:
                _prefetch_l2(mS1w.iterator)
            if lane == 10:
                _prefetch_l2(mS2i.iterator)
            if lane == 11:
                _prefetch_l2(mS2w.iterator)

    # ------------------------------------------------------------------ barrier init
    if cutlass.const_expr(TMA_FIRST):
        # split the ~40 serial inits: the producer initializes only the 12 W1 full barriers and goes straight
        # to the TMA issue; the (otherwise idle) MMA warp initializes everything else before the init barrier
        if warp_idx == PRODUCER_WARP:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(STAGES):
                    cute.arch.mbarrier_init(full_mbar + i, 1)
        if warp_idx == MMA_WARP:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(STAGES):
                    cute.arch.mbarrier_init(empty_mbar + i, 1)
                for i in cutlass.range_constexpr(CHUNKS_PER_WARP):
                    cute.arch.mbarrier_init(b1_mbar + i, NSTAGE_WARPS)
                cute.arch.inline_ptx("st.shared.b32 [{$r0}], {$r1};", read_only_args=[b2_ready.toint(), Int32(0)])
                cute.arch.mbarrier_init(xchg_mbar, 1)
                for i in cutlass.range_constexpr(NSTAGE_WARPS * CHUNKS_PER_WARP):
                    cute.arch.mbarrier_init(poll_mbar + i, 1)
                cute.arch.mbarrier_init(acc1_mbar, 1)
                cute.arch.mbarrier_init(acc2_mbar, ACC2_ARRIVALS)
                cute.arch.mbarrier_init(zero_mbar, 1)
    elif warp_idx == PRODUCER_WARP:
        if cutlass.const_expr(PAR_INIT):
            # spread the ~39 single-count mbarrier inits across the producer warp's lanes (one lane per
            # barrier) so the prologue does not serialize on one elected lane before the first W1 TMA
            if lane < STAGES:
                cute.arch.mbarrier_init(full_mbar + lane, 1)
                cute.arch.mbarrier_init(empty_mbar + lane, 1)
            if STAGES <= lane and lane < STAGES + CHUNKS_PER_WARP:
                cute.arch.mbarrier_init(b1_mbar + (lane - STAGES), NSTAGE_WARPS)
            if lane == STAGES + KC1:
                cute.arch.mbarrier_init(xchg_mbar, 1)
                for i in cutlass.range_constexpr(NSTAGE_WARPS * CHUNKS_PER_WARP):
                    cute.arch.mbarrier_init(poll_mbar + i, 1)
            if lane == STAGES + KC1 + 1:
                cute.arch.mbarrier_init(acc1_mbar, 1)
            if lane == STAGES + KC1 + 2:
                cute.arch.mbarrier_init(acc2_mbar, ACC2_ARRIVALS)
                cute.arch.mbarrier_init(zero_mbar, 1)
            if lane == STAGES + KC1 + 3:
                cute.arch.inline_ptx("st.shared.b32 [{$r0}], {$r1};", read_only_args=[b2_ready.toint(), Int32(0)])
        else:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(STAGES):
                    cute.arch.mbarrier_init(full_mbar + i, 1)
                    cute.arch.mbarrier_init(empty_mbar + i, 1)
                for i in cutlass.range_constexpr(CHUNKS_PER_WARP):
                    cute.arch.mbarrier_init(b1_mbar + i, NSTAGE_WARPS)
                cute.arch.inline_ptx("st.shared.b32 [{$r0}], {$r1};", read_only_args=[b2_ready.toint(), Int32(0)])
                cute.arch.mbarrier_init(xchg_mbar, 1)
                for i in cutlass.range_constexpr(NSTAGE_WARPS * CHUNKS_PER_WARP):
                    cute.arch.mbarrier_init(poll_mbar + i, 1)
                cute.arch.mbarrier_init(acc1_mbar, 1)
                cute.arch.mbarrier_init(acc2_mbar, ACC2_ARRIVALS)
                cute.arch.mbarrier_init(zero_mbar, 1)
    if cutlass.const_expr(TMA_FIRST and PRODUCER_FENCE != "cluster"):
        if warp_idx == PRODUCER_WARP:
            if cutlass.const_expr(PRODUCER_FENCE == "proxy"):
                cute.arch.fence_view_async_shared()  # fence.proxy.async.shared::cta
        else:
            cute.arch.mbarrier_init_fence()
    else:
        cute.arch.mbarrier_init_fence()
    if cutlass.const_expr(STAMPS):
        t_p0 = _now()

    # Barrier-init handoff without a block-wide bar.sync: the producer arrives (non-blocking) right after the
    # init fence and goes on to issue TMA; everyone else waits here.  (A bar.sync placed after the cold
    # activation loads below would wait for those loads and delay the TMA issue by ~1 us.)
    init_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=THREADS)
    tma0_bar = pipeline.NamedBarrier(barrier_id=7, num_threads=(NSTAGE_WARPS + 1) * 32)  # producer issued TMA kc0
    if cutlass.const_expr(LOADS_AFTER_INIT):
        # handoff FIRST: the staging warps' loads below then sit behind a real bar.sync in their own block (see the
        # LOADS_AFTER_INIT note); the producer arrives and goes on to the TMA issue without touching them
        if warp_idx == PRODUCER_WARP:
            if cutlass.const_expr(not PRODUCER_ARRIVE_LATE):
                init_bar.arrive()
        else:
            init_bar.arrive_and_wait()
            if cutlass.const_expr(STAMPS):
                if warp_idx == 0 and lane == 0:
                    mStamp[bidx * NSTAMP + 102] = _now()  # init barrier passed

    # ------------------------------------------------------------------ activation loads (before the TMA flood)
    # warp w < 6 owns k-chunks w and w+6; lane l covers rows l//8 + 4j (j<4), 16B group l%8.
    g = lane % 8
    r0 = lane // 8
    if cutlass.const_expr(LOADS_AFTER_TMA0):
        if warp_idx < NSTAGE_WARPS:
            tma0_bar.arrive_and_wait()
    atom_bf16x8 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
    rPre = cute.make_rmem_tensor(cute.make_layout((16, 4, CHUNKS_PER_WARP)), BFloat16)
    rPreW = cute.make_tensor(cute.recast_ptr(rPre.iterator, dtype=Uint32), cute.make_layout((8, 4, CHUNKS_PER_WARP)))
    s1i = Float32(1.0)
    s1w = Float32(1.0)
    s2i = Float32(1.0)
    s2w = Float32(1.0)
    inv1 = Float32(1.0)
    inv2 = Float32(1.0)
    if cutlass.const_expr(SCALES_FIRST and not LOADS_AFTER_INIT):
        if warp_idx < NSTAGE_WARPS:
            s1i = mS1i[0]
            s1w = mS1w[0]
            s2i = mS2i[0]
            s2w = mS2w[0]
    if warp_idx < NSTAGE_WARPS:
        _rpush("c_b1_ld")
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()  # pre / scales / act_q / hidden belong to this call only after this
        if cutlass.const_expr(SCALES_FIRST and LOADS_AFTER_INIT):
            # inside the (non-if-converted) staging block: the producer warp neither executes these loads predicated
            # off nor waits for the constant-cache lines of their pointers
            s1i = mS1i[0]
            s1w = mS1w[0]
            s2i = mS2i[0]
            s2w = mS2w[0]
        for j in cutlass.range_constexpr(CHUNKS_PER_WARP):
            kc = warp_idx + NSTAGE_WARPS * j
            for q in cutlass.range_constexpr(4):
                row = r0 + 4 * q
                if cutlass.const_expr(REAL_ROWS):
                    # predicated 16 B load (zeros for padded rows); an `if row < M: cute.copy` was lowered to four
                    # scalar 32-bit loads
                    col = ks * (HID // 4) + kc * TK + 16 * g
                    if cutlass.const_expr(TEST_SPREAD):
                        col = (col + cl * 512) % HID
                    do_ld = row < M
                    if cutlass.const_expr(TEST_ONELOAD):
                        do_ld = do_ld & (q == 0) & (j == 0)
                    if cutlass.const_expr(LD16):
                        w0, w1, w2, w3 = _ld_pred_v4((mPre.iterator + (row * HID + col)).align(32), do_ld)
                        w4, w5, w6, w7 = _ld_pred_v4((mPre.iterator + (row * HID + col + 8)).align(16), do_ld)
                    else:
                        w0, w1, w2, w3, w4, w5, w6, w7 = _ld_pred_v8(
                            (mPre.iterator + (row * HID + col)).align(32), do_ld
                        )
                    rPreW[(0, q, j)] = w0
                    rPreW[(1, q, j)] = w1
                    rPreW[(2, q, j)] = w2
                    rPreW[(3, q, j)] = w3
                    rPreW[(4, q, j)] = w4
                    rPreW[(5, q, j)] = w5
                    rPreW[(6, q, j)] = w6
                    rPreW[(7, q, j)] = w7
                else:
                    row_ld = cutlass.min(row, M - 1)  # padded rows load a valid (ignored) row
                    gV = cute.make_tensor(
                        (mPre.iterator + (row_ld * HID + ks * (HID // 4) + kc * TK + 16 * g)).align(32),
                        cute.make_layout(16),
                    )
                    cute.copy(atom_bf16x8, gV, rPre[(None, q, j)])
        # pull this warp's act_q lines (2 chunks x 16 rows x 128 B) into L2 now, so the later publish
        # stores and polling loads hit L2 instead of taking cold DRAM round trips
        if cutlass.const_expr(PREFETCH_ACTQ and not PREFETCH_ACTQ_LATE):
            _prefetch_l2(actq + ((warp_idx + NSTAGE_WARPS * (lane // 16)) * B_CHUNK_BYTES + (lane % 16) * 128))
        if cutlass.const_expr(LOADS_AFTER_INIT):
            if cutlass.const_expr(not SCALES_FIRST):
                s1i = mS1i[0]
                s1w = mS1w[0]
                s2i = mS2i[0]
                s2w = mS2w[0]
            inv1 = Float32(1.0) / s1i
            inv2 = Float32(1.0) / s2i
        _rpop()
    if cutlass.const_expr(STAMPS):
        # profiling (warp 0 only, values kept in registers and stored at the end): first / last activation word
        # arrived (opaque dependency, then the clock)
        t_ld0 = Int64(0)
        t_ld1 = Int64(0)
        t_cvt0 = Int64(0)
        t_fen0 = Int64(0)
        if warp_idx == 0:
            y0 = _touch(rPreW[(0, 0, 0)])
            t_ld0 = _now()
            y1 = _touch(rPreW[(7, 3, CHUNKS_PER_WARP - 1)])
            t_ld1 = _now()
            if (y0 ^ y1) == Uint32(0x7FC0FFEE):
                mStamp[bidx * NSTAMP + 111] = t_ld1
    # the four scales are read here as well: a load issued after the TMA flood starts waits behind the
    # whole 192 KB of queued weight requests of this SM (~3.5 us), which would stall the quantization
    if cutlass.const_expr(not SCALES_FIRST and not LOADS_AFTER_INIT):
        if warp_idx < NSTAGE_WARPS:
            s1i = mS1i[0]
            s1w = mS1w[0]
            s2i = mS2i[0]
            s2w = mS2w[0]

    if cutlass.const_expr(not LOADS_AFTER_INIT):
        inv1 = Float32(1.0) / s1i
        inv2 = Float32(1.0) / s2i

    if cutlass.const_expr(CVT_EARLY):
        # the first round needs no barrier (only its mbarrier arrive does), so stage it before the handoff
        if warp_idx < NSTAGE_WARPS:
            last0 = _cvt_round(0, warp_idx, r0, g, M, inv1, rPre, sB1raw)
            if cutlass.const_expr(STAMPS):
                t_cvt0 = _now()
            if cutlass.const_expr(CVT_ORDER):
                for q in cutlass.range_constexpr(4):
                    for i in cutlass.range_constexpr(8):
                        rPreW[(i, q, 1)] = _dep(rPreW[(i, q, 1)], last0)

    if cutlass.const_expr(not LOADS_AFTER_INIT):
        if warp_idx == PRODUCER_WARP:
            if cutlass.const_expr(not PRODUCER_ARRIVE_LATE):
                init_bar.arrive()
        else:
            init_bar.arrive_and_wait()
            if cutlass.const_expr(STAMPS):
                t_ib = _now()  # init barrier passed
                if warp_idx == 0 and lane == 0:
                    mStamp[bidx * NSTAMP + 102] = t_ib
    # cluster phase 0: every CTA of the cluster is running with initialized barriers (needed before DSMEM traffic)
    if cutlass.const_expr(not LATE_CLUSTER_ARRIVE):
        cute.arch.cluster_arrive_relaxed()
    if cutlass.const_expr(STAMPS):
        t_p1 = _now()

    # TMEM address handoff: warps 0-3 (+ warps 4-5 when they issue down MMAs themselves) + the MMA warp
    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=(NPOLL_WARPS if MMA2_DIRECT else 4) * 32 + 32)
    tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=160)  # epilogue done -> MMA warp frees TMEM
    pub_bar = pipeline.NamedBarrier(barrier_id=5, num_threads=NPOLL_WARPS * 32)  # act_q published -> polling may start
    pub_xfer_bar = pipeline.NamedBarrier(barrier_id=6, num_threads=128)  # warps 0-3: act_q block staged in SMEM -> warp 0 stores it
    tmem = utils.TmemAllocator(
        storage.tmem_holding.data_ptr(), barrier_for_retrieve=tmem_bar, allocator_warp_id=MMA_WARP
    )

    # ------------------------------------------------------------------ MMA fragments
    tCrA1 = tiled_mma1.make_fragment_A(sA1)
    tCrB1 = tiled_mma1.make_fragment_B(sB1)
    tCrA2 = tiled_mma2.make_fragment_A(sA2)
    tCrB2 = tiled_mma2.make_fragment_B(sB2)
    acc1_fake = tiled_mma1.make_fragment_C(tiled_mma1.partition_shape_C((128, NTOK)))
    acc2_fake = tiled_mma2.make_fragment_C(tiled_mma2.partition_shape_C((64, NTOK)))

    atom_u8x16 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Uint8, num_bits_per_copy=128)

    # ================================================================== TMA producer warp
    if warp_idx == PRODUCER_WARP:
        if cutlass.const_expr(not DESC_PREFETCH_EARLY):
            cpasync.prefetch_descriptor(tma_atom_a1)
            cpasync.prefetch_descriptor(tma_atom_a2)
        # L2 cache-policy operand for every weight TMA load (see L2_POLICY; without an explicit policy the DSL 4.6.0
        # emits `.L2::cache_hint` with a zero policy operand, which behaves like evict_normal / evict_first here)
        l2pol = _l2_policy()
        if cutlass.const_expr(STAMPS):
            t_p2 = _now()
        _rpush("p_tma1")
        if cutlass.const_expr(TMA_UNROLL):
            if cutlass.const_expr(W1_PACE_CLK > 0):
                t_pace0 = cute.arch.clock64()
            for kc in cutlass.range_constexpr(KC1):
                if cutlass.const_expr(W1_AHEAD > 0 and kc >= W1_AHEAD):
                    _wait(full_mbar + (kc - W1_AHEAD), Int32(0), mDbg, Int32(9))
                if cutlass.const_expr(W1_PACE_CLK > 0 and kc >= W1_PACE_FIRST):
                    t_target = t_pace0 + Int64((kc - W1_PACE_FIRST + 1) * W1_PACE_CLK)
                    t_cur = cute.arch.clock64()
                    while t_cur < t_target:
                        t_cur = cute.arch.clock64()
                if cutlass.const_expr(W1_GATE_FIRST > 0 and kc == W1_GATE_FIRST):
                    _wait(full_mbar + 0, Int32(0), mDbg, Int32(9))  # chunk 0 landed: release the rest of the flood
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + kc, STAGE_BYTES)
                _tma_load(tma_atom_a1, tAgA1[(None, m_tile1, k_base1 + kc)], tAsA1[(None, kc)], full_mbar + kc, l2pol)
                if cutlass.const_expr(STAMPS and kc == 0):
                    t_p3 = _now()
                if cutlass.const_expr(LOADS_AFTER_TMA0 and kc == 0):
                    tma0_bar.arrive()  # the staging warps may issue their loads now
        else:
            for kc in cutlass.range(KC1, unroll=1):
                if cutlass.const_expr(W1_AHEAD > 0):
                    if kc >= W1_AHEAD:
                        _wait(full_mbar + (kc - W1_AHEAD), Int32(0), mDbg, Int32(9))
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + kc, STAGE_BYTES)
                _tma_load(tma_atom_a1, tAgA1[(None, m_tile1, k_base1 + kc)], tAsA1[(None, kc)], full_mbar + kc, l2pol)
                if cutlass.const_expr(STAMPS):
                    if kc == 0:
                        t_p3 = _now()
        _rpop()
        if cutlass.const_expr(STAMPS):
            t_a = _now()  # W1 TMA issued
        if cutlass.const_expr(PRODUCER_ARRIVE_LATE):
            init_bar.arrive()  # the W1 flood is in flight; release the staging / MMA warps' init barrier now
        if cutlass.const_expr(LATE_CLUSTER_ARRIVE):
            cute.arch.cluster_arrive_relaxed()
        if cutlass.const_expr(PREFETCH_ACTQ and PREFETCH_ACTQ_LATE):
            # act_q L2 prefetch (192 lines) issued behind the W1 flood instead of ahead of it
            for i in cutlass.range_constexpr(6):
                _prefetch_l2(actq + ((i * 32 + lane) * 128))
        # phase-2 A tile: 6 ring loads of two 8 KB chunks, into stages phase 1 has consumed
        _rpush("p_tma2")
        if cutlass.const_expr(STAMPS and STAMPS_W1LAND):
            # profiling only: per-chunk W1 landing times (chunks 0..W2_AFTER in order; the rest after the W2 issue).
            # These stages have not been re-armed for W2 yet, so parity 0 is unambiguous.
            # (this delays the W2 issue until all W1 chunks landed: in the cold-L2 harness that is ON the critical
            # path, so FFN_STAMPS_W1LAND=0 (default) keeps the W2 issue faithful and records no per-chunk landings)
            for kc in cutlass.range_constexpr(KC1):
                _wait(full_mbar + kc, Int32(0), mDbg, Int32(9))
                if lane == 0:
                    mStamp[bidx * NSTAMP + 36 + kc] = _now()
        if cutlass.const_expr(W2_AFTER == 99):
            # DIAGNOSTIC: issue W2 only after this CTA's reduce-scatter has landed (is the exchange's DSMEM bulk traffic
            # queued behind the in-flight W2 TMA loads in the SM's async-copy engine?)
            _wait(xchg_mbar, Int32(0), mDbg, Int32(8))
        elif cutlass.const_expr(W2_AFTER >= KC1):
            # issue W2 only once phase 1's MMAs are done (its SMEM writes would compete with the MMA operand reads)
            _wait(acc1_mbar, Int32(0), mDbg, Int32(8))
        elif cutlass.const_expr(W2_AFTER > 0):
            # hold the down-weight requests back until W1 chunk W2_AFTER of this CTA has landed, so they do not
            # compete in the DRAM queues with the still-pending W1 requests (phase 1 is the critical path)
            _wait(full_mbar + W2_AFTER, Int32(0), mDbg, Int32(8))
        for p in cutlass.range(A2_PAIRS, unroll=1):
            _wait(empty_mbar + (A2_STAGE0 + p), Int32(0), mDbg, Int32(4))
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + (A2_STAGE0 + p), STAGE_BYTES)
            _tma_load(tma_atom_a2, tAgA2[(None, m_tile2, 2 * p)], tAsA2[(None, 2 * p)], full_mbar + (A2_STAGE0 + p), l2pol)
            _tma_load(tma_atom_a2, tAgA2[(None, m_tile2, 2 * p + 1)], tAsA2[(None, 2 * p + 1)], full_mbar + (A2_STAGE0 + p), l2pol)
        _rpop()
        if cutlass.const_expr(STAMPS):
            if lane == 0:
                mStamp[bidx * NSTAMP + 66] = _now()  # W2 issued
        if cutlass.const_expr(IKET or STAMPS):
            # profiling only: record when this CTA's W1 and W2 tiles have all landed
            _rpush("p_w1_land")
            # only the stages that are never re-armed for W2 (their barriers stay in phase 0/1, no parity aliasing)
            for kc in cutlass.range_constexpr(A2_PAIRS, KC1):
                _wait(full_mbar + kc, Int32(0), mDbg, Int32(9))
            _rpop()
            if cutlass.const_expr(STAMPS):
                t_b = _now()  # W1 landed (chunks 6-11)
            _rpush("p_w2_land")
            for p in cutlass.range_constexpr(A2_PAIRS):
                _wait(full_mbar + (A2_STAGE0 + p), Int32(1), mDbg, Int32(9))
            _rpop()
            if cutlass.const_expr(STAMPS):
                t_c = _now()  # W2 landed
        # re-arm this CTA's 16 act_q columns of the OTHER parity buffer with the 0xFF sentinel
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()  # the previous launch polls that buffer until it completes
        if lane < 16:
            rFF = cute.make_rmem_tensor(cute.make_layout(16), Uint8)
            for i in cutlass.range_constexpr(16):
                rFF[i] = Uint8(0xFF)
            gFF = cute.make_tensor(
                cute.recast_ptr((actq_other + (bidx * BLOCK_BYTES + lane * 16)).align(16), dtype=Uint8),
                cute.make_layout(16),
            )
            cute.copy(atom_u8x16, rFF, gFF)
            for r in cutlass.range_constexpr(1, ACTQ_REPLICAS):
                gFFr = cute.make_tensor(
                    cute.recast_ptr((actq_other + (r * ACTQ_ELEMS + bidx * BLOCK_BYTES + lane * 16)).align(16), dtype=Uint8),
                    cute.make_layout(16),
                )
                cute.copy(atom_u8x16, rFF, gFFr)
        if cutlass.const_expr(STAMPS):
            if lane == 0:
                mStamp[bidx * NSTAMP + 1] = t_a
                mStamp[bidx * NSTAMP + 2] = t_b
                mStamp[bidx * NSTAMP + 3] = t_c
                mStamp[bidx * NSTAMP + 92] = t_p0
                mStamp[bidx * NSTAMP + 93] = t_p1
                mStamp[bidx * NSTAMP + 94] = t_p2
                mStamp[bidx * NSTAMP + 95] = t_p3

    # ================================================================== MMA warp
    if warp_idx == MMA_WARP:
        tmem.allocate(32)
        tmem_bar.arrive()  # non-blocking: warps 0-3 pick the address up when they need it
        if cutlass.const_expr(LATE_CLUSTER_ARRIVE):
            cute.arch.cluster_arrive_relaxed()
        acc_base = tmem.retrieve_ptr(Float32)
        acc1 = cute.make_tensor(acc_base, acc1_fake.layout)
        acc2 = cute.make_tensor(acc_base + 16, acc2_fake.layout)
        _rpush("m_mma1")
        if cutlass.const_expr(LEAN_MMA1 and MMA1_ARRIVAL):
            acc1_addr = Int32(acc_base.toint())
            a1_lo0 = _umma_desc_lo(Int32(sRing.toint()))
            b1_lo0 = _umma_desc_lo(Int32(sB1raw.toint()))
            _rpush("m_b1_wait")
            _wait(b1_mbar + 0, Int32(0), mDbg, Int32(0))
            _rpop()
            issued = Int32(0)
            accum = Int32(0)
            r1 = Boolean(False)
            while issued != Int32((1 << KC1) - 1):
                if not r1:
                    r1 = cute.arch.mbarrier_test_wait(b1_mbar + 1, Int32(0))
                avail = Int32(0)
                for kc in cutlass.range_constexpr(KC1):
                    if (issued & Int32(1 << kc)) == Int32(0):
                        if cute.arch.mbarrier_test_wait(full_mbar + kc, Int32(0)):
                            avail = avail | Int32(1 << kc)
                if not r1:
                    avail = avail & Int32((1 << NSTAGE_WARPS) - 1)
                while avail != Int32(0):
                    sel = _bfind(avail)
                    if cutlass.const_expr(STAMPS):
                        if accum == Int32(0):
                            t_a = _now()  # first W1 chunk consumed
                        if lane == 0:
                            mStamp[bidx * NSTAMP + 24 + sel] = _now()  # operands of chunk sel ready
                    a_lo = a1_lo0 + sel * Int32(STAGE_BYTES // 16)
                    b_lo = b1_lo0 + sel * Int32(B_CHUNK_BYTES // 16)
                    with cute.arch.elect_one():
                        _umma_f8(acc1_addr, a_lo, b_lo, Int32(UMMA_IDESC_M128_N16), accum)
                        _umma_f8(acc1_addr, a_lo + Int32(2), b_lo + Int32(2), Int32(UMMA_IDESC_M128_N16), Int32(1))
                        _umma_f8(acc1_addr, a_lo + Int32(4), b_lo + Int32(4), Int32(UMMA_IDESC_M128_N16), Int32(1))
                        _umma_f8(acc1_addr, a_lo + Int32(6), b_lo + Int32(6), Int32(UMMA_IDESC_M128_N16), Int32(1))
                    with cute.arch.elect_one():
                        tcgen05.commit(empty_mbar + sel)
                    accum = Int32(1)
                    issued = issued | (Int32(1) << sel)
                    avail = avail & (~(Int32(1) << sel))
                    if cutlass.const_expr(STAMPS):
                        if lane == 0:
                            mStamp[bidx * NSTAMP + 48 + sel] = _now()  # chunk sel MMAs issued
        elif cutlass.const_expr(LEAN_MMA1):
            # grouped waits + bare MMAs (the elect blocks hold only MMA / commit instructions so the compiler folds
            # them into plain UTCQMMA / UTCBAR); B1 round r is waited before the first group that needs it
            acc1_addr = Int32(acc_base.toint())
            a1_lo0 = _umma_desc_lo(Int32(sRing.toint()))
            b1_lo0 = _umma_desc_lo(Int32(sB1raw.toint()))
            NG = len(MMA1_GROUPS)
            GSTART = tuple(sum(MMA1_GROUPS[:i]) for i in range(NG))
            # probe results for the next group's full barriers (lookahead)
            pr = [Boolean(True) for _ in range(max(MMA1_GROUPS))]
            for grp in cutlass.range_constexpr(NG):
                G = MMA1_GROUPS[grp]
                kc0 = GSTART[grp]
                for r in cutlass.range_constexpr(CHUNKS_PER_WARP):
                    # first group containing a chunk of round r (chunks r*6 .. r*6+5)
                    if cutlass.const_expr(kc0 <= r * NSTAGE_WARPS < kc0 + G):
                        _rpush("m_b1_wait")
                        _wait(b1_mbar + r, Int32(0), mDbg, Int32(0))
                        _rpop()
                _rpush("m_ab_wait")
                if cutlass.const_expr(MMA1_LOOKAHEAD and grp > 0):
                    for i in cutlass.range_constexpr(G):
                        while not pr[i]:
                            pr[i] = cute.arch.mbarrier_test_wait(full_mbar + (kc0 + i), Int32(0))
                else:
                    for i in cutlass.range_constexpr(G):
                        _wait(full_mbar + (kc0 + i), Int32(0), mDbg, Int32(5))
                _rpop()
                if cutlass.const_expr(STAMPS):
                    if cutlass.const_expr(grp == 0):
                        t_a = _now()  # first W1 chunk consumed
                    if lane == 0:
                        mStamp[bidx * NSTAMP + 24 + kc0] = _now()  # operands of the group ready (slot of its first chunk)
                if cutlass.const_expr(MMA1_LOOKAHEAD and grp + 1 < NG):
                    # issue the probes for the next group now; their latency overlaps this group's MMA issue
                    for i in cutlass.range_constexpr(MMA1_GROUPS[grp + 1]):
                        pr[i] = cute.arch.mbarrier_test_wait(full_mbar + (kc0 + G + i), Int32(0))
                for i in cutlass.range_constexpr(G):
                    kc = kc0 + i
                    a_lo = a1_lo0 + Int32(kc * (STAGE_BYTES // 16))
                    b_lo = b1_lo0 + Int32(kc * (B_CHUNK_BYTES // 16))
                    with cute.arch.elect_one():
                        _umma_f8(acc1_addr, a_lo, b_lo, Int32(UMMA_IDESC_M128_N16), Int32(0 if kc == 0 else 1))
                        _umma_f8(acc1_addr, a_lo + Int32(2), b_lo + Int32(2), Int32(UMMA_IDESC_M128_N16), Int32(1))
                        _umma_f8(acc1_addr, a_lo + Int32(4), b_lo + Int32(4), Int32(UMMA_IDESC_M128_N16), Int32(1))
                        _umma_f8(acc1_addr, a_lo + Int32(6), b_lo + Int32(6), Int32(UMMA_IDESC_M128_N16), Int32(1))
                    with cute.arch.elect_one():
                        tcgen05.commit(empty_mbar + kc)
                    if cutlass.const_expr(STAMPS):
                        if lane == 0:
                            mStamp[bidx * NSTAMP + 48 + kc] = _now()  # chunk kc MMAs issued
        else:
            for kc in cutlass.range(KC1, unroll=1):
                _rpush("m_b1_wait")
                _wait(b1_mbar + kc // NSTAGE_WARPS, Int32(0), mDbg, Int32(0))
                _rpop()
                _rpush("m_ab_wait")
                _wait(full_mbar + kc, Int32(0), mDbg, Int32(5))
                _rpop()
                if cutlass.const_expr(STAMPS):
                    if kc == 0:
                        t_a = _now()  # first W1 chunk consumed
                    if lane == 0:
                        mStamp[bidx * NSTAMP + 24 + kc] = _now()  # operands of chunk kc ready
                for kb in cutlass.range_constexpr(4):
                    if kb == 0:
                        tiled_mma1.set(tcgen05.Field.ACCUMULATE, kc != 0)
                    else:
                        tiled_mma1.set(tcgen05.Field.ACCUMULATE, True)
                    cute.gemm(
                        tiled_mma1,
                        acc1,
                        tCrA1[(None, None, kb, kc)],
                        tCrB1[(None, None, kb, kc)],
                        acc1,
                    )
                with cute.arch.elect_one():
                    tcgen05.commit(empty_mbar + kc)
                if cutlass.const_expr(STAMPS):
                    if lane == 0:
                        mStamp[bidx * NSTAMP + 48 + kc] = _now()  # chunk kc MMAs issued
        with cute.arch.elect_one():
            tcgen05.commit(acc1_mbar)
        _rpop()
        if cutlass.const_expr(STAMPS):
            t_b = _now()  # MMA1 committed
        # phase 2: chunks in arrival order; chunk kc needs its act_q slice (b2) and the W2 pair kc//2 (full, phase 1)
        _rpush("m_mma2")
        if cutlass.const_expr(MMA2_DIRECT):
            # The polling warps issue the down MMAs themselves.  Zero acc2 for them: one accumulate=0 MMA over an
            # all-zero SMEM region (ring stage ZERO_STAGE, free once its phase-1 chunk has been consumed).
            _wait(empty_mbar + ZERO_STAGE, Int32(0), mDbg, Int32(8))
            zbase = sRing + ZERO_RING_OFF
            for i in cutlass.range_constexpr((ZERO_B_OFF + B_CHUNK_BYTES) // 512):
                _st_shared_v4((zbase + (i * 512 + lane * 16)).align(16), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            acc2_addr = Int32((acc_base + 16).toint())
            za_lo = _umma_desc_lo(Int32(zbase.toint()))
            zb_lo = _umma_desc_lo(Int32((zbase + ZERO_B_OFF).toint()))
            with cute.arch.elect_one():
                _umma_f8(acc2_addr, za_lo, zb_lo, Int32(UMMA_IDESC_M64_N16), Int32(0))
            with cute.arch.elect_one():
                tcgen05.commit(zero_mbar)
            if cutlass.const_expr(STAMPS):
                t_c = _now()  # acc2 zeroing MMA issued
        else:
            _mma2_loop(
                warp_idx, lane, acc_base, tiled_mma2, acc2, tCrA2, tCrB2, sRing, sB2raw, full_mbar, b2_ready, acc2_mbar,
                mDbg, mStamp, bidx,
            )
        _rpop()
        if cutlass.const_expr(STAMPS):
            t_d = _now()  # MMA2 committed (MMA2_DIRECT: zeroing MMA committed)
        # free TMEM once the epilogue warps have read acc2 (tcgen05.dealloc of the 32 columns allocated above)
        tmem_free_bar.arrive_and_wait()
        tmem.free(acc_base)
        if cutlass.const_expr(STAMPS):
            t_dealloc = _now()  # slot 11: TMEM deallocated (the MMA warp exits right after)
            if lane == 0:
                mStamp[bidx * NSTAMP + 11] = t_dealloc
                mStamp[bidx * NSTAMP + 4] = t_a
                mStamp[bidx * NSTAMP + 5] = t_b
                mStamp[bidx * NSTAMP + 6] = t_c
                mStamp[bidx * NSTAMP + 7] = t_d

    # ================================================================== staging / compute warps
    if warp_idx < NSTAGE_WARPS:
        # -------- B1: convert the prefetched activations to E4M3 (saturating to +-448 like the reference
        # clamp), write them swizzled to SMEM and publish each round with one elected mbarrier arrive.
        _rpush("c_b1_cvt")
        t_st0 = Int64(0)
        for j in cutlass.range_constexpr(CHUNKS_PER_WARP):
            if cutlass.const_expr(not (CVT_EARLY and j == 0)):
                _cvt_round(j, warp_idx, r0, g, M, inv1, rPre, sB1raw)
            if cutlass.const_expr(B1_FENCE):
                cute.arch.fence_view_async_shared()
            if cutlass.const_expr(STAMPS):
                if j == 0:
                    t_fen0 = _now()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(b1_mbar + j)
            if cutlass.const_expr(STAMPS):
                if j == 0:
                    t_st0 = _now()  # first B1 chunk of this warp staged
        _rpop()
        if cutlass.const_expr(STAMPS):
            t_st1 = _now()  # B1 chunks of this warp staged
            if lane == 0:
                mStamp[bidx * NSTAMP + 96 + warp_idx] = t_st0
                mStamp[bidx * NSTAMP + 60 + warp_idx] = t_st1
                if warp_idx == 0:
                    mStamp[bidx * NSTAMP + 103] = t_ld0
                    mStamp[bidx * NSTAMP + 104] = t_ld1
                    mStamp[bidx * NSTAMP + 119] = t_cvt0
                    mStamp[bidx * NSTAMP + 120] = t_fen0
        if cutlass.const_expr(LATE_CLUSTER_ARRIVE):
            cute.arch.cluster_arrive_relaxed()  # off the B1 path; precedes this warp's cluster_wait / polls

        if warp_idx < 4:
            # TMEM address handoff (the MMA warp arrived right after allocating)
            tmem_bar.arrive_and_wait()
            acc_base = tmem.retrieve_ptr(Float32)
            acc1 = cute.make_tensor(acc_base, acc1_fake.layout)
            acc2 = cute.make_tensor(acc_base + 16, acc2_fake.layout)
            # down-MMA operands for the direct issue path (MMA2_DIRECT): acc2 TMEM address, A2 / B2 tile descriptors
            acc2_addr = Int32((acc_base + 16).toint())
            a2_lo0 = _umma_desc_lo(Int32((sRing + A2_RING_OFF).toint()))
            b2_lo0 = _umma_desc_lo(Int32(sB2raw.toint()))
            # POLL12: this warp's act_q poll addresses (chunk warp_idx), computed while phase 1 still streams
            pg0, pg1, pp0, pp1, ps0, ps1, ps2, ps3 = _poll_addrs(Int32(warp_idx), g, r0, actq, sB2raw, M)
            # arm the exchange barrier: 8 CTAs x M token rows x 64 B land here through bulk copies
            if warp_idx == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(xchg_mbar, CLUSTER * 64 * M)

            # -------- phase-1 accumulator -> registers (thread t holds tile row t, 16 tokens)
            _rpush("c_acc1_wait")
            _wait(acc1_mbar, Int32(0), mDbg, Int32(2))
            _rpop()
            if cutlass.const_expr(STAMPS):
                t_a = _now()  # acc1 observed
            _rpush("c_xchg")
            acc1_v = acc1[((None, None), 0, 0)]
            atom_t2r1 = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), Float32)
            tiled_t2r1 = tcgen05.make_tmem_copy(atom_t2r1, acc1_v)
            thr_t2r1 = tiled_t2r1.get_slice(tidx)
            tTR_tAcc1 = thr_t2r1.partition_S(acc1_v)
            tTR_cC1 = thr_t2r1.partition_D(cute.make_identity_tensor((128, NTOK)))
            tTR_rAcc1 = cute.make_rmem_tensor(tTR_cC1.shape, Float32)
            cute.copy(tiled_t2r1, tTR_tAcc1, tTR_rAcc1)
            rAcc1_flat = cute.make_tensor(tTR_rAcc1.iterator, cute.make_layout(NTOK))
            if cutlass.const_expr(STAMPS):
                if lane == 0 and warp_idx == 0:
                    mStamp[bidx * NSTAMP + 20] = _now()  # TMEM->reg done

            # -------- reduce-scatter through DSMEM: row t goes to CTA t // 16 as column t % 16 of our slice
            d = tidx // 16
            ii = tidx % 16
            if cutlass.const_expr(not NO_CLUSTER_WAIT):
                cute.arch.cluster_wait()  # phase 0 complete: peers are alive with initialized barriers
            # stage the outgoing slices [dest d][tok][col ii] in a free ring stage, then one thread issues 8 bulk
            # copies of the first M token rows (M x 64 B) into the peers' sRed slices for our rank
            sX = cute.recast_ptr(sRing + XCHG_RING_OFF, dtype=Float32)
            sXT = cute.make_tensor(sX, cute.make_layout(CLUSTER * RED_SLICE_FLOATS))
            for tk in cutlass.range_constexpr(NTOK):
                sXT[(d * NTOK + tk) * 16 + ii] = rAcc1_flat[tk]
            if cutlass.const_expr(STAMPS):
                t_xs = _now()  # staging stores issued
            cute.arch.fence_view_async_shared()  # generic-proxy writes -> visible to the bulk-copy (async) proxy
            if cutlass.const_expr(STAMPS):
                t_xf = _now()  # fence done
            if cutlass.const_expr(XCHG_PARALLEL and XCHG_NOBAR):
                # warp w's 32 threads stage exactly the two slices (peers 2w, 2w+1) that warp w copies out, so no
                # cross-warp barrier is needed: every lane fenced its own stores above, a warp sync orders them
                # before the elected lane's bulk copies
                cute.arch.sync_warp()
            else:
                pub_xfer_bar.arrive_and_wait()  # warps 0-3: staging complete
            if cutlass.const_expr(STAMPS):
                t_xb = _now()  # staging barrier passed
                if lane == 0 and warp_idx == 0:
                    mStamp[bidx * NSTAMP + 124] = t_xs
                    mStamp[bidx * NSTAMP + 125] = t_xf
                    mStamp[bidx * NSTAMP + 126] = t_xb
            if cutlass.const_expr(XCHG_PARALLEL):
                # Every exchange warp has completed its staging barrier.  Give
                # each one two peer destinations so all eight async copies can
                # enter the cluster fabric without a serial issue loop.
                if warp_idx < 4:
                    with cute.arch.elect_one():
                        for dd in cutlass.range_constexpr(2):
                            peer = warp_idx * 2 + dd
                            _bulk_s2s_cluster(
                                (sRed + rank * RED_SLICE_FLOATS).align(16),
                                (sX + peer * RED_SLICE_FLOATS).align(16),
                                Int32(64) * M,
                                Int32(peer),
                                xchg_mbar,
                            )
            elif warp_idx == XCHG_ISSUER:
                with cute.arch.elect_one():
                    for dd in cutlass.range_constexpr(CLUSTER):
                        _bulk_s2s_cluster(
                            (sRed + rank * RED_SLICE_FLOATS).align(16),
                            (sX + dd * RED_SLICE_FLOATS).align(16),
                            Int32(64) * M,
                            Int32(dd),
                            xchg_mbar,
                        )
            if cutlass.const_expr(STAMPS):
                if lane == 0 and warp_idx == 0:
                    mStamp[bidx * NSTAMP + 21] = _now()  # scatter issued
            if cutlass.const_expr(XCHG_ONEWAITER):
                if warp_idx == 0:
                    _wait(xchg_mbar, Int32(0), mDbg, Int32(6))  # all 8 slices landed in our sRed
                pub_xfer_bar.arrive_and_wait()
            else:
                _wait(xchg_mbar, Int32(0), mDbg, Int32(6))  # all 8 slices landed in our sRed
            _rpop()
            if cutlass.const_expr(STAMPS):
                t_b = _now()  # exchange done
            _rpush("c_swiglu")

            # -------- gate/up sums (fixed order), scales, BF16 rounding, SwiGLU, requantization
            # thread (i2 = tidx % 16, np_ = tidx // 16): column i2 of tokens 2np_, 2np_+1; warp w owns rows 4w..4w+3
            i2 = tidx % 16  # local intermediate column 0..15
            np_ = tidx // 16  # token pair
            tok0 = 2 * np_
            tok1 = tok0 + 1
            g0 = Float32(0.0)
            g1 = Float32(0.0)
            u0 = Float32(0.0)
            u1 = Float32(0.0)
            for q in cutlass.range_constexpr(4):
                g0 = g0 + sRed[(q * NTOK + tok0) * 16 + i2]
                g1 = g1 + sRed[(q * NTOK + tok1) * 16 + i2]
                u0 = u0 + sRed[((4 + q) * NTOK + tok0) * 16 + i2]
                u1 = u1 + sRed[((4 + q) * NTOK + tok1) * 16 + i2]
            sc1 = s1i * s1w
            gb0 = (g0 * sc1).to(BFloat16).to(Float32)
            gb1 = (g1 * sc1).to(BFloat16).to(Float32)
            ub0 = (u0 * sc1).to(BFloat16).to(Float32)
            ub1 = (u1 * sc1).to(BFloat16).to(Float32)
            e0 = cute.arch.exp2(-gb0 * Float32(LOG2E))
            e1 = cute.arch.exp2(-gb1 * Float32(LOG2E))
            if cutlass.const_expr(FAST_SIGMOID):
                # rcp.approx (one MUFU) instead of the IEEE division's ~20-instruction refinement; the error (<=1 ulp
                # of the fp32 sigmoid) is far below the BF16 rounding of `act`
                sig0 = _rcp_approx(Float32(1.0) + e0)
                sig1 = _rcp_approx(Float32(1.0) + e1)
            else:
                sig0 = Float32(1.0) / (Float32(1.0) + e0)
                sig1 = Float32(1.0) / (Float32(1.0) + e1)
            act0 = (gb0 * sig0 * ub0).to(BFloat16).to(Float32)
            act1 = (gb1 * sig1 * ub1).to(BFloat16).to(Float32)
            if cutlass.const_expr(STAMPS):
                t_sw = _now()  # SwiGLU math done (before the requantization / staging)
            q0 = (act0 * inv2).to(Float8E4M3FN)
            q1 = (act1 * inv2).to(Float8E4M3FN)
            if tok0 >= M:
                q0 = Float8E4M3FN(0.0)
            if tok1 >= M:
                q1 = Float8E4M3FN(0.0)
            if cutlass.const_expr(PUB_SHFL):
                # warp w holds tokens 4w..4w+3 (lanes 0-15: tok0 = 4w, tok1 = 4w+1; lanes 16-31: 4w+2, 4w+3);
                # assemble each 16 B row with shuffles and let lanes 0 and 16 store their two rows
                qw0 = Uint32(cute.arch.make_rmem_tensor(cute.make_layout(1), Uint8)[0]) if False else Uint32(0)
                rQ0 = cute.make_rmem_tensor(cute.make_layout(1), Float8E4M3FN)
                rQ0[0] = q0
                rQ1 = cute.make_rmem_tensor(cute.make_layout(1), Float8E4M3FN)
                rQ1[0] = q1
                qb0 = Uint32(cute.make_tensor(cute.recast_ptr(rQ0.iterator, dtype=Uint8), cute.make_layout(1))[0])
                qb1 = Uint32(cute.make_tensor(cute.recast_ptr(rQ1.iterator, dtype=Uint8), cute.make_layout(1))[0])
                r0w0, r0w1, r0w2, r0w3 = _gather_row16(qb0, lane)
                r1w0, r1w1, r1w2, r1w3 = _gather_row16(qb1, lane)
                if cutlass.const_expr(STAMPS):
                    t_pb = _now()  # rows assembled
                if (lane & Int32(15)) == Int32(0):
                    _st_global_v4((actq + (bidx * BLOCK_BYTES + tok0 * 16)).align(16), r0w0, r0w1, r0w2, r0w3)
                    _st_global_v4((actq + (bidx * BLOCK_BYTES + tok1 * 16)).align(16), r1w0, r1w1, r1w2, r1w3)
            elif cutlass.const_expr(PUB_TMA):
                sPubT = cute.make_tensor(sPub, cute.make_layout(NTOK * 16))
                sPubT[tok0 * 16 + i2] = q0
                sPubT[tok1 * 16 + i2] = q1
                cute.arch.fence_view_async_shared()  # staged bytes -> visible to the bulk-copy (async) proxy
                pub_xfer_bar.arrive_and_wait()
                if cutlass.const_expr(STAMPS):
                    t_pb = _now()  # publish staging barrier passed
                if warp_idx == 0:
                    with cute.arch.elect_one():
                        _bulk_s2g((actq + bidx * BLOCK_BYTES).align(16), sPub.align(16), Int32(BLOCK_BYTES))
                    if cutlass.const_expr(STAMPS):
                        if lane == 0:
                            mStamp[bidx * NSTAMP + 123] = _now()
            else:
                sPubT = cute.make_tensor(sPub, cute.make_layout(NTOK * 16))
                sPubT[tok0 * 16 + i2] = q0
                sPubT[tok1 * 16 + i2] = q1
                pub_xfer_bar.arrive_and_wait()
                if cutlass.const_expr(STAMPS):
                    t_pb = _now()  # publish staging barrier passed
                if warp_idx == 0 and lane < 16:
                    if cutlass.const_expr(PUB_STG):
                        p0, p1, p2, p3 = _ld_shared_v4((sPub + lane * 16).align(16))
                        if cutlass.const_expr(STAMPS):
                            p0 = _touch(p0)
                            t_pl = _now()  # staged block read back from SMEM
                            if lane == 0:
                                mStamp[bidx * NSTAMP + 123] = t_pl
                        for r in cutlass.range_constexpr(ACTQ_REPLICAS):
                            _st_global_v4((actq_pub + (r * ACTQ_ELEMS + bidx * BLOCK_BYTES + lane * 16)).align(16), p0, p1, p2, p3)
                    else:
                        gRow = cute.make_tensor(
                            cute.recast_ptr((actq + (bidx * BLOCK_BYTES + lane * 16)).align(16), dtype=Uint8),
                            cute.make_layout(16),
                        )
                        sRow = cute.make_tensor(
                            cute.recast_ptr((sPub + lane * 16).align(16), dtype=Uint8), cute.make_layout(16)
                        )
                        cute.copy(atom_u8x16, sRow, gRow)
            if cutlass.const_expr(STAMPS):
                t_c = _now()  # published
            if cutlass.const_expr(POLL12 and POLL_EARLY_WAITS):
                # the pollers' barrier checks (all long complete) before the gate, not between it and the first poll
                _wait(empty_mbar + B2_STAGE0, Int32(0), mDbg, Int32(10))
                _wait(empty_mbar + (B2_STAGE0 + 1), Int32(0), mDbg, Int32(10))
                _wait(zero_mbar, Int32(0), mDbg, Int32(12))
            # let the other staging warps start polling only now: polling loads issued earlier would sit ahead of
            # these publish stores in the SM's memory pipeline and delay their arrival at L2
            if cutlass.const_expr(not POLL_NOGATE and not (PUB_TMA and not PUB_TMA_GATE)):
                if cutlass.const_expr(PUB_GATE_ALL):
                    if warp_idx == 0:
                        pub_bar.arrive()
                    else:
                        pub_bar.arrive_and_wait()
                else:
                    pub_bar.arrive()
            _rpop()
            if cutlass.const_expr(IKET):
                # profiling only: how long until our block is visible at L2 (gpu-scope load)?
                _rpush("c_pub_vis")
                if warp_idx == 0 and lane < 16:
                    seen = Boolean(False)
                    while not seen:
                        w0, w1, w2, w3 = _ld_relaxed_v4((actq + (bidx * BLOCK_BYTES + lane * 16)).align(16))
                        seen = not (_has_ff_byte(w0) | _has_ff_byte(w1) | _has_ff_byte(w2) | _has_ff_byte(w3))
                cute.arch.sync_warp()
                _rpop()

            # -------- B2 staging (this warp's chunk(s)), then the phase-2 epilogue
            _rpush("c_b2_load")
            if cutlass.const_expr(POLL12):
                _stage_b2_one(
                    Int32(warp_idx), lane, pg0, pg1, pp0, pp1, ps0, ps1, ps2, ps3, full_mbar, empty_mbar, mDbg, mStamp,
                    bidx, acc2_addr, a2_lo0, b2_lo0, zero_mbar, acc2_mbar,
                )
            elif cutlass.const_expr(POLL_COOP):
                _stage_b2_coop(warp_idx, lane, g, r0, rank, actq, sB2raw, poll_mbar, b2_ready, full_mbar, empty_mbar,
                               mDbg, mStamp, bidx, M, acc2_addr, a2_lo0, b2_lo0, zero_mbar, acc2_mbar)
            elif cutlass.const_expr(POLL_BULK):
                _stage_b2_bulk(warp_idx, lane, actq, sB2raw, sRing + POLL_RING_OFF, poll_mbar, b2_ready, full_mbar,
                               mDbg, mStamp, bidx)
            else:
                _stage_b2(
                    warp_idx, lane, g, r0, actq, sB2raw, b2_ready, full_mbar, empty_mbar, mDbg, mStamp, bidx, M,
                    acc2_addr, a2_lo0, b2_lo0, zero_mbar, acc2_mbar,
                )
            _rpop()
            if cutlass.const_expr(STAMPS):
                t_d = _now()  # this warp's two act_q chunks staged
                if lane == 0:
                    mStamp[bidx * NSTAMP + 12 + warp_idx] = t_d

            if cutlass.const_expr(PUB_TMA):
                if warp_idx == 0:
                    # the bulk publish store must have finished reading sPub before this CTA can exit
                    cute.arch.inline_ptx("cp.async.bulk.wait_group.read 0;")
            # -------- phase-2 accumulator -> hidden
            _rpush("c_acc2_wait")
            _wait(acc2_mbar, Int32(0), mDbg, Int32(3))
            _rpop()
            if cutlass.const_expr(STAMPS):
                t_e = _now()  # acc2 observed
            _rpush("c_epi2")
            acc2_v = acc2[((None, None), 0, 0)]
            atom_t2r2 = sm100_utils.get_tmem_load_op(
                (64, NTOK, TK), utils.LayoutEnum.ROW_MAJOR, BFloat16, Float32, (64, NTOK), False
            )
            tiled_t2r2 = tcgen05.make_tmem_copy(atom_t2r2, acc2_v)
            thr_t2r2 = tiled_t2r2.get_slice(tidx)
            tTR_tAcc2 = thr_t2r2.partition_S(acc2_v)
            tTR_cC2 = thr_t2r2.partition_D(cute.make_identity_tensor((64, NTOK)))
            tTR_rAcc2 = cute.make_rmem_tensor(tTR_cC2.shape, Float32)
            cute.copy(tiled_t2r2, tTR_tAcc2, tTR_rAcc2)
            cute.arch.fence_view_async_tmem_load()
            tmem_free_bar.arrive()  # TMEM reads are done; the MMA warp may free
            sc2 = s2i * s2w
            n_base = cl * 512 + rank * 64
            num_e = cute.size(tTR_rAcc2)
            for e in cutlass.range_constexpr(num_e):
                crd = tTR_cC2[e]
                row = crd[0]
                tok = crd[1]
                if tok < M:
                    mOut[tok * HID + n_base + row] = (tTR_rAcc2[e] * sc2).to(BFloat16)
            _rpop()
            if cutlass.const_expr(DISCARD_WEIGHTS):
                # warps 0-3 (128 threads): W1 tile 128 rows x 12 lines = 1536 lines (12 per thread), W2 tile 64 rows x
                # 12 lines = 768 lines (6 per thread)
                w1_base = mW1raw.iterator + (m_tile1 * 128 * HID + k_base1 * TK)
                w2_base = mW2raw.iterator + (m_tile2 * 64 * INTER)
                for j in cutlass.range_constexpr(12):
                    L = tidx + 128 * j
                    _discard_l2((w1_base + ((L // 12) * HID + (L % 12) * 128)).align(128))
                for j in cutlass.range_constexpr(6):
                    L = tidx + 128 * j
                    _discard_l2((w2_base + ((L // 12) * INTER + (L % 12) * 128)).align(128))
            if cutlass.const_expr(STAMPS):
                t_f = _now()  # epilogue done
                t_f_gt = cute.arch.globaltimer()  # calibration pair for the clock64 stamps
                if warp_idx == 0 and lane == 0:
                    mStamp[bidx * NSTAMP + 8] = t_a
                    mStamp[bidx * NSTAMP + 9] = t_b
                    mStamp[bidx * NSTAMP + 10] = t_c
                    mStamp[bidx * NSTAMP + 121] = t_sw
                    mStamp[bidx * NSTAMP + 122] = t_pb
                    mStamp[bidx * NSTAMP + 18] = t_e
                    mStamp[bidx * NSTAMP + 19] = t_f
                    mStamp[bidx * NSTAMP + 23] = t_f_gt
        else:
            # staging-only warps: wait until this CTA's act_q slice has been published, then stage their chunks
            # (POLL_NOGATE: skip the gate and start polling other clusters' already-published chunks immediately)
            acc2_addr = Int32(0)
            a2_lo0 = Int32(0)
            b2_lo0 = Int32(0)
            if cutlass.const_expr(MMA2_DIRECT):
                # these warps issue down MMAs too: pick up the TMEM address (the MMA warp arrived after allocating)
                tmem_bar.arrive_and_wait()
                acc_base45 = tmem.retrieve_ptr(Float32)
                acc2_addr = Int32((acc_base45 + 16).toint())
                a2_lo0 = _umma_desc_lo(Int32((sRing + A2_RING_OFF).toint()))
                b2_lo0 = _umma_desc_lo(Int32(sB2raw.toint()))
            if cutlass.const_expr(POLL12):
                pg0, pg1, pp0, pp1, ps0, ps1, ps2, ps3 = _poll_addrs(Int32(warp_idx), g, r0, actq, sB2raw, M)
                if cutlass.const_expr(POLL_EARLY_WAITS):
                    _wait(empty_mbar + B2_STAGE0, Int32(0), mDbg, Int32(10))
                    _wait(empty_mbar + (B2_STAGE0 + 1), Int32(0), mDbg, Int32(10))
                    _wait(zero_mbar, Int32(0), mDbg, Int32(12))
            if cutlass.const_expr(not POLL_NOGATE and not (PUB_TMA and not PUB_TMA_GATE)):
                pub_bar.arrive_and_wait()
            _rpush("c_b2_load")
            if cutlass.const_expr(POLL12):
                _stage_b2_one(
                    Int32(warp_idx), lane, pg0, pg1, pp0, pp1, ps0, ps1, ps2, ps3, full_mbar, empty_mbar, mDbg, mStamp,
                    bidx, acc2_addr, a2_lo0, b2_lo0, zero_mbar, acc2_mbar,
                )
            elif cutlass.const_expr(POLL_COOP):
                _stage_b2_coop(warp_idx, lane, g, r0, rank, actq, sB2raw, poll_mbar, b2_ready, full_mbar, empty_mbar,
                               mDbg, mStamp, bidx, M, acc2_addr, a2_lo0, b2_lo0, zero_mbar, acc2_mbar)
            elif cutlass.const_expr(POLL_BULK):
                _stage_b2_bulk(warp_idx, lane, actq, sB2raw, sRing + POLL_RING_OFF, poll_mbar, b2_ready, full_mbar,
                               mDbg, mStamp, bidx)
            else:
                _stage_b2(
                    warp_idx, lane, g, r0, actq, sB2raw, b2_ready, full_mbar, empty_mbar, mDbg, mStamp, bidx, M,
                    acc2_addr, a2_lo0, b2_lo0, zero_mbar, acc2_mbar,
                )
            _rpop()
            if cutlass.const_expr(STAMPS):
                t_d = _now()  # this warp's act_q chunk(s) staged
                if lane == 0:
                    mStamp[bidx * NSTAMP + 12 + warp_idx] = t_d
    elif warp_idx < NPOLL_WARPS:
        # ================================================================== extra poller warps (POLL12: warps 6-11)
        # No B1 staging: pick up the TMEM address, precompute the chunk's poll addresses, arrive on the cluster
        # barrier (every thread of the CTA must, before the exchange's cluster_wait), then wait for this CTA's publish
        # and gather chunk warp_idx.  (Without POLL12 this branch is never taken: NPOLL_WARPS == NSTAGE_WARPS.)
        if cutlass.const_expr(POLL12):
            tmem_bar.arrive_and_wait()
            acc_base_p = tmem.retrieve_ptr(Float32)
            acc2_addr = Int32((acc_base_p + 16).toint())
            a2_lo0 = _umma_desc_lo(Int32((sRing + A2_RING_OFF).toint()))
            b2_lo0 = _umma_desc_lo(Int32(sB2raw.toint()))
            pg0, pg1, pp0, pp1, ps0, ps1, ps2, ps3 = _poll_addrs(Int32(warp_idx), g, r0, actq, sB2raw, M)
            if cutlass.const_expr(LATE_CLUSTER_ARRIVE):
                cute.arch.cluster_arrive_relaxed()
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(POLL_EARLY_WAITS):
                _wait(empty_mbar + B2_STAGE0, Int32(0), mDbg, Int32(10))
                _wait(empty_mbar + (B2_STAGE0 + 1), Int32(0), mDbg, Int32(10))
                _wait(zero_mbar, Int32(0), mDbg, Int32(12))
            if cutlass.const_expr(not POLL_NOGATE and not (PUB_TMA and not PUB_TMA_GATE)):
                pub_bar.arrive_and_wait()
            _rpush("c_b2_load")
            _stage_b2_one(
                Int32(warp_idx), lane, pg0, pg1, pp0, pp1, ps0, ps1, ps2, ps3, full_mbar, empty_mbar, mDbg, mStamp,
                bidx, acc2_addr, a2_lo0, b2_lo0, zero_mbar, acc2_mbar,
            )
            _rpop()


@cute.jit
def ffn_host(
    mW1: cute.Tensor,
    mW2: cute.Tensor,
    mPre: cute.Tensor,
    mActQ: cute.Tensor,
    mOut: cute.Tensor,
    mDbg: cute.Tensor,
    mStamp: cute.Tensor,
    mS1i: cute.Tensor,
    mS1w: cute.Tensor,
    mS2i: cute.Tensor,
    mS2w: cute.Tensor,
    M: cutlass.Constexpr,
    parity: Int32,
    stream: cuda.CUstream,
):
    tiled_mma1 = sm100_utils.make_trivial_tiled_mma(
        Float8E4M3FN,
        Float8E4M3FN,
        tcgen05.OperandMajorMode.K,
        tcgen05.OperandMajorMode.K,
        Float32,
        tcgen05.CtaGroup.ONE,
        (128, NTOK),
    )
    tiled_mma2 = sm100_utils.make_trivial_tiled_mma(
        Float8E4M3FN,
        Float8E4M3FN,
        tcgen05.OperandMajorMode.K,
        tcgen05.OperandMajorMode.K,
        Float32,
        tcgen05.CtaGroup.ONE,
        (64, NTOK),
    )
    a1_layout = sm100_utils.make_smem_layout_a(tiled_mma1, (128, NTOK, TK), Float8E4M3FN, STAGES)
    b1_layout = sm100_utils.make_smem_layout_b(tiled_mma1, (128, NTOK, TK), Float8E4M3FN, KC1)
    a2_layout = sm100_utils.make_smem_layout_a(tiled_mma2, (64, NTOK, TK), Float8E4M3FN, KC2)
    b2_layout = sm100_utils.make_smem_layout_b(tiled_mma2, (64, NTOK, TK), Float8E4M3FN, KC2)

    op = cpasync.CopyBulkTensorTileG2SOp()
    tma_atom_a1, tma_a1 = cute.nvgpu.make_tiled_tma_atom_A(
        op, mW1, cute.slice_(a1_layout, (None, None, None, 0)), (128, NTOK, TK), tiled_mma1, (1, 1, 1, 1)
    )
    tma_atom_a2, tma_a2 = cute.nvgpu.make_tiled_tma_atom_A(
        op, mW2, cute.slice_(a2_layout, (None, None, None, 0)), (64, NTOK, TK), tiled_mma2, (1, 1, 1, 1)
    )
    ffn_kernel(
        mS1i,
        mS1w,
        mS2i,
        mS2w,
        parity,
        mPre,
        mActQ,
        mOut,
        mDbg,
        mStamp,
        mW1,
        mW2,
        tiled_mma1,
        tma_atom_a1,
        tma_a1,
        tiled_mma2,
        tma_atom_a2,
        tma_a2,
        M,
        a1_layout,
        b1_layout,
        a2_layout,
        b2_layout,
    ).launch(
        grid=(GRID, 1, 1),
        block=(THREADS, 1, 1),
        cluster=(CLUSTER, 1, 1),
        stream=stream,
        use_pdl=PDL,
    )


# ----------------------------------------------------------------------------- host side
class _State:
    def __init__(self, device: torch.device):
        self.device = device
        # scratch: two act_q buffers [16, 1536] E4M3 (call parity), armed with the 0xFF sentinel
        self.act_q = torch.full((2 * ACTQ_REPLICAS * ACTQ_ELEMS,), 255, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        self.dbg = torch.zeros(16, dtype=torch.int32, device=device)  # debug counters (FFN_WAIT_LIMIT)
        self.stamps = torch.zeros(GRID * NSTAMP, dtype=torch.int64, device=device)  # profiling stamps (FFN_STAMPS)
        self.calls = 0
        self.rearm_pending = False
        # The verify path has exactly two production row counts.  Keep a
        # separately traced callable for each so the row predicates in the
        # quantize/publish/epilogue paths fold away in the generated kernel.
        self.compiled = {}


_STATES: dict = {}


def _state(device: torch.device) -> _State:
    key = (device.type, device.index)
    st = _STATES.get(key)
    if st is None:
        st = _State(device)
        _STATES[key] = st
    return st


def _t1(t: torch.Tensor, dynamic: bool = False):
    ct = from_dlpack(t, assumed_align=16)
    if dynamic:
        ct = ct.mark_layout_dynamic()
    return ct


def _args(st: _State, pre, w1, s1w, s1i, w2, s2w, s2i, hidden, M, parity, *, include_m=False):
    args = (
        _t1(w1),
        _t1(w2),
        _t1(pre.view(-1), dynamic=True),
        _t1(st.act_q),
        _t1(hidden.view(-1), dynamic=True),
        _t1(st.dbg),
        _t1(st.stamps),
        _t1(s1i),
        _t1(s1w),
        _t1(s2i),
        _t1(s2w),
    )
    # M is a constexpr host parameter.  It is present only in the signature
    # used to trace a new specialization; compiled wrappers omit it from
    # their dynamic call arguments.
    if include_m:
        return args + (M, Int32(parity), cuda.CUstream(torch.cuda.current_stream(pre.device).cuda_stream))
    return args + (Int32(parity), cuda.CUstream(torch.cuda.current_stream(pre.device).cuda_stream))


@torch.no_grad()
def run(
    pre,
    gate_up_weight,
    gate_up_weight_scale,
    gate_up_input_scale,
    down_weight,
    down_weight_scale,
    down_input_scale,
    **kwargs,
):
    M = pre.shape[0]
    hidden = torch.empty((M, HID), dtype=torch.bfloat16, device=pre.device)
    launch(pre, gate_up_weight, gate_up_weight_scale, gate_up_input_scale, down_weight, down_weight_scale,
           down_input_scale, hidden)
    return hidden


def launch(pre, gate_up_weight, gate_up_weight_scale, gate_up_input_scale, down_weight, down_weight_scale,
           down_input_scale, hidden):
    """One launch over the M <= NTOK rows of `pre`, writing `hidden` (both contiguous row blocks)."""
    M = pre.shape[0]
    assert pre.shape[1] == HID and gate_up_weight.shape == (2 * INTER, HID)
    assert down_weight.shape == (HID, INTER) and 1 <= M <= NTOK and hidden.shape == (M, HID)
    st = _state(pre.device)
    parity = st.calls & 1
    if st.rearm_pending:
        # rearm() deferred to the first ffn16 launch of the forward: arm the buffer this launch reads (it re-arms the
        # other parity for the next launch itself)
        st.act_q.view(torch.uint8).view(2, -1)[parity].fill_(255)
        st.rearm_pending = False
    st.calls += 1
    args = _args(
        st,
        pre,
        gate_up_weight,
        gate_up_weight_scale,
        gate_up_input_scale,
        down_weight,
        down_weight_scale,
        down_input_scale,
        hidden,
        M,
        parity,
    )
    compiled = st.compiled.get(M)
    if compiled is None:
        compile_args = _args(
            st,
            pre,
            gate_up_weight,
            gate_up_weight_scale,
            gate_up_input_scale,
            down_weight,
            down_weight_scale,
            down_input_scale,
            hidden,
            M,
            parity,
            include_m=True,
        )
        compiled = cute.compile(ffn_host, *compile_args)
        st.compiled[M] = compiled
    compiled(*args)


def rearm(device):
    """Re-arm the act_q sentinel buffer of the forward's first ffn16 launch. The parity is flipped on the host, so a CUDA
    graph freezes it: with an odd number of calls per replay (3 dense layers) the first call of a replay would read the
    stale act_q the last call of the previous one left behind. The fill (0xFF) is deferred to that first launch and
    covers only the parity it reads, so a forward without ffn16 launches (M >= 17) costs nothing."""
    _state(device).rearm_pending = True
