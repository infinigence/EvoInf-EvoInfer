from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from .cell_driver import BENCHMARK_STAGES, CELL_STAGES
from .config import write_json
from .resources import run_process
from .task_contract import SEEDS_DIR

STAGE_INSTRUCTIONS = {
    "discover": """Inspect the supplied model, weights config, framework route, optimizer registry,
runtime and actual launch scripts. Identify every attention variant, MoE/dense FFN, every
decoder layer type and every collective. By default a campaign runs the full operator-to-layer
pipeline: rank-local operator blocks (attention, MoE, dense FFN) followed by the whole decoder
layer with its collectives (`layer`). When the model has structurally heterogeneous decoder layers
(different `(blocks, collectives)` signatures — e.g. `kda_moe` vs `mla_moe`/`dsa_moe`, plus a dense
edge layer like `kda_mlp`) and `parallel.layer_variants` is not pre-declared, emit `layer_plan`
clustering layers strictly by unique `(blocks, collectives)` signature (keep minor per-layer flags
such as periodic block-write hooks in `special_flags` instead of creating duplicate-structure
variants). Report `layer` as supported=true by default whenever the
model has decoder layers; mark `layer` supported=false ONLY if whole-layer execution is
structurally impossible or explicitly disabled by experiment hints. Resolve the speculative decoding algorithm the deployment actually executes from source and
launch flags; a comment or an unused code path is not proof. Also inspect the serving
framework's actual CUDA-graph capture batch-size schedule (granularity under the active
speculative/parallel flags) and its exact padding implementation across BOTH warmup/capture
dummy runs AND runtime replay/DP padding (`file:symbol` proof of which batch sizes pad,
whether cross-rank DP padding occurs, and the exact fill constant for every padded field in
each phase — e.g., warmup=`0` vs replay padding=`-1` or `1`, scratch slot, or stale buffer —
NEVER guess or conflate warmup initialization with runtime replay padding).
Determine rank groups and actual runtime.gpu per task, never TP*DP by assumption.
Create reusable launch/capture/benchmark/cleanup adapters in this private model checkout.
Map or prepare task IDs covering ALL BS/length cases. If tasks are missing, create trusted
reference/task registration in the private optimizer checkout at capture time before tuning.
Do not silently reuse a task with incompatible shapes, precision, weights or parallel groups.
Return capabilities and a frozen deployment_contract including model/weights/runtime hashes,
sampling, seeds, cache policy, traffic trace, concurrency, memory budget, quality test and
precision policy. Source refs must identify actual files and symbols. No GPU is leased here.""",
    "baseline": """Run the unoptimized production model over the full matrix. Disable only the
routes being optimized, retain the requested speculation and parallel configuration. Measure
real requests and quality, actual output tokens, TTFT/TPOT, memory, errors and fallback.
Warm up, use fixed trace/seed/sampling/cache policy and repeat. Save raw client results,
server flags and environment. This is the reference and profiling anchor. Include prefill,
decode, scheduler, verify/draft, communication breakdown in raw artifacts, and record
`live_collective_kernels` (the actual CUDA collective kernel names observed in live serving — e.g.
custom/MNNVL/multimem collectives such as `k3_ar_fusion` / `all_reduce_low_sm` / `decode_cp_a2a`
vs generic `ncclDevKernel_*`) in `share_evidence` so `capture` and `integrate` can enforce
collective parity against live serving.
When gates.require_baseline_smoke is true (or whenever frozen parity/verifier scripts exist),
run every frozen correctness/parity/preflight smoke check against this unmodified baseline
and record baseline_smoke={passed:true, checks:[{name, passed:true, detail?}]} so contract
drift fails fast at r0 rather than after hours of tuning.""",
    "capture": """ENGINE/VERSION-AWARE CAPTURE HOOK ADAPTATION (DO NOT BLINDLY REUSE STALE RECORDERS):
- Any pre-existing capture hook or recorder in the model plugin repo was authored for a specific
  serving-engine version and internal API surface (module `forward()` parameter signatures, batch
  metadata fields, residual/seam carrier layout, and KV-pool attributes). Before booting the seed
  capture server, inspect the LIVE serving engine's actual source code in the target environment.
  Whenever the serving engine or version differs and signatures/fields do not match, REWRITE or
  adapt the capture hook to match the live engine (use `*args, **kwargs` passthrough, `getattr`
  fallbacks, and defensive `try/except` around save callbacks so a recorder mismatch never crashes
  serving workers).
MINIMAL SEED CAPTURE + OFFLINE REAL-TENSOR COMPOSITION PROTOCOL:
- Boot the real serving model ONCE and capture 2-3 minimal, high-coverage steady-state DECODE /
  TARGET_VERIFY seed recordings spanning all ranks, real weights, KV pages, ragged metadata,
  router distribution, state tensors, and actual module M across >= 3 distinct layers (for
  example: Seed A = wide/max-BS long-context batch; Seed B = wide/max-BS short/mid-context
  batch; optional Seed C = bs=1 anchor). NEVER waste hours rebooting the server to live-capture
  every matrix case one by one, and NEVER slice prefill/extend activations to impersonate
  steady-state decode or target-verify workloads.
- Calibrate every task's engine-faithful reference directly against those raw engine seed
  recordings first, then compose the FULL matrix (all batch widths, >= 5 intra-batch KV length
  distributions, routing diversity, and framework-derived padding/IDLE-rank cases) OFFLINE by
  slicing, page-truncating KV caches to target lengths, permuting, or concatenating those real
  captured same-phase tensors (NEVER synthesize random dummy inputs such as torch.randn). Emit
  `captures` rows covering every requested `case_id` with exact seed provenance in the capture
  manifest.
MANDATORY REAL MULTI-LAYER I/O & INTRA-BATCH LENGTH DIVERSITY CONTRACT:
- Every workload's inputs MUST come strictly from real captured steady-state forward tensors
  spanning > 2 distinct layers (>= 3 distinct layers) for data diversity and cold-L2 rotation.
- Distinguish workload axes by operator family instead of applying one template blindly:
  * **MoE blocks** care primarily about **batch size / gathered token width (`M`)** and **expert
    routing distribution** (balanced vs skewed routing, high-occupancy vs unactivated experts,
    duplicate/identical rows, all-zero rows, padding); KV sequence length is secondary.
  * **Attention blocks** MUST be classified by whether the variant depends on KV `seq_len`:
    - `seq_len`-sensitive variants (e.g. full/dense KV attention, KV indexer scoring, paged scan
      over full context) MUST cover at least 5 distinct intra-batch KV length distributions scaled
      to the deployment's max context length (e.g. uniform short, uniform mid-short, 1 long + rest
      short, 2 long + rest short, mixed bimodal / uniform long) plus DP/rank imbalance and padding.
    - `seq_len`-invariant / fixed-width variants (e.g. fixed-top-k sparse attention after index
      selection, fixed-window or fixed-state recurrence) focus on batch size, active/padded widths,
      and top-k/state occupancy rather than sweeping raw KV length.
  * **Whole-layer (`layer`)** tasks combine both axes (batch widths + >= 5 intra-batch KV length
    distributions + routing diversity + multi-rank collectives).
  * **Framework-derived padding workloads (NEVER guess granularity or fill values)**: Inspect
    the serving framework's actual CUDA-graph batch-size schedule and padding code across BOTH
    warmup/graph-capture dummy runs and runtime replay/DP padding before synthesizing padded
    workloads. Only create graph-bucket padding `(bs_real -> G_next)` pairs that the framework's
    actual `capture_bs` list produces (never pad `bs=1` to `4` if the framework captures
    `1, 2, 3, 4` individually); distinguish single-rank graph padding from cross-rank DP padding
    (`bs_real -> max_r(bs_r)`, including IDLE ranks only when DP gather is enabled); and derive
    every padded tensor's exact fill value per phase (never conflate warmup fill values such as
    `0` with runtime replay padding values such as `-1` or `1`, scratch slots, or stale buffers)
    strictly from framework source.
MANDATORY ENGINE-FAITHFUL REFERENCE & PRECISION GATE CONTRACT:
- Each task's reference implementation MUST execute the serving engine's actual quantized code
  path and weight layout at real engine latency scale (NEVER replace it with a slow dequantized
  Python loop over experts/heads).
- **Dual-load-safe `reference.py` (smoke-test `reference.py` copied directly as `candidate_solution`)**:
  During baseline measurement (`prepare_baseline`), the optimizer copies `reference.py` verbatim to
  `submit/kernel.py` and loads it a **second time** as `candidate_solution` alongside
  `engine_reference`. NEVER rely on module-local globals bound only on `engine_reference` by
  `task.setup()` / `task.build()` (otherwise `candidate_solution.run()` crashes with `KeyError` /
  `NoneType` on `prepare_baseline` even when a separate `identity.py` wrapper passed!). Either pass
  all state explicitly through `case.calls` arguments OR use `bind_shared_state` / `get_shared_state`
  from `e2e_harness.hiker.replay_utils` (automatically embedded in bundled `eval.py`, alongside
  `ChainedReplayCase` for lockstep input+anchor rotation), AND always smoke-test with
  `eval.py --check-dual-load` (or a verbatim copy of `reference.py` as `--solution`, not only an
  `identity.py` wrapper).
- **MANDATORY CUDA-GRAPH BASELINE (metadata planning & KV compaction MUST move outside the graph)**:
  EVERY operator (`block.*`) and whole-layer (`layer`) task MUST capture, rotate-verify, and time
  its baseline and candidates under **CUDA Graph replay** (`use_cuda_graph = False` / eager-timing
  fallback is FORBIDDEN and rejected by `bench_core.py` and `task_contract.py`). Move ALL
  host-synchronizing preparation — attention/layer metadata planning (`make_meta` / `refresh_meta` /
  paged-KV planner), dense KV page-map compaction (`build_dense_page_map` / `compact_kv_pool`),
  DP-padding clamping (`clamp_dp_padded_requests`), `torch.unique`, `.cpu()`, and pool allocations —
  **outside the graph into `setup()` / `task.build()`** and pass precomputed static tensors/metadata
  into `run()`. That way `run()` executes ONLY pure GPU compute kernels (and in-layer collectives
  for `layer`) inside CUDA Graph replay, preventing host/prep overhead from inflating the baseline
  or misleading optimizers into optimizing replay scaffolding instead of GPU kernels.
- **Capture hook lifecycle & engine-faithful `reference.py` (anti-fake-speedup)**:
  - Whenever a capture hook tracks an active layer index (e.g. `cap.layer = layer_id`), ALWAYS reset
    it in a `try ... finally: cap.layer = -1` block and verify `layer.layer_id == cap.layer` inside
    inner sub-module hooks, and launch the capture server with overlap scheduling disabled so
    unwrapped sibling layers never overwrite a target layer's recorded tensors.
  - Every `block.*` and `layer` task's `reference.py` `run()` MUST match the unmodified stock
    serving path (`Arm A`) 1-to-1: NEVER inject extra per-call `workspace.zero_()`, `.contiguous()`,
    or `.clone()` operations inside `run()` that the stock engine performs only once at init/setup,
    and cross-check block baselines against the whole-layer reference so optimizers never chase
    phantom speedups that vanish on integration.
  - **Engine-faithful collectives in multi-GPU `layer`/`route` references (anti-NCCL-downgrade)**:
    For every multi-GPU task (`gpus > 1`), `reference.py` MUST execute the serving engine's actual
    production collective backend (e.g. `k3_ar_fusion` / `all_reduce_low_sm` / `custom_all_reduce` /
    FlashInfer MNNVL `decode_cp_a2a_alltoall` / NVSHMEM / multimem push-plane). **NEVER** substitute
    generic `torch.distributed.all_reduce` or `dist.all_to_all_single` (NCCL `RING_LL`) when live
    serving (`r0.baseline`) uses custom/fused collectives — doing so artificially inflates the
    offline layer baseline (letting tuning score phantom wins by switching back to MNNVL) and risks
    shipping slow NCCL collectives into production on integration. Always run
    `eval.py --profile-smoke` and record non-empty `smoke.top_kernels` on every multi-GPU task;
    `task_contract.py` rejects unexpected `ncclDevKernel_*` fallbacks unless live `r0.baseline`
    actually observed NCCL (or `smoke.nccl_expected_in_serving=true` + `collective_parity_note` is
    explicitly justified).
- **MoE top-k routing-flip decoupling for multi-layer gates**: In multi-layer / whole-layer tasks
  containing discrete MoE top-k routing, BF16/FP16 ULP-level differences (e.g. matrix retiling or
  collective reduction order) can flip occasional near-tie expert assignments and spike single-row
  rel-L2 even when operator math is sound. Separate operator numeric validation (fixed-routing /
  fixed-`topk_ids` output check plus router-logits cosine/error check) from multi-layer end-to-end
  statistical tolerance (e.g. quantile/cosine gate rather than hard single-worst-row rejection),
  leaving final model-level equivalence to the E2E semantic quality gate.
- **IDLE-rank & asymmetric DP-padded multi-rank tensor shapes**: In multi-rank collective tasks,
  EVERY per-rank tensor (activations, residual/seam inputs, positions, page tables, sparse index
  pools, and engine-anchored expected outputs) MUST be padded to the identical `bs_pad * rows_per_request`
  width across ALL ranks — including `pad-rank0` / `pad-skew` ranks where `len(slots) < bs_pad`
  and IDLE ranks (`bs_real == 0`) where recorded KV/index page lists are empty (pass a typed empty
  `(0, ...)` tensor rather than `None` on indexed layers, and guard empty `real_index` in `check()`
  after checking shape and finiteness). Any per-rank length mismatch or missing tensor on one rank
  causes that rank to throw before collectives while sibling ranks deadlock in NCCL.
- **Calibrate-before-gate & two-step fail-fast validation**: Measure each task's reference error
  floor against the raw engine seed recordings FIRST before locking accuracy thresholds (whole-
  layer multi-stage accumulation naturally has a higher floor than a single block) and verify
  every injected negative-control fault still fails the gate; NEVER hardcode uncalibrated guesses
  or relax tolerances (e.g. to >50%-200%) to hide an uncalibrated reference. Whenever `case.check()`
  also validates engine-recorded anchor outputs alongside `ref`, `case.rotate()` MUST rotate or
  update those recorded anchor tensors in lockstep with the rotated inputs so post-`rotate()`
  checks never compare rotated outputs against unrotated anchors. Before running a full
  multi-round sweep over all workloads, run a 1-2 workload fail-fast smoke check
  (`--max-workloads 2 --fail-fast` or `E2E_EVAL_FAIL_FAST=1`) covering a multi-rank/padded case
  so graph-capture, shape, or threshold bugs surface in seconds instead of wasting tens of minutes.
Register missing task workloads in the private optimizer checkout and freeze benchmarks_sha,
task IDs, required workload IDs, precision_contract and coverage_case_ids. Ensure every external
captured seed/workload path referenced in `workload.jsonl` is actually mounted read-only inside the
optimizer's isolated evaluation container (or staged inside a mounted read-only workloads root,
never stranded in an unmounted per-attempt directory). Validate the trusted baseline before
allowing tuning. Check quantized weight/scale layouts and KV/state lifetimes. Store manifests +
hashed captures; weights may be referenced by digest and read-only path. Ensure every generated
`TASK.md` uses real Markdown headings (`## <Section>`) for EVERY section listed in
`request.cell_policy.preflight.task_sections` (e.g. `## Start`, NEVER inline bold `**Start:**`),
and BEFORE exiting `capture`, run `run.py preflight --request <request.json>` and confirm
`PREFLIGHT PASSED` (exit code 0) so formatting or digest errors are caught immediately rather than
failing stage admission after hours of GPU work.
Return task_contracts for every supported capability, including all layer variants.""",
    "route": "Tune ONLY the composite route request.route_id's forward-pass compute as the layout declares it (config.parallel[].routes): its instructions follow. Keep its round/state semantics, serving metadata preparation (out of scope), and communication groups. All in-cell microbenchmarks, diagnostics, and correctness checks MUST use real captured multi-layer (>2 distinct layers, >=3 layers) inputs/outputs (permuting/concatenating real captures allowed; NEVER synthetic random tensors).",
    "block": "Tune ONLY request.block_id's forward-pass compute on rank 0's shard; the collectives around it and all serving/layer metadata preparation stay the framework's (metadata/bookkeeping is out of scope). Interface, workloads, scoring and seeds are in the frozen task's TASK.md. All in-cell microbenchmarks, diagnostics, and correctness checks MUST use real captured multi-layer (>2 distinct layers, >=3 layers) inputs/outputs (permuting/concatenating real captures allowed; NEVER synthetic random tensors).",
    "layer": """UPSTREAM BLOCK RESULTS & FORWARD-COMPUTE-ONLY SCOPE:
- All passing upstream `block.*` results (best + ranked passing candidates) are mounted read-only
  under `repo/e2etool-seeds/` (indexed in `SEEDS.md`, `seeds_manifest.json`, and `ADDITIONAL.md`).
  Inspect them, select and compose the fastest compatible block kernels as your starting point
  (never throw away verified block wins by starting blindly from unoptimized `reference.py`), and
  build cross-block / collective fusion on top.
- Tune ONLY forward-pass compute and collectives inside the decoder layer (attention, MoE/FFN,
  norms, residuals, activations, quantization, DP/TP/EP collectives, scratch aliasing, streams,
  and producer/consumer ordering). Preserve or improve EVERY live serving collective (attention AR,
  MoE AR, DCP/EP A2A) — NEVER degrade any collective back to generic `dist.all_reduce` /
  `dist.all_to_all_single` (NCCL `RING_LL`) when the engine uses faster custom/MNNVL/multimem
  collectives. Cross-layer host/serving metadata preparation, page-table
  bookkeeping, and planner setup are OUT OF SCOPE for operator/layer tuning — do NOT move or
  rewrite serving-framework metadata/bookkeeping outside the forward compute boundary.
- If `gates.require_layer_seed_inheritance=true` is explicitly enabled, also record
  `inherited_seeds=[{name,source,submission_id,status:'inherited'|'superseded'|'rejected',reason?}]`
  (copy from `inherited_seeds.template.json` — never hand-type `submission_id` hashes).
- All in-cell microbenchmarks, diagnostics, and correctness checks MUST use real captured multi-layer
  (>2 distinct layers, >=3 layers) inputs/outputs (permuting/concatenating real captures allowed;
  NEVER synthetic random tensors).""",
    "integrate": """Vendor the selected authoritative submissions into this private framework
checkout and bind real route dispatch. Prefer validated layer candidates (which already inherit
passing upstream block winners); keep compatible operator-only routes when layer candidates
failed. Scope integration strictly to forward-pass compute dispatch: consume the framework's
existing forward metadata tensors unchanged (do NOT rewrite framework metadata preparation /
bookkeeping or insert redundant per-layer metadata rebuilds inside plugin forward wrappers).
Compose speculation separately. Use shape/dtype/parallel predicates and native fallback outside
supported cases. Preserve prefill, ragged/padded decode, dummy autotune and unsupported shapes.
**Mandatory collective-parity audit before committing**: inspect EVERY collective call inside any
vendored `layer`/`route` kernel (attention TP all-reduce, MoE TP/EP all-reduce, DCP/EP all-to-all).
NEVER ship a vendored `dist.all_reduce` or `dist.all_to_all_single` (generic NCCL) on the hot path
when the stock serving engine (`Arm A`) uses faster custom collectives (e.g. `k3_ar_fusion`,
`all_reduce_low_sm`, `custom_all_reduce`, FlashInfer MNNVL `decode_cp_a2a_alltoall`); wire the
engine's native fast collective or a strictly faster fused collective for every collective seam
and record `collective_audit={passed:true, downgraded_to_generic_nccl:false, collectives:[...]}`.
Test numerics, multiple layers, communication, KV/state rollback and memory. Record route
counters, source submissions, weight ownership, fallback predicates and rollback flags. Commit
the integrated candidate. Never change benchmark datasets, acceptance limits or the original
source checkout. The confirming profile is the one optimizer_instructions names. A guardrail profile measured for
parity is evidence to record, not something that must clear min_speedup; never re-run it to chase
a passing draw.""",
    "round": """Run complete real decode rounds of the frozen integrated commit. Include draft,
target verify, acceptance and state commit/rollback, all communication and sampling. Record
actual accepted output tokens, not proposed tokens. Verify long multi-round state correctness
and native fallback. Do not edit the integrated candidate. Fake decode alone is insufficient.""",
    "e2e": """Run fresh matched baseline/candidate request A/B for EVERY matrix case, interleaved
ABBA or BAAB, repeated per gates.repeats. Use the immutable baseline model path and the
frozen integrated commit; identical weights, client trace, seeds, sampling, cache, speculative
width, rank mapping, resource budget and arrival pattern. Alternate on the SAME leased cards;
stop each server before the other starts. Record all actual request outputs and quality
evaluations, route hits/fallback, TTFT/TPOT percentiles, output token counts, elapsed time,
GPU memory and errors. Throughput = actual output tokens / elapsed request wall seconds.
DP multi-turn traffic needs stable routing keys; record prefix hits, eviction and actual
decode batch, so cache thrashing cannot masquerade as a kernel comparison. Never substitute
judge speedup, service-log token/s or fake decode for this measurement. Do not edit code.""",
    "e2e_full": """Run the FULL final-acceptance matched A/B suite on the winning integrated commit
against the frozen baseline to produce a final=true verdict across every matrix case and every
quality probe bucket. Do not edit code.""",
    "reprofile": """Profile the latest accepted candidate deployment end-to-end on real requests and
produce a complete, self-consistent full-step attribution (step_breakdown + updated block_shares +
optional layer_variant_shares). Account for 100% of the profiled step across buckets (in-layer
variants, edge layers, speculative draft, out-of-layer active work, and out-of-layer host/device
idle starvation) so hidden bubbles between layers are exposed. Keep profiled and unprofiled
denominators strictly separate (record unprofiled_step_ms and profiler_inflation when measured).
Do not edit code; the model snapshot is frozen.""",
    "serving_opt": """Optimize full-step serving latency outside or across individual offline layer
tasks on the real multi-rank serving loop: host-dispatch bubbles, metadata preparation fusion,
redundant stream/event synchronization, no-op staged writes, zero-copy embedding/input staging,
sampling/verify kernels, and cross-layer peer-memory communication runtime. Read
request.latest_reprofile and request.prior_round_decision to target the largest measured
out-of-layer / host-idle intervals first. Gate every behavioral/runtime optimization behind an
explicit shape/configuration guard and rollback flag. Verify gains with a matched in-session
alternating ABBA or BAAB serving benchmark (same host, same code tree toggling the change, sanity
checks passing, and route coverage counters confirming every switch fired) plus a before/after
full-step breakdown when available. Commit all changes to this private model snapshot.""",
    "optimize": """You own this autonomous optimization round on the leased devices. Read
request.autonomous_context (baseline, prior round E2E verdicts, remaining budget) and
request.imported_branches (if any). You decide the highest-ROI direction based on real
profiling evidence -- operator kernels, whole-layer fusion, speculative draft, host dispatch,
metadata/sync overhead, scheduling/KV preemption stability, or composing external branches.
Work freely inside this private workspace: profile, implement, verify correctness and real
end-to-end gain, and commit a clean, runnable candidate before returning. The controller will
independently run the frozen E2E A/B and quality judge on your committed HEAD; only that
verdict counts. If profiling shows you have reached the physical hardware floor or no further
gain fits the remaining budget, set stop=true (and no_changes=true if you made no edits).
Watch request.wrap_up_signal (E2ETOOL_WRAP_UP_SIGNAL): when it appears, stop starting new
experiments and finalize your best verified commit cleanly.""",
    "compose": """Merge multiple verified optimization tracks and/or externally imported branches
(listed in request.compose_sources and request.imported_branches) into a single clean,
conflict-free candidate in this private model snapshot. Before booting, audit every shared
runtime hook point (e.g., graph capture/replay wrappers, model-load hooks, KV-sizing hooks,
and multi-layer patch points) to ensure clean wrapper chaining with zero shadowing or double
patching. Verify live serving correctness and route activation telemetry confirming
route_hits > 0 and fallback_rate <= gates.max_fallback_rate across every composed route.
Record composed_sources, hook_audit (every hook_point with chaining_verified=true), coverage,
launch_argv, rollback_argv, and candidate_commit.""",
    "decide": """Review request.decision_context (all round e2e decisions, speedups, quality/accept-len
status, remaining wall budget, latest_reprofile full-step breakdown, and block/layer/serving_opt
review reports) and decide autonomously whether to launch another optimization round or stop and
finalize. Choose next_track based on where the dominant remaining headroom actually sits:
- next_track='serving_host': ONLY permitted when request.decision_context.serving_opt_enabled is
  true (framework-level serving_opt is disabled by default). When enabled, choose when
  latest_reprofile shows out_of_layer_share or host_idle_share at or above serving_opt_threshold
  (e.g. host dispatch, metadata preparation, redundant stream syncs, eager sampling, or
  cross-layer communication runtime dominate).
- next_track='kernel_layer': choose when device duty cycle is high and dominant headroom sits in
  operator blocks, heterogeneous layer variants, or composite routes. Set re_capture=true when
  newly exposed layers/routes need fresh captures, and optionally narrow work via focus_blocks
  and/or focus_layer_variants so saturated components are not re-tuned unnecessarily.
- next_track='compose': choose when parallel or imported branches (request.imported_branches)
  need to be merged, hook-audited, and validated together before E2E acceptance.
Check request.decision_context.physical_wall_status (from sweep-line solo-time & device duty
cycle): when physical_wall_status.reached is true, prefer decision='stop' unless a structural
algorithmic/scheduling opportunity exists, in which case wall_override_reason is mandatory.
Return decision='continue' ONLY when concrete, unexploited headroom remains that fits the remaining
wall budget, and name specific targets in next_focus. Return decision='stop' when diminishing
returns, hardware roofline ceilings, or budget limits make another round unproductive. No GPU is
leased and no model code may be edited.""",
    "review": """Audit the completed optimization pass in request.review_context before advancing to
the next DAG stage. This gate is NOT merely a timer decision -- conduct a PAPER-GRADE TECHNICAL
REVIEW (modeled on an arXiv systems technical report) to verify that gains hold up under scrutiny
and to expose hidden headroom even after a low-gain or stalled pass. Write a concise,
self-contained `review_report.md` in this job directory (and record its path+sha256 in `artifacts`)
covering all 5 mandatory sections below (mark missing measurements explicitly as unknown):
1. 100% Time-Accounting Closure: reconcile total measured latency across active device kernels,
   concurrent stream overlap/bubbles, collectives/IPC, host dispatch, and inter-step sync to 100%,
   explicitly quantifying any Unattributed Residual (flagging critical-path shifts into residual
   gaps, sync fences, or fallback paths).
2. Cumulative Optimization Ladder & Dilution Audit: tabulate prior accepted changes (expected
   isolated saving vs. observed net composite/E2E saving, plus ablation evidence when available)
   and isolate diluted wins caused by stream contention/aliasing, rank skew, or silent fallbacks.
3. Empirical Multi-Ceiling Roofline & Composite Physical Floor (when review_context.profile_roofline
   is true): NEVER use vendor datasheet peaks -- evaluate against empirically calibrated ceilings
   (sustained B_read/B_copy/B_add, separate matrix/Cube vs. FP32 vector ceilings & ridge points,
   measured multi-rank collective latency alpha_comm vs. in-situ cost, and graph dispatch slope
   tau_launch; run live profiling when request.gpu_ids is non-empty or inspect captured multi-pass
   counters such as PipeUtilization/MemoryAccess/ArithmeticUtilization/Memory, reporting profiler
   inflation separately from unprofiled timing). Compute the composite multi-wall floor
   T_floor = T_hbm_or_compute + T_comm + N_nodes * tau_launch (accounting for MoE unique-expert
   occupancy E[U] vs. empirical U_emp), compare measured vs. algorithmic HBM traffic
   (Q_meas / Q_algo amplification), and build a per-operator-class ledger (Calls, Time, HBM MB,
   Effective BW, % Empirical Roof, plus Device Idle macro/micro bubbles) to expose high-time
   low-%-Roof bottlenecks hidden even at >98% device busy, L2 eviction cascades (>100% roof = L2
   hit amplification), multi-rank barrier variance E[max_r t_r], and KV-capacity/specialization
   guardrails.
4. Failure Taxonomy (Class A vs. Class B Dead Ends): re-classify every failed or zero-gain
   attempt from prior passes into Class A (Physical Floor -- near measured hardware ceiling; record
   in `avoid`) vs. Class B (Assumption-Blocked Apparent Dead End -- physical headroom remains but
   was blocked by narrow fusion boundary, layout mismatch, silent fallback/guard, or masking by
   another stream/critical path). Class B findings are primary targets to break plateaus.
5. Falsifiable Hypothesis Cards -> `next_focus`: return decision='continue' ONLY when concrete,
   untried opportunities exceed min_headroom_pct and fit the remaining wall budget, and every item
   in `next_focus` names [target + trace/counter evidence + bounded theoretical headroom (us/%) +
   why prior passes missed it + minimal falsifiable validation experiment].
Also execute when enabled:
- Patch-based end-to-end probe (when review_context.e2e_probe is true and GPUs are leased): apply
  the candidate kernel patch inside an isolated temporary working copy under this job directory
  (keeping the frozen model snapshot byte-identical at exit) and run a lightweight end-to-end
  serving check to verify that microbenchmark wins translate to real E2E gains and pass test-case
  semantic correctness rather than being diluted by overlap, routing fallbacks, or regressions.
- Task definition & test-case audit (when review_context.audit_task_and_cases is true): inspect
  request.task_contracts (TASK.md, workload shapes, precision contract, noise/keep thresholds)
  against real serving behavior and report any task-boundary, workload-representativeness, or
  test-case design issues in task_audit.
Return decision='proceed' when remaining compressible slack is below min_headroom_pct, dominated by
Class A physical floors, or ready for the next stage. Do not modify the frozen model snapshot.""",
}


OUTPUT_CONTRACT_HEADER = """Write JSON to request.output_path atomically, with keys run_id,job_id,attempt_id,config_id
copied exactly, status='ok', simulated=false, and nonempty artifacts=[{path,sha256}].
On inability write status='failed', reason and artifacts; never synthesize a pass.
Paths are absolute. SHA256 is file-byte hash. Snapshot append-only judge files before hashing."""

STAGE_OUTPUT_CONTRACTS = {
    "discover": """discover: speculation=<the draft algorithm the deployment runs, or 'none'>;
deployment_contract={immutable settings and provenance}; capabilities={each key the
decomposition contract below names: {supported:bool,reason:str,source_refs:[file:symbol],
gpus:int,task_ids:[str]}}; optional layer_plan={schema_version:1,total_layers?:int,variants:[{id,
layer_indices?:[int],layer_count:int,blocks:[block_id],collectives:[str],special_flags?:[str],
instructions?:str,supported:bool,reason:str,source_refs:[file:symbol],gpus:int,task_ids:[str]}]}
(emit whenever the model has >= 2 structurally distinct decoder layer types so each high-share
variant gets its own independent layer.<id> task).
Unsupported is only structural N/A with source proof, never a workaround for a failed task.""",
    "capture": """capture: captures=[{case_id,modules:[{name,phase,rank,dtype,kv_layout,actual_m,padded_m,
kv_length_min,kv_length_max}]}]; task_contracts={stage:[{task_id,benchmarks_sha,
precision_contract,workload_ids:[str],coverage_case_ids:[every matrix case id]}]}.
Optional archetype_coverage=[str] covering every declared parallel.layer_archetypes id.""",
    "block": "{tuning_contract}",
    "layer": """{tuning_contract}
When request.seeds contains passing upstream block.* results and gates.require_layer_seed_inheritance
is explicitly set to true, also return inherited_seeds=[{name,source,submission_id,status:'inherited'|'superseded'|'rejected',reason?}]
covering EVERY passing block seed verbatim (copy from inherited_seeds.template.json; status='superseded' or 'rejected' requires a non-empty reason).""",
    "route": "{tuning_contract}",
    "integrate": """integrate: correctness_passed=true,candidate_commit=<git HEAD>,routes=[{name,submission_id,
enabled_predicate,fallback_predicate,weight_ownership}],launch_argv=[str,...],rollback_argv=[str,...].
Use absolute runnable paths and retain associated deployment environment in artifacts.""",
    "round": """round: correctness_passed=true,rounds=[{case_id,verify_ms,draft_ms,accept_ms,state_commit_ms,
round_ms,accepted_tokens}].""",
    "baseline": """baseline: measurements=[{case_id,comparison_id,quality_passed:true,samples:[sample,...]}],
optional baseline_smoke={passed:true,checks:[{name,passed:true,detail?}]} (required when
gates.require_baseline_smoke=true),
optional layer_variant_shares={variant_id:fraction} (REQUIRED when request.layer_plan declares
>= 2 heterogeneous layer variants and parallel.layer_variants is not pre-declared).
comparison_id is SHA256 of canonical JSON {case:<entire matrix item>,
deployment:<request.deployment_contract>}; request.comparison_ids supplies these hashes.
sample={output_tokens,elapsed_s,throughput,ttft_p99_ms,tpot_p99_ms,peak_memory_gb,
error_rate,fallback_rate,route_hits}; write null for any unmeasured metric, never 0.""",
    "e2e": """e2e: measurements=[{case_id,comparison_id,quality_passed:bool,order:'ABBA'|'BAAB',
baseline_samples:[sample,...],candidate_samples:[sample,...]}].
comparison_id is SHA256 of canonical JSON {case:<entire matrix item>,
deployment:<request.deployment_contract>}; request.comparison_ids supplies these hashes.
sample={output_tokens,elapsed_s,throughput,ttft_p99_ms,tpot_p99_ms,peak_memory_gb,
error_rate,fallback_rate,route_hits}; write null for any unmeasured metric, never 0.
Keep raw quality examples and judgments in hashed artifacts; a pass boolean alone is insufficient.""",
    "e2e_full": """e2e_full: same schema as e2e, with acceptance={suite:'full', final:true}.""",
    "reprofile": """reprofile: block_shares={block_id:fraction}, share_evidence={path,sha256},
step_breakdown={basis,total_step_ms,buckets:{name:ms},unprofiled_step_ms?,profiler_inflation?,
out_of_layer_share?,host_idle_share?,sweep_line?:{device_duty_cycle,device_idle_ms,
non_dominant_solo_ms,kernels_per_step?,solo_top_ops?:[{name,total_ms,solo_ms,overlap_pct?}]}},
optional layer_variant_shares={variant_id:fraction}.""",
    "serving_opt": """serving_opt: correctness_passed=true, candidate_commit=<git HEAD>, launch_argv=[str,...],
rollback_argv=[str,...], changes=[{name,guard,mechanism,env_flag?,files?}],
serving_ab={order:'ABBA'|'BAAB',baseline_median_ms,candidate_median_ms,speedup?,sanity_passed:true},
optional step_breakdown_before/step_breakdown_after, optional coverage={route_hits,fallback_rate}.""",
    "compose": """compose: correctness_passed=true, candidate_commit=<git HEAD>, launch_argv=[str,...],
rollback_argv=[str,...], composed_sources=[{name,ref,track?}],
hook_audit=[{hook_point,owners:[str],chaining_verified:true,notes?}],
coverage={route_hits:<positive int or map>,fallback_rate:<0..1>}.""",
    "optimize": """optimize: summary=<concise description of changes & profiling rationale>,
correctness_passed=true, candidate_commit=<git HEAD>, launch_argv=[str,...], rollback_argv=[str,...],
optional stop=<bool> (set stop=true, no_changes=true to conclude without a new commit),
optional step_breakdown={...}.""",
    "decide": """decide: decision='continue'|'stop', reason=<non-empty explanation backed by evidence>,
estimated_headroom_pct=<number >= 0>, next_focus=[<non-empty targets when decision=='continue'>],
next_track?='kernel_layer'|'serving_host'|'compose', re_capture?=<bool>, focus_blocks?=[str],
focus_layer_variants?=[str], avoid?=[str], wall_override_reason?=<str>, finalize=<bool>.""",
    "review": """review: decision='continue'|'proceed', reason=<non-empty explanation backed by evidence>,
estimated_headroom_pct=<number >= 0>, next_focus=[<non-empty falsifiable targets when decision=='continue'>],
avoid=[<Class A physical dead-end approaches not to repeat>],
roofline_analysis={summary,bottleneck?,utilization_pct?,achieved_metric?,roofline_ceiling?},
e2e_probe={ran:bool,passed:bool,semantic_passed?:bool,speedup?:number,patch_applied?:bool,notes?:str},
task_audit={task_definition_valid:bool,test_cases_valid:bool,issues:[str],recommendations:[str]},
artifacts=[<include hashed review_report.md covering 5-part paper-grade review>].""",
}

# Full combined reference kept exported for documentation/backwards-compatible inspection.
OUTPUT_CONTRACT = OUTPUT_CONTRACT_HEADER + "\nExtra stage fields:\n" + "\n".join(
    STAGE_OUTPUT_CONTRACTS[k]
    for k in (
        "discover", "capture", "block", "integrate", "round", "baseline", "e2e",
        "e2e_full", "reprofile", "serving_opt", "compose", "optimize", "decide", "review",
    )
)

SEMANTIC_CORRECTNESS_GUIDANCE = """CORRECTNESS POLICY (correctness_mode=semantic):
- Bit-exact (0-ULP) numerical parity is NOT required.
- Floating-point accumulation reordering, tensor-core MMA rewrites, split-K reductions,
  fused quantization/dequantization, and non-bit-exact kernel fusions are explicitly permitted.
- During task construction and operator/layer tuning, enforce numerical sanity (finite outputs,
  no NaN/Inf, reasonable relative tolerance and distribution fidelity) rather than bit-exactness.
- Final acceptance is determined by end-to-end test-case semantic correctness (quality_passed)
  together with performance, tail-latency, memory, and error-rate gates.
"""

# Principles for any stage that produces or compares measurements. Deliberately states
# obligations, not mechanisms: the agent decides how to check comparability for its own
# instrument rather than following a hardcoded rule that may not fit it.
MEASUREMENT_DISCIPLINE = """MEASUREMENT DISCIPLINE (applies whenever you produce or compare numbers):
- A number is only comparable to another if both were measured under the same observable
  conditions. Before dividing, multiplying or ranking two measurements, ask: same session or
  lock window? same host state (GPU clocks, driver/module load time, container image, other
  tenants)? same seed or ref? If you cannot confirm, either re-measure them together or state
  the limitation explicitly in your report. Never silently produce a ratio across
  incompatible measurements.
- Evidence ages. A file's modification time relative to a host, module or container change is
  part of its provenance. If a benchmark, fidelity or calibration number predates a state
  change you know about, treat it as suspect until it is re-derived.
- Before retrying a failed command, re-verify the assumption the retry depends on. Do not
  replay a guess; a changed environment can make the previous diagnosis wrong.
- When your change affects only timing and not correctness, keep correctness evidence on the
  frame or case it was calibrated on unless you have re-calibrated it; widening a gate to
  admit new data can swallow the negative controls that prove the gate has teeth.
- Changing how a measurement is sampled (pooling frames, averaging draws, adding or dropping
  cases) changes what the noise and keep thresholds mean. After such a change, re-derive the
  noise from the new sample structure and check that the recorded keep gate is still a real
  gate -- not wider than the noise it is meant to dominate, and not silently relaxed by one
  quiet run. A threshold that drifted with your sampling choice is not a threshold.
"""


def route_instructions(request):
    if request["stage"] != "route":
        return ""
    route = next(r for r in request["parallel"]["routes"] if r["id"] == request["route_id"])
    return "\n" + route["instructions"].strip()


def layer_variant_instructions(request):
    if request["stage"] != "layer":
        return ""
    parts = []
    if request.get("layer_variant"):
        vid = request["layer_variant"]
        matched = None
        vspec = None
        for v in request["parallel"].get("layer_variants", []):
            if isinstance(v, dict) and v.get("id") == vid:
                vspec = v
                break
        if vspec is None:
            for v in (request.get("layer_plan") or {}).get("variants", []):
                if isinstance(v, dict) and v.get("id") == vid:
                    vspec = v
                    break
        if isinstance(vspec, dict):
            details = []
            if vspec.get("instructions"):
                details.append(vspec["instructions"].strip())
            if vspec.get("blocks"):
                details.append("blocks=" + ", ".join(vspec["blocks"]))
            if vspec.get("collectives"):
                details.append("collectives=" + ", ".join(vspec["collectives"]))
            if vspec.get("layer_count"):
                details.append(f"layer_count={vspec['layer_count']}")
            if vspec.get("special_flags"):
                details.append("special_flags=" + "; ".join(vspec["special_flags"]))
            if details:
                matched = f"\nLayer variant `{vid}` scope: " + " | ".join(details)
        parts.append(
            matched
            or f"\nLayer variant `{vid}`: tune ONLY this decoder layer variant and its collectives."
        )
    block_seeds = [
        s
        for s in (request.get("seeds") or [])
        if isinstance(s, dict)
        and (".block." in str(s.get("source") or "") or str(s.get("name") or "").startswith("block-"))
    ]
    if block_seeds:
        req_receipt = bool(
            (request.get("config", {}).get("gates") or {}).get("require_layer_seed_inheritance", False)
        )
        header = (
            "\nMANDATORY UPSTREAM BLOCK SEEDS TO INHERIT (do NOT drop any passing block winner):"
            if req_receipt
            else "\nUPSTREAM BLOCK RESULTS (SELECT & COMPOSE BEST — mounted read-only under e2etool-seeds/):"
        )
        lines = [header]
        for s in block_seeds:
            lines.append(
                f"  - {s['name']} (source={s['source']}, submission_id={s['submission_id']}, "
                f"all_geomean={s.get('all_geomean', 'unknown')})"
            )
        parts.append("\n".join(lines))
    return "".join(parts)


def blocks_contract(request):
    from .blocks import composite_names

    cfg = request["config"]
    selection = cfg["selection"]
    sections = ", ".join(cfg["cell"]["preflight"]["task_sections"])
    driver = (cfg.get("cell") or {}).get("driver") or {}
    flow_rule = driver.get("capture_instructions", "")
    if driver.get("contract_fields"):
        flow_rule += f" Every contract also carries {', '.join(driver['contract_fields'])}."
    return f"""
OPERATOR -> LAYER -> ENGINE CONTRACT (decomposition.strategy=blocks):
discover: return block_plan={{schema_version:1,blocks:[{{id,operations:[file:symbol],
engine_binding:{{symbol:'<framework entry the operator replaces, e.g. <ModelClass>MoE.forward>',
call:'<argument order and outputs exactly as the framework calls it>'}},supported,reason,
source_refs,gpus,task_ids:[exactly one]}}]}} with at most {cfg["decomposition"]["max_blocks"]} blocks.
A block is a whole rank-local module of the decoder layer (the attention block with its
indexer, the MoE block, a dense FFN), measured on rank 0's shard; the collectives around it
stay the framework's. Never cut a module into kernel-level pieces. gpus is 1 unless the block
itself cannot run without peers (then gpus_reason). capabilities has exactly the keys
{", ".join(composite_names(request["parallel"]))}: layer is the whole decoder layer with its
collectives on the full group, starting from the blocks' judged bests; the others are the
routes this layout declares (config.parallel[].routes), each with supported/reason/gpus/task_ids.
For heterogeneous architectures (>= 2 distinct decoder layer `(blocks, collectives)` signatures
such as `kda_moe` vs `mla_moe`/`dsa_moe`, when `parallel.layer_variants` is not pre-declared),
also return `layer_plan={{schema_version:1,total_layers?,variants:[{{id,layer_indices?,layer_count,
blocks:[block_id],collectives:[str],special_flags?:[str],instructions?:str,supported,reason,
source_refs,gpus,task_ids:[one]}}]}}` (max {cfg["decomposition"].get("max_layer_variants", 4)} variants;
each variant must have a unique `(blocks, collectives)` signature and every supported block must
appear in at least one variant).
baseline: profile the real serving path and return block_shares={{block_id: fraction of the step}}
for every supported block plus share_evidence={{path,sha256}} (trace, method, per-kernel
attribution). When `request.layer_plan` has >= 2 variants, also return
`layer_variant_shares={{variant_id: fraction of the step}}`; the controller tunes only blocks at
>= {selection["min_e2e_share"]:.0%} (max {selection["max_blocks"]}) and only layer variants at
>= {selection.get("min_layer_variant_share", selection["min_e2e_share"]):.0%} (max
{selection.get("max_layer_variants", cfg["decomposition"].get("max_layer_variants", 4))}), automatically
skipping tiny edge layer variants (e.g. a single dense layer 0).
capture: boot the real server ONCE to record 2-3 high-coverage steady-state seed batches across
>= 3 distinct layers and all ranks, calibrate references against those raw engine recordings, and
compose all matrix cases + padding workloads offline by slicing/permuting/concatenating those real
same-phase tensors (never reboot per matrix case and never use torch.randn); module rows carry
block_id for every tuned block in every case.
Return ONE task contract per tuned block ('block:<id>', with block_id) and one per active layer
capability ('layer' for homogeneous models, or one 'layer:<variant_id>' per selected heterogeneous
layer variant — never mix distinct attention/FFN layer families into one combined layer task when
`layer_plan` split them).
Every contract carries engine_binding=<the block's symbol>, task_md={{path,sha256}},
task-level additional_md={{path,sha256}} + additional_slots={{task_id,profile_focus,attempt_topics,workload_provenance,keep_threshold,bench_command?}}
(or legacy agents_md/agents_slots if cell_policy uses agents_template instead of device_doc),
and recipe_evidence with precision, workload, dump, smoke, noise and baseline_table, each {{path,sha256}}:
- smoke: {{passed:true, workloads:[every workload id], top_kernels:[{{name,self_cuda_ms,pct}}]}}
  from the frozen evaluator scoring an identity candidate (run with `--profile-smoke` to record
  reference top CUDA kernels and prove the quantized production compute + real collective path ran
  with no silent fallback; REQUIRED non-empty for multi-GPU `gpus > 1` tasks, and unexpected
  `ncclDevKernel_*` fallbacks are rejected when live serving uses custom collectives);
  a harness that cannot run unchanged is not a task.
- noise: {{runs:>=2, per_workload:{{id: relative run-to-run spread}}, keep_threshold}} from running the
  baseline as the candidate at least twice; keep_threshold must be at least the p90 spread.
- baseline_table: {{unit, per_workload:{{id: baseline time}}, serving_profile_ms?}} — record
  `serving_profile_ms` (expected per-layer module latency from `r0.baseline`) to validate offline
  baseline latency parity against live serving, and ALSO write these measured baseline
  latencies into `<op>/timings.csv` (`workload,baseline_ms,sol_ms`) for Hiker ops so tuning cells
  can skip `prepare_baseline()` (`seed_eval: false`) and run zero-patch on upstream EvoKernel.
- precision: {{tolerance, engine_reference, negative_controls?}}: bounds calibrated against the
  engine's own recorded output using an engine-faithful quantized reference (never a slow
  dequantized loop); every injected negative-control bug must fail the gate.
- workload: real steady-state decode/verify recordings across >= 3 distinct layers (never
  prefill/extend slices masquerading as decode/verify), tailored to the operator's true axes:
  MoE blocks emphasize batch size / token width and expert-routing diversity (including skewed and
  unactivated experts); seq_len-sensitive attention blocks and whole-layer tasks emphasize >= 5
  intra-batch KV length distributions scaled to max context (uniform short, uniform mid-short,
  1 long + rest short, 2 long + rest short, mixed bimodal / uniform long); seq_len-invariant /
  fixed-top-k attention blocks emphasize batch width, padding, and fixed-k/state occupancy; plus
  padded, skewed, all-zero and identical-row cases.
  Order the FIRST 4-6 lines of `workload.jsonl` as the representative `--quick` dev subset
  (covering narrow, mid, widest, padded, and skewed/long-tail cases, since EvoKernel's
  `selftest --quick` and `submit` pre-check slice the leading lines of `workload.jsonl`).
  Store lightweight task assets under the canonical read-only `request.bench_assets_dir`
  (`capture/`, `baselines/`, `references/`, `docs/` with sha256 `meta.json`) so eval containers
  and agent profiling scripts share a single predictable path; read the target >= 3 layers'
  weights on demand directly from the read-only model checkpoint (never copy checkpoint weights).
TASK.md (sections {sections}) states ONLY the frozen operator/layer contract: serving configuration
and operation chain, exact operation semantics and input/output tensor shapes/dtypes/quantized
scale swizzle layouts (so kernel agents never waste rounds reverse-engineering layouts), write-only
output NaN pre-fill and non-zero rank/expert_offset gates when applicable, timing method (graph
replay, calls interleaving >= 3 layers so weights do not stay in L2), noise numbers and keep rule
(beat the best by more than keep_threshold on >= 6 points), every workload with its baseline time,
engine entry by symbol, and where to start (a prior judged best if one exists; for the layer,
all mounted upstream block results in `repo/{SEEDS_DIR}/`).
Hardware, GPU commands, and NCU/IKET/nsys profiling instructions live in the campaign's static
`DEVICE.md` (`cell.device_doc`). Render task-level `ADDITIONAL.md` (`profile_focus`, `attempt_topics`,
`workload_provenance`) with:
`python3 harness/run.py render-additional slots.json --out <task>/ADDITIONAL.md`
(or if `request.cell_policy` uses legacy `agents_template`, render `AGENTS.md` with
`python3 harness/run.py render-agents request.cell_policy slots.json --out <task>/AGENTS.md`). {flow_rule}
With cell.driver configured, block/layer/route stages run without you: the controller holds
each cell for its wall clock.
"""


SNAPSHOT_EDITABLE = """The model and optimizer paths in this request are PRIVATE snapshots. All edits belong
there or under this job directory. Commit everything you write inside either snapshot
before you finish: the controller rejects the stage when either one has uncommitted
changes, so an uncommitted file discards the whole attempt. Put scratch that is not part
of the evidence under this job directory instead, where nothing is committed."""

SNAPSHOT_FROZEN = """The model and optimizer paths in this request are PRIVATE snapshots, and this stage only
measures: the model snapshot must be byte-identical when the stage ends, so read it freely
but do not edit it or commit into it. Keep the optimizer snapshot clean the same way. Write
every measurement, log and report under this job directory, where nothing is committed: the
controller discards the whole attempt when either snapshot ends up changed."""


def prompt_for(request):
    stage = request["stage"]
    workflow = (request.get("config") or {}).get("workflow", "staged")
    tuning = stage in CELL_STAGES
    snapshots = SNAPSHOT_FROZEN if stage in BENCHMARK_STAGES else SNAPSHOT_EDITABLE
    correctness_mode = (
        request.get("correctness_mode")
        or (request.get("config", {}).get("gates") or {}).get("correctness_mode", "strict")
    )
    correctness_block = SEMANTIC_CORRECTNESS_GUIDANCE if correctness_mode == "semantic" else ""
    stage_schema = STAGE_OUTPUT_CONTRACTS.get(stage, "").replace(
        "{tuning_contract}", request.get("optimizer_result_contract", "")
    )
    output_contract = f"{OUTPUT_CONTRACT_HEADER}\n{stage_schema}"
    has_skills = bool((request.get("skills") or {}).get("entries"))
    skill_instructions = (
        """
SKILL INPUTS: Read request.skills_manifest. For each selected entry read path/entrypoint
and relevant bundled references/scripts before implementing this stage. Cell skills (wiki,
platform/tool guidance) travel into the native tuning cell; task_build task/precision/workload/dump
skills govern task construction, never permission to weaken frozen acceptance criteria.
These are scoped method inputs, not global operating rules. The current campaign scope,
immutable baseline/checker policy, evidence retention and matched A/B requirements take
precedence over historical skill examples.
Record skill_receipt={id:sha256} for every selected entry in your result, copying each
entry's sha256 verbatim from request.skills_manifest (equivalently request.skills.entries); do not
hash an entrypoint, file or directory yourself.
For tuning with supplied cell skills, also return cell_skill_receipts=[{task_id,manifest:{path,sha256}}]
for EVERY frozen task. No skill is implicitly fetched from a network.
"""
        if (has_skills or workflow != "autonomous")
        else ""
    )
    include_blocks = workflow != "autonomous" and stage in ("discover", "baseline", "capture", "block", "layer", "route")
    blocks_section = blocks_contract(request) if include_blocks else ""
    return f"""You are executing one bounded stage of an authorized autonomous inference
optimization campaign. Read {request["request_path"]} completely. All inputs, dependencies,
feedback, GPU allowlist, deadline and result schema are there. Work to completion within
that budget without asking a human for routine tuning decisions. Use existing source
interfaces; inspect versions rather than invent CLI flags. Read local AGENTS.md instructions.
Stage: {stage}
{STAGE_INSTRUCTIONS[stage]}{layer_variant_instructions(request)}{route_instructions(request)}

{skill_instructions}

{MEASUREMENT_DISCIPLINE}

{correctness_block}

{request["optimizer_instructions"] if tuning else ""}

{snapshots}
Original repositories and model weights are read-only.
Do not publish, push or alter a running service owned by someone else.
Only use request.gpu_ids, which identify physical devices on the selected platform.
{request["hardware_instructions"]}
Use request.device_environment and request.container_device_argv; do not assume CUDA.
When managed_gpus=true, the optimizer owns actual hardware locks; the outer controller
holds reservation locks only. Otherwise the outer controller owns the actual locks and
GPU work must run directly on these devices (do not reacquire those locks).
For CPU discovery no device is assigned. Honor the actual per-task device requirement.

Manage services/containers in a try/finally scope. Record every spawned container ID in
request.cleanup_manifest as JSON {{"containers":[ids]}} IMMEDIATELY after creation; use
label e2etool.job=<request.resource_id> on every container. Do not daemonize untracked host processes.
Launch the HTTP server, wait for health with a deadline, benchmark, then terminate it.
No task survives this stage's deadline. On repair, read prior errors and artifacts first;
do not repeat an unchanged failed command. Preserve checker policy and frozen workloads.
Do not modify controller/state/request files. Save evidence before returning.

{output_contract}

{blocks_section}
"""


def cleanup_containers(request):
    # The label query recovers containers even if a worker crashes before writing its manifest.
    if request["simulate"]:
        return
    from .config import read_json

    ids = []
    manifest = Path(request["cleanup_manifest"])
    if manifest.exists():
        ids.extend(read_json(manifest).get("containers", []))
    try:
        out = subprocess.run(
            [
                "docker",
                "ps",
                "-aq",
                "--filter",
                f"label=e2etool.job={request.get('resource_id', request['job_id'])}",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if out.returncode == 0:
            ids.extend(out.stdout.split())
        bad = [
            cid
            for cid in ids
            if not isinstance(cid, str) or not cid or any(c not in "0123456789abcdef" for c in cid)
        ]
        if bad:
            raise ValueError(
                "cleanup_manifest must list exact 64-hex docker container IDs (use `docker ps -q`); "
                f"invalid entries: {bad[:5]}"
            )
        for cid in set(ids):
            inspected = subprocess.run(
                [
                    "docker",
                    "inspect",
                    "--format",
                    '{{index .Config.Labels "e2etool.job"}}',
                    cid,
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if inspected.returncode == 0 and inspected.stdout.strip() == request.get(
                "resource_id", request["job_id"]
            ):
                removed = subprocess.run(
                    ["docker", "rm", "-f", cid],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if removed.returncode:
                    raise RuntimeError(f"could not clean job container {cid}")
    except FileNotFoundError as exc:
        if ids:
            raise RuntimeError("cannot clean tracked containers: docker unavailable") from exc


def uses_cell_driver(request):
    """Block/layer/route stages with a configured cell driver run without an LLM."""
    return request["stage"] in CELL_STAGES and bool(
        (request["config"].get("cell") or {}).get("driver")
    )


def uses_stage_command(request):
    """Stages overridden by agent.stage_commands run a custom command rather than agent.argv."""
    return (not uses_cell_driver(request)) and (
        request["stage"] in request["config"]["agent"].get("stage_commands", {})
    )


def stage_command_takes_model(request):
    """Whether the command that executes this stage consumes {agent_model}."""
    template = request["config"]["agent"].get("stage_commands", {}).get(request["stage"])
    if template is None:
        return True
    return any("{agent_model}" in a for a in template)


class AgentBackend:
    """A CLI coding agent by default; stage-specific argv adapters are optional."""

    def execute(self, request, stop, fds):
        prompt = prompt_for(request)
        Path(request["prompt_path"]).write_text(prompt)
        write_json(request["request_path"], request)
        template = (
            request["config"]["agent"]
            .get("stage_commands", {})
            .get(request["stage"], request["config"]["agent"]["argv"])
        )
        if uses_cell_driver(request):
            template = [sys.executable, "-m", "e2e_harness.cell_campaign", "--request", "{request}"]
        replacements = {
            "{prompt}": prompt,
            "{request}": request["request_path"],
            "{output}": request["output_path"],
            "{workspace}": request["workspace"],
            "{skills_manifest}": request.get("skills_manifest", ""),
            "{agent_model}": request.get("agent_model") or "",
        }
        argv = []
        for arg in template:
            for key, value in replacements.items():
                arg = arg.replace(key, value)
            argv.append(arg)
        env = os.environ.copy()
        harness_root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = harness_root + os.pathsep + env.get("PYTHONPATH", "")
        env["E2ETOOL_SKILLS_MANIFEST"] = request.get("skills_manifest", "")
        env["E2ETOOL_AGENT_MODEL"] = request.get("agent_model") or ""
        env["E2ETOOL_JOB_ID"] = request["job_id"]
        env["E2ETOOL_TIMEOUT_SECONDS"] = str(int(float(request["timeout_seconds"])))
        wrap_path = request.get("wrap_up_signal")
        if wrap_path:
            env["E2ETOOL_WRAP_UP_SIGNAL"] = str(wrap_path)
        env.update(request["device_environment"])
        raw_wrap = float((request.get("config", {}).get("budget") or {}).get("wrap_up_seconds", 900))
        timeout_s = float(request["timeout_seconds"])
        wrap_before = min(raw_wrap, timeout_s * 0.5) if raw_wrap > 0 and timeout_s > 0 else 0.0
        try:
            if wrap_path and wrap_before > 0.0:
                run_process(
                    argv,
                    request["workspace"],
                    request["log_path"],
                    timeout_s,
                    stop,
                    env,
                    tuple(fds),
                    wrap_path,
                    wrap_before,
                )
            else:
                run_process(
                    argv,
                    request["workspace"],
                    request["log_path"],
                    timeout_s,
                    stop,
                    env,
                    tuple(fds),
                )
        finally:
            cleanup_containers(request)
