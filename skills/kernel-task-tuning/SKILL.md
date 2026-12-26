---
name: kernel-task-tuning
description: Open-source guide for building and running operator and whole-layer kernel optimization tasks — steady-state recording, operator-aware workload design (MoE batch/routing vs seq_len-sensitive/invariant attention with >= 5 intra-batch length distributions), engine-faithful quantized references, precision calibration with mandatory negative controls, and single-stream/GPU hygiene. Chinese copy: SKILL.zh.md.
---

# Kernel Task Tuning: Workloads, Precision Gates, and Cell Operations

> Chinese version: [SKILL.zh.md](SKILL.zh.md)  
> Related skills: `serving-plugin-port` (recording & integration), `serving-plugin-testing` (E2E speed & accuracy).

## When to Use

Use this guide when constructing frozen optimization tasks (`capture`) or operating isolated
tuning cells (`block.*`, `layer`, `route`) for large-model inference.

### Placeholders Used in This Guide
- `<optimizer>`: Kernel optimizer workspace.
- `<experiment>`: External experiment configuration directory.
- `<cell>`: Active isolated tuning cell directory.
- `<plugin>`: Out-of-tree serving plugin checkout.
- `<workloads>`: Read-only host store for recorded tensors outside `<optimizer>`.
- `<checkpoint>`: Read-only model checkpoint directory.
- `<lockdir>`: Shared host GPU lock directory.

---

## 1. Core Principles

1. **Coarse-grained functional block decomposition -> heterogeneous layer pipeline**: Partition blocks
   along **communication boundaries** into complete rank-local functional blocks (e.g., full MoE
   block covering front projection + router + quant + routed experts + shared expert + back
   projection; full attention block) rather than tiny fragmented sub-ops, so kernel agents can fuse
   across sub-operator boundaries. For heterogeneous models with >= 2 structurally distinct decoder
   layer `(blocks, collectives)` signatures (e.g. `kda_moe` vs `mla_moe`/`dsa_moe`, plus a dense
   edge layer like `kda_mlp`), emit `layer_plan` in `r0.discover` and measure
   `layer_variant_shares` in `r0.baseline` so high-share variants automatically expand into
   independent `layer.<variant>` tasks (each mounting only its matching upstream `block.*` winners
   via `ADDITIONAL.md` / `e2etool-seeds/`) while tiny edge layers are skipped and minor per-layer
   flags stay in `special_flags`. Followed by optional composite routes, integration, and matched
   end-to-end A/B testing. Framework/host tuning (`serving_opt`) stays disabled unless explicitly
   opted in.
2. **Forward-compute-only scope (no metadata optimization)**: Operator and layer tuning (`block.*`,
   `layer`, `route`) covers **only** forward-pass compute kernels and in-layer collectives
   (attention, MoE/FFN, norms, activations, quantization, residuals, TP/EP/DP collectives).
   Serving-framework metadata preparation, KV/page-table planning, and cross-layer host bookkeeping
   are **explicitly out of scope** — consume already-prepared metadata tensors as read-only inputs
   to `forward()`.
3. **Engine-faithful quantized reference & collectives (anti-fake-speedup & latency/kernel parity)**:
   Every task's `reference` must run the serving engine's actual quantized execution path, weight
   layout, **production collective backend** (for multi-GPU `layer`/`route` tasks), and latency
   profile. **Never** replace quantized production kernels with a slow dequantized Python reference
   loop, **never** substitute generic `dist.all_reduce` / `dist.all_to_all_single` (NCCL `RING_LL`)
   in a multi-GPU `layer` reference when live serving uses custom/fused collectives (such as
   `k3_ar_fusion`, `all_reduce_low_sm`, `custom_all_reduce`, or FlashInfer MNNVL `decode_cp_a2a` —
   doing so inflates offline baselines and risks shipping slow NCCL on integration), and **never**
   insert extra per-call `workspace.zero_()`, `.contiguous()`, or `.clone()` calls inside `run()`
   that the stock serving engine only executes once during setup. During capture smoke validation,
   run `eval.py --profile-smoke` to record `top_kernels` in `smoke.json` (mandatory on multi-GPU
   tasks; blocks silent compute and NCCL collective fallbacks via `gates.require_collective_parity`)
   and record `serving_profile_ms` in `baseline_table.json` to prove offline baseline latency
   matches live `r0.baseline` within `gates.baseline_parity_bounds` (default `[0.5, 2.0]`).
4. **Read-only weights read on demand, never copied**: Load ONLY the target >= 3 layers' weight
   shards on demand directly from the read-only `<checkpoint>` mount (e.g., via `safetensors.safe_open`
   and the checkpoint index) and apply the engine's own post-load weight transform in `setup()`.
   Never copy checkpoint weights into task, cell, or asset directories.
5. **Lightweight canonical read-only task package (`bench_assets/`)**: Store lightweight task assets
   (`capture/` steady-state tensors + `meta.json` sha256, `baselines/` read-only engine source for
   semantics, optional `references/` prior winning seed, and `docs/`) under the run's canonical
   `request.bench_assets_dir`, and pin exact SHA-256 digests (`benchmarks_sha`, `evaluator_sha256`).
   Never edit shared evaluator code while a run is active.

---

## 2. Step-by-Step Task Construction

### Step 1: Define the Exact Operator Contract & Minimal 5-File Task Package
- Specify the per-rank mathematical definition (**exact operation semantics**, accumulation dtype,
  activation/norm formulas), input/output tensor **shapes, dtypes, and quantized weight/scale
  swizzle layouts** (so tuning agents never waste rounds reverse-engineering layouts), collective
  boundaries (rank-local blocks exclude collectives; `layer` owns them), write-only output `NaN`
  pre-fill rules, and starting baseline/seed mode.
- For EvoKernel/Hiker custom ops, package the minimal 5-file op directory (`definition.json`,
  `reference.py`, `workload.jsonl`, `timings.csv`, `eval.py` — no `baseline.py` needed once
  `timings.csv` records `workload,baseline_ms,sol_ms` for every workload row) paired with the
  lightweight read-only `request.bench_assets_dir` (`capture/`, `baselines/`, `references/`, `docs/`).
- **Order the leading 4–6 lines of `workload.jsonl` as the representative `--quick` dev subset**
  (covering narrowest, mid, widest, padded, and skewed/long-tail cases), because EvoKernel's
  `hiker selftest --quick` and `hiker submit` pre-check slice the first lines of `workload.jsonl`.

### Step 2: Minimal Steady-State Seed Recording (Single Server Boot)
- **Verify & rewrite capture hooks for the live serving engine/version**: Any pre-existing
  capture hook in `<plugin>` is tied to the specific serving-engine version it was originally
  written for (module `forward()` signatures, batch-info dataclass fields, residual-stream /
  layer-seam layout, KV-pool attributes). Before launching the seed-capture server, inspect
  the live serving engine's actual source in the target environment; if running on a different
  engine or a different version where parameters/APIs differ, **have the capture agent rewrite
  or adapt the capture hook** for that live runtime (prefer `*args, **kwargs` forwarding,
  `getattr` fallbacks, and `try/except` isolation around save callbacks so a recorder bug
  never crashes serving workers). Whenever a layer-level capture wrapper sets an active-layer
  sentinel (e.g. `cap.layer = layer_id`), **always** reset it in a `try ... finally: cap.layer = -1`
  block and guard inner sub-module hooks with `layer.layer_id == cap.layer`; also launch the
  capture server with overlap scheduling disabled so unwrapped sibling layers never overwrite
  a target layer's recorded tensors.
- Boot the unmodified stock serving path (all experimental fused roles OFF, CUDA graphs
  enabled everywhere except the single module being recorded) **once** and record **2–3
  high-coverage steady-state seed batches** instead of rebooting the server to live-capture
  every matrix case one by one:
  - **Seed A (wide long-context pool)**: `bs = max_bs` long-context requests in steady-state
    `DECODE` / `TARGET_VERIFY` across all ranks, providing real long KV pages, activations,
    routing distributions, and multi-rank layer seams.
  - **Seed B (wide short/mid-context pool)**: `bs = max_bs` short/mid-context requests in
    steady-state `DECODE` / `TARGET_VERIFY`, covering sequences below and straddling sparse
    top-k thresholds.
  - **Optional Seed C (`bs=1` anchor)**: one `bs=1` steady-state recording for single-request
    calibration verification.
- **Skip warm-up steps**: Record steady-state `DECODE` and `TARGET_VERIFY` steps (after
  enough decode iterations for traffic to diversify). Avoid the first step after prefill,
  where shared prefixes create degenerate routing.
- **No phase substitution**: Never slice `EXTEND` / prefill activations to impersonate
  steady-state decode or target-verify workloads.
- **Multi-layer diversity**: Capture **>= 3 distinct layers** (for example, early, middle,
  and late decoder layers) so consecutive calls in the replay chain rotate across distinct
  layer weights rather than hitting warm L2 cache.
- **Offline real-tensor composition**: After calibrating `reference` against those raw seed
  recordings, compose **all matrix cases and padding workloads offline** by slicing,
  page-truncating recorded KV sequences to target lengths, permuting, or concatenating real
  captured same-phase rows/sequences/KV blocks (zero `torch.randn`, zero redundant server
  restarts). Compute each composed workload's authoritative reference output with the
  calibrated engine-faithful `reference` kernel.
- Delete failed or superseded recordings immediately; never modify a capture script while it
  is executing.

### Step 3: Design Operator-Aware Workloads
Target a compact, representative suite (typically <= 60 workloads per task plus a fast
development subset):

- **MoE blocks**: Prioritize **batch size / gathered token width (`M`)** across the engine's
  captured graph widths and **expert-routing diversity** — balanced vs skewed expert load,
  high-occupancy vs unactivated experts, identical/duplicate rows, all-zero rows, and padded
  widths. KV sequence length is secondary.
- **Attention blocks** (classify by KV `seq_len` sensitivity first):
  - **`seq_len`-sensitive variants** (dense/full KV attention, KV indexer scoring, paged scan
    over full context): Construct **at least 5 distinct intra-batch KV length distributions**
    scaled to the deployment's `max_context_length`:
    1. `uniform_short`: all requests short (e.g., 1k–2k tokens);
    2. `uniform_mid_short`: all requests medium-short (e.g., 4k–16k or ~5–15% of max context);
    3. `one_long_rest_short`: 1 long request (near max context) + remaining requests short;
    4. `two_long_rest_short`: 2 long requests + remaining requests short;
    5. `mixed_bimodal` / `uniform_long`: bimodal/stepped mix across short-to-long or uniformly
       long requests;
    plus DP/rank imbalance (including idle ranks) and graph padding.
  - **`seq_len`-invariant / fixed-width variants** (fixed-top-k sparse attention after index
    selection, fixed-window or fixed-state recurrence): Prioritize batch widths, active vs
    padded rows, and top-k/state occupancy rather than sweeping raw KV length.
- **Whole-layer (`layer`) tasks**: Combine all axes — target graph batch widths, >= 5
  intra-batch KV length distributions, routing diversity, DP/TP/EP rank skew, and full
  multi-rank collectives.
- **Framework-derived padding workloads (never guess granularity or fill values)**: Because
  recorded forwards are eager, construct padded workloads strictly from the **serving
  framework's actual source code** (`file:symbol` verified during `discover`/`capture`):
  1. **Inspect actual CUDA-graph capture granularity (`capture_bs`)**: Read the serving
     engine's batch-size bucket generator under the active launch flags (speculative decoding,
     DP/TP alignment, `max_bs`, padding-disable flags). Synthesize single-rank graph-bucket
     padding `(bs_real -> G_next)` **only** for uncaptured batch sizes that actually round up
     to `G_next` in that schedule (for example, if the framework captures every integer
     `1..max_bs`, do **not** invent a single-rank `1 -> 4` graph-padding workload).
  2. **Distinguish graph-bucket padding from cross-rank DP padding (and keep ALL ranks
     uniformly padded to `bs_pad` without NCCL deadlocks)**: Cross-rank DP padding
     (`bs_real -> max_r(bs_r)`, including `bs_real = 0` IDLE ranks and `pad-rank0` / `pad-skew`
     ranks where `len(slots) < bs_pad`) occurs **only** when DP attention / DP gather synchronizes
     uneven per-rank batch widths across ranks. In multi-rank collective tasks, **every** per-rank
     tensor (activations, residual/seam inputs, positions, page tables, sparse index pools, and
     engine-anchored expected outputs) MUST be padded to the exact same DP-padded non-zero tensor
     width (`bs_pad * rows_per_request`) on every rank; on IDLE ranks whose recorded KV/index page
     list is empty, pass a typed empty `(0, ...)` index tensor rather than `None` on indexed layers
     and skip row-error reduction cleanly when `real_index` is empty (after verifying shape and
     finiteness). Otherwise one rank throws before collectives while sibling ranks hang in NCCL.
  3. **Verify every tensor's exact fill value from framework source — separately for warmup/capture
     vs runtime replay padding (`0` vs `1` vs `-1` vs scratch slot vs stale buffer)**: Inspect
     both the engine's warmup/dummy-run/graph-capture buffer initialization AND its runtime
     replay-prepare / DP-padding / attention-backend metadata builder. Never assume a single
     constant across phases (for example, a framework may initialize a field to `0` during
     warmup/capture while filling padded entries with `-1` or `1` during actual replay, or leave
     stale finite activations in pad rows and NaN in write-only outputs). When DP-padded request
     tables omit padded rows, fill them according to the framework's verified runtime padding
     contract (e.g., `pad_seq_len` / `pad_token_loc` mapped to a dedicated zero scratch page)
     before rebuilding metadata. Score only real active rows (`bs_real`) and assert that padding
     writes nothing outside valid slots.
- **Mandatory CUDA-graph baseline & prep-time vs hot-path separation (metadata planning + KV
  compaction MUST live outside the graph)**:
  Recorded long-context physical KV page IDs are typically sparse and can span millions of
  slots. **Never** allocate a replay KV pool sized to `pages.max() + 1` physical IDs (which
  can allocate tens of GiB per layer pair and trigger out-of-bounds page-table reads). Always
  compact all referenced physical page IDs into a dense logical range `[0, N_used)` (plus one
  zero scratch page for padded/unrecorded rows) and remap `req_to_token` / `out_cache_loc`
  consistently across **both** rank-local attention blocks and multi-rank whole-layer tasks.
  **Every operator (`block.*`) and whole-layer (`layer`) task MUST benchmark under CUDA Graph
  replay (`use_cuda_graph = False` / eager-timing fallback is forbidden and rejected by
  `bench_core.py` and `task_contract.py`).** Move **all** host-synchronizing preparation —
  attention/layer metadata planning (`make_meta` / `refresh_meta` / paged-KV planner),
  `build_dense_page_map`, `compact_kv_pool`, `clamp_dp_padded_requests`, `torch.unique`, `.cpu()`,
  and buffer allocations — **outside the CUDA graph into `setup()` / `task.build()`**, passing
  precomputed static tensors and metadata into `run()` so `run()` times ONLY pure GPU compute
  kernels (and in-layer collectives for `layer`).
- **Multi-rank weight-shard & projection-order alignment**: When replaying a workload recorded
  on rank `r`, load rank `r`'s exact TP/EP weight shard (never assume rank 0 for workloads
  captured on another rank), and verify merged projection chunk ordering (e.g., `[gate, up]`
  vs `[up, gate]`) directly against the engine's quantization/weight-loading mapping.

### Step 4: Timing & Noise Calibration
- Chain **>= 3 distinct layers** per CUDA-graph replay (multiple chained calls so launch
  overhead does not dominate) and measure with interleaved `AB/BA` pairs against `reference`.
  For multi-GPU tasks, take the slowest rank per sample and the median across pairs.
- Run `reference` as candidate at least twice to measure run-to-run noise, and set
  `keep_threshold >= p90_noise`.
- **Dual-load-safe `reference.py`**: Always smoke-test a **verbatim copy of `reference.py`** as
  the candidate `--solution` (just like `prepare_baseline`, which loads `reference.py` twice under
  two distinct module names: `engine_reference` and `candidate_solution`—never rely only on an
  `identity.py` wrapper). Pass runtime state via `case.calls` arguments or look it up via the
  canonical `sys.modules` alias registered by `engine_reference`, never via unbound module-local
  globals.

### Step 5: Generate Three-Document Cell Setup (`TASK.md`, `DEVICE.md`, `ADDITIONAL.md`) & Run `run.py preflight`
- **`TASK.md` (frozen contract, hardware-agnostic)**: Document the exact call signature, operation
  semantics, tensor/scale swizzle layouts, memory/weight-layout limits, single-stream/stateless
  rules, measured noise floor, keep threshold, per-workload baseline latencies (also written to
  `timings.csv`), and how precision bounds were calibrated. Include a real Markdown heading
  (`## <Section>`) for **every** section required by `cell.preflight.task_sections` (`## Objective`,
  `## Scoring`, `## Start`, `## Contract`, `## Rules`, `## Correctness`, `## Workloads`, `## Engine`
  — never inline bold such as `**Start:**`).
- **`DEVICE.md` (static site hardware & profiling handbook)**: Configured once in `campaign.json ->
  cell.device_doc` (not generated by `capture`); carries GPU execution commands (`hiker gpu-run`),
  exit codes, and `ncu` / `run-iket` / `nsys` profiling recipes.
- **`ADDITIONAL.md` (task-level & dynamic tuning guidance)**: Render task-level `profile_focus`,
  `attempt_topics`, `workload_provenance`, and implementation mode (**incremental** vs **deep
  rewrite** — e.g., whether calling the stock baseline library in-place is forbidden) via
  `python3 <harness>/run.py render-additional slots.json --out <task>/ADDITIONAL.md` (or legacy
  `run.py render-agents` only if the campaign still uses `cell.agents_template`).
- **Mandatory pre-exit preflight**: Before finishing `capture`, always run
  `python3 <harness>/run.py preflight --request <request.json>` and verify `PREFLIGHT PASSED`
  (exit code 0) so any missing heading, digest mismatch, or contract error is fixed in seconds
  instead of failing controller admission after GPU validation completes.

---

## 3. Precision Gates & Mandatory Negative Controls

### Gate Requirements
1. **Shape, dtype, and finiteness**: Exact shape/dtype match and zero `NaN`/`Inf` on every
   rank (including idle ranks).
2. **Calibrated numerical error, MoE routing-flip decoupling & valid-entry selection overlap**:
   Per-row and batch relative L2 error plus per-row fraction within `atol + rtol * |ref|`.
   For multi-layer / whole-layer tasks containing discrete MoE top-k routing, BF16/FP16 ULP-level
   differences (from matrix retiling or collective reduction order) can flip occasional near-tie
   expert assignments and spike single-row rel-L2 even when operator math is exact; decouple
   operator numeric fidelity (fixed-routing / fixed-`topk_ids` output check plus router-logits
   cosine/error check) from multi-layer chained tolerance (quantile or cosine gate rather than
   hard worst-single-row rejection), leaving final model-level equivalence to E2E semantic quality.
   For sparse/top-k index-selection overlap gates, restrict the denominator to the reference's
   **valid** (non-sentinel / non-`-1`) entries so padding tails past `seq_len` are never miscounted
   as selection misses.
3. **Boundary integrity & rank/offset generality**: All-zero input rows stay zero; untouched
   KV/cache regions and read-only inputs remain byte-equal; pre-fill write-only output buffers with
   `NaN` before calling the candidate so unwritten elements fail immediately; for EP/rank-offset
   operators, include a non-zero `local_expert_offset` / rank gate so kernels cannot hardcode rank 0.
4. **Dual-phase verification & `rotate()` anchor synchronization**: Verify both **eager**
   execution and **CUDA-graph capture + replay after rotating inputs in place (`rotate()`)**,
   preventing output caching or hardcoded buffer-address assumptions. Whenever `case.check()`
   also validates engine-recorded anchor outputs (e.g. recorded layer seams) in addition to
   live `ref`, `case.rotate()` **must rotate or switch those recorded anchor tensors in lockstep**
   with the inputs; otherwise the post-`rotate()` check compares rotated outputs against
   unrotated anchors and falsely fails even `reference.py`.

### Calibration & Negative-Control Discipline
- **Calibrate before gating (never guess thresholds)**: Run raw-seed engine calibration **first**
  to measure each task's actual reference-vs-engine error floor (multi-stage whole-layer tasks
  naturally accumulate slightly higher numerical variance than single rank-local blocks). Place
  every tolerance strictly between that measured legitimate variance and the **weakest injected
  fault**, leaving clear safety margin.
- **Two-step fail-fast smoke before full sweep**: Before launching a multi-round sweep across all
  workloads and negative controls, run a fast 1–2 workload smoke check (`--max-workloads 2
  --fail-fast` or `E2E_EVAL_FAIL_FAST=1`) covering a multi-rank / padded workload so CUDA-graph
  capture, shape, or threshold issues fail in seconds instead of grinding through the full suite.
- **Every injected negative control must fail (`INCORRECT_NUMERICAL`)**: test realistic
  faults such as dropping a shared expert, `top-(k-1)` routing, scaling routed output by
  `1.1x`, dropping router bias, off-by-one slots, wrong causal mask, padding overwrite, or
  dropped rank partials.
- Never widen tolerances (for example to 50%–200%) to hide an uncalibrated reference. If a
  negative control passes, tighten the gate or fix reference calibration before freezing.

---

## 4. Cell Execution, Anti-Hack Rules, and GPU Hygiene

- **Single-stream and stateless rule**: Unless a task explicitly permits multi-stream
  execution, candidate kernels must execute strictly on the current stream with no extra
  streams, no cross-call event pipelining, and no dependence on call count or call parity.
- **Upstream block results mounted for `layer` (select & compose best)**: Every `layer` cell
  automatically receives ALL passing upstream `block.*` results (best commit plus ranked passing
  `candidates/`) mounted read-only under `e2etool-seeds/` alongside a fixed starting-point section
  in `ADDITIONAL.md` / `SEEDS.md`. Select and compose the fastest compatible block kernels as the
  layer starting point (never discard verified block wins by restarting blindly from unoptimized
  `reference.py`), and build cross-block/collective fusion on top. No `inherited_seeds.json`
  paperwork is required by default (`gates.require_layer_seed_inheritance` defaults to `false`).
- **Forward-compute-only boundary**: Do not rewrite serving-framework metadata preparation,
  KV/page-table planners, or host bookkeeping inside `block.*` / `layer` / `route` cells; keep
  all optimizations strictly inside `forward()` compute and in-layer collectives.
- **Weight-layout and memory discipline**: Lossless weight reordering is permitted only when
  reproducible at engine load time, uniform across batch widths, and within serving memory
  budgets. Never keep hidden per-width weight duplicates that starve the KV cache.
- **Background GPU jobs**: Launch long GPU evaluations detached with explicit logs; never
  nest a GPU lease command inside an already-leased GPU job (deadlocks on the card lock).
- **Process and lock hygiene**: Use all-or-nothing host GPU locks (never lazy acquisition,
  never hold locks idle); stop processes by recorded PID, container name, or port (never
  broad `pkill -f`); isolate compile caches per run.

---

## 5. Pre-Freeze Checklist

- [ ] Reference executes the engine's actual quantized code path (not a dequantized loop).
- [ ] Minimal steady-state `DECODE` / `TARGET_VERIFY` seed recordings (2–3 batches across >= 3 distinct layers) calibrated against engine outputs, with all matrix/padding workloads composed offline from those real tensors (no `torch.randn`, no per-case server reboot loop).
- [ ] Workloads match the operator family (MoE batch/routing; attention `seq_len`-sensitive >= 5 distributions vs fixed-width).
- [ ] Padded workloads match the serving framework's actual CUDA-graph `capture_bs` granularity, DP-gather semantics, and source-verified fill constants (`0` / `1` / `-1` / scratch slot).
- [ ] Long-context KV replay compacts sparse physical page IDs into a dense pool (`[0, N_used)` + zero scratch page) in **both** attention and whole-layer tasks.
- [ ] `workload.jsonl` orders the leading 4–6 lines as the representative `--quick` dev subset; `timings.csv` (`workload,baseline_ms,sol_ms`) is pre-filled from 2x baseline runs.
- [ ] `eval.py --profile-smoke` verified real production compute and collective kernels (`top_kernels`, mandatory non-empty on multi-GPU tasks; zero unapproved `ncclDevKernel_*` collective downgrades), and `baseline_table.serving_profile_ms` matches live `r0.baseline` within `gates.baseline_parity_bounds`.
- [ ] Smoke & noise runs pass on both eager and rotated CUDA-graph replay (with write-only `NaN` pre-fill and non-zero rank/offset gate when applicable).
- [ ] 100% of injected negative controls fail with `INCORRECT_NUMERICAL`.
- [ ] `TASK.md` (with exact semantics & tensor/scale layouts), task-level `ADDITIONAL.md`, `benchmarks_sha`, `evaluator_sha256`, and `workload_ids` are recorded and frozen.
