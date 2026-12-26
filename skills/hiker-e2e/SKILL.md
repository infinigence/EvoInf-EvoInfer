---
name: hiker-e2e
description: Open-source adapter guide for pairing EvoKernel (https://github.com/infinigence/EvoInf-EvoKernel) with EvoInfer — registering frozen custom-op tasks (capture), running single- and multi-GPU block/layer tuning cells, auditing and integrating judged-best kernels (integrate), and running matched E2E A/B acceptance. Chinese copy: SKILL.zh.md.
---

# EvoKernel Optimizer Adapter Guide for `EvoInfer`

> Chinese version: [SKILL.zh.md](SKILL.zh.md)  
> Read alongside `kernel-task-tuning` (workloads & precision gates), `serving-plugin-port` (integration), and `serving-plugin-testing` (E2E acceptance).

## When to Use

Use this adapter guide when your external `campaign.json` connects `EvoInfer`
to [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) (`optimizer.kind = "hiker"` built into `harness/e2e_harness/hiker/`,
or a custom `plugin:...`) that separates GPU-free coding-agent containers from an isolated
GPU evaluation daemon. Optional upstream EvoKernel patches for arbitrary multi-GPU eval and
host read-only runtime mounts are bundled under `patches/hiker/`.

### Placeholders Used in This Guide
- `<optimizer>`: Private optimizer snapshot (`request.optimizer_workspace`).
- `<harness>`: `EvoInfer/harness` on `PYTHONPATH`.
- `<experiment>`: External experiment directory holding the adapter plugin and templates.
- `<model>`: Private serving-plugin snapshot (`request.workspace`).
- `<bench_weights_mount>`: Read-only checkpoint mount inside the evaluation container.

---

## 1. Division of Responsibilities

- **Optimizer owns iterative search & isolated judging**: agent flows, GPU-free agent
  containers, GPU daemon, broker, and official evaluation. Never edit the optimizer's core
  source (`src/`, `flows/`, `infra/`); register tasks solely under `ops/`
  (`registration_paths`).
- **Reusable multi-GPU evaluator core, replay helpers & bundler (`e2e_harness.hiker`)**:
  `eval.py` is bundled from `e2e_harness/hiker/bench_core.py`, `replay_utils.py`, and one task
  module (`python3 -m e2e_harness.hiker.bundle --task <task.py> --out <op>/eval.py`).
  It supports both single-GPU and arbitrary multi-GPU (`"gpus": N`) tasks over NCCL + CUDA graphs,
  embeds reusable replay helpers (`from e2e_harness.hiker.replay_utils import build_dense_page_map,
  compact_kv_pool, clamp_dp_padded_requests, check_rows_rel_l2, check_valid_selection_overlap`) so
  every attention and whole-layer task compacts sparse KV page IDs, clamps DP-padded requests, and
  checks precision identically, and enforces E2E fidelity: recorded steady-state inputs, served
  checkpoint weights from `<bench_weights_mount>`, cross-layer CUDA-graph replay, in-place input
  rotation, interleaved A/B timing against the engine reference, and calibrated precision gates.
- **Controller owns the authoritative verdict**: the ledger collector reads only the
  optimizer's authoritative `ledger/submissions.csv` + `detail.csv`, verifies
  `benchmarks_sha` and `evaluator_sha256`, confirms 100% workload `PASSED` coverage, and
  exports the judged commit's files.

---

## 2. Capture: Registering Frozen Tasks (`block.*` and `layer`)

Register each task under `<optimizer>/ops/<Category>/<name>/` (for example, `E2E/`):

| File | Role |
|---|---|
| `definition.json` | Minimal task metadata: `name`, `description` pointing agents to `TASK.md`, plus `"gpus": N` for multi-GPU tasks. |
| `reference.py` | Top-level `def run(...)` seed starting point (either executing the serving engine's quantized code path or providing a clean interface skeleton when `eval.py` loads the trusted engine reference privately from read-only `bench_assets`). Never substitute a slow dequantized Python loop as timing reference. |
| `workload.jsonl` | One JSON record per workload (`uuid`, `axes`, and `e2e` payload with real steady-state inputs across >= 3 distinct layers). |
| `timings.csv` | Pre-recorded `workload,baseline_ms,sol_ms` populated from `r0.capture`'s 2x baseline calibration runs. Having complete `timings.csv` eliminates `baseline.py`, allows `seed_eval: false` (skipping `prepare_baseline()`), and enables zero-patch single-GPU runs on upstream EvoKernel. |
| `eval.py` | Self-contained bundled evaluator (never hand-edited after bundling). |

### Mandatory Task Module Rules
1. **Engine- and version-aware capture hook**: Never blindly assume a pre-existing capture
   recorder in `<model>` matches the live serving engine or version. Before booting the seed
   server, verify module `forward()` signatures, batch metadata fields, residual/seam layout,
   and KV-pool APIs against the live serving source; if the engine or version differs, let the
   capture agent rewrite/adapt the hook (with `*args, **kwargs` passthrough, `getattr`
   fallbacks, and `try/except` around save callbacks).
2. **Engine-faithful weights**: Read checkpoint shards from `<bench_weights_mount>` and
   apply the engine's own weight post-processing so tensor formats and latencies match
   production serving. Never copy checkpoint weights into the task directory.
3. **Minimal steady-state seed recording + offline composition**: Boot the stock server
   **once** to capture **2–3 steady-state `DECODE` / `TARGET_VERIFY` seed batches** (wide
   long-context pool + wide short/mid-context pool + optional `bs=1` anchor across >= 3
   layers and all ranks). Calibrate `reference.py` against those raw engine recordings, then
   compose all matrix distributions and framework-derived padding workloads **offline** by
   slicing/truncating/permuting/concatenating those real captured tensors (never reboot per
   matrix case, never slice `EXTEND`/prefill to fake decode, and never use `torch.randn`).
4. **Operator-aware workloads**:
   - **MoE blocks**: prioritize batch size / gathered token width (`M`) and expert-routing
     diversity (balanced vs skewed, unactivated experts, duplicate/zero rows, padding).
   - **Attention blocks**: classify by `seq_len` sensitivity — `seq_len`-sensitive variants
     must cover **>= 5 intra-batch KV length distributions** scaled to `max_context_length`
     (`uniform_short`, `uniform_mid_short`, `one_long_rest_short`, `two_long_rest_short`,
     `mixed_bimodal` / `uniform_long`) plus rank imbalance and padding; fixed-width variants
     focus on batch width, active/padded rows, and fixed-k/state occupancy.
   - **Whole-layer (`layer`)**: combine batch widths, >= 5 intra-batch length distributions,
     routing diversity, and full multi-rank collectives.
5. **Cross-layer replay chain**: Chain >= 3 distinct layers per workload so consecutive
   calls rotate weights rather than hitting warm L2 cache.
6. **Calibrated precision gate & mandatory negative controls**: Calibrate `reference.py`
   against recorded engine outputs first, and verify that every injected negative-control
   fault fails with `INCORRECT_NUMERICAL`. Never widen tolerances to mask an uncalibrated
   reference.

### Freezing & Pre-Freeze Validation
Compute and record the contract fields:
```text
benchmarks_sha     = python3 -m e2e_harness.hiker.ledger problem-sha <op>
workload_ids       = python3 -m e2e_harness.hiker.ledger workload-ids <op>
task_id            = "<Category>/<name>"
precision_contract = {"evaluator_sha256": sha256(<op>/eval.py), "gate": {...}, "calibration": {...}, "negative_controls": [...]}
```
Validate on a leased GPU inside the evaluation image before freezing:
- Run the optimizer's op structural check (`op check <op>`).
- **Calibrate first, then fast-smoke (`--max-workloads 2 --fail-fast`), then full sweep**:
  1. Run raw-seed calibration against the recorded engine outputs first (never guess an uncalibrated
     gate threshold before measuring the task's real reference-vs-engine floor; in multi-rank DP
     tasks, pad ALL per-rank tensors—inputs, residual/seam, expected anchors, and empty typed index
     tensors on IDLE ranks—to identical DP-padded non-zero `bs_pad` width across every rank so no
     rank throws before collectives and deadlocks NCCL).
  2. Run a quick 1–2 workload smoke check with `--max-workloads 2 --fail-fast` (or
     `E2E_EVAL_FAIL_FAST=1`) to confirm **mandatory CUDA-graph capture** (`use_cuda_graph = False`
     is forbidden!) and post-`rotate()` checks succeed cleanly: ALL metadata planning (`make_meta`
     / `refresh_meta`), `replay_utils` page-map compaction, and KV/index pool setup MUST live
     outside the graph in `setup()` / `task.build()`, never inside `run()`, and if `case.check()`
     checks engine-recorded anchor outputs, `case.rotate()` must rotate/update those
     anchor tensors in lockstep with the inputs.
  3. Only after calibration and fast-smoke pass, run the full `eval.py` suite (without
     `--fail-fast`) at least twice with `--check-dual-load` (or a **verbatim copy of
     `reference.py`** as `--solution`, testing dual-load safety just like EvoKernel's
     `prepare_baseline`, not only an `identity.py` wrapper—reuse `ChainedReplayCase` and
     `bind_shared_state`/`get_shared_state` from `e2e_harness.hiker.replay_utils` plus
     `e2e_harness.hiker.compose` instead of hand-writing boilerplate or unbound module-local
     globals inside `reference.py:run()`) and once per injected negative-control fault (all must
     fail).

---

## 3. Tuning Cells (`block.*` and `layer`)

- **Three-document cell architecture & run-local `flow/`**: Each cell receives three clean,
  decoupled documents under `hiker-run/e2e/`:
  1. `TASK.md` — frozen operator/layer contract (workloads, scoring, precision gate, binding rules);
  2. `DEVICE.md` — static hardware, container runtime, `hiker gpu-run` commands, and NCU/IKET/nsys
     profiling handbook (`campaign.json -> cell.device_doc`);
  3. `ADDITIONAL.md` — task-level `profile_focus`/`attempt_topics`, optional user hints
     (`cell.additional_doc` / live `additional_override.md`), and controller-appended blocks
     (layer seed inheritance, review feedback, semantic mode).
  The cell launcher (`python3 -m e2e_harness.hiker.cell`) generates a run-local
  `hiker-run/flow/{flow.py, prompts/round.md}` (`flow.dir: flow`, zero EvoKernel core edits)
  that binds all three documents into every round prompt, pre-seeds `state/attempts/SKILL.md`
  from `attempt_topics`, auto-disables `seed_eval` when `timings.csv` covers every workload,
  verifies all staged and EvoKernel skills are non-empty (catching uninitialized git submodules),
  checks required EvoKernel patch capabilities (`gpus > 1`, `HIKER_EXTRA_RO_MOUNTS`,
  `HIKER_CONTAINER_USER`) before launch, ensures `<optimizer>/runs` exists, stages frozen cell
  skills into `hiker-run/.agent-home/claude/skills/`, and—when `--seeds-manifest {seeds_manifest}`
  is passed—stages every passing upstream `block.*` winner into
  `hiker-run/.agent-home/claude/e2etool-seeds/` alongside an `e2etool-layer-seeds` skill inside
  the agent container.
- **Upstream block results mounted for `layer` (no mandatory JSON paperwork by default)**:
  Every `layer` cell automatically receives ALL passing upstream `block.*` results (best commit
  plus top-K passing candidates under `candidates/`) mounted read-only in
  `~/.claude/e2etool-seeds/` alongside a fixed starting-point section in `ADDITIONAL.md` and
  `round.md` so the `layer` agent selects and composes the fastest compatible block kernels and
  builds cross-block/collective fusion on top. `gates.require_layer_seed_inheritance` defaults to
  `false` (set `true` only if you explicitly want the strict `inherited_seeds.json` receipt gate).
- **Ledger-driven adaptive budget & fast-crash circuit breaker**: `cell_campaign` monitors
  EvoKernel's `ledger/submissions.csv` and `submit/` commits (`hiker_progress`) so `finish_on:
  adaptive` automatically extends high-momentum cells up to `max_hours` and stops plateaued cells
  after `plateau_minutes`. Repeated rapid non-zero exits (`max_fast_crashes` within
  `fast_window_s`) trip the circuit breaker immediately and surface the tail of `run.log`.
- **Forward-compute-only scope**: Optimize only forward-pass compute and in-layer collectives;
  serving-framework metadata preparation, KV/page-table planning, and host bookkeeping are out of
  scope.
- **Anti-hack enforcement**: Candidate kernels must execute strictly on the current stream
  with **no extra streams**, **no cross-call event pipelining**, and **no call-count/parity
  state**. Cross-call pipelining exploits pre-populated benchmark chains and cannot execute
  in real autoregressive decoding.

---

## 4. Integration & End-to-End Acceptance

- Follow `serving-plugin-port` Workflow B: audit winning ledger commits first (reject any
  commit violating single-stream/stateless rules), vendor verbatim under
  `<model>/<pkg>/fused/<family>/<task-name>/` with `VENDORED_FROM.txt`, and gate behind a
  default-OFF environment switch.
- Run controller-managed `e2e_harness.accept` (interleaved ABBA performance + blind
  semantic quality evaluation) against the unmodified native baseline snapshot.

---

## 5. Common Operational Pitfalls

- **Offline evaluation containers (`--network none`) & read-only seed mounts**: Pre-bake
  required compiled kernels into the eval image, or share the host serving runtime read-only via
  host-side extra read-only mounts (`HIKER_EXTRA_RO_MOUNTS`) and `PATH` prepending so evaluation
  and serving remain binary-identical with zero extra container-image bloat. Also verify that
  **every external captured seed/workload directory referenced by `workload.jsonl`** is mounted
  read-only inside the isolated GPU daemon (`hiker-gpud` `HIKER_EXTRA_RO_MOUNTS` or a dedicated
  read-only `<workloads>` root) — otherwise `prepare_baseline` or in-cell dev runs fail with
  `FileNotFoundError` when tuning cells start even though host-side capture validation passed.
  Best practice: include `<experiment>/runs` in `hiker-gpud`'s `HIKER_EXTRA_RO_MOUNTS` at daemon
  startup (alongside `--allow <experiment>/runs`), or store seeds inside the frozen op directory,
  so newly captured `r0.capture` seed tensors are readable without restarting `hiker-gpud`.
- **Multi-GPU tasks (whole-layer collectives)**: Declare `"gpus": N` in `definition.json`
  (and pass `--gpus N` in dev GPU runs). The evaluator spawns `N` rank workers over the
  collective backend and verifies numerical correctness on every rank. Always wire the serving
  engine's real production collective backend (e.g. `k3_ar_fusion` / `custom_all_reduce` /
  MNNVL A2A) into `reference.py` rather than generic `dist.all_reduce` / `dist.all_to_all_single`,
  and run `eval.py --profile-smoke` so `smoke.top_kernels` verifies no silent NCCL downgrade.
- **Never memoize scalar `layer_id` by `tensor.data_ptr()`**: GPU caching allocators reuse
  addresses across temporary tensors during calibration and testing, silently aliasing
  deeper layers onto an earlier layer's weights. Pass a Python `int` directly.
- **Always compact sparse physical KV page IDs and verify framework padding constants**: Never
  allocate a replay KV pool sized to `pages.max() + 1` physical IDs (which can allocate tens of
  GiB per layer pair and trigger out-of-bounds page-table reads in long-context cases). Reuse
  the bundled `e2e_harness.hiker.replay_utils` helpers (`build_dense_page_map`,
  `compact_kv_pool`, `clamp_dp_padded_requests`, `check_rows_rel_l2`,
  `check_valid_selection_overlap`) in **both** attention and whole-layer task modules, passing
  framework-verified `pad_seq_len` / `pad_token_loc` derived from the serving engine's actual
  CUDA-graph schedule and warmup-vs-replay padding source (never assume `0` vs `1` vs `-1`).
- **Timeout sizing**: Size `per_workload_timeout` for the full `eval.py` invocation (weight
  load + all workloads).
- **Lock separation**: Keep the optimizer's GPU lease directory distinct from host flocks,
  and rely on controller reservations to isolate leased cards across concurrent stages.
