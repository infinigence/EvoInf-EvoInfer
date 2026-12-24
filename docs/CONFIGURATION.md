# External Configuration Guide

> 中文版：[CONFIGURATION.zh.md](CONFIGURATION.zh.md)

`EvoInfer` is a **generic optimization flow**. It intentionally contains **no** model
names, weight paths, hardware SKUs, serving framework names, or site scripts.

Every deployment-specific setting lives **outside this repository** in an external
experiment directory (for example, `../my-experiment/`).

## 1. Create an External Config Workspace

Generate a ready-to-edit external directory outside the repository:

```bash
python3 harness/run.py scaffold ../my-experiment --workflow staged
# Or, for the minimal autonomous loop:
python3 harness/run.py scaffold ../my-experiment --workflow autonomous
```

This creates:

```text
../my-experiment/
├── CONFIG_CHECKLIST.md   # Step-by-step guide of fields to fill in
├── campaign.json         # Main flow config (pre-wired to EvoKernel + accept-site.json)
├── accept-site.json      # End-to-end server launch/stop, 15-case matrix, memory & quality
├── judge.json            # Blind semantic quality judge config
├── agents/AGENTS.md.in   # Cell operating rules template (staged workflow)
├── hiker/                # Default EvoKernel cell templates (run.yaml.in + secrets.env)
├── scripts/
│   ├── run_agent.sh      # Coding agent CLI wrapper
│   └── run_judge.sh      # Blind quality judge CLI wrapper
├── perf/                 # Locked perf prompt pool (built via e2e_harness.perf_pool build)
├── quality/              # Locked semantic quality cases (built via datasets/semantic-v1/build_cases.py)
└── runs/                 # Per-run state, evidence, and reports (created at runtime)
```

> **Boundary rule & design philosophy:** Keep all site paths, weights, credentials, and run
> artifacts outside the `EvoInfer` repository. `scaffold` refuses paths inside the
> repository by default.
>
> **Division of ownership across repositories:**
> - `EvoInfer` owns **generic orchestration, methodology skills, and reusable replay/gating
>   utilities** (`bench_core.py`, `replay_utils.py`, `bundle.py`).
> - External `model.repo` owns **model forward overrides, dispatch adapters, and
>   engine-/version-specific capture hooks** (see [Achievement](../achievement/README.md) as a reference; if the live serving engine or version differs, the
>   `capture` agent inspects live engine source and rewrites/adapts the hook inside the stage's
>   isolated snapshot without silently mutating your upstream `model.repo`).
> - External `optimizer.repo` stays untouched (tasks are registered only in per-run snapshots).
> - External `../my-experiment/` owns site configs (`campaign.json`, `accept-site.json`), prompt
>   pools, agent wrappers, and `runs/`.

---

## 2. What You Must Configure (`campaign.json`)

### A. Workflow Mode

| Field | Required | Default | Description |
|---|---|---|---|
| `workflow` | No | `"staged"` | `"staged"` runs the full operator-to-layer DAG (`discover → baseline → capture → block.* → layer → integrate → round → e2e`). `"autonomous"` runs a minimal loop (`baseline → optimize → e2e`). |

### B. Target Model & Serving Code

| Field | Required | Description |
|---|---|---|
| `model.repo` | **Yes** | Local git checkout of your **pre-existing** serving-engine plugin repository (see [Achievement](../achievement/README.md) as a reference) or editable serving-engine fork. Every stage works on an isolated git snapshot of this repo. |
| `model.weights` | **Yes** | Path to the read-only model checkpoint directory. Mounted read-only, never copied into cells. |

> **Prerequisite note:** `EvoInfer` does **not** create a serving-engine plugin from scratch during the flow—`model.repo` must already exist as a loadable serving plugin (see [Achievement](../achievement/README.md) for a reference layout) or editable serving-engine repo before launching `run.py run`. If you do not have one yet, ask a coding agent to create a minimal serving plugin (or point `model.repo` to an editable checkout of your serving engine) first; `integrate` will then vendor winning kernels into it behind default-OFF feature flags.

### C. Hardware Pool & Parallel Layouts

| Field | Required | Description |
|---|---|---|
| `gpu_pool.ids` | **Yes** | Physical device indices available to the campaign (e.g. `[0, 1, 2, 3]`). |
| `gpu_pool.groups` | No | Valid topology subsets (e.g. `[[0,1,2,3], [0], [1], [2], [3]]`). Wide jobs reserve full groups first so single-GPU jobs cannot starve multi-GPU stages. |
| `gpu_pool.lock_dirs` | Recommended | Host-level lock directories shared with other GPU workloads on the same machine. |
| `parallel[]` | **Yes** | One or more deployment layouts: `name`, `world_size`, `tp`, `dp`, `ep`, `dcp`, `pp`, `rank_mapping` (explains shared ranks across parallel groups), `speculation` (`"auto"`, `"none"`, or algorithm name), and optional `routes[]` (e.g. speculative draft). |

### D. Workload Matrix & Intra-Batch Length Distributions

| Field | Required | Description |
|---|---|---|
| `batch_sizes` | **Yes** | List of target batch widths (e.g. `[1, 8, 32]`) or range `{min, max, step}`. |
| `batch_scope` | No | `"global_requests"` (default) or `"per_dp_rank"`. |
| `lengths[]` | **Yes** | Named length profiles (`name`, `distribution`, `input_tokens`, `output_tokens`). For attention operators sensitive to KV length, cover **at least 5 intra-batch length distributions** scaled to your deployment's max context length (`uniform_short`, `uniform_mid_short`, `one_long_rest_short`, `two_long_rest_short`, `mixed_bimodal` / `uniform_long`). |
| `matrix_cases[]` | Optional | Explicit `(id, batch_size, length, composition/bucket)` list overriding the Cartesian product of `batch_sizes × lengths`. |

### E. Optimizer Adapter & Coding Agent

| Field | Required | Description |
|---|---|---|
| `optimizer.repo` | **Yes** (`staged`) | Path to your kernel optimizer repository (omitted in `autonomous` mode if unused). |
| `optimizer.kind` | **Yes** (`staged`) | `"hiker"` (default in `scaffold` / `init`, for [EvoInf-EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel)), `"generic"`, or external plugin `"plugin:/abs/path/plugin.py:Factory"`. Built-in `"hiker"` ships the single/multi-GPU evaluator core (`e2e_harness.hiker.bench_core` + `bundle`), ledger collector (`hiker_ledger`), and cell launcher (`e2e_harness.hiker.cell`); optional upstream EvoKernel patches live under `patches/hiker/`. |
| `optimizer.platforms` | Recommended | Target accelerator platform identifiers (e.g. `["nvidia"]`). |
| `optimizer.managed_devices` | No | `true` if the optimizer manages its own GPU daemon/leases (default for `"hiker"`); `false` otherwise. |
| `agent.argv` | **Yes** | Command array to invoke your site coding agent, containing `{prompt}` or `{request}` (and optionally `{agent_model}`). |
| `agent.model_by_stage` | Optional | Per-stage agent model overrides (`{"default": "...", "capture": "..."}`). Requires `{agent_model}` in `agent.argv`. |
| `agent.stage_commands` | Optional | Direct deterministic command overrides for specific stages (`scaffold` pre-wires `e2e` to `python3 -m e2e_harness.accept --site .../accept-site.json --suite fast --request {request}`). |

Ways to connect a real kernel optimizer in `staged` mode:
- **`hiker` (default)**: `run.py scaffold --workflow staged` pre-wires `optimizer.kind = "hiker"`, `managed_devices = true`, `registration_paths = ["ops/"]`, `cell.driver` (`e2e_harness.hiker.cell` + `hiker_ledger`), `hiker/run.yaml.in`, `hiker/secrets.env`, and `skills/hiker-e2e/`. Point `optimizer.repo` at your external [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) checkout and run `hiker-gpud` (see [HOW_TO_RUN.md](../HOW_TO_RUN.md) and [patches/README.md](../patches/README.md)).
- **`generic` (`--optimizer-kind generic`, no `cell.driver`)**: Stage agents run your frozen evaluator in `block.*`/`layer` and write an immutable `authoritative_receipt.json` (`schema_version=1, source="authoritative", task_id, submission_id, benchmarks_sha, precision_sha, workload_results, exports`; see `GenericOptimizer` in `harness/e2e_harness/extensions.py`).
- **Custom external KernelAgents (`plugin:`)**: Set `optimizer.kind = "plugin:/abs/path/plugin.py:Factory"` and add `cell.driver` (see [Cell Driver Reference](#cell-driver-reference), [DEVELOPER.md](DEVELOPER.md), and [examples/quickstart-mock-hiker/mock_hiker/](../examples/quickstart-mock-hiker/mock_hiker/)).

#### Choosing Agents & Models (Three Independent Roles)

EvoInfer does **not** hardcode any coding-agent CLI or LLM model. Three separate roles are configured independently in your external experiment directory:

| Role | Stages Covered | Where to Configure | Key Fields |
|---|---|---|---|
| **1. Stage Coding Agent** | `discover`, `baseline`, `capture`, `integrate`, `round` (and `decide` / `review` / `optimize`) | `campaign.json` (`agent`) + `scripts/run_agent.sh` | `agent.argv`, `agent.model_by_stage`, `agent.stage_commands` |
| **2. Cell Kernel Agent** | `block.*`, `layer`, `route.*` (inside EvoKernel cells) | `hiker/run.yaml.in` + `hiker/secrets.env` | `flow.agent_defaults.driver` (`claude` / `codex` / `agy`), `base_url`, `flow.agents[].model` |
| **3. Semantic Quality Judge** | `e2e` / `e2e_full` quality gate | `judge.json` + `scripts/run_judge.sh` | `model`, `argv` |

**Stage Coding Agent selection (`campaign.json -> agent`):**
- **Choose a CLI globally (`agent.argv`)**: Use any coding-agent CLI (Claude Code, Codex, agy, or a custom wrapper). Pass `{request}` (recommended over raw `{prompt}` so large prompts never hit the Linux 128 KiB `MAX_ARG_STRLEN` limit) and read `prompt_path` inside `scripts/run_agent.sh`.
- **Override the model per stage (`agent.model_by_stage`)**: Set `"default"` plus any stage key (`"discover"`, `"baseline"`, `"capture"`, `"integrate"`, `"round"`, etc.). Whenever `model_by_stage` is set, `agent.argv` **must** include `{agent_model}` (also exported as `E2ETOOL_AGENT_MODEL`).
- **Override the CLI tool per stage (`agent.stage_commands`)**: Point any single stage to a different coding-agent wrapper or a deterministic command (e.g., `e2e` -> `e2e_harness.accept`, or a specialized agent for `capture`).

```json
"agent": {
  "argv": ["/abs/path/my-experiment/scripts/run_agent.sh", "{agent_model}", "{request}"],
  "model_by_stage": {
    "default": "your-default-model",
    "capture": "your-stronger-model"
  },
  "stage_commands": {
    "capture": ["/abs/path/my-experiment/scripts/run_capture_agent.sh", "{agent_model}", "{request}"],
    "e2e": ["python3", "-m", "e2e_harness.accept", "--site", "/abs/path/my-experiment/accept-site.json", "--suite", "fast", "--request", "{request}"]
  }
}
```

Example `scripts/run_agent.sh` reading `prompt_path` from `{request}`:
```bash
#!/usr/bin/env bash
set -euo pipefail
MODEL="${1:?model}"
REQUEST="${2:?request.json}"
PROMPT_FILE="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["prompt_path"])' "${REQUEST}")"
exec my-coding-agent --model "${MODEL}" -p "$(cat "${PROMPT_FILE}")" < /dev/null
```

**Cell Kernel Agent selection (`hiker/run.yaml.in` + `hiker/secrets.env`):**
- Set `flow.agent_defaults.driver` (e.g., `claude`, `codex`, or `agy`), `flow.agent_defaults.base_url`, `flow.agent_defaults.api_key_env`, and one or more entries under `flow.agents: [{name: ..., model: ...}]`. Keep API keys in `hiker/secrets.env` (`chmod 0600`), never inside `run.yaml.in` or `campaign.json`.
- If you want to pin cell agent model names from `campaign.json`, you can also declare `cell.driver.agents` and pass `--settings-env` flags in `cell.driver.launch` (see [Cell Driver Reference](#cell-driver-reference)).

### F. Budget & Pipeline Controls

| Field | Default | Description |
|---|---|---|
| `budget.wall_seconds` | `86400` | Total campaign wall-clock limit (can be extended live via `run.py extend --live`). |
| `budget.stage_seconds` | `7200` | Default per-stage hard timeout. |
| `budget.stage_seconds_by_stage` | `{}` | Per-stage timeout overrides (e.g. `{"capture": 14400, "e2e": 7200}`). |
| `budget.attempts` | `5` | Maximum attempts per stage before marking the job failed (transient gateway/auth retries are tracked separately via `gateway_retries`). |
| `budget.wrap_up_seconds` | `900` | Margin before hard timeout when `WRAP_UP` signal is written for graceful finalization. |
| `budget.rounds` | `2` | Number of optimization rounds (`round_policy: "fixed"`). |
| `budget.serving_opt_enabled` | **`false`** | Framework/host-level tuning (`serving_opt`) is **disabled by default**. Set `true` explicitly to opt in. |
| `budget.reprofile_between_rounds` | `false` | Re-profile full-step host vs device duty cycle between rounds. |
| `budget.parallel_tracks` | `false` | Run `serving_opt` in parallel with `kernel_layer` and merge in `compose` (requires `serving_opt_enabled: true`). |
| `budget.block_fast_track_e2e` | `false` | When `true` and passing blocks achieve Amdahl expected E2E speedup >= `block_fast_track_min_e2e_speedup`, run an incremental `integrate.blocks -> round.blocks -> e2e.blocks` branch to lock in a checkpoint before `layer` finishes. |
| `budget.block_fast_track_min_e2e_speedup` | `1.03` | Minimum Amdahl expected E2E speedup required to trigger the strong-block fast-track E2E branch. |
| `selection.min_e2e_share` | `0.05` | Minimum baseline share required for a rank-local block to get its own tuning cell. |
| `selection.max_blocks` | `4` | Maximum rank-local blocks tuned per round before composing into `layer`. |

### G. Acceptance Gates (`gates`)

| Field | Default | Description |
|---|---|---|
| `gates.min_speedup` | `1.01` | Minimum matched E2E speedup required to accept a candidate. |
| `gates.max_case_regression` | `0.03` | Maximum allowed regression on any individual workload case. |
| `gates.max_peak_memory_gb` | `null` | Optional peak device memory ceiling (GiB). |
| `gates.correctness_mode` | `"strict"` | `"strict"` (numeric + semantic checks) or `"semantic"` (end-to-end semantic quality gate). |
| `gates.contract_mode` | `"strict"` | `"strict"` (full intermediate schema enforcement; `autonomous` defaults to `"flexible"`). Negative controls are enforced in **both** modes. |
| `gates.require_layer_seed_inheritance` | **`false`** | By default, `layer` mounts all passing upstream `block.*` results (best + top-K `candidates/`) and receives fixed starting-point guidance in `ADDITIONAL.md` / `round.md` without requiring `inherited_seeds.json` paperwork. Set `true` to opt into the strict JSON receipt gate. |
| `gates.baseline_parity_bounds` | `[0.5, 2.0]` | Allowed `[low, high]` ratio between offline `baseline_table` median latency and `serving_profile_ms` (catches silent fallback or extra per-call overhead during `capture`). |
| `gates.forbidden_reference_kernels` | `[]` | Regex patterns forbidden in `smoke.top_kernels` (captured via `eval.py --profile-smoke`) to block silent reference fallbacks. |
| `gates.min_block_e2e_gain` | `0.0` | Advisory Amdahl expected E2E speedup threshold recorded in `report.json -> block_amdahl` (`0.0` disables warning flag). |

### H. Skills & Cell Policy (`skills`, `cell`)

| Field | Description |
|---|---|
| `skills.cell` | Methodology skills frozen and mounted read-only into tuning cells (`block`, `layer`, `route`). Verified non-empty before launch (catches uninitialized git submodules). |
| `skills.task_build` | Stage methodology skills grouped by role: `task`, `precision`, `workload`, `dump`. |
| `cell.device_doc` | Path (or `{block, layer, route, default}` map) to your static `DEVICE.md` hardware, GPU execution (`hiker gpu-run`), and `ncu`/`run-iket`/`nsys` profiling handbook. Pinned in `identity.json` (`files_sha256`) and validated for `cell.preflight.required_device_sections` (`["Environment", "GPU", "Profiling"]`). |
| `cell.additional_doc` | Optional static user hints path (or map keyed by `default`, stage, or `block:<id>`) merged into each cell's `ADDITIONAL.md` alongside task-level `profile_focus`/`attempt_topics` and controller dynamic blocks. Intentionally unpinned (and also supports live `<run>/additional_override.md`). |
| `cell.agents_template` | Legacy path to `AGENTS.md.in` template (still supported for backward compatibility). |
| `cell.driver` | Optional external cell lifecycle driver (prepare, launch, collector, per-stage hours). See below. |

#### Cell Driver Reference

When using an external kernel optimizer (such as `hiker` or a `plugin:` backend), `cell.driver` describes how the harness supervises each tuning cell:

| Field | Description |
|---|---|
| `seed` | `{source, ref?}` — Git repo cloned as the cell starting point (empty directory if omitted). |
| `files` | Files written into the cell before each launch: inline text or `@file.in` renders placeholders; any other `@file` is copied verbatim. |
| `prepare` / `launch` | One-shot setup command / long-running driver command (restarted with remaining time if it exits early). |
| `agent_dir` / `visible_root` | Path of `TASK.md`, `DEVICE.md`, `ADDITIONAL.md`, and `seeds_dir` relative to the cell, plus optional container mount path used when writing skill indices. |
| `result` | `{kind: "hiker_ledger", run_dir, max_candidate_exports?}` (built-in [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel); exports best + top-K passing commits) or `{kind: "command", argv}` writing `{output}` (`evaluations`, `kernel_exports`, `best`). |
| `hours` / `min_hours` / `max_hours` | Base, minimum, and maximum wall-clock budgets for `block`, `layer`, and `route`. |
| `finish_on` | `"adaptive"` (default in Hiker scaffold: ledger-driven momentum auto-extension via `momentum_minutes`/`extend_step_hours` and early stop via `plateau_minutes`), `"deadline"`, or `"result"`. |
| `fast_crash_s` / `max_fast_crashes` | Fast-crash circuit breaker (defaults: `300`s, `3`): aborts repeated rapid non-zero exits and surfaces `run.log` tail directly in `result.json`. |
| `done_marker` / `idle_exit_s` | Early-completion marker and fast clean-exit idle guard (`fast_window_s` / `fast_rounds`). |
| `rounds_glob` / `probe_argv` | Optional stall detector: pauses and shifts the deadline when rounds stall and recover. |
| `driver_pattern` / `agent_cli_pattern` / `prune_glob` / `fixlock_argv` | Orphan cleanup, scratch pruning, and lock recovery hooks. |
| `contract_fields` / `required_files` / `capture_instructions` | Extra capture contract requirements and instructions passed to `capture`. |
| `agents` | `{role: model}` mapping rendered into `{agent.<role>}` and recorded as `agent_models` in `result.json`. |

- **Placeholders**: `{task}`, `{stage}`, `{seconds_left}`, `{optimizer}`, `{model}`, `{baseline_model}`, `{bench_assets}`, `{python}`, `{gpus}`, `{attempt}`, `{root}`, `{seeds_dir}`, `{seeds_manifest}`, `{contract.<field>}`, `{var.<name>}`, `{agent.<role>}` (and `{output}` for `result` collectors). Device IDs must come exclusively from `{gpus}` (hardcoding GPUs in `vars` is rejected at load time).
- **Snapshot integrity**: SHA-256 digests of `@file` templates, `cell.device_doc`, and legacy `AGENTS.md.in` are recorded in `identity.json` (`files_sha256`). Mid-run edits block `resume` unless registered via `run.py extend <run>` (logged in `migrations.json`). `cell.additional_doc` and `<run>/additional_override.md` remain editable across rounds.

---

## 3. What You Must Configure (`accept-site.json`)

Used by the controller-owned E2E acceptance stage (`python3 -m e2e_harness.accept`):

1. **`server`**: `start_argv`, optional `arm_args` (`{"A": [...], "B": [...]}` expanded at `{arm_args}` for clean baseline vs candidate env/flag isolation), `stop_argv`, `port`, `health_path`, `ready_timeout_s` — how to launch and cleanly stop your serving engine for interleaved `ABBA` / `BAAB` trials.
2. **`api`**: OpenAI-compatible `base_url` and `served_model` name.
3. **`perf`**: `pool` and `pool_lock` (frozen prompt pool), `max_tokens`, `warmup_waves`, `waves`, `extra_body`.
4. **`matrix` & `suites`**: Evaluation cases covering your batch widths and intra-batch length compositions (`run.py scaffold` generates a 15/15 matrix aligned with `campaign.json`'s `batch_sizes × 5 lengths` automatically, and `accept.py` supports both `global_requests` and `per_dp_rank` `batch_size * dp` matching), split into `fast` (quick round gating) and `full` (final release acceptance).
5. **`memory`**: Command printing per-device memory usage in MiB.
6. **`quality`**: Frozen semantic test cases (`datasets/semantic-v1`) and blind judge configuration.

See [QUALITY-SPEC.md](QUALITY-SPEC.md) for the full acceptance specification.

---

## 4. Build E2E Datasets & Validate Before Spending GPU Time

```bash
# 1. Build locked perf prompt pool (perf/pool.jsonl + perf/pool.lock.json)
PYTHONPATH=harness python3 -m e2e_harness.perf_pool build \
  --site ../my-experiment/accept-site.json \
  --corpus /path/to/your-text-corpus \
  --tokenizer /path/to/your-model-weights \
  --out-dir ../my-experiment/perf

# 2. Build locked semantic quality cases (quality/cases.jsonl + quality/cases.lock.json)
#    Defaults to 48 GPQA-Diamond cases; add repeatable --extra-jsonl <custom.jsonl> for custom test sets.
PYTHONPATH=harness python3 datasets/semantic-v1/build_cases.py \
  --tokenizer /path/to/your-model-weights \
  --chat-template-kwargs '{}' \
  --gpqa-jsonl /path/to/gpqa_diamond_train.jsonl \
  --out ../my-experiment/quality

# 3. Validate campaign config, executables, and AGENTS.md template slots
python3 harness/run.py check ../my-experiment/campaign.json

# 4. Validate accept-site.json, perf pool, quality cases, and judge executable
PYTHONPATH=harness python3 -m e2e_harness.accept \
  --site ../my-experiment/accept-site.json --lint

# 5. Inspect the planned flow without launching any jobs
python3 harness/run.py plan ../my-experiment/campaign.json --pretty
```
