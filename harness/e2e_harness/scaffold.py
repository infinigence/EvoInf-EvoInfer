"""Generate an external experiment configuration workspace outside the harness repository.

Keeps all model, hardware, serving, agent, and site-specific settings strictly outside
the generic `EvoInf-EvoInfer` flow repository while giving operators a complete, mutually
consistent set of files (`campaign.json`, `accept-site.json`, `judge.json`, scripts, and
templates) ready for customization.
"""
from __future__ import annotations

import stat
from pathlib import Path

from .config import write_json

REPO_ROOT = Path(__file__).resolve().parents[2]

HIKER_DEVICE_DOC = """# Device, Runtime, and Profiling Handbook (`DEVICE.md`)

> Static hardware, EvoKernel GPU execution, and profiling manual shared across all tuning cells
> on this deployment. Operator-specific contracts live in `TASK.md`; task-specific profiling focus,
> attempt topics, implementation constraints, and dynamic controller feedback live in `ADDITIONAL.md`.

## Environment & Mounts
- **Container isolation**: Your coding-agent container has **no GPU** and **no Docker socket**.
  Offline compilation (CuTe-DSL, Triton AST, `nvcc`, Python syntax checks) runs directly in your
  container without leasing a GPU.
- **Read-only model weights & lightweight task assets**:
  - Model weights are mounted read-only at `/sol-execbench` (`HIKER_BENCH_REPO` = `model.weights`);
    load ONLY the target layers on demand via `safetensors.safe_open` / `model.safetensors.index.json`
    and apply the engine's post-load weight transform. **Never copy weights** into `submit/`, `state/`, or `/tmp`.
  - Lightweight task assets (`capture/`, `baselines/`, `references/`, `docs/`) live under the
    read-only `bench_assets/` directory (mounted identically in agent and GPU eval containers).
- **Runtime stack**: Replace this line with your exact eval container image, Python binary, & library versions
  (e.g. PyTorch, CUDA, CuTe-DSL, Triton, FlashInfer, SGLang/vLLM). Do not set `CUDA_VISIBLE_DEVICES`
  or run `pip install` / `uv sync`.

## GPU Execution via EvoKernel (`hiker`)
All GPU execution goes through EvoKernel's GPU daemon (`hiker-gpud`, `--network none`, read-only task/asset mounts):

- **Development, A/B microbenchmarks & profiling (`hiker gpu-run`)**:
  ```bash
  hiker gpu-run -o "$PWD/../state/logs/<name>.log" --timeout 1800 python3 "$PWD/../state/tools/bench.py"
  ```
  - **Always pass `-o` with an absolute path under your task directory** (`$PWD/../state/logs/...`);
    paths outside `<task_dir>` (including `/tmp`) fail with `rc=126`.
  - **NEVER** put `--` before `<command>` (`hiker gpu-run -o ... -- python` fails with `rc=127`).
    A `--` belonging to an inner tool (such as `run-iket ... -- python3 ...`) is fine.
  - Match multi-GPU tasks with `--gpus N` when running collective `layer` diagnostics.
  - Do not hand-roll `eval.py` via `hiker gpu-run` to "score"; use `hiker selftest`.
- **Fast iteration (leading representative quick subset of `workload.jsonl`)**:
  ```bash
  hiker selftest --quick --timeout 1800
  ```
- **Full correctness & speed verification**:
  ```bash
  hiker selftest --full --timeout 3000
  ```
- **Official submission & async status (never block with `--wait`)**:
  ```bash
  hiker submit -m "concise summary of optimization and measured speedup"
  hiker status
  hiker status <ticket>
  ```
  While an official `hiker submit` ticket runs asynchronously on the host broker, **do not wait
  with `--wait`** — continue analyzing profiles, implementing the next optimization, or updating
  `../state/attempts/`, and poll `hiker status` later.

### EvoKernel Exit Codes & Time Limits
- `selftest`: `0` = all evaluated workloads passed; `3` = one or more workloads failed (check `detail.csv` & `eval.log`).
- `submit`: `0` = quick pre-check passed & queued; `4` = quota/interval limit; `5` = git commit failed; `6` = quick pre-check failed (quota not charged); `7` = host outbox reply timeout.
- `gpu-run`: command exit code, or `124` (timeout / lease wait), `125` (daemon error), `126` (output path outside `<task_dir>`), `127` (docker start failed or stray `--` before command), `137` (`SIGKILL` / OOM).
- Leave **at least 5 minutes** before the round cap to verify `submit/` is clean and update `../state/`.

## Profiling with NCU, IKET, and Nsight Systems
Always profile representative **widest and narrowest** workloads **before** writing or rewriting a
kernel, and actively consult your installed `KernelWiki`, `ncu-report-skill`, and `iket-profiling` skills:

```bash
mkdir -p ../state/profiles

# 1. Nsight Compute (ncu) — single-kernel roofline, stalls, occupancy, registers, TMEM/SMEM
hiker gpu-run -o "$PWD/../state/profiles/ncu_001.log" --timeout 1800 \\
  ncu --set full --kernel-name regex:<your_kernel> \\
  --launch-skip 10 --launch-count 1 -o "$PWD/../state/profiles/ncu_run_001" \\
  python3 "$PWD/../state/tools/run_once.py"

# 2. CuTe-DSL IKET (run-iket) — in-kernel warp/pipeline timeline (note `--` belongs to run-iket)
hiker gpu-run -o "$PWD/../state/profiles/iket_001.log" --timeout 1800 \\
  run-iket --output-dir "$PWD/../state/profiles/iket_run_001" \\
  profile --postprocess perfetto -- \\
  python3 "$PWD/../state/tools/run_once.py"

# 3. Nsight Systems (nsys) — whole-block CUDA-graph timeline, launch gaps, and collective overlap
hiker gpu-run -o "$PWD/../state/profiles/nsys_001.log" --timeout 1800 \\
  nsys profile -o "$PWD/../state/profiles/nsys_run_001" \\
  --trace cuda,nvtx,osrt --cuda-graph-trace node \\
  python3 "$PWD/../state/tools/run_once.py"
```

Profiling rules:
- Use a fresh `../state/profiles/*_run_*` path for every profiling run; never point `run-iket` at `submit/` or an existing directory.
- Run `ncu`, `run-iket`, and `nsys` in **separate jobs** (they contend for profiling hardware counters).
- Remove IKET instrumentation before timing speed with `hiker selftest` / `hiker submit`.
- **Disk hygiene**: summarize findings into `../state/profiles/<name>.md` and `../state/attempts/`, then delete multi-GB raw `.ncu-rep` / `iket/` / `.nsys-rep` blobs once read.

## Cross-Round Attempts Log & Workspace Hygiene
Record every decided optimization attempt in `../state/attempts/topics/<topic>.md` and add one
index row to `../state/attempts/SKILL.md`:
```markdown
### A<nn> · <UTC date-time> — <agent> — <short title>
- idea / hypothesis: target bottleneck and profile path under ../state/profiles/
- change: files modified and commit sha
- measurement: local A/B on >= 6 points vs best (median per point, delta %), selftest/ticket geomean
- verdict: kept (> keep_threshold) | tie | slower | incorrect (which check/workload) | abandoned
- lesson: what this rules in or out for the next attempt
```
- Keep `submit/` strictly limited to deliverable kernel sources (`kernel.py`, helpers, and `solution.json`).
  Put profiling outputs in `../state/profiles/` and diagnostic/A-B scripts in `../state/tools/`.
- Evaluation runs offline (`--network none`); all dependencies must be pre-installed in the eval image.
"""

GENERIC_DEVICE_DOC = """# Device, Runtime, and Profiling Handbook (`DEVICE.md`)

## Environment & Mounts
- Describe your target hardware architecture (e.g. GPU model, SM/CU count, HBM bandwidth, SRAM/TMEM limits).
- Describe your container/runtime stack, read-only checkpoint mount (load target layers on demand; never copy weights), and lightweight `bench_assets/` directory.

## GPU Execution
- Describe how to lease exclusive devices, run the frozen evaluator, and submit candidates.

## Profiling
- Document your site's `ncu` / `nsys` / vendor profiler commands (including kernel filtering and CUDA-graph node tracing) and output cleanup rules.
- Always profile representative wide and narrow workloads before writing kernel changes.

## Network
- Evaluation runs offline; keep all dependencies local to the runtime environment.
"""

DEFAULT_ADDITIONAL_DOC = """# Additional Tuning Guidance (`ADDITIONAL.md`)

> Optional site/user tuning hints merged into every cell's `ADDITIONAL.md` alongside task-level
> profiling focus, attempt topics, and dynamic controller feedback (such as mounted upstream block
> results for `layer` and stage review guidance). Edit freely between rounds without invalidating
> the frozen `TASK.md` contract.

## Implementation Mode & Tuning Strategy
- **Implementation mode**: Choose either **incremental** (optimize/fuse incrementally from the
  engine baseline) or **deep rewrite** (replace library calls with custom fused kernels in CuTe-DSL /
  CUDA / Triton; forbid calling the stock baseline library in-place).
- Start by reading `TASK.md`, `DEVICE.md`, and `ADDITIONAL.md` completely.
- Profile baseline kernels first to separate memory-bound, compute-bound, and launch-overhead bottlenecks.
- Prioritize high-ROI cross-operator fusions and layout-preserving kernel rewrites over micro-tweaks.
"""

AGENTS_TEMPLATE = """# Cell Operating Rules — {{task_id}}

## Environment & Mounts
- Runtime environment: {{environment}}
- Mounts & read-only paths: {{mounts}}
- Network policy: {{network}}

## GPU Lease & Benchmarking
- GPU lease procedure: {{gpu_lease}}
- Official benchmark command: `{{bench_command}}`
- Keep threshold (noise-calibrated): {{keep_threshold}}

## Workload Provenance & Optimization Focus
- Workload provenance: {{workload_provenance}}
- Profiling focus: {{profile_focus}}
- Suggested attempt topics: {{attempt_topics}}

## Non-Negotiable Rules
1. Never modify frozen evaluator, workload, or reference files.
2. Execute strictly on the current stream with no extra streams or cross-call pipelining
   unless explicitly authorized by the task contract.
3. Commit each verified improvement cleanly before finishing.
"""

AGENT_WRAPPER_SCRIPT = """#!/usr/bin/env bash
# Site coding-agent wrapper invoked by EvoInf-EvoInfer for each stage.
#
# Environment variables provided by the controller:
#   E2ETOOL_JOB_ID       Current stage job identifier (e.g. tp4.r0.capture)
#   E2ETOOL_AGENT_MODEL  Model identifier selected via agent.model_by_stage
#
# Arguments configured in campaign.json -> agent.argv:
#   $1  Path to the stage prompt markdown ({prompt}) or request JSON ({request})
set -euo pipefail

PROMPT_FILE="${1:?usage: run_agent.sh <prompt-file>}"

# Replace the command below with your local coding agent CLI invocation, e.g.:
#   exec my-coding-agent --model "${E2ETOOL_AGENT_MODEL:-default}" --prompt-file "${PROMPT_FILE}"
echo "ERROR: Configure scripts/run_agent.sh with your site coding-agent CLI before running." >&2
echo "Received prompt file: ${PROMPT_FILE} (job=${E2ETOOL_JOB_ID:-unknown})" >&2
exit 2
"""

JUDGE_WRAPPER_SCRIPT = """#!/usr/bin/env bash
# Site blind semantic-quality judge wrapper invoked by `e2e_harness.accept`.
#
# Arguments configured in judge.json -> argv:
#   $1  Pinned judge model identifier ({model})
#   $2  Prompt text containing anonymized response pairs ({prompt})
#
# Expected stdout: strict JSON array of {"pair_id", "verdict": "same"|"minor"|"different", "reason"}
set -euo pipefail

MODEL="${1:?usage: run_judge.sh <model> <prompt>}"
PROMPT="${2:?usage: run_judge.sh <model> <prompt>}"

# Replace with your site LLM CLI or HTTP client returning strict JSON verdicts, e.g.:
#   exec my-llm-cli --model "${MODEL}" --prompt "${PROMPT}"
echo "ERROR: Configure scripts/run_judge.sh with your site judge model CLI before running E2E acceptance." >&2
exit 2
"""

HIKER_RUN_YAML_TEMPLATE = """# Hiker cell run template rendered by `python3 -m e2e_harness.hiker.cell` on every (re)start.
# {task}, {budget}, {gpus_list}, {flow_dir}, and {seed_eval} are populated automatically by the cell launcher.
select:
  operators: [{task}]
  budget: {budget}
flow:
  name: ralph_loop
  dir: {flow_dir}
  max_round_secs: 3600
  min_round_secs: 300
  max_idle: 4
  agent_defaults:
    driver: claude
    base_url: https://your-llm-gateway.example/v1
    api_key_env: HIKER_API_KEY
    use_effort_flag: false
  agents:
    - name: worker
      model: your-kernel-agent-model
parallel: {tasks: 1, evals: 1}
gate: {eps: 0.005, max_dead_ops: 3}
gpu: {policy: LEAST_OCCUPIED, gpus: {gpus_list}}
submit: {max_submissions: 100, min_interval_seconds: 120}
eval: {abab: false, per_workload_timeout: 2400}
# Automatically set to false when ops/<task>/timings.csv already covers every workload
# (skips prepare_baseline and enables zero-patch single-GPU runs against upstream EvoKernel).
seed_eval: {seed_eval}
eval_timeout: 3000
drain_timeout: 1800
memory_sharing: off
"""

HIKER_SECRETS_TEMPLATE = """# API key file copied to hiker-run/secrets.env (mode 0600) by e2e_harness.hiker.cell.
# Replace with your real key and keep this file outside the EvoInf-EvoInfer repository.
HIKER_API_KEY=replace-with-your-api-key
"""

CONFIG_CHECKLIST = """# External Experiment Configuration Checklist

All site-, model-, hardware-, and agent-specific configuration lives **in this external
directory**, never inside the `EvoInf-EvoInfer` repository.

## 1. Required Files to Customize

1. **`campaign.json`** — Main optimization flow configuration:
   - `model.repo`: Path to your **pre-existing** serving-framework plugin repo (see
     the Achievement package under `{repo_root}/achievement/` as a reference) or editable
     serving-engine checkout.
   - `model.weights`: Path to the read-only model checkpoint directory.
   - `optimizer.repo` / `optimizer.kind`:
     - **`hiker` (default for `staged`)**: Pre-wired with `managed_devices: true`,
       `registration_paths: ["ops/"]`, `cell.driver` (`e2e_harness.hiker.cell` +
       `hiker_ledger`), and `skills/hiker-e2e/`. Point `optimizer.repo` at your external
       [Hiker](https://github.com/infinigence/EvoInf-EvoKernel) checkout (apply optional patches under
       `{repo_root}/patches/hiker/` for multi-GPU `layer` eval, `HIKER_EXTRA_RO_MOUNTS`, and
       non-root containers), customize `hiker/run.yaml.in`, `hiker/secrets.env`, and
       `cell.driver.env` (`HIKER_AGENT_IMAGE`, `HIKER_EVAL_IMAGE`, `HIKER_BENCH_REPO`), and
       start `hiker-gpud` before launching.
     - **Alternative optimizers (`generic` / `plugin:`)**: Re-scaffold with
       `--optimizer-kind generic` (no `cell.driver`; stage agents emit frozen evaluator
       `authoritative_receipt.json` files) or set `optimizer.kind` to
       `"plugin:/abs/path/plugin.py:Factory"`.
   - `agent.argv`: Command invoking your coding agent (defaults to `./scripts/run_agent.sh`).
   - `gpu_pool.ids` / `gpu_pool.groups` / `gpu_pool.lock_dirs`: Physical device indices,
     valid topology subsets, and shared host GPU lock directory.
   - `parallel`: Deployment layouts (`name`, `world_size`, `tp`, `dp`, `ep`, `dcp`, `pp`,
     `rank_mapping`, `speculation`).
   - `batch_sizes` & `lengths`: Target batch widths and >= 5 intra-batch KV length
     distributions scaled to your deployment's max context length.
   - `budget` & `gates`: Wall/stage limits, `serving_opt_enabled` (default `false`),
     `min_speedup`, memory cap, `correctness_mode`, `contract_mode`.

2. **`hiker/run.yaml.in`** & **`hiker/secrets.env`** (default `hiker` optimizer):
   - Set your LLM gateway URL, model name, and `HIKER_API_KEY` (keep `secrets.env` chmod `0600`).
   - Start `hiker-gpud` on the GPU host using the same `HIKER_GPU_SOCK_DIR` and
     `HIKER_EVAL_IMAGE` configured in `campaign.json -> cell.driver.env`.

3. **`scripts/run_agent.sh`** & **`scripts/run_judge.sh`** & **`judge.json`**:
   - Wire in your site coding-agent CLI (`run_agent.sh`) and blind quality-judge CLI
     (`run_judge.sh` + `judge.json`).

4. **`accept-site.json`** — End-to-end ABBA & semantic quality acceptance config:
   - `server.start_argv` / `server.stop_argv` / `server.port`: How to launch and cleanly
     stop your GPU serving container (with `--gpus all`, read-only weights mount, `{repo}`).
   - `memory.argv`: Command printing per-device used memory in MiB (e.g. `nvidia-smi ...`).
   - Note: `matrix` is pre-populated with all 15 cases matching `campaign.json` 1-to-1.

5. **Build Frozen E2E Datasets (inside this external directory)**:
   ```bash
   # A. Build the locked perf prompt pool (perf/pool.jsonl + perf/pool.lock.json)
   PYTHONPATH={harness_dir} python3 -m e2e_harness.perf_pool build \\
     --site accept-site.json \\
     --corpus /path/to/your-text-corpus-dir-or-jsonl \\
     --out-dir ./perf

   # B. Build the locked semantic quality cases (quality/cases.jsonl + quality/cases.lock.json)
   #    Defaults to 48 GPQA-Diamond cases; add --extra-jsonl <custom.jsonl> for custom test sets.
   #    See {repo_root}/datasets/semantic-v1/README.md for details.
   PYTHONPATH={harness_dir} python3 {repo_root}/datasets/semantic-v1/build_cases.py \\
     --tokenizer /path/to/your-model-weights \\
     --chat-template-kwargs '{}' \\
     --gpqa-jsonl /path/to/gpqa_diamond_train.jsonl \\
     --out ./quality
   ```

6. **`docs/DEVICE.md`** & **`docs/ADDITIONAL.md`** (for `staged` workflow) — Three-document cell setup:
   - `TASK.md`: frozen operator/layer contract generated per task by `r0.capture`.
   - `docs/DEVICE.md`: static hardware, container runtime, GPU execution (`hiker gpu-run`), and
     `ncu` / `run-iket` / `nsys` profiling handbook (customize for your target hardware).
   - `docs/ADDITIONAL.md`: optional user tuning hints merged into every cell's `ADDITIONAL.md`
     alongside task-level `profile_focus`/`attempt_topics` and dynamic controller feedback.

## 2. Validate & Run the Flow (on the GPU Host)

```bash
# 1. Validate campaign config, executables, DEVICE.md/ADDITIONAL.md, and EvoKernel capabilities
python3 {harness_run} check campaign.json

# 2. Validate accept-site.json, perf prompt pool, quality cases, and judge executable
PYTHONPATH={harness_dir} python3 -m e2e_harness.accept --site accept-site.json --lint

# 3. Preview the planned optimization DAG before spending GPU hours
python3 {harness_run} plan campaign.json --pretty

# 4. Launch the end-to-end optimization flow
python3 {harness_run} run campaign.json --run-dir ./runs/exp-01

# 5. Monitor live progress in another terminal
python3 {harness_run} watch ./runs/exp-01
# Or print a one-shot progress snapshot:
python3 {harness_run} progress ./runs/exp-01
```
"""


def _default_staged_campaign(dest: Path, skills_root: Path, optimizer_kind: str = "hiker") -> dict:
    accept_site = str((dest / "accept-site.json").resolve())
    if optimizer_kind == "hiker":
        optimizer = {
            "repo": "/path/to/Hiker",
            "kind": "hiker",
            "python": "python3",
            "platforms": ["nvidia"],
            "managed_devices": True,
            "registration_paths": ["ops/"],
        }
        cell = {
            "device_doc": "docs/DEVICE.md",
            "additional_doc": {"default": "docs/ADDITIONAL.md"},
            "preflight": {
                "forbidden_patterns": [],
                "required_skills": ["hiker-e2e"],
                "required_device_sections": ["Environment", "GPU", "Profiling"],
            },
            "driver": {
                "agent_dir": "hiker-run/e2e",
                "launch": [
                    "{python}",
                    "-m",
                    "e2e_harness.hiker.cell",
                    "--cell", "{root}",
                    "--hiker", "{optimizer}",
                    "--task", "{task}",
                    "--gpus", "{gpus}",
                    "--seconds", "{seconds_left}",
                    "--run-yaml", str((dest / "hiker" / "run.yaml.in").resolve()),
                    "--secrets", str((dest / "hiker" / "secrets.env").resolve()),
                    "--skills-manifest", "{root}/hiker-run/e2e/.e2etool-skills/manifest.json",
                    "--seeds-manifest", "{seeds_manifest}",
                    "--bench-assets", "{bench_assets}",
                ],
                "env": {
                    "PYTHONPATH": str((REPO_ROOT / "harness").resolve()),
                    "HIKER_AGENT_IMAGE": "<your-hiker-agent-image>",
                    "HIKER_EVAL_IMAGE": "<your-gpu-serving-image>",
                    "HIKER_BENCH_REPO": "/path/to/your-model-weights",
                    "HIKER_GPU_SOCK_DIR": "/tmp/hiker-gpu",
                },
                "result": {
                    "kind": "hiker_ledger",
                    "run_dir": "hiker-run",
                },
                "hours": {
                    "block": 2.0,
                    "layer": 2.0,
                },
                "min_hours": 1.0,
                "max_hours": {
                    "block": 6.0,
                    "layer": 6.0,
                },
                "extend_step_hours": 2.0,
                "momentum_minutes": 45.0,
                "plateau_minutes": 90.0,
                "finish_on": "adaptive",
                "idle_exit_s": 120,
                "fast_crash_s": 300,
                "max_fast_crashes": 3,
                "setup_seconds": 1800,
                "driver_pattern": "hiker.cli.main run",
            },
        }
        cell_skills = [
            {"id": "hiker-e2e", "path": str(skills_root / "hiker-e2e")},
            {"id": "kernel-task-tuning", "path": str(skills_root / "kernel-task-tuning")},
            {"id": "serving-plugin-port", "path": str(skills_root / "serving-plugin-port")},
        ]
        task_skills = [
            {"id": "hiker-e2e-task", "path": str(skills_root / "hiker-e2e")},
            {"id": "kernel-task-tuning-task", "path": str(skills_root / "kernel-task-tuning")},
        ]
    else:
        optimizer = {
            "repo": "/path/to/your-kernel-optimizer",
            "kind": optimizer_kind,
            "platforms": ["nvidia"],
            "managed_devices": False,
        }
        cell = {
            "device_doc": "docs/DEVICE.md",
            "additional_doc": {"default": "docs/ADDITIONAL.md"},
            "preflight": {
                "forbidden_patterns": [],
                "required_device_sections": ["Environment", "GPU", "Profiling"],
            },
        }
        cell_skills = [
            {"id": "kernel-task-tuning", "path": str(skills_root / "kernel-task-tuning")},
            {"id": "serving-plugin-port", "path": str(skills_root / "serving-plugin-port")},
        ]
        task_skills = [
            {"id": "kernel-task-tuning-task", "path": str(skills_root / "kernel-task-tuning")},
        ]
    return {
        "workflow": "staged",
        "model": {
            "repo": "/path/to/your-serving-plugin-or-framework",
            "weights": "/path/to/your-model-weights",
        },
        "optimizer": optimizer,
        "agent": {
            "argv": [str((dest / "scripts" / "run_agent.sh").resolve()), "{prompt}"],
            "stage_commands": {
                "e2e": [
                    "python3",
                    "-m",
                    "e2e_harness.accept",
                    "--site",
                    accept_site,
                    "--suite",
                    "fast",
                    "--request",
                    "{request}",
                ]
            },
        },
        "batch_sizes": [1, 8, 32],
        "batch_scope": "global_requests",
        "parallel": [
            {
                "name": "tp4",
                "world_size": 4,
                "tp": 4,
                "dp": 1,
                "ep": 1,
                "dcp": 1,
                "pp": 1,
                "rank_mapping": "4-way tensor parallel across ranks 0..3",
                "speculation": "auto",
                "routes": [],
            }
        ],
        "gpu_pool": {
            "ids": [0, 1, 2, 3],
            "groups": [[0, 1, 2, 3], [0], [1], [2], [3]],
            "lock_dirs": ["/tmp/site-gpu-locks"],
        },
        "lengths": [
            {"name": "uniform_short", "distribution": "uniform_short", "input_tokens": [1024, 2048], "output_tokens": 256},
            {"name": "uniform_mid_short", "distribution": "uniform_mid_short", "input_tokens": [4096, 8192], "output_tokens": 256},
            {"name": "one_long_rest_short", "distribution": "1_long_rest_short", "input_tokens": [1024, 65536], "output_tokens": 256},
            {"name": "two_long_rest_short", "distribution": "2_long_rest_short", "input_tokens": [1024, 65536], "output_tokens": 256},
            {"name": "mixed_bimodal", "distribution": "bimodal", "input_tokens": [2048, 32768], "output_tokens": 256},
        ],
        "budget": {
            "wall_seconds": 86400,
            "stage_seconds": 7200,
            "queue_seconds": 1200,
            "attempts": 5,
            "rounds": 1,
            "workers": 4,
            "serving_opt_enabled": False,
            "reprofile_between_rounds": False,
            "parallel_tracks": False,
        },
        "decomposition": {
            "strategy": "blocks",
            "max_blocks": 8,
            "hints": [
                "Tune high-share rank-local attention and MoE/FFN blocks first, then compose into the whole decoder layer with collectives (layer).",
                "Scale intra-batch KV length distributions to the deployment max context length (>= 5 distributions).",
            ],
        },
        "selection": {"min_e2e_share": 0.05, "max_blocks": 4},
        "gates": {
            "min_speedup": 1.01,
            "correctness_mode": "strict",
            "contract_mode": "strict",
        },
        "cell": cell,
        "skills": {
            "cell": cell_skills,
            "task_build": {
                "task": task_skills,
                "precision": [
                    {"id": "kernel-task-tuning-precision", "path": str(skills_root / "kernel-task-tuning")},
                    {"id": "serving-plugin-testing-precision", "path": str(skills_root / "serving-plugin-testing")},
                ],
                "workload": [{"id": "kernel-task-tuning-workload", "path": str(skills_root / "kernel-task-tuning")}],
                "dump": [{"id": "serving-plugin-port-dump", "path": str(skills_root / "serving-plugin-port")}],
            },
        },
    }


def _default_autonomous_campaign(dest: Path) -> dict:
    accept_site = str((dest / "accept-site.json").resolve())
    return {
        "workflow": "autonomous",
        "model": {
            "repo": "/path/to/your-serving-plugin-or-framework",
            "weights": "/path/to/your-model-weights",
        },
        "agent": {
            "argv": [str((dest / "scripts" / "run_agent.sh").resolve()), "{prompt}"],
            "stage_commands": {
                "e2e": [
                    "python3",
                    "-m",
                    "e2e_harness.accept",
                    "--site",
                    accept_site,
                    "--suite",
                    "fast",
                    "--request",
                    "{request}",
                ]
            },
        },
        "batch_sizes": [1, 8, 32],
        "batch_scope": "global_requests",
        "parallel": [
            {
                "name": "tp4",
                "world_size": 4,
                "tp": 4,
                "dp": 1,
                "ep": 1,
                "dcp": 1,
                "pp": 1,
                "rank_mapping": "4-way tensor parallel across ranks 0..3",
                "speculation": "auto",
            }
        ],
        "gpu_pool": {
            "ids": [0, 1, 2, 3],
            "lock_dirs": ["/tmp/site-gpu-locks"],
        },
        "lengths": [
            {"name": "uniform_short", "distribution": "uniform_short", "input_tokens": [1024, 2048], "output_tokens": 256},
            {"name": "uniform_mid_short", "distribution": "uniform_mid_short", "input_tokens": [4096, 8192], "output_tokens": 256},
            {"name": "one_long_rest_short", "distribution": "1_long_rest_short", "input_tokens": [1024, 65536], "output_tokens": 256},
            {"name": "two_long_rest_short", "distribution": "2_long_rest_short", "input_tokens": [1024, 65536], "output_tokens": 256},
            {"name": "mixed_bimodal", "distribution": "bimodal", "input_tokens": [2048, 32768], "output_tokens": 256},
        ],
        "budget": {
            "wall_seconds": 86400,
            "stage_seconds": 10800,
            "wrap_up_seconds": 900,
            "max_rounds": 4,
            "auto_full": True,
        },
        "gates": {
            "min_speedup": 1.01,
            "correctness_mode": "semantic",
            "contract_mode": "flexible",
            "adaptive_cv_factor": 1.5,
        },
    }


def build_aligned_accept_matrix(batch_sizes, lengths, *, dp=1, batch_scope="global_requests"):
    """Build accept-site.json matrix entries 100% aligned with campaign.json's batch_sizes x lengths.

    Handles both `global_requests` and `per_dp_rank` (scaling global client concurrency by `dp`)
    and constructs valid intra-batch `composition` mixes for all 5 standard length distributions.
    """
    entries = []
    for bs in batch_sizes:
        total = bs * dp if batch_scope == "per_dp_rank" else bs
        for length in lengths:
            lname = length["name"]
            dist = str(length.get("distribution", lname)).lower()
            cid = f"bs{bs}-{lname}"
            if "uniform_short" in dist or dist == "short":
                entries.append({"id": cid, "batch": total, "bucket": "short"})
            elif "mid_short" in dist or dist in ("mid", "uniform_mid"):
                entries.append({"id": cid, "batch": total, "bucket": "mid"})
            elif "uniform_long" in dist or dist == "long":
                entries.append({"id": cid, "batch": total, "bucket": "long"})
            elif "1_long" in dist or "one_long" in dist:
                if total <= 1:
                    entries.append({"id": cid, "batch": total, "bucket": "long"})
                else:
                    n_long = min(dp if batch_scope == "per_dp_rank" else 1, total - 1)
                    entries.append({"id": cid, "batch": total, "composition": {"long": n_long, "short": total - n_long}})
            elif "2_long" in dist or "two_long" in dist:
                if total <= 1:
                    entries.append({"id": cid, "batch": total, "bucket": "long"})
                elif total == 2:
                    entries.append({"id": cid, "batch": total, "composition": {"long": 1, "short": 1}})
                else:
                    n_long = min((2 * dp) if batch_scope == "per_dp_rank" else 2, total - 1)
                    entries.append({"id": cid, "batch": total, "composition": {"long": n_long, "short": total - n_long}})
            elif "bimodal" in dist or "mixed" in dist:
                if total <= 1:
                    entries.append({"id": cid, "batch": total, "bucket": "mid"})
                elif total == 2:
                    entries.append({"id": cid, "batch": total, "composition": {"long": 1, "short": 1}})
                else:
                    n_long = max(1, total // 8)
                    n_mid = max(1, total // 4)
                    if n_long + n_mid >= total:
                        n_long = 1
                        n_mid = 1
                    n_short = total - n_long - n_mid
                    entries.append({"id": cid, "batch": total, "composition": {"long": n_long, "mid": n_mid, "short": n_short}})
            else:
                entries.append({"id": cid, "batch": total, "bucket": "short"})
    return entries


def _default_accept_site(campaign: dict) -> dict:
    layout = (campaign.get("parallel") or [{}])[0]
    dp = int(layout.get("dp", 1))
    matrix = build_aligned_accept_matrix(
        campaign.get("batch_sizes") or [1, 8, 32],
        campaign.get("lengths") or [],
        dp=dp,
        batch_scope=campaign.get("batch_scope", "global_requests"),
    )
    fast_ids = [m["id"] for m in matrix if m["id"].startswith(("bs1-uniform_short", "bs8-", "bs32-"))][:7]
    if not fast_ids:
        fast_ids = [m["id"] for m in matrix]
    return {
        "name": "my-deployment",
        "server": {
            "start_argv": [
                "docker", "run", "--rm", "--name", "{name}",
                "--gpus", "all", "--network", "host", "--ipc", "host", "--shm-size", "32g",
                "-e", "CUDA_VISIBLE_DEVICES",
                "-v", "/path/to/your-model-weights:/weights:ro",
                "-v", "{repo}:/workspace/serving-plugin:ro",
                "{arm_args}",
                "<your-gpu-serving-image>", "<serve-command>",
                "--model-path", "/weights", "--served-model-name", "my-model",
                "--port", "{port}",
            ],
            "arm_args": {
                "A": ["-e", "MYMODEL_FUSED=0"],
                "B": ["-e", "MYMODEL_FUSED=1", "-e", "MYMODEL_NEW_OP=1"],
            },
            "stop_argv": ["docker", "rm", "-f", "{name}"],
            "port": 30000,
            "health_path": "/health",
            "ready_timeout_s": 900,
        },
        "api": {"base_url": "http://127.0.0.1:{port}", "served_model": "my-model"},
        "perf": {
            "max_tokens": 256,
            "extra_body": {"temperature": 0, "ignore_eos": True},
            "warmup_waves": 2,
            "waves": 3,
            "pool": "perf/pool.jsonl",
            "pool_lock": "perf/pool.lock.json",
        },
        "matrix": matrix,
        "memory": {
            "argv": ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        },
        "quality": {
            "cases": "quality/cases.jsonl",
            "lock": "quality/cases.lock.json",
            "judge": "judge.json",
        },
        "gates": {
            "min_speedup": 1.01,
            "max_quality_drop": 0.10,
            "max_peak_memory_gb": 180,
        },
        "suites": {
            "fast": {
                "matrix": fast_ids,
                "quality_per_bucket": 16,
            },
            "full": {"matrix": "all", "quality_per_bucket": "all"},
        },
        "deployment": {
            "weights": "/path/to/your-model-weights",
            "image": "<your-gpu-serving-image>",
            "parallel": layout.get("name", "tp4"),
        },
    }


def _default_judge_config(dest: Path) -> dict:
    return {
        "argv": [str((dest / "scripts" / "run_judge.sh").resolve()), "{model}", "{prompt}"],
        "model": "your-judge-model",
        "batch_size": 4,
        "parallelism": 4,
        "timeout_s": 1200,
    }


def scaffold_experiment(
    dest_dir,
    *,
    workflow="staged",
    optimizer_kind="hiker",
    force=False,
    allow_inside_repo=False,
):
    """Create a clean, external experiment config directory ready for user customization."""
    if workflow not in ("staged", "autonomous"):
        raise ValueError("workflow must be 'staged' or 'autonomous'")
    if workflow == "staged" and optimizer_kind not in ("hiker", "generic", "kda"):
        raise ValueError("optimizer_kind must be 'hiker', 'generic', or 'kda'")
    dest = Path(dest_dir).expanduser().resolve()
    if not allow_inside_repo:
        try:
            dest.relative_to(REPO_ROOT.resolve())
            raise ValueError(
                f"external experiment directory must be outside the harness repository ({REPO_ROOT}); "
                "pick a sibling or user directory such as ../my-experiment"
            )
        except ValueError as exc:
            if "external experiment directory must be outside" in str(exc):
                raise
    if dest.exists() and any(dest.iterdir()) and not force:
        raise ValueError(f"target directory already exists and is not empty: {dest} (use --force to overwrite)")

    dest.mkdir(parents=True, exist_ok=True)
    for sub in ("scripts", "runs", "perf", "quality"):
        (dest / sub).mkdir(parents=True, exist_ok=True)

    skills_root = REPO_ROOT / "skills"
    campaign = (
        _default_staged_campaign(dest, skills_root, optimizer_kind=optimizer_kind)
        if workflow == "staged"
        else _default_autonomous_campaign(dest)
    )
    created = []

    campaign_path = dest / "campaign.json"
    write_json(campaign_path, campaign)
    created.append(str(campaign_path))

    accept_path = dest / "accept-site.json"
    write_json(accept_path, _default_accept_site(campaign))
    created.append(str(accept_path))

    judge_path = dest / "judge.json"
    write_json(judge_path, _default_judge_config(dest))
    created.append(str(judge_path))

    for fname, body in (("run_agent.sh", AGENT_WRAPPER_SCRIPT), ("run_judge.sh", JUDGE_WRAPPER_SCRIPT)):
        spath = dest / "scripts" / fname
        spath.write_text(body)
        spath.chmod(spath.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        created.append(str(spath))

    if workflow == "staged":
        (dest / "docs").mkdir(parents=True, exist_ok=True)
        device_path = dest / "docs" / "DEVICE.md"
        device_path.write_text(HIKER_DEVICE_DOC if optimizer_kind == "hiker" else GENERIC_DEVICE_DOC)
        created.append(str(device_path))
        additional_path = dest / "docs" / "ADDITIONAL.md"
        additional_path.write_text(DEFAULT_ADDITIONAL_DOC)
        created.append(str(additional_path))
        if optimizer_kind == "hiker":
            (dest / "hiker").mkdir(parents=True, exist_ok=True)
            run_yaml_path = dest / "hiker" / "run.yaml.in"
            run_yaml_path.write_text(HIKER_RUN_YAML_TEMPLATE)
            created.append(str(run_yaml_path))
            secrets_path = dest / "hiker" / "secrets.env"
            secrets_path.write_text(HIKER_SECRETS_TEMPLATE)
            secrets_path.chmod(0o600)
            created.append(str(secrets_path))

    checklist_path = dest / "CONFIG_CHECKLIST.md"
    checklist_path.write_text(
        CONFIG_CHECKLIST
        .replace("{harness_run}", str(REPO_ROOT / "harness" / "run.py"))
        .replace("{harness_dir}", str(REPO_ROOT / "harness"))
        .replace("{repo_root}", str(REPO_ROOT))
    )
    created.append(str(checklist_path))

    return {
        "directory": str(dest),
        "workflow": workflow,
        "optimizer_kind": optimizer_kind if workflow == "staged" else "generic",
        "files": created,
    }
