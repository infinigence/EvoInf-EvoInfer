# How to Run `EvoInfer`

> 中文版：[HOW_TO_RUN.zh.md](HOW_TO_RUN.zh.md)

Choose the path that matches your environment:

1. [**1-Minute Zero-GPU Quickstart (Mock EvoKernel + Real Controller)**](#1-one-minute-zero-gpu-quickstart-mock-evokernel) — Best first step on any laptop or CI runner.
2. [**Container Images (CPU Quickstart vs Real GPU Eval)**](#2-container-images-cpu-quickstart-vs-real-gpu-eval) — Reproducible quickstart container and CUDA+PyTorch GPU eval image.
3. [**Run on Real GPUs (Production Flow)**](#3-run-on-real-gpus-production-flow) — Complete external workspace setup, dataset preparation, optimizer wiring, preflight lint, and launch.
4. [**Live Monitoring & Operations**](#4-live-monitoring-and-day-2-operations) — Inspect progress, watch live stages, extend budgets, adopt attempts, and resume safely.

---

## Prerequisites

- Python **3.10+** and `git` (zero third-party runtime dependencies for the core controller).
- **For real GPU production runs (not needed for the zero-GPU mock quickstart)**:
  1. **A pre-existing serving-engine plugin repo or editable serving-engine checkout (`model.repo`)**: The flow does **not** create a serving plugin from scratch—prepare a local Git repo that your serving engine loads (with model/layer forward hooks or direct editable engine source; see [Achievement](achievement/README.md) as a reference) so `integrate` can vendor optimized kernels behind default-OFF switches.
  2. **[EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) kernel optimizer (`optimizer.repo`, default for `staged`)**: `run.py scaffold --workflow staged` defaults to `optimizer.kind = "hiker"` with `e2e_harness.hiker.cell`, `hiker_ledger`, and `skills/hiker-e2e/` pre-wired. Prepare a local checkout of [EvoInf-EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) (and optionally apply [patches/hiker/](patches/README.md) for multi-GPU whole-layer eval, `HIKER_EXTRA_RO_MOUNTS`, and non-root containers). Alternative adapters (`--optimizer-kind generic` or `plugin:`) remain supported.
  3. **A coding agent CLI (`scripts/run_agent.sh`)**: Recommended for both initial setup (scaffolding a minimal serving plugin if you don't have one yet, filling configs, adapting capture hooks) and running the flow stages.
- Optional: install the CLI in editable mode so `e2etool` works anywhere:
  ```bash
  pip install -e harness
  # In an offline environment where setuptools>=61 is already installed:
  # pip install --no-build-isolation --no-deps -e harness
  ```
  (Alternatively, invoke `python3 harness/run.py ...` directly from the repo root.)

---

## 1. One-Minute Zero-GPU Quickstart (Mock EvoKernel)

Runs the **real controller (`simulate=False`)** with strict contracts, real negative-control
verification, real git snapshots, and the bundled self-contained mock EvoKernel optimizer
([examples/quickstart-mock-hiker/](examples/quickstart-mock-hiker/README.md)):

```bash
bash examples/quickstart-mock-hiker/run_example.sh
```

What you will see in ~5 seconds:
- External workspace created outside the repo at `/tmp/e2e-opt-quickstart`.
- `check` validates `campaign.json`, `agents/AGENTS.md.in`, and the `MockHikerOptimizer` plugin.
- `plan --pretty` displays the planned DAG before execution.
- `run` executes all stages:
  `discover → baseline → capture → (block.attn | block.moe | block.ffn[SKIP]) → layer → integrate → round → e2e`.
- `progress` prints the completed flow summary (`9/9 active stages`, winner `1.1900x`), and
  `/tmp/e2e-opt-quickstart/runs/demo-run/report.md` contains the generated Mermaid flowchart.

> Want an even simpler built-in dry run?
> ```bash
> python3 harness/run.py cpu-demo --run-dir /tmp/e2e-cpu-demo
> python3 harness/run.py progress /tmp/e2e-cpu-demo
> ```

---

## 2. Container Images (CPU Quickstart vs Real GPU Eval)

See [docker/README.md](docker/README.md) for full details and Docker Compose examples.

### A. Zero-GPU Quickstart Container (CPU-only)

```bash
docker build -f docker/Dockerfile.quickstart -t evoinf-evoinfer:quickstart .
mkdir -p /tmp/e2e-docker-out
docker run --rm -v /tmp/e2e-docker-out:/work evoinf-evoinfer:quickstart
```

Outputs on the host:
- `/tmp/e2e-docker-out/quickstart/runs/demo-run/report.md`
- `/tmp/e2e-docker-out/quickstart/runs/demo-run/winner.json`

### B. Real GPU Serving & Evaluation Container (`Dockerfile.eval.example`)

Builds on NVIDIA CUDA + PyTorch by default (`nvcr.io/nvidia/pytorch:24.10-py3`), or layers
directly on top of your site's existing GPU serving image:

```bash
# Layer on your existing GPU serving image (recommended)
docker build -f docker/Dockerfile.eval.example \
  --build-arg BASE_SERVING_IMAGE=<your-gpu-serving-image:tag> \
  -t e2e-opt-eval:local .

# Verify GPU / CUDA visibility (requires NVIDIA Container Toolkit)
docker run --rm --gpus all --ipc host --shm-size 32g e2e-opt-eval:local \
  python3 -c "import torch; print('cuda:', torch.cuda.is_available(), 'devices:', torch.cuda.device_count())"
```

> **Production architecture note:** Run the `e2etool` controller directly on the GPU host
> (where `nvidia-smi`, host locks, and Docker are directly accessible), and use
> `e2e-opt-eval:local` (or your site serving image) for the GPU serving and offline
> evaluation containers.

---

## 3. Run on Real GPUs (Production Flow)

All deployment-specific settings **must live outside this repository**.

### Step 1: Scaffold an External Experiment Directory (on the GPU Host)

```bash
# Default staged workflow uses the built-in EvoKernel optimizer adapter (`optimizer.kind = "hiker"`)
python3 harness/run.py scaffold ../my-experiment --workflow staged

# Optional: scaffold with the generic receipt-only optimizer (no EvoKernel / no cell.driver)
# python3 harness/run.py scaffold ../my-experiment --workflow staged --optimizer-kind generic
```

This generates a mutually consistent external workspace:
```text
../my-experiment/
├── CONFIG_CHECKLIST.md   # Exact checklist of fields to customize
├── campaign.json         # Main flow config (pre-wired to EvoKernel cell.driver + accept-site.json)
├── accept-site.json      # E2E ABBA config (all 15 matrix cases match campaign.json 1-to-1)
├── judge.json            # Blind semantic-quality judge config
├── agents/AGENTS.md.in   # Site cell rules template
├── hiker/
│   ├── run.yaml.in       # EvoKernel cell run template ({task}, {budget}, {gpus_list})
│   └── secrets.env       # EvoKernel LLM gateway key template (chmod 0600)
├── scripts/
│   ├── run_agent.sh      # Coding-agent CLI wrapper
│   └── run_judge.sh      # Semantic quality judge CLI wrapper
├── perf/                 # Populated in Step 4 (pool.jsonl + pool.lock.json)
├── quality/              # Populated in Step 4 (cases.jsonl + cases.lock.json)
└── runs/                 # Per-run state, evidence, and reports
```

### Step 2: Prepare [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) & Start `hiker-gpud` (Default Optimizer)

Skip this step only if you opted into `--optimizer-kind generic` or another custom adapter.

1. **Clone [EvoInf-EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) and apply optional EvoKernel patches** (recommended for multi-GPU whole-layer `layer` cells, read-only host runtime mounts, and non-root containers; see [patches/README.md](patches/README.md)):
   ```bash
   git clone https://github.com/infinigence/EvoInf-EvoKernel.git /path/to/EvoKernel
   git -C /path/to/EvoKernel checkout -b feat/evoinf-evoinfer
   git -C /path/to/EvoKernel apply /path/to/EvoInfer/patches/hiker/0001-multi-gpu-and-eval-env.patch
   git -C /path/to/EvoKernel apply /path/to/EvoInfer/patches/hiker/0002-non-root-container-user-and-snapshot-copytree.patch
   ```
2. **Start `hiker-gpud` as a detached daemon on the GPU host** (matching `HIKER_GPU_SOCK_DIR`, `HIKER_EVAL_IMAGE`, and `HIKER_BENCH_REPO` in `campaign.json -> cell.driver.env`):
   ```bash
   mkdir -p ../my-experiment/logs /tmp/hiker-gpu
   setsid nohup env \
     PYTHONPATH=/path/to/EvoKernel/src \
     HIKER_GPU_SOCK_DIR=/tmp/hiker-gpu \
     HIKER_EVAL_IMAGE=<your-gpu-serving-image> \
     HIKER_BENCH_REPO=/path/to/your-model-weights \
     python3 -m hiker.gpu_runner.daemon \
       --gpus 0,1,2,3 \
       --socket-dir /tmp/hiker-gpu \
     > ../my-experiment/logs/hiker-gpud.log 2>&1 < /dev/null &
   ```
   > **Tip:** If your eval image shares a host Python virtualenv or needs non-root container ownership, also set `HIKER_EXTRA_RO_MOUNTS`, `HIKER_EVAL_PATH_PREPEND`, `HIKER_EVAL_EXTRA_ENV`, and `HIKER_CONTAINER_USER=$(id -u):$(id -g)` (see [patches/README.md](patches/README.md)). While `e2e_harness.hiker.cell` automatically discovers and appends capture/workload recording directories for official host-side evals, **including `<experiment>/runs` in `hiker-gpud`'s `HIKER_EXTRA_RO_MOUNTS` at daemon startup** ensures in-cell dev/eval requests can read newly captured seed tensors immediately without restarting `hiker-gpud`.

### Step 3: Fill In Your External Config Items

Follow `../my-experiment/CONFIG_CHECKLIST.md` and [docs/CONFIGURATION.md](docs/CONFIGURATION.md):

1. **`campaign.json`**:
   - `model.repo` & `model.weights`: Local serving-plugin git repo (see [Achievement](achievement/README.md) as a reference) + read-only checkpoint path.
   - `optimizer.repo` & `cell.driver.env`: Point `optimizer.repo` to `/path/to/EvoKernel` ([EvoInf-EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel)), and replace `<your-evokernel-agent-image>`, `<your-gpu-serving-image>`, and `/path/to/your-model-weights` in `cell.driver.env`.
     - *(Alternative adapters)*: If not using EvoKernel, scaffold with `--optimizer-kind generic` (no `cell.driver`; stage agents emit `authoritative_receipt.json` matching `GenericOptimizer.validate()`), or set `optimizer.kind` to `"plugin:/abs/path/plugin.py:Factory"` (see `examples/quickstart-mock-hiker/mock_hiker/`).
   - `gpu_pool`: Physical GPU IDs, valid topology `groups`, and shared host `lock_dirs`.
   - `parallel`: Layouts (`name`, `world_size`, `tp`, `dp`, `ep`, `dcp`, `pp`, `rank_mapping`, `speculation`).
   - `batch_sizes` & `lengths`: Target batch widths and **>= 5 intra-batch KV length distributions** scaled to your deployment's max context length.
   - `budget` & `gates`: Wall/stage timeouts, `serving_opt_enabled` (`false` by default), `min_speedup`, memory cap, `correctness_mode`.
2. **Choose your Agents & Models** (three independent roles — see [docs/CONFIGURATION.md](docs/CONFIGURATION.md#choosing-agents--models-three-independent-roles) for full examples):
   | Role | Stages | Config File | How to Pick CLI & Model |
   |---|---|---|---|
   | **Stage Coding Agent** | `discover`, `baseline`, `capture`, `integrate`, `round` | `campaign.json` + `scripts/run_agent.sh` | Set `agent.argv` (recommend passing `{agent_model}` + `{request}` and reading `prompt_path` inside `run_agent.sh`), override per-stage models via `agent.model_by_stage` (e.g. `{"default": "...", "capture": "..."}`), or swap a stage's CLI via `agent.stage_commands`. |
   | **Cell Kernel Agent** | `block.*`, `layer` (inside EvoKernel) | `hiker/run.yaml.in` + `hiker/secrets.env` | Set `flow.agent_defaults.driver` (`claude` / `codex` / `agy`), `base_url`, and `flow.agents[].model`; put the API key in `hiker/secrets.env` (`chmod 0600`). |
   | **Semantic Judge** | `e2e` quality gate | `judge.json` + `scripts/run_judge.sh` | Set pinned `model` in `judge.json` and wire your judge LLM CLI in `scripts/run_judge.sh`. |
3. **`accept-site.json`**:
   - Replace `<your-gpu-serving-image>`, `<serve-command>`, `/path/to/your-model-weights`,
     and `my-model` with your real GPU serving launch arguments.

### Step 4: Build Frozen E2E Datasets (`perf/` and `quality/`)

Before running `e2e` acceptance, generate both locked datasets inside `../my-experiment/`:

```bash
# A. Build the locked perf prompt pool matching accept-site.json's 15-case matrix
PYTHONPATH=harness python3 -m e2e_harness.perf_pool build \
  --site ../my-experiment/accept-site.json \
  --corpus /path/to/your-text-corpus-dir-or-jsonl \
  --tokenizer /path/to/your-model-weights \
  --out-dir ../my-experiment/perf

# B. Build the locked semantic quality probe cases (defaults to 48 GPQA-Diamond cases;
#    pass repeatable --extra-jsonl <custom.jsonl> to add your own test sets, see datasets/semantic-v1/README.md)
PYTHONPATH=harness python3 datasets/semantic-v1/build_cases.py \
  --tokenizer /path/to/your-model-weights \
  --chat-template-kwargs '{}' \
  --gpqa-jsonl /path/to/gpqa_diamond_train.jsonl \
  --out ../my-experiment/quality
```

### Step 5: Validate Everything & Preview Before Spending GPU Hours

```bash
# 1. Validate campaign.json, agent commands, and AGENTS.md template slots
python3 harness/run.py check ../my-experiment/campaign.json

# 2. Validate accept-site.json, perf prompt pool, quality cases, and judge executable
PYTHONPATH=harness python3 -m e2e_harness.accept \
  --site ../my-experiment/accept-site.json --lint

# 3. Preview the planned flow
python3 harness/run.py plan ../my-experiment/campaign.json --pretty
```

### Step 6: Launch the Flow

For long-running GPU campaigns, launch the controller as a **detached background process on the GPU host** so it survives shell disconnects or interactive agent session timeouts:

```bash
mkdir -p ../my-experiment/logs
setsid nohup python3 harness/run.py run ../my-experiment/campaign.json \
  --run-dir ../my-experiment/runs/r1 \
  > ../my-experiment/logs/controller.log 2>&1 < /dev/null &
```

> **Recommended practice: Detached Controller + Outer Supervisor Agent (especially for first-time bring-up)**
>
> - **What the pipeline fixes on its own:** Stage coding agents (`discover`, `baseline`, `capture`, `integrate`, `round`) and kernel agents (`block.*`, `layer`) autonomously debug and repair intra-stage code, capture, and kernel errors across `budget.attempts`, alongside automatic dirty-exit rollback and transient API retries.
> - **What the controller cannot fix on its own:** Host/infrastructure failures (full disk, external GPU contention, stopped GPU daemon or proxy, missing container packages), typos in external configs (`campaign.json`, `accept-site.json`), deterministic `e2e` server-startup failures, or a stage exhausting all configured attempts.
> - **How to operate:**
>   1. **First bring-up on a new model, serving stack, or machine:** Have an **outer supervisor coding agent** launch the detached controller (`setsid nohup ...` — never tie `run.py`'s lifetime to the interactive session) and periodically monitor `progress`, `controller.log`, and failed `jobs/<id>/attempt-*/` logs. When an outer error occurs, the supervisor agent can patch the external config/scripts and recover via `extend --live`, `reset --with-dependents`, or `resume`.
>   2. **Routine repeat runs after configs & images are proven stable:** Launching directly from the CLI (`setsid nohup ...`) is usually sufficient, as the built-in stage agents and retries handle normal tuning iterations.

---

## 4. Live Monitoring and Day-2 Operations

Open a second terminal at any time while a campaign is running:

```bash
# Live refreshing terminal flow dashboard (Ctrl-C to exit)
python3 harness/run.py watch ../my-experiment/runs/r1 --interval 5

# One-shot formatted snapshot (text or Markdown with Mermaid DAG)
python3 harness/run.py progress ../my-experiment/runs/r1
python3 harness/run.py progress ../my-experiment/runs/r1 --format markdown

# Machine-readable JSON report
python3 harness/run.py status ../my-experiment/runs/r1
```

### Operational Controls (every action is audited to `migrations.json`)

| Goal | Command |
|---|---|
| Extend wall/stage budget **without stopping** a live run | `python3 harness/run.py extend <run> --wall-seconds 172800 --live` |
| Gracefully wrap up and score a running cell right now | `python3 harness/run.py finish <run> <job-id>` |
| Resume after interruption or fixing a failed stage | `python3 harness/run.py resume <run> [--retry-failed]` |
| Adopt an already-validated attempt without rerunning | `python3 harness/run.py adopt <run> <job-id> attempt-1` |
| Reset a stage (and downstream dependents) cleanly | `python3 harness/run.py reset <run> <job-id> --with-dependents` |
| Request clean stop & container/process cleanup | `python3 harness/run.py stop <run>` |

---

## 5. Troubleshooting Checklist

- **Check disk space before long runs**: Each stage clones an isolated git snapshot of `model.repo` and `optimizer.repo`; keep at least 20–50 GiB free on the partition hosting `runs/` and container storage.
- **Negative control failed to catch a bug**: Never widen tolerances to force a task to pass. Fix `reference.py` calibration against recorded engine outputs first, then tighten tolerances until 100% of injected faults fail with `INCORRECT_NUMERICAL`.
- **Offline eval containers (`--network none`)**: Pre-bake compiled kernels into your eval image or mount your host serving runtime read-only into evaluation containers.
- **Multi-GPU whole-layer tasks**: Declare `"gpus": N` in the task definition so the evaluator launches all `N` ranks over your collective backend and verifies every rank.
