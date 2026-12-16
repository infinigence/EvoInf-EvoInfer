<p align="center">
  <img src="assets/EvoInfer.svg" alt="EvoInf · EvoInfer" width="460">
</p>

<h1 align="center">EvoInfer</h1>

<p align="center">
  <strong>Version: v0.0.1</strong> · <a href="LICENSE">Apache-2.0 License</a>
</p>

> 中文版：[README.zh.md](README.zh.md)

**EvoInfer** is an open-source **reference harness** for automating end-to-end optimization of LLM inference engines, together with its verified optimization [**Achievement**](achievement/README.md).

> **Note on the Reference Harness**: The EvoInfer harness (`harness/`) in this repository is provided as a **reference implementation** illustrating an end-to-end automated optimization workflow (profiling, workload capture, block/layer kernel tuning, plugin integration, and A/B acceptance). You can run it directly or adapt its stages, contracts, and optimizer adapters to your own serving engines, models, hardware, and agents.

---

## Achievement (`achievement/`)

[`achievement/`](achievement/README.md) contains the verified end-to-end optimization **Achievement** produced by EvoInfer. It packages **agent-tuned forward passes** for large language models as drop-in plugins for **vLLM** and **SGLang**—replacing stock decoding kernels with fused operators while leaving the serving engine's source code unchanged.

Measured on NVIDIA GPUs against stock SGLang 0.5.23 on the same hardware and flags (2026-12-07 / 08; no measurable accuracy loss against stock—see each plugin's README for per-batch tables, long-context latency, GPQA-Diamond accuracy, and memory details):

| Plugin | Engine | Concurrency | Model | Parallel | Speculative Decoding | Details |
|---|---|---|---|---|---|---|
| **NV-GLM-5.3-TP8** | SGLang | single | GLM-5.3-NVFP4 | TP8 (batch 1) | NextN (MTP) k = 3 / 4 | [`nv_glm53_tp8`](achievement/models/sglang/nv_glm53_tp8/README.md) |
| **NV-GLM-5.3-DP4TP4** | SGLang | multi | GLM-5.3-NVFP4 | DP4 TP4, DP attention (bs 1–32/rank) | EAGLE 5 / 1 / 6 | [`nv_glm53_dp4tp4`](achievement/models/sglang/nv_glm53_dp4tp4/README.md) |
| **NV-Kimi-K3-TP8DCP8EP8** | SGLang | multi | Kimi-K3 | TP8 + DCP8 + EP8 (bs 20–40) | DSPARK, block 7 | [`nv_kimik3_tp8dcp8ep8`](achievement/models/sglang/nv_kimik3_tp8dcp8ep8/README.md) |

### Standalone Installation & Usage (No Harness Required)

`achievement/` is a completely self-contained Python package with its own `pyproject.toml`, launch scripts, docs, and tests, and can be installed and used independently of the EvoInfer harness:

```bash
# Install into the SGLang environment from the repo root (or `cd achievement && python3 -m pip install --no-deps --no-build-isolation -e .`)
python3 -m pip install --no-deps --no-build-isolation -e ./achievement
# (If the SGLang venv has no pip module, use uv instead:)
# uv pip install --python "$(which python3)" --no-deps --no-build-isolation -e ./achievement

# Or install directly from the GitHub subdirectory without running the harness:
# python3 -m pip install --no-deps "git+https://github.com/jinminxi104/EvoInf-EvoInfer.git#subdirectory=achievement"

# Launch the server (example: NV-GLM-5.3-TP8)
cd achievement
MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
ROUTE=ours \
PORT=30000 \
scripts/nv_glm53_tp8/launch.sh \
  --served-model-name glm-5.3-nvfp4 \
  --reasoning-parser glm45
```

For all plugins, PD decode nodes, container scripts, tests, and benchmark drivers, see [`achievement/README.md`](achievement/README.md) and [`achievement/docs/RUNNING.md`](achievement/docs/RUNNING.md).

---

## Reference Harness: EvoInfer

As a reference orchestration framework, the EvoInfer controller profiles a running service to find bottlenecks, records workloads for replay, and assigns kernel and decoder layer tuning to an external agent. It then integrates the best candidates and runs end-to-end A/B tests to verify performance and output quality. Model weights, site paths, and experiment configurations stay outside this repository.

```text
discover → baseline → capture → block.* (attn / moe / ...) → layer → integrate → round → e2e
```

- **Prepare your serving-engine plugin (or editable serving-engine checkout) beforehand**: The flow does **not** create a serving-engine plugin from scratch. Before a real GPU run, prepare a local Git repo (`model.repo`) that your serving engine loads—either an out-of-tree serving plugin (see [`achievement/`](achievement/README.md) as a reference) or an editable checkout/fork of your serving engine. `discover` inspects it, `capture` adapts capture hooks against the live engine, and `integrate` vendors winning kernels into it behind default-OFF switches.
- **Plug in your own kernel-optimization agent (defaults to [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel))**: This reference harness owns the flow, frozen task/precision contracts, mandatory `block.* → layer` seed inheritance, and controller-owned interleaved A/B acceptance. For `block.*` and `layer` kernel-tuning cells, `staged` defaults to the built-in `hiker` adapter (`e2e_harness.hiker` for [EvoInf-EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel)), while also supporting `generic` or custom `plugin:` optimizers (a zero-GPU mock EvoKernel is included for quick testing).
- **Start with a coding agent (strongly recommended)**: When onboarding a new model, serving engine, or hardware setup, **let a coding agent drive the initial setup and first launch** (bootstrapping a minimal serving plugin if needed, filling external config files, running `run.py check`, adapting capture hooks to the local serving-engine version, and running `run.py preflight`). This avoids most hand-crafted flow, schema, and glue-code errors up front.

### Quick Start (Reference Harness)

#### 1. Try the Complete Flow in 5 Seconds (Zero GPUs, Mock EvoKernel)

```bash
bash examples/quickstart-mock-hiker/run_example.sh
```

#### 2. Run on Real GPUs (External Workspace Outside This Repo)

```bash
# 1. Generate an external experiment workspace outside EvoInfer
python3 harness/run.py scaffold ../my-experiment --workflow staged

# 2. Fill in ../my-experiment/campaign.json, accept-site.json, scripts/run_agent.sh
#    (recommended: have your coding agent configure and validate these for your serving stack)
python3 harness/run.py check ../my-experiment/campaign.json

# 3. Preview the planned DAG and launch
python3 harness/run.py plan ../my-experiment/campaign.json --pretty
python3 harness/run.py run ../my-experiment/campaign.json --run-dir ../my-experiment/runs/r1

# 4. Monitor live progress (or inspect <run-dir>/report.md)
python3 harness/run.py watch ../my-experiment/runs/r1
```

#### 3. Run Unit Tests & Open-Source Boundary Check

```bash
PYTHONPATH=harness python3 -m unittest discover -s tests -q
```

---

## Documentation & Links

| Topic | Link |
|---|---|
| **Achievement** (standalone installable serving plugins & benchmarks) | [achievement/README.md](achievement/README.md) · [中文](achievement/README.zh-CN.md) |
| Step-by-step runbook (mock quickstart, Docker, real GPUs, ops commands) | [HOW_TO_RUN.md](HOW_TO_RUN.md) |
| External configuration reference, four-layer design & snapshot isolation | [docs/CONFIGURATION.md](docs/CONFIGURATION.md) |
| Full docs index (protocol, extensions, acceptance & quality specs) | [docs/README.md](docs/README.md) |
| Zero-GPU mock EvoKernel walkthrough & example configs | [examples/README.md](examples/README.md) · [examples/quickstart-mock-hiker/README.md](examples/quickstart-mock-hiker/README.md) |
| Generic bilingual methodology skills | [skills/README.md](skills/README.md) |
| Docker quickstart & production container templates | [docker/README.md](docker/README.md) |
| Optional upstream optimizer patches (e.g. [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) multi-GPU & non-root) | [patches/README.md](patches/README.md) |
| Default kernel optimizer (EvoKernel) | [EvoInf-EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) |
| Unit tests & CI site-specificity guard | [tests/README.md](tests/README.md) |

---

## License

This project is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) for details.
