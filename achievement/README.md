# EvoInfer · Achievement

English | [中文](README.zh-CN.md) · [Back to EvoInfer (Reference Harness)](../README.md)

This directory contains the verified **Achievement** produced by [EvoInfer](../README.md). It packages **agent-tuned forward passes** for large language models as drop-in plugins for **vLLM**
and **SGLang**. During decoding, each plugin replaces the engine's stock kernels with fused operators tuned by
coding agents. The engine's source code stays unchanged. This directory is a standalone Python package and can be installed and used independently of the outer harness.

Hardware support currently covers **NVIDIA** GPUs (`NV-*`), with additional accelerator platforms to follow. Plugins
live under `models/<engine>/<package>/` and are named `<hardware>-<model>-<parallel>` (with underscore Python package
names); each is a self-contained Python package with its own README detailing its target architecture, operators, and
benchmark results.

## Plugins

| plugin | hardware | engine | concurrency | model | parallel | batch | speculative decoding | code |
|---|---|---|---|---|---|---|---|---|
| **NV-GLM-5.3-TP8** | NVIDIA | SGLang | single | GLM-5.3-NVFP4 | TP8 | 1 | NextN (MTP) k = 3 / 4 | [`models/sglang/nv_glm53_tp8/`](models/sglang/nv_glm53_tp8/README.md) |
| **NV-GLM-5.3-DP4TP4** | NVIDIA | SGLang | multi | GLM-5.3-NVFP4 | DP4 TP4, DP attention | 1-32 per DP rank | EAGLE 5 / 1 / 6 | [`models/sglang/nv_glm53_dp4tp4/`](models/sglang/nv_glm53_dp4tp4/README.md) |
| **NV-Kimi-K3-TP8DCP8EP8** | NVIDIA | SGLang | multi | Kimi-K3 | TP8 + DCP8 + EP8 | 20-40 | DSPARK, block 7 | [`models/sglang/nv_kimik3_tp8dcp8ep8/`](models/sglang/nv_kimik3_tp8dcp8ep8/README.md) |

## Results

> **Note**: All current `NV-*` plugins are optimized **exclusively for NVIDIA SM103 GPUs**.

Measured on NVIDIA SM103 GPUs against stock SGLang 0.5.23 on the same hardware and flags (2026-12-07 / 08; see each
plugin's README for full details):

| plugin | decode speed-up | at |
|---|---:|---|
| NV-GLM-5.3-TP8 | **1.53x** (7.83 -> 5.11 ms / round) | mixed node, AgentX conc 1; 1.67x at a 1M context |
| NV-GLM-5.3-DP4TP4 | **1.60x** (41.88 -> 26.19 ms / step) | PD decode node, fake KV, AgentX, bs 1-32 / rank |
| NV-Kimi-K3-TP8DCP8EP8 | **1.51x** (69.25 -> 45.89 ms / step) | PD decode node, fake KV, AgentX, bs 20-40 |

No measurable accuracy loss against stock. For per-batch-size tables, long-context latency, GPQA-Diamond accuracy,
and memory details, see each plugin's README (`Performance`).

## Supported environments

- **Serving engines**: adapts vLLM or SGLang; the current NVIDIA plugins target **SGLang 0.5.23** (torch 2.14.1,
  flashinfer 0.7.2, cutlass-dsl 4.8.0, Python 3.12).
- **Hardware**: currently **NVIDIA** GPUs (see each plugin's README for the specific architecture and pinned model
  shapes); other chips will be added under their own `<hardware>-*` plugin prefixes.

## Quick start

```bash
# Install into the SGLang environment
python3 -m pip install --no-deps --no-build-isolation -e .
# (If the SGLang venv has no pip module, use uv instead:)
# uv pip install --python "$(which python3)" --no-deps --no-build-isolation -e .

# Launch the server
MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
ROUTE=ours \
PORT=30000 \
scripts/nv_glm53_tp8/launch.sh \
  --served-model-name glm-5.3-nvfp4 \
  --reasoning-parser glm45

# Send a request
curl -s http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "glm-5.3-nvfp4",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 4096
  }'
```

`ROUTE=stock` launches stock SGLang with the same flags. The other two plugins, PD decode nodes, the NVIDIA host's
containers, tests and the benchmark drivers: [docs/RUNNING.md](docs/RUNNING.md).

## Documentation

| | English | 中文 |
|---|---|---|
| running: install, query, containers, tests, measuring again | [docs/RUNNING.md](docs/RUNNING.md) | [docs/RUNNING.zh-CN.md](docs/RUNNING.zh-CN.md) |
| architecture: shared plugin pattern (hooks, layout, routes, memory discipline) | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | [docs/ARCHITECTURE.zh-CN.md](docs/ARCHITECTURE.zh-CN.md) |
| per plugin: performance, launch, layout, operators, switches, diagnostics | `models/sglang/nv_glm53_tp8/`, `nv_glm53_dp4tp4/`, `nv_kimik3_tp8dcp8ep8/` `README.md` | the same folders' `README.zh-CN.md` |
| scripts, tests, tools: every file | `scripts/`, `tests/`, `tools/` `README.md` | the same folders' `README.zh-CN.md` |
