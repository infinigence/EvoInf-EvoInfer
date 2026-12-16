# NV-Kimi-K3-TP8DCP8EP8

English | [中文](README.zh-CN.md)

The NVIDIA SM103 SGLang plugin for **Kimi-K3 at TP8 + DCP8 + EP8 with multi concurrency** (20-40 requests) on 8x NVIDIA
SM103 GPUs, with DSPARK speculative decoding (block 7, 8 verify rows per request), run as a PD decode node or on a
mixed node. The code is the Python package `nv_kimik3_tp8dcp8ep8` (this directory). All plugins:
[README.md](../../../README.md).

## Performance (SM103)

> **Note**: This plugin's fused kernels and optimizations are built **exclusively for NVIDIA SM103**.

Measured on 8x NVIDIA SM103 GPUs with SGLang 0.5.23 (overlap scheduler on, every decode forward in a CUDA graph),
against stock 0.5.23 with the same flags, 2026-12-07. Speed as a
PD decode node with fake KV (`--disaggregation-mode decode --disaggregation-transfer-backend fake`), under AgentX
(conc 64, simulated accept 2.28), ms / step per running batch (DSPARK's own CUDA-event times):

| bs | 21-24 | 25-28 | 29-32 | 33-36 | 37-40 | all |
|---|---:|---:|---:|---:|---:|---:|
| stock | 59.63 | 65.49 | 67.49 | 71.25 | 71.55 | 69.25 |
| NV-Kimi-K3-TP8DCP8EP8 | **40.07** | **41.30** | **42.78** | **48.54** | **48.30** | **45.89** |
| speed-up | 1.49x | 1.59x | 1.58x | 1.47x | 1.48x | **1.51x** |
| tok/s | 1278 | 1496 | 1637 | 1616 | 1834 | 1661 |

| | stock | NV-Kimi-K3-TP8DCP8EP8 | |
|---|---|---|---|
| GPQA-Diamond, MAX_BS 40, conc 40, 3 rounds (93.9 / 94.9 / 94.9) | 93.43 % (555/594) | 94.61 % (562/594) | +1.18 |
| greedy, conc 1, 16 questions, T 0 | 9101 tokens | 9101 tokens | text identical on 16 / 16 |
| KV pool (tokens), both node types | 877,376 | 877,376 | = |
| free after graph capture, PD decode node / mixed node | 27.39 / 27.70 GiB | 23.44 / 24.06 GiB | 0.62 GB duplicated (157 GB experts re-laid in place) |

On a mixed node, a bs 40 decode bench runs 60.78 -> 49.29 ms / step (**1.23x**), with the fused DSPARK draft round at
1.63 ms against stock's 3.10 ms. Compared with SGLang 0.5.19 using the same operators, 0.5.23 is 3.8 % slower due to a
fixed per-step scheduling cost in 0.5.23 (nsys shows identical verify graphs kernel for kernel).

## Supported hardware & SGLang

**NVIDIA SM103** (8 GPUs, TP8 + DCP8 + EP8) and **SGLang 0.5.23** only. `ops/dsl_compat.py` handles its cutlass-dsl 4.8
(it pre-empts the MLA trees' carveout hook, so the vendored trees stay untouched).

## Launch

```bash
# SGLang 0.5.23, about 7 minutes to start
MODEL_PATH=/path/to/Kimi-K3 \
DRAFT_MODEL_PATH=/path/to/Kimi-K3-DSpark \
ROUTE=ours \
MAX_BS=40 \
PORT=30000 \
scripts/nv_kimik3_tp8dcp8ep8/launch.sh

# fake-PD decode node
MODEL_PATH=/path/to/Kimi-K3 \
DRAFT_MODEL_PATH=/path/to/Kimi-K3-DSpark \
ROUTE=ours \
GRAMMAR_ARG= \
scripts/nv_kimik3_tp8dcp8ep8/launch.sh \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend fake
```

`ROUTE=stock` gives stock SGLang with the same flags. The launcher sets `SGLANG_EXTERNAL_MODEL_PACKAGE=nv_kimik3_tp8dcp8ep8.model`,
`SGLANG_PLUGINS=nv_kimik3_tp8dcp8ep8` and `SGLANG_RAGGED_VERIFY_MODE=static` (DCP + DSPARK needs it). Its flags:
`--tp-size 8 --dcp-size 8 --ep-size 8`, fp8 KV, page 64, `--speculative-algorithm DSPARK
--speculative-dspark-block-size 7`, `--enable-linear-replayssm-spec`, `--max-running-requests MAX_BS
--cuda-graph-max-bs-decode MAX_BS`, and the KDA state pool (`--max-mamba-cache-size`, `--mamba-max-states-per-path 2`).
A PD decode node runs without a grammar backend (`GRAMMAR_ARG=`). For greedy checks pass temperature 0. More:
[docs/RUNNING.md](../../../docs/RUNNING.md).

## Layout

| path | what |
|---|---|
| `plugin.py`, `config.py`, `compat.py` | the entry point; the shapes and layer roles (asserted against the HF config at load); the SGLang-side contracts |
| `model/kimi_k3.py` | `KimiK3ForConditionalGeneration` and `DSparkDraftModel` over SGLang's, by name |
| `model/forward/route.py` | `TargetRoute`: every target forward (prefill incl. multimodal, decode, DSPARK verify, idle) as SGLang's forward written out |
| `ops/adapters.py` | the role adapters and `K3Layer` (binds the whole-layer trees) |
| `ops/dspark.py` | the `k3dspark` round operator on the draft graph |
| `ops/dsl_compat.py` | cutlass-dsl 4.8's instance-method `generate_func_op` shim for the MLA trees |
| `ops/registry.py` | the roles, the operator table, the `K3_FUSED*` / `K3_OP_*` switches |
| `ops/fused/` | the vendored trees `k3dcpep/`, `k3layer/`, `k3dspark/`, read-only |
| `ops/debug/capture.py` | diagnostics (below) |
| `mem/inplace.py` | the experts' tile / block layouts and the KDA front rows re-laid in SGLang's own storage, checked bit for bit, with SGLang's own forwards of a re-laid layer given the original back |

## Operators

| role | operator | where |
|---|---|---|
| `layer` | `k3layer` (kda and mla trees) | the 85 non-write MoE layers, whole layer |
| `mla`, `kda`, `moe`, `mlp` | `k3dcpep_mla` / `_kda` / `_moe` / `_mlp` | layer 0 and the block-write layers |
| draft round | `k3dspark` | the DSPARK draft forward + folded proposal, bs 20..44 |

All serve the verify widths of the captured graphs at or above `K3_MIN_BS`; below it SGLang's modules run.

## Switches

| env | default | what |
|---|---|---|
| `K3_FUSED`, `K3_FUSED_<ROLE>`, `K3_OP_<ROLE>` | on | the route / one role / which operator |
| `K3_MIN_BS` | 20 (1 where `K3_WLAYOUT` is on) | the smallest verify width the operators take |
| `K3_WLAYOUT` | `auto` | the experts re-laid in SGLang's own storage, on a PD decode node only |
| `K3_FRONT_INPLACE` | on | the KDA layers' front rows read in place from SGLang's tensor |
| `K3_DSPARK_OP`, `K3_DSPARK_MIN_BS` | on, 20 | the draft round operator |

## Diagnostics

All off by default.

| switch | where | what |
|---|---|---|
| `K3_ROUTE_CHECK=1` | `model/forward/route.py` | each bound operator logs "<op> fired" on its first call |
| `K3_CAPTURE_DIR=<dir>` (and `K3_CAPTURE_BS`, `_SKIP`, `_ROUNDS`, `_ALL_RANKS`) | `ops/debug/capture.py` | eager servers: records one verify forward of a chosen batch (MLA, KDA, MoE inputs, outputs and states, per rank) for the kernel tuning tasks |
| `K3_STACK_DUMP=<s>` | `plugin.py` | every thread's Python stack into the log every s seconds |

Shared plugin pattern: [docs/ARCHITECTURE.md](../../../docs/ARCHITECTURE.md). Tests: `tests/nv_kimik3_tp8dcp8ep8/`.
