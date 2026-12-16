# NV-GLM-5.3-DP4TP4

English | [中文](README.zh-CN.md)

The NVIDIA SM103 SGLang plugin for **GLM-5.3-NVFP4 at DP4 TP4 (DP attention) with multi concurrency**: 1-32 requests
per DP rank, up to 128 per server on 4x NVIDIA SM103 GPUs, EAGLE (NextN) speculative decoding with 5 steps / topk 1 /
6 draft tokens. This is the production decode node's layout, run as a PD decode node or on a mixed node. The code is
the Python package `nv_glm53_dp4tp4` (this directory). All plugins: [README.md](../../../README.md).

## Performance (SM103)

> **Note**: This plugin's fused kernels and optimizations are built **exclusively for NVIDIA SM103**.

Measured on 4x NVIDIA SM103 GPUs with SGLang 0.5.23 (overlap scheduler on, every decode forward in a CUDA graph),
against stock 0.5.23 with the same flags, 2026-12-07. Speed as a
PD decode node with fake KV (`--disaggregation-mode decode --disaggregation-transfer-backend fake`), under AgentX
(conc 128, simulated accept 2.72), ms / step per running batch of one DP rank (the 4-rank server runs 4x these requests):

| bs / rank | 1-4 | 5-8 | 9-12 | 13-16 | 17-20 | 21-24 | 25-28 | 29-32 | all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 39.96 | 39.94 | 41.54 | 44.49 | 47.35 | 51.36 | 57.22 | 57.06 | 41.88 |
| NV-GLM-5.3-DP4TP4 | **23.19** | **26.00** | **29.42** | **31.57** | **33.34** | **35.76** | **37.41** | **40.41** | **26.19** |
| speed-up | 1.72x | 1.54x | 1.41x | 1.41x | 1.42x | 1.44x | 1.53x | 1.41x | **1.60x** |
| tok/s per rank | 297 | 677 | 958 | 1242 | 1472 | 1710 | 1900 | 2052 | |

| | stock | NV-GLM-5.3-DP4TP4 | |
|---|---|---|---|
| GPQA-Diamond, MAX_BS 32 / rank, conc 128, 3 rounds (91.4 / 92.4 / 91.4) | 91.58 % (544/594) | 91.75 % (545/594) | +0.17 |
| GPQA-Diamond, real 1P1D PD, 1 round | 92.42 % (183/198) | 91.41 % (181/198) | -1.01 |
| KV pool (tokens) / free after capture, PD decode node | 2,019,904 / 22.88 GiB | 2,030,400 / 20.61 GiB | **+0.5 %** KV (~0.23 GB duplicated) |
| KV pool (tokens) / free after capture, mixed node | 2,019,968 / 26.88 GiB | 2,009,792 / 25.18 GiB | -0.5 % KV (0 duplicated) |

Both GPQA gaps are smaller than GPQA's own run-to-run spread; with no operator bound, the route reproduces stock token
for token (greedy: 16 / 16 texts at conc 1). A real 1-prefill-1-decode pair over RDMA runs 42.39 -> 30.23 ms / step
(**1.40x**, prefill-bound at bs 1-8 per rank under AgentX).

## Supported hardware & SGLang

**NVIDIA SM103** (4 GPUs, DP4 TP4) and **SGLang 0.5.23** only (including real PD disaggregation). `model/forward/route.py`
was re-derived from 0.5.23's `deepseek_v2.py` and imports 0.5.23's `layer_boundary`.

## Launch

```bash
# SGLang 0.5.23, about 7 minutes to start
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
ROUTE=ours \
MAX_BS=32 \
OVERLAP_ARG= \
PORT=30000 \
scripts/nv_glm53_dp4tp4/launch.sh

# fake-PD decode node
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
GLM53_FAKEPD_FILL_INDEX=1 \
ROUTE=ours \
OVERLAP_ARG= \
GRAMMAR_ARG= \
scripts/nv_glm53_dp4tp4/launch.sh \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend fake
```

`ROUTE=stock` gives stock SGLang with the same flags.
The launcher sets `SGLANG_EXTERNAL_MODEL_PACKAGE=nv_glm53_dp4tp4.model` and `SGLANG_PLUGINS=none` (this plugin needs no
entry point). Its flags: `--tp-size 4 --dp-size 4 --enable-dp-attention --moe-dense-tp-size 1 --enable-dp-lm-head`,
`--dsa-prefill-backend flashmla_kv --dsa-decode-backend flashmla_kv`, fp8 KV, page 64, `--cuda-graph-max-bs-decode
MAX_BS`, EAGLE 5 / 1 / 6. The operators serve graph widths 1..32 per rank: keep `MAX_BS` <= 32. A PD decode node runs
without a grammar backend (`GRAMMAR_ARG=`). More: [docs/RUNNING.md](../../../docs/RUNNING.md).

## Layout

| path | what |
|---|---|
| `plugin.py`, `config.py` | the entry point (unused by the launchers); the shapes, layer roles and the DP4 TP4 layout, asserted at load |
| `model/glm_dsa.py` | `GlmMoeDsaForCausalLM` / `GlmMoeDsaForCausalLMNextN` over SGLang's, by name |
| `model/forward/route.py` | `TargetRoute`: every target forward as SGLang's `DeepseekV2ForCausalLM` forward written out; `DraftRoute`: the NextN operator slots |
| `ops/adapters.py` | the operators' tensor contracts at DP4 TP4; the attention batch built once per forward |
| `ops/draft.py`, `ops/draft_sync.py` | the NextN draft operators in the draft graphs; a rank without a seed replays with a zero seed |
| `ops/registry.py` | the roles, the operator table, the `GLM53_FUSED*` / `GLM53_OP_*` switches |
| `ops/fused/nvfp4/` | the vendored operator trees, read-only |
| `ops/debug/` | diagnostics (below) |
| `mem/fixmem.py`, `mem/untile.py` | fixmem: SGLang's attention weights released and refilled per layer on demand; the weight layouts and their restores |
| `mem/blk13.py` | the MoE's W13 re-laid in blocks, in place in SGLang's tensor, on a PD decode node |
| `mem/draft_fixmem.py` | the draft's one copy of each weight: both draft operators share it, SGLang's NextN copies released |

## Operators

| role | operator | where |
|---|---|---|
| `layer_idx` | `dp4_layer_idx_v2` | 18 full-indexer MoE layers, whole layer incl. the MoE's all-gather / reduce-scatter |
| `layer_noidx` | `dp4_layer_noidx_v2` | 57 shared MoE layers, whole layer |
| `attn_idx`, `ffn` | `dp4_attn_idx_fm`, `dp4_ffn` | dense layers 0..2 |
| `mtp_extend`, `mtp_chain` | `dp4_mtp_extend`, `dp4_mtp_chain` | the draft extend, each draft decode step |

## Switches

| env | default | what |
|---|---|---|
| `GLM53_FUSED`, `GLM53_FUSED_<ROLE>`, `GLM53_OP_<ROLE>` | on | the route / one role / which operator |
| `GLM53_WEIGHT_LAYOUT` | `auto` | `relayout` on a PD decode node, `native` elsewhere |
| `GLM53_FIXMEM`, `GLM53_DRAFT_FIXMEM` | on | release SGLang's attention / NextN weights the operators replace (keep on: off costs ~10 GiB per GPU) |
| `GLM53_LAYER_BLK13` | `auto` | blocked W13 in place, PD decode node only |
| `GLM53_KS_2CTA` | 0 | the idx layer's K-split o_proj on the 1-CTA kernel (the 2-CTA variant deadlocked) |

## Diagnostics

All off by default; the modules are in `ops/debug/`.

| switch | module | what |
|---|---|---|
| `GLM53_ROUTE_CHECK=1` | `ops/__init__.py` | every bound operator logs its first call |
| `GLM53_CAPTURE_DIR=<dir>` (and `_ATTN`, `_LAYER`, `_MLP`, `_KV`, `_DRAFT`, `_RANKS`) | `capture.py` | records one verify forward of a chosen batch width while serving (inputs, outputs, KV, weights of DP rank 0): the kernel tuning tasks' workloads |
| `GLM53_COMM_TRACE=<dir>` | `comm.py` | every collective SGLang issues: op, group, shape, backend, caller, forward mode, count, per rank |
| `GLM53_HANG_TRACE=<dir>` | `hangtrace.py` | each rank's graph-or-eager decision per step, plus device counters around every layer (counted in graph replays too): where a DP-rank hang stops |
| `GLM53_VERIFY_TIMER=<n>` | `vtimer.py` | every target verify timed with CUDA events, a mean / median / p10 / p90 line per batch width every n verifies |
| `GLM53_FAKEPD_FILL_INDEX=1` | `fakefill.py` | fake-PD benchmarks only: fills the index keys a fake transfer leaves at zero, so the operators' top-k sees a real score spread |
| `GLM53_STACK_DUMP=<s>` | `plugin.py` | every thread's Python stack into the log every s seconds; it lives in the entry point, so launch with `SGLANG_PLUGINS=nv_glm53_dp4tp4` (the launchers use `none`) |

Shared plugin pattern: [docs/ARCHITECTURE.md](../../../docs/ARCHITECTURE.md). Tests: `tests/nv_glm53_dp4tp4/`.
