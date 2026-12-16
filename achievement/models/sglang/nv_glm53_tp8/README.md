# NV-GLM-5.3-TP8

English | [中文](README.zh-CN.md)

The NVIDIA SM103 SGLang plugin for **GLM-5.3-NVFP4 at TP8 with single concurrency** (batch 1): NextN (MTP) speculative
decoding with k = 3 / 4, every decode round one CUDA graph, up to a 1M context. The code is the Python package
`nv_glm53_tp8` (this directory). All plugins: [README.md](../../../README.md).

## Performance (SM103)

> **Note**: This plugin's fused kernels and optimizations are built **exclusively for NVIDIA SM103**.

Measured on 8x NVIDIA SM103 GPUs with SGLang 0.5.23 (mixed node, overlap scheduler on, every decode forward in a CUDA
graph), against stock 0.5.23 with the same flags, 2026-12-07 / 08:

| | stock | NV-GLM-5.3-TP8 | |
|---|---:|---:|---:|
| AgentX 20 min, conc 1, k = 3, accept 2.99 (simulated): ms / round | 7.83 | **5.11** | **1.532x** (382 -> 586 tok/s/user) |
| single prompt 1k / 10k, k = 4: ms / round | 8.00 / 7.96 | **5.00 / 5.26** | 1.599x / 1.513x |
| single prompt 100k, k = 4 (128k server): ms / round | 8.28 | **5.56** | 1.489x |
| single prompt 1M, k = 4 (1M server): ms / round | 9.25 | **5.53** | **1.673x** |
| GPQA-Diamond (128k, effort max, T 1.0 / top_p 0.95, 1 round) | 90.91 % (180/198) | 93.43 % (185/198) | +2.53 |
| KV pool (tokens) / free after graph capture (128k) | 4,010,688 / 20.73 GiB | 4,010,688 / 11.98 GiB | KV pool = stock (~6.5 GB duplicated, budget 10 GB) |

**Long context** (single prompts, greedy, k = 4, 512 output tokens, radix cache off; 100k on the default 128k server,
1M on `MML=1048576 --max-total-tokens 3670016` with `attn_full_1m` and the rank-sliced indexer plan):

| server | prompt | stock ms / round | ours ms / round | speed-up | time to first token, stock / ours |
|---|---|---:|---:|---:|---|
| 128k | 1k | 7.98 | 5.05 | 1.58x | 50 / 49 ms |
| 128k | 100k | 8.28 | 5.55-5.58 | 1.49x | 4.0-4.3 / 4.0-5.3 s |
| 1M | 1k | 8.03 | 5.07 | 1.58x | 49 / 49 ms |
| 1M | 100k | 8.28 | 5.58 | 1.49x | 4.1 / 4.3 s |
| 1M | **1M** | **9.25** | **5.53** | **1.67x** | 140.2 / 142.5 s |

Our decode is flat in the context (5.05 ms / round at 1k, 5.53 at 1M) while stock's grows (7.98 -> 9.25), so the gap
widens with the context. Prefill is SGLang's on both sides (~140 s TTFT at 1M either way). With no operator bound, the
route reproduces stock token for token (256 / 256 ids at conc 1); the +2.53 GPQA delta (5/198 questions in 1 round;
92.42 % in 2026-11) is within single-round spread. On 0.5.19 the 1k cell was 5.16 vs 8.19 ms (1.59x): our time is
unchanged, stock got faster.

## Supported hardware & SGLang

**NVIDIA SM103** (8 GPUs, TP8) and **SGLang 0.5.23** only. `compat.py` (`RESIDUAL_STREAM`) holds the version-dependent
choice; everything else is a feature test.

## Launch

```bash
# SGLang 0.5.23, about 5 minutes to start
MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
ROUTE=ours \
K=4 \
PREFIX_CACHE=aa-segment \
PORT=30000 \
scripts/nv_glm53_tp8/launch.sh \
  --reasoning-parser glm45 \
  --served-model-name glm-5.3-nvfp4

# stock SGLang, the same flags
MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
ROUTE=stock \
K=4 \
PORT=30000 \
scripts/nv_glm53_tp8/launch.sh
```

Install the `achievement/` package once (`python3 -m pip install --no-deps --no-build-isolation -e ./achievement`) so SGLang can discover the `nv_glm53_tp8` entry point.
The launcher sets `SGLANG_EXTERNAL_MODEL_PACKAGE=nv_glm53_tp8.model` and `SGLANG_PLUGINS=nv_glm53_tp8`. The operators require the flags it passes: `--tp 8`, `--kv-cache-dtype fp8_e4m3
--dsa-prefill-backend trtllm --dsa-decode-backend trtllm`, `--max-running-requests 1 --cuda-graph-bs-decode 1`,
`--disable-shared-experts-fusion`, NextN with `--speculative-eagle-topk 1`, page 64. A 1M context: `MML=1048576` and
`--max-total-tokens 3670016`. More: [docs/RUNNING.md](../../../docs/RUNNING.md).

## Layout

| path | what |
|---|---|
| `plugin.py` | the `sglang.srt.plugins` entry point: profile marks, then `model/forward/hooks.install` |
| `config.py`, `compat.py` | the checkpoint's TP8 shapes (asserted at load); the version-dependent choice |
| `model/glm_dsa.py` | `GlmMoeDsaForCausalLM` / `GlmMoeDsaForCausalLMNextN` over SGLang's, by name: HF config check, pool registry, the route built at `prepare_before_cuda_graph_capture`; a forward the route declines falls through to SGLang's |
| `model/forward/loop.py` | `TargetRoute` (our verify layer loop, M = 1..9) and `DraftRoute` (`mtp_draft` / `mtp_chain`) |
| `model/forward/route.py` | which forwards are the route's, the capacity limit, the short / long (past 128k) indexer plan |
| `model/forward/spec_round.py` | the whole EAGLE round as one CUDA graph (`GLM53_FUSED_ROUND`) |
| `model/forward/hooks.py` | the graph gate, the long-plan graph capture; installs `mem/hooks.py` first |
| `model/forward/paged/` | a multi-request paged route (`GLM53_KV_ROUTE=paged`), not part of the served configuration |
| `ops/` | the operator adapters (`attn.py`, `attn_1m.py`, `idx_layer.py`, `layer.py`, `draft.py`, `draft_topk.py`, `moe.py`, `ffn.py`), `weights.py` (SGLang module -> operator tensors), `registry.py` (`FusedPolicy`, the `GLM53_FUSED*` switches, the plans) |
| `ops/fused/nvfp4/` | the vendored operator trees, read-only |
| `ops/debug/check/` | diagnostics (below) |
| `mem/layout.py` | the KV slot layout: token p at slot `BASE + p` (`BASE = 64`), the operators' cache reach |
| `mem/identity_allocator.py` | `IdentityAllocator`: SGLang's paged allocator replaced so slot = position |
| `mem/segment_cache.py` | `SegmentCache`: prefix caching through a device ring (`--radix-cache-backend aa-segment`) |
| `mem/hooks.py` | registers the two above into SGLang |
| `mem/memfix.py`, `mem/pools.py` | the operators' duplicate weight copies shared or dropped; the device KV pools |

## Operators

| operator | replaces | layers |
|---|---|---|
| `idx_layer` | an indexed MoE layer's whole iteration (indexer attention, both seams, the MoE) | 18 (6..74) |
| `noidx_layer` | a shared layer's whole iteration, ending with the next layer's input seam | 56 |
| `attn_full` / `attn_full_1m` | a full-indexer layer's `self_attn`, up to 128k / past 128k (rank-sliced indexer) | 21 |
| `attn_noidx` | a shared layer's `self_attn` | 57 |
| `moe_nvfp4`, `ffn_fp8` | `DeepseekV2MoE` (3..77), `DeepseekV2MLP` (0..2) | 75, 3 |
| `mtp_draft`, `mtp_chain` | the NextN forward of the draft extend / a draft decode step | 78 |

## Switches

| env | default | what |
|---|---|---|
| `GLM53_FUSED` | 1 | 0 keeps the model classes but runs SGLang's forward everywhere |
| `GLM53_FUSED_<OP>` (`ATTN_FULL`, `ATTN_FULL_1M`, `ATTN_NOIDX`, `MOE`, `FFN`, `NOIDX_LAYER`, `IDX_LAYER`, `DRAFT`, `DRAFT_CHAIN`, `ROUND`) | 1 | one operator / the one-graph round off |
| `GLM53_MEMFIX` | 1 | share / drop the operators' duplicate weight copies |
| `PREFIX_CACHE` (launcher) | unset | `aa-segment` = `SegmentCache`; unset = no prefix cache |

## Diagnostics

All off by default.

| switch / command | what |
|---|---|
| `GLM53_ROUTE_CHECK=1` | every operator logs its first call: the quick proof that the operators are live |
| `GLM53_CHECK_ATTN=<file.jsonl>` | eager servers: every fused attention call compared with SGLang's own attention |
| `GLM53_CHECK_DRAFT=<file.jsonl>` | eager: the draft's long-context top-k selection checked |
| `GLM53_IDX_LAYER_CHECK=1` | eager: `idx_layer`'s first calls compared with the per-block operators plus SGLang's layer |
| `GLM53_PROFILE_MARKS=1` | profiler ranges around every graph runner and the round's parts (torch profiler, nsys) |
| `GLM53_STACK_DUMP=<s>` | every thread's Python stack into the log every s seconds: where a hung process blocks |
| `python3 -m nv_glm53_tp8.ops.debug.check.moe` / `.ffn` | one GPU: `moe_nvfp4` / `ffn_fp8` against SGLang's path and an fp32 reference on the real weights |

Shared plugin pattern: [docs/ARCHITECTURE.md](../../../docs/ARCHITECTURE.md). Tests: `tests/nv_glm53_tp8/`.
