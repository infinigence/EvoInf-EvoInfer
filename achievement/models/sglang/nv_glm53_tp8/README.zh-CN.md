# NV-GLM-5.3-TP8

[English](README.md) | 中文

面向 **NVIDIA SM103** 的 **GLM-5.3-NVFP4 TP8 单并发**（batch 1）SGLang 插件：NextN（MTP）投机解码，k = 3 / 4，每个 decode
轮次作为一个 CUDA graph 执行，最长支持 1M 上下文。代码是 Python 包 `nv_glm53_tp8`（即本目录）。所有插件见
[README.zh-CN.md](../../../README.zh-CN.md)。

## 性能（SM103 结果）

> **说明**：本插件的融合算子与优化**仅针对 NVIDIA SM103** 架构。

在 8 张 NVIDIA SM103 GPU 上测得，SGLang 0.5.23（混合节点，overlap 调度器开启，所有 decode forward 在 CUDA graph 中执行），
对比相同参数的原生 0.5.23，2026-12-07 / 08 测量：

| | 原生 | NV-GLM-5.3-TP8 | |
|---|---:|---:|---:|
| AgentX 20 分钟，并发 1，k = 3，接受长度 2.99（模拟）：ms / 轮 | 7.83 | **5.11** | **1.532x**（382 -> 586 tok/s/用户） |
| 单条 prompt 1k / 10k，k = 4：ms / 轮 | 8.00 / 7.96 | **5.00 / 5.26** | 1.599x / 1.513x |
| 单条 prompt 100k，k = 4（128k 服务）：ms / 轮 | 8.28 | **5.56** | 1.489x |
| 单条 prompt 1M，k = 4（1M 服务）：ms / 轮 | 9.25 | **5.53** | **1.673x** |
| GPQA-Diamond（128k，effort max，T 1.0 / top_p 0.95，1 轮） | 90.91 %（180/198） | 93.43 %（185/198） | +2.53 |
| KV 池（token）/ graph 捕获后剩余显存（128k） | 4,010,688 / 20.73 GiB | 4,010,688 / 11.98 GiB | KV 池与原生相同（重复权重约 6.5 GB，预算 10 GB） |

**长上下文**（单条 prompt，greedy，k = 4，输出 512 token，关闭 radix cache；100k 跑在默认 128k 服务上，1M 跑在
`MML=1048576 --max-total-tokens 3670016` 上，超过 128k 由 `attn_full_1m` 与按 rank 切分的 indexer 方案接管）：

| 服务 | prompt | 原生 ms / 轮 | 本插件 ms / 轮 | 加速比 | 首 token 延迟，原生 / 本插件 |
|---|---|---:|---:|---:|---|
| 128k | 1k | 7.98 | 5.05 | 1.58x | 50 / 49 ms |
| 128k | 100k | 8.28 | 5.55-5.58 | 1.49x | 4.0-4.3 / 4.0-5.3 s |
| 1M | 1k | 8.03 | 5.07 | 1.58x | 49 / 49 ms |
| 1M | 100k | 8.28 | 5.58 | 1.49x | 4.1 / 4.3 s |
| 1M | **1M** | **9.25** | **5.53** | **1.67x** | 140.2 / 142.5 s |

本插件的 decode 耗时不随上下文变长（1k 时 5.05 ms / 轮，1M 时 5.53），原生则一路变慢（7.98 -> 9.25），上下文越长差距越大。
两边的 prefill 都是 SGLang 自己的（1M prompt 首 token 约 140 s）。不绑定算子时，并发 1 下逐 token 与原生完全一致
（256 / 256 id）；GPQA 单轮 +2.53（198 题中差 5 题，2026-11 为 92.42 %）属于单轮波动。0.5.19 上 1k 为 5.16 vs 8.19 ms
（1.59x）：本插件耗时不变，原生略有变快。

## 支持的硬件与 SGLang

仅支持 **NVIDIA SM103**（8 卡 TP8）与 **SGLang 0.5.23**。与版本相关的那一处选择在 `compat.py`（`RESIDUAL_STREAM`），其余都靠功能检测。

## 启动

```bash
# SGLang 0.5.23，启动约需 5 分钟
MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
ROUTE=ours \
K=4 \
PREFIX_CACHE=aa-segment \
PORT=30000 \
scripts/nv_glm53_tp8/launch.sh \
  --reasoning-parser glm45 \
  --served-model-name glm-5.3-nvfp4

# 原生 SGLang，参数完全相同
MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
ROUTE=stock \
K=4 \
PORT=30000 \
scripts/nv_glm53_tp8/launch.sh
```

先在 SGLang 环境中安装一次 `achievement/` 插件包（`python3 -m pip install --no-deps --no-build-isolation -e ./achievement`）以注册 `nv_glm53_tp8` entry point。启动脚本会设置
`SGLANG_EXTERNAL_MODEL_PACKAGE=nv_glm53_tp8.model` 和 `SGLANG_PLUGINS=nv_glm53_tp8`。算子依赖脚本传入的这些参数：`--tp 8`、`--kv-cache-dtype fp8_e4m3
--dsa-prefill-backend trtllm --dsa-decode-backend trtllm`、`--max-running-requests 1 --cuda-graph-bs-decode 1`、
`--disable-shared-experts-fusion`、`--speculative-eagle-topk 1` 的 NextN、page 64。1M 上下文：`MML=1048576` 加
`--max-total-tokens 3670016`。更多见 [docs/RUNNING.zh-CN.md](../../../docs/RUNNING.zh-CN.md)。

## 代码结构

| 路径 | 内容 |
|---|---|
| `plugin.py` | `sglang.srt.plugins` entry point：先打 profile 标记，再调用 `model/forward/hooks.install` |
| `config.py`、`compat.py` | 模型权重在 TP8 下的形状常量（加载时检查）；与版本相关的那一处选择 |
| `model/glm_dsa.py` | 按名字覆盖 SGLang 的 `GlmMoeDsaForCausalLM` / `GlmMoeDsaForCausalLMNextN`：HF config 检查、池注册、在 `prepare_before_cuda_graph_capture` 时构建路线；路线不接管的 forward 回退到 SGLang |
| `model/forward/loop.py` | `TargetRoute`（自己的 verify 逐层循环，M = 1..9）和 `DraftRoute`（`mtp_draft` / `mtp_chain`） |
| `model/forward/route.py` | 哪些 forward 由路线接管、容量上限、短 / 长（超过 128k）indexer 方案 |
| `model/forward/spec_round.py` | 整个 EAGLE 轮次作为一个 CUDA graph（`GLM53_FUSED_ROUND`） |
| `model/forward/hooks.py` | graph 门控、长方案的 graph 捕获；先安装 `mem/hooks.py` |
| `model/forward/paged/` | 多请求的 paged 路线（`GLM53_KV_ROUTE=paged`），不在服务配置中 |
| `ops/` | 算子适配层（`attn.py`、`attn_1m.py`、`idx_layer.py`、`layer.py`、`draft.py`、`draft_topk.py`、`moe.py`、`ffn.py`）、`weights.py`（SGLang 模块 -> 算子张量）、`registry.py`（`FusedPolicy`、`GLM53_FUSED*` 开关、方案） |
| `ops/fused/nvfp4/` | vendor 进来的算子目录，只读 |
| `ops/debug/check/` | 诊断工具（见下文） |
| `mem/layout.py` | KV slot 布局：第 p 个 token 在 slot `BASE + p`（`BASE = 64`），以及算子能覆盖的缓存范围 |
| `mem/identity_allocator.py` | `IdentityAllocator`：替换 SGLang 的 paged 分配器，使 slot = position |
| `mem/segment_cache.py` | `SegmentCache`：通过设备端环形缓冲区做前缀缓存（`--radix-cache-backend aa-segment`） |
| `mem/hooks.py` | 把上面两个注册进 SGLang |
| `mem/memfix.py`、`mem/pools.py` | 共享或丢弃算子的重复权重副本；设备端 KV 池 |

## 算子

| 算子 | 替换的内容 | 层 |
|---|---|---|
| `idx_layer` | 带 indexer 的 MoE 层的整层（indexer attention、两处接缝、MoE） | 18（6..74） |
| `noidx_layer` | 共享层的整层，结尾包含下一层的输入接缝 | 56 |
| `attn_full` / `attn_full_1m` | full-indexer 层的 `self_attn`，128k 以内 / 超过 128k（按 rank 切分的 indexer） | 21 |
| `attn_noidx` | 共享层的 `self_attn` | 57 |
| `moe_nvfp4`、`ffn_fp8` | `DeepseekV2MoE`（3..77）、`DeepseekV2MLP`（0..2） | 75、3 |
| `mtp_draft`、`mtp_chain` | draft extend / 单步 draft decode 的 NextN forward | 78 |

## 开关

| 环境变量 | 默认 | 作用 |
|---|---|---|
| `GLM53_FUSED` | 1 | 0 = 保留模型类，但所有地方走 SGLang 的 forward |
| `GLM53_FUSED_<OP>`（`ATTN_FULL`、`ATTN_FULL_1M`、`ATTN_NOIDX`、`MOE`、`FFN`、`NOIDX_LAYER`、`IDX_LAYER`、`DRAFT`、`DRAFT_CHAIN`、`ROUND`） | 1 | 关闭某个算子 / 单 graph 轮次 |
| `GLM53_MEMFIX` | 1 | 共享 / 丢弃算子的重复权重副本 |
| `PREFIX_CACHE`（启动脚本） | 不设置 | `aa-segment` = `SegmentCache`；不设置 = 不做前缀缓存 |

## 诊断工具

全部默认关闭。

| 开关 / 命令 | 作用 |
|---|---|
| `GLM53_ROUTE_CHECK=1` | 每个算子第一次被调用时打一行日志：最快确认算子确实生效的办法 |
| `GLM53_CHECK_ATTN=<file.jsonl>` | eager 模式下，每次融合 attention 调用都和 SGLang 自己的 attention 对比 |
| `GLM53_CHECK_DRAFT=<file.jsonl>` | eager 模式下，检查 draft 在长上下文时的 top-k 选择 |
| `GLM53_IDX_LAYER_CHECK=1` | eager 模式下，把 `idx_layer` 的前几次调用和"逐模块算子 + SGLang 层"对比 |
| `GLM53_PROFILE_MARKS=1` | 在每个 graph runner 和投机轮各段外加 profiler 标记（torch profiler、nsys） |
| `GLM53_STACK_DUMP=<秒>` | 每隔 N 秒把所有线程的 Python 栈打到日志里：查进程卡在哪里 |
| `python3 -m nv_glm53_tp8.ops.debug.check.moe` / `.ffn` | 单卡：在真实权重上把 `moe_nvfp4` / `ffn_fp8` 和 SGLang 的实现以及 fp32 参考对比 |

通用插件模式见 [docs/ARCHITECTURE.zh-CN.md](../../../docs/ARCHITECTURE.zh-CN.md)。测试：`tests/nv_glm53_tp8/`。
