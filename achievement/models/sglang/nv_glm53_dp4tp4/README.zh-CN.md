# NV-GLM-5.3-DP4TP4

[English](README.md) | 中文

面向 **NVIDIA SM103** 的 **GLM-5.3-NVFP4 DP4 TP4（DP attention）多并发** SGLang 插件：每个 DP rank 1-32 个请求，4 张 NVIDIA
SM103 GPU 上每个服务最多 128 个，EAGLE（NextN）投机解码，5 步 / topk 1 / 6 个 draft token。这是生产环境 decode 节点的布局，可以
作为 PD decode 节点运行，也可以跑在混合节点上。代码是 Python 包 `nv_glm53_dp4tp4`（即本目录）。所有插件见
[README.zh-CN.md](../../../README.zh-CN.md)。

## 性能（SM103 结果）

> **说明**：本插件的融合算子与优化**仅针对 NVIDIA SM103** 架构。

在 4 张 NVIDIA SM103 GPU 上测得，SGLang 0.5.23（overlap 调度器开启，所有 decode forward 在 CUDA graph 中执行），对比相同参数
的原生 0.5.23，2026-12-07 测量。
速度按 PD decode 节点 + fake KV（`--disaggregation-mode decode --disaggregation-transfer-backend fake`）测，AgentX 负载
（并发 128，模拟接受长度 2.72），按单个 DP rank 的运行 batch 统计 ms / 步（4 rank 服务总请求数为 4 倍）：

| 每 rank bs | 1-4 | 5-8 | 9-12 | 13-16 | 17-20 | 21-24 | 25-28 | 29-32 | 全部 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 原生 | 39.96 | 39.94 | 41.54 | 44.49 | 47.35 | 51.36 | 57.22 | 57.06 | 41.88 |
| NV-GLM-5.3-DP4TP4 | **23.19** | **26.00** | **29.42** | **31.57** | **33.34** | **35.76** | **37.41** | **40.41** | **26.19** |
| 加速比 | 1.72x | 1.54x | 1.41x | 1.41x | 1.42x | 1.44x | 1.53x | 1.41x | **1.60x** |
| 每 rank tok/s | 297 | 677 | 958 | 1242 | 1472 | 1710 | 1900 | 2052 | |

| | 原生 | NV-GLM-5.3-DP4TP4 | |
|---|---|---|---|
| GPQA-Diamond，每 rank MAX_BS 32，并发 128，3 轮（91.4 / 92.4 / 91.4） | 91.58 %（544/594） | 91.75 %（545/594） | +0.17 |
| GPQA-Diamond，真实 1P1D PD，1 轮 | 92.42 %（183/198） | 91.41 %（181/198） | -1.01 |
| KV 池（token）/ graph 捕获后剩余显存，PD decode 节点 | 2,019,904 / 22.88 GiB | 2,030,400 / 20.61 GiB | **+0.5 %** KV（重复权重约 0.23 GB） |
| KV 池（token）/ graph 捕获后剩余显存，混合节点 | 2,019,968 / 26.88 GiB | 2,009,792 / 25.18 GiB | -0.5 % KV（重复权重 0） |

两行 GPQA 的差值都小于 GPQA 自身的 run-to-run 波动；不绑定算子时，并发 1 下逐 token 与原生一致（greedy 16 / 16 文本相同）。
走 RDMA 的真实 1 prefill + 1 decode 为 42.39 -> 30.23 ms / 步（**1.40x**，AgentX 负载下瓶颈在 prefill，每 rank 只到 bs 1-8）。

## 支持的硬件与 SGLang

仅支持 **NVIDIA SM103**（4 卡 DP4 TP4）与 **SGLang 0.5.23**（含真实 PD 分离）。`model/forward/route.py` 按 0.5.23 的
`deepseek_v2.py` 重新推导，并 import 了 0.5.23 的 `layer_boundary`。

## 启动

```bash
# SGLang 0.5.23，启动约需 7 分钟
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
ROUTE=ours \
MAX_BS=32 \
OVERLAP_ARG= \
PORT=30000 \
scripts/nv_glm53_dp4tp4/launch.sh

# fake-PD decode 节点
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

`ROUTE=stock` 用相同参数启动原生 SGLang。启动脚本会设置
`SGLANG_EXTERNAL_MODEL_PACKAGE=nv_glm53_dp4tp4.model` 和 `SGLANG_PLUGINS=none`（本插件不需要 entry point）。它传入的参数：
`--tp-size 4 --dp-size 4 --enable-dp-attention --moe-dense-tp-size 1 --enable-dp-lm-head`、`--dsa-prefill-backend
flashmla_kv --dsa-decode-backend flashmla_kv`、fp8 KV、page 64、`--cuda-graph-max-bs-decode MAX_BS`、EAGLE 5 / 1 / 6。算子
支持每 rank 1..32 的 graph 宽度，所以 `MAX_BS` 不要超过 32。PD decode 节点不要开 grammar backend（`GRAMMAR_ARG=`）。更多见
[docs/RUNNING.zh-CN.md](../../../docs/RUNNING.zh-CN.md)。

## 代码结构

| 路径 | 内容 |
|---|---|
| `plugin.py`、`config.py` | entry point（启动脚本不使用）；形状、层角色和 DP4 TP4 布局，加载时检查 |
| `model/glm_dsa.py` | 按名字覆盖 SGLang 的 `GlmMoeDsaForCausalLM` / `GlmMoeDsaForCausalLMNextN` |
| `model/forward/route.py` | `TargetRoute`：把 SGLang 的 `DeepseekV2ForCausalLM` forward 展开成自己的循环，接管所有 target forward；`DraftRoute`：NextN 的算子槽位 |
| `ops/adapters.py` | DP4 TP4 下算子的张量约定；attention 的 batch 信息每个 forward 构建一次 |
| `ops/draft.py`、`ops/draft_sync.py` | draft graph 中的 NextN draft 算子；没有 seed 的 rank 用零 seed 回放 |
| `ops/registry.py` | 角色、算子表、`GLM53_FUSED*` / `GLM53_OP_*` 开关 |
| `ops/fused/nvfp4/` | vendor 进来的算子目录，只读 |
| `ops/debug/` | 诊断工具（见下文） |
| `mem/fixmem.py`、`mem/untile.py` | fixmem：释放 SGLang 的 attention 权重，需要时逐层填回；权重布局及其还原 |
| `mem/blk13.py` | PD decode 节点上，在 SGLang 的张量里原地把 MoE 的 W13 重排成块 |
| `mem/draft_fixmem.py` | draft 的每个权重只留一份：两个 draft 算子共享，SGLang 的 NextN 副本被释放 |

## 算子

| 角色 | 算子 | 位置 |
|---|---|---|
| `layer_idx` | `dp4_layer_idx_v2` | 18 个 full-indexer MoE 层，整层，含 MoE 的 all-gather / reduce-scatter |
| `layer_noidx` | `dp4_layer_noidx_v2` | 57 个共享 MoE 层，整层 |
| `attn_idx`、`ffn` | `dp4_attn_idx_fm`、`dp4_ffn` | dense 层 0..2 |
| `mtp_extend`、`mtp_chain` | `dp4_mtp_extend`、`dp4_mtp_chain` | draft extend、每一步 draft decode |

## 开关

| 环境变量 | 默认 | 作用 |
|---|---|---|
| `GLM53_FUSED`、`GLM53_FUSED_<ROLE>`、`GLM53_OP_<ROLE>` | 开 | 整条路线 / 某个角色 / 选用哪个算子 |
| `GLM53_WEIGHT_LAYOUT` | `auto` | PD decode 节点用 `relayout`，其他用 `native` |
| `GLM53_FIXMEM`、`GLM53_DRAFT_FIXMEM` | 开 | 释放被算子替代的 SGLang attention / NextN 权重（保持开启：关闭会每卡多占约 10 GiB） |
| `GLM53_LAYER_BLK13` | `auto` | 原地分块 W13，只在 PD decode 节点上 |
| `GLM53_KS_2CTA` | 0 | idx 层的 K-split o_proj 用 1-CTA kernel（2-CTA 版本会死锁） |

## 诊断工具

全部默认关闭；模块都在 `ops/debug/` 下。

| 开关 | 模块 | 作用 |
|---|---|---|
| `GLM53_ROUTE_CHECK=1` | `ops/__init__.py` | 每个已绑定的算子第一次被调用时打一行日志 |
| `GLM53_CAPTURE_DIR=<目录>`（另有 `_ATTN`、`_LAYER`、`_MLP`、`_KV`、`_DRAFT`、`_RANKS`） | `capture.py` | 服务运行中录下指定 batch 宽度的一次 verify forward（DP rank 0 的输入、输出、KV、权重）：内核调优任务的负载数据 |
| `GLM53_COMM_TRACE=<目录>` | `comm.py` | SGLang 发出的每一种集合通信：操作、通信组、形状、后端、调用位置、forward 模式、次数，按 rank 记录 |
| `GLM53_HANG_TRACE=<目录>` | `hangtrace.py` | 每个 rank 每一步"走 graph 还是 eager"的判断，加上每层前后的 GPU 计数器（graph 回放也计数）：定位 DP rank 卡在哪里 |
| `GLM53_VERIFY_TIMER=<n>` | `vtimer.py` | 用 CUDA event 给每次 target verify 计时，每 n 次按 batch 宽度打一行均值 / 中位数 / p10 / p90 |
| `GLM53_FAKEPD_FILL_INDEX=1` | `fakefill.py` | 只用于 fake-PD 测速：fake 传输下 index key 全为 0，它会填上随机值，让算子的 top-k 看到真实的分数分布 |
| `GLM53_STACK_DUMP=<秒>` | `plugin.py` | 每隔 N 秒把所有线程的 Python 栈打到日志里；它在 entry point 里，所以要用 `SGLANG_PLUGINS=nv_glm53_dp4tp4` 启动（启动脚本默认是 `none`） |

通用插件模式见 [docs/ARCHITECTURE.zh-CN.md](../../../docs/ARCHITECTURE.zh-CN.md)。测试：`tests/nv_glm53_dp4tp4/`。
