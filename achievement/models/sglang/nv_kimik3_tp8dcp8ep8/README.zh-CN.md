# NV-Kimi-K3-TP8DCP8EP8

[English](README.md) | 中文

面向 **NVIDIA SM103** 的 **Kimi-K3 TP8 + DCP8 + EP8 多并发**（20-40 个请求）SGLang 插件，跑在 8 张 NVIDIA SM103 GPU 上，使用
DSPARK 投机解码（block 7，每个请求 8 行 verify），可以作为 PD decode 节点运行，也可以跑在混合节点上。代码是 Python 包
`nv_kimik3_tp8dcp8ep8`（即本目录）。所有插件见 [README.zh-CN.md](../../../README.zh-CN.md)。

## 性能（SM103 结果）

> **说明**：本插件的融合算子与优化**仅针对 NVIDIA SM103** 架构。

在 8 张 NVIDIA SM103 GPU 上测得，SGLang 0.5.23（overlap 调度器开启，所有 decode forward 在 CUDA graph 中执行），对比相同参数
的原生 0.5.23，2026-12-07 测量。
速度按 PD decode 节点 + fake KV（`--disaggregation-mode decode --disaggregation-transfer-backend fake`）测，AgentX 负载
（并发 64，模拟接受长度 2.28），按运行 batch 统计 ms / 步（取 DSPARK 自己的 CUDA event 计时）：

| bs | 21-24 | 25-28 | 29-32 | 33-36 | 37-40 | 全部 |
|---|---:|---:|---:|---:|---:|---:|
| 原生 | 59.63 | 65.49 | 67.49 | 71.25 | 71.55 | 69.25 |
| NV-Kimi-K3-TP8DCP8EP8 | **40.07** | **41.30** | **42.78** | **48.54** | **48.30** | **45.89** |
| 加速比 | 1.49x | 1.59x | 1.58x | 1.47x | 1.48x | **1.51x** |
| tok/s | 1278 | 1496 | 1637 | 1616 | 1834 | 1661 |

| | 原生 | NV-Kimi-K3-TP8DCP8EP8 | |
|---|---|---|---|
| GPQA-Diamond，MAX_BS 40，并发 40，3 轮（93.9 / 94.9 / 94.9） | 93.43 %（555/594） | 94.61 %（562/594） | +1.18 |
| greedy，并发 1，16 道题，T 0 | 9101 个 token | 9101 个 token | 16 / 16 文本完全相同 |
| KV 池（token），两种节点 | 877,376 | 877,376 | = |
| graph 捕获后剩余显存，PD decode 节点 / 混合节点 | 27.39 / 27.70 GiB | 23.44 / 24.06 GiB | 重复权重 0.62 GB（157 GB 专家原地重排） |

在混合节点上，bs 40 的 decode 基准为 60.78 -> 49.29 ms / 步（**1.23x**），其中融合后的 DSPARK draft 轮是 1.63 ms，原生是
3.10 ms。同样算子下 0.5.23 比 0.5.19 慢 3.8 %，nsys 显示 verify graph 逐 kernel 完全一致，差值来自 0.5.23 调度器的固定每步
开销。

## 支持的硬件与 SGLang

仅支持 **NVIDIA SM103**（8 卡 TP8 + DCP8 + EP8）与 **SGLang 0.5.23**。`ops/dsl_compat.py` 处理它的 cutlass-dsl 4.8（抢先接管
MLA 树的 carveout hook，这样 vendored 的树不用改）。

## 启动

```bash
# SGLang 0.5.23，启动约需 7 分钟
MODEL_PATH=/path/to/Kimi-K3 \
DRAFT_MODEL_PATH=/path/to/Kimi-K3-DSpark \
ROUTE=ours \
MAX_BS=40 \
PORT=30000 \
scripts/nv_kimik3_tp8dcp8ep8/launch.sh

# fake-PD decode 节点
MODEL_PATH=/path/to/Kimi-K3 \
DRAFT_MODEL_PATH=/path/to/Kimi-K3-DSpark \
ROUTE=ours \
GRAMMAR_ARG= \
scripts/nv_kimik3_tp8dcp8ep8/launch.sh \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend fake
```

`ROUTE=stock` 用相同参数启动原生 SGLang。启动脚本会设置
`SGLANG_EXTERNAL_MODEL_PACKAGE=nv_kimik3_tp8dcp8ep8.model`、`SGLANG_PLUGINS=nv_kimik3_tp8dcp8ep8` 和
`SGLANG_RAGGED_VERIFY_MODE=static`（DCP + DSPARK 必需）。它传入的参数：`--tp-size 8 --dcp-size 8 --ep-size 8`、fp8 KV、
page 64、`--speculative-algorithm DSPARK --speculative-dspark-block-size 7`、`--enable-linear-replayssm-spec`、
`--max-running-requests MAX_BS --cuda-graph-max-bs-decode MAX_BS`，以及 KDA 状态池（`--max-mamba-cache-size`、
`--mamba-max-states-per-path 2`）。PD decode 节点不要开 grammar backend（`GRAMMAR_ARG=`）。greedy 检查请传 temperature 0。
更多见 [docs/RUNNING.zh-CN.md](../../../docs/RUNNING.zh-CN.md)。

## 代码结构

| 路径 | 内容 |
|---|---|
| `plugin.py`、`config.py`、`compat.py` | entry point；形状和层角色（加载时与 HF config 比对）；SGLang 一侧的接口适配 |
| `model/kimi_k3.py` | 按名字覆盖 SGLang 的 `KimiK3ForConditionalGeneration` 和 `DSparkDraftModel` |
| `model/forward/route.py` | `TargetRoute`：把 SGLang 的 forward 展开成自己的循环，接管所有 target forward（含多模态的 prefill、decode、DSPARK verify、idle） |
| `ops/adapters.py` | 按角色的适配层和 `K3Layer`（绑定整层算子） |
| `ops/dspark.py` | draft graph 上的 `k3dspark` 轮次算子 |
| `ops/dsl_compat.py` | MLA 算子目录在 cutlass-dsl 4.8 下 `generate_func_op` 改为实例方法的兼容层 |
| `ops/registry.py` | 角色、算子表、`K3_FUSED*` / `K3_OP_*` 开关 |
| `ops/fused/` | vendor 进来的算子目录 `k3dcpep/`、`k3layer/`、`k3dspark/`，只读 |
| `ops/debug/capture.py` | 诊断工具（见下文） |
| `mem/inplace.py` | 在 SGLang 自己的存储里原地重排专家的 tile / block 布局和 KDA 的 front 行，逐比特检查；SGLang 自己跑这些层的 forward 时还原原布局 |

## 算子

| 角色 | 算子 | 位置 |
|---|---|---|
| `layer` | `k3layer`（kda 和 mla 两套） | 85 个不写入的 MoE 层，整层 |
| `mla`、`kda`、`moe`、`mlp` | `k3dcpep_mla` / `_kda` / `_moe` / `_mlp` | 第 0 层和 block 写入层 |
| draft 轮 | `k3dspark` | DSPARK 的 draft forward + 折叠的 proposal，bs 20..44 |

所有算子只服务不小于 `K3_MIN_BS` 的已捕获 verify 宽度；更小的宽度走 SGLang 的模块。

## 开关

| 环境变量 | 默认 | 作用 |
|---|---|---|
| `K3_FUSED`、`K3_FUSED_<ROLE>`、`K3_OP_<ROLE>` | 开 | 整条路线 / 某个角色 / 选用哪个算子 |
| `K3_MIN_BS` | 20（`K3_WLAYOUT` 生效时为 1） | 算子接管的最小 verify 宽度 |
| `K3_WLAYOUT` | `auto` | 在 SGLang 自己的存储里原地重排专家权重，只在 PD decode 节点上 |
| `K3_FRONT_INPLACE` | 开 | KDA 层的 front 行直接从 SGLang 的张量原地读取 |
| `K3_DSPARK_OP`、`K3_DSPARK_MIN_BS` | 开、20 | draft 轮次算子 |

## 诊断工具

全部默认关闭。

| 开关 | 位置 | 作用 |
|---|---|---|
| `K3_ROUTE_CHECK=1` | `model/forward/route.py` | 每个已绑定的算子第一次被调用时打印 "<op> fired" |
| `K3_CAPTURE_DIR=<目录>`（另有 `K3_CAPTURE_BS`、`_SKIP`、`_ROUNDS`、`_ALL_RANKS`） | `ops/debug/capture.py` | eager 模式下，录下指定 batch 的一次 verify forward（各 rank 的 MLA、KDA、MoE 输入、输出和状态），给内核调优任务用 |
| `K3_STACK_DUMP=<秒>` | `plugin.py` | 每隔 N 秒把所有线程的 Python 栈打到日志里 |

通用插件模式见 [docs/ARCHITECTURE.zh-CN.md](../../../docs/ARCHITECTURE.zh-CN.md)。测试：`tests/nv_kimik3_tp8dcp8ep8/`。
