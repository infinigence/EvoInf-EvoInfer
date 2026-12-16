# EvoInfer · Achievement

[English](README.md) | 中文 · [返回 EvoInfer（参考 Harness）](../README.zh.md)

本目录收录由 [EvoInfer](../README.zh.md) 工作流产出的已验证优化成果（**Achievement**），打包**由 Agent 调优的大语言模型前向推理实现**，以即插即用的插件形式接入 **vLLM** 和 **SGLang**。
在解码阶段，插件用编程 Agent 调优的融合算子替换引擎自带的 kernel，无需修改引擎源码。本目录是一个独立的 Python 包，可脱离外层 Harness 单独安装与使用。

硬件方面目前包含 **NVIDIA** GPU 插件（`NV-*`），后续将持续适配更多其他芯片平台。插件位于 `models/<引擎>/<包名>/` 目录下，
按"`<芯片>-<模型>-<并行策略>`"命名（Python 包名使用下划线），每个插件是一个独立的 Python 包，各有自己的 README，说明其对应
的具体芯片架构、算子与实测结果。

## 插件列表

| 插件 | 硬件 | 推理引擎 | 并发 | 模型 | 并行方式 | batch | 投机解码 | 代码 |
|---|---|---|---|---|---|---|---|---|
| **NV-GLM-5.3-TP8** | NVIDIA | SGLang | 单并发 | GLM-5.3-NVFP4 | TP8 | 1 | NextN（MTP）k = 3 / 4 | [`models/sglang/nv_glm53_tp8/`](models/sglang/nv_glm53_tp8/README.zh-CN.md) |
| **NV-GLM-5.3-DP4TP4** | NVIDIA | SGLang | 多并发 | GLM-5.3-NVFP4 | DP4 TP4，DP attention | 每个 DP rank 1-32 | EAGLE 5 / 1 / 6 | [`models/sglang/nv_glm53_dp4tp4/`](models/sglang/nv_glm53_dp4tp4/README.zh-CN.md) |
| **NV-Kimi-K3-TP8DCP8EP8** | NVIDIA | SGLang | 多并发 | Kimi-K3 | TP8 + DCP8 + EP8 | 20-40 | DSPARK，block 7 | [`models/sglang/nv_kimik3_tp8dcp8ep8/`](models/sglang/nv_kimik3_tp8dcp8ep8/README.zh-CN.md) |

## 结果

> **说明**：当前所有 `NV-*` 插件**仅针对 NVIDIA SM103 架构进行优化**。

在 NVIDIA SM103 GPU 上，与相同硬件、相同参数的原生 SGLang 0.5.23 对比（2026-12-07 / 08 测量；详细数据见各插件
README）：

| 插件 | decode 加速比 | 测试条件 |
|---|---:|---|
| NV-GLM-5.3-TP8 | **1.53x**（7.83 -> 5.11 ms / 轮） | 混合节点，AgentX 并发 1；1M 上下文时 1.67x |
| NV-GLM-5.3-DP4TP4 | **1.60x**（41.88 -> 26.19 ms / 步） | PD decode 节点，fake KV，AgentX，每 rank bs 1-32 |
| NV-Kimi-K3-TP8DCP8EP8 | **1.51x**（69.25 -> 45.89 ms / 步） | PD decode 节点，fake KV，AgentX，bs 20-40 |

相对原生没有可测出的精度损失。按 batch 大小拆分的表、长上下文、GPQA 精度与显存细节见各插件 README 的“性能”章节。

## 支持的环境

- **推理引擎**：适配 vLLM 或 SGLang；当前的 NVIDIA 插件基于 **SGLang 0.5.23**（torch 2.14.1、flashinfer 0.7.2、cutlass-dsl
  4.8.0、Python 3.12）。
- **硬件平台**：目前支持 **NVIDIA** GPU（具体芯片架构与固定模型形状见各插件 README）；后续新增的其他芯片将使用各自对应的
  `<芯片>-*` 插件前缀。

## 快速开始

```bash
# 装进 SGLang 环境（注册插件入口点）
python3 -m pip install --no-deps --no-build-isolation -e .
# （如果 SGLang 的 venv 未安装 pip，改用 uv：）
# uv pip install --python "$(which python3)" --no-deps --no-build-isolation -e .

# 启动服务
MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
ROUTE=ours \
PORT=30000 \
scripts/nv_glm53_tp8/launch.sh \
  --served-model-name glm-5.3-nvfp4 \
  --reasoning-parser glm45

# 发送请求
curl -s http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "glm-5.3-nvfp4",
    "messages": [{"role": "user", "content": "你好"}],
    "max_tokens": 4096
  }'
```

`ROUTE=stock` 用完全相同的参数启动原生 SGLang。另外两个插件、PD decode 节点、NVIDIA 主机上的容器、测试和基准驱动脚本，见
[docs/RUNNING.zh-CN.md](docs/RUNNING.zh-CN.md)。

## 文档

| | English | 中文 |
|---|---|---|
| 运行：安装、请求、停服、容器、测试、重新测量 | [docs/RUNNING.md](docs/RUNNING.md) | [docs/RUNNING.zh-CN.md](docs/RUNNING.zh-CN.md) |
| 架构：通用插件模式（钩子、包布局、路线与显存纪律） | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | [docs/ARCHITECTURE.zh-CN.md](docs/ARCHITECTURE.zh-CN.md) |
| 每个插件：性能、启动、代码结构、算子、开关、诊断工具 | `models/sglang/nv_glm53_tp8/`、`nv_glm53_dp4tp4/`、`nv_kimik3_tp8dcp8ep8/` 的 `README.md` | 同一目录的 `README.zh-CN.md` |
| scripts、tests、tools：逐个文件说明 | `scripts/`、`tests/`、`tools/` 的 `README.md` | 同一目录的 `README.zh-CN.md` |
