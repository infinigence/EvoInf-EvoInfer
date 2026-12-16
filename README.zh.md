<p align="center">
  <img src="assets/EvoInfer.svg" alt="EvoInf · EvoInfer" width="460">
</p>

<h1 align="center">EvoInfer</h1>

<p align="center">
  <strong>版本：v0.0.1</strong> · <a href="LICENSE">Apache-2.0 协议</a>
</p>

> English version: [README.md](README.md)

**EvoInfer** 是一套面向大语言模型推理引擎的开源端到端自动优化**参考工作流（Reference Harness）**，同时在本仓库中收录了其产出的已验证优化成果（[**Achievement**](achievement/README.zh-CN.md)）。

> **关于参考 Harness 的说明**：本仓库中的 EvoInfer Harness（`harness/`）作为一套**参考实现**提供，展示端到端自动推理优化的编排范式（瓶颈定位、负载录制、算子与整层调优、插件集成与 A/B 验收）。你可以直接使用，也可以结合自身的推理引擎、模型、硬件平台与优化 Agent 进行定制改造。

---

## Achievement（`achievement/`）

[`achievement/`](achievement/README.zh-CN.md) 是通过 EvoInfer 工作流产出的端到端优化成果（**Achievement**），收录由 Agent 调优的大语言模型前向推理实现，以即插即用的插件形式接入 **vLLM** 和 **SGLang**——在解码阶段用融合算子替换引擎自带 kernel，无需修改推理引擎源码。

在 NVIDIA GPU 上，与相同硬件、相同参数的原生 SGLang 0.5.23 对比（2026-12-07 / 08 测量，相对原生无明显精度损失；按 batch 大小拆分的表、长上下文、GPQA-Diamond 精度与显存细节见各插件 README）：

| 插件 | 推理引擎 | 并发 | 模型 | 并行方式 | 投机解码 | 详情 |
|---|---|---|---|---|---|---|
| **NV-GLM-5.3-TP8** | SGLang | 单并发 | GLM-5.3-NVFP4 | TP8（batch 1） | NextN（MTP）k = 3 / 4 | [`nv_glm53_tp8`](achievement/models/sglang/nv_glm53_tp8/README.zh-CN.md) |
| **NV-GLM-5.3-DP4TP4** | SGLang | 多并发 | GLM-5.3-NVFP4 | DP4 TP4，DP attention（每 rank bs 1–32） | EAGLE 5 / 1 / 6 | [`nv_glm53_dp4tp4`](achievement/models/sglang/nv_glm53_dp4tp4/README.zh-CN.md) |
| **NV-Kimi-K3-TP8DCP8EP8** | SGLang | 多并发 | Kimi-K3 | TP8 + DCP8 + EP8（bs 20–40） | DSPARK，block 7 | [`nv_kimik3_tp8dcp8ep8`](achievement/models/sglang/nv_kimik3_tp8dcp8ep8/README.zh-CN.md) |

### 独立安装与使用（无需依赖外层 Harness）

`achievement/` 是一个完全独立的 Python 包，包含独立的 `pyproject.toml`、启动脚本、文档与测试，可直接单独安装使用：

```bash
# 从仓库根目录安装进 SGLang 环境（也可先 cd achievement 再执行 pip install --no-deps --no-build-isolation -e .）
python3 -m pip install --no-deps --no-build-isolation -e ./achievement
# （如果 SGLang 的 venv 未安装 pip，改用 uv：）
# uv pip install --python "$(which python3)" --no-deps --no-build-isolation -e ./achievement

# 或直接从 GitHub 子目录安装：
# python3 -m pip install --no-deps "git+https://github.com/jinminxi104/EvoInf-EvoInfer.git#subdirectory=achievement"

# 启动服务（以 NV-GLM-5.3-TP8 为例）
cd achievement
MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
ROUTE=ours \
PORT=30000 \
scripts/nv_glm53_tp8/launch.sh \
  --served-model-name glm-5.3-nvfp4 \
  --reasoning-parser glm45
```

其余插件、PD decode 节点、容器脚本、测试与基准驱动说明，详见 [`achievement/README.zh-CN.md`](achievement/README.zh-CN.md) 与 [`achievement/docs/RUNNING.zh-CN.md`](achievement/docs/RUNNING.zh-CN.md)。

---

## 参考 Harness：EvoInfer

作为一套参考编排框架，EvoInfer 控制器在运行中的推理服务上定位瓶颈，录制可回放的负载，并调度外部 Agent 优化算子和解码层；随后将优胜方案集成到引擎中，通过端到端 A/B 测试验证性能收益和输出质量。模型权重、宿主机路径和实验配置均保存在本仓库之外。

```text
discover → baseline → capture → block.* (attn / moe / ...) → layer → integrate → round → e2e
```

- **需事先准备推理引擎插件仓（或可编辑的推理引擎源码仓）**：本流程默认**不会从零新建推理引擎插件**。启动真实 GPU 调优前，需先准备好一个可被你当前推理服务加载的本地 Git 仓库（配置到 `model.repo`）——可以是外置的推理引擎插件仓（可参考本仓库内的 [`achievement/`](achievement/README.zh-CN.md)），也可以是可编辑的推理引擎源码分支；流程中的 `discover` 会分析该仓、`capture` 会对照实时引擎适配录制钩子、`integrate` 会把优胜算子按默认关闭开关合入该仓。
- **接入算子优化 Agent（默认使用 [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel)）**：本参考 Harness 负责流程调度、冻结任务/精度门控、强制 `block.* → layer` 种子继承与控制器主导的交错 A/B 验收；`block.*` 和 `layer` 阶段的核函数搜索在 `staged` 模式下默认接入内置的 `hiker` 适配器（`e2e_harness.hiker`，对应 [EvoInf-EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel)），同时支持切换 `generic` 或自定义 `plugin:` 优化器（零卡快速体验可用内置 Mock EvoKernel）。
- **强烈建议刚开始用 Coding Agent 协助启动**：首次接入新模型、新推理引擎或新硬件环境时，建议直接让 Coding Agent 协助完成前置插件骨架搭建（如尚无插件仓）、外部工作区配置、`run.py check` 校验、按本地引擎版本适配录制钩子及 `run.py preflight` 预检，可以大幅避免手工编写流程配置和胶水代码时的低级错误。

### 快速使用（参考 Harness）

#### 1. 5 秒零卡跑通全流程（内置 Mock EvoKernel）

```bash
bash examples/quickstart-mock-hiker/run_example.sh
```

#### 2. 启动真实 GPU 调优（配置位于本仓库外）

```bash
# 1. 在仓库外生成外部实验工作区
python3 harness/run.py scaffold ../my-experiment --workflow staged

# 2. 填写 ../my-experiment/campaign.json、accept-site.json、scripts/run_agent.sh
#    （建议用 Coding Agent 结合本地推理服务完成配置与校验）
python3 harness/run.py check ../my-experiment/campaign.json

# 3. 预览计划流水线并启动
python3 harness/run.py plan ../my-experiment/campaign.json --pretty
python3 harness/run.py run ../my-experiment/campaign.json --run-dir ../my-experiment/runs/r1

# 4. 实时查看进度（或打开 <run-dir>/report.md）
python3 harness/run.py watch ../my-experiment/runs/r1
```

#### 3. 运行单元测试与开源边界检查

```bash
PYTHONPATH=harness python3 -m unittest discover -s tests -q
```

---

## 详细文档索引

| 主题 | 文档链接 |
|---|---|
| **Achievement**（可独立安装的推理插件与实测结果） | [achievement/README.zh-CN.md](achievement/README.zh-CN.md)（[EN](achievement/README.md)） |
| 完整运行手册（Mock 体验、Docker、真机部署与运维命令） | [HOW_TO_RUN.zh.md](HOW_TO_RUN.zh.md)（[EN](HOW_TO_RUN.md)） |
| 外部配置字段手册、四层隔离设计与快照机制 | [docs/CONFIGURATION.zh.md](docs/CONFIGURATION.zh.md)（[EN](docs/CONFIGURATION.md)） |
| 文档中心总览（协议、扩展适配器、验收与质量规范） | [docs/README.zh.md](docs/README.zh.md)（[EN](docs/README.md)） |
| 零卡 Mock EvoKernel 演练与配置模板 | [examples/README.zh.md](examples/README.zh.md) · [examples/quickstart-mock-hiker/README.zh.md](examples/quickstart-mock-hiker/README.zh.md) |
| 通用双语方法 Skill 目录 | [skills/README.zh.md](skills/README.zh.md)（[EN](skills/README.md)） |
| Docker 快速体验与生产双镜像模板 | [docker/README.zh.md](docker/README.zh.md)（[EN](docker/README.md)） |
| 可选上游优化器补丁（如 [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) 多卡与非 root 支持） | [patches/README.zh.md](patches/README.zh.md)（[EN](patches/README.md)） |
| 默认算子优化器（EvoKernel） | [EvoInf-EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) |
| 单元测试与开源边界 CI 守卫 | [tests/README.zh.md](tests/README.zh.md)（[EN](tests/README.md)） |

---

## 开源协议（License）

本项目采用 **Apache License 2.0** 协议开源，详见 [LICENSE](LICENSE)。
