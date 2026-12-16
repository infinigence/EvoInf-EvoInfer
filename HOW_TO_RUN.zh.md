# `EvoInfer` 运行手册

> English version: [HOW_TO_RUN.md](HOW_TO_RUN.md)

按你的环境选择对应入口：

1. [**1 分钟零卡快速体验（Mock EvoKernel + 真实控制器）**](#1-1-分钟零卡快速体验mock-evokernel--真实控制器) — 笔记本或 CI 上手首选。
2. [**容器镜像（CPU 快速体验 vs 真实 GPU 评测）**](#2-容器镜像cpu-快速体验-vs-真实-gpu-评测) — 可复现无卡体验镜像与 CUDA+PyTorch 生产 GPU 评测镜像。
3. [**在真实 GPU 上运行（生产全流程）**](#3-在真实-gpu-上运行生产全流程) — 外部配置脚手架、优化器接线、冻结数据集构建、预检与启动。
4. [**实时监控与日常运维**](#4-实时监控与日常运维) — 查看进度、实时看板、不停机续期、采纳历史 attempt 与断点恢复。

---

## 环境要求

- Python **3.10+** 与 `git`（核心控制器零第三方运行期依赖）。
- **真实 GPU 生产调优的前置准备（零卡 Mock 体验不需要）**：
  1. **事先准备好的推理引擎插件仓或可编辑推理引擎源码仓（`model.repo`）**：本流程默认**不包含从零新建推理引擎插件的环节**；请提前准备一个能被你当前推理服务加载的本地 Git 仓库（外置插件仓或可编辑引擎分支，可参考 [Achievement](achievement/README.zh-CN.md)），供 `discover` 分析、`capture` 适配录制钩子，以及 `integrate` 将优胜算子按默认关闭开关合入。
  2. **[EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) 算子优化器（`optimizer.repo`，`staged` 模式默认优化器）**：`run.py scaffold --workflow staged` 默认生成 `optimizer.kind = "hiker"`，自动接好 `e2e_harness.hiker.cell`、`hiker_ledger` 与 `skills/hiker-e2e/`。请准备一份本地 [EvoInf-EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) 仓库（并按需打上 [patches/hiker/](patches/README.zh.md) 补丁以支持多卡整层评测、`HIKER_EXTRA_RO_MOUNTS` 和非 root 容器）。仍支持通过 `--optimizer-kind generic` 或 `plugin:` 切换其他优化器。
  3. **编码 Agent CLI（`scripts/run_agent.sh`）**：强烈建议在起步阶段就用 Coding Agent 协助搭建最小插件骨架（若尚无现成插件）、生成并校验外部配置，再驱动完整流水线，可显著减少流程胶水代码错误。
- 可选：以可编辑模式安装 CLI，之后可直接使用 `e2etool` 命令：
  ```bash
  pip install -e harness
  # 离线环境（已预装 setuptools>=61 时）：
  # pip install --no-build-isolation --no-deps -e harness
  ```
  （或者直接在仓库根目录执行 `python3 harness/run.py ...`。）

---

## 1. 1 分钟零卡快速体验（Mock EvoKernel + 真实控制器）

直接运行**真实控制器（`simulate=False`）**，包含完整严格契约校验、真实负对照注错、真实 Git 快照以及仓库自带的自包含 Mock EvoKernel 优化器（详见 [examples/quickstart-mock-hiker/README.zh.md](examples/quickstart-mock-hiker/README.zh.md)）：

```bash
bash examples/quickstart-mock-hiker/run_example.sh
```

约 5 秒内你将看到：
- 在仓库外 `/tmp/e2e-opt-quickstart` 自动创建独立外部工作区。
- `check` 校验 `campaign.json`、`agents/AGENTS.md.in` 与 `MockHikerOptimizer` 插件。
- `plan --pretty` 展示启动前的流水线依赖图。
- `run` 依次跑完所有阶段：
  `discover → baseline → capture → (block.attn | block.moe | block.ffn[SKIP]) → layer → integrate → round → e2e`。
- `progress` 输出最终进度看板（`9/9 active stages`，Winner `1.1900x`），同时在 `/tmp/e2e-opt-quickstart/runs/demo-run/report.md` 生成带 Mermaid 流程图的完整报告。

> 也可以运行内置的极简 CPU 模拟演练：
> ```bash
> python3 harness/run.py cpu-demo --run-dir /tmp/e2e-cpu-demo
> python3 harness/run.py progress /tmp/e2e-cpu-demo
> ```

---

## 2. 容器镜像（CPU 快速体验 vs 真实 GPU 评测）

完整镜像说明与 Docker Compose 用法见 [docker/README.zh.md](docker/README.zh.md)。

### A. 零 GPU 快速体验容器（纯 CPU）

```bash
docker build -f docker/Dockerfile.quickstart -t evoinf-evoinfer:quickstart .
mkdir -p /tmp/e2e-docker-out
docker run --rm -v /tmp/e2e-docker-out:/work evoinf-evoinfer:quickstart
```

运行完成后，在宿主机查看输出：
- `/tmp/e2e-docker-out/quickstart/runs/demo-run/report.md`
- `/tmp/e2e-docker-out/quickstart/runs/demo-run/winner.json`

### B. 真实 GPU 推理与评测容器（`Dockerfile.eval.example`）

默认基于官方 NVIDIA CUDA + PyTorch 镜像（`nvcr.io/nvidia/pytorch:24.10-py3`），也推荐直接叠在站点已有的 GPU 推理镜像之上：

```bash
# 叠在站点已有 GPU 推理镜像上（推荐）
docker build -f docker/Dockerfile.eval.example \
  --build-arg BASE_SERVING_IMAGE=<your-gpu-serving-image:tag> \
  -t e2e-opt-eval:local .

# 验证 GPU / CUDA 可见性（需宿主机已安装 NVIDIA Container Toolkit）
docker run --rm --gpus all --ipc host --shm-size 32g e2e-opt-eval:local \
  python3 -c "import torch; print('cuda:', torch.cuda.is_available(), 'devices:', torch.cuda.device_count())"
```

> **生产部署架构提示：** 真实 GPU 调优时，请**直接在 GPU 宿主机运行 `e2etool` 控制器**（宿主机可直接访问 `nvidia-smi`、宿主机卡锁与 Docker daemon），由控制器/优化器拉起基于 `e2e-opt-eval:local`（或站点推理镜像）的 GPU 服务与离线评测容器。

---

## 3. 在真实 GPU 上运行（生产全流程）

所有与站点、模型、硬件、Agent 相关的配置**必须放在本仓库之外**。

### 第 1 步：在 GPU 宿主机上生成外部实验工作区

```bash
# 默认 staged 工作流使用内置 EvoKernel 优化器适配器（optimizer.kind = "hiker"）
python3 harness/run.py scaffold ../my-experiment --workflow staged

# 可选：若不使用 EvoKernel，可改用通用回执模式（无 cell.driver）
# python3 harness/run.py scaffold ../my-experiment --workflow staged --optimizer-kind generic
```

生成一套字段互相严格对齐的外部目录：
```text
../my-experiment/
├── CONFIG_CHECKLIST.md   # 逐项配置检查清单
├── campaign.json         # 主流程配置（已默认接好 EvoKernel cell.driver 与 accept-site.json）
├── accept-site.json      # E2E ABBA 站点配置（全部 15 条矩阵用例与 campaign.json 一一对应）
├── judge.json            # 盲评语义质量裁判配置
├── agents/AGENTS.md.in   # 站点 Cell 运行规则模板
├── hiker/
│   ├── run.yaml.in       # EvoKernel Cell 运行模板（自动填充 {task}、{budget}、{gpus_list}）
│   └── secrets.env       # EvoKernel LLM 网关密钥模板（权限 0600）
├── scripts/
│   ├── run_agent.sh      # 编码 Agent CLI 包装脚本
│   └── run_judge.sh      # 语义质量裁判 CLI 包装脚本
├── perf/                 # 第 4 步生成（pool.jsonl + pool.lock.json）
├── quality/              # 第 4 步生成（cases.jsonl + cases.lock.json）
└── runs/                 # 运行期状态、证据与报告
```

### 第 2 步：准备 [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) 并启动 `hiker-gpud`（默认优化器）

仅当你显式选择了 `--optimizer-kind generic` 或其他外部优化器时可跳过本步。

1. **克隆 [EvoInf-EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) 并按需打上可选 EvoKernel 补丁**（推荐，用于多卡整层 `layer` 评测、只读共享宿主机运行环境以及非 root 容器，详见 [patches/README.zh.md](patches/README.zh.md)）：
   ```bash
   git clone https://github.com/infinigence/EvoInf-EvoKernel.git /path/to/EvoKernel
   git -C /path/to/EvoKernel checkout -b feat/evoinf-evoinfer
   git -C /path/to/EvoKernel apply /path/to/EvoInfer/patches/hiker/0001-multi-gpu-and-eval-env.patch
   git -C /path/to/EvoKernel apply /path/to/EvoInfer/patches/hiker/0002-non-root-container-user-and-snapshot-copytree.patch
   ```
2. **在 GPU 宿主机后台启动 `hiker-gpud` 守护进程**（与 `campaign.json -> cell.driver.env` 中的 `HIKER_GPU_SOCK_DIR`、`HIKER_EVAL_IMAGE`、`HIKER_BENCH_REPO` 保持一致）：
   ```bash
   mkdir -p ../my-experiment/logs /tmp/hiker-gpu
   setsid nohup env \
     PYTHONPATH=/path/to/EvoKernel/src \
     HIKER_GPU_SOCK_DIR=/tmp/hiker-gpu \
     HIKER_EVAL_IMAGE=<your-gpu-serving-image> \
     HIKER_BENCH_REPO=/path/to/your-model-weights \
     python3 -m hiker.gpu_runner.daemon \
       --gpus 0,1,2,3 \
       --socket-dir /tmp/hiker-gpu \
     > ../my-experiment/logs/hiker-gpud.log 2>&1 < /dev/null &
   ```
   > **提示：** 若评测容器需要只读复用宿主机 Python 虚拟环境或以非 root 身份运行，可额外设置 `HIKER_EXTRA_RO_MOUNTS`、`HIKER_EVAL_PATH_PREPEND`、`HIKER_EVAL_EXTRA_ENV` 与 `HIKER_CONTAINER_USER=$(id -u):$(id -g)`（见 [patches/README.zh.md](patches/README.zh.md)）。虽然 `e2e_harness.hiker.cell` 会在宿主机正式评测时自动发现并追加 `capture` 录制目录，但**建议在启动 `hiker-gpud` 时就将 `<experiment>/runs` 一并加入 `HIKER_EXTRA_RO_MOUNTS`**，确保 cell 内 agent 的 dev/eval 调用也能直接读取新录制的整层 seed 张量而无需重启守护进程。

### 第 3 步：填写外部配置项

对照 `../my-experiment/CONFIG_CHECKLIST.md` 与 [docs/CONFIGURATION.zh.md](docs/CONFIGURATION.zh.md) 逐项填写：

1. **`campaign.json`**：
   - `model.repo` 与 `model.weights`：本地推理插件/框架 Git 仓库路径（可参考 [Achievement](achievement/README.zh-CN.md)）+ 只读模型权重目录。
   - `optimizer.repo` 与 `cell.driver.env`：将 `optimizer.repo` 指向 `/path/to/EvoKernel`（[EvoInf-EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel)），并在 `cell.driver.env` 中替换 `<your-evokernel-agent-image>`、`<your-gpu-serving-image>` 与 `/path/to/your-model-weights`。
     - *（切换其他优化器）*：若不用 EvoKernel，可用 `--optimizer-kind generic` 生成无 `cell.driver` 的配置（由阶段 Agent 直接输出符合 `GenericOptimizer.validate()` 的 `authoritative_receipt.json`），或将 `optimizer.kind` 设为 `"plugin:/abs/path/plugin.py:Factory"`（最小插件范例见 `examples/quickstart-mock-hiker/mock_hiker/`）。
   - `gpu_pool`：物理卡号、合法拓扑分组 `groups` 及宿主机共享锁目录 `lock_dirs`。
   - `parallel`：部署并行布局（`name`、`world_size`、`tp`、`dp`、`ep`、`dcp`、`pp`、`rank_mapping`、`speculation`）。
   - `batch_sizes` 与 `lengths`：目标 batch 宽度以及按最长上下文缩放的 **>= 5 种批内 KV 长度分布**。
   - `budget` 与 `gates`：总时长与阶段超时、`serving_opt_enabled`（默认 `false`）、`min_speedup`、显存上限、`correctness_mode`。
2. **选择 Agent 与模型**（三类角色独立配置，完整 JSON 与脚本示例见 [docs/CONFIGURATION.zh.md](docs/CONFIGURATION.zh.md#如何选择-agent-与模型三类角色独立配置)）：
   | 角色 | 负责阶段 | 配置文件 | 如何指定 CLI 与模型 |
   |---|---|---|---|
   | **流程阶段 Coding Agent** | `discover`、`baseline`、`capture`、`integrate`、`round` | `campaign.json` + `scripts/run_agent.sh` | 在 `agent.argv` 接站点 CLI（推荐传 `{agent_model}` 与 `{request}`，脚本内读 `prompt_path`）；用 `agent.model_by_stage` 按阶段换模型（如 `{"default": "...", "capture": "..."}`）；用 `agent.stage_commands` 给单阶段换不同 CLI 工具。 |
   | **Cell 内算子搜索 Agent** | `block.*`、`layer`（EvoKernel Cell 内） | `hiker/run.yaml.in` + `hiker/secrets.env` | 设置 `flow.agent_defaults.driver`（`claude` / `codex` / `agy`）、`base_url` 与 `flow.agents[].model`；API Key 填入 `hiker/secrets.env`（保持权限 `0600`）。 |
   | **语义质量盲评裁判** | `e2e` 质量门控 | `judge.json` + `scripts/run_judge.sh` | 在 `judge.json` 固定裁判 `model`，并在 `scripts/run_judge.sh` 接入裁判模型 CLI。 |
3. **`accept-site.json`**：
   - 将 `<your-gpu-serving-image>`、`<serve-command>`、`/path/to/your-model-weights` 与 `my-model` 替换为站点真实 GPU 推理启动参数。

### 第 4 步：构建冻结的 E2E 数据集（`perf/` 与 `quality/`）

跑 `e2e` 验收前，先在 `../my-experiment/` 下生成两份带 SHA-256 锁的数据集：

```bash
# A. 按 accept-site.json 的 15 条矩阵自动计算数量并构建冻结 Prompt 池
PYTHONPATH=harness python3 -m e2e_harness.perf_pool build \
  --site ../my-experiment/accept-site.json \
  --corpus /path/to/your-text-corpus-dir-or-jsonl \
  --tokenizer /path/to/your-model-weights \
  --out-dir ../my-experiment/perf

# B. 构建冻结语义质量用例集（默认构建 48 题 GPQA-Diamond；
#    可附加一个或多个 --extra-jsonl <custom.jsonl> 加入自有测试集，详见 datasets/semantic-v1/README.zh.md）
PYTHONPATH=harness python3 datasets/semantic-v1/build_cases.py \
  --tokenizer /path/to/your-model-weights \
  --chat-template-kwargs '{}' \
  --gpqa-jsonl /path/to/gpqa_diamond_train.jsonl \
  --out ../my-experiment/quality
```

### 第 5 步：耗费 GPU 前先做双项预检与计划预览

```bash
# 1. 校验 campaign.json、Agent 命令可执行性与 AGENTS.md 模板占位符
python3 harness/run.py check ../my-experiment/campaign.json

# 2. 校验 accept-site.json、性能 Prompt 池、质量用例集与裁判可执行性
PYTHONPATH=harness python3 -m e2e_harness.accept \
  --site ../my-experiment/accept-site.json --lint

# 3. 可视化预览计划流水线
python3 harness/run.py plan ../my-experiment/campaign.json --pretty
```

### 第 6 步：启动端到端流水线

长跑 GPU 调优时，建议在 GPU 宿主机上将控制器以**独立后台守护进程**方式启动，避免终端断开或交互式会话超时把数小时的调优任务一并杀掉：

```bash
mkdir -p ../my-experiment/logs
setsid nohup python3 harness/run.py run ../my-experiment/campaign.json \
  --run-dir ../my-experiment/runs/r1 \
  > ../my-experiment/logs/controller.log 2>&1 < /dev/null &
```

> **运维推荐：后台独立跑控制器 + 外层监护 Agent（首次适配强烈推荐）**
>
> - **流水线内部能自动修复的错误**：`discover` / `baseline` / `capture` / `integrate` / `round` 本身由阶段 Coding Agent 执行，`block.*` / `layer` 由 KernelAgent 在 Cell 内迭代，遇到阶段内的代码、抓数、编译与数值报错会自动排查修复，并在 `budget.attempts` 内携带失败原因自动重试（同时具备脏退出回滚与瞬态网关重试）。
> - **控制器无法自修的错误**：宿主机/基础设施故障（磁盘满、外部进程占卡、守护进程或代理断开、镜像缺依赖）、外部配置写错（`campaign.json` / `accept-site.json`）、确定性 `e2e` 阶段起服失败，以及阶段耗尽全部重试仍未通过。
> - **推荐实践**：
>   1. **首次在新模型、新推理栈或新机器上冷启动**：推荐由一个**外层监护 Agent** 负责以 `setsid nohup` 独立启动控制器（切勿把 `run.py` 生命周期绑死在交互会话里），并定期巡检 `progress`、`controller.log` 与失败的 `jobs/<id>/attempt-*/` 日志；遇到外层故障时由监护 Agent 直接修配置/环境，再执行 `extend --live`、`reset --with-dependents` 或 `resume` 续跑。
>   2. **配置与镜像完全跑稳后的常规批跑**：直接命令行 `setsid nohup` 启动即可，流水线内部的阶段 Agent 与重试机制已能覆盖常规调优过程。

---

## 4. 实时监控与日常运维

运行期间随时打开另一个终端查看状态：

```bash
# 终端实时刷新看板（Ctrl-C 退出）
python3 harness/run.py watch ../my-experiment/runs/r1 --interval 5

# 单次格式化快照（终端文本或带 Mermaid 图的 Markdown）
python3 harness/run.py progress ../my-experiment/runs/r1
python3 harness/run.py progress ../my-experiment/runs/r1 --format markdown

# 机器可读 JSON 报告
python3 harness/run.py status ../my-experiment/runs/r1
```

### 常用运维命令（所有操作自动记入 `migrations.json`）

| 场景 | 命令 |
|---|---|
| **不停机**热延长总预算或阶段预算 | `python3 harness/run.py extend <run> --wall-seconds 172800 --live` |
| 触发运行中的 Cell 立刻收口并打分 | `python3 harness/run.py finish <run> <job-id>` |
| 中断或修复失败后断点恢复 | `python3 harness/run.py resume <run> [--retry-failed]` |
| 直接采纳已通过校验的历史 attempt（免重跑） | `python3 harness/run.py adopt <run> <job-id> attempt-1` |
| 干净重置指定阶段（联动下游） | `python3 harness/run.py reset <run> <job-id> --with-dependents` |
| 请求优雅停止并清理名下容器/进程 | `python3 harness/run.py stop <run>` |

---

## 5. 常见问题排查清单

- **长跑前预留充足磁盘空间**：每个阶段都会克隆隔离的 `model.repo` 与 `optimizer.repo` 快照；建议 `runs/` 与容器存储所在分区至少预留 20–50 GiB 可用空间。
- **负对照未拦住注入故障**：严禁靠放宽容差强行过关；应先修正 `reference.py` 与引擎实录输出的对齐校准，再收紧容差直至 100% 负对照触发 `INCORRECT_NUMERICAL`。
- **离线评测容器（`--network none`）**：提前在评测镜像中打好编译产物，或通过宿主机只读挂载共享推理运行环境。
- **多卡整层任务**：在任务定义中声明 `"gpus": N`，确保评测器按集合通信后端拉起全部 `N` 个 rank 并逐 rank 验精。
