# 外部配置指南

> English version: [CONFIGURATION.md](CONFIGURATION.md)

`EvoInfer` 是一条**通用优化流水线**。它刻意不包含任何模型名、权重路径、硬件型号、推理框架名或站点脚本。

所有与具体部署相关的配置都必须放在**本仓库之外**的外部实验目录中（例如 `../my-experiment/`）。

## 1. 一键生成外部配置工作区

在仓库外创建一个可直接编辑的外部实验目录：

```bash
python3 harness/run.py scaffold ../my-experiment --workflow staged
# 或极简自主循环模式：
python3 harness/run.py scaffold ../my-experiment --workflow autonomous
```

该命令会生成：

```text
../my-experiment/
├── CONFIG_CHECKLIST.md   # 逐项需要填写的字段清单
├── campaign.json         # 主流程配置（已默认接好 EvoKernel 与 accept-site.json）
├── accept-site.json      # 端到端服务启停、15 条对齐矩阵、显存采样与语义质量验收
├── judge.json            # 盲评语义质量裁判配置
├── agents/AGENTS.md.in   # Cell 运行规则模板（staged 模式）
├── hiker/                # 默认 EvoKernel Cell 模板（run.yaml.in 与 secrets.env）
├── scripts/
│   ├── run_agent.sh      # 编码 Agent CLI 包装脚本
│   └── run_judge.sh      # 盲评质量裁判 CLI 包装脚本
├── perf/                 # 冻结性能 Prompt 池（由 e2e_harness.perf_pool build 生成）
├── quality/              # 冻结语义质量用例（由 datasets/semantic-v1/build_cases.py 生成）
└── runs/                 # 运行期状态、证据与报告目录
```

> **边界约束与设计宗旨：** 所有站点路径、权重、凭据和运行产物都应留在 `EvoInfer` 仓库之外。`scaffold` 默认拒绝在仓库内创建目录。
>
> **跨仓库职责边界：**
> - `EvoInfer` 仅沉淀**通用编排引擎、双语方法 Skill 与跨模型可复用的回放/评测工具库**（`bench_core.py`、`replay_utils.py`、`bundle.py`）。
> - 外部 `model.repo` 负责**模型前向插件、路由适配器以及绑定特定引擎版本的录制钩子**（可参考 [Achievement](../achievement/README.zh-CN.md)；切换引擎或版本导致参数/接口变化时，`capture` agent 会在本阶段独立快照内对照目标引擎源码重写/适配录制钩子，绝不静默改写上游 `model.repo`）。
> - 外部 `optimizer.repo` 保持上游不动（任务仅注册在每次 run 的隔离快照中）。
> - 外部 `../my-experiment/` 存放站点配置（`campaign.json`、`accept-site.json`）、冻结数据集、Agent 包装脚本与 `runs/`。

---

## 2. 必填与选填配置项（`campaign.json`）

### A. 工作流模式

| 字段 | 是否必填 | 默认值 | 说明 |
|---|---|---|---|
| `workflow` | 否 | `"staged"` | `"staged"` 运行完整算子到整层 DAG（`discover → baseline → capture → block.* → layer → integrate → round → e2e`）；`"autonomous"` 运行极简循环（`baseline → optimize → e2e`）。 |

### B. 目标模型与推理代码

| 字段 | 是否必填 | 说明 |
|---|---|---|
| `model.repo` | **是** | **事先准备好**的本地推理引擎插件仓（可参考 [Achievement](../achievement/README.zh-CN.md)）或可编辑推理引擎源码分支的 Git 仓库路径。每个阶段都在该仓库的隔离快照上运行。 |
| `model.weights` | **是** | 只读模型权重目录路径。仅以只读方式挂载，绝不拷贝进 Cell。 |

> **前置条件说明：** `EvoInfer` 流程本身默认**不负责从零新建推理引擎插件**——启动 `run.py run` 前，`model.repo` 必须已经是一个可被推理服务加载的插件仓（可参考 [Achievement](../achievement/README.zh-CN.md)）或可编辑推理框架源码仓。如果还没有现成插件，建议先让 Coding Agent 搭好最小插件骨架（或直接将 `model.repo` 指向你的可编辑推理引擎源码仓）；之后的 `integrate` 阶段会自动把优胜算子按默认关闭开关合入该仓库。

### C. 硬件卡池与并行布局

| 字段 | 是否必填 | 说明 |
|---|---|---|
| `gpu_pool.ids` | **是** | 供本次调优使用的物理设备编号列表（如 `[0, 1, 2, 3]`）。 |
| `gpu_pool.groups` | 否 | 合法拓扑子集（如 `[[0,1,2,3], [0], [1], [2], [3]]`）。调度器宽任务优先，防止单卡任务饿死多卡阶段。 |
| `gpu_pool.lock_dirs` | 推荐 | 与同机其他 GPU 作业共享的宿主机文件锁目录。 |
| `parallel[]` | **是** | 一个或多个部署布局：`name`、`world_size`、`tp`、`dp`、`ep`、`dcp`、`pp`、`rank_mapping`（说明复用同一组物理卡的并行组关系）、`speculation`（`"auto"`、`"none"` 或算法名）以及可选 `routes[]`（如投机解码 draft）。 |

### D. Workload 矩阵与批内长度分布

| 字段 | 是否必填 | 说明 |
|---|---|---|
| `batch_sizes` | **是** | 目标 batch 宽度列表（如 `[1, 8, 32]`）或区间 `{min, max, step}`。 |
| `batch_scope` | 否 | `"global_requests"`（默认）或 `"per_dp_rank"`。 |
| `lengths[]` | **是** | 命名长度分布列表（`name`、`distribution`、`input_tokens`、`output_tokens`）。对于依赖 KV 长度的 Attention 算子，需按最长上下文覆盖**至少 5 种批内长度分布**（`uniform_short`、`uniform_mid_short`、`one_long_rest_short`、`two_long_rest_short`、`mixed_bimodal` / `uniform_long`）。 |
| `matrix_cases[]` | 可选 | 显式 `(id, batch_size, length, composition/bucket)` 列表，替代 `batch_sizes × lengths` 的笛卡尔积。 |

### E. 优化器适配器与编码 Agent

| 字段 | 是否必填 | 说明 |
|---|---|---|
| `optimizer.repo` | **是**（`staged`） | 算子优化器仓库路径（`autonomous` 模式下若不用可省略）。 |
| `optimizer.kind` | **是**（`staged`） | `"hiker"`（`scaffold` / `init` 默认值，对应 [EvoInf-EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel)）、`"generic"` 或外部插件 `"plugin:/abs/path/plugin.py:Factory"`。内置 `"hiker"` 已打包单卡/任意多卡评测内核（`e2e_harness.hiker.bench_core` + `bundle`）、账本收集器（`hiker_ledger`）与 Cell 启动器（`e2e_harness.hiker.cell`）；可选上游 EvoKernel 补丁见 `patches/hiker/`。 |
| `optimizer.platforms` | 推荐 | 支持的加速器平台名列表（如 `["nvidia"]`）。 |
| `optimizer.managed_devices` | 否 | 若优化器自身管理 GPU 守护进程/租约则设 `true`（`"hiker"` 默认为 `true`），否则设 `false`。 |
| `agent.argv` | **是** | 调用你站点编码 Agent 的命令数组，需包含 `{prompt}` 或 `{request}`（可选 `{agent_model}`）。 |
| `agent.model_by_stage` | 可选 | 按阶段指定 Agent 模型（如 `{"default": "...", "capture": "..."}`）；使用时 `agent.argv` 必须包含 `{agent_model}`。 |
| `agent.stage_commands` | 可选 | 对指定阶段改用确定性命令（`scaffold` 已默认将 `e2e` 指向 `python3 -m e2e_harness.accept --site .../accept-site.json --suite fast --request {request}`）。 |

`staged` 模式下接入真机优化器的方式：
- **`hiker`（默认）**：`run.py scaffold --workflow staged` 自动配置 `optimizer.kind = "hiker"`、`managed_devices = true`、`registration_paths = ["ops/"]`、`cell.driver`（`e2e_harness.hiker.cell` + `hiker_ledger`）、`hiker/run.yaml.in`、`hiker/secrets.env` 及 `skills/hiker-e2e/`。只需将 `optimizer.repo` 指向外部 [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) 仓库并启动 `hiker-gpud`（见 [HOW_TO_RUN.zh.md](../HOW_TO_RUN.zh.md) 与 [patches/README.zh.md](../patches/README.zh.md)）。
- **`generic` 模式（`--optimizer-kind generic`，无需 `cell.driver`）**：阶段 Agent 在 `block.*`/`layer` 运行冻结评测器并输出不可变的 `authoritative_receipt.json`（含 `schema_version=1`、`source="authoritative"`、`task_id`、`submission_id`、`benchmarks_sha`、`precision_sha`、`workload_results`、`exports`；见 `harness/e2e_harness/extensions.py` 中的 `GenericOptimizer`）。
- **自定义外部 KernelAgent（`plugin:`）**：设置 `optimizer.kind = "plugin:/abs/path/plugin.py:Factory"` 并配置 `cell.driver`（见 [Cell 驱动配置参考](#cell-驱动配置参考)、[DEVELOPER.zh.md](DEVELOPER.zh.md) 与 [examples/quickstart-mock-hiker/mock_hiker/](../examples/quickstart-mock-hiker/mock_hiker/)）。

#### 如何选择 Agent 与模型（三类角色独立配置）

EvoInfer **不绑定任何具体的 Coding Agent CLI 或大模型**。流水线中有三类独立角色，各自在外部实验目录中分别配置：

| 角色 | 负责的阶段 | 配置文件位置 | 关键字段 |
|---|---|---|---|
| **1. 流程阶段 Coding Agent** | `discover`、`baseline`、`capture`、`integrate`、`round`（及 `decide` / `review` / `optimize`） | `campaign.json`（`agent`）+ `scripts/run_agent.sh` | `agent.argv`、`agent.model_by_stage`、`agent.stage_commands` |
| **2. Cell 内算子搜索 Agent** | `block.*`、`layer`、`route.*`（EvoKernel 调优 Cell 内） | `hiker/run.yaml.in` + `hiker/secrets.env` | `flow.agent_defaults.driver`（`claude` / `codex` / `agy`）、`base_url`、`flow.agents[].model` |
| **3. 语义质量盲评裁判** | `e2e` / `e2e_full` 质量门控 | `judge.json` + `scripts/run_judge.sh` | `model`、`argv` |

**流程阶段 Coding Agent 指定方式（`campaign.json -> agent`）：**
- **指定全局 Agent CLI（`agent.argv`）**：可接入任意 Coding Agent CLI（Claude Code、Codex、agy 或自定义包装脚本）。**推荐传 `{request}` 而不是直接传 `{prompt}`**，在 `scripts/run_agent.sh` 中读取 `request.json["prompt_path"]`，避免超长提示词触发 Linux 单参数 128 KiB 上限。
- **按阶段切换模型（`agent.model_by_stage`）**：配置 `"default"` 并可对任意阶段单独指定模型（如给 `"capture"` 指定更强模型）。只要配置了 `model_by_stage`，命令模板中**必须**包含 `{agent_model}`（控制器同时会注入 `E2ETOOL_AGENT_MODEL` 环境变量）。
- **按阶段切换不同 Agent CLI 或确定性脚本（`agent.stage_commands`）**：可为任意阶段单独指定不同命令（例如 `e2e` 默认指向 `e2e_harness.accept`，或单独为 `capture` 换一套 Agent 包装脚本）。

```json
"agent": {
  "argv": ["/abs/path/my-experiment/scripts/run_agent.sh", "{agent_model}", "{request}"],
  "model_by_stage": {
    "default": "your-default-model",
    "capture": "your-stronger-model"
  },
  "stage_commands": {
    "capture": ["/abs/path/my-experiment/scripts/run_capture_agent.sh", "{agent_model}", "{request}"],
    "e2e": ["python3", "-m", "e2e_harness.accept", "--site", "/abs/path/my-experiment/accept-site.json", "--suite", "fast", "--request", "{request}"]
  }
}
```

`scripts/run_agent.sh` 从 `{request}` 读取 `prompt_path` 的参考写法：
```bash
#!/usr/bin/env bash
set -euo pipefail
MODEL="${1:?model}"
REQUEST="${2:?request.json}"
PROMPT_FILE="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["prompt_path"])' "${REQUEST}")"
exec my-coding-agent --model "${MODEL}" -p "$(cat "${PROMPT_FILE}")" < /dev/null
```

**Cell 内算子搜索 Agent 指定方式（`hiker/run.yaml.in` + `hiker/secrets.env`）：**
- 在 `hiker/run.yaml.in` 中设置 `flow.agent_defaults.driver`（如 `claude`、`codex` 或 `agy`）、`flow.agent_defaults.base_url`、`flow.agent_defaults.api_key_env`，以及 `flow.agents` 列表中的 `model`。API Key 必须存放在 `hiker/secrets.env`（`chmod 0600`），切勿写入 `run.yaml.in` 或 `campaign.json`。
- 如需在 `campaign.json` 统一记录或透传 Cell 内模型名，可配合 `cell.driver.agents` 与 `cell.driver.launch` 的 `--settings-env` 参数使用（详见 [Cell 驱动配置参考](#cell-驱动配置参考)）。

### F. 预算与流水线开关

| 字段 | 默认值 | 说明 |
|---|---|---|
| `budget.wall_seconds` | `86400` | 整个 Campaign 的总墙钟上限（运行中可通过 `run.py extend --live` 热延长）。 |
| `budget.stage_seconds` | `7200` | 单阶段默认硬超时。 |
| `budget.stage_seconds_by_stage` | `{}` | 按阶段覆盖超时（如 `{"capture": 14400, "e2e": 7200}`）。 |
| `budget.attempts` | `5` | 单阶段失败前的最大尝试次数（认证/网关等瞬态拒绝走 `gateway_retries` 退避重试，不消耗 attempt）。 |
| `budget.wrap_up_seconds` | `900` | 硬超时前写入 `WRAP_UP` 软收口信号的预留时间。 |
| `budget.rounds` | `2` | 固定轮次模式（`round_policy: "fixed"`）下的优化轮数。 |
| `budget.serving_opt_enabled` | **`false`** | 框架/Host 层调优（`serving_opt`）**默认关闭**，需显式设为 `true` 才启用。 |
| `budget.reprofile_between_rounds` | `false` | 轮次间是否运行全步重剖（计算 Host 与 Device 占空比）。 |
| `budget.parallel_tracks` | `false` | 是否并行运行 `serving_opt` 与 `kernel_layer` 并在 `compose` 合流（需同时开启 `serving_opt_enabled: true`）。 |
| `selection.min_e2e_share` | `0.05` | 单卡算子块单独建 Cell 调优的最小基线占比门槛。 |
| `selection.max_blocks` | `4` | 每轮最多单独调优的算子块数量，之后合入整层 `layer`。 |
| `budget.block_fast_track_e2e` | `false` | 开启后，当通过的 `block.*` 按 Amdahl 定律计算的理论 E2E 加速比 >= `block_fast_track_min_e2e_speedup` 时，先插入 `integrate.blocks -> round.blocks -> e2e.blocks` 增量验收支路提前锁定收益，避免后续多卡 `layer` 失败导致全盘归零。 |
| `budget.block_fast_track_min_e2e_speedup` | `1.03` | 触发强 Block 快速增量 E2E 支路的最低理论加速比。 |

### G. 验收门控（`gates`）

| 字段 | 默认值 | 说明 |
|---|---|---|
| `gates.min_speedup` | `1.01` | 候选被接受所需的最低端到端配对加速比。 |
| `gates.max_case_regression` | `0.03` | 任意单个 Workload Case 允许的最大回退幅度。 |
| `gates.max_peak_memory_gb` | `null` | 可选峰值显存上限（GiB）。 |
| `gates.correctness_mode` | `"strict"` | `"strict"`（数值与语义双检）或 `"semantic"`（最终以端到端语义质量为准）。 |
| `gates.contract_mode` | `"strict"` | `"strict"`（全量中间 Schema 校验；`autonomous` 模式默认 `"flexible"`）。**无论哪种模式，负对照（`negative_controls`）均强制拦截。** |
| `gates.require_layer_seed_inheritance` | **`false`** | 默认关闭：整层 `layer` 自动挂载全部通过的上游 `block.*` 结果（最优提交与前 K 名候选）并在 `ADDITIONAL.md`/`round.md` 写入固定引导，无需提交 `inherited_seeds.json`；仅在显式设为 `true` 时启用严格 JSON 回执审计。 |
| `gates.baseline_parity_bounds` | `[0.5, 2.0]` | 离线 `baseline_table` 中位数延迟与 `serving_profile_ms` 的允许比值区间，用于拦截 `capture` 阶段的静默退化或多余主机开销。 |
| `gates.forbidden_reference_kernels` | `[]` | 在 `smoke.top_kernels`（由 `eval.py --profile-smoke` 采集）中禁止出现的内核名正则，拦截静默回退内核。 |
| `gates.min_block_e2e_gain` | `0.0` | `block.*` 完成后记录在 `report.json -> block_amdahl` 中的 Amdahl 预期 E2E 收益预警阈值（`0.0` 表示关闭预警）。 |

### H. Skill 与 Cell 策略（`skills`、`cell`）

| 字段 | 说明 |
|---|---|
| `skills.cell` | 冻结后只读挂载进调优 Cell（`block`、`layer`、`route`）的方法与平台知识 Skill；启动前强校验非空（拦截未拉取的空 git submodule）。 |
| `skills.task_build` | 按角色分组的建任务方法 Skill：`task`、`precision`、`workload`、`dump`。 |
| `cell.device_doc` | 静态站点硬件、GPU 执行（`hiker gpu-run`）与 `ncu`/`run-iket`/`nsys` Profiling 手册（`DEVICE.md`）路径（支持单路径或按 `block`/`layer`/`route`/`default` 映射）；锁定进 `identity.json`（`files_sha256`）并校验 `cell.preflight.required_device_sections`（默认 `["Environment", "GPU", "Profiling"]`）。 |
| `cell.additional_doc` | 可选静态用户调优指导（支持单路径或按 `default`/阶段/`block:<id>` 映射），与任务级 `profile_focus`/`attempt_topics` 及控制器动态块合并为 `ADDITIONAL.md`；不锁定哈希，同时支持运行目录热覆盖 `additional_override.md`。 |
| `cell.agents_template` | 兼容旧版站点 `AGENTS.md.in` 模板路径。 |
| `cell.driver` | 可选外部 Cell 生命周期驱动配置（`prepare`、`launch`、`result` 收集器、各阶段时长），见下方参考表。 |

#### Cell 驱动配置参考

使用外部算子优化器（如 `hiker` 或 `plugin:` 后端）时，`cell.driver` 描述 Harness 如何值守每个调优 Cell：

| 字段 | 含义 |
|---|---|
| `seed` | `{source, ref?}`：Cell 初始化 clone 的 Git 仓库；省略则为空目录。 |
| `files` | 每次启动前写入 Cell 的文件：内联文本或 `@文件.in` 渲染占位符；其余 `@文件` 原样复制。 |
| `prepare` / `launch` | 一次性准备命令 / 长驻启动命令（提前退出则按剩余时间重启）。 |
| `agent_dir` / `visible_root` | `TASK.md`、`DEVICE.md`、`ADDITIONAL.md` 与 `seeds_dir` 相对 Cell 的目录，以及容器内挂载可见路径（用于生成 Skill 索引）。 |
| `result` | `{kind: "hiker_ledger", run_dir, max_candidate_exports?}`（内置 [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel)，自动导出最优及前 K 名通过提交）或 `{kind: "command", argv}`（写入 `{output}`：`evaluations`、`kernel_exports`、`best`）。 |
| `hours` / `min_hours` / `max_hours` | `block`、`layer`、`route` 各自的基准、最短与最长墙钟预算（小时）。 |
| `finish_on` | `"adaptive"`（Hiker 脚手架默认：由 EvoKernel ledger 驱动，有提分按 `momentum_minutes`/`extend_step_hours` 自动续期，停滞按 `plateau_minutes` 早停）、`"deadline"` 或 `"result"`。 |
| `fast_crash_s` / `max_fast_crashes` | 非零崩溃快速熔断（默认 `300` 秒内连续崩溃 `3` 次即熔断），将退出码与 `run.log` 尾部报错直接写入 `result.json`。 |
| `done_marker` / `idle_exit_s` | 提前完成标记与正常空转快退保护（`fast_window_s` / `fast_rounds`）。 |
| `rounds_glob` / `probe_argv` | 可选空转探测：回合停滞时暂停探测，恢复后自动顺延截止时间。 |
| `driver_pattern` / `agent_cli_pattern` / `prune_glob` / `fixlock_argv` | 清理孤儿进程、清理临时目录与修复设备锁的钩子。 |
| `contract_fields` / `required_files` / `capture_instructions` | 传递给 `capture` 的额外契约字段、必选注册文件与附加说明。 |
| `agents` | `{角色: 模型}` 映射，渲染到 `{agent.<角色>}` 并记入 `result.json` 的 `agent_models`。 |

- **占位符**：`{task}`、`{stage}`、`{seconds_left}`、`{optimizer}`、`{model}`、`{baseline_model}`、`{bench_assets}`、`{python}`、`{gpus}`、`{attempt}`、`{root}`、`{seeds_dir}`、`{seeds_manifest}`、`{contract.<字段>}`、`{var.<名字>}`、`{agent.<角色>}`（collector 另有 `{output}`）。设备号必须全部来自 `{gpus}`（配置校验会拒绝在 `vars` 中硬编码设备号）。
- **快照一致性**：`@文件` 模板、`cell.device_doc` 与旧版 `AGENTS.md.in` 的 SHA-256 记录在 `identity.json`（`files_sha256`）。运行中途修改会阻止 `resume`，需新建 run 或通过 `run.py extend <run>` 登记；`cell.additional_doc` 与 `<run>/additional_override.md` 允许跨轮热改。

---

## 3. 端到端验收站点配置（`accept-site.json`）

供控制器自有 `e2e` 验收阶段（`python3 -m e2e_harness.accept`）读取：

1. **`server`**：`start_argv`、可选 `arm_args`（`{"A": [...], "B": [...]}`，在 `start_argv` 的 `{arm_args}` 处自动展开，实现基线 A 与候选 B 环境变量/参数的干净隔离）、`stop_argv`、`port`、`health_path`、`ready_timeout_s` —— 交错 `ABBA`/`BAAB` 试验中启停推理服务的命令。
2. **`api`**：兼容 OpenAI 接口的 `base_url` 与 `served_model` 名称。
3. **`perf`**：冻结的 Prompt 池 `pool` 与锁文件 `pool_lock`、`max_tokens`、`warmup_waves`、`waves`、`extra_body`。
4. **`matrix` 与 `suites`**：覆盖各 batch 宽度与批内长度组合的压测矩阵（`run.py scaffold` 自动按 `campaign.json` 的 `batch_sizes × 5 种分布` 生成 15/15 对齐矩阵，且 `accept.py` 同时支持 `global_requests` 与 `per_dp_rank` 的 `batch_size * dp` 匹配），划分为 `fast`（轮次快速把关）与 `full`（最终发布裁决）。
5. **`memory`**：输出每卡显存占用（MiB）的采样命令。
6. **`quality`**：冻结的语义质量用例集（`datasets/semantic-v1`）与盲评裁判配置。

完整验收规范详见 [QUALITY-SPEC.zh.md](QUALITY-SPEC.zh.md)。

---

## 4. 构建冻结数据集并在占用 GPU 前预检

```bash
# 1. 构建冻结性能 Prompt 池（perf/pool.jsonl + perf/pool.lock.json）
PYTHONPATH=harness python3 -m e2e_harness.perf_pool build \
  --site ../my-experiment/accept-site.json \
  --corpus /path/to/your-text-corpus \
  --tokenizer /path/to/your-model-weights \
  --out-dir ../my-experiment/perf

# 2. 构建冻结语义质量用例集（quality/cases.jsonl + quality/cases.lock.json）
#    默认构建 48 题 GPQA-Diamond；可附加 --extra-jsonl <custom.jsonl> 引入自有测试集。
PYTHONPATH=harness python3 datasets/semantic-v1/build_cases.py \
  --tokenizer /path/to/your-model-weights \
  --chat-template-kwargs '{}' \
  --gpqa-jsonl /path/to/gpqa_diamond_train.jsonl \
  --out ../my-experiment/quality

# 3. 校验 campaign.json、命令可执行性与 AGENTS.md 模板占位符
python3 harness/run.py check ../my-experiment/campaign.json

# 4. 校验 accept-site.json、Prompt 池、质量用例与裁判可执行性
PYTHONPATH=harness python3 -m e2e_harness.accept \
  --site ../my-experiment/accept-site.json --lint

# 5. 启动前可视化预览计划流水线
python3 harness/run.py plan ../my-experiment/campaign.json --pretty
```
