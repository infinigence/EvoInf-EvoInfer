---
name: hiker-e2e
description: 开源适配器指南：将 EvoKernel（https://github.com/infinigence/EvoInf-EvoKernel）接入 EvoInfer —— 冻结自定义算子任务（capture）、运行单卡与多卡算子/整层调优 Cell、审计并集成最优内核（integrate），以及端到端 ABBA 验收。English copy: SKILL.md.
---

# `EvoInfer` 的 EvoKernel 优化器适配器指南

> 英文版：[SKILL.md](SKILL.md)  
> 建议配合 `kernel-task-tuning`（Workload 与精度门控）、`serving-plugin-port`（集成）与 `serving-plugin-testing`（端到端验收）一起阅读。

## 适用场景

当外部 `campaign.json` 将 `EvoInfer` 对接到 [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel)（直接使用内置 `optimizer.kind = "hiker"`，见 `harness/e2e_harness/hiker/`，或自定义 `plugin:...`）时使用本指南。面向任意多卡评测与宿主机只读环境共享的可选上游 EvoKernel 补丁位于 `patches/hiker/`。

### 占位符约定
- `<optimizer>`：优化器私有快照（`request.optimizer_workspace`）。
- `<harness>`：`PYTHONPATH` 上的 `EvoInfer/harness`。
- `<experiment>`：外部实验配置目录（存放插件适配器与模板）。
- `<model>`：推理插件私有快照（`request.workspace`）。
- `<bench_weights_mount>`：评测容器内的只读模型权重挂载点。

---

## 1. 职责边界

- **优化器负责迭代搜索与隔离评测**：管理 Agent 编排流、无卡 Agent 容器、GPU 守护进程、Broker 与权威打分。严禁修改优化器核心源码（`src/`、`flows/`、`infra/`）；所有任务仅注册在 `ops/`（`registration_paths`）下。
- **内置可复用多卡评测内核、回放工具库与打包器（`e2e_harness.hiker`）**：`eval.py` 由本仓库内置的 `e2e_harness/hiker/bench_core.py`、`replay_utils.py` 与单个任务模块打包生成（`python3 -m e2e_harness.hiker.bundle --task <task.py> --out <op>/eval.py`），原生支持单卡与任意多卡（`"gpus": N`）NCCL + CUDA Graph 评测，并自动内嵌可复用的 `e2e_harness.hiker.replay_utils`（`build_dense_page_map`、`compact_kv_pool`、`clamp_dp_padded_requests`、`check_rows_rel_l2`、`check_valid_selection_overlap`），让 Attention 与整层任务统一复用稠密 KV 页表压缩、DP padding 钳位与精度门控，确保端到端保真度。
- **控制器负责最终裁决**：账本收集器只信任优化器权威的 `ledger/submissions.csv` 与 `detail.csv`，校验 `benchmarks_sha` 和 `evaluator_sha256`，核验全量 workload `PASSED`，并导出对应提交的源码文件。

---

## 2. Capture 阶段：注册冻结任务（`block.*` 与 `layer`）

将每个任务注册在 `<optimizer>/ops/<Category>/<name>/`（如 `E2E/`）：

| 文件 | 作用 |
|---|---|
| `definition.json` | 极简任务元数据：`name`、指向 `TASK.md` 的 `description`，多卡任务另加 `"gpus": N`。 |
| `reference.py` | 顶层 `def run(...)` 起跑线代码（可执行引擎真实量化路径，或在 `eval.py` 从只读 `bench_assets/baselines/` 私有加载裁判时作为干净接口骨架）。严禁用慢速反量化 Python 循环充当计时参考。 |
| `workload.jsonl` | 每行一条 workload（`uuid`、`axes` 及覆盖 >= 3 个不同层的实录 `e2e` 数据；**前 4–6 行排为最具代表性的 `--quick` 子集**）。 |
| `timings.csv` | 预填 `workload,baseline_ms,sol_ms`（来自 `r0.capture` 的 2 轮基线标定）；填全后无需 `baseline.py`，启动器会自动置 `seed_eval: false` 跳过 `prepare_baseline()`，使单卡任务可零补丁运行于原版 EvoKernel。 |
| `eval.py` | 自包含打包评测器（打包后禁止手改；支持 `--profile-smoke` 抓参考内核、`chain_repeats` 多层交错重复与前置单流 AST 反作弊扫描）。 |

### 任务模块强制规则
1. **按推理引擎与版本适配/重写录制钩子**：严禁默认 `<model>` 中既有的录制脚本可直接兼容当前推理引擎或版本。起服采集前必须核对当前运行环境的模块 `forward()` 签名、Batch 元数据字段、残差/层间 seam 结构与 KV 池接口；若引擎或版本不同导致参数不一致，必须由 capture agent 重新改写录制钩子（使用 `*args, **kwargs` 透传、`getattr` 回退，并在保存回调加 `try/except` 防崩保护）。
2. **忠实于引擎权重**：从 `<bench_weights_mount>` 读取权重分片并调用引擎自身后处理逻辑，保证张量格式与延迟量级与真实服务一致；绝不把权重拷贝进任务目录。
3. **少量稳态种子录制 + 离线排列组合**：原版服务**只起服 1 次**，录制 **2–3 组稳态 `DECODE` / `TARGET_VERIFY` 种子批次**（宽长上下文池 + 宽短/中上下文池 + 可选 `bs=1` 锚点，覆盖 >= 3 个层与全 rank）。先拿原始实录校准 `reference.py`，再**离线对真实录制张量切片/按页截断/重排/拼接**生成全部矩阵分布与框架衍生 Padding 用例（绝不逐 case 反复重启服务、绝不拿 `EXTEND`/prefill 冒充 decode、绝不用 `torch.randn`）。
4. **按算子类型设计 Workload**：
   - **MoE 块**：关注 Batch Size / 汇聚 token 宽度（`M`）及专家路由多样性（均衡/偏斜、未激活专家、重复/全零行、padding）。
   - **Attention 块**：先分辨是否依赖 `seq_len`——敏感变体必须按 `max_context_length` 覆盖 **>= 5 种批内 KV 长度分布**（`uniform_short`、`uniform_mid_short`、`one_long_rest_short`、`two_long_rest_short`、`mixed_bimodal` / `uniform_long`）以及 rank 不均衡与 padding；固定宽度变体侧重 batch 宽度、有效/padding 行与固定 top-k/状态占用。
   - **整层（`layer`）**：同时覆盖 batch 宽度、>= 5 种批内长度分布、路由多样性与完整多卡集合通信。
5. **跨层回放链**：每条 workload 串联 >= 3 个不同层，避免相邻调用命中热 L2 缓存。
6. **精度门控与负对照**：先将 `reference.py` 与引擎实录输出对齐校准，再验证所有注入负对照故障均以 `INCORRECT_NUMERICAL` 失败；严禁通过放宽容差掩盖未校准的 reference。

### 冻结前校验
计算并记录契约字段：
```text
benchmarks_sha     = python3 -m e2e_harness.hiker.ledger problem-sha <op>
workload_ids       = python3 -m e2e_harness.hiker.ledger workload-ids <op>
task_id            = "<Category>/<name>"
precision_contract = {"evaluator_sha256": sha256(<op>/eval.py), "gate": {...}, "calibration": {...}, "negative_controls": [...]}
```
冻结前在租用 GPU 的评测镜像内完成校验：
- 执行优化器的任务结构检查（`op check <op>`）。
- **先校准、再 `--fail-fast` 快速冒烟、最后全量评测**：
  1. 先跑原始实录校准测出 `reference.py` 相对引擎实录的真实误差底噪后再锁定门限（严禁拍脑袋手写阈值；多卡 DP 任务中每个 rank 的输入、残差/seam、实录锚点及 IDLE rank 的空类型 index 张量都必须统一补齐到相同 DP-padded 非零宽度 `bs_pad`，避免单 rank 在通信前抛错引发 NCCL 死锁）。
  2. 用 `--max-workloads 2 --fail-fast`（或 `E2E_EVAL_FAIL_FAST=1`）先跑 1–2 条代表性用例快速冒烟，秒级确认 **强制 CUDA Graph 捕获**（严禁设置 `use_cuda_graph = False` 回退 eager 计时！）与 `rotate()` 轮换校验均无报错：所有元数据规划（`make_meta` / `refresh_meta`）、`replay_utils` 页表压缩与 KV/index 池构建必须全部移至图外 `setup()` / `task.build()` 完成，严禁放进 `run()` 热路径；若 `case.check()` 校验了引擎实录锚点输出，`case.rotate()` 必须同步轮换/更新这些锚点张量。
  3. 校准与快速冒烟全绿后，再以完整模式（不加 `--fail-fast`）直接用 `eval.py --check-dual-load`（或把 **`reference.py` 的原样副本**作为 `--solution`，模拟 EvoKernel `prepare_baseline` 的双重加载场景，切勿只测 `identity.py` 包装层；推荐直接复用 `e2e_harness.hiker.replay_utils` 内置的 `ChainedReplayCase`、`bind_shared_state`/`get_shared_state` 与 `e2e_harness.hiker.compose`，避免手写样板代码或依赖未绑定的模块局部变量）运行至少 2 轮全量 `eval.py`（冒烟 + 噪声下界），并对每项注入负对照逐一验证失败。

---

## 3. 调优 Cell（`block.*` 与 `layer`）

- **三文档体系与 run-local `flow/` 注入**：每个调优 Cell 在 `hiker-run/e2e/` 下接收职责解耦的三份文档：
  1. `TASK.md`——冻结的算子/整层契约（workload、计分、精度门控与硬规则）；
  2. `DEVICE.md`——静态硬件、容器环境、`hiker gpu-run` 规范与 NCU/IKET/nsys Profiling 手册（来自 `campaign.json -> cell.device_doc`）；
  3. `ADDITIONAL.md`——任务级 `profile_focus`/`attempt_topics`、用户静态/热追加调优指导（`cell.additional_doc` / `additional_override.md`）以及控制器动态追加块（如整层继承清单、Review 反馈等）。
  Cell 启动器（`python3 -m e2e_harness.hiker.cell`）会自动生成 run-local `hiker-run/flow/{flow.py, prompts/round.md}`（配置 `flow.dir: flow`，**零改动 EvoKernel 核心代码**），将三文档强绑定进每轮 Prompt 并初始化 `state/{STATE.md, JOURNAL.md, attempts/SKILL.md, profiles/, tools/}`；当 `ops/<task>/timings.csv` 已覆盖全部 workload 时自动设置 `seed_eval: false` 跳过 `prepare_baseline()`；启动前强校验全部 Skill（含 `<optimizer>/skills/*`）非空及所需多卡/挂载/非 root 补丁能力；确保 `<optimizer>/runs` 目录存在，将冻结的 cell skills 放入 `hiker-run/.agent-home/claude/skills/`；传入 `--seeds-manifest {seeds_manifest}` 时，还会把所有已通过的上游 `block.*` 最优算子同步放入容器内的 `hiker-run/.agent-home/claude/e2etool-seeds/`，并生成 `e2etool-layer-seeds` 技能指引。
- **`layer` 挂载全部上游块级结果（默认免填 `inherited_seeds.json`）**：每个 `layer` Cell 会自动将所有通过的上游 `block.*` 结果（最优提交及 `candidates/` 下排名前 K 的通过候选）只读挂载到 `~/.claude/e2etool-seeds/`，并在 `ADDITIONAL.md` 与 `round.md` 中写入固定引导清单，让 `layer` 直接挑选并组合最优块级内核起步，在此基础上叠加跨块与通信融合。`gates.require_layer_seed_inheritance` 默认为 `false`（仅在明确需要 `inherited_seeds.json` 书面回执审计时开启 `true`）。
- **Ledger 驱动的自适应预算与崩溃快速熔断**：`cell_campaign` 直接读取 EvoKernel 的 `ledger/submissions.csv` 与 `submit/` 提交进度（`hiker_progress`），使 `finish_on: adaptive` 能对持续提分的算子自动续期至 `max_hours`、对停滞算子按 `plateau_minutes` 早停；若 launcher 连续快速非零崩溃达到 `max_fast_crashes`，立即熔断并把 `run.log` 尾部报错写入 `result.json`。
- **仅限 `forward()` 计算范围**：优化严格限定在 `forward()` 内部的计算与层内集合通信；推理框架的元数据准备、KV/页表规划与跨层 Host 记账不在调优范围内。
- **防作弊规则**：候选内核必须严格在当前 stream 上运行，**禁止新建额外 stream**、**禁止跨调用 event 软件流水线**、**禁止依赖调用计数或奇偶状态**。跨调用流水线利用了评测链预填充输入，无法在真实自回归解码中运行。

---

## 4. 集成与端到端验收

- 按 `serving-plugin-port` 流程 B 执行：先审计权威账本中的最优提交（剔除违背单流/无状态约束的提交），原样引入至 `<model>/<pkg>/fused/<family>/<task-name>/` 并附 `VENDORED_FROM.txt`，用默认关闭的环境变量做开关门控。
- 由控制器执行 `e2e_harness.accept`（交错 ABBA 性能 + 盲评语义质量）对照未修改的原生基线快照。

---

## 5. 常见运维坑点

- **离线评测容器（`--network none`）与只读种子目录挂载**：提前在评测镜像中打好所需编译内核，或通过宿主机只读额外挂载（`HIKER_EXTRA_RO_MOUNTS`）与 `PATH` 前置直接共享宿主机推理环境；同时务必确认 **`workload.jsonl` 引用的所有外部录制种子/workload 目录**均已配置进隔离评测守护进程（`hiker-gpud`）的 `HIKER_EXTRA_RO_MOUNTS`（或统一只读 `<workloads>` 挂载根目录），否则即便 `capture` 校验通过，进入 EvoKernel 调优 Cell 的 `prepare_baseline` 或 cell 内 dev 评测仍会因容器内看不到宿主机路径而报 `FileNotFoundError`。**推荐做法**：在启动 `hiker-gpud` 时就将 `<experiment>/runs` 纳入 `HIKER_EXTRA_RO_MOUNTS`（与 `--allow <experiment>/runs` 对齐），或直接把种子张量存放在冻结 op 目录内，避免 `capture` 结束后还要重启守护进程。
- **多卡任务（整层通信）**：在 `definition.json` 中声明 `"gpus": N`（开发态 GPU 运行加 `--gpus N`），评测器会通过集合通信后端拉起 `N` 个 rank worker 并逐 rank 核验数值正确性。`reference.py` 必须接入推理引擎线上真实的生产通信后端（如 `k3_ar_fusion` / `custom_all_reduce` / MNNVL A2A），严禁图省事替换成通用 `dist.all_reduce` / `dist.all_to_all_single`，并运行 `eval.py --profile-smoke` 让 `smoke.top_kernels` 校验无静默 NCCL 降级。
- **严禁按 `tensor.data_ptr()` 缓存标量 `layer_id`**：GPU 缓存分配器在循环测试/校准中会复用临时张量的显存地址，导致深层静默别名到浅层权重；应直接传递 Python `int`。
- **回放任务必须压缩稀疏物理 KV page ID 并从框架源码核对 Padding 常量**：严禁按物理 ID 直接分配 `pages.max() + 1` 大小的 KV pool（长上下文下单层组可占数十 GiB 并触发页表越界）。在**单卡 Attention 与多卡整层任务中均直接复用**打包器自动内嵌的 `e2e_harness.hiker.replay_utils`（`build_dense_page_map`、`compact_kv_pool`、`clamp_dp_padded_requests`、`check_rows_rel_l2`、`check_valid_selection_overlap`），并根据推理框架真实 CUDA Graph 捕获粒度与 warmup/replay 源码传入对应的 `pad_seq_len` / `pad_token_loc`（绝不猜测 `0` / `1` / `-1`）。
- **超时设置**：`per_workload_timeout` 需覆盖整次 `eval.py` 进程（含权重加载与全部 workload）。
- **锁隔离**：优化器的 GPU 租约目录应与宿主机 flock 目录分离，并依赖控制器卡池预约隔离并行阶段。
