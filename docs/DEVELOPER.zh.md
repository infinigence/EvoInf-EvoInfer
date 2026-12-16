# 开发者参考：阶段协议、插件扩展与 Skill 交付

> English version: [DEVELOPER.md](DEVELOPER.md)

本文档面向集成商与插件开发者，用于接入自定义硬件、自定义算子优化器或确定性阶段适配器。日常配置手册见 [CONFIGURATION.zh.md](CONFIGURATION.zh.md)，端到端验收规范见 [QUALITY-SPEC.zh.md](QUALITY-SPEC.zh.md)。

---

## 1. 阶段 Request / Result 协议

控制器会将 Request 中的所有路径解析为绝对路径。`agent.argv` 或 `agent.stage_commands[stage]` 接收完整请求，结束前原子写入 `output_path`。标准输出仅作日志（`agent.log`），失败诊断记录在 `failure.json`。完整校验逻辑见 `harness/e2e_harness/evidence.py`，阶段提示词构造见 `harness/e2e_harness/agent.py`。

### 网关 / 鉴权退避重试（不消耗 `budget.attempts`）

当 Agent 未写出 `result.json` 即退出，且 `agent.log` 末尾 8 KiB 命中 `agent.gateway_errors`（默认含 `API Error: 401/403/429`、`Failed to authenticate`、`Usage Policy`、`status 401/403/429`）时，控制器按 `budget.gateway_backoff_seconds`（默认 60s，指数翻倍封顶 1800s）等待并重跑当前 attempt，最多 `budget.gateway_retries` 次（默认 6 次），不扣减 `budget.attempts`。

### 切分与 DAG 结构

- **切分策略（`blocks`）**：每个 `block` 为 decoder 层内完整的 rank 本地模块（在 rank 0 上评测，集合通信留在外层框架）。
  - `discover` 输出 `block_plan`（`schema_version=1`、`blocks=[{id, operations, engine_binding, supported, reason, source_refs, gpus, task_ids}]`）、`speculation`、`deployment_contract` 和 `capabilities`（`layer` + 声明的 routes）。
  - `baseline` 输出 `block_shares` 与 `share_evidence`。控制器筛选占比 ≥ `selection.min_e2e_share` 且最多 `selection.max_blocks` 个 block 单独调优，随后合入 `layer`（声明 `parallel[].layer_variants` 时展开为多个 `layer.<variant>`）及 `parallel[].routes`。
  - **动态多轮换轨**（`reprofile` / `serving_opt`）默认关闭（`budget.serving_opt_enabled=false`、`budget.reprofile_between_rounds=false`）。
- **核心 `request.json` 字段**：`run_id`、`job_id`、`attempt_id`、`config_id`、`config`、`parallel`、`matrix`、`block_plan`、`block_id` / `route_id`、`workspace`、`optimizer_workspace`、`baseline_workspace`、`dependencies`、`feedback`、`capabilities`、`task_contracts`、`deployment_contract`、`comparison_ids`、`gpu_ids`、`managed_gpus`、`device_environment`、`container_device_argv`、`resource_id`、`timeout_seconds`、`skills`、`skills_manifest`、`request_path`、`prompt_path`、`output_path`、`log_path`、`cleanup_manifest`。
- **公共 `result.json` 字段**：
  ```json
  {
    "run_id": "...",
    "job_id": "...",
    "attempt_id": 1,
    "config_id": "...",
    "status": "ok",
    "simulated": false,
    "artifacts": [{"path": "/abs/path/to/raw.json", "sha256": "..."}]
  }
  ```
  失败时写 `status: "failed"` 及具体 `reason`。缺字段、NaN、空 artifact、旧 attempt 或哈希不匹配都会被拒绝，并作为反馈传入下一次 attempt。

### 各阶段输出摘要

| 阶段 | 必选输出字段 |
|---|---|
| `discover` | `block_plan`、`speculation`、`deployment_contract`、`capabilities`（`layer` + routes） |
| `baseline` | `block_shares`、`share_evidence`、`measurements`（`case_id`、`comparison_id`、`quality_passed`、`samples`） |
| `capture` | 覆盖全部矩阵 case 与被调 `block_id` 的 `captures`；`task_contracts[key]`（`task_id`、`benchmarks_sha`、`precision_contract`、`workload_ids`、`coverage_case_ids`、`engine_binding`、`task_md`、`agents_md`、`agents_slots`、`recipe_evidence`：`precision`、`workload`、`dump`、`smoke`、`noise`、`baseline_table`） |
| `block` / `layer` / `route` | 优化器评测 `evaluations` + `kernel_exports`（调优严格限定在 `forward()` 计算与层内集合通信内）。当 `gates.require_layer_seed_inheritance=true`（默认开启）且 `request.seeds` 非空时，`layer` 必须返回 `inherited_seeds`（`status` 取 `"inherited"` / `"superseded"` / `"rejected"`，后两者须附非空 `reason`；系统会自动生成预填的 `inherited_seeds.template.json`）。 |
| `integrate` | `correctness_passed`、`candidate_commit`、`routes`、`launch_argv`、`rollback_argv` |
| `round` | `correctness_passed`、`rounds`（`case_id`、`verify_ms`、`draft_ms`、`accept_ms`、`state_commit_ms`、`round_ms`、`accepted_tokens`） |
| `e2e` | 逐 case 交错 `ABBA` / `BAAB` 的 `baseline_samples` 与 `candidate_samples`（`output_tokens`、`elapsed_s`、`throughput`、`ttft_p99_ms`、`tpot_p99_ms`、`peak_memory_gb`、`error_rate`、`fallback_rate`、`route_hits`，可选 `round_ms`、`accept_len`）及 `quality_passed`。未测可选字段必须填 `null`，不可填 `0`。 |
| `reprofile` / `serving_opt` *(可选)* | `reprofile`：闭合误差 ≤5% 的 `step_breakdown`、更新后 `block_shares` 与 `share_evidence`。`serving_opt`：`correctness_passed`、`candidate_commit`、带 guard 的 `changes`、同会话 `serving_ab`、`launch_argv`、`rollback_argv`。 |

### 只启动不搜索（`startup-check`）

`python3 harness/run.py startup-check <campaign.json> --run-dir <dir> --task <id>` 用于独立验证 Skill 交付、Cell 启动、Runtime/Evaluator 就绪及 SIGTERM 清理流程，不触发 `baseline`、`capture`、搜索、`integrate` 或 `e2e`。

---

## 2. 扩展硬件、优化器与后端

三条适配轴彼此独立替换（源码见 `harness/e2e_harness/extensions.py`，内置 EvoKernel 后端位于 `harness/e2e_harness/hiker/`）：

| 适配轴 | 配置 / 接口 | 内置实现 |
|---|---|---|
| **Model / Stage** | `agent.stage_commands` 或向 `Controller(..., backend=...)` 传入自定义 `AgentBackend` | 默认 Coding Agent 自动适配模型 |
| **Hardware** | `hardware.kind`：`"nvidia"`、`"command"` 或 `"plugin:/abs/file.py:Factory"` | `nvidia`、`command` |
| **Kernel Optimizer** | `optimizer.kind`（必填）：`"hiker"`、`"generic"` 或 `"plugin:/abs/file.py:Factory"` | `hiker`（[EvoInf-EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel)）、`generic` |

### 免写插件的命令式硬件适配

配置 `hardware.kind = "command"`，inventory 命令输出 JSON `{"devices": [{"id": "device0", "available": true, "busy_pids": []}]}`（`available` 与 `busy_pids` 必填；命令异常或字段缺失会阻止分配，不会默认视为空闲）：

```json
{
  "hardware": {
    "kind": "command",
    "name": "rocm",
    "inventory_argv": ["python3", "/path/to/your_inventory.py"],
    "environment": {"ROCR_VISIBLE_DEVICES": "{devices}", "HIP_VISIBLE_DEVICES": "{devices}"},
    "container_argv": ["--device=/dev/kfd", "--device=/dev/dri", "--group-add=video"],
    "instructions": "Use the site runtime and enforce this physical device allowlist."
  }
}
```

- `optimizer.managed_devices=false`：控制器持有 `gpu_pool.lock_dirs` 物理锁，优化器不得重复加锁。
- `optimizer.managed_devices=true`：控制器仅持预留租约，由优化器自带的 GPU 守护进程接管物理锁。

### 原生 Python 插件

- **硬件插件**（`hardware.kind = "plugin:/abs/platform.py:Hardware"`）：
  ```python
  class Hardware:
      name = "your-platform"
      def __init__(self, config): self.config = config
      def inventory(self): ...                        # 返回已核实的设备 dict 列表
      def environment(self, ids, managed=False): ...  # 返回 dict[str, str]
      def container_args(self, ids): ...              # 返回容器参数 list[str]
      def instructions(self): ...                     # 返回运行边界说明
  ```
- **优化器插件**（`optimizer.kind = "plugin:/abs/kernel_agent.py:Optimizer"`）：
  ```python
  class Optimizer:
      name = "your-tool"
      managed_gpus = False
      registration_paths = ("src/tasks/",)            # capture 阶段允许修改的仓库路径前缀
      def __init__(self, config): self.config = config
      def request_fields(self): ...                   # 追加到 request.json 的字段 dict
      def check_platform(self, hardware): ...
      def instructions(self): ...
      def result_contract(self): ...
      def validate(self, result, request, base): ...
      def result_collectors(self): ...                # 可选：{kind: collect(campaign)}
      def startup_check(self, config, run_dir, tasks): ...  # 可选
  ```

### 通用权威回执（`optimizer.kind = "generic"`）

`generic` 调优阶段返回 `evaluations = [{"task_id": ..., "receipt": {"path": ..., "sha256": ...}}]` 与 `kernel_exports`。回执须包含 `schema_version=1`、`source="authoritative"`、`task_id`、`submission_id`、`benchmarks_sha`、`precision_sha`、`workload_results`（`workload_id`、`passed`、`baseline_ms`、`kernel_ms`）以及与 `kernel_exports` SHA-256 一致的 `exports`。在 `optimizer.unconfirmed_stages`（默认 `[]`）中列出的阶段可省略 `evaluations`，但 `best.verdict` 必须以 `"unconfirmed"` 开头（最终仍由 `integrate` 与 `e2e` 确认）。

---

## 3. Skill 冻结与只读 Cell 交付

Skill 在 `campaign.json` 中按 `skills.cell` 与 `skills.task_build.{task,precision,workload,dump}` 配置，与 `optimizer.kind` 解耦：

1. 申请设备前，控制器解析全部 Skill 路径（默认入口 `SKILL.md`，可通过 `entrypoint` 指定），拒绝符号链接与特殊文件，检查 `skills.max_bytes` 上限，并在 `<run>/snapshots/skills/manifest.json` 冻结按文件 SHA-256 绑定的只读快照。
2. 阶段角色路由：
   - `discover` / `baseline` / `capture` → `task`、`precision`、`workload`、`dump`
   - `block` / `layer` / `route` → `cell`
   - `integrate` → `cell` + `precision`
   - `round` / `e2e` → `precision`
3. 各阶段通过 `request.skills` 与 `E2ETOOL_SKILLS_MANIFEST` 读取清单，并在结果中返回 `skill_receipt = {id: sha256}`；调优 Cell 还需逐任务返回 `cell_skill_receipts = [{task_id, manifest: {path, sha256}}]`。
4. **工具无关的只读交付命令**（无需 Docker 或 GPU）：
   ```bash
   python3 harness/run.py stage-skills /abs/attempt/skills.json \
     --cell-dir /abs/other-agent-cell --visible-root /agent/work
   ```
   内置 `hiker` 启动器（`harness/e2e_harness/hiker/cell.py`）会自动将冻结 Skill 只读挂载到 `.agent-home/claude/skills/<id>/`，并为 `layer` 阶段自动投放上游 `block.*` 优胜种子与 `inherited_seeds.template.json`。

### Capture 证据要求

`capture` 冻结的每个任务必须在 `recipe_evidence` 下提供 `{path, sha256}`：
- `precision`：可信 reference/checker、精度契约、负对照（`negative_controls`）与基线校验。
- `workload`：完整矩阵 case → workload 映射，含实际 M、padding、长度分布、偏斜与 rank 范围。
- `dump`：真实请求 forward 来源、捕获 hook、逐 tensor 清单与哈希、回放校验。
- 以及 `smoke`、`noise` 与 `baseline_table`。
