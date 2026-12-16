# E2ETool Harness 命令行

> English version: [README.md](README.md)

在仓库根目录直接运行 `python3 harness/run.py ...`，或以可编辑模式安装（`pip install -e harness`）后运行 `e2etool ...`。

端到端流水线总览见顶层 [README.zh.md](../README.zh.md)，全部外部配置项见 [docs/CONFIGURATION.zh.md](../docs/CONFIGURATION.zh.md)。

## 常用主命令

- `scaffold <external-dir> [--workflow staged|autonomous]`：在仓库之外生成可直接编辑的外部配置工作区（`campaign.json`、`accept-site.json`、`agents/AGENTS.md.in`、`scripts/run_agent.sh`、`CONFIG_CHECKLIST.md`）。
- `check <campaign.json>`：校验配置 Schema、Agent 命令可执行性与 `AGENTS.md` 模板占位符。
- `plan <campaign.json> [--pretty]`：预览阶段 DAG（默认输出 JSON；加 `--pretty` 输出直观流程图）。
- `run <campaign.json> --run-dir <dir>`：端到端启动优化流水线（`resume <dir>` 从 SQLite 日志断点恢复）。
- `progress <run-dir> [--format text|markdown|json]`：展示格式化阶段进度、耗时与自动提取指标。
- `watch <run-dir> [--interval 5]`：终端实时刷新流程看板。
- `status <run-dir> [--pretty]`：输出机器可读的 `report.json`（加 `--pretty` 切换可视化视图）。
- `stop <run-dir>`：请求优雅停止并清理名下进程与容器。
- `cpu-demo --run-dir <dir>`：零 GPU 模拟跑通完整流水线。

## 自定义后端与扩展

- 阶段 `request`/`result` 协议、硬件与优化器插件（`plugin:/abs/file.py:Factory`）、自定义 `AgentBackend` 及只读 Skill 交付（`stage-skills`）见 [docs/DEVELOPER.zh.md](../docs/DEVELOPER.zh.md)。
- 端到端验收（`python3 -m e2e_harness.accept`）见 [docs/QUALITY-SPEC.zh.md](../docs/QUALITY-SPEC.zh.md)。
