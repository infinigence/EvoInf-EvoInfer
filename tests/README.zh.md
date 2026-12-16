# 测试套件说明

> English version: [README.md](README.md)

全部单元测试均在 CPU 上运行，零 GPU、零网络依赖。

## 运行命令

```bash
# 运行完整单元测试套件
PYTHONPATH=harness python3 -m unittest discover -s tests -q

# 快速 CI 检查：默认策略与种子继承、流程展示与外部配置脚手架
PYTHONPATH=harness python3 -m unittest \
  tests/test_defaults_seeds_and_hiker.py \
  tests/test_flow_display_and_scaffold.py \
  -v

# 端到端验证：真实控制器 + 自包含 Mock EvoKernel 快速示例
bash examples/quickstart-mock-hiker/run_example.sh /tmp/e2e-ci-quickstart
```

## 测试模块一览

| 文件 | 覆盖范围 |
|---|---|
| `test_flow_display_and_scaffold.py` | 外部配置脚手架（`scaffold`）、流程可视化（`progress`、`watch`、`plan --pretty`、Mermaid `report.md`）、向后兼容 JSON `status` 以及 `quickstart-mock-hiker/run_example.sh` 端到端回归。 |
| `test_defaults_seeds_and_hiker.py` | 默认 `block.* -> layer` 流水线、默认 `serving_opt_enabled=false`、整层强制种子继承、强制负对照校验、`AGENTS.md` 占位符检查以及内置 `e2e_harness.hiker` bundle/replay 工具。 |
| `test_runtime_gates_and_workflows.py` | `autonomous` 工作流、`flexible` 可信边界契约、软超时 `WRAP_UP`、热续期、`stage_runner` 脏退出回滚、稳健 CV/MAD 门控、`steady_pressure` 与 `compose` / `import-branch`。 |
| `test_tracks_and_preflight.py` | 全步动态重剖（`reprofile` / `decide`）、`serving_opt` 轨道、异构 `layer_variants`、SSE 空帧计时、覆盖率门控与 `integrate` preflight。 |
| `test_autonomy_and_rounds.py` | 自适应 Cell 预算、多轮自主策略、跨轮工作区与最优种子继承、原地重置 Cell、阶段复审链、Skill 挂载过滤与网关错误分类。 |
| `test_blocks_and_cells.py` | Block 切分、优化器适配器契约与隔离 Cell 值守生命周期。 |
| `test_accept.py` 与 `test_quality.py` | 交错 ABBA 验收、prefix-cache 统计、尾延迟门控与盲评语义质量裁决。 |
| `test_composition_and_matrix_cases.py` | 多分布批内 `composition` 用例、`matrix_cases` 规整与 `per_dp_rank` 并发匹配。 |
| `test_harness_fixes.py` 与 `test_resume_ergonomics.py` | CLI 恢复命令（`adopt`、`reset`、`finish`）、网关重试、Run 身份校验与断点续跑。 |
