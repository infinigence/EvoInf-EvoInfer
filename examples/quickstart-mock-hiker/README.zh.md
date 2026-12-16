# 零 GPU 端到端快速体验（Mock EvoKernel + 真实控制器）

> English version: [README.md](README.md)

在任意笔记本或纯 CPU 容器上约 5–10 秒跑通**完整的 `EvoInfer` 流水线**（`discover → baseline → capture → block.* → layer → integrate → round → e2e`）——**无需 GPU、无需 API Key、无需安装外部优化器**。

与内置的 `cpu-demo`（进程内模拟后端）不同，本示例运行的是**真实控制器（`simulate=False`）**、**严格契约校验**、**真实负对照注错拦截**、**真实 Git 快照**以及**真实插件式优化器（`mock_hiker/`）**。

## 立即运行

```bash
bash examples/quickstart-mock-hiker/run_example.sh
# 或指定仓库之外的自定义外部目录：
bash examples/quickstart-mock-hiker/run_example.sh /tmp/my-e2e-quickstart
```

## 目录结构

```text
examples/quickstart-mock-hiker/
├── mock_hiker/          # 自包含 Mock EvoKernel 优化器（plugin.py、run_cell.py、ops/）
├── mock_model/          # 示例外部推理模型插件（model_plugin.py、fused/）
├── mock_hardware.py     # CommandHardware 探针脚本（回报 4 张虚拟设备）
├── mock_agent.py        # 确定性 Mock 阶段 Agent（实现全部阶段契约）
├── run_example.sh       # 在仓库外搭好工作区并串跑 check -> plan -> run -> progress
└── README.md / .zh.md
```

## 运行过程中发生了什么

1. **创建外部工作区**：将 `mock_model/` 与 `mock_hiker/` 拷贝到 `/tmp/e2e-opt-quickstart`（位于本仓库之外），初始化干净 Git 仓库并生成外部 `campaign.json`。
2. **`discover` 与 `baseline`**：发现 3 个算子块（`attn`、`moe`、`ffn`）并测量基线占比（`moe 48%`、`attn 39%`、`ffn 2%`）。因 `ffn < 5%`，控制器自动将 `tp4.r1.block.ffn` 标为 `SKIP`。
3. **`capture`**：在 `mock_hiker/ops/` 下注册冻结任务（`E2E/block_attn`、`E2E/block_moe`、`E2E/layer`），跨 3 个不同层（`3, 27, 52`）执行 Eager 与轮换输入回放校验，确认两项注入负对照全部失败，并锁定 SHA-256 摘要。
4. **`block.attn`、`block.moe`、`layer`**：调用 `mock_hiker/run_cell.py` 生成候选算子、运行冻结 `eval.py`、写出 EvoKernel 风格账本（`ledger/submissions.csv`、`detail.csv`）与权威 `authoritative_receipt.json`，通过控制器核验。
5. **`integrate`**：将优胜算子原样引入 `mock_model/fused/hiker/<role>/`，写入 `VENDORED_FROM.txt` 溯源记录并挂在默认关闭的环境变量开关（`MOCK_FUSED_*`）后干净提交。
6. **`round` 与 `e2e`**：对集成提交执行配对 ABBA 端到端测速（`1.19x` 加速比，质量通过），最终写入 `winner.json` 与带 Mermaid 流程图的 `report.md`。

## 从 Mock 切换到真实 GPU 环境

准备优化真实模型时只需 5 步：
1. 运行 `python3 harness/run.py scaffold ../my-real-experiment` 在仓库外生成新配置目录。
2. 将 `hardware` 改为 `{"kind": "nvidia"}`（或站点自定义 `CommandHardware` 探针）。
3. 将 `model.repo` / `model.weights` 指向真实推理插件仓库（可参考 [Achievement](../../achievement/README.zh-CN.md)）与只读权重目录。
4. 将 `optimizer.repo` / `optimizer.kind` 指向真实 [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel)（或其他优化器）适配器。
5. 将 `scripts/run_agent.sh` 接入你的编码 Agent CLI，并填写 `accept-site.json`。

完整生产指南见 [../../HOW_TO_RUN.zh.md](../../HOW_TO_RUN.zh.md) 与 [../../docs/CONFIGURATION.zh.md](../../docs/CONFIGURATION.zh.md)。
