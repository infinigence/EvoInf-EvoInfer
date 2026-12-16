# Mock EvoKernel 优化器（`mock_hiker/`）

> English version: [README.md](README.md)

本目录是一个**自包含、零 GPU 的 [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) 风格算子优化器 Mock 实现**，用于学习、CI 回归与本地演练 `EvoInfer` 全流程。

## 目录结构

```text
mock_hiker/
├── plugin.py      # 通过 `optimizer.kind = "plugin:.../plugin.py:MockHikerOptimizer"` 加载的适配器
├── run_cell.py    # Mock 调优 Cell 与独立评测器（输出权威账本与回执）
├── ops/           # 任务注册目录（`registration_paths = ["ops/"]`）
└── README.md / .zh.md
```

## 与真实 EvoKernel 优化器的对应关系

1. **任务注册（`capture` 阶段）**：冻结任务写入 `ops/E2E/<task>/`（含 `definition.json`、`reference.py`、`workload.jsonl`、`eval.py`），并干净提交到优化器快照。
2. **隔离 Cell 评测（`block.*` / `layer` 阶段）**：`run_cell.py` 生成候选 `solution/kernel.py`，运行冻结的 `eval.py`（检查 Eager 与轮换输入回放，并支持负对照注错），并写出：
   - `ledger/submissions.csv` 与 `ledger/detail.csv`
   - `authoritative_receipt.json`（供控制器按冻结摘要核验的不可变权威回执）
3. **替换为真实优化器**：只需把 `campaign.json -> optimizer.repo` 指向真实 [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel)（或其他优化器）仓库，把 `optimizer.kind` 设为 `"hiker"`（默认）或你的真实插件工厂类即可。
