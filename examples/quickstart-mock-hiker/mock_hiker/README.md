# Mock EvoKernel Optimizer (`mock_hiker/`)

> 中文版：[README.zh.md](README.zh.md)

This folder is a **self-contained, zero-GPU mock implementation of a [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel)-style kernel
optimizer** for learning, CI testing, and local development of `EvoInfer` flows.

## Layout

```text
mock_hiker/
├── plugin.py      # Optimizer adapter loaded via `optimizer.kind = "plugin:.../plugin.py:MockHikerOptimizer"`
├── run_cell.py    # Mock tuning cell + independent evaluator writing authoritative ledger & receipts
├── ops/           # Task registration directory (`registration_paths = ["ops/"]`)
└── README.md
```

## How It Mirrors a Real EvoKernel Optimizer

1. **Task registration (`capture` stage)**: Frozen tasks are written under `ops/E2E/<task>/`
   with `definition.json`, `reference.py`, `workload.jsonl`, and `eval.py`, then committed
   cleanly to the optimizer snapshot.
2. **Isolated cell evaluation (`block.*` / `layer` stages)**: `run_cell.py` generates a
   candidate `solution/kernel.py`, executes the frozen `eval.py` (checking both eager and
   rotated-input replay plus negative-control fault injection), and writes:
   - `ledger/submissions.csv` and `ledger/detail.csv`
   - `authoritative_receipt.json` (immutable digest-verified receipt checked by the controller)
3. **Swapping in a real optimizer**: Point `campaign.json -> optimizer.repo` at your real
   [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) (or other optimizer) checkout and `optimizer.kind` at `"hiker"` (default) or your real plugin factory.
