# Zero-GPU End-to-End Quickstart (Mock EvoKernel + Real Controller)

> 中文版：[README.zh.md](README.zh.md)

Run the **complete `EvoInfer` flow** (`discover → baseline → capture → block.* → layer → integrate → round → e2e`) on any laptop or CPU-only container in ~10 seconds — **no GPUs, no API keys, and no external optimizer installation required**.

Unlike `cpu-demo` (which uses an in-process mock backend), this quickstart runs the **real controller (`simulate=False`)**, **strict contract validation**, **real negative-control fault injection**, **real git snapshots**, and a **real plugin optimizer (`mock_hiker/`)**.

## Run It Now

```bash
bash examples/quickstart-mock-hiker/run_example.sh
# Or choose a custom external workspace directory outside the repo:
bash examples/quickstart-mock-hiker/run_example.sh /tmp/my-e2e-quickstart
```

## What Is Inside

```text
examples/quickstart-mock-hiker/
├── mock_hiker/          # Self-contained mock EvoKernel optimizer (plugin.py, run_cell.py, ops/)
├── mock_model/          # Sample out-of-tree serving plugin (model_plugin.py, fused/)
├── mock_hardware.py     # CommandHardware inventory script reporting 4 mock devices
├── mock_agent.py        # Deterministic mock stage agent implementing every stage contract
├── run_example.sh       # Stages an external workspace and runs check -> plan -> run -> progress
└── README.md
```

## What Happens During the Run

1. **External workspace creation**: Copies `mock_model/` and `mock_hiker/` into `/tmp/e2e-opt-quickstart` (outside this repository) and initializes clean git repositories plus an external `campaign.json`.
2. **`discover` & `baseline`**: Discovers 3 blocks (`attn`, `moe`, `ffn`) and measures baseline shares (`moe 48%`, `attn 39%`, `ffn 2%`). Because `ffn < 5%`, the controller automatically marks `tp4.r1.block.ffn` as `SKIP`.
3. **`capture`**: Registers frozen tasks (`E2E/block_attn`, `E2E/block_moe`, `E2E/layer`) inside `mock_hiker/ops/`, executes `eval.py` across 3 layers (`3, 27, 52`) in both eager and rotated replay modes, verifies both injected negative controls fail, and freezes SHA-256 digests.
4. **`block.attn`, `block.moe`, `layer`**: Invokes `mock_hiker/run_cell.py` to generate candidate kernels, run the frozen evaluator, write EvoKernel-style `ledger/submissions.csv` + `detail.csv` + `authoritative_receipt.json`, and pass controller validation.
5. **`integrate`**: Vendors the winning kernels into `mock_model/fused/hiker/<role>/` with `VENDORED_FROM.txt` behind default-OFF environment switches (`MOCK_FUSED_*`) and commits cleanly.
6. **`round` & `e2e`**: Validates the integrated candidate with paired ABBA measurements (`1.19x` speedup, quality PASS) and records the final winner in `winner.json` and `report.md` (with a live Mermaid flowchart).

## Moving From Mock to Real Hardware

When you are ready to optimize a real model:
1. Run `python3 harness/run.py scaffold ../my-real-experiment` to create a fresh external config directory.
2. Replace `hardware` with `{"kind": "nvidia"}` (or your real `CommandHardware` probe).
3. Point `model.repo` / `model.weights` at your real serving plugin (see [Achievement](../../achievement/README.md) as a reference) and read-only checkpoint.
4. Point `optimizer.repo` / `optimizer.kind` at your real [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) (or other optimizer) adapter.
5. Replace `scripts/run_agent.sh` with your coding-agent CLI and configure `accept-site.json`.

See [../../HOW_TO_RUN.md](../../HOW_TO_RUN.md) and [../../docs/CONFIGURATION.md](../../docs/CONFIGURATION.md) for the full production walkthrough.
