# Examples & External Configuration Templates

> 中文版：[README.zh.md](README.zh.md)

Do **not** put private paths, model checkpoints, credentials, or run data inside this
repository.

## 1. Runnable Zero-GPU Quickstart (`quickstart-mock-hiker/`)

Try the complete real controller flow (`discover → baseline → capture → block.* → layer →
integrate → round → e2e`) on any laptop or CPU container in ~5 seconds using the bundled
self-contained **Mock EvoKernel optimizer** and **Mock Serving Plugin**:

```bash
bash examples/quickstart-mock-hiker/run_example.sh
```

See [quickstart-mock-hiker/README.md](quickstart-mock-hiker/README.md) for details.

## 2. Scaffold a Real External Workspace

For real GPU deployments, generate an external directory **outside** this repository:

```bash
python3 harness/run.py scaffold ../my-experiment --workflow staged
# or for the minimal autonomous loop:
python3 harness/run.py scaffold ../my-experiment --workflow autonomous
```

## 3. Static Schema References

- `campaign.example.json` — Complete `staged` flow (`block.* → layer`, `serving_opt_enabled: false`, >= 5 intra-batch length distributions).
- `campaign-autonomous.example.json` — Minimal `autonomous` loop (`baseline → optimize → e2e`).
- `accept-site.example.json` — Site configuration for matched interleaved `ABBA` E2E performance and blind semantic quality acceptance (`python3 -m e2e_harness.accept`).

See [../HOW_TO_RUN.md](../HOW_TO_RUN.md) and [../docs/CONFIGURATION.md](../docs/CONFIGURATION.md) for full instructions.
