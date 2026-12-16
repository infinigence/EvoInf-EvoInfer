# Test Suite

> 中文版：[README.zh.md](README.zh.md)

All unit tests run on CPU with zero GPU or network dependencies.

## Run Tests

```bash
# Run the complete unit test suite
PYTHONPATH=harness python3 -m unittest discover -s tests -q

# Fast CI checks: default policy/seeds, flow display & scaffold
PYTHONPATH=harness python3 -m unittest \
  tests/test_defaults_seeds_and_hiker.py \
  tests/test_flow_display_and_scaffold.py \
  -v

# End-to-end smoke test of the real controller + Mock EvoKernel quickstart
bash examples/quickstart-mock-hiker/run_example.sh /tmp/e2e-ci-quickstart
```

## Test Modules

| File | Coverage |
|---|---|
| `test_flow_display_and_scaffold.py` | External workspace scaffolding (`scaffold`), flow formatting (`progress`, `watch`, `plan --pretty`, Mermaid `report.md`), and backward-compatible JSON `status`. |
| `test_defaults_seeds_and_hiker.py` | Default `block.* -> layer` pipeline, `serving_opt_enabled=false`, mandatory layer seed inheritance, strict negative-control enforcement, `AGENTS.md` slot validation, and built-in `e2e_harness.hiker` bundle/replay helpers. |
| `test_runtime_gates_and_workflows.py` | `autonomous` workflow, `flexible` trust-boundary contracts, soft `WRAP_UP`, live budget extension, `stage_runner` rollback, robust CV/MAD gates, `steady_pressure`, and `compose` / `import-branch`. |
| `test_tracks_and_preflight.py` | Dynamic re-profiling (`reprofile` / `decide`), `serving_opt` track, heterogeneous `layer_variants`, SSE empty-frame timing, coverage gates, and `integrate` preflight. |
| `test_autonomy_and_rounds.py` | Adaptive cell budgets, multi-round autonomous policies, winner carryover & seed selection, in-place cell reset, stage review chains, skill staging, and gateway error classification. |
| `test_blocks_and_cells.py` | Block decomposition, optimizer adapter contracts, and isolated cell lifecycle supervision. |
| `test_accept.py` & `test_quality.py` | Paired ABBA acceptance, prefix-cache accounting, tail-latency gates, and semantic quality judging. |
| `test_composition_and_matrix_cases.py` | Multi-distribution intra-batch `composition` cases and `matrix_cases` normalization. |
| `test_harness_fixes.py` & `test_resume_ergonomics.py` | CLI recovery (`adopt`, `reset`, `finish`), gateway retries, run identity, and resume behavior. |
