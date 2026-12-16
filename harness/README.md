# E2ETool Harness CLI

> 中文版：[README.zh.md](README.zh.md)

Run from the repository root via `python3 harness/run.py ...`, or install in editable mode
(`pip install -e harness`) and invoke `e2etool ...`.

See the top-level [README.md](../README.md) for the end-to-end flow overview and
[docs/CONFIGURATION.md](../docs/CONFIGURATION.md) for all external configuration options.

## Primary Commands

- `scaffold <external-dir> [--workflow staged|autonomous]` — Generate a ready-to-edit
  external configuration workspace outside this repository (`campaign.json`,
  `accept-site.json`, `agents/AGENTS.md.in`, `scripts/run_agent.sh`, `CONFIG_CHECKLIST.md`).
- `check <campaign.json>` — Validate schema, agent commands, and `AGENTS.md` template slots.
- `plan <campaign.json> [--pretty]` — Inspect the stage DAG (JSON by default; `--pretty`
  for a human-readable flow view).
- `run <campaign.json> --run-dir <dir>` — Execute the flow end to end (`resume <dir>` to
  continue from SQLite journal).
- `progress <run-dir> [--format text|markdown|json]` — Show formatted stage flow, timings,
  and extracted metrics.
- `watch <run-dir> [--interval 5]` — Live-refresh terminal flow dashboard.
- `status <run-dir> [--pretty]` — Machine-readable `report.json` (or `--pretty` flow view).
- `stop <run-dir>` — Request graceful stop and cleanup of owned processes/containers.
- `cpu-demo --run-dir <dir>` — Run a zero-GPU simulated flow end to end.

## Custom Backends & Extensions

- Stage `request`/`result` contracts, hardware/optimizer plugins (`plugin:/abs/file.py:Factory`),
  custom `AgentBackend` injection, and read-only skill staging (`stage-skills`) are documented in
  [docs/DEVELOPER.md](../docs/DEVELOPER.md).
- E2E acceptance (`python3 -m e2e_harness.accept`) is documented in
  [docs/QUALITY-SPEC.md](../docs/QUALITY-SPEC.md).
